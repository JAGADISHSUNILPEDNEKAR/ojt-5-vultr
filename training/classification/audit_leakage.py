#!/usr/bin/env python3
"""Independent data-leakage audit of the prepared classification cache.

    python training/classification/audit_leakage.py \
        --prepared-dir data/classification/prepared \
        --out-json docs/classification_v1_leakage_audit.json

Patient-level leakage is the failure mode that silently inflates every
downstream metric, and it is invisible in the metrics themselves: a model that
has memorised a patient in training and is scored on another slice of that
same patient reports an excellent number and means nothing.

**This script deliberately does not import
``training/classification/splitting.py``.** An audit that reuses the code
under audit only proves the code agrees with itself. Everything below is
re-derived from the written artefacts:

    manifest.json   per-record split assignment, patient ID, class
    splits.json     the split the generator claims it produced
    images.npy      the actual cached pixels
    masks.npy       the actual cached masks

Image and mask digests are recomputed from the arrays rather than read from
the manifest, so a manifest that recorded the wrong digest cannot hide a
duplicate.

What counts as a finding
------------------------
    a patient in two splits                 FAIL — direct leakage
    byte-identical images in two splits     FAIL — leakage by duplication
    byte-identical masks in two splits      REPORTED — see below
    splits.json disagreeing with records    FAIL — the artefacts contradict
    a patient missing from every split      FAIL — records were lost
    an empty split                          FAIL

Identical *masks* across splits are reported rather than failed: two different
patients can in principle carry the same rasterised mask, and a mask alone
carries no image content. The count is printed so it can be judged rather
than assumed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepared-dir", type=Path, default=REPO_ROOT / "data" / "classification" / "prepared"
    )
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument(
        "--skip-pixel-hashing",
        action="store_true",
        help="Skip re-hashing the arrays (fast, but trusts the manifest digests).",
    )
    args = parser.parse_args()

    prepared = args.prepared_dir
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    splits_file = json.loads((prepared / "splits.json").read_text(encoding="utf-8"))
    rejected = json.loads((prepared / "rejected.json").read_text(encoding="utf-8"))
    records = manifest["records"]

    failures: list[str] = []
    notes: list[str] = []

    print(f"prepared dir     {prepared}")
    print(f"dataset version  {manifest['dataset_version']}")
    print(f"split unit       {manifest['split_unit']}   seed {manifest['split_seed']}")
    print(f"records          {manifest['num_records']}   patients {manifest['num_patients']}")
    print(f"rejected         {len(rejected)}")

    # ── 1. Composition, derived from the records themselves ─────────────────
    patients_by_split: dict[str, set[str]] = defaultdict(set)
    rows_by_split: dict[str, list[int]] = defaultdict(list)
    for record in records:
        patients_by_split[record["split"]].add(record["pid"])
        rows_by_split[record["split"]].append(record["row"])

    print("\n── split composition (derived from records) ──")
    composition = {}
    for split in SPLITS:
        per_class = Counter(r["class_key"] for r in records if r["split"] == split)
        composition[split] = {
            "patients": len(patients_by_split[split]),
            "slices": len(rows_by_split[split]),
            "per_class_slices": dict(per_class),
        }
        print(
            f"  {split:<6} patients={len(patients_by_split[split]):>4}  "
            f"slices={len(rows_by_split[split]):>5}  {dict(per_class)}"
        )
        if not patients_by_split[split]:
            failures.append(f"split {split!r} is empty")

    # ── 2. Cross-split patients ─────────────────────────────────────────────
    print("\n── cross-split patients ──")
    cross_split_patients = {}
    for left, right in combinations(SPLITS, 2):
        overlap = sorted(patients_by_split[left] & patients_by_split[right])
        cross_split_patients[f"{left}|{right}"] = overlap
        print(f"  {left:<5} ∩ {right:<5} = {len(overlap)}")
        if overlap:
            failures.append(
                f"{len(overlap)} patient(s) in both {left} and {right}: {overlap[:10]}"
            )

    appearances = Counter()
    for split in SPLITS:
        appearances.update(patients_by_split[split])
    in_multiple = sorted(p for p, count in appearances.items() if count > 1)
    if in_multiple:
        failures.append(f"{len(in_multiple)} patient(s) appear in more than one split")

    # ── 3. splits.json must agree with the per-record assignment ────────────
    disagreements = {}
    for split in SPLITS:
        claimed = set(splits_file["splits"].get(split, []))
        actual = patients_by_split[split]
        if claimed != actual:
            disagreements[split] = {
                "in_splits_json_only": sorted(claimed - actual)[:20],
                "in_records_only": sorted(actual - claimed)[:20],
            }
    if disagreements:
        failures.append(f"splits.json disagrees with the record assignment: {list(disagreements)}")
    print(f"\n  splits.json matches record assignment: {not disagreements}")

    # ── 4. Coverage ─────────────────────────────────────────────────────────
    all_patients = {r["pid"] for r in records}
    covered = set().union(*(patients_by_split[s] for s in SPLITS))
    if covered != all_patients:
        failures.append(
            f"split coverage is {len(covered)} of {len(all_patients)} patients"
        )
    if len(all_patients) != manifest["num_patients"]:
        failures.append(
            f"manifest claims {manifest['num_patients']} patients, records hold "
            f"{len(all_patients)}"
        )

    # ── 5. One class per patient ────────────────────────────────────────────
    classes_by_patient: dict[str, set[str]] = defaultdict(set)
    for record in records:
        classes_by_patient[record["pid"]].add(record["class_key"])
    mixed = {p: sorted(c) for p, c in classes_by_patient.items() if len(c) > 1}
    notes.append(f"patients carrying slices of more than one class: {len(mixed)}")

    # ── 6. Recompute content digests from the arrays ────────────────────────
    row_to_record = {r["row"]: r for r in records}
    duplicate_report = {
        "pixel_hashing_performed": not args.skip_pixel_hashing,
        "duplicate_image_groups": None,
        "duplicate_mask_groups": None,
        "cross_split_duplicate_images": [],
        "cross_split_duplicate_masks": [],
    }

    if not args.skip_pixel_hashing:
        print("\n── recomputing SHA-256 over every cached image and mask ──")
        images = np.load(prepared / "images.npy", mmap_mode="r")
        masks = np.load(prepared / "masks.npy", mmap_mode="r")
        print(f"  images.npy {images.shape} {images.dtype}")
        print(f"  masks.npy  {masks.shape} {masks.dtype}")
        if images.shape[0] != len(records) or masks.shape[0] != len(records):
            failures.append(
                f"cached arrays hold {images.shape[0]} images / {masks.shape[0]} masks "
                f"but the manifest lists {len(records)} records"
            )

        image_rows: dict[str, list[int]] = defaultdict(list)
        mask_rows: dict[str, list[int]] = defaultdict(list)
        for row in range(min(images.shape[0], masks.shape[0])):
            image_rows[digest(np.asarray(images[row]))].append(row)
            mask_rows[digest(np.asarray(masks[row]))].append(row)
            if row and row % 500 == 0:
                print(f"    ... {row}/{images.shape[0]}", flush=True)

        duplicate_images = {d: rows for d, rows in image_rows.items() if len(rows) > 1}
        duplicate_masks = {d: rows for d, rows in mask_rows.items() if len(rows) > 1}
        duplicate_report["duplicate_image_groups"] = len(duplicate_images)
        duplicate_report["duplicate_mask_groups"] = len(duplicate_masks)

        def spanning(groups: dict[str, list[int]]) -> list[dict]:
            found = []
            for d, rows in groups.items():
                splits_hit = {row_to_record[r]["split"] for r in rows}
                if len(splits_hit) > 1:
                    found.append(
                        {
                            "digest": d[:12],
                            "rows": rows,
                            "splits": sorted(splits_hit),
                            "patients": sorted({row_to_record[r]["pid"] for r in rows}),
                            "files": [row_to_record[r]["file"] for r in rows],
                        }
                    )
            return found

        duplicate_report["cross_split_duplicate_images"] = spanning(duplicate_images)
        duplicate_report["cross_split_duplicate_masks"] = spanning(duplicate_masks)

        print(f"  duplicate image groups            : {len(duplicate_images)}")
        print(f"  duplicate mask groups             : {len(duplicate_masks)}")
        print(
            f"  images identical across splits    : "
            f"{len(duplicate_report['cross_split_duplicate_images'])}"
        )
        print(
            f"  masks identical across splits     : "
            f"{len(duplicate_report['cross_split_duplicate_masks'])}"
        )

        if duplicate_images:
            failures.append(
                f"{len(duplicate_images)} duplicate image group(s) survived preparation"
            )
        if duplicate_report["cross_split_duplicate_images"]:
            failures.append(
                f"{len(duplicate_report['cross_split_duplicate_images'])} identical "
                f"image(s) appear in two different splits"
            )
        if duplicate_report["cross_split_duplicate_masks"]:
            notes.append(
                f"{len(duplicate_report['cross_split_duplicate_masks'])} identical "
                f"mask(s) span two splits — reported, not treated as leakage: a mask "
                f"carries no image content"
            )
    else:
        notes.append("pixel hashing skipped; duplicate detection relied on the manifest")

    # ── 7. Manifest-recorded digests, as a cross-check ──────────────────────
    manifest_groups: dict[str, list[int]] = defaultdict(list)
    for record in records:
        manifest_groups[record["image_sha256"]].append(record["row"])
    manifest_duplicates = {d: r for d, r in manifest_groups.items() if len(r) > 1}
    if manifest_duplicates:
        failures.append(
            f"{len(manifest_duplicates)} duplicate digest group(s) recorded in the manifest"
        )

    # ── 8. Cached artefacts must match what the manifest claims ─────────────
    rows = sorted(r["row"] for r in records)
    if rows != list(range(len(records))):
        failures.append("record rows are not a contiguous 0..N-1 range")

    result = "PASS" if not failures else "FAIL"
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "prepared_dir": str(prepared),
        "audit_method": (
            "re-derived from manifest.json, splits.json and the cached arrays; "
            "training/classification/splitting.py is deliberately not imported"
        ),
        "dataset_version": manifest["dataset_version"],
        "split_unit": manifest["split_unit"],
        "split_seed": manifest["split_seed"],
        "split_fractions": manifest.get("split_fractions"),
        "patients_checked": len(all_patients),
        "records_checked": len(records),
        "records_rejected_at_preparation": len(rejected),
        "composition": composition,
        "cross_split_patients": cross_split_patients,
        "cross_split_patient_count": sum(len(v) for v in cross_split_patients.values()),
        "patients_in_more_than_one_split": in_multiple,
        "splits_json_matches_records": not disagreements,
        "splits_json_disagreements": disagreements,
        "patients_with_mixed_class_slices": mixed,
        "manifest_duplicate_digest_groups": len(manifest_duplicates),
        "duplicates": duplicate_report,
        "notes": notes,
        "failures": failures,
        "result": result,
    }

    print("\n" + "=" * 62)
    print("Leakage audit:")
    print(f"Patients checked:       {len(all_patients)}")
    print(f"Records checked:        {len(records)}")
    print(f"Duplicate images:       {duplicate_report['duplicate_image_groups']}")
    print(f"Cross-split patients:   {payload['cross_split_patient_count']}")
    print(
        f"Cross-split duplicates: "
        f"{len(duplicate_report['cross_split_duplicate_images'])}"
    )
    for note in notes:
        print(f"Note:                   {note}")
    for failure in failures:
        print(f"FAILURE:                {failure}")
    print(f"Result:                 {result}")
    print("=" * 62)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        print(f"\nWrote {args.out_json}")

    return 0 if result == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
