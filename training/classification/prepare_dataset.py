#!/usr/bin/env python3
"""Stage 1 — read the figshare .mat files, validate them, cache them, split them.

Reads the 3064 MATLAB v7.3 (HDF5) files from the Cheng et al. brain tumour
dataset, validates every record, writes a memory-mappable cache, and produces
a PATIENT-LEVEL train/val/test split.

    python training/classification/prepare_dataset.py \
        --mat-dir data/classification/mat \
        --out-dir data/classification/prepared

What is validated, and what happens on failure
----------------------------------------------
unreadable file / missing field   -> record rejected, reason recorded
label not in {1, 2, 3}            -> record rejected
image not 2D or not square        -> record rejected
image/mask shape disagreement     -> record rejected
empty tumour mask                 -> record rejected (no ROI can be cropped)
duplicate image content (sha256)  -> record rejected, keeps the first occurrence
shipped tumorMask vs rasterised
  tumorBorder disagree badly      -> WARNING only, record kept

Nothing is silently dropped: every rejection lands in ``rejected.json`` with
its reason, and the counts are printed. A dataset that loses records without
saying so is a dataset you cannot reproduce.

Leakage control
---------------
The split is made over PATIENTS (``cjdata.PID``), never over slices. Each
patient contributes all of their slices to exactly one split. Patients are
stratified by their majority slice label so all three classes appear in all
three splits. ``verify_splits`` re-checks disjointness before writing, and
``tests/test_classification_dataset.py`` re-checks it against the written
artefacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.inference.classification.config import (  # noqa: E402
    CLASS_KEYS,
    DATASET_LABELS,
    DATASET_LABEL_TO_INDEX,
    DATASET_VERSION,
)
from app.inference.classification.preprocessing import (  # noqa: E402
    _resample,
    mask_from_border,
    tumour_bounding_box,
)
from splitting import (  # noqa: E402
    SPLIT_FRACTIONS,
    SPLIT_SEED,
    stratified_patient_split,
    verify_splits,
)

IMAGE_SIDE = 512


class RecordRejected(Exception):
    """A .mat record failed validation and must not enter the dataset."""


def _decode_pid(raw) -> str:
    """``cjdata.PID`` is a MATLAB char array: uint16 codepoints in HDF5."""
    values = np.asarray(raw).ravel()
    text = "".join(chr(int(v)) for v in values if int(v) > 0).strip()
    if not text:
        raise RecordRejected("PID is empty")
    return text


def read_record(path: Path) -> dict:
    """Read and validate one .mat file. Raises RecordRejected on any problem.

    MATLAB writes column-major, so h5py hands back every array transposed.
    Both image and mask are transposed back so the cache holds the data in the
    orientation the dataset's own README and MATLAB snippet describe.
    """
    try:
        with h5py.File(path, "r") as handle:
            if "cjdata" not in handle:
                raise RecordRejected("no 'cjdata' struct")
            data = handle["cjdata"]
            for field in ("label", "PID", "image", "tumorMask", "tumorBorder"):
                if field not in data:
                    raise RecordRejected(f"missing field '{field}'")

            label = int(np.asarray(data["label"]).ravel()[0])
            pid = _decode_pid(data["PID"])
            image = np.asarray(data["image"]).T
            mask = np.asarray(data["tumorMask"]).T
            border = np.asarray(data["tumorBorder"]).ravel()
    except RecordRejected:
        raise
    except Exception as exc:  # noqa: BLE001 - reported per-file, never swallowed
        raise RecordRejected(f"unreadable: {type(exc).__name__}: {exc}") from exc

    if label not in DATASET_LABELS:
        raise RecordRejected(f"label {label} not in {sorted(DATASET_LABELS)}")
    if image.ndim != 2 or mask.ndim != 2:
        raise RecordRejected(f"image ndim {image.ndim}, mask ndim {mask.ndim} (want 2)")
    if image.shape != mask.shape:
        raise RecordRejected(f"image {image.shape} != mask {mask.shape}")
    if image.shape[0] != image.shape[1]:
        raise RecordRejected(f"image is not square: {image.shape}")
    if not np.isfinite(image).all():
        raise RecordRejected("image contains non-finite values")

    binary_mask = (np.asarray(mask) > 0).astype(np.uint8)
    if binary_mask.sum() == 0:
        raise RecordRejected("tumour mask is empty")
    if tumour_bounding_box(binary_mask) is None:
        raise RecordRejected("tumour mask has no bounding box")

    warnings: list[str] = []
    try:
        rasterised = mask_from_border(border, binary_mask.shape)
        intersection = int((rasterised & binary_mask).sum())
        union = int((rasterised | binary_mask).sum())
        iou = intersection / union if union else 0.0
        if iou < 0.80:
            warnings.append(f"tumorBorder vs tumorMask IoU {iou:.3f} < 0.80")
    except Exception as exc:  # noqa: BLE001 - a border check failure is not fatal
        warnings.append(f"tumorBorder could not be rasterised: {type(exc).__name__}")
        iou = None

    return {
        "file": path.name,
        "label": label,
        "class_key": DATASET_LABELS[label],
        "class_index": DATASET_LABEL_TO_INDEX[label],
        "pid": pid,
        "image": image,
        "mask": binary_mask,
        "tumour_pixels": int(binary_mask.sum()),
        "border_mask_iou": iou,
        "warnings": warnings,
        "image_sha256": hashlib.sha256(
            np.ascontiguousarray(image.astype(np.float64)).tobytes()
        ).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mat-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()

    mat_files = sorted(args.mat_dir.glob("*.mat"), key=lambda p: int(p.stem))
    if not mat_files:
        raise SystemExit(f"No .mat files found in {args.mat_dir}")
    print(f"Found {len(mat_files)} .mat files in {args.mat_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(
        args.out_dir / "images.npy",
        mode="w+",
        dtype=np.uint16,
        shape=(len(mat_files), IMAGE_SIDE, IMAGE_SIDE),
    )
    masks = np.lib.format.open_memmap(
        args.out_dir / "masks.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(len(mat_files), IMAGE_SIDE, IMAGE_SIDE),
    )

    records: list[dict] = []
    rejected: list[dict] = []
    seen_hashes: dict[str, str] = {}
    kept = 0

    for index, path in enumerate(mat_files):
        if index % 250 == 0:
            print(f"  ... {index}/{len(mat_files)}", flush=True)
        try:
            record = read_record(path)
        except RecordRejected as exc:
            rejected.append({"file": path.name, "reason": str(exc)})
            continue

        # A small minority of records are 256x256 rather than the 512x512 the
        # dataset README describes. They are valid images, so they are
        # resampled onto the cache grid rather than discarded, and the
        # manifest records that it happened.
        original_side = int(record["image"].shape[0])
        if original_side != IMAGE_SIDE:
            record["image"] = _resample(record["image"].astype(np.float32), IMAGE_SIDE, order=1)
            resampled_mask = _resample(record["mask"].astype(np.float32), IMAGE_SIDE, order=0)
            record["mask"] = (resampled_mask > 0.5).astype(np.uint8)
            if record["mask"].sum() == 0:
                rejected.append(
                    {
                        "file": path.name,
                        "reason": f"tumour mask vanished when resampling {original_side}->{IMAGE_SIDE}",
                    }
                )
                continue
            record["tumour_pixels"] = int(record["mask"].sum())

        digest = record["image_sha256"]
        if digest in seen_hashes:
            rejected.append(
                {
                    "file": path.name,
                    "reason": f"duplicate image content of {seen_hashes[digest]}",
                }
            )
            continue
        seen_hashes[digest] = path.name

        images[kept] = np.clip(record["image"], 0, np.iinfo(np.uint16).max).astype(np.uint16)
        masks[kept] = record["mask"]
        records.append(
            {
                "row": kept,
                "file": record["file"],
                "pid": record["pid"],
                "label": record["label"],
                "class_key": record["class_key"],
                "class_index": record["class_index"],
                "tumour_pixels": record["tumour_pixels"],
                "original_side": original_side,
                "resampled_to_cache": original_side != IMAGE_SIDE,
                "border_mask_iou": record["border_mask_iou"],
                "warnings": record["warnings"],
                "image_sha256": digest,
            }
        )
        kept += 1

    images.flush()
    masks.flush()
    del images, masks

    # Truncate the memmaps to the number of records actually kept.
    if kept != len(mat_files):
        for name, dtype in (("images.npy", np.uint16), ("masks.npy", np.uint8)):
            full = np.load(args.out_dir / name, mmap_mode="r")
            trimmed = np.array(full[:kept], dtype=dtype)
            del full
            np.save(args.out_dir / name, trimmed)
            del trimmed

    print(f"\nKept {kept} records, rejected {len(rejected)}")
    for reason, count in Counter(r["reason"].split(":")[0] for r in rejected).most_common():
        print(f"  rejected — {reason}: {count}")

    patient_slices: dict[str, list[int]] = defaultdict(list)
    patient_label_votes: dict[str, Counter] = defaultdict(Counter)
    for record in records:
        patient_slices[record["pid"]].append(record["row"])
        patient_label_votes[record["pid"]][record["label"]] += 1

    mixed = {p: dict(c) for p, c in patient_label_votes.items() if len(c) > 1}
    if mixed:
        print(f"\nNOTE: {len(mixed)} patient(s) carry slices of more than one class.")
        print("      They are split by majority class; all their slices stay together.")

    patient_majority = {p: c.most_common(1)[0][0] for p, c in patient_label_votes.items()}
    splits = stratified_patient_split(patient_majority, args.seed)
    verify_splits(splits, set(patient_majority))

    row_split: dict[int, str] = {}
    for split_name, pids in splits.items():
        for pid in pids:
            for row in patient_slices[pid]:
                row_split[row] = split_name
    for record in records:
        record["split"] = row_split[record["row"]]

    print(f"\nPatients: {len(patient_majority)}   Slices: {kept}")
    print(f"{'split':<8}{'patients':>10}{'slices':>9}   " + "  ".join(f"{k:>11}" for k in CLASS_KEYS))
    for split_name in ("train", "val", "test"):
        rows = [r for r in records if r["split"] == split_name]
        per_class = Counter(r["class_key"] for r in rows)
        print(
            f"{split_name:<8}{len(splits[split_name]):>10}{len(rows):>9}   "
            + "  ".join(f"{per_class.get(k, 0):>11}" for k in CLASS_KEYS)
        )

    manifest = {
        "dataset_version": DATASET_VERSION,
        "source_mat_dir": str(args.mat_dir),
        "split_seed": args.seed,
        "split_fractions": SPLIT_FRACTIONS,
        "split_unit": "patient (cjdata.PID)",
        "image_side": IMAGE_SIDE,
        "num_records": kept,
        "num_patients": len(patient_majority),
        "class_keys": list(CLASS_KEYS),
        "class_distribution": dict(Counter(r["class_key"] for r in records)),
        "patients_with_mixed_labels": mixed,
        "records_resampled_to_cache": sum(1 for r in records if r["resampled_to_cache"]),
        "records": records,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.out_dir / "splits.json").write_text(
        json.dumps({"seed": args.seed, "unit": "patient", "splits": splits}, indent=2),
        encoding="utf-8",
    )
    (args.out_dir / "rejected.json").write_text(json.dumps(rejected, indent=2), encoding="utf-8")
    print(f"\nWrote cache + manifest to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
