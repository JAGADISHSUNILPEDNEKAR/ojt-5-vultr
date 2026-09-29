"""Frozen patient-level manifest for the binary WHO CNS 2021 grade task.

This is the step-4 artefact of ``docs/grade_training_plan.md`` §1. It produces
the deterministic patient-level table that every downstream grade experiment
must read, and a lock file that makes any later change to it visible.

What it derives, and from where
-------------------------------
Every column is either copied from the official TCIA metadata file or computed
by code that already exists in this repository. Nothing is inferred from
morphology, from IDH status, or from tumour type.

==============================  ============================================
column                          source
==============================  ============================================
``patient_id``                  ``ID`` with the ``_FU\\d+d`` suffix stripped
                                and the numeral re-padded (501 -> 495)
``study_id``                    ``ID``, verbatim
``original_who_grade``          ``WHO CNS Grade``, verbatim (2 / 3 / 4)
``binary_grade``                ``1`` iff ``original_who_grade == 4``
``dataset_split``               ``classification.splitting``, seed 20240517
``segmentation_exposure_status``the deployed U-Net's own split files
``t1_path`` … ``segmentation_path``  **unresolved** — see below
==============================  ============================================

The three-class grade is preserved alongside the binary target so the original
ground truth is never lost, per ``docs/grade_task_definition.md`` §1.

Why the path columns are empty
------------------------------
The five imaging paths per patient cannot be written yet, and they are left
``None`` rather than guessed, for two independent reasons:

1. The UCSF-PDGM imaging package is not on this host and cannot be placed on it
   (142 GB, single all-or-nothing IBM Aspera Faspex package, no per-subject
   selection; see the report in ``docs/grade_training_report.md`` §1).
2. The per-sequence filename pattern inside the package is **not verified from
   a primary source**. TCIA documents only ``*tumor_segmentation.nii.gz``.
   ``docs/grade_training_plan.md`` §3.1 requires that pattern to be read off the
   delivered package, not assumed, and §20 of the phase brief makes an
   undocumented preprocessing assumption a stop condition.

So this manifest freezes exactly the part that *is* fully determined — the
population, the labels, the split and the exposure flag — and records
``paths_resolved: false``. Filling the paths in is a **documented amendment**
that bumps ``manifest_version`` and rewrites the lock file; it is not a silent
edit. The label, split and exposure columns are what must never drift, and they
are what the lock hash covers.

Usage
-----
    python training/grade/manifest.py \\
        --metadata /path/to/UCSF-PDGM-metadata_v5.csv \\
        --seg-train-cases /path/to/train_cases.csv \\
        --seg-val-cases   /path/to/val_cases.csv \\
        --out-dir docs

Writes ``grade_manifest.csv`` and ``grade_manifest.lock.json``. They live in
``docs/`` beside ``grade_dataset_label_audit.json`` because the frozen manifest
is an auditable, committed artefact — ``/data/`` is gitignored in this
repository, and a manifest that is not committed is not frozen. Bulk run
artefacts still go to ``data/classification/grade/runs/``. Re-running with
the same inputs reproduces both byte-for-byte. If a lock file already exists and
the content hash differs, the script **refuses to overwrite** unless
``--approve-change`` is passed with a reason, which is recorded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import pathlib
import sys
from datetime import datetime, timezone

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "training"))

from classification.splitting import (  # noqa: E402  (path set above)
    SPLIT_FRACTIONS,
    SPLIT_SEED,
    stratified_patient_split,
    verify_splits,
)
from grade.audit_grade_labels import (  # noqa: E402
    DECLARED_GRADES,
    MetadataError,
    patient_of,
    read_case_ids,
    read_studies,
)

MANIFEST_VERSION = "1.0.0"

# The positive class. Fixed by docs/grade_task_definition.md §1 and repeated here
# so a reader of this file alone cannot mistake the direction of the mapping.
POSITIVE_GRADE = 4

# Column order is part of the frozen contract: the lock hash is computed over
# the serialised CSV, so reordering columns is a manifest change.
COLUMNS = [
    "patient_id",
    "study_id",
    "original_who_grade",
    "binary_grade",
    "t1_path",
    "t1c_path",
    "t2_path",
    "flair_path",
    "segmentation_path",
    "dataset_split",
    "segmentation_exposure_status",
]

PATH_COLUMNS = ["t1_path", "t1c_path", "t2_path", "flair_path", "segmentation_path"]

EXPOSED = "exposed"
UNEXPOSED = "unexposed"


class ManifestLockError(RuntimeError):
    """The manifest on disk does not match the manifest just derived."""


def binary_grade(original: int) -> int:
    """2 -> 0, 3 -> 0, 4 -> 1. The only place this mapping is written."""
    if original not in DECLARED_GRADES:
        raise MetadataError(f"grade {original!r} is outside {sorted(DECLARED_GRADES)}")
    return 1 if original == POSITIVE_GRADE else 0


def build_rows(
    metadata: pathlib.Path,
    seg_train: pathlib.Path | None,
    seg_val: pathlib.Path | None,
) -> tuple[list[dict], dict]:
    """Derive the manifest rows and the provenance block.

    One row per *study* (501), carrying the patient key (495 distinct) so that
    the follow-up scans stay visible instead of being deleted. The split is
    assigned per patient, so both studies of a follow-up patient land in the
    same partition by construction.
    """
    studies = read_studies(metadata)

    by_patient: dict[str, list[dict[str, str]]] = {}
    for row in studies:
        by_patient.setdefault(patient_of(row["ID"]), []).append(row)

    # One grade per patient. audit_grade_labels already refuses a patient whose
    # studies disagree; re-assert here so this module is safe used on its own.
    patient_grade: dict[str, int] = {}
    for pid, rows in by_patient.items():
        grades = {int(r["WHO CNS Grade"]) for r in rows}
        if len(grades) != 1:
            raise MetadataError(
                f"patient {pid} has disagreeing grades {sorted(grades)}"
            )
        patient_grade[pid] = grades.pop()

    splits = stratified_patient_split(patient_grade, seed=SPLIT_SEED)
    verify_splits(splits, set(patient_grade))
    split_of = {pid: name for name, members in splits.items() for pid in members}

    # Exposure of each patient to the deployed BraTS21 segmentation U-Net, via
    # the dataset's own `BraTS21 ID` column joined against that model's actual
    # train/val split files. A patient is exposed if ANY of their studies was in
    # the U-Net's training or validation set.
    seg_cases = read_case_ids(seg_train) | read_case_ids(seg_val)
    exposure_available = bool(seg_cases)
    exposed_patients = {
        pid
        for pid, rows in by_patient.items()
        if any(r.get("BraTS21 ID") in seg_cases for r in rows)
    }

    rows_out: list[dict] = []
    for pid in sorted(by_patient):
        for row in sorted(by_patient[pid], key=lambda r: r["ID"]):
            original = patient_grade[pid]
            rows_out.append(
                {
                    "patient_id": pid,
                    "study_id": row["ID"],
                    "original_who_grade": original,
                    "binary_grade": binary_grade(original),
                    # Deliberately unresolved — see the module docstring.
                    **{col: "" for col in PATH_COLUMNS},
                    "dataset_split": split_of[pid],
                    "segmentation_exposure_status": (
                        (EXPOSED if pid in exposed_patients else UNEXPOSED)
                        if exposure_available
                        else ""
                    ),
                }
            )

    provenance = {
        "manifest_version": MANIFEST_VERSION,
        "dataset": "UCSF-PDGM",
        "dataset_doi": "10.7937/tcia.bdgf-8v37",
        "dataset_version": "v5 (2025-05-30)",
        "licence": "CC BY 4.0",
        "grading_edition": "WHO CNS 2021 (doi:10.1093/neuonc/noab106)",
        "task": {
            "type": "binary",
            "positive_class": "WHO CNS 2021 Grade 4",
            "negative_class": "WHO CNS 2021 Grade 2 or Grade 3",
            "label_mapping": {"2": 0, "3": 0, "4": 1},
            "three_class_label_preserved_as": "original_who_grade",
        },
        "unit": "study rows keyed by patient; split assigned per patient",
        "counts": {
            "studies": len(rows_out),
            "patients": len(by_patient),
            "patients_by_grade": {
                str(g): sum(1 for v in patient_grade.values() if v == g)
                for g in sorted(DECLARED_GRADES)
            },
            "patients_binary": {
                "positive_grade_4": sum(1 for v in patient_grade.values() if v == POSITIVE_GRADE),
                "negative_grade_2_3": sum(
                    1 for v in patient_grade.values() if v != POSITIVE_GRADE
                ),
            },
        },
        "split": {
            "unit": "patient",
            "seed": SPLIT_SEED,
            "fractions": SPLIT_FRACTIONS,
            "stratified_on": "original_who_grade (3-class); binary target derived",
            "implementation": "training/classification/splitting.py (reused unchanged)",
            "patients_per_split": {name: len(members) for name, members in splits.items()},
            "by_grade_per_split": {
                name: {
                    str(g): sum(1 for p in members if patient_grade[p] == g)
                    for g in sorted(DECLARED_GRADES)
                }
                for name, members in splits.items()
            },
        },
        "segmentation_exposure": {
            "available": exposure_available,
            "definition": (
                "patient has >=1 study whose `BraTS21 ID` is in the deployed "
                "segmentation U-Net's own train or validation split"
            ),
            "exposed_patients": len(exposed_patients) if exposure_available else None,
            "exposed_patients_by_grade": (
                {
                    str(g): sum(1 for p in exposed_patients if patient_grade[p] == g)
                    for g in sorted(DECLARED_GRADES)
                    if any(patient_grade[p] == g for p in exposed_patients)
                }
                if exposure_available
                else None
            ),
            "confound_warning": (
                "Exposure is perfectly correlated with the positive class: every "
                "exposed patient is grade 4, and no grade-2 or grade-3 patient is "
                "exposed. Exposure-stratified results therefore cannot be read as "
                "an independent measurement of segmentation-exposure effect."
            ),
        },
        "paths_resolved": False,
        "paths_unresolved_reason": (
            "UCSF-PDGM imaging is not accessible on this host (142 GB single "
            "Aspera Faspex package, no per-subject selection, 17 GB free disk), "
            "and the per-sequence filename pattern inside the package is not "
            "verified from a primary source. Both are recorded as stop "
            "conditions rather than assumed."
        ),
        "inputs": {
            "metadata": {
                "name": metadata.name,
                "sha256": sha256_file(metadata),
            },
            "seg_train_cases": _input_record(seg_train),
            "seg_val_cases": _input_record(seg_val),
        },
    }
    return rows_out, provenance


def _input_record(path: pathlib.Path | None) -> dict | None:
    if path is None:
        return None
    return {"name": path.name, "sha256": sha256_file(path)}


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serialise(rows: list[dict]) -> str:
    """Render the manifest CSV deterministically (LF endings, fixed column order)."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def content_hash(rows: list[dict]) -> str:
    """The lock hash: SHA-256 of the serialised manifest CSV."""
    return hashlib.sha256(serialise(rows).encode("utf-8")).hexdigest()


def write(
    rows: list[dict],
    provenance: dict,
    out_dir: pathlib.Path,
    approve_change: str | None = None,
) -> dict:
    """Write the manifest and its lock file, refusing a silent content change."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "grade_manifest.csv"
    lock_path = out_dir / "grade_manifest.lock.json"

    digest = content_hash(rows)

    if lock_path.exists():
        previous = json.loads(lock_path.read_text())
        if previous.get("content_sha256") != digest and not approve_change:
            raise ManifestLockError(
                "the derived manifest differs from the locked one.\n"
                f"  locked   : {previous.get('content_sha256')}\n"
                f"  derived  : {digest}\n"
                "The frozen manifest may not change silently. Re-run with "
                "--approve-change '<reason>' to record an explicit amendment."
            )

    lock = {
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "content_sha256": digest,
        "manifest_file": csv_path.name,
        "rows": len(rows),
        **provenance,
    }
    if approve_change:
        history = []
        if lock_path.exists():
            previous = json.loads(lock_path.read_text())
            history = previous.get("amendments", [])
            history.append(
                {
                    "amended_utc": lock["locked_utc"],
                    "previous_content_sha256": previous.get("content_sha256"),
                    "reason": approve_change,
                }
            )
        lock["amendments"] = history

    csv_path.write_text(serialise(rows))
    lock_path.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def load(out_dir: pathlib.Path) -> tuple[list[dict], dict]:
    """Read a written manifest back, verifying it against its lock file."""
    csv_path = out_dir / "grade_manifest.csv"
    lock_path = out_dir / "grade_manifest.lock.json"
    lock = json.loads(lock_path.read_text())
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ManifestLockError(
                f"manifest columns {reader.fieldnames} do not match the frozen "
                f"contract {COLUMNS}"
            )
        rows = [dict(row) for row in reader]
    for row in rows:
        row["original_who_grade"] = int(row["original_who_grade"])
        row["binary_grade"] = int(row["binary_grade"])
    digest = content_hash(rows)
    if digest != lock["content_sha256"]:
        raise ManifestLockError(
            f"manifest content hash {digest} does not match the lock file's "
            f"{lock['content_sha256']} — the manifest was edited after locking"
        )
    return rows, lock


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metadata", required=True, type=pathlib.Path)
    parser.add_argument("--seg-train-cases", type=pathlib.Path)
    parser.add_argument("--seg-val-cases", type=pathlib.Path)
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "docs",
    )
    parser.add_argument(
        "--approve-change",
        metavar="REASON",
        help="explicitly authorise overwriting a locked manifest whose content changed",
    )
    args = parser.parse_args()

    rows, provenance = build_rows(args.metadata, args.seg_train_cases, args.seg_val_cases)
    lock = write(rows, provenance, args.out_dir, args.approve_change)

    counts = provenance["counts"]
    print(f"rows (studies) {counts['studies']} -> patients {counts['patients']}")
    print(f"patients by grade: {counts['patients_by_grade']}")
    print(f"binary: {counts['patients_binary']}")
    for name, n in provenance["split"]["patients_per_split"].items():
        print(f"  {name:<5} n={n:>3} by_grade={provenance['split']['by_grade_per_split'][name]}")
    exposure = provenance["segmentation_exposure"]
    if exposure["available"]:
        print(
            f"exposure: {exposure['exposed_patients']} exposed, "
            f"by grade {exposure['exposed_patients_by_grade']}"
        )
    else:
        print("exposure: NOT COMPUTED (segmentation split files not supplied)")
    print(f"paths_resolved: {provenance['paths_resolved']}")
    print(f"content_sha256: {lock['content_sha256']}")
    print(f"wrote {args.out_dir / 'grade_manifest.csv'}")
    print(f"wrote {args.out_dir / 'grade_manifest.lock.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
