"""Label and leakage audit for the WHO-grade research pipeline.

This is the Phase 1-3 verification step, and it is the *only* code that exists
for the grade task. There is no grade model, no grade training loop and no grade
checkpoint in this repository — see ``docs/grade_dataset_comparison.md``.

What it does
------------
Reads the UCSF-PDGM metadata file exactly as TCIA publishes it and derives,
without inventing anything:

* study -> patient collapsing (the 6 follow-up scans are the same 6 people
  under a second ID);
* per-patient and per-study WHO CNS 2021 grade counts;
* grade x integrated diagnosis and grade x IDH cross-tabs, which is what shows
  that grade 4 is not a synonym for glioblastoma and not a proxy for IDH;
* the projected patient-level train/val/test split, using the *released*
  classifier's splitting functions unchanged;
* optionally, how many of these patients the deployed segmentation U-Net was
  trained or validated on, via the dataset's own ``BraTS21 ID`` column.

What it deliberately does not do
--------------------------------
Download anything, import torch, touch a model, or write into ``models/``. It
reads one CSV and writes one JSON.

Usage
-----
    python training/grade/audit_grade_labels.py \
        --metadata /path/to/UCSF-PDGM-metadata_v5.csv \
        [--seg-train-cases /path/to/train_cases.csv] \
        [--seg-val-cases   /path/to/val_cases.csv] \
        [--out docs/grade_dataset_label_audit.json]

The metadata file is a direct download from the collection page:
https://www.cancerimagingarchive.net/wp-content/uploads/UCSF-PDGM-metadata_v5.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import re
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

# The grades the dataset glossary declares. A value outside this set means the
# file changed and the audit must stop rather than guess.
DECLARED_GRADES = {2, 3, 4}

# ``UCSF-PDGM-0429_FU003d`` is a follow-up scan of ``UCSF-PDGM-0429``: the same
# person, released under two study IDs. Splitting on the study ID would put one
# patient in two partitions.
PATIENT_ID = re.compile(r"^UCSF-PDGM-0*(\d+)(?:_FU(\d+)d)?$")


class MetadataError(ValueError):
    """The metadata file is not shaped the way this audit requires."""


def patient_of(study_id: str) -> str:
    match = PATIENT_ID.match(study_id.strip())
    if match is None:
        raise MetadataError(f"unrecognised study ID {study_id!r}")
    return f"UCSF-PDGM-P{int(match.group(1)):04d}"


def read_studies(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(handle)]
    required = {"ID", "WHO CNS Grade", "Final pathologic diagnosis (WHO 2021)", "IDH"}
    missing = required - set(rows[0] if rows else {})
    if missing:
        raise MetadataError(f"metadata is missing column(s): {sorted(missing)}")
    return rows


def read_case_ids(path: pathlib.Path | None) -> set[str]:
    if path is None:
        return set()
    ids = {line.strip() for line in path.read_text().splitlines()}
    return {i for i in ids if i and i != "case_id"}


def counter(pairs) -> dict[str, int]:
    return {str(k): v for k, v in sorted(collections.Counter(pairs).items())}


def audit(
    metadata: pathlib.Path,
    seg_train: pathlib.Path | None,
    seg_val: pathlib.Path | None,
) -> dict:
    studies = read_studies(metadata)

    grades_seen = {int(r["WHO CNS Grade"]) for r in studies if r["WHO CNS Grade"]}
    blank = [r["ID"] for r in studies if not r["WHO CNS Grade"]]
    if blank:
        raise MetadataError(f"{len(blank)} study/studies have no grade: {blank[:5]}")
    if not grades_seen <= DECLARED_GRADES:
        raise MetadataError(
            f"grades {sorted(grades_seen - DECLARED_GRADES)} are outside the "
            f"glossary's declared values {sorted(DECLARED_GRADES)}"
        )

    by_patient: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for row in studies:
        by_patient[patient_of(row["ID"])].append(row)

    inconsistent = {
        pid: sorted({r["WHO CNS Grade"] for r in rows})
        for pid, rows in by_patient.items()
        if len({r["WHO CNS Grade"] for r in rows}) > 1
    }
    if inconsistent:
        raise MetadataError(f"grade differs between studies of one patient: {inconsistent}")

    patient_grade = {pid: int(rows[0]["WHO CNS Grade"]) for pid, rows in by_patient.items()}
    followups = sorted(r["ID"] for r in studies if "_FU" in r["ID"])

    # Projected split, using the released classifier's functions unchanged.
    # Stratify on the 3-class grade even for the binary task, so that the
    # grade-2 : grade-3 ratio cannot drift between partitions.
    splits = stratified_patient_split({p: g for p, g in patient_grade.items()}, seed=SPLIT_SEED)
    verify_splits(splits, set(patient_grade))
    projected = {
        name: {
            "patients": len(members),
            "by_grade": counter(patient_grade[p] for p in members),
            "binary": {
                "grade_4": sum(1 for p in members if patient_grade[p] == 4),
                "grade_2_3": sum(1 for p in members if patient_grade[p] != 4),
            },
        }
        for name, members in splits.items()
    }

    # Exposure of these patients to the deployed segmentation U-Net, via the
    # dataset's own BraTS 2021 mapping. This leaks mask quality, not labels.
    seg_cases = read_case_ids(seg_train) | read_case_ids(seg_val)
    exposure = None
    if seg_cases:
        exposed = {
            pid
            for pid, rows in by_patient.items()
            if any(r.get("BraTS21 ID") in seg_cases for r in rows)
        }
        exposure = {
            "seg_train_val_cases": len(seg_cases),
            "studies_in_seg_train": sum(1 for r in studies if r.get("BraTS21 ID") in read_case_ids(seg_train)),
            "studies_in_seg_val": sum(1 for r in studies if r.get("BraTS21 ID") in read_case_ids(seg_val)),
            "exposed_patients": len(exposed),
            "exposed_patients_by_grade": counter(patient_grade[p] for p in exposed),
            "unexposed_patients": len(patient_grade) - len(exposed),
            "unexposed_patients_by_grade": counter(
                patient_grade[p] for p in set(patient_grade) - exposed
            ),
        }

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "dataset": "UCSF-PDGM",
            "doi": "10.7937/tcia.bdgf-8v37",
            "licence": "CC BY 4.0",
            "metadata_file": metadata.name,
            "grade_column": "WHO CNS Grade",
            "grading_edition": "WHO CNS 2021 (doi:10.1093/neuonc/noab106)",
            "declared_values": sorted(DECLARED_GRADES),
        },
        "counts": {
            "studies": len(studies),
            "patients": len(by_patient),
            "followup_studies": followups,
            "studies_by_grade": counter(int(r["WHO CNS Grade"]) for r in studies),
            "patients_by_grade": counter(patient_grade.values()),
            "patients_binary": {
                "grade_4": sum(1 for g in patient_grade.values() if g == 4),
                "grade_2_3": sum(1 for g in patient_grade.values() if g != 4),
            },
            "missing_grade": 0,
        },
        "cross_tabs": {
            "grade_x_diagnosis": counter(
                f'{r["WHO CNS Grade"]}|{r["Final pathologic diagnosis (WHO 2021)"]}' for r in studies
            ),
            "grade_x_idh_mutated": counter(
                f'{r["WHO CNS Grade"]}|{"wildtype" if r["IDH"] == "wildtype" else "mutant"}'
                for r in studies
            ),
        },
        "projected_split": {
            "unit": "patient",
            "fractions": SPLIT_FRACTIONS,
            "seed": SPLIT_SEED,
            "stratified_on": "WHO CNS Grade (2/3/4); binary target derived",
            "splits": projected,
        },
        "segmentation_model_exposure": exposure,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metadata", required=True, type=pathlib.Path)
    parser.add_argument("--seg-train-cases", type=pathlib.Path)
    parser.add_argument("--seg-val-cases", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()

    report = audit(args.metadata, args.seg_train_cases, args.seg_val_cases)

    counts = report["counts"]
    print(f"studies {counts['studies']} -> patients {counts['patients']} "
          f"({len(counts['followup_studies'])} follow-up studies collapsed)")
    print(f"patients by grade: {counts['patients_by_grade']}")
    print(f"binary: {counts['patients_binary']}")
    for name, split in report["projected_split"]["splits"].items():
        print(f"  {name:<5} n={split['patients']:>3} by_grade={split['by_grade']} binary={split['binary']}")
    if report["segmentation_model_exposure"]:
        exposure = report["segmentation_model_exposure"]
        print(f"segmentation-U-Net exposure: {exposure['exposed_patients']} patients, "
              f"grades {exposure['exposed_patients_by_grade']}")

    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
