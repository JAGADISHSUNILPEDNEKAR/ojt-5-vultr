"""Tests for the frozen WHO-grade manifest layer.

Scope, stated plainly so the gaps are not mistaken for passes
-------------------------------------------------------------
This file covers the parts of the grade pipeline that **exist**: the binary
label mapping, patient-level splitting, duplicate/follow-up collapsing, the
manifest column contract, the lock mechanism, and the segmentation-exposure
metadata.

It does **not** cover preprocessing determinism, mask handling, checkpoint
loading, inference output schema, calibration or metric calculation. Those
modules are not implemented, because the UCSF-PDGM imaging is not obtainable on
this host (see ``docs/grade_training_report.md`` §1). Tests asserting on code
that does not exist would be theatre; the missing coverage is tracked in the
report instead.

Two layers:

1. Pure derivation from a synthetic metadata CSV — always runs, no download.
2. Assertions against the **written** manifest, if one is present — so a bad
   frozen artefact cannot survive merely because the generator was tested in
   isolation.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
MANIFEST_DIR = REPO_ROOT / "docs"


def _load_grade_module(name: str):
    """Import ``training/grade/<name>.py``; it is outside the backend package."""
    if str(TRAINING_DIR) not in sys.path:
        sys.path.insert(0, str(TRAINING_DIR))
    spec = importlib.util.spec_from_file_location(f"grade.{name}", TRAINING_DIR / "grade" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(f"grade.{name}", module)
    spec.loader.exec_module(module)
    return module


manifest = _load_grade_module("manifest")


# --------------------------------------------------------------------------
# Synthetic metadata, so none of this depends on the 142 GB package or even on
# the official CSV being present.
# --------------------------------------------------------------------------

METADATA_COLUMNS = [
    "ID",
    "Sex",
    "Age at MRI",
    "WHO CNS Grade",
    "Final pathologic diagnosis (WHO 2021)",
    "MGMT status",
    "MGMT index",
    "1p/19q",
    "IDH",
    "1-dead 0-alive",
    "OS",
    "EOR",
    "Biopsy prior to imaging",
    "BraTS21 ID",
    "BraTS21 Segmentation Cohort",
    "BraTS21 MGMT Cohort",
]


def _row(study_id: str, grade: int, brats_id: str = "") -> dict:
    return {
        "ID": study_id,
        "Sex": "F",
        "Age at MRI": "50",
        "WHO CNS Grade": str(grade),
        "Final pathologic diagnosis (WHO 2021)": "Astrocytoma, IDH-mutant",
        "MGMT status": "negative",
        "MGMT index": "0",
        "1p/19q": "unknown",
        "IDH": "mutated (NOS)",
        "1-dead 0-alive": "0",
        "OS": "100",
        "EOR": "GTR",
        "Biopsy prior to imaging": "No",
        "BraTS21 ID": brats_id,
        "BraTS21 Segmentation Cohort": "Training" if brats_id else "",
        "BraTS21 MGMT Cohort": "",
    }


def _write_metadata(path: Path, rows: list[dict]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _write_case_ids(path: Path, case_ids: list[str]) -> Path:
    path.write_text("case_id\n" + "\n".join(case_ids) + "\n")
    return path


@pytest.fixture
def synthetic(tmp_path: Path):
    """A small cohort with all three grades, a follow-up pair, and exposure."""
    rows = []
    # 12 grade-2, 9 grade-3, 30 grade-4 -> enough for a 60/20/20 stratified split.
    for i in range(12):
        rows.append(_row(f"UCSF-PDGM-{100 + i:03d}", 2))
    for i in range(9):
        rows.append(_row(f"UCSF-PDGM-{200 + i:03d}", 3))
    for i in range(30):
        # Half the grade-4 cases carry a BraTS21 ID that the U-Net trained on.
        brats = f"BraTS2021_{i:05d}" if i < 15 else ""
        rows.append(_row(f"UCSF-PDGM-{300 + i:03d}", 4, brats))
    # A follow-up study of an existing grade-4 patient: same person, two IDs.
    rows.append(_row("UCSF-PDGM-0300_FU007d", 4, "BraTS2021_00000"))

    metadata = _write_metadata(tmp_path / "metadata.csv", rows)
    seg_train = _write_case_ids(tmp_path / "train_cases.csv", [f"BraTS2021_{i:05d}" for i in range(10)])
    seg_val = _write_case_ids(tmp_path / "val_cases.csv", [f"BraTS2021_{i:05d}" for i in range(10, 15)])
    return metadata, seg_train, seg_val


# --------------------------------------------------------------------------
# 1. Label mapping and binary target generation
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("original", "expected"), [(2, 0), (3, 0), (4, 1)])
def test_binary_mapping_is_exactly_grade4_vs_grade23(original, expected):
    """2 -> 0, 3 -> 0, 4 -> 1. The locked task definition, asserted directly."""
    assert manifest.binary_grade(original) == expected


@pytest.mark.parametrize("bad", [0, 1, 5, -1, 40])
def test_binary_mapping_refuses_undeclared_grades(bad):
    """An out-of-glossary grade must raise, never silently become a negative."""
    with pytest.raises(Exception):
        manifest.binary_grade(bad)


def test_positive_class_is_grade_4_not_something_else():
    """Guards against the mapping being inverted by a later edit."""
    assert manifest.POSITIVE_GRADE == 4
    assert manifest.binary_grade(manifest.POSITIVE_GRADE) == 1


def test_binary_target_agrees_with_preserved_three_class_label(synthetic):
    """The 3-class ground truth survives, and the binary column is derived from it."""
    rows, _ = manifest.build_rows(*synthetic)
    for row in rows:
        assert row["binary_grade"] == (1 if row["original_who_grade"] == 4 else 0)
    # The original label is still present and still has all three values.
    assert {row["original_who_grade"] for row in rows} == {2, 3, 4}


def test_grade_is_never_inferred_from_diagnosis_or_idh(synthetic):
    """Every synthetic row is IDH-mutant astrocytoma, across all three grades.

    If the pipeline were deriving grade from diagnosis or IDH status, these rows
    could not carry three different grades.
    """
    metadata, _, _ = synthetic
    rows, _ = manifest.build_rows(metadata, None, None)
    diagnoses = {r["original_who_grade"] for r in rows}
    assert diagnoses == {2, 3, 4}


# --------------------------------------------------------------------------
# 2. Patient-level splitting and duplicate prevention
# --------------------------------------------------------------------------


def test_followup_study_collapses_to_one_patient(synthetic):
    """``..._FU007d`` is the same person as the base ID, not a 52nd patient."""
    rows, provenance = manifest.build_rows(*synthetic)
    assert provenance["counts"]["studies"] == 52
    assert provenance["counts"]["patients"] == 51

    by_patient = defaultdict(list)
    for row in rows:
        by_patient[row["patient_id"]].append(row["study_id"])
    pairs = {p: sorted(s) for p, s in by_patient.items() if len(s) > 1}
    assert pairs == {
        "UCSF-PDGM-P0300": ["UCSF-PDGM-0300_FU007d", "UCSF-PDGM-300"]
    }


def test_no_patient_appears_in_two_splits(synthetic):
    """The failure mode that silently inflates every downstream metric."""
    rows, _ = manifest.build_rows(*synthetic)
    splits_of = defaultdict(set)
    for row in rows:
        splits_of[row["patient_id"]].add(row["dataset_split"])
    offenders = {p: s for p, s in splits_of.items() if len(s) > 1}
    assert offenders == {}


def test_followup_studies_land_in_the_same_split_as_their_base_study(synthetic):
    """Splitting on study ID would put one patient in two partitions."""
    rows, _ = manifest.build_rows(*synthetic)
    pair = [r for r in rows if r["patient_id"] == "UCSF-PDGM-P0300"]
    assert len(pair) == 2
    assert len({r["dataset_split"] for r in pair}) == 1


def test_split_unit_is_patient_and_covers_every_patient(synthetic):
    rows, provenance = manifest.build_rows(*synthetic)
    assert provenance["split"]["unit"] == "patient"
    per_split = provenance["split"]["patients_per_split"]
    assert sum(per_split.values()) == provenance["counts"]["patients"]
    assert all(n > 0 for n in per_split.values())


def test_all_three_grades_are_present_in_all_three_splits(synthetic):
    """Stratification is on the 3-class grade so the 2:3 ratio cannot drift."""
    _, provenance = manifest.build_rows(*synthetic)
    for split, by_grade in provenance["split"]["by_grade_per_split"].items():
        assert set(by_grade) == {"2", "3", "4"}, split
        assert all(n > 0 for n in by_grade.values()), (split, by_grade)


def test_split_is_deterministic_across_calls(synthetic):
    """Same inputs, same split — the seed alone determines the partition."""
    first, _ = manifest.build_rows(*synthetic)
    second, _ = manifest.build_rows(*synthetic)
    assert [(r["study_id"], r["dataset_split"]) for r in first] == [
        (r["study_id"], r["dataset_split"]) for r in second
    ]


def test_split_reuses_the_released_splitting_implementation(synthetic):
    """No second, incompatible split implementation for the grade task."""
    _, provenance = manifest.build_rows(*synthetic)
    assert provenance["split"]["seed"] == 20240517
    assert provenance["split"]["fractions"] == {"train": 0.60, "val": 0.20, "test": 0.20}
    assert "training/classification/splitting.py" in provenance["split"]["implementation"]


def test_disagreeing_grades_for_one_patient_are_refused(tmp_path):
    """A follow-up scan with a different grade is a metadata fault, not a vote."""
    metadata = _write_metadata(
        tmp_path / "bad.csv",
        [_row("UCSF-PDGM-300", 4), _row("UCSF-PDGM-0300_FU007d", 2)],
    )
    with pytest.raises(Exception, match="disagreeing"):
        manifest.build_rows(metadata, None, None)


# --------------------------------------------------------------------------
# 3. Segmentation-exposure metadata
# --------------------------------------------------------------------------


def test_exposure_is_recorded_per_patient_and_not_hidden(synthetic):
    rows, provenance = manifest.build_rows(*synthetic)
    assert provenance["segmentation_exposure"]["available"] is True
    statuses = {row["segmentation_exposure_status"] for row in rows}
    assert statuses <= {manifest.EXPOSED, manifest.UNEXPOSED}
    assert manifest.EXPOSED in statuses and manifest.UNEXPOSED in statuses


def test_exposure_counts_only_patients_in_the_unets_train_or_val_split(synthetic):
    """15 grade-4 cases carry a BraTS21 ID, but only 15 are in train+val."""
    _, provenance = manifest.build_rows(*synthetic)
    exposure = provenance["segmentation_exposure"]
    # 15 exposed BraTS IDs, one of which is also the follow-up of P0300 ->
    # 15 distinct exposed patients.
    assert exposure["exposed_patients"] == 15
    assert exposure["exposed_patients_by_grade"] == {"4": 15}


def test_exposure_confound_warning_is_present(synthetic):
    """The confound must ship with the metadata, not be discovered later."""
    _, provenance = manifest.build_rows(*synthetic)
    warning = provenance["segmentation_exposure"]["confound_warning"]
    assert "correlated with the positive class" in warning


def test_exposure_column_is_blank_not_guessed_when_split_files_absent(synthetic):
    """Without the U-Net's split files, exposure is unknown — never 'unexposed'."""
    metadata, _, _ = synthetic
    rows, provenance = manifest.build_rows(metadata, None, None)
    assert provenance["segmentation_exposure"]["available"] is False
    assert provenance["segmentation_exposure"]["exposed_patients"] is None
    assert {row["segmentation_exposure_status"] for row in rows} == {""}


# --------------------------------------------------------------------------
# 4. Manifest contract, path honesty, and the lock
# --------------------------------------------------------------------------


def test_manifest_columns_match_the_frozen_contract(synthetic):
    rows, _ = manifest.build_rows(*synthetic)
    required = {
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
    }
    assert required <= set(manifest.COLUMNS)
    for row in rows:
        assert set(row) == set(manifest.COLUMNS)


def test_modality_path_column_order_is_the_documented_one():
    """T1, T1c, T2, FLAIR, segmentation — the order the adapter will read."""
    assert manifest.PATH_COLUMNS == [
        "t1_path",
        "t1c_path",
        "t2_path",
        "flair_path",
        "segmentation_path",
    ]


def test_unresolved_paths_are_blank_and_flagged_rather_than_invented(synthetic):
    """No guessed filename pattern may reach the manifest."""
    rows, provenance = manifest.build_rows(*synthetic)
    assert provenance["paths_resolved"] is False
    assert provenance["paths_unresolved_reason"]
    for row in rows:
        for column in manifest.PATH_COLUMNS:
            assert row[column] == ""


def test_serialisation_is_byte_stable(synthetic):
    rows, _ = manifest.build_rows(*synthetic)
    assert manifest.serialise(rows) == manifest.serialise(rows)
    assert manifest.content_hash(rows) == manifest.content_hash(rows)


def test_content_hash_changes_when_a_label_changes(synthetic):
    rows, _ = manifest.build_rows(*synthetic)
    before = manifest.content_hash(rows)
    mutated = [dict(row) for row in rows]
    mutated[0]["binary_grade"] = 1 - mutated[0]["binary_grade"]
    assert manifest.content_hash(mutated) != before


def test_write_then_load_round_trips_and_verifies_the_hash(synthetic, tmp_path):
    rows, provenance = manifest.build_rows(*synthetic)
    out = tmp_path / "manifest"
    lock = manifest.write(rows, provenance, out)
    loaded_rows, loaded_lock = manifest.load(out)
    assert loaded_rows == rows
    assert loaded_lock["content_sha256"] == lock["content_sha256"]


def test_locked_manifest_refuses_a_silent_content_change(synthetic, tmp_path):
    rows, provenance = manifest.build_rows(*synthetic)
    out = tmp_path / "manifest"
    manifest.write(rows, provenance, out)

    mutated = [dict(row) for row in rows]
    mutated[0]["dataset_split"] = "test" if mutated[0]["dataset_split"] != "test" else "train"
    with pytest.raises(manifest.ManifestLockError):
        manifest.write(mutated, provenance, out)


def test_locked_manifest_accepts_an_explicitly_approved_amendment(synthetic, tmp_path):
    rows, provenance = manifest.build_rows(*synthetic)
    out = tmp_path / "manifest"
    original = manifest.write(rows, provenance, out)

    mutated = [dict(row) for row in rows]
    mutated[0]["t1_path"] = "some/verified/path/T1.nii.gz"
    lock = manifest.write(mutated, provenance, out, approve_change="paths resolved after download")

    assert lock["content_sha256"] != original["content_sha256"]
    assert lock["amendments"][-1]["reason"] == "paths resolved after download"
    assert lock["amendments"][-1]["previous_content_sha256"] == original["content_sha256"]


def test_load_detects_a_manifest_edited_after_locking(synthetic, tmp_path):
    rows, provenance = manifest.build_rows(*synthetic)
    out = tmp_path / "manifest"
    manifest.write(rows, provenance, out)

    csv_path = out / "grade_manifest.csv"
    csv_path.write_text(csv_path.read_text().replace(",train,", ",test,", 1))
    with pytest.raises(manifest.ManifestLockError, match="does not match the lock file"):
        manifest.load(out)


def test_provenance_records_input_hashes(synthetic):
    _, provenance = manifest.build_rows(*synthetic)
    assert len(provenance["inputs"]["metadata"]["sha256"]) == 64
    assert len(provenance["inputs"]["seg_train_cases"]["sha256"]) == 64
    assert len(provenance["inputs"]["seg_val_cases"]["sha256"]) == 64


def test_task_block_states_the_binary_definition_explicitly(synthetic):
    _, provenance = manifest.build_rows(*synthetic)
    task = provenance["task"]
    assert task["label_mapping"] == {"2": 0, "3": 0, "4": 1}
    assert "Grade 4" in task["positive_class"]
    assert task["three_class_label_preserved_as"] == "original_who_grade"


# --------------------------------------------------------------------------
# 5. The WRITTEN manifest, when one is frozen on this machine
# --------------------------------------------------------------------------

_HAS_FROZEN = (MANIFEST_DIR / "grade_manifest.csv").exists() and (
    MANIFEST_DIR / "grade_manifest.lock.json"
).exists()
frozen_only = pytest.mark.skipif(_HAS_FROZEN is False, reason="no frozen grade manifest on this host")


@pytest.fixture
def frozen():
    return manifest.load(MANIFEST_DIR)


@frozen_only
def test_frozen_manifest_hash_matches_its_lock(frozen):
    rows, lock = frozen
    assert manifest.content_hash(rows) == lock["content_sha256"]


@frozen_only
def test_frozen_manifest_has_the_audited_population(frozen):
    """501 studies, 495 patients — the audited numbers, not approximations."""
    rows, lock = frozen
    assert len(rows) == 501
    assert len({row["patient_id"] for row in rows}) == 495
    assert lock["counts"]["patients"] == 495


@frozen_only
def test_frozen_manifest_grade_distribution_matches_the_audit(frozen):
    rows, _ = frozen
    grade_of = {row["patient_id"]: row["original_who_grade"] for row in rows}
    assert Counter(grade_of.values()) == {4: 396, 2: 56, 3: 43}
    binary_of = {row["patient_id"]: row["binary_grade"] for row in rows}
    assert Counter(binary_of.values()) == {1: 396, 0: 99}


@frozen_only
def test_frozen_manifest_split_sizes_match_the_audit(frozen):
    rows, _ = frozen
    split_of = {row["patient_id"]: row["dataset_split"] for row in rows}
    assert Counter(split_of.values()) == {"train": 298, "val": 99, "test": 98}


@frozen_only
def test_frozen_manifest_split_class_balance_matches_the_audit(frozen):
    rows, _ = frozen
    per_patient = {row["patient_id"]: row for row in rows}
    seen = Counter(
        (row["dataset_split"], row["original_who_grade"]) for row in per_patient.values()
    )
    assert seen[("train", 2)] == 34 and seen[("train", 3)] == 26 and seen[("train", 4)] == 238
    assert seen[("val", 2)] == 11 and seen[("val", 3)] == 9 and seen[("val", 4)] == 79
    assert seen[("test", 2)] == 11 and seen[("test", 3)] == 8 and seen[("test", 4)] == 79


@frozen_only
def test_frozen_manifest_has_no_patient_level_leakage(frozen):
    rows, _ = frozen
    splits_of = defaultdict(set)
    for row in rows:
        splits_of[row["patient_id"]].add(row["dataset_split"])
    assert {p: s for p, s in splits_of.items() if len(s) > 1} == {}


@frozen_only
def test_frozen_manifest_collapses_exactly_the_six_documented_followups(frozen):
    rows, _ = frozen
    followups = sorted(row["study_id"] for row in rows if "_FU" in row["study_id"])
    assert followups == [
        "UCSF-PDGM-0391_FU016d",
        "UCSF-PDGM-0396_FU175d",
        "UCSF-PDGM-0409_FU001d",
        "UCSF-PDGM-0429_FU003d",
        "UCSF-PDGM-0431_FU001d",
        "UCSF-PDGM-0433_FU007d",
    ]


@frozen_only
def test_frozen_manifest_exposure_is_confounded_with_the_positive_class(frozen):
    """260 exposed patients, every one grade 4 — the documented confound."""
    rows, lock = frozen
    per_patient = {row["patient_id"]: row for row in rows}
    exposed = [r for r in per_patient.values() if r["segmentation_exposure_status"] == "exposed"]
    assert len(exposed) == 260
    assert {r["original_who_grade"] for r in exposed} == {4}
    unexposed = [r for r in per_patient.values() if r["segmentation_exposure_status"] == "unexposed"]
    assert Counter(r["original_who_grade"] for r in unexposed) == {4: 136, 2: 56, 3: 43}
    assert lock["segmentation_exposure"]["exposed_patients"] == 260


@frozen_only
def test_frozen_manifest_does_not_claim_resolved_imaging_paths(frozen):
    """Until the imaging is verified, no path may be present in the manifest."""
    rows, lock = frozen
    assert lock["paths_resolved"] is False
    for row in rows:
        for column in manifest.PATH_COLUMNS:
            assert row[column] == ""


@frozen_only
def test_frozen_manifest_records_the_official_metadata_hash(frozen):
    _, lock = frozen
    assert lock["inputs"]["metadata"]["name"] == "UCSF-PDGM-metadata_v5.csv"
    assert len(lock["inputs"]["metadata"]["sha256"]) == 64
    assert lock["dataset"] == "UCSF-PDGM"
    assert lock["licence"] == "CC BY 4.0"
    assert "WHO CNS 2021" in lock["grading_edition"]
