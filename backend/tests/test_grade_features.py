"""Tests for the WHO-grade feature layer.

Scope, stated plainly so the gaps are not mistaken for passes
-------------------------------------------------------------
This file covers ``training/grade/features.py``: the geometry helpers, the
per-study measurement, the binary label mapping, split handling, the
patient-level uniqueness guarantee, and — first among them — that nothing in
the module can reach the frozen test split.

Everything runs on **synthetic** NIfTI volumes written into ``tmp_path``.
Nothing here needs the UCSF-PDGM package, the external SSD or a network. Where
a generated artefact happens to be present on this host, it is additionally
asserted against, so a bad real table cannot pass merely because the generator
was tested in isolation.

It does **not** verify that the features are clinically the right ones. That
is an argument made in ``docs/grade_baseline_results.md``, not a property a
test can check.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
DOCS_DIR = REPO_ROOT / "docs"


def _load_grade_module(name: str):
    """Import ``training/grade/<name>.py``; it is outside the backend package."""
    if str(TRAINING_DIR) not in sys.path:
        sys.path.insert(0, str(TRAINING_DIR))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    spec = importlib.util.spec_from_file_location(
        f"grade.{name}", TRAINING_DIR / "grade" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(f"grade.{name}", module)
    spec.loader.exec_module(module)
    return module


features = _load_grade_module("features")
manifest_module = _load_grade_module("manifest")


# --------------------------------------------------------------------------
# Synthetic study builder
# --------------------------------------------------------------------------

SHAPE = (48, 48, 40)


def _write_study(
    directory: Path,
    study: str,
    *,
    ncr_voxels: int = 3,
    et_voxels: int = 3,
    ed_voxels: int = 4,
    seed: int = 0,
) -> dict:
    """Write one synthetic study with a known compartment geometry.

    The brain is a filled box so every modality shares one skull-strip mask,
    exactly as the delivered data does. Compartments are contiguous slabs so
    their voxel counts are known in advance and the assertions can be exact
    rather than approximate.
    """
    import nibabel as nib

    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    affine = np.eye(4)

    brain = np.zeros(SHAPE, dtype=bool)
    brain[4:44, 4:44, 4:36] = True

    segmentation = np.zeros(SHAPE, dtype=np.uint8)
    cursor = 10
    for label, count in ((1, ncr_voxels), (2, ed_voxels), (4, et_voxels)):
        for _ in range(count):
            segmentation[20, 20, cursor] = label
            cursor += 1

    written = {}
    nib.save(
        nib.Nifti1Image(segmentation, affine),
        directory / f"{study}_tumor_segmentation.nii.gz",
    )
    written["segmentation"] = directory / f"{study}_tumor_segmentation.nii.gz"
    for contrast in ("T1", "T1c", "T2", "FLAIR"):
        volume = np.zeros(SHAPE, dtype=np.float32)
        volume[brain] = 100.0 + rng.normal(0, 1.0, size=int(brain.sum()))
        if contrast == "T1c":
            volume[segmentation == 4] = 260.0
        nib.save(nib.Nifti1Image(volume, affine), directory / f"{study}_{contrast}.nii.gz")
        written[contrast.lower()] = directory / f"{study}_{contrast}.nii.gz"
    return written


# --------------------------------------------------------------------------
# The frozen test split
# --------------------------------------------------------------------------


def test_load_rows_refuses_to_be_asked_for_the_test_split(tmp_path):
    manifest = tmp_path / "resolved.csv"
    manifest.write_text("patient_id,study_id\n")
    with pytest.raises(features.TestSplitAccessError):
        features.load_rows(manifest, splits=("train", "test"))


def test_extract_split_refuses_the_test_split(tmp_path):
    with pytest.raises(features.TestSplitAccessError):
        features.extract_split([], tmp_path, split="test")


def test_load_rows_drops_test_patients(tmp_path):
    manifest = tmp_path / "resolved.csv"
    rows = [
        ("P1", "S-001", 4, 1, "train"),
        ("P2", "S-002", 2, 0, "val"),
        ("P3", "S-003", 4, 1, "test"),
    ]
    with manifest.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["patient_id", "study_id", "original_who_grade", "binary_grade", "dataset_split"]
        )
        writer.writerows(rows)
    selected = features.load_rows(manifest)
    assert {r["patient_id"] for r in selected} == {"P1", "P2"}
    assert all(r["dataset_split"] != "test" for r in selected)


# --------------------------------------------------------------------------
# Binary label conversion
# --------------------------------------------------------------------------


@pytest.mark.parametrize("grade,expected", [(2, 0), (3, 0), (4, 1)])
def test_binary_label_mapping(grade, expected):
    """2 and 3 -> 0, 4 -> 1. The mapping lives in exactly one place."""
    assert manifest_module.binary_grade(grade) == expected


def test_binary_label_rejects_an_undeclared_grade():
    with pytest.raises(manifest_module.MetadataError):
        manifest_module.binary_grade(1)


def test_original_grade_is_never_discarded():
    """Both the WHO grade and the binary target are table columns."""
    assert "original_who_grade" in features.IDENTITY_COLUMNS
    assert "binary_grade" in features.IDENTITY_COLUMNS


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------


def test_exposed_faces_of_a_cube():
    mask = np.zeros((5, 5, 5), dtype=bool)
    mask[1:4, 1:4, 1:4] = True
    assert features.exposed_faces(mask) == (18, 18, 18)
    assert features.surface_area_mm2(mask, (1.0, 1.0, 1.0)) == pytest.approx(54.0)


def test_surface_area_respects_anisotropic_voxels():
    mask = np.zeros((5, 5, 5), dtype=bool)
    mask[1:4, 1:4, 1:4] = True
    # Faces normal to axis 0 have area zooms[1]*zooms[2] = 2, the others 2 and 1.
    assert features.surface_area_mm2(mask, (1.0, 2.0, 1.0)) == pytest.approx(
        18 * 2.0 + 18 * 1.0 + 18 * 2.0
    )


def test_sphericity_is_one_for_a_sphere_and_below_one_otherwise():
    radius = 10.0
    volume = 4 / 3 * np.pi * radius**3
    area = 4 * np.pi * radius**2
    assert features.sphericity(volume, area) == pytest.approx(1.0)
    assert features.sphericity(27.0, 54.0) < 1.0
    assert features.sphericity(0.0, 0.0) == 0.0


def test_bounding_box_and_centroid():
    mask = np.zeros((10, 10, 10), dtype=bool)
    mask[2:5, 3:9, 0:1] = True
    assert features.bounding_box_extent(mask) == (3, 6, 1)
    assert features.centroid(mask) == pytest.approx((3.0, 5.5, 0.0))


def test_centroid_of_an_empty_mask_is_an_error():
    with pytest.raises(features.FeatureError):
        features.centroid(np.zeros((4, 4, 4), dtype=bool))


def test_bilateral_fraction_is_zero_when_unilateral_and_half_when_split():
    mask = np.zeros((10, 4, 4), dtype=bool)
    mask[0:4] = True
    assert features.bilateral_fraction(mask, midline_index=6.0) == 0.0
    mask = np.zeros((10, 4, 4), dtype=bool)
    mask[3:7] = True
    assert features.bilateral_fraction(mask, midline_index=5.0) == pytest.approx(0.5)


def test_safe_ratio_returns_the_declared_constant_when_undefined():
    assert features.safe_ratio(1.0, 0.0) == 0.0
    assert features.safe_ratio(1.0, 0.0, when_undefined=1.0) == 1.0
    assert features.safe_ratio(2.0, 4.0) == 0.5


# --------------------------------------------------------------------------
# Per-study measurement
# --------------------------------------------------------------------------


def test_study_features_measures_the_known_geometry(tmp_path):
    paths = _write_study(tmp_path, "SYN-001", ncr_voxels=3, ed_voxels=4, et_voxels=5)
    values, provenance = features.study_features(paths)

    # 1 mm isotropic, so voxels and mm^3 coincide and mL = voxels / 1000.
    assert provenance["voxel_volume_mm3"] == pytest.approx(1.0)
    assert provenance["voxels"]["whole_tumour"] == 12
    assert provenance["voxels"]["necrotic_core"] == 3
    assert provenance["voxels"]["oedema"] == 4
    assert provenance["voxels"]["enhancing"] == 5

    assert values["log_wt_volume_ml"] == pytest.approx(np.log1p(0.012))
    assert values["et_fraction_wt"] == pytest.approx(5 / 12)
    assert values["ncr_fraction_wt"] == pytest.approx(3 / 12)
    assert values["et_fraction_tc"] == pytest.approx(5 / 8)
    assert values["has_enhancing"] == 1.0
    assert values["has_necrosis"] == 1.0
    # A single column of voxels: no lateral or A-P extent, 12 slices of height.
    assert values["bbox_dim_lr_mm"] == pytest.approx(1.0)
    assert values["bbox_dim_ap_mm"] == pytest.approx(1.0)
    assert values["bbox_dim_si_mm"] == pytest.approx(12.0)
    # T1c was written bright only inside the enhancing compartment.
    assert values["enhancement_p95_wt"] > 1.5


def test_study_features_handles_an_absent_compartment(tmp_path):
    """A tumour with no enhancing compartment is biology, not a broken file."""
    paths = _write_study(tmp_path, "SYN-002", ncr_voxels=0, ed_voxels=6, et_voxels=0)
    values, provenance = features.study_features(paths)
    assert provenance["segmentation_labels_present"] == [0, 2]
    assert values["has_enhancing"] == 0.0
    assert values["has_necrosis"] == 0.0
    assert values["et_fraction_wt"] == 0.0
    assert values["et_fraction_tc"] == 0.0  # the documented fallback, not NaN
    assert values["log_et_volume_ml"] == 0.0
    assert np.isfinite(list(values.values())).all()


def test_study_features_rejects_a_label_outside_the_verified_set(tmp_path):
    import nibabel as nib

    paths = _write_study(tmp_path, "SYN-003")
    segmentation = np.asanyarray(nib.load(str(paths["segmentation"])).dataobj).copy()
    segmentation[20, 20, 30] = 3  # label 3 never occurs in this collection
    nib.save(nib.Nifti1Image(segmentation, np.eye(4)), paths["segmentation"])
    with pytest.raises(features.FeatureError, match="outside the verified"):
        features.study_features(paths)


def test_study_features_rejects_an_empty_segmentation(tmp_path):
    paths = _write_study(tmp_path, "SYN-004", ncr_voxels=0, ed_voxels=0, et_voxels=0)
    with pytest.raises(features.FeatureError, match="empty"):
        features.study_features(paths)


def test_study_features_rejects_a_mismatched_modality_shape(tmp_path):
    import nibabel as nib

    paths = _write_study(tmp_path, "SYN-005")
    nib.save(nib.Nifti1Image(np.ones((8, 8, 8), dtype=np.float32), np.eye(4)), paths["t2"])
    with pytest.raises(features.FeatureError, match="shape"):
        features.study_features(paths)


def test_feature_extraction_is_deterministic(tmp_path):
    """Two measurements of one study agree exactly, not approximately."""
    paths = _write_study(tmp_path, "SYN-006", seed=7)
    first, _ = features.study_features(paths)
    second, _ = features.study_features(paths)
    assert first == second


def test_every_catalogued_feature_is_actually_produced(tmp_path):
    paths = _write_study(tmp_path, "SYN-007")
    values, _ = features.study_features(paths)
    declared = set(features.MODEL_FEATURES) | set(features.CONTEXT_FEATURES)
    assert declared.issubset(values)


def test_missing_feature_is_detected(tmp_path, monkeypatch):
    """A catalogue entry with no implementation must fail loudly."""
    monkeypatch.setattr(
        features, "MODEL_FEATURES", features.MODEL_FEATURES + ("never_computed",)
    )
    paths = _write_study(tmp_path, "SYN-008")
    with pytest.raises(features.FeatureError, match="never computed"):
        features.study_features(paths)


# --------------------------------------------------------------------------
# Catalogue integrity
# --------------------------------------------------------------------------


def test_catalogue_entries_carry_the_required_metadata():
    """§6 of the phase brief: every feature declares these seven things."""
    required = {
        "name",
        "role",
        "definition",
        "source",
        "units",
        "normalisation",
        "train_only_fit",
        "interpretation",
    }
    for entry in features.FEATURE_CATALOGUE:
        assert required.issubset(entry), f"{entry['name']} is missing {required - set(entry)}"


def test_no_feature_requires_a_population_statistic():
    """Extraction must be computable from one patient alone, or it can leak."""
    assert all(entry["train_only_fit"] is False for entry in features.FEATURE_CATALOGUE)


def test_every_context_feature_records_why_it_is_excluded():
    for entry in features.FEATURE_CATALOGUE:
        if entry["role"] == "context":
            assert entry.get("excluded_because")


def test_feature_names_are_unique_and_subsets_are_consistent():
    names = [entry["name"] for entry in features.FEATURE_CATALOGUE]
    assert len(names) == len(set(names))
    assert set(features.FEATURE_SUBSETS["all"]) == set(features.MODEL_FEATURES)
    assert set(features.FEATURE_SUBSETS["compartment_free"]).isdisjoint(
        features.FEATURE_SUBSETS["compartment_only"]
    )
    assert set(features.FEATURE_SUBSETS["compartment_free"]) | set(
        features.FEATURE_SUBSETS["compartment_only"]
    ) == set(features.MODEL_FEATURES)


# --------------------------------------------------------------------------
# Patient-level structure
# --------------------------------------------------------------------------


def test_baseline_study_is_the_non_follow_up_one():
    assert (
        features.baseline_study_id(["UCSF-PDGM-0409_FU001d", "UCSF-PDGM-409"])
        == "UCSF-PDGM-409"
    )


def test_baseline_study_refuses_an_ambiguous_patient():
    with pytest.raises(features.FeatureError):
        features.baseline_study_id(["UCSF-PDGM-409", "UCSF-PDGM-410"])
    with pytest.raises(features.FeatureError):
        features.baseline_study_id(["UCSF-PDGM-0409_FU001d"])


def test_check_no_overlap_rejects_a_shared_patient():
    train = [{"patient_id": "P1"}, {"patient_id": "P2"}]
    val = [{"patient_id": "P2"}]
    features.check_no_overlap({"train": train, "val": []})
    with pytest.raises(features.FeatureError, match="both"):
        features.check_no_overlap({"train": train, "val": val})


def test_check_no_overlap_rejects_a_repeated_patient_within_one_split():
    with pytest.raises(features.FeatureError, match="twice"):
        features.check_no_overlap(
            {"train": [{"patient_id": "P1"}, {"patient_id": "P1"}]}
        )


def test_to_arrays_preserves_catalogue_order():
    rows = [
        {name: float(index) for index, name in enumerate(features.MODEL_FEATURES)}
        | {"binary_grade": 1, "patient_id": "P1"}
    ]
    matrix, labels, patients = features.to_arrays(rows)
    assert matrix.shape == (1, len(features.MODEL_FEATURES))
    assert list(matrix[0]) == [float(i) for i in range(len(features.MODEL_FEATURES))]
    assert list(labels) == [1]
    assert patients == ["P1"]


# --------------------------------------------------------------------------
# The generated artefacts, when this host has them
# --------------------------------------------------------------------------


def _experiment_dir() -> Path | None:
    definition = DOCS_DIR / "grade_feature_definition.json"
    if not definition.is_file():
        return None
    return definition.parent


@pytest.mark.skipif(
    not (DOCS_DIR / "grade_feature_definition.json").is_file(),
    reason="feature definition not generated on this host",
)
def test_generated_feature_definition_declares_the_test_split_untouched():
    payload = json.loads((DOCS_DIR / "grade_feature_definition.json").read_text())
    assert payload["test_split_touched"] is False
    assert payload["splits_extracted"] == ["train", "val"]
    assert payload["population_statistics_used_during_extraction"] == "none"
    assert payload["counts"]["train"]["patients"] == 298
    assert payload["counts"]["val"]["patients"] == 99
    assert payload["counts"]["train"]["positive_grade_4"] == 238
    assert payload["counts"]["val"]["positive_grade_4"] == 79
    assert payload["manifest_hash"] == json.loads(
        (DOCS_DIR / "grade_manifest.lock.json").read_text()
    )["content_sha256"]
