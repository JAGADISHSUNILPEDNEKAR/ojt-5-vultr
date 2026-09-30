"""Tests for the WHO-grade data-resolution and preprocessing layer.

Scope, stated plainly so the gaps are not mistaken for passes
-------------------------------------------------------------
This file covers the code added when the UCSF-PDGM imaging became obtainable:
the study-id -> package-folder mapping, the dependency-free NIfTI header
reader, the frozen-manifest guard, the ROI geometry, the intensity
normalisation, slice selection, and end-to-end preprocessing determinism.

Everything here runs on **synthetic** volumes written into ``tmp_path``. None of
it needs the 142 GB package, the external SSD, or a network. Where a real
artefact happens to be present (``docs/grade_data_resolution.json``,
``docs/grade_manifest_resolved.csv``) it is additionally asserted against, so a
bad generated artefact cannot survive merely because the generator was tested
in isolation.

It does **not** cover model architecture, training, calibration or metric
calculation. No grade model exists yet — Phase 21B stops at the verified cache,
by instruction. Tests asserting on code that does not exist would be theatre.
"""

from __future__ import annotations

import importlib.util
import json
import struct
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


resolve_data = _load_grade_module("resolve_data")
preprocess = _load_grade_module("preprocess")


# --------------------------------------------------------------------------
# study_id -> package folder. This mapping is the only place the three-digit
# metadata spelling meets the four-digit package spelling, so it is where a
# silent off-by-one would put a patient's label on another patient's voxels.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("study_id", "expected"),
    [
        ("UCSF-PDGM-004", "UCSF-PDGM-0004"),
        ("UCSF-PDGM-007", "UCSF-PDGM-0007"),
        ("UCSF-PDGM-100", "UCSF-PDGM-0100"),
        ("UCSF-PDGM-541", "UCSF-PDGM-0541"),
        ("UCSF-PDGM-0391_FU016d", "UCSF-PDGM-0391_FU016d"),
        ("UCSF-PDGM-0396_FU175d", "UCSF-PDGM-0396_FU175d"),
        ("UCSF-PDGM-0429_FU003d", "UCSF-PDGM-0429_FU003d"),
    ],
)
def test_package_study_id_maps_known_spellings(study_id, expected):
    assert resolve_data.package_study_id(study_id) == expected


def test_package_study_id_rejects_unknown_shape():
    for bad in ("UCSF-PDGM", "PDGM-004", "UCSF-PDGM-004_FU", "", "UCSF-PDGM-0391_FU16"):
        with pytest.raises(ValueError):
            resolve_data.package_study_id(bad)


def test_package_study_id_is_injective_over_the_frozen_manifest():
    """A collision here would silently merge two studies' imaging."""
    manifest = DOCS_DIR / "grade_manifest.csv"
    if not manifest.is_file():
        pytest.skip("frozen manifest not present")
    import csv

    with manifest.open(encoding="utf-8", newline="") as handle:
        study_ids = [row["study_id"] for row in csv.DictReader(handle)]
    mapped = [resolve_data.package_study_id(s) for s in study_ids]
    assert len(set(mapped)) == len(mapped) == len(set(study_ids))


def test_follow_up_ids_do_not_collide_with_their_base_study():
    """UCSF-PDGM-391 and UCSF-PDGM-0391_FU016d are different studies."""
    base = resolve_data.package_study_id("UCSF-PDGM-391")
    follow_up = resolve_data.package_study_id("UCSF-PDGM-0391_FU016d")
    assert base != follow_up
    assert follow_up.startswith(base)


# --------------------------------------------------------------------------
# NIfTI header reader. Dependency-free on purpose: it runs before any decision
# about whether a file is usable, so it must not need the volume in memory.
# --------------------------------------------------------------------------


def _write_nifti(path: Path, array: np.ndarray, *, voxel=(1.0, 1.0, 1.0)) -> None:
    import nibabel as nib

    affine = np.diag([voxel[0], voxel[1], voxel[2], 1.0])
    nib.save(nib.Nifti1Image(array, affine), str(path))


def test_read_nifti_header_reports_shape_and_magic(tmp_path):
    volume = np.zeros((8, 9, 10), dtype=np.int16)
    path = tmp_path / "vol.nii.gz"
    _write_nifti(path, volume)
    header = resolve_data.read_nifti_header(path)
    assert header["shape"] == (8, 9, 10)
    assert header["magic"] == "n+1"
    assert len(header["affine"]) == 3


def test_read_nifti_header_rejects_non_nifti(tmp_path):
    import gzip

    path = tmp_path / "bogus.nii.gz"
    with gzip.open(path, "wb") as handle:
        handle.write(b"\x00" * 400)
    with pytest.raises(ValueError):
        resolve_data.read_nifti_header(path)


def test_read_nifti_header_rejects_truncated(tmp_path):
    import gzip

    path = tmp_path / "short.nii.gz"
    with gzip.open(path, "wb") as handle:
        handle.write(struct.pack("<i", 348))
    with pytest.raises(ValueError):
        resolve_data.read_nifti_header(path)


# --------------------------------------------------------------------------
# Full-stream integrity. The Aspera transfer of this collection reported
# success while delivering one file corrupted at the correct length with a
# valid NIfTI header, so the header check alone is demonstrably not enough.
# --------------------------------------------------------------------------


def test_check_gzip_integrity_accepts_an_intact_file(tmp_path):
    path = tmp_path / "ok.nii.gz"
    _write_nifti(path, np.zeros((16, 16, 8), dtype=np.int16))
    resolve_data.check_gzip_integrity(path)  # must not raise


def test_check_gzip_integrity_rejects_damage_after_a_valid_header(tmp_path):
    """The exact failure mode seen in this phase: header fine, stream rotten."""
    good = tmp_path / "good.nii.gz"
    _write_nifti(good, np.arange(16 * 16 * 8, dtype=np.int16).reshape(16, 16, 8))
    raw = bytearray(good.read_bytes())

    # Corrupt well past the 348-byte header, inside the deflate stream.
    assert len(raw) > 2000, "test volume must be large enough to corrupt deeply"
    for offset in range(1200, 1600):
        raw[offset] ^= 0xFF
    bad = tmp_path / "bad.nii.gz"
    bad.write_bytes(bytes(raw))

    # The header still reads, which is precisely why this check is needed.
    resolve_data.read_nifti_header(bad)
    with pytest.raises(ValueError, match="gzip stream damaged"):
        resolve_data.check_gzip_integrity(bad)


def test_check_gzip_integrity_rejects_a_truncated_stream(tmp_path):
    good = tmp_path / "good2.nii.gz"
    _write_nifti(good, np.arange(16 * 16 * 8, dtype=np.int16).reshape(16, 16, 8))
    raw = good.read_bytes()
    truncated = tmp_path / "cut.nii.gz"
    truncated.write_bytes(raw[: len(raw) // 2])
    with pytest.raises(ValueError, match="gzip stream damaged"):
        resolve_data.check_gzip_integrity(truncated)


def test_resolution_report_records_that_integrity_was_checked():
    report = _load_json(DOCS_DIR / "grade_data_resolution.json")
    assert report["integrity_check"]["performed"] is True
    assert "decompression" in report["integrity_check"]["method"]


# --------------------------------------------------------------------------
# The frozen manifest guard. The whole point of the lock file is that nothing
# downstream may proceed against a manifest that drifted.
# --------------------------------------------------------------------------


def test_verify_manifest_unchanged_returns_hash_when_matching(tmp_path):
    manifest = tmp_path / "m.csv"
    manifest.write_text("a,b\n1,2\n")
    digest = resolve_data.sha256_file(manifest)
    lock = tmp_path / "m.lock.json"
    lock.write_text(json.dumps({"content_sha256": digest}))
    assert resolve_data.verify_manifest_unchanged(manifest, lock) == digest


def test_verify_manifest_unchanged_refuses_on_drift(tmp_path):
    manifest = tmp_path / "m.csv"
    manifest.write_text("a,b\n1,2\n")
    lock = tmp_path / "m.lock.json"
    lock.write_text(json.dumps({"content_sha256": "0" * 64}))
    with pytest.raises(SystemExit):
        resolve_data.verify_manifest_unchanged(manifest, lock)


def test_frozen_manifest_still_matches_its_lock():
    """Phase 21B must not have altered the frozen manifest."""
    manifest = DOCS_DIR / "grade_manifest.csv"
    lock = DOCS_DIR / "grade_manifest.lock.json"
    if not (manifest.is_file() and lock.is_file()):
        pytest.skip("frozen manifest not present")
    digest = resolve_data.verify_manifest_unchanged(manifest, lock)
    assert digest == json.loads(lock.read_text())["content_sha256"]


# --------------------------------------------------------------------------
# ROI geometry.
# --------------------------------------------------------------------------


def test_tumour_bounding_box_is_inclusive_exclusive():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[3:6, 4:8] = 1
    assert preprocess.tumour_bounding_box(mask) == (3, 6, 4, 8)


def test_tumour_bounding_box_returns_none_when_empty():
    assert preprocess.tumour_bounding_box(np.zeros((5, 5), dtype=np.uint8)) is None


def test_square_context_box_is_square_and_inside_the_image():
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:14, 30:40] = 1
    bbox = preprocess.tumour_bounding_box(mask)
    row0, row1, col0, col1 = preprocess.square_context_box(
        bbox, mask.shape, context_factor=2.8
    )
    assert (row1 - row0) == (col1 - col0)
    assert 0 <= row0 and row1 <= 64
    assert 0 <= col0 and col1 <= 64


def test_square_context_box_never_exceeds_the_image_for_a_huge_factor():
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 1
    bbox = preprocess.tumour_bounding_box(mask)
    row0, row1, col0, col1 = preprocess.square_context_box(
        bbox, mask.shape, context_factor=100.0
    )
    assert (row0, row1, col0, col1) == (0, 32, 0, 32)


def test_square_context_box_keeps_tumour_inside_when_clamped_at_a_border():
    """A tumour at the edge must not be slid out of the crop."""
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[0:6, 0:6] = 1
    bbox = preprocess.tumour_bounding_box(mask)
    row0, row1, col0, col1 = preprocess.square_context_box(
        bbox, mask.shape, context_factor=2.8
    )
    assert row0 <= 0 < 6 <= row1
    assert col0 <= 0 < 6 <= col1


# --------------------------------------------------------------------------
# Intensity normalisation.
# --------------------------------------------------------------------------


def test_normalise_intensity_maps_to_unit_range():
    patch = np.arange(100, dtype=np.float32).reshape(10, 10)
    out = preprocess.normalise_intensity(patch)
    assert out.min() == pytest.approx(0.0)
    assert out.max() == pytest.approx(1.0)


def test_normalise_intensity_maps_constant_patch_to_zeros():
    out = preprocess.normalise_intensity(np.full((4, 4), 7.0, dtype=np.float32))
    assert np.all(out == 0.0)


def test_normalise_intensity_is_scale_invariant():
    """A uint16 clinical slice and a scaled copy must land on the same scale."""
    patch = np.random.default_rng(0).normal(500, 100, (16, 16)).astype(np.float32)
    a = preprocess.normalise_intensity(patch)
    b = preprocess.normalise_intensity(patch * 4.0)
    assert np.allclose(a, b, atol=1e-5)


def test_normalise_intensity_tolerates_nan():
    patch = np.arange(16, dtype=np.float32).reshape(4, 4)
    patch[0, 0] = np.nan
    out = preprocess.normalise_intensity(patch)
    assert np.all(np.isfinite(out))


# --------------------------------------------------------------------------
# Slice selection.
# --------------------------------------------------------------------------


def test_select_slices_skips_slices_below_the_tumour_threshold():
    mask = np.zeros((32, 32, 6), dtype=np.uint8)
    mask[:8, :8, 2] = 1  # 64 voxels, qualifies
    mask[0, 0, 3] = 1  # 1 voxel, does not
    assert preprocess.select_slices(mask, 20) == [2]


def test_select_slices_returns_empty_for_an_empty_mask():
    assert preprocess.select_slices(np.zeros((8, 8, 4), dtype=np.uint8), 20) == []


def test_select_slices_caps_at_max_and_stays_sorted():
    mask = np.zeros((32, 32, 50), dtype=np.uint8)
    mask[:8, :8, :] = 1
    picked = preprocess.select_slices(mask, 20)
    assert len(picked) == 20
    assert picked == sorted(picked)
    assert len(set(picked)) == 20


def test_select_slices_is_deterministic():
    mask = np.zeros((32, 32, 40), dtype=np.uint8)
    mask[:8, :8, 5:35] = 1
    assert preprocess.select_slices(mask, 20) == preprocess.select_slices(mask, 20)


# --------------------------------------------------------------------------
# End-to-end preprocessing on synthetic volumes.
# --------------------------------------------------------------------------


@pytest.fixture
def synthetic_study(tmp_path):
    """Five co-registered volumes with a tumour and BraTS-style labels."""
    rng = np.random.default_rng(1234)
    shape = (48, 48, 20)
    segmentation = np.zeros(shape, dtype=np.uint8)
    segmentation[18:30, 18:30, 6:14] = 2  # oedema
    segmentation[21:27, 21:27, 8:12] = 4  # enhancing
    segmentation[23:25, 23:25, 9:11] = 1  # necrotic core

    paths = {}
    for name in ("T1", "T1c", "T2", "FLAIR"):
        volume = rng.normal(300, 40, shape).astype(np.int16)
        _write_nifti(tmp_path / f"{name}.nii.gz", volume)
        paths[name.lower()] = tmp_path / f"{name}.nii.gz"
    _write_nifti(tmp_path / "seg.nii.gz", segmentation)

    return {
        "segmentation": tmp_path / "seg.nii.gz",
        "t1": paths["t1"],
        "t1c": paths["t1c"],
        "t2": paths["t2"],
        "flair": paths["flair"],
    }


def _run(paths, **kwargs):
    options = {
        "context_factor": 2.8,
        "input_size": 32,
        "max_slices": 8,
        "box_mode": "volume",
    }
    options.update(kwargs)
    return preprocess.preprocess_study(paths, **options)


def test_preprocess_study_shape_and_dtype(synthetic_study):
    stacked, info = _run(synthetic_study)
    assert stacked.dtype == np.float16
    assert stacked.shape == (info["n_slices"], len(preprocess.CHANNELS), 32, 32)
    assert info["n_slices"] > 0


def test_preprocess_study_channel_order_puts_model_input_first(synthetic_study):
    """``array[:, :4]`` must be exactly [T1c, FLAIR, T2, mask]."""
    assert preprocess.CHANNELS[:4] == preprocess.MODEL_INPUT_CHANNELS
    assert preprocess.MODEL_INPUT_CHANNELS == ("t1c", "flair", "t2", "mask")
    assert preprocess.CHANNELS[4] == "t1"


def test_preprocess_study_mask_channel_stays_binary(synthetic_study):
    stacked, _ = _run(synthetic_study)
    mask_index = preprocess.CHANNELS.index("mask")
    values = np.unique(stacked[:, mask_index])
    assert set(values.tolist()) <= {0.0, 1.0}


def test_preprocess_study_mask_channel_is_non_empty(synthetic_study):
    stacked, _ = _run(synthetic_study)
    mask_index = preprocess.CHANNELS.index("mask")
    assert stacked[:, mask_index].sum() > 0


def test_preprocess_study_image_channels_are_in_unit_range(synthetic_study):
    stacked, _ = _run(synthetic_study)
    mask_index = preprocess.CHANNELS.index("mask")
    images = np.delete(stacked, mask_index, axis=1).astype(np.float32)
    assert images.min() >= 0.0
    assert images.max() <= 1.0


def test_preprocess_study_is_deterministic(synthetic_study):
    """Byte-identical on a re-run, or the cache is not reproducible."""
    first, info_a = _run(synthetic_study)
    second, info_b = _run(synthetic_study)
    assert np.array_equal(first, second)
    assert info_a == info_b


def test_preprocess_study_records_the_observed_label_values(synthetic_study):
    _, info = _run(synthetic_study)
    assert info["segmentation_label_values"] == [0, 1, 2, 4]


def test_preprocess_study_rejects_an_empty_segmentation(tmp_path, synthetic_study):
    _write_nifti(tmp_path / "empty.nii.gz", np.zeros((48, 48, 20), dtype=np.uint8))
    paths = dict(synthetic_study, segmentation=tmp_path / "empty.nii.gz")
    with pytest.raises(preprocess.PreprocessError):
        _run(paths)


def test_preprocess_study_rejects_a_shape_mismatch(tmp_path, synthetic_study):
    _write_nifti(tmp_path / "odd.nii.gz", np.zeros((16, 16, 5), dtype=np.int16))
    paths = dict(synthetic_study, t1c=tmp_path / "odd.nii.gz")
    with pytest.raises(preprocess.PreprocessError):
        _run(paths)


def test_preprocess_study_never_substitutes_a_missing_modality(synthetic_study):
    """Two different sequences must not come out as identical channels."""
    stacked, _ = _run(synthetic_study)
    t1c = stacked[:, preprocess.CHANNELS.index("t1c")]
    flair = stacked[:, preprocess.CHANNELS.index("flair")]
    assert not np.array_equal(t1c, flair)


def test_preprocess_study_box_modes_both_produce_valid_output(synthetic_study):
    for mode in ("volume", "slice"):
        stacked, info = _run(synthetic_study, box_mode=mode)
        assert stacked.shape[1] == len(preprocess.CHANNELS)
        assert info["n_slices"] > 0


def test_preprocess_study_volume_box_is_shared_across_slices(synthetic_study):
    _, info = _run(synthetic_study, box_mode="volume")
    assert isinstance(info["box"], list) and len(info["box"]) == 4


def test_preprocess_study_slice_mode_records_per_slice(synthetic_study):
    _, info = _run(synthetic_study, box_mode="slice")
    assert info["box"] == "per-slice"


def test_preprocess_study_respects_max_slices(synthetic_study):
    _, info = _run(synthetic_study, max_slices=3)
    assert info["n_slices"] <= 3


# --------------------------------------------------------------------------
# Assertions against real generated artefacts, when they are present.
# --------------------------------------------------------------------------


def _load_json(path: Path):
    if not path.is_file():
        pytest.skip(f"{path.name} not generated on this host")
    return json.loads(path.read_text())


def test_resolution_report_references_the_frozen_manifest_hash():
    report = _load_json(DOCS_DIR / "grade_data_resolution.json")
    lock = _load_json(DOCS_DIR / "grade_manifest.lock.json")
    assert report["manifest_hash"] == lock["content_sha256"]
    assert report["manifest_changed"] is False


def test_resolution_report_has_the_required_keys():
    report = _load_json(DOCS_DIR / "grade_data_resolution.json")
    for key in (
        "manifest_hash",
        "patients_expected",
        "patients_resolved",
        "patients_missing",
        "missing_modalities",
        "duplicate_files",
        "invalid_files",
        "segmentation_label_values",
        "resolution_timestamp",
        "dataset_root",
    ):
        assert key in report, f"missing required key: {key}"


def test_resolution_report_counts_match_the_frozen_manifest():
    report = _load_json(DOCS_DIR / "grade_data_resolution.json")
    lock = _load_json(DOCS_DIR / "grade_manifest.lock.json")
    assert report["studies_expected"] == lock["counts"]["studies"]
    assert report["patients_expected"] == lock["counts"]["patients"]


def test_resolution_report_segmentation_labels_are_the_verified_set():
    """Recorded labels must be the empirically observed BraTS set, not assumed."""
    report = _load_json(DOCS_DIR / "grade_data_resolution.json")
    assert report["segmentation_label_values"] == [0, 1, 2, 4]
    assert 3 not in report["segmentation_label_values"]


def test_resolved_manifest_preserves_the_frozen_rows():
    """The derived CSV may add paths; it may not change membership or labels."""
    import csv

    frozen_path = DOCS_DIR / "grade_manifest.csv"
    resolved_path = DOCS_DIR / "grade_manifest_resolved.csv"
    if not (frozen_path.is_file() and resolved_path.is_file()):
        pytest.skip("manifest pair not present")
    with frozen_path.open(encoding="utf-8", newline="") as handle:
        frozen = list(csv.DictReader(handle))
    with resolved_path.open(encoding="utf-8", newline="") as handle:
        resolved = list(csv.DictReader(handle))
    assert len(frozen) == len(resolved)
    for before, after in zip(frozen, resolved):
        for column in (
            "patient_id",
            "study_id",
            "original_who_grade",
            "binary_grade",
            "dataset_split",
            "segmentation_exposure_status",
        ):
            assert before[column] == after[column]


def test_modality_verification_separates_t2_from_flair():
    """The check that does not depend on tumour biology must hold universally."""
    report = _load_json(DOCS_DIR / "grade_modality_verification.json")
    check = report["checks"]["t2_brighter_than_flair_at_csf"]
    assert check["evaluated"] > 0
    assert check["failed"] == 0


def test_modality_verification_finds_no_duplicate_volumes():
    report = _load_json(DOCS_DIR / "grade_modality_verification.json")
    assert report["identical_volume_pairs"] == []


def test_modality_verification_shows_contrast_enhancement_in_aggregate():
    report = _load_json(DOCS_DIR / "grade_modality_verification.json")
    medians = report["median_ratios"]
    assert medians["t1c_enhancing_ratio"] > medians["t1_enhancing_ratio"]
    assert medians["t2_csf_ratio"] > medians["flair_csf_ratio"]


def test_cache_manifest_records_the_model_input_contract():
    """The cache must not quietly redefine the model's specified channels."""
    candidates = sorted(DOCS_DIR.glob("grade_cache_manifest*.json"))
    if not candidates:
        pytest.skip("cache manifest not copied into docs/")
    manifest = json.loads(candidates[0].read_text())
    assert manifest["channels"]["model_input_channels"] == [
        "t1c",
        "flair",
        "t2",
        "mask",
    ]
    assert manifest["preprocessing"]["deterministic"] is True
    assert manifest["manifest_changed"] is False
