"""Research <-> production parity for the WHO CNS grade pipeline.

The failure this file exists to catch is the quiet one. If
``training/grade/`` and ``app/inference/grade/`` build their input tensors
even slightly differently — a different resampler, a different normalisation
window, a context factor of 1.25 instead of 1.75, a mask interpolated
bilinearly — nothing crashes. The three frozen networks run, return a
confident probability, and the held-out test figures in ``docs/`` stop
describing the thing that is actually deployed.

Unlike the tumour-type classifier, where ``training/classification/dataset.py``
imports the production primitives and parity is a design property, the two
WHO-grade implementations are genuinely separate code. They have to be: the
container ships ``backend/app`` and ``models`` only, so an import of
``training.grade.*`` from the application would work in development and fail
in production. Separate code makes this test the only thing standing between
a transcription and a silent divergence, so it compares the arrays rather
than the source.

What is compared
----------------
    training/grade/preprocess.py::preprocess_study(context_factor=1.75, ...)
                              versus
    app/inference/grade/preprocessing.py::build_case_stack

Both are handed the same five NIfTI files and asked for the cached study
array.

Tolerance
---------
**Exact.** Both paths run the same operations on the same values in the same
order, so any difference at all is a real divergence and not floating-point
drift. ``PARITY_TOLERANCE`` is 0.0 and is asserted as bitwise equality. A
tolerance above zero would be the wrong instrument: it would pass a
preprocessing change that shifts every pixel by a little, which is precisely
the change that invalidates a checkpoint without breaking it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
nib = pytest.importorskip("nibabel")

from app.inference.grade import config as prod_config  # noqa: E402
from app.inference.grade.preprocessing import (  # noqa: E402
    build_case_stack,
    model_input_from_stack,
    normalise_intensity,
    resample,
    select_slices,
    square_context_box,
    tumour_bounding_box,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - import convenience
    sys.path.insert(0, str(REPO_ROOT))

PARITY_TOLERANCE = 0.0

training_preprocess = pytest.importorskip("training.grade.preprocess")
training_cnn_data = pytest.importorskip("training.grade.cnn_data")
training_cache = pytest.importorskip("training.grade.roi_v2_cache")
training_final_test = pytest.importorskip("training.grade.final_test")
training_stage_b = pytest.importorskip("training.grade.stage_b")
training_roi_v2 = pytest.importorskip("training.grade.roi_v2")


# ── Fixtures ────────────────────────────────────────────────────────────────


def _write_study(directory: Path, *, shape=(70, 64, 48), seed: int = 7) -> dict[str, Path]:
    """A synthetic five-file NIfTI study with a plausible, off-centre tumour.

    Synthetic ONLY so that both code paths can be handed identical bytes.
    Nothing here is a medical claim and no prediction made from it means
    anything; the array comparison is the entire point.

    The geometry is deliberately awkward: a non-cubic volume, a tumour that is
    neither centred nor symmetric, and a slice count above the 20-slice cap,
    so the bounding box, the clamping and the linspace selection all do real
    work rather than hitting trivial paths.
    """
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)

    segmentation = np.zeros(shape, dtype=np.int16)
    rows, cols, slices = np.ogrid[: shape[0], : shape[1], : shape[2]]
    centre = (shape[0] * 0.38, shape[1] * 0.60, shape[2] * 0.50)
    radius = min(shape) * 0.28
    sphere = (
        ((rows - centre[0]) / (radius * 1.3)) ** 2
        + ((cols - centre[1]) / radius) ** 2
        + ((slices - centre[2]) / (radius * 1.6)) ** 2
    ) <= 1.0
    # BraTS compartment labels, so the production path has to collapse them
    # to (segmentation > 0) rather than receiving a binary mask for free.
    segmentation[sphere] = 2
    core = (
        ((rows - centre[0]) / (radius * 0.6)) ** 2
        + ((cols - centre[1]) / (radius * 0.5)) ** 2
        + ((slices - centre[2]) / (radius * 0.8)) ** 2
    ) <= 1.0
    segmentation[core] = 4
    necrosis = (
        ((rows - centre[0]) / (radius * 0.25)) ** 2
        + ((cols - centre[1]) / (radius * 0.25)) ** 2
        + ((slices - centre[2]) / (radius * 0.3)) ** 2
    ) <= 1.0
    segmentation[necrosis] = 1

    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    paths: dict[str, Path] = {}
    nib.save(
        nib.Nifti1Image(segmentation, affine),
        str(directory / "tumor_segmentation.nii.gz"),
    )
    paths["segmentation"] = directory / "tumor_segmentation.nii.gz"

    for index, channel in enumerate(("t1c", "flair", "t2", "t1")):
        # Different scale per modality, plus a few negatives and a NaN, so the
        # percentile clip and the nan handling are exercised rather than
        # skipped.
        volume = (
            rng.normal(loc=120.0 * (index + 1), scale=35.0, size=shape).astype(np.float32)
            + 90.0 * sphere
        )
        volume[0, 0, 0] = np.nan
        volume[1, 1, 1] = -500.0
        nib.save(nib.Nifti1Image(volume, affine), str(directory / f"{channel}.nii.gz"))
        paths[channel] = directory / f"{channel}.nii.gz"
    return paths


@pytest.fixture
def study(tmp_path: Path) -> dict[str, Path]:
    return _write_study(tmp_path / "study")


# ── The array comparison ────────────────────────────────────────────────────


def test_production_roi_stack_is_bitwise_identical_to_the_research_cache(study):
    """The whole point of the file: same files in, same array out."""
    roi = prod_config.GRADE_CONFIG.roi

    research, research_info = training_preprocess.preprocess_study(
        study,
        context_factor=roi.context_factor,
        input_size=roi.input_size,
        max_slices=roi.max_slices,
        box_mode=roi.box_mode,
    )
    production, production_info = build_case_stack(study, roi)

    assert production.shape == research.shape
    assert production.dtype == research.dtype == np.float16
    difference = np.abs(
        production.astype(np.float64) - research.astype(np.float64)
    ).max()
    assert difference <= PARITY_TOLERANCE, (
        "production preprocessing has drifted from the research cache the "
        f"frozen weights were fitted on; max |difference| = {difference}"
    )
    assert np.array_equal(production, research)

    assert production_info["slice_indices"] == research_info["slice_indices"]
    assert production_info["box"] == research_info["box"]
    assert production_info["tumour_voxels"] == research_info["tumour_voxels"]
    assert (
        production_info["segmentation_label_values"]
        == research_info["segmentation_label_values"]
    )


def test_production_model_input_matches_the_research_cache_loader(study, tmp_path):
    """``array[:, :4]`` with the mask re-binarised, exactly as cnn_data does."""
    roi = prod_config.GRADE_CONFIG.roi
    research, _ = training_preprocess.preprocess_study(
        study,
        context_factor=roi.context_factor,
        input_size=roi.input_size,
        max_slices=roi.max_slices,
        box_mode=roi.box_mode,
    )
    cache_file = tmp_path / "cached.npy"
    np.save(cache_file, research)
    research_input = training_cnn_data.load_model_input(cache_file)

    production, _ = build_case_stack(study, roi)
    production_input, kept = model_input_from_stack(production)

    assert np.array_equal(production_input, research_input)
    assert production_input.shape[1] == 4
    assert kept == list(range(research_input.shape[0]))


def test_production_standardisation_matches_the_research_statistics(study):
    """Standardising with the pinned stats equals the research function."""
    roi = prod_config.GRADE_CONFIG.roi
    production, _ = build_case_stack(study, roi)
    production_input, _ = model_input_from_stack(production)

    research = training_cnn_data.apply_channel_statistics(
        production_input, prod_config.CHANNEL_STATISTICS
    )
    from app.inference.grade.preprocessing import apply_channel_statistics

    assert np.array_equal(
        apply_channel_statistics(production_input, prod_config.CHANNEL_STATISTICS),
        research,
    )


def test_primitive_geometry_functions_agree(study):
    """Each ROI primitive, not only the composed result.

    A composed comparison can pass while two errors cancel. These pin the
    pieces, so a divergence says which one moved.
    """
    roi = prod_config.GRADE_CONFIG.roi
    segmentation = training_preprocess.load_canonical(study["segmentation"])
    mask = (segmentation > 0).astype(np.uint8)

    assert select_slices(mask, roi) == training_preprocess.select_slices(
        mask, roi.max_slices
    )

    projected = mask.any(axis=2)
    assert tumour_bounding_box(projected) == training_preprocess.tumour_bounding_box(
        projected
    )
    bbox = training_preprocess.tumour_bounding_box(projected)
    assert square_context_box(
        bbox,
        projected.shape,
        context_factor=roi.context_factor,
        min_crop_pixels=roi.min_crop_pixels,
    ) == training_preprocess.square_context_box(
        bbox, projected.shape, context_factor=roi.context_factor
    )

    patch = training_preprocess.load_canonical(study["t1c"])[10:40, 5:35, 20]
    for order in (0, 1):
        assert np.array_equal(
            resample(patch, roi.input_size, order=order),
            training_preprocess._resample(patch, roi.input_size, order=order),
        )
    assert np.array_equal(
        normalise_intensity(patch, roi),
        training_preprocess.normalise_intensity(patch),
    )


# ── The constants ───────────────────────────────────────────────────────────


def test_production_constants_are_the_lock():
    """Every locked quantity, read from the research module, not retyped here."""
    lock = training_final_test.LOCK
    roi = prod_config.GRADE_CONFIG.roi
    ensemble = prod_config.GRADE_CONFIG.ensemble

    assert roi.context_factor == lock["context_factor"] == 1.75
    assert ensemble.epoch == lock["final_epochs"] == 8
    assert list(ensemble.seeds) == lock["seeds"] == [20240517, 20240518, 20240519]
    assert ensemble.threshold == lock["threshold"] == 0.5
    assert ensemble.slice_aggregation == lock["aggregation"] == "mean"
    assert ensemble.schedule_epochs == lock["schedule_epochs"] == 15
    assert prod_config.MANIFEST_SHA256 == lock["manifest_sha256"]

    assert roi.input_size == training_cache.INPUT_SIZE == 128
    assert roi.max_slices == training_cache.MAX_SLICES == 20
    assert roi.box_mode == training_cache.BOX_MODE == "volume"
    assert (
        roi.min_tumour_pixels_per_slice
        == training_preprocess.MIN_TUMOUR_PIXELS
        == 32
    )
    assert roi.min_crop_pixels == training_preprocess.MIN_CROP_PIXELS == 32
    assert roi.clip_percentile_low == training_preprocess.CLIP_LOW == 0.5
    assert roi.clip_percentile_high == training_preprocess.CLIP_HIGH == 99.5

    assert roi.context_factor in training_cache.CONTEXT_FACTORS
    assert roi.context_factor not in (1.25, 2.8), (
        "1.25 and 2.8 are other Stage A candidates, not the lock"
    )


def test_production_channels_are_the_research_channels():
    assert prod_config.CACHE_CHANNELS == training_cnn_data.CACHE_CHANNELS
    assert prod_config.MODEL_INPUT_CHANNELS == training_cnn_data.MODEL_INPUT_CHANNELS
    assert prod_config.MODEL_INPUT_CHANNELS == ("t1c", "flair", "t2", "mask")
    assert prod_config.MASK_CHANNEL_INDEX == training_cnn_data.MASK_CHANNEL_INDEX == 3
    assert prod_config.MRI_CHANNEL_INDICES == training_cnn_data.MRI_CHANNEL_INDICES
    assert prod_config.N_MODEL_CHANNELS == training_cnn_data.N_MODEL_CHANNELS == 4
    assert prod_config.MASK_BINARISE_AT == training_cnn_data.MASK_BINARISE_AT == 0.5
    assert (
        prod_config.MIN_MASK_PIXELS_AFTER_RESAMPLE
        == training_cnn_data.MIN_MASK_PIXELS_AFTER_RESAMPLE
    )
    assert "t1" not in prod_config.MODEL_INPUT_CHANNELS


def test_production_checkpoint_hashes_are_the_locked_hashes():
    assert (
        prod_config.LOCKED_CHECKPOINT_SHA256
        == training_final_test.STAGE_B_CHECKPOINTS
    )
    for seed in prod_config.GRADE_CONFIG.ensemble.seeds:
        assert prod_config.checkpoint_filename(
            seed
        ) == training_final_test.stage_b_checkpoint_name(seed)


def test_pinned_channel_statistics_hash_to_the_stage_b_digest():
    """The pinned training statistics are the ones the weights were fitted under.

    This is the check that makes the whole normalisation claim auditable.
    Stage B recorded a digest of the statistics it fitted on the 298 training
    patients; the final test re-derived them and refused to score unless the
    digest matched. Production cannot re-derive them — the cache is not
    shipped — so it pins the values and reproduces the digest here.
    """
    assert (
        prod_config.CHANNEL_STATISTICS_SHA256
        == training_final_test.STAGE_B_CHANNEL_STATISTICS_SHA256
    )
    assert prod_config.verify_channel_statistics() == (
        training_final_test.STAGE_B_CHANNEL_STATISTICS_SHA256
    )
    # The digest is reproduced with the research code's own encoder, so the
    # comparison above is not two different hashes of two different strings.
    import hashlib
    import json

    recomputed = hashlib.sha256(
        json.dumps(
            training_roi_v2._jsonable(prod_config.CHANNEL_STATISTICS), sort_keys=True
        ).encode("utf-8")
    ).hexdigest()
    assert recomputed == training_final_test.STAGE_B_CHANNEL_STATISTICS_SHA256
    assert prod_config.CHANNEL_STATISTICS["fitted_on"] == "train"
    assert prod_config.CHANNEL_STATISTICS["n_train_patients"] == 298
    assert prod_config.CHANNEL_STATISTICS["mask_channel"]["standardised"] is False


def test_production_expects_the_stage_b_contract():
    """The contract production demands is the contract Stage B writes."""
    expected = prod_config.EXPECTED_CHECKPOINT_CONTRACT
    assert expected["role"] == training_stage_b.ROLE == "stage_b_final_model"
    assert expected["context_factor"] == training_final_test.LOCK["context_factor"]
    assert expected["epochs"] == training_final_test.LOCK["final_epochs"]
    assert expected["manifest_sha256"] == training_final_test.LOCK["manifest_sha256"]
    assert expected["input_channel_order"] == ["t1c", "flair", "t2", "mask"]
    assert expected["in_channels"] == 4
