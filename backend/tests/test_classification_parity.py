"""Training ↔ inference parity for the tumour-type classifier.

The failure this file exists to catch is the quiet one. If the training
pipeline and the production service build their input tensors even slightly
differently — a different resample order, a different normalisation window, a
transposed mask channel — nothing crashes. The network runs, returns a
confident probability, and the held-out metrics in `docs/` stop describing the
thing that is actually deployed.

``training/classification/dataset.py`` already imports the production
primitives, so parity is a *design* property here rather than a coincidence.
That is exactly why it needs a test: the import can be replaced with a local
copy by a well-meaning edit, and nothing else in the suite would notice.

What is compared
----------------
    training/classification/dataset.py::build_sample(augment=False)
                              versus
    app/inference/classification/preprocessing.py::build_roi_input

Both are asked for the network input of the same (image, mask) pair.

Tolerance
---------
**Exact.** Not "close". Both paths run the same operations on the same
float32 values in the same order, so any difference at all is a real
divergence and not floating-point drift. ``PARITY_TOLERANCE`` is 0.0 and is
asserted as bitwise equality; the max-absolute-difference is reported in the
failure message so a regression says how far it drifted.

A tolerance above zero would be the wrong instrument: it would pass a
preprocessing change that shifts every pixel by a little, which is precisely
the change that invalidates a checkpoint without breaking it.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from app.inference.classification.config import (  # noqa: E402
    CLASS_KEYS,
    CLASSIFICATION_CONFIG,
    ClassifierRoiConfig,
)
from app.inference.classification.preprocessing import build_roi_input  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training" / "classification"
PREPARED_DIR = REPO_ROOT / "data" / "classification" / "prepared"

PARITY_TOLERANCE = 0.0
ROI = CLASSIFICATION_CONFIG.roi


def _load_training_module(name: str):
    """Import a training module by path; it is outside the backend package."""
    if str(TRAINING_DIR) not in sys.path:
        sys.path.insert(0, str(TRAINING_DIR))
    spec = importlib.util.spec_from_file_location(name, TRAINING_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


training_dataset = _load_training_module("dataset")


def assert_identical(training: np.ndarray, production: np.ndarray, what: str) -> None:
    """Bitwise equality, with the actual divergence in the failure message."""
    assert training.shape == production.shape, (
        f"{what}: training built {training.shape}, production built {production.shape}"
    )
    assert training.dtype == production.dtype, (
        f"{what}: training dtype {training.dtype}, production dtype {production.dtype}"
    )
    difference = np.abs(training.astype(np.float64) - production.astype(np.float64))
    assert difference.max() <= PARITY_TOLERANCE, (
        f"{what}: training and production preprocessing diverged. "
        f"max |Δ| = {difference.max():.6e} (tolerance {PARITY_TOLERANCE}), "
        f"differing elements = {int((difference > PARITY_TOLERANCE).sum())} "
        f"of {difference.size}. Channel maxima: "
        f"{[float(difference[c].max()) for c in range(difference.shape[0])]}"
    )


def synthetic_case(
    *,
    side: int = 512,
    tumour: tuple[int, int, int, int] = (200, 260, 210, 270),
    dtype=np.uint16,
    seed: int = 0,
):
    """A slice with a known lesion box, in the dtype the cache actually holds."""
    rng = np.random.default_rng(seed)
    image = rng.integers(100, 400, size=(side, side)).astype(np.float32)
    mask = np.zeros((side, side), dtype=np.uint8)
    row0, row1, column0, column1 = tumour
    image[row0:row1, column0:column1] += 2000.0
    mask[row0:row1, column0:column1] = 1
    return image.astype(dtype), mask


# ── The core parity assertion ────────────────────────────────────────────────

# Cases chosen for the geometry they exercise, not for variety: a centred
# lesion, one small enough to hit the min_crop_pixels floor, one large enough
# that the 2.8x context box is clamped by the image, and three against borders
# where square_context_box has to slide the box back inside the image.
PARITY_CASES = {
    "centred-medium": (200, 260, 210, 270),
    "tiny-lesion-hits-crop-floor": (250, 254, 250, 254),
    "large-lesion-context-clamped": (60, 460, 60, 460),
    "top-left-corner": (0, 40, 0, 40),
    "bottom-right-corner": (472, 512, 472, 512),
    "against-one-edge-only": (0, 90, 220, 300),
    "very-elongated": (100, 110, 100, 400),
}


@pytest.mark.parametrize("name", sorted(PARITY_CASES))
def test_training_and_production_build_the_identical_tensor(name):
    image, mask = synthetic_case(tumour=PARITY_CASES[name])

    production = build_roi_input(image, mask, ROI)
    training = training_dataset.build_sample(image, mask > 0, ROI, augment=False)

    assert_identical(training, production, f"geometry case {name!r}")


@pytest.mark.parametrize("dtype", [np.uint16, np.int16, np.float32, np.float64])
def test_parity_holds_across_the_dtypes_the_pipeline_actually_sees(dtype):
    """The cache is uint16; a .mat read is int16/float64 before the cast."""
    image, mask = synthetic_case(dtype=dtype)
    production = build_roi_input(image, mask, ROI)
    training = training_dataset.build_sample(image, mask > 0, ROI, augment=False)
    assert_identical(training, production, f"dtype {np.dtype(dtype).name}")


@pytest.mark.parametrize("seed", range(6))
def test_parity_holds_on_randomised_lesion_geometry(seed):
    """Fuzz the box rather than only testing hand-picked shapes."""
    rng = np.random.default_rng(seed + 1000)
    side = 512
    height = int(rng.integers(4, 300))
    width = int(rng.integers(4, 300))
    row0 = int(rng.integers(0, side - height))
    column0 = int(rng.integers(0, side - width))
    image, mask = synthetic_case(
        tumour=(row0, row0 + height, column0, column0 + width), seed=seed
    )
    production = build_roi_input(image, mask, ROI)
    training = training_dataset.build_sample(image, mask > 0, ROI, augment=False)
    assert_identical(training, production, f"random geometry seed={seed}")


@pytest.mark.parametrize("side", [128, 256, 512])
def test_parity_holds_for_every_source_resolution_in_the_dataset(side):
    """figshare ships mostly 512x512 with a minority at 256x256."""
    extent = max(8, side // 8)
    start = side // 3
    image, mask = synthetic_case(
        side=side, tumour=(start, start + extent, start, start + extent)
    )
    production = build_roi_input(image, mask, ROI)
    training = training_dataset.build_sample(image, mask > 0, ROI, augment=False)
    assert_identical(training, production, f"source side {side}")


def test_parity_holds_under_a_non_default_context_factor():
    """The sweep trains at other context factors; they must stay in parity too."""
    for context_factor in (1.4, 2.0, 2.8, 3.5):
        roi = ClassifierRoiConfig(
            input_size=ROI.input_size,
            context_factor=context_factor,
            min_crop_pixels=ROI.min_crop_pixels,
            in_channels=ROI.in_channels,
            clip_percentile_low=ROI.clip_percentile_low,
            clip_percentile_high=ROI.clip_percentile_high,
        )
        image, mask = synthetic_case()
        assert_identical(
            training_dataset.build_sample(image, mask > 0, roi, augment=False),
            build_roi_input(image, mask, roi),
            f"context_factor={context_factor}",
        )


# ── The contract the tensor itself has to satisfy ────────────────────────────


def test_the_shared_tensor_matches_the_shape_the_network_declares():
    image, mask = synthetic_case()
    tensor = build_roi_input(image, mask, ROI)
    assert tensor.shape == (
        CLASSIFICATION_CONFIG.model.in_channels,
        ROI.input_size,
        ROI.input_size,
    )
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]


def test_channel_ordering_is_image_then_mask_on_both_sides():
    """Channel 0 is intensity, channel 1 is the binary mask. Swapping them
    would still produce a valid-looking prediction, so it is asserted."""
    image, mask = synthetic_case()
    for name, tensor in (
        ("production", build_roi_input(image, mask, ROI)),
        ("training", training_dataset.build_sample(image, mask > 0, ROI, augment=False)),
    ):
        intensity, mask_channel = tensor[0], tensor[1]
        assert set(np.unique(mask_channel)).issubset({0.0, 1.0}), (
            f"{name}: channel 1 is not binary, so it is not the mask channel"
        )
        assert 0.0 <= intensity.min() and intensity.max() <= 1.0, (
            f"{name}: channel 0 is outside [0, 1], so it is not the normalised image"
        )
        assert len(np.unique(intensity)) > 2, (
            f"{name}: channel 0 is binary — the channels look swapped"
        )
        assert mask_channel.sum() > 0, f"{name}: mask channel is empty"


def test_normalisation_window_is_derived_from_the_crop_on_both_sides():
    """A change from crop-local to whole-slice statistics would break every
    checkpoint silently; it must move both implementations at once."""
    image, mask = synthetic_case()
    bright = image.astype(np.float32).copy()
    # A hot spot far outside the ROI. Crop-local normalisation must ignore it.
    bright[10:20, 10:20] = 60000.0
    bright = bright.astype(np.uint16)

    baseline_production = build_roi_input(image, mask, ROI)
    perturbed_production = build_roi_input(bright, mask, ROI)
    baseline_training = training_dataset.build_sample(image, mask > 0, ROI, augment=False)
    perturbed_training = training_dataset.build_sample(bright, mask > 0, ROI, augment=False)

    assert_identical(baseline_training, baseline_production, "baseline")
    assert_identical(perturbed_training, perturbed_production, "with out-of-ROI hot spot")
    assert np.array_equal(baseline_production, perturbed_production), (
        "an intensity change outside the ROI altered the network input; "
        "normalisation is no longer crop-local"
    )


# ── Parity on the real cached data, when this machine has it ─────────────────

prepared_cache = pytest.mark.skipif(
    not (PREPARED_DIR / "manifest.json").is_file(),
    reason="prepared dataset cache is not present on this machine",
)


@prepared_cache
def test_parity_on_real_cached_slices_from_every_split():
    """Synthetic squares do not exercise real mask topology: concave lesions,
    holes, multiple components. Sample the actual cache instead."""
    import json

    manifest = json.loads((PREPARED_DIR / "manifest.json").read_text(encoding="utf-8"))
    images = np.load(PREPARED_DIR / "images.npy", mmap_mode="r")
    masks = np.load(PREPARED_DIR / "masks.npy", mmap_mode="r")

    by_split: dict[str, list[dict]] = {}
    for record in manifest["records"]:
        by_split.setdefault(record["split"], []).append(record)

    checked = 0
    for split, records in sorted(by_split.items()):
        # Deterministic spread through the split, not the first N rows (which
        # are one patient's consecutive slices).
        step = max(1, len(records) // 20)
        for record in records[::step][:20]:
            row = record["row"]
            image = np.asarray(images[row])
            mask = np.asarray(masks[row]) > 0
            assert_identical(
                training_dataset.build_sample(image, mask, ROI, augment=False),
                build_roi_input(image, mask, ROI),
                f"{split} row {row} (pid {record['pid']}, {record['class_key']})",
            )
            checked += 1
    assert checked >= 30, f"only {checked} real slices were compared"


# ── The 3-D production path reduces to the same 2-D primitive ────────────────


@prepared_cache
def test_the_service_slice_builder_uses_the_shared_roi_primitive():
    """The deployed path adds 3-D slice selection on top of the shared 2-D
    preprocessing. Assert the tensor it hands the network is exactly what
    ``build_roi_input`` produces for the slice it selected — i.e. that the
    reorientation step is the only thing the service adds."""
    nib = pytest.importorskip("nibabel")
    from app.inference.classification.service import TumourTypeClassificationService

    rng = np.random.default_rng(7)
    volume = rng.integers(0, 1200, size=(60, 70, 40)).astype(np.float32)
    segmentation = np.zeros_like(volume, dtype=np.uint8)
    # Three axial slices with differing tumour area, so top-K ordering matters.
    segmentation[20:32, 25:38, 18] = 1
    segmentation[22:30, 27:36, 19] = 1
    segmentation[24:28, 29:34, 20] = 1
    volume[segmentation > 0] += 2500.0

    service = TumourTypeClassificationService.__new__(TumourTypeClassificationService)
    service.config = CLASSIFICATION_CONFIG

    inputs, indices, pixels = service._build_slice_inputs(
        volume, segmentation > 0, axis=2
    )
    assert inputs, "the service selected no slices from a volume that has three"
    assert indices == sorted(indices, key=lambda i: -int((segmentation[:, :, i] > 0).sum())), (
        "slices are not ordered by descending tumour area"
    )

    for tensor, index in zip(inputs, indices):
        image_2d = np.ascontiguousarray(
            np.flipud(np.take(volume, index, axis=2).T).astype(np.float32)
        )
        mask_2d = np.ascontiguousarray(
            np.flipud(np.take(segmentation > 0, index, axis=2).T).astype(np.uint8)
        )
        assert_identical(
            build_roi_input(image_2d, mask_2d, ROI),
            tensor,
            f"service slice {index}",
        )
        # And the training path agrees with that same 2-D input.
        assert_identical(
            training_dataset.build_sample(image_2d, mask_2d > 0, ROI, augment=False),
            tensor,
            f"training vs service slice {index}",
        )
    assert pixels == [int((segmentation[:, :, i] > 0).sum()) for i in indices]


# ── Class mapping parity ─────────────────────────────────────────────────────


def test_training_and_service_agree_on_the_class_index_ordering():
    """Both sides import CLASS_KEYS from the same module; assert the training
    dataset actually labels rows with those indices rather than its own."""
    assert training_dataset.CLASS_KEYS == CLASS_KEYS


@prepared_cache
def test_cached_class_indices_match_the_service_label_mapping():
    import json

    from app.inference.classification.config import (
        DATASET_LABELS,
        DATASET_LABEL_TO_INDEX,
    )

    manifest = json.loads((PREPARED_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["class_keys"] == list(CLASS_KEYS), (
        "the prepared cache was built under a different class ordering than the "
        "service uses; every prediction from a checkpoint trained on it would be "
        "mislabelled"
    )
    for record in manifest["records"][::137]:
        assert DATASET_LABEL_TO_INDEX[record["label"]] == record["class_index"]
        assert DATASET_LABELS[record["label"]] == record["class_key"]
        assert CLASS_KEYS[record["class_index"]] == record["class_key"]


# ── Augmentation must never leak into the evaluation path ────────────────────


def test_augmentation_is_off_by_default_and_changes_the_tensor_when_on():
    """If ``augment=True`` were a no-op the augmentation would be dead code; if
    ``augment=False`` perturbed anything, every reported metric would be a
    metric of a jittered input rather than of the production path."""
    image, mask = synthetic_case()
    plain = training_dataset.build_sample(image, mask > 0, ROI, augment=False)
    again = training_dataset.build_sample(image, mask > 0, ROI, augment=False)
    assert np.array_equal(plain, again), "augment=False is not deterministic"
    assert np.array_equal(plain, build_roi_input(image, mask, ROI))

    augmented = training_dataset.build_sample(
        image,
        mask > 0,
        ROI,
        augment=True,
        rng=np.random.default_rng(3),
        aug=training_dataset.AugmentationConfig(),
    )
    assert augmented.shape == plain.shape
    assert not np.array_equal(augmented, plain), "augment=True changed nothing"
