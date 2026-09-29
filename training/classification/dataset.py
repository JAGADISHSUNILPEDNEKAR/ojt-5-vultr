"""Stage 2 — the torch Dataset over the prepared cache.

Every sample is built through the SAME primitives the production service uses
(``square_context_box``, ``_resample``, ``normalise_intensity`` from
``app.inference.classification.preprocessing``), so training and inference
cannot drift apart. Augmentation is layered strictly on top and is applied
only when ``augment=True``; validation and test build their inputs by exactly
the production path.

Why the augmentations are the ones they are
-------------------------------------------
At inference the tumour mask does NOT come from a human annotator — it comes
from the 3D U-Net. So the realistic train/serve gap is an imprecise mask and a
slightly wrong ROI box, not generic photometric noise. The geometric
augmentations therefore perturb the BOX and the MASK specifically:

    box_scale / box_shift   the ROI is re-derived from a jittered box, which
                            is what a slightly-too-large or off-centre
                            segmentation produces
    mask_dilate_erode       the mask channel is thickened or thinned by a few
                            pixels, simulating an over/under-segmenting U-Net
    rotation / h-flip       ordinary anatomical variation
    gamma / brightness /
      noise                 scanner and protocol variation between the
                            figshare clinical scanner and an unseen one

Nothing here is applied at validation or test time, so reported metrics are
metrics of the production preprocessing path.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation, binary_erosion, rotate
from torch.utils.data import Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.inference.classification.config import (  # noqa: E402
    CLASS_KEYS,
    ClassifierRoiConfig,
)
from app.inference.classification.preprocessing import (  # noqa: E402
    _resample,
    normalise_intensity,
    square_context_box,
    tumour_bounding_box,
)


class AugmentationConfig:
    """Training-time only. Never touches the validation/test path."""

    def __init__(
        self,
        box_scale_range: tuple[float, float] = (0.85, 1.20),
        box_shift_fraction: float = 0.08,
        rotation_degrees: float = 12.0,
        horizontal_flip_probability: float = 0.5,
        mask_morphology_probability: float = 0.4,
        mask_morphology_max_pixels: int = 2,
        gamma_range: tuple[float, float] = (0.80, 1.25),
        brightness_delta: float = 0.08,
        noise_sigma: float = 0.02,
    ) -> None:
        self.box_scale_range = box_scale_range
        self.box_shift_fraction = box_shift_fraction
        self.rotation_degrees = rotation_degrees
        self.horizontal_flip_probability = horizontal_flip_probability
        self.mask_morphology_probability = mask_morphology_probability
        self.mask_morphology_max_pixels = mask_morphology_max_pixels
        self.gamma_range = gamma_range
        self.brightness_delta = brightness_delta
        self.noise_sigma = noise_sigma

    def to_dict(self) -> dict:
        return {k: v for k, v in vars(self).items()}


def _jittered_box(
    bbox: tuple[int, int, int, int],
    shape: tuple[int, int],
    roi: ClassifierRoiConfig,
    rng: np.random.Generator,
    aug: AugmentationConfig,
) -> tuple[int, int, int, int]:
    """Re-derive the ROI box with a perturbed context factor and centre."""
    scale = float(rng.uniform(*aug.box_scale_range))
    jittered_roi = ClassifierRoiConfig(
        input_size=roi.input_size,
        context_factor=roi.context_factor * scale,
        min_crop_pixels=roi.min_crop_pixels,
        in_channels=roi.in_channels,
        clip_percentile_low=roi.clip_percentile_low,
        clip_percentile_high=roi.clip_percentile_high,
    )
    row0, row1, col0, col1 = square_context_box(bbox, shape, jittered_roi)
    side = row1 - row0
    max_shift = int(round(side * aug.box_shift_fraction))
    if max_shift > 0:
        height, width = shape
        row0 = int(np.clip(row0 + rng.integers(-max_shift, max_shift + 1), 0, height - side))
        col0 = int(np.clip(col0 + rng.integers(-max_shift, max_shift + 1), 0, width - side))
    return row0, row0 + side, col0, col0 + side


def build_sample(
    image: np.ndarray,
    mask: np.ndarray,
    roi: ClassifierRoiConfig,
    *,
    augment: bool = False,
    rng: np.random.Generator | None = None,
    aug: AugmentationConfig | None = None,
) -> np.ndarray:
    """Return the float32 ``(2, size, size)`` network input for one slice."""
    bbox = tumour_bounding_box(mask)
    if bbox is None:
        raise ValueError("empty tumour mask")

    if not augment:
        row0, row1, col0, col1 = square_context_box(bbox, image.shape, roi)
    else:
        assert rng is not None and aug is not None
        row0, row1, col0, col1 = _jittered_box(bbox, image.shape, roi, rng, aug)

    image_patch = np.asarray(image, dtype=np.float32)[row0:row1, col0:col1]
    mask_patch = np.asarray(mask, dtype=np.float32)[row0:row1, col0:col1]

    if augment:
        assert rng is not None and aug is not None
        if aug.rotation_degrees > 0:
            angle = float(rng.uniform(-aug.rotation_degrees, aug.rotation_degrees))
            image_patch = rotate(image_patch, angle, reshape=False, order=1, mode="nearest")
            mask_patch = rotate(mask_patch, angle, reshape=False, order=0, mode="nearest")
        if rng.random() < aug.horizontal_flip_probability:
            image_patch = np.ascontiguousarray(image_patch[:, ::-1])
            mask_patch = np.ascontiguousarray(mask_patch[:, ::-1])

    size = roi.input_size
    image_resampled = _resample(image_patch, size, order=1)
    mask_resampled = (_resample(mask_patch, size, order=0) > 0.5)

    if augment:
        assert rng is not None and aug is not None
        if rng.random() < aug.mask_morphology_probability and mask_resampled.any():
            pixels = int(rng.integers(1, aug.mask_morphology_max_pixels + 1))
            operation = binary_dilation if rng.random() < 0.5 else binary_erosion
            perturbed = operation(mask_resampled, iterations=pixels)
            # An erosion that wipes the mask out entirely would produce an
            # input the production path can never generate. Keep the original.
            if perturbed.any():
                mask_resampled = perturbed

    normalised = normalise_intensity(image_resampled, roi)

    if augment:
        assert rng is not None and aug is not None
        gamma = float(rng.uniform(*aug.gamma_range))
        normalised = np.power(np.clip(normalised, 0.0, 1.0), gamma, dtype=np.float32)
        normalised += float(rng.uniform(-aug.brightness_delta, aug.brightness_delta))
        if aug.noise_sigma > 0:
            normalised += rng.normal(0.0, aug.noise_sigma, normalised.shape).astype(np.float32)
        normalised = np.clip(normalised, 0.0, 1.0, dtype=np.float32)

    return np.ascontiguousarray(
        np.stack([normalised, mask_resampled.astype(np.float32)], axis=0), dtype=np.float32
    )


class FigshareRoiDataset(Dataset):
    """Slices of one split, built from the prepared cache."""

    def __init__(
        self,
        prepared_dir: Path,
        split: str,
        roi: ClassifierRoiConfig,
        *,
        augment: bool = False,
        aug: AugmentationConfig | None = None,
        seed: int = 0,
    ) -> None:
        prepared_dir = Path(prepared_dir)
        manifest = json.loads((prepared_dir / "manifest.json").read_text(encoding="utf-8"))
        self.records = [r for r in manifest["records"] if r["split"] == split]
        if not self.records:
            raise ValueError(f"split {split!r} has no records in {prepared_dir}")

        self.images = np.load(prepared_dir / "images.npy", mmap_mode="r")
        self.masks = np.load(prepared_dir / "masks.npy", mmap_mode="r")
        self.split = split
        self.roi = roi
        self.augment = augment
        self.aug = aug or AugmentationConfig()
        self.seed = seed
        self.labels = np.array([r["class_index"] for r in self.records], dtype=np.int64)
        self.patient_ids = [r["pid"] for r in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        row = record["row"]
        # Seeded per (epoch-agnostic) sample+worker so a run is reproducible
        # while still drawing different augmentations across epochs.
        rng = (
            np.random.default_rng((self.seed, index, torch.initial_seed() % (2**31)))
            if self.augment
            else None
        )
        sample = build_sample(
            np.asarray(self.images[row]),
            np.asarray(self.masks[row]) > 0,
            self.roi,
            augment=self.augment,
            rng=rng,
            aug=self.aug,
        )
        return torch.from_numpy(sample), int(record["class_index"])

    def class_counts(self) -> np.ndarray:
        return np.bincount(self.labels, minlength=len(CLASS_KEYS)).astype(np.int64)
