"""WHO-grade ROI preprocessing, bit-identical to the frozen research cache.

The three Stage B networks were fitted on arrays produced by
``training/grade/preprocess.py::preprocess_study`` at ``context_factor=1.75``.
This module reproduces that function for a study the application has on disk,
so a prediction at inference time sees exactly the input distribution the
weights were trained on.

"Reproduces" is a testable claim, not a comment.
``backend/tests/test_grade_production_parity.py`` runs both implementations on
the same synthetic NIfTI study and asserts the two arrays are bitwise equal.
The tolerance is 0.0: both do the same operations on the same values in the
same order, so any difference at all is a real divergence rather than
floating-point drift, and a tolerance above zero would pass precisely the
change that invalidates a checkpoint without breaking it.

Why the resampler is ``scipy.ndimage.zoom``
-------------------------------------------
``app/inference/classification/preprocessing.py`` deliberately uses
``map_coordinates`` instead, because zoom's output shape is derived from a
float factor and can land one pixel off. That reasoning is correct and it is
not applicable here: this pipeline must match weights that were fitted on
``zoom`` output, and substituting a better resampler would shift every pixel
by a little. The crop is square and the target is square, so the shape
concern does not arise.

Order of operations (quoted from training/grade/preprocess.py)
--------------------------------------------------------------
    reorient to canonical RAS (nibabel.as_closest_canonical)
      -> whole-tumour mask = segmentation > 0
      -> axial slices with >= 32 tumour voxels, at most 20, np.linspace, sorted
      -> ONE in-plane bounding box per study from mask.any(axis=2)
      -> squared, scaled by 1.75, clamped, slid inside the slice
      -> crop every modality with that one box
      -> resample: bilinear (order=1) images, nearest (order=0) mask
      -> mask re-thresholded at 0.5 so it stays exactly {0, 1}
      -> per-crop 0.5/99.5 percentile clip then min-max to [0, 1]
      -> stack [T1c, FLAIR, T2, mask, T1] as float16
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

from app.inference.grade.config import (
    CACHE_CHANNELS,
    MASK_BINARISE_AT,
    MASK_CHANNEL_INDEX,
    MIN_MASK_PIXELS_AFTER_RESAMPLE,
    MRI_CHANNEL_INDICES,
    N_MODEL_CHANNELS,
    GradeRoiConfig,
)


class GradePreprocessError(ValueError):
    """This study cannot be preprocessed as the locked pipeline specifies."""


class NoGradableTumourError(GradePreprocessError):
    """There is no tumour region large enough for the locked slice rule."""


def tumour_bounding_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Inclusive-exclusive ``(row0, row1, col0, col1)`` of a 2-D mask."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return None
    row_idx = np.flatnonzero(rows)
    col_idx = np.flatnonzero(cols)
    return int(row_idx[0]), int(row_idx[-1] + 1), int(col_idx[0]), int(col_idx[-1] + 1)


def square_context_box(
    bbox: tuple[int, int, int, int],
    shape: tuple[int, int],
    *,
    context_factor: float,
    min_crop_pixels: int,
) -> tuple[int, int, int, int]:
    """Square the box, scale it for context, and slide it inside the image.

    The box is slid rather than shrunk, so the requested amount of context is
    preserved wherever the slice allows it and the crop is never zero-padded.
    """
    row0, row1, col0, col1 = bbox
    height, width = shape
    centre_row = (row0 + row1) / 2.0
    centre_col = (col0 + col1) / 2.0

    side = max(row1 - row0, col1 - col0) * float(context_factor)
    side = max(side, float(min_crop_pixels))
    side = min(side, float(min(height, width)))
    half = side / 2.0

    box_side = int(round(side))
    start_row = int(round(centre_row - half))
    start_col = int(round(centre_col - half))
    start_row = max(0, min(start_row, height - box_side))
    start_col = max(0, min(start_col, width - box_side))
    return start_row, start_row + box_side, start_col, start_col + box_side


def resample(patch: np.ndarray, size: int, *, order: int) -> np.ndarray:
    """Resample a 2-D patch to ``(size, size)``.

    ``order=1`` bilinear for intensities, ``order=0`` nearest for the mask so
    the label stays binary and no interpolated half-voxel is invented.
    """
    from scipy.ndimage import zoom

    if patch.shape == (size, size):
        return patch.astype(np.float32)
    factors = (size / patch.shape[0], size / patch.shape[1])
    return zoom(patch.astype(np.float32), factors, order=order, grid_mode=False)


def normalise_intensity(patch: np.ndarray, config: GradeRoiConfig) -> np.ndarray:
    """Percentile-clip then min-max the crop to [0, 1]. Constant -> zeros.

    Derived from the crop itself, which is what makes the same window work on
    a research NIfTI and on an uploaded study without assuming either one's
    intensity scale.
    """
    values = patch.astype(np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    low = float(np.percentile(finite, config.clip_percentile_low))
    high = float(np.percentile(finite, config.clip_percentile_high))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low, high = float(finite.min()), float(finite.max())
    if high <= low:
        return np.zeros_like(values, dtype=np.float32)
    clipped = np.clip(np.nan_to_num(values, nan=low), low, high)
    return ((clipped - low) / (high - low)).astype(np.float32)


def load_canonical(path: Path) -> np.ndarray:
    """Load a NIfTI reoriented to canonical RAS, as a plain array.

    Reorienting here and only here lets the pipeline assume a fixed
    anatomical convention without the application reorienting anything it
    stores or exports. The uploaded files and the segmentation artifact on
    disk are untouched.
    """
    import nibabel as nib

    image = nib.as_closest_canonical(nib.load(str(path)))
    return np.asanyarray(image.dataobj)


def select_slices(mask: np.ndarray, config: GradeRoiConfig) -> list[int]:
    """Axial slice indices worth scoring, deterministically.

    In canonical RAS the third axis is superior-inferior, so ``mask[:, :, k]``
    is an axial slice. Slices are ranked by tumour area only to find the
    qualifying set; the returned indices are evenly spaced through that set
    and sorted, so the choice never depends on sort stability and two runs on
    the same study pick the same slices.
    """
    areas = mask.reshape(-1, mask.shape[2]).sum(axis=0)
    qualifying = np.flatnonzero(areas >= config.min_tumour_pixels_per_slice)
    if qualifying.size == 0:
        return []
    if qualifying.size <= config.max_slices:
        return [int(k) for k in qualifying]
    picks = np.linspace(0, qualifying.size - 1, config.max_slices)
    return [int(qualifying[int(round(p))]) for p in picks]


def build_case_stack(
    paths: Mapping[str, Path],
    config: GradeRoiConfig,
) -> tuple[np.ndarray, dict]:
    """Return ``(array[n_slices, 5, size, size] float16, info)`` for one study.

    ``paths`` maps ``segmentation`` and each of ``t1c``, ``flair``, ``t2``,
    ``t1`` to a NIfTI on disk. The five-channel stack is what the research
    cache stores; the model input is its first four channels (see
    :func:`model_input_from_stack`), and T1 never reaches the network.
    """
    segmentation = load_canonical(paths["segmentation"])
    labels = np.unique(segmentation)
    mask = (segmentation > 0).astype(np.uint8)
    if mask.sum() == 0:
        raise NoGradableTumourError(
            "The segmentation for this study contains no tumour voxels, so no "
            "WHO-grade region of interest can be located."
        )

    volumes: dict[str, np.ndarray] = {}
    for channel in CACHE_CHANNELS:
        if channel == "mask":
            continue
        volume = load_canonical(paths[channel])
        if volume.shape != segmentation.shape:
            raise GradePreprocessError(
                f"The {channel} volume {volume.shape} and the segmentation "
                f"{segmentation.shape} do not share a shape, so no region of "
                "interest can be located."
            )
        volumes[channel] = volume

    indices = select_slices(mask, config)
    if not indices:
        raise NoGradableTumourError(
            f"No axial slice reaches {config.min_tumour_pixels_per_slice} "
            "tumour voxels, so the locked slice-selection rule yields nothing "
            "to score."
        )

    # One box per study keeps every slice of a patient on the same geometry,
    # which matters because the label is patient level and the slice
    # probabilities are averaged.
    projected = mask.any(axis=2)
    bbox = tumour_bounding_box(projected)
    if bbox is None:  # pragma: no cover - mask.sum() > 0 already checked
        raise GradePreprocessError("empty in-plane tumour projection")
    shared_box = square_context_box(
        bbox,
        projected.shape,
        context_factor=config.context_factor,
        min_crop_pixels=config.min_crop_pixels,
    )

    size = config.input_size
    stacked = np.empty(
        (len(indices), len(CACHE_CHANNELS), size, size), dtype=np.float16
    )
    row0, row1, col0, col1 = shared_box
    for position, index in enumerate(indices):
        mask_slice = mask[:, :, index]
        for channel_index, channel in enumerate(CACHE_CHANNELS):
            if channel == "mask":
                patch = mask_slice[row0:row1, col0:col1].astype(np.float32)
                resampled = resample(patch, size, order=0)
                stacked[position, channel_index] = (resampled > 0.5).astype(np.float16)
            else:
                patch = volumes[channel][row0:row1, col0:col1, index]
                resampled = resample(patch, size, order=1)
                stacked[position, channel_index] = normalise_intensity(
                    resampled, config
                ).astype(np.float16)

    info = {
        "slice_indices": indices,
        "n_slices": len(indices),
        "volume_shape": [int(v) for v in segmentation.shape],
        "segmentation_label_values": [int(v) for v in labels],
        "tumour_voxels": int(mask.sum()),
        "box": [int(v) for v in shared_box],
        "box_side": int(shared_box[1] - shared_box[0]),
    }
    return stacked, info


def assert_model_input_is_binary_whole_tumour(stack: np.ndarray) -> None:
    """Refuse an input that carries more than a binary whole-tumour ROI.

    Two things are checked, both of which would break the model's contract:

    * the input must have exactly four channels, so no fifth channel
      (including T1) can reach the network;
    * the mask channel must be binary. A mask holding ``{0, 1, 2, 4}`` would
      be the raw BraTS compartment labels, and "there is a necrotic
      compartment" / "there is an enhancing compartment" are the very
      findings WHO CNS 2021 grades a diffuse glioma 4 on. Feeding them in
      would hand the network the answer.
    """
    if stack.ndim != 4 or stack.shape[1] != N_MODEL_CHANNELS:
        raise GradePreprocessError(
            f"model input must be (n_slices, {N_MODEL_CHANNELS}, H, W), got "
            f"{stack.shape}"
        )
    values = np.unique(stack[:, MASK_CHANNEL_INDEX])
    if not np.all(np.isin(values, (0.0, 1.0))):
        raise GradePreprocessError(
            "mask channel is not binary: it holds "
            f"{values[:8].tolist()}. The ROI mask must be (segmentation > 0); "
            "per-compartment labels are grade-defining annotations and must "
            "never be an input"
        )


def model_input_from_stack(stacked: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """``(n_slices, 4, H, W)`` float32 from the five-channel cache stack.

    Returns the input and the positions of the selected slices that survived
    the post-resample mask guard, so the caller can report which slices were
    actually scored rather than assuming all of them were. The mask is
    re-binarised at 0.5 rather than trusted, so the float16 round-trip cannot
    leave 0.9999 in a channel the rest of the pipeline treats as a label.
    """
    raw = np.asarray(stacked)
    if raw.ndim != 4 or raw.shape[1] != len(CACHE_CHANNELS):
        raise GradePreprocessError(
            f"expected (n_slices, {len(CACHE_CHANNELS)}, H, W), got {raw.shape}"
        )
    stack = raw[:, :N_MODEL_CHANNELS].astype(np.float32, copy=True)
    stack[:, MASK_CHANNEL_INDEX] = (
        stack[:, MASK_CHANNEL_INDEX] >= MASK_BINARISE_AT
    ).astype(np.float32)
    assert_model_input_is_binary_whole_tumour(stack)

    areas = (stack[:, MASK_CHANNEL_INDEX] > 0).reshape(stack.shape[0], -1).sum(axis=1)
    keep = areas >= MIN_MASK_PIXELS_AFTER_RESAMPLE
    stack = stack[keep]
    if stack.shape[0] == 0:
        raise NoGradableTumourError(
            "No selected slice still holds a tumour region after resampling to "
            "the model's input size, so there is nothing to score."
        )
    return stack, [int(i) for i in np.flatnonzero(keep)]


def apply_channel_statistics(stack: np.ndarray, statistics: dict) -> np.ndarray:
    """Standardise the MRI channels with the TRAINING statistics. Mask untouched.

    ``statistics`` is always the pinned training-cohort dict from
    ``config.CHANNEL_STATISTICS``. Nothing in this module can compute a
    statistic from the array it is handed, which is the point: a per-study
    normalisation would always run and would always be wrong.
    """
    out = np.asarray(stack, dtype=np.float32).copy()
    mean = np.asarray(statistics["mean"], dtype=np.float32)
    std = np.asarray(statistics["std"], dtype=np.float32)
    for position, channel in enumerate(MRI_CHANNEL_INDICES):
        out[:, channel] = (out[:, channel] - mean[position]) / std[position]
    return out
