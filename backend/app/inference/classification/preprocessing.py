"""Tumour-ROI preprocessing. Shared verbatim by training and inference.

Both sides call ``build_roi_input`` with a 2D image slice and its binary
tumour mask and get back the exact tensor the network was trained on. Nothing
in this module knows whether the slice came from a figshare ``.mat`` file or
from an uploaded BraTS volume — that is the point. If this file changes in a
way that alters geometry or normalisation, ``PREPROCESSING_VERSION`` in
``config.py`` must change with it, which changes the compatibility
fingerprint, which makes every existing checkpoint refuse to load.

NumPy + SciPy only: no OpenCV, no PIL, no torchvision transforms, so the
production path adds no dependency the backend does not already have.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from app.inference.classification.config import ClassifierRoiConfig


class RoiError(ValueError):
    """The slice/mask pair cannot yield a usable ROI."""


def tumour_bounding_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Inclusive-exclusive (row0, row1, col0, col1) of the mask's foreground.

    Returns None for an empty mask — the caller decides whether that is a
    hard error (training) or a skipped slice (inference).
    """
    if mask.ndim != 2:
        raise RoiError(f"Tumour mask must be 2D, got shape {mask.shape}.")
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
    config: ClassifierRoiConfig,
) -> tuple[int, int, int, int]:
    """Square the tumour bbox, scale it for context, and clamp to the image.

    The box stays centred on the tumour centroid so the tumour does not drift
    to an edge when clamping hits an image border. The returned box may be
    smaller than requested near a border; it is never larger than the image.
    """
    row0, row1, col0, col1 = bbox
    height, width = shape
    centre_row = (row0 + row1) / 2.0
    centre_col = (col0 + col1) / 2.0

    side = max(row1 - row0, col1 - col0) * float(config.context_factor)
    side = max(side, float(config.min_crop_pixels))
    side = min(side, float(min(height, width)))
    half = side / 2.0

    # Centre, then slide (not shrink) the box back inside the image so the
    # requested amount of context is preserved wherever the image allows it.
    start_row = int(round(centre_row - half))
    start_col = int(round(centre_col - half))
    box_side = int(round(side))
    start_row = max(0, min(start_row, height - box_side))
    start_col = max(0, min(start_col, width - box_side))
    return start_row, start_row + box_side, start_col, start_col + box_side


def _resample(patch: np.ndarray, size: int, *, order: int) -> np.ndarray:
    """Resample a 2D patch to exactly (size, size).

    ``map_coordinates`` is used instead of ``zoom`` because zoom's output
    shape is derived from a float factor and can land one pixel off; the
    network's input shape is fixed, so "approximately right" is not an option.
    """
    src_rows, src_cols = patch.shape
    if src_rows == size and src_cols == size:
        return patch.astype(np.float32, copy=True)
    # Sample at pixel centres so the mapping is symmetric at both edges.
    row_coords = (np.arange(size) + 0.5) * (src_rows / size) - 0.5
    col_coords = (np.arange(size) + 0.5) * (src_cols / size) - 0.5
    grid_rows, grid_cols = np.meshgrid(row_coords, col_coords, indexing="ij")
    resampled = map_coordinates(
        patch.astype(np.float32),
        np.stack([grid_rows, grid_cols]),
        order=order,
        mode="nearest",
    )
    return resampled.astype(np.float32)


def normalise_intensity(patch: np.ndarray, config: ClassifierRoiConfig) -> np.ndarray:
    """Percentile-clip then min-max scale the crop to [0, 1].

    Deliberately domain-agnostic: it derives its range from the crop itself,
    so a uint16 clinical slice and a skull-stripped BraTS slice land on the
    same scale. A constant patch maps to all zeros rather than dividing by 0.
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


def build_roi_input(
    image: np.ndarray,
    mask: np.ndarray,
    config: ClassifierRoiConfig,
) -> np.ndarray:
    """The network's input for one slice: float32 ``(2, size, size)``.

    Channel 0 is the normalised image crop, channel 1 the binary tumour mask
    crop. Raises ``RoiError`` when the mask is empty — a classification with
    no tumour region is not something this model can produce, and inventing
    one would be a fabricated prediction.
    """
    if image.shape != mask.shape:
        raise RoiError(
            f"Image shape {image.shape} does not match mask shape {mask.shape}."
        )
    bbox = tumour_bounding_box(mask)
    if bbox is None:
        raise RoiError("Tumour mask is empty; no ROI can be cropped.")

    row0, row1, col0, col1 = square_context_box(bbox, image.shape, config)
    image_patch = np.asarray(image)[row0:row1, col0:col1]
    mask_patch = np.asarray(mask)[row0:row1, col0:col1]

    size = config.input_size
    image_resampled = _resample(image_patch, size, order=1)
    mask_resampled = _resample(mask_patch.astype(np.float32), size, order=0)

    channels = np.stack(
        [
            normalise_intensity(image_resampled, config),
            (mask_resampled > 0.5).astype(np.float32),
        ],
        axis=0,
    )
    return np.ascontiguousarray(channels, dtype=np.float32)


def mask_from_border(border: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Rasterise ``cjdata.tumorBorder`` ([x1,y1,x2,y2,...]) into a binary mask.

    Only used by the dataset preparation script, as a cross-check against the
    ``cjdata.tumorMask`` the dataset already ships. Kept here so both
    rasterisations live beside the preprocessing they feed.
    """
    flat = np.asarray(border, dtype=np.float64).ravel()
    if flat.size < 6 or flat.size % 2 != 0:
        raise RoiError(f"Tumour border needs an even count of >=3 points, got {flat.size}.")
    # figshare stores the border as [x1, y1, x2, y2, ...] in MATLAB's
    # column/row convention: x is the ROW index, y is the COLUMN index.
    rows = flat[0::2]
    cols = flat[1::2]

    height, width = shape
    grid_rows, grid_cols = np.mgrid[0:height, 0:width]
    inside = _points_in_polygon(grid_rows.ravel(), grid_cols.ravel(), rows, cols)
    return inside.reshape(height, width).astype(np.uint8)


def _points_in_polygon(
    test_rows: np.ndarray,
    test_cols: np.ndarray,
    poly_rows: np.ndarray,
    poly_cols: np.ndarray,
) -> np.ndarray:
    """Vectorised even-odd ray casting. Avoids a matplotlib.path dependency."""
    inside = np.zeros(test_rows.shape, dtype=bool)
    count = poly_rows.size
    j = count - 1
    for i in range(count):
        row_i, col_i = poly_rows[i], poly_cols[i]
        row_j, col_j = poly_rows[j], poly_cols[j]
        straddles = (col_i > test_cols) != (col_j > test_cols)
        denom = col_j - col_i
        with np.errstate(divide="ignore", invalid="ignore"):
            crossing_row = row_i + (test_cols - col_i) * (row_j - row_i) / denom
        inside ^= straddles & np.isfinite(crossing_row) & (test_rows < crossing_row)
        j = i
    return inside
