"""Case-level segmentation metrics under the paper's BraTS conventions.

This is the one place the paper's Dice, HD95, volume and sensitivity/precision
numbers are computed (RRD EV-01). Two older implementations exist and are *not*
used for paper results (EV-07):

- the training notebook, Section 14.2: HD95 measured from the prediction
  surface to the nearest reference *voxel* (0 inside the reference), and NaN
  when exactly one mask is empty;
- the app's `backend/app/services/metrics_service.py`: the 95th percentile of
  the two directed distance sets *pooled together*, and "undefined" when
  exactly one mask is empty.

Conventions (proposed in `ml.eval.protocol`, not yet frozen in a
pre-registration):

- Regions are derived from raw BraTS 2021 labels: WT = {1, 2, 4},
  TC = {1, 4}, ET = {4}. Any other label convention must be mapped explicitly
  with `to_raw_brats`; a stray label 3 is rejected rather than guessed at.
- Dice: both empty -> 1.0; exactly one empty -> 0.0. Every value carries an
  edge-case tag so the empty cases stay countable.
- HD95: both empty -> 0 mm; exactly one empty -> 374 mm (BraTS convention,
  [51]); otherwise the larger of the two directed 95th-percentile
  surface-to-surface distances, in millimetres using the voxel spacing.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi

from ml.eval import METRIC_IMPL_VERSION

REGIONS: tuple[str, ...] = ("WT", "TC", "ET")
REGION_LABELS: dict[str, tuple[int, ...]] = {
    "WT": (1, 2, 4),
    "TC": (1, 4),
    "ET": (4,),
}
RAW_BRATS_LABELS: frozenset[int] = frozenset({0, 1, 2, 4})

# BraTS convention for a one-sided-empty HD95 ([51]; draft §IV-C).
HD95_EMPTY_PENALTY_MM = 374.0

# Label conventions seen in this project. Each maps onto raw BraTS 2021 labels.
#   brats2021 - the training data and every prediction this repo exports.
#   internal  - the network's contiguous class IDs (backend
#               `LABEL_MAP_INTERNAL_TO_RAW`), never written to disk.
#   brats2023 - BraTS 2023+ releases, including BraTS-Africa, which label
#               enhancing tumour 3 ([42], [43]).
LABEL_MAPS: dict[str, dict[int, int]] = {
    "brats2021": {0: 0, 1: 1, 2: 2, 4: 4},
    "internal": {0: 0, 1: 1, 2: 2, 3: 4},
    "brats2023": {0: 0, 1: 1, 2: 2, 3: 4},
}

# Edge-case tags. Direction matters for the empty-ET failure rule.
TAG_OK = "ok"
TAG_BOTH_EMPTY = "both_empty"
TAG_REF_EMPTY = "ref_empty_pred_nonempty"
TAG_PRED_EMPTY = "pred_empty_ref_nonempty"
TAG_UNDEFINED_REF_EMPTY = "undefined_ref_empty"
TAG_UNDEFINED_PRED_EMPTY = "undefined_pred_empty"
TAG_INFERENCE_FAILED = "inference_failed_worst"  # failed_case_policy (REG-12, P1): every metric at its worst value

# 6-connectivity, the usual definition of a voxel surface.
_SURFACE_STRUCTURE = ndi.generate_binary_structure(3, 1)


def to_raw_brats(labels: np.ndarray, convention: str) -> np.ndarray:
    """Map a label volume from `convention` onto raw BraTS 2021 labels.

    Raises if the volume holds any value the convention does not define, so a
    BraTS-Africa mask can never be scored as if it were BraTS 2021.
    """
    if convention not in LABEL_MAPS:
        raise ValueError(
            f"unknown label convention {convention!r}; expected one of {sorted(LABEL_MAPS)}"
        )
    mapping = LABEL_MAPS[convention]
    labels = np.asarray(labels)
    present = {int(v) for v in np.unique(labels)}
    unknown = present - set(mapping)
    if unknown:
        raise ValueError(
            f"labels {sorted(unknown)} are not defined in the {convention!r} convention "
            f"(defined: {sorted(mapping)})"
        )
    out = np.zeros(labels.shape, dtype=np.uint8)
    for src, dst in mapping.items():
        out[labels == src] = dst
    return out


def check_raw_brats(labels: np.ndarray) -> None:
    """Raise unless `labels` only holds raw BraTS 2021 values {0, 1, 2, 4}."""
    present = {int(v) for v in np.unique(np.asarray(labels))}
    unknown = present - RAW_BRATS_LABELS
    if unknown:
        hint = ""
        if 3 in unknown:
            hint = (
                " Label 3 means internal class IDs or a BraTS 2023+ mask (e.g. BraTS-Africa);"
                " map it explicitly with to_raw_brats(..., 'internal' | 'brats2023')."
            )
        raise ValueError(f"not raw BraTS 2021 labels: found {sorted(unknown)}.{hint}")


def region_mask(labels: np.ndarray, region: str) -> np.ndarray:
    """Boolean mask of one BraTS region from a raw BraTS 2021 label volume."""
    if region not in REGION_LABELS:
        raise ValueError(f"unknown region {region!r}; expected one of {REGIONS}")
    check_raw_brats(labels)
    return np.isin(labels, REGION_LABELS[region])


def check_spacing(spacing: Sequence[float]) -> tuple[float, float, float]:
    """Validate a 3-axis voxel spacing in millimetres, in array-axis order."""
    values = tuple(float(s) for s in spacing)
    if len(values) != 3 or not all(math.isfinite(s) and s > 0 for s in values):
        raise ValueError(f"spacing must be three positive finite mm values, got {spacing!r}")
    return values  # type: ignore[return-value]


def _check_pair(pred: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred, ref = np.asarray(pred), np.asarray(ref)
    if pred.dtype != bool or ref.dtype != bool:
        raise TypeError("pred and ref must be boolean masks; derive them with region_mask()")
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs ref {ref.shape}")
    if pred.ndim != 3:
        raise ValueError(f"expected 3-D masks, got {pred.ndim}-D")
    return pred, ref


def edge_tag(pred: np.ndarray, ref: np.ndarray) -> str:
    """Which empty-mask case a (pred, ref) pair falls in."""
    pred_empty, ref_empty = not pred.any(), not ref.any()
    if pred_empty and ref_empty:
        return TAG_BOTH_EMPTY
    if ref_empty:
        return TAG_REF_EMPTY
    if pred_empty:
        return TAG_PRED_EMPTY
    return TAG_OK


def dice(pred: np.ndarray, ref: np.ndarray) -> tuple[float, str]:
    """Dice coefficient with its edge-case tag."""
    pred, ref = _check_pair(pred, ref)
    tag = edge_tag(pred, ref)
    if tag == TAG_BOTH_EMPTY:
        return 1.0, tag
    if tag != TAG_OK:
        return 0.0, tag
    intersection = np.count_nonzero(pred & ref)
    return 2.0 * intersection / (np.count_nonzero(pred) + np.count_nonzero(ref)), tag


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndi.binary_erosion(mask, structure=_SURFACE_STRUCTURE, border_value=0)


def _union_crop(pred: np.ndarray, ref: np.ndarray) -> tuple[slice, ...]:
    """Bounding box of both masks, padded by one voxel.

    The padding keeps the surface definition identical to the uncropped
    volume; distances are exact because every surface voxel of both masks is
    inside the box.
    """
    coords = np.argwhere(pred | ref)
    lo = np.maximum(coords.min(axis=0) - 1, 0)
    hi = np.minimum(coords.max(axis=0) + 2, pred.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def directed_surface_distances(
    src: np.ndarray, dst: np.ndarray, spacing: Sequence[float]
) -> np.ndarray:
    """Distance (mm) from each surface voxel of `src` to the surface of `dst`."""
    spacing = check_spacing(spacing)
    src_surface, dst_surface = _surface(src), _surface(dst)
    distance_to_dst = ndi.distance_transform_edt(~dst_surface, sampling=spacing)
    return distance_to_dst[src_surface]


def hd95(pred: np.ndarray, ref: np.ndarray, spacing: Sequence[float]) -> tuple[float, str]:
    """95th-percentile Hausdorff distance in mm, BraTS convention, with its tag."""
    pred, ref = _check_pair(pred, ref)
    spacing = check_spacing(spacing)
    tag = edge_tag(pred, ref)
    if tag == TAG_BOTH_EMPTY:
        return 0.0, tag
    if tag != TAG_OK:
        return HD95_EMPTY_PENALTY_MM, tag
    box = _union_crop(pred, ref)
    pred, ref = pred[box], ref[box]
    d_pred_to_ref = directed_surface_distances(pred, ref, spacing)
    d_ref_to_pred = directed_surface_distances(ref, pred, spacing)
    return float(max(np.percentile(d_pred_to_ref, 95), np.percentile(d_ref_to_pred, 95))), tag


def volume_ml(mask: np.ndarray, spacing: Sequence[float]) -> float:
    """Mask volume in millilitres (1 mL = 1000 mm³)."""
    spacing = check_spacing(spacing)
    return float(np.count_nonzero(mask)) * spacing[0] * spacing[1] * spacing[2] / 1000.0


def sensitivity_precision(pred: np.ndarray, ref: np.ndarray) -> dict[str, float | str]:
    """Voxel sensitivity and precision for one case, NaN-with-tag when undefined."""
    pred, ref = _check_pair(pred, ref)
    tp = np.count_nonzero(pred & ref)
    n_ref, n_pred = np.count_nonzero(ref), np.count_nonzero(pred)
    out: dict[str, float | str] = {}
    if n_ref == 0:
        out["sensitivity"], out["sensitivity_tag"] = float("nan"), TAG_UNDEFINED_REF_EMPTY
    else:
        out["sensitivity"], out["sensitivity_tag"] = tp / n_ref, TAG_OK
    if n_pred == 0:
        out["precision"], out["precision_tag"] = float("nan"), TAG_UNDEFINED_PRED_EMPTY
    else:
        out["precision"], out["precision_tag"] = tp / n_pred, TAG_OK
    return out


def score_case(
    pred_labels: np.ndarray,
    ref_labels: np.ndarray,
    spacing: Sequence[float],
    *,
    pred_convention: str = "brats2021",
    ref_convention: str = "brats2021",
    regions: Iterable[str] = REGIONS,
) -> list[dict[str, float | str]]:
    """Score one case: one row per region, in the per-case schema's metric columns."""
    pred = to_raw_brats(pred_labels, pred_convention)
    ref = to_raw_brats(ref_labels, ref_convention)
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs ref {ref.shape}")
    spacing = check_spacing(spacing)
    rows = []
    for region in regions:
        p, r = region_mask(pred, region), region_mask(ref, region)
        d, d_tag = dice(p, r)
        h, h_tag = hd95(p, r, spacing)
        v_pred, v_ref = volume_ml(p, spacing), volume_ml(r, spacing)
        rows.append(
            {
                "region": region,
                "dice": d,
                "dice_tag": d_tag,
                "hd95_mm": h,
                "hd95_tag": h_tag,
                "vol_pred_ml": v_pred,
                "vol_ref_ml": v_ref,
                "vol_err_ml": v_pred - v_ref,
                "abs_vol_err_ml": abs(v_pred - v_ref),
                **sensitivity_precision(p, r),
                "metric_impl": METRIC_IMPL_VERSION,
            }
        )
    return rows


def summarize_tags(tags: Iterable[str]) -> Mapping[str, int]:
    """Count edge-case tags, keeping every tag visible even when zero."""
    counts = {TAG_OK: 0, TAG_BOTH_EMPTY: 0, TAG_REF_EMPTY: 0, TAG_PRED_EMPTY: 0}
    for tag in tags:
        counts[tag] = counts.get(tag, 0) + 1
    return counts
