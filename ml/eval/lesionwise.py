"""Lesion-wise Dice and HD95 under the official BraTS 2023 definition (S8, S8a).

Reference: `github.com/rachitsaluja/BraTS-2023-Metrics` `metrics.py` at commit
a8c4f77c0d8cb53830a99d51362aeb1686c0a6bc (`get_LesionWiseScores`,
`get_LesionWiseResults`, BraTS-GLI / BraTS-SSA parameters). Per region:

1. Reference lesions. The reference mask is dilated `DILATION_ITERATIONS`
   times with an 18-connected structure; each 26-connected component of the
   dilation is one lesion, made of the reference voxels inside it. Components
   closer than the dilation are therefore one lesion.
2. Matching. A predicted 26-connected component matches a lesion if it
   touches that lesion's own dilation. Overlap with the lesion itself is not
   required: a prediction a few voxels away matches, with Dice 0 and a finite
   HD95. Matching is many-to-many (fragments pool; one blob can match several
   lesions).
3. Each lesion is scored against the union of its matched components.
4. Lesions of at most `MIN_LESION_MM3` (voxel count x spacing product) are
   left out of the score, and a component that matches only such lesions is
   not a false positive.
5. Components that match no lesion are false positives, whatever their size.
6. Dice = sum(lesion Dice) / (lesions + FP); HD95 = (sum(lesion HD95) +
   374 x FP) / (lesions + FP). A missed lesion scores Dice 0 and HD95 374.
   With nothing to score (zero denominator): Dice 1, HD95 0.

Per-lesion HD95 follows the official area-weighted convention (S8a,
`hd95_brats2023_area_weighted`), computed with DeepMind `surface-distance`
at commit f850c16 vendored under `ml/eval/_vendor` (Apache-2.0). It is a
different metric from whole-region HD95 (S12, `metrics.hd95`): the two carry
different convention labels and are never combined or compared. Masks use raw
BraTS 2021 labels (ET = 4); the official code expects ET = 3.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy import ndimage as ndi

from ml.eval import protocol
from ml.eval._vendor.deepmind_surface_distance import metrics as _surface_distance
from ml.eval.metrics import (
    HD95_EMPTY_PENALTY_MM,
    REGIONS,
    _check_pair,
    check_spacing,
    dice,
    region_mask,
    to_raw_brats,
)

# Official BraTS-GLI and BraTS-SSA parameters (metrics.py @ a8c4f77).
DILATION_ITERATIONS = 3
MIN_LESION_MM3 = 50.0  # lesions of exactly 50 mm³ are excluded (`> thresh` is kept)
REFERENCE_COMMIT = "a8c4f77c0d8cb53830a99d51362aeb1686c0a6bc"
SURFACE_DISTANCE_COMMIT = "f850c1640cd26c8cf6fa6095e7464db695406fd5"

# Written into every row, so lesion-wise HD95 can never pass for S12 HD95.
LESION_HD95_CONVENTION = "brats2023_lesionwise_area_weighted@a8c4f77"
LESION_IMPL_VERSION = "ml.eval.lesionwise/1.0.0"

LESION_METRIC_COLUMNS = [
    "lesion_dice",
    "lesion_hd95_mm",
    "lesion_tag",
    "lesion_n_ref",
    "lesion_n_detected",
    "lesion_n_missed",
    "lesion_n_fp",
    "lesion_n_small_excluded",
]
LESION_COLUMNS = LESION_METRIC_COLUMNS + ["lesion_hd95_convention", "lesion_impl"]

_CC_26 = ndi.generate_binary_structure(3, 3)
_DILATION_18 = ndi.generate_binary_structure(3, 2)

TAG_OK = "ok"
TAG_NOTHING_SCORED = "no_scored_lesions_no_fp"  # zero denominator: Dice 1, HD95 0
TAG_INFERENCE_FAILED = "inference_failed_worst"  # failed_case_policy (REG-12, P1): Dice 0, HD95 374 whatever the reference


class LesionWiseNotReportable(RuntimeError):
    """A lesion-wise value was requested for reporting before its decision was approved."""


def require_reportable(column: str) -> None:
    """Refuse lesion-wise columns unless S8 (and, for HD95, S8a) is approved.

    S8's reporting condition (agreement with the pinned official code) was
    satisfied on 2026-10-17 by the independent synthetic comparison, so approval
    is the only remaining gate (prereg_v1.md §5 J.2, amendment v1.10). A no-op
    for any column that is not lesion-wise. Read at call time, so the check
    follows the protocol register rather than a cached value.
    """
    if not column.startswith("lesion_"):
        return
    needed = ["lesion_wise_definition"] + (["lesion_wise_hd95_distance"] if column == "lesion_hd95_mm" else [])
    open_ = [k for k in needed if protocol.review_status(k) != "APPROVED"]
    if open_:
        raise LesionWiseNotReportable(f"{column!r} is not reportable: {open_} not approved")


def hd95_brats2023_area_weighted(pred: np.ndarray, ref: np.ndarray, spacing: Sequence[float]) -> float:
    """Per-lesion HD95 in mm under the official BraTS 2023 convention (S8a).

    Surface elements on the 2x2x2 corner grid, each weighted by its area; the
    95th percentile is the first element whose cumulative area reaches 95%
    (no interpolation); the larger of the two directions. An infinite value
    (one mask empty) scores 374 mm, as the official code does.
    """
    pred, ref = _check_pair(pred, ref)
    spacing = check_spacing(spacing)
    distances = _surface_distance.compute_surface_distances(ref, pred, spacing)  # official order: (gt, pred)
    value = float(_surface_distance.compute_robust_hausdorff(distances, 95))
    return HD95_EMPTY_PENALTY_MM if np.isinf(value) else value


def _crop(pred: np.ndarray, ref: np.ndarray) -> tuple[slice, ...]:
    """Bounding box of both masks, padded by the dilation reach.

    Every operation below (components, dilation, surfaces) is unchanged by the
    crop: dilation grows at most one voxel per axis per iteration, and the box
    is clipped only at the true volume border.
    """
    coords = np.argwhere(pred | ref)
    pad = DILATION_ITERATIONS + 1
    lo = np.maximum(coords.min(axis=0) - pad, 0)
    hi = np.minimum(coords.max(axis=0) + 1 + pad, pred.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def reference_lesions(ref: np.ndarray) -> tuple[np.ndarray, int]:
    """Label reference lesions, grouping components that the dilation joins."""
    dilated = ndi.binary_dilation(ref, structure=_DILATION_18, iterations=DILATION_ITERATIONS)
    labels, n = ndi.label(dilated, structure=_CC_26)
    labels[~ref] = 0
    return labels, n


def lesion_wise(pred: np.ndarray, ref: np.ndarray, spacing: Sequence[float]) -> dict[str, float | int | str]:
    """Lesion-wise Dice, HD95 and lesion counts for one region of one case."""
    pred, ref = _check_pair(pred, ref)
    spacing = check_spacing(spacing)
    out: dict[str, float | int | str] = {
        "lesion_dice": 1.0,
        "lesion_hd95_mm": 0.0,
        "lesion_tag": TAG_NOTHING_SCORED,
        "lesion_n_ref": 0,
        "lesion_n_detected": 0,
        "lesion_n_missed": 0,
        "lesion_n_fp": 0,
        "lesion_n_small_excluded": 0,
    }
    if not (pred.any() or ref.any()):
        return out
    box = _crop(pred, ref)
    pred, ref = pred[box], ref[box]
    voxel_mm3 = spacing[0] * spacing[1] * spacing[2]

    lesions, n_lesions = reference_lesions(ref)
    components, n_components = ndi.label(pred, structure=_CC_26)
    matched_any: set[int] = set()
    dice_scores, hd95_scores = [], []
    for k in range(1, n_lesions + 1):
        lesion = lesions == k
        reach = ndi.binary_dilation(lesion, structure=_DILATION_18, iterations=DILATION_ITERATIONS)
        hits = np.unique(components[reach])
        hits = hits[hits != 0]
        matched_any.update(int(h) for h in hits)
        if np.count_nonzero(lesion) * voxel_mm3 <= MIN_LESION_MM3:
            out["lesion_n_small_excluded"] += 1
            continue
        matched = np.isin(components, hits)
        dice_scores.append(dice(matched, lesion)[0])
        hd95_scores.append(hd95_brats2023_area_weighted(matched, lesion, spacing))
        out["lesion_n_detected" if hits.size else "lesion_n_missed"] += 1

    n_fp = n_components - len(matched_any)
    out["lesion_n_ref"], out["lesion_n_fp"] = len(dice_scores), n_fp
    denominator = len(dice_scores) + n_fp
    if denominator:
        out["lesion_dice"] = sum(dice_scores) / denominator
        out["lesion_hd95_mm"] = (sum(hd95_scores) + HD95_EMPTY_PENALTY_MM * n_fp) / denominator
        out["lesion_tag"] = TAG_OK
    return out


def score_case_lesionwise(
    pred_labels: np.ndarray,
    ref_labels: np.ndarray,
    spacing: Sequence[float],
    *,
    pred_convention: str = "brats2021",
    ref_convention: str = "brats2021",
    regions: Iterable[str] = REGIONS,
) -> list[dict[str, float | int | str]]:
    """Score one case lesion-wise: one row per region, in the LESION_COLUMNS names."""
    pred = to_raw_brats(pred_labels, pred_convention)
    ref = to_raw_brats(ref_labels, ref_convention)
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs ref {ref.shape}")
    rows = []
    for region in regions:
        row = lesion_wise(region_mask(pred, region), region_mask(ref, region), spacing)
        rows.append({"region": region, **row, "lesion_hd95_convention": LESION_HD95_CONVENTION, "lesion_impl": LESION_IMPL_VERSION})
    return rows


def merge_case_rows(case_rows: list[dict], lesion_rows: list[dict]) -> list[dict]:
    """Add lesion-wise columns to `metrics.score_case` rows of the same case, by region.

    Both lists must cover the same regions, and no existing column may be
    overwritten (whole-region `hd95_mm` / `hd95_convention` stay as they are).
    """
    by_region = {r["region"]: r for r in lesion_rows}
    if sorted(by_region) != sorted(r["region"] for r in case_rows) or len(by_region) != len(lesion_rows):
        raise ValueError("case and lesion-wise rows must cover the same regions, once each")
    merged = []
    for row in case_rows:
        extra = {k: v for k, v in by_region[row["region"]].items() if k != "region"}
        clash = set(extra) & set(row)
        if clash:
            raise ValueError(f"lesion-wise columns would overwrite {sorted(clash)}")
        merged.append({**row, **extra})
    return merged
