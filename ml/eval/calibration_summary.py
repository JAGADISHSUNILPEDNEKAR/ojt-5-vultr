"""Region-wise calibration summary (ECE) from bin sums: DESCRIPTIVE ONLY, UNREGISTERED (work-plan item L-3; EVAL-1 Q5).

This measures probability calibration of the segmentation softmax (RRD FD-10). It is not CAL-1's degradation-severity
calibration (`ml.augment.calibration`) and not the bootstrap test-calibration study (`ml.eval.bootstrap_calibration`).

No register key exists for it. EVAL-1 Q5 is undecided: register a descriptive method (its recommended option A), drop FD-10, or
keep the softmax. This module implements only the mechanism option A describes, and it is wired into nothing:
- no hypothesis, decision rule, failure label or confirmatory gate reads it;
- it does not read the register;
- it touches no file.

**Per case and region:**
- **The probability:** for a region R in {WT, TC, ET}, the region probability p_R(v) is the softmax summed over R's internal
  channels (the channel order of `inference.predict_case(..., return_probs=True)`: internal 0-3 = raw BraTS 0, 1, 2, 4).
- **The outcome:** y_R(v) = 1 when the reference label of voxel v is in R (`metrics.REGION_LABELS`).
- **The bin sums:** over the voxels of a supplied mask, binned by p_R, each bin keeps three numbers:
  - n, the voxel count;
  - the sum of p_R;
  - the sum of y_R.
  That is three numbers per bin, so no softmax needs to be kept.
- **The case's ECE:** from those sums alone, ECE = Σ_b |Σy − Σp| / Σ_b n, which equals Σ_b (n_b / N) |mean y_b − mean p_b|.

**No undecided choice has a default.** Each one is a keyword-only argument without a default, so leaving it out raises
TypeError:
- the bin edges (Q5-A proposes 15 equal-width bins; `equal_width_edges` builds them when asked);
- the regions;
- the mask (Q5-A says "inside the brain"; the mask's definition is the caller's).

**Fixed, and recorded in every row:**
- **The bin rule.** Each bin is left-closed [lower, upper); the last bin also holds 1.
- **The probability tolerance.** Summed float32 channels may exceed 1 by rounding. A region probability within 1e-5 of [0, 1]
  is clipped into it; anything further is refused.

**Not here, because each is a method choice Q5 or the statistics chain must settle:**
- the aggregation across patients (Q5-A proposes the mean with a patient-bootstrap 95% CI);
- any reliability-diagram pooling (F8);
- which models, seeds and conditions are summarised.

Each case's rows are independent, so voxels are never pooled across patients.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ml.eval import metrics

CALIBRATION_IMPL_VERSION = "calibration_summary.v1"
LABEL = "descriptive; unregistered (EVAL-1 Q5)"
BIN_RULE = "left-closed [lower, upper); the last bin also holds 1"
PROBABILITY_TOLERANCE = 1e-5  # rounding of summed float32 channels; anything further outside [0, 1] is refused
CHANNEL_SUM_TOLERANCE = 1e-3  # a softmax's channels sum to 1; this refuses logits or partial maps, not rounding
# Internal channels per region: raw BraTS {1, 2, 4} = internal {1, 2, 3} (ml.train.data.LABEL_MAP_RAW_TO_INTERNAL)
RAW_TO_INTERNAL = {0: 0, 1: 1, 2: 2, 4: 3}
REGION_CHANNELS: dict[str, tuple[int, ...]] = {r: tuple(RAW_TO_INTERNAL[label] for label in metrics.REGION_LABELS[r]) for r in metrics.REGIONS}
CALIBRATION_COLUMNS = ("case_id", "model_id", "seed", "condition", "region", "bin", "lower", "upper", "n_voxels",
                       "sum_probability", "sum_outcome", "bin_rule", "impl_version")
CASE_KEYS = ("case_id", "model_id", "seed", "condition")
GROUP_KEYS = (*CASE_KEYS, "region")
ECE_COLUMNS = (*GROUP_KEYS, "n_bins", "n_voxels", "ece", "label", "impl_version")
_SUM_TOLERANCE = 1e-6  # relative, for the table's consistency checks on float sums


class CalibrationConfigError(ValueError):
    """An undecided choice was passed as None or outside its allowed values."""


class CalibrationTableError(ValueError):
    """A bin-sum table fails its schema or consistency checks."""


@dataclass(frozen=True)
class BinSums:
    """One case's and one region's bin sums over the mask."""

    region: str
    edges: tuple[float, ...]
    n: np.ndarray  # int64 per bin
    sum_probability: np.ndarray  # float64 per bin
    sum_outcome: np.ndarray  # int64 per bin


def equal_width_edges(n_bins: int) -> tuple[float, ...]:
    """Edges of `n_bins` equal-width bins on [0, 1]. A helper only: no bin count is chosen here."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise CalibrationConfigError("n_bins must be a positive int")
    return tuple(float(i) / n_bins for i in range(n_bins)) + (1.0,)


def check_edges(edges) -> tuple[float, ...]:
    if edges is None or isinstance(edges, (str, bytes)) or not isinstance(edges, Sequence):
        raise CalibrationConfigError("edges must be a sequence of floats from 0 to 1")
    try:
        values = tuple(float(e) for e in edges)
    except (TypeError, ValueError):
        raise CalibrationConfigError("edges must be numbers") from None
    if len(values) < 2 or not all(math.isfinite(v) for v in values):
        raise CalibrationConfigError("edges must be at least two finite numbers")
    if values[0] != 0.0 or values[-1] != 1.0 or any(b <= a for a, b in zip(values, values[1:])):
        raise CalibrationConfigError("edges must rise strictly from exactly 0 to exactly 1")
    return values


def check_regions(regions) -> tuple[str, ...]:
    if regions is None or isinstance(regions, (str, bytes)) or not isinstance(regions, Sequence) or not regions:
        raise CalibrationConfigError(f"regions must be a non-empty sequence drawn from {metrics.REGIONS}")
    if any(r not in REGION_CHANNELS for r in regions) or len(set(regions)) != len(regions):
        raise CalibrationConfigError(f"regions must be distinct, drawn from {metrics.REGIONS}")
    return tuple(regions)


def _check_inputs(probs, truth_raw, brain_mask) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs = np.asarray(probs)
    if probs.ndim != 4 or probs.shape[0] != len(RAW_TO_INTERNAL):
        raise ValueError(f"probs must be (4, D, H, W) over internal classes 0-3; got shape {probs.shape}")
    if not np.issubdtype(probs.dtype, np.floating):
        raise ValueError("probs must be floating point")
    if brain_mask is None:
        raise CalibrationConfigError("brain_mask is required")
    mask = np.asarray(brain_mask)
    if mask.dtype != bool:
        raise ValueError("brain_mask must be a boolean array")
    truth = np.asarray(truth_raw)
    if truth.shape != probs.shape[1:] or mask.shape != probs.shape[1:]:
        raise ValueError("probs, truth_raw and brain_mask must share one spatial shape")
    if not mask.any():
        raise ValueError("brain_mask selects no voxel")
    metrics.check_raw_brats(truth)
    inside = probs[:, mask]
    if not np.isfinite(inside).all():
        raise ValueError("probs hold a non-finite value inside the mask")
    if inside.min() < -PROBABILITY_TOLERANCE or np.abs(inside.sum(axis=0) - 1.0).max() > CHANNEL_SUM_TOLERANCE:
        raise ValueError("probs are not a softmax inside the mask (a negative value, or channels not summing to 1)")
    return probs, truth, mask


def region_probability(probs: np.ndarray, region: str) -> np.ndarray:
    """p_R: the softmax summed over the region's internal channels (float64)."""
    if region not in REGION_CHANNELS:
        raise CalibrationConfigError(f"unknown region {region!r}; expected one of {metrics.REGIONS}")
    probs = np.asarray(probs)
    return probs[list(REGION_CHANNELS[region])].astype(np.float64).sum(axis=0)


def bin_index(p: np.ndarray, edges: tuple[float, ...]) -> np.ndarray:
    """The bin of each probability under BIN_RULE: [lower, upper), with 1 in the last bin."""
    idx = np.searchsorted(np.asarray(edges), p, side="right") - 1
    return np.clip(idx, 0, len(edges) - 2)


def bin_sums(probs, truth_raw, brain_mask, *, region: str, edges) -> BinSums:
    """One case's and one region's bin sums over the voxels of `brain_mask`."""
    edges = check_edges(edges)
    probs, truth, mask = _check_inputs(probs, truth_raw, brain_mask)
    p = region_probability(probs, region)[mask]
    if p.min() < -PROBABILITY_TOLERANCE or p.max() > 1.0 + PROBABILITY_TOLERANCE:
        raise ValueError(f"a {region} probability lies outside [0, 1] by more than {PROBABILITY_TOLERANCE}")
    p = np.clip(p, 0.0, 1.0)
    y = metrics.region_mask(truth, region)[mask]
    idx = bin_index(p, edges)
    k = len(edges) - 1
    return BinSums(region=region, edges=edges, n=np.bincount(idx, minlength=k).astype(np.int64),
                   sum_probability=np.bincount(idx, weights=p, minlength=k),
                   sum_outcome=np.bincount(idx[y], minlength=k).astype(np.int64))


def case_bin_rows(probs, truth_raw, brain_mask, *, edges, regions, case_id: str, model_id: str, seed: int, condition: str) -> list[dict]:
    """The bin-sum rows of one case (one model, seed and condition) for each region asked for, in CALIBRATION_COLUMNS."""
    edges, regions = check_edges(edges), check_regions(regions)
    for name, value in (("case_id", case_id), ("model_id", model_id), ("condition", condition)):
        if not isinstance(value, str) or not value:
            raise CalibrationConfigError(f"{name} must be a non-empty string")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise CalibrationConfigError("seed must be an int")
    rows = []
    for region in regions:
        s = bin_sums(probs, truth_raw, brain_mask, region=region, edges=edges)
        for b in range(len(edges) - 1):
            rows.append({"case_id": case_id, "model_id": model_id, "seed": int(seed), "condition": condition, "region": region,
                         "bin": b, "lower": edges[b], "upper": edges[b + 1], "n_voxels": int(s.n[b]),
                         "sum_probability": float(s.sum_probability[b]), "sum_outcome": int(s.sum_outcome[b]),
                         "bin_rule": BIN_RULE, "impl_version": CALIBRATION_IMPL_VERSION})
    return rows


def ece_from_bin_sums(n, sum_probability, sum_outcome) -> float:
    """ECE from one group's bin sums: Σ_b |Σy − Σp| / Σ_b n."""
    n = np.asarray(n, dtype=np.int64)
    sp, so = np.asarray(sum_probability, dtype=np.float64), np.asarray(sum_outcome, dtype=np.float64)
    if n.ndim != 1 or n.shape != sp.shape or n.shape != so.shape or n.size == 0:
        raise ValueError("n, sum_probability and sum_outcome must be equal-length 1-D sequences")
    total = int(n.sum())
    if total <= 0 or (n < 0).any():
        raise ValueError("the bins must count at least one voxel, and none negatively")
    return float(np.abs(so - sp).sum() / total)


def validate_bin_table(df: pd.DataFrame) -> None:
    """Refuse a bin-sum table unless every row and every group is consistent. CalibrationTableError names the first problem."""
    if not isinstance(df, pd.DataFrame) or tuple(df.columns) != CALIBRATION_COLUMNS:
        raise CalibrationTableError(f"the columns must be exactly {CALIBRATION_COLUMNS}")
    if df.empty:
        raise CalibrationTableError("the table is empty")
    if df.isna().any().any():
        raise CalibrationTableError("the table holds a missing value")
    if set(df["bin_rule"]) != {BIN_RULE} or set(df["impl_version"]) != {CALIBRATION_IMPL_VERSION}:
        raise CalibrationTableError("the table was written under another bin rule or implementation version")
    if not set(df["region"]) <= set(REGION_CHANNELS):
        raise CalibrationTableError(f"a region is not one of {metrics.REGIONS}")
    for column in ("bin", "n_voxels", "sum_outcome", "seed"):
        values = df[column].to_numpy()
        if not (np.issubdtype(values.dtype, np.integer) or (np.issubdtype(values.dtype, np.floating) and np.all(values == np.round(values)))):
            raise CalibrationTableError(f"{column} must hold whole numbers")
    for column in ("lower", "upper", "sum_probability"):
        if not np.isfinite(df[column].to_numpy(dtype=np.float64)).all():
            raise CalibrationTableError(f"{column} must be finite")
    if df.duplicated(list(GROUP_KEYS) + ["bin"]).any():
        raise CalibrationTableError("a (case, model, seed, condition, region, bin) row repeats")
    n, so, sp = df["n_voxels"].to_numpy(np.float64), df["sum_outcome"].to_numpy(np.float64), df["sum_probability"].to_numpy(np.float64)
    lo, hi = df["lower"].to_numpy(np.float64), df["upper"].to_numpy(np.float64)
    slack = _SUM_TOLERANCE * np.maximum(n, 1.0)
    if (n < 0).any() or (so < 0).any() or (so > n).any():
        raise CalibrationTableError("a bin's counts are negative, or it has more positive voxels than voxels")
    if (sp < lo * n - slack).any() or (sp > hi * n + slack).any():
        raise CalibrationTableError("a bin's probability sum lies outside [lower × n, upper × n]")
    edges = None
    for key, group in df.groupby(list(GROUP_KEYS), sort=True):
        g = group.sort_values("bin")
        if g["bin"].tolist() != list(range(len(g))):
            raise CalibrationTableError(f"group {key[1:]} does not hold bins 0 to {len(g) - 1} exactly once")
        e = (*g["lower"].tolist(), g["upper"].tolist()[-1])
        if g["upper"].tolist()[:-1] != g["lower"].tolist()[1:]:
            raise CalibrationTableError("a group's bins are not contiguous")
        try:
            check_edges(list(e))
        except CalibrationConfigError as exc:
            raise CalibrationTableError(f"a group's edges are invalid: {exc}") from None
        if edges is None:
            edges = e
        elif e != edges:
            raise CalibrationTableError("the groups use different bin edges; one table holds one binning")
        if int(g["n_voxels"].sum()) <= 0:
            raise CalibrationTableError("a group counts no voxel")
    per_case = df.groupby(list(CASE_KEYS) + ["region"], sort=True)[["n_voxels", "sum_outcome", "sum_probability"]].sum()
    for key, case in per_case.groupby(level=list(range(len(CASE_KEYS))), sort=True):
        totals = case.droplevel(list(range(len(CASE_KEYS))))
        if totals["n_voxels"].nunique() != 1:
            raise CalibrationTableError("a case's regions count different voxels (one mask per case)")
        order = [r for r in ("ET", "TC", "WT") if r in totals.index]
        for small, large in zip(order, order[1:]):
            tol = _SUM_TOLERANCE * max(float(totals.loc[large, "n_voxels"]), 1.0)
            if totals.loc[small, "sum_outcome"] > totals.loc[large, "sum_outcome"] or \
                    totals.loc[small, "sum_probability"] > totals.loc[large, "sum_probability"] + tol:
                raise CalibrationTableError(f"a case's {small} exceeds its {large} (ET ⊆ TC ⊆ WT)")


def per_case_ece(df: pd.DataFrame) -> pd.DataFrame:
    """One row per case, model, seed, condition and region: the voxel count and the ECE, labelled descriptive."""
    validate_bin_table(df)
    rows = []
    for key, g in df.sort_values(list(GROUP_KEYS) + ["bin"]).groupby(list(GROUP_KEYS), sort=True):
        rows.append({**dict(zip(GROUP_KEYS, key)), "n_bins": len(g), "n_voxels": int(g["n_voxels"].sum()),
                     "ece": ece_from_bin_sums(g["n_voxels"], g["sum_probability"], g["sum_outcome"]),
                     "label": LABEL, "impl_version": CALIBRATION_IMPL_VERSION})
    return pd.DataFrame(rows, columns=list(ECE_COLUMNS))


def bin_table(rows: Sequence[Mapping]) -> pd.DataFrame:
    """Rows from `case_bin_rows`, as one validated table."""
    df = pd.DataFrame(list(rows), columns=list(CALIBRATION_COLUMNS))
    validate_bin_table(df)
    return df
