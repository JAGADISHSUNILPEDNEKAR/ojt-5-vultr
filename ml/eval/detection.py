"""Case-level failure detection metrics (RRD FD-02 to FD-08).

Detector scores are oriented so that **higher means more likely to fail**
(e.g. entropy, or 1 − pairwise Dice agreement). Confidence for risk–coverage
is the negated score.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from ml.eval.metrics import TAG_BOTH_EMPTY, TAG_INFERENCE_FAILED, TAG_OK, TAG_PRED_EMPTY, TAG_REF_EMPTY
from ml.eval.stats import as_case_values

# The Kaggle notebook's tag for "exactly one mask empty", direction not recorded.
LEGACY_ONE_SIDED_TAG = "one_sided_empty"

# Splits a detector operating threshold may be fitted on (FD-08).
THRESHOLD_FIT_SPLITS = frozenset({"val"})


def region_failed(dice: float, tag: str, threshold: float) -> bool:
    """Whether one region counts as failed under the failure rule.

    - both empty: not a failure (nothing to find, nothing predicted);
    - reference empty, prediction non-empty: failure. This is the empty-ET rule
      (FD-03 / D-04, proposed): ET Dice is degenerate there, so any predicted
      ET surviving the connected-component filter counts as a failure;
    - prediction empty, reference non-empty: failure (a missed region);
    - otherwise: Dice below `threshold`.

    Under this module's Dice convention (one-sided empty -> 0, both empty -> 1)
    the rule agrees with "Dice < threshold" for any threshold in (0, 1]; it is
    written out from the tags so it does not silently depend on that.
    """
    if tag == TAG_BOTH_EMPTY:
        return False
    if tag in (TAG_REF_EMPTY, TAG_PRED_EMPTY, LEGACY_ONE_SIDED_TAG, TAG_INFERENCE_FAILED):  # P1: failed inference is a failure
        return True
    if tag == TAG_OK:
        if not math.isfinite(dice):
            raise ValueError("Dice tagged 'ok' must be finite")
        return dice < threshold
    raise ValueError(f"unknown Dice edge-case tag {tag!r}")


def failure_table(per_case: pd.DataFrame, threshold: float, keys=("case_id", "model_id", "seed", "condition_id")) -> pd.DataFrame:
    """Per-case failure labels: ET Dice < threshold or TC Dice < threshold (FD-02).

    `per_case` is in the long per-case schema (one row per case × region).
    Raises if a case is missing its ET or TC row instead of guessing.
    """
    keys = [k for k in keys if k in per_case.columns]
    sub = per_case[per_case["region"].isin(["ET", "TC"])]
    counts = sub.groupby(keys, dropna=False)["region"].nunique()
    incomplete = counts[counts < 2]
    if len(incomplete):
        raise ValueError(f"{len(incomplete)} case(s) lack an ET or TC row; cannot label failure")
    rows = []
    for key, grp in sub.groupby(keys, dropna=False, sort=True):
        by_region = grp.set_index("region")
        et = region_failed(float(by_region.at["ET", "dice"]), by_region.at["ET", "dice_tag"], threshold)
        tc = region_failed(float(by_region.at["TC", "dice"]), by_region.at["TC", "dice_tag"], threshold)
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(keys, key)), "et_failed": et, "tc_failed": tc, "failed": et or tc})
    out = pd.DataFrame(rows)
    out["threshold"] = threshold
    return out


def auroc_with_rule(labels, scores, *, min_positives: int = 10) -> dict:
    """AUROC, withheld when positives are too few to support it (FD-07 / D-10)."""
    y = np.asarray(labels, dtype=bool)
    s = as_case_values(scores, "scores")
    if y.shape != s.shape:
        raise ValueError("labels and scores must have one entry per case")
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    out = {"n_pos": n_pos, "n_neg": n_neg, "min_positives": min_positives}
    if n_pos == 0 or n_neg == 0:
        return {**out, "auroc": None, "status": f"undefined: one class only (pos={n_pos}, neg={n_neg})"}
    if n_pos < min_positives:
        return {**out, "auroc": None, "status": f"withheld: insufficient positives (n={n_pos} < {min_positives})"}
    return {**out, "auroc": float(roc_auc_score(y, s)), "status": "ok"}


def auroc_or_nan(labels, scores) -> float:
    """AUROC for bootstrap resamples; NaN when a resample holds one class only."""
    y = np.asarray(labels, dtype=bool)
    if y.all() or not y.any():
        return math.nan
    return float(roc_auc_score(y, scores))


def risk_coverage_curve(risk, confidence) -> tuple[np.ndarray, np.ndarray]:
    """Selective risk at every coverage k/n, most confident cases first.

    Tied confidence values are given their block's mean risk, which is the
    expected selective risk under random tie-breaking, so the curve does not
    depend on input order.
    """
    r = as_case_values(risk, "risk")
    c = as_case_values(confidence, "confidence")
    if r.shape != c.shape:
        raise ValueError("risk and confidence must have one entry per case")
    order = np.argsort(-c, kind="stable")
    r, c = r[order].copy(), c[order]
    for block in np.split(np.arange(r.size), np.flatnonzero(np.diff(c) != 0) + 1):
        r[block] = r[block].mean()
    k = np.arange(1, r.size + 1)
    return k / r.size, np.cumsum(r) / k


def aurc(risk, confidence) -> float:
    """Area under the risk–coverage curve: mean selective risk over k = 1..n.

    The primary detection metric uses continuous risk = 1 − Dice ([33]); lower
    is better.
    """
    _, selective_risk = risk_coverage_curve(risk, confidence)
    return float(selective_risk.mean())


def selective_dice(dice, confidence, coverage: float) -> float:
    """Mean Dice of the ⌈coverage·n⌉ most confident cases (tie-averaged)."""
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    d = as_case_values(dice, "dice")
    _, selective_risk = risk_coverage_curve(1.0 - d, confidence)
    k = max(1, math.ceil(coverage * d.size))
    return float(1.0 - selective_risk[k - 1])


def require_validation_split(split: str) -> None:
    """Refuse to fit an operating threshold on anything but validation data (FD-08)."""
    if split not in THRESHOLD_FIT_SPLITS:
        raise PermissionError(
            f"detector thresholds may only be fitted on {sorted(THRESHOLD_FIT_SPLITS)}, not {split!r}"
        )


def fit_threshold_youden(scores, labels, *, split: str) -> float:
    """Score threshold maximising Youden's J, fitted on the validation split only."""
    require_validation_split(split)
    y = np.asarray(labels, dtype=bool)
    fpr, tpr, thresholds = roc_curve(y, as_case_values(scores, "scores"))
    return float(thresholds[int(np.argmax(tpr - fpr))])
