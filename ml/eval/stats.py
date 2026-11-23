"""Patient-level statistics for the paper (RRD ST-01 to ST-08).

The unit of analysis is always the case (patient). Every function here takes
one value per case and refuses NaN/inf: an undefined value has to be resolved
by an explicit, documented rule *before* it reaches a statistic, never dropped
inside one. Seeds and repeated corruptions of one case are collapsed to one
value per case by the caller (`ml.eval.results.seed_average`) before testing.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
from scipy import stats as sps

DEFAULT_N_RESAMPLES = 10_000
DEFAULT_CONFIDENCE = 0.95
DEFAULT_BOOTSTRAP_SEED = 0
_CHUNK = 1_000


def as_case_values(values, name: str = "values") -> np.ndarray:
    """One finite float per case, or a ValueError naming what is wrong."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name}: expected one value per case (1-D), got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name}: no cases")
    n_bad = int(np.count_nonzero(~np.isfinite(arr)))
    if n_bad:
        raise ValueError(
            f"{name}: {n_bad} non-finite value(s); resolve undefined values with an explicit "
            "rule before computing statistics"
        )
    return arr


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    low: float
    high: float
    n: int
    n_resamples: int
    n_resamples_undefined: int
    confidence: float
    method: str
    seed: int

    def as_dict(self) -> dict:
        return asdict(self)


def _resolve_statistic(statistic) -> Callable[[np.ndarray], np.ndarray]:
    if statistic == "mean":
        return lambda a: a.mean(axis=-1)
    if statistic == "median":
        return lambda a: np.median(a, axis=-1)
    if callable(statistic):
        return statistic
    raise ValueError(f"statistic must be 'mean', 'median' or a callable, got {statistic!r}")


def bootstrap_ci(
    values,
    statistic="mean",
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> BootstrapResult:
    """Percentile bootstrap CI over cases for a one-sample statistic.

    A callable `statistic` receives a (k, n) array of k resamples and must
    reduce along the last axis.
    """
    arr = as_case_values(values)
    fn = _resolve_statistic(statistic)
    rng = np.random.default_rng(seed)
    n = arr.size
    boots = np.empty(n_resamples)
    for start in range(0, n_resamples, _CHUNK):
        k = min(_CHUNK, n_resamples - start)
        boots[start : start + k] = fn(arr[rng.integers(0, n, size=(k, n))])
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(boots, [alpha, 1.0 - alpha])
    return BootstrapResult(
        estimate=float(fn(arr[None, :])[0]),
        low=float(low),
        high=float(high),
        n=n,
        n_resamples=n_resamples,
        n_resamples_undefined=0,
        confidence=confidence,
        method="percentile",
        seed=seed,
    )


def bootstrap_statistic(
    fn: Callable[..., float],
    *arrays,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> BootstrapResult:
    """Percentile bootstrap for a statistic of several per-case arrays.

    All arrays are resampled with the *same* case indices, which keeps a
    detector's scores paired with that case's outcome. `fn` may return NaN for
    a degenerate resample (e.g. one class only for AUROC); such resamples are
    counted in `n_resamples_undefined` and left out of the interval.
    """
    cols = [np.asarray(a) for a in arrays]
    n = len(cols[0])
    if any(len(c) != n for c in cols):
        raise ValueError("all arrays must have one entry per case, in the same order")
    rng = np.random.default_rng(seed)
    boots = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boots[i] = fn(*(c[idx] for c in cols))
    finite = boots[np.isfinite(boots)]
    alpha = (1.0 - confidence) / 2.0
    low, high = (np.quantile(finite, [alpha, 1.0 - alpha]) if finite.size else (math.nan, math.nan))
    return BootstrapResult(
        estimate=float(fn(*cols)),
        low=float(low),
        high=float(high),
        n=n,
        n_resamples=n_resamples,
        n_resamples_undefined=int(n_resamples - finite.size),
        confidence=confidence,
        method="percentile",
        seed=seed,
    )


def hodges_lehmann(differences) -> float:
    """One-sample Hodges–Lehmann estimate: the median of the Walsh averages.

    For paired data pass the per-case differences (e.g. M3 − M0 Dice).
    """
    d = as_case_values(differences, "differences")
    i, j = np.triu_indices(d.size)
    return float(np.median((d[i] + d[j]) / 2.0))


def _hodges_lehmann_rows(resamples: np.ndarray) -> np.ndarray:
    # One resample at a time: the Walsh averages are O(n²) per row, and a
    # whole chunk of them at once would not fit in memory for n = 250.
    i, j = np.triu_indices(resamples.shape[-1])
    return np.array([np.median((row[i] + row[j]) / 2.0) for row in resamples])


def wilcoxon_signed_rank(x, y, *, zero_method: str = "wilcox") -> dict:
    """Two-sided paired Wilcoxon signed-rank test of x − y.

    `zero_method="wilcox"` (the classical procedure) discards zero
    differences; how many were discarded is always reported. If every
    difference is zero the test is undefined and the p-value is NaN with a
    status saying so, rather than a fabricated 1.0.
    """
    x = as_case_values(x, "x")
    y = as_case_values(y, "y")
    if x.size != y.size:
        raise ValueError("x and y must be paired: same cases, same order")
    d = x - y
    n_zero = int(np.count_nonzero(d == 0))
    out = {
        "n": int(d.size),
        "n_zero": n_zero,
        "n_used": int(d.size - n_zero) if zero_method == "wilcox" else int(d.size),
        "zero_method": zero_method,
        "alternative": "two-sided",
    }
    if n_zero == d.size:
        return {**out, "statistic": math.nan, "pvalue": math.nan, "status": "undefined: all differences zero"}
    res = sps.wilcoxon(d, zero_method=zero_method, alternative="two-sided")
    return {**out, "statistic": float(res.statistic), "pvalue": float(res.pvalue), "status": "ok"}


def holm_adjust(pvalues) -> np.ndarray:
    """Holm–Bonferroni step-down adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must be a 1-D array of finite values in [0, 1]")
    m = p.size
    order = np.argsort(p, kind="stable")
    stepped = np.minimum(1.0, (m - np.arange(m)) * p[order])
    adjusted = np.empty(m)
    adjusted[order] = np.maximum.accumulate(stepped)
    return adjusted


def paired_comparison(
    x,
    y,
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    zero_method: str = "wilcox",
) -> dict:
    """x − y on the same cases: Wilcoxon, Hodges–Lehmann and its bootstrap CI."""
    x = as_case_values(x, "x")
    y = as_case_values(y, "y")
    test = wilcoxon_signed_rank(x, y, zero_method=zero_method)
    d = x - y
    hl_ci = bootstrap_ci(d, _hodges_lehmann_rows, n_resamples=n_resamples, confidence=confidence, seed=seed)
    return {
        **test,
        "mean_difference": float(d.mean()),
        "hl_kind": "paired (one-sample on per-patient differences)",
        "hodges_lehmann": hodges_lehmann(d),
        "hl_ci_low": hl_ci.low,
        "hl_ci_high": hl_ci.high,
        "ci_method": f"percentile bootstrap, {n_resamples} case resamples, seed {seed}",
    }


def non_inferiority(
    difference_points,
    margin_points: float = -1.0,
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict:
    """Clean-data non-inferiority (ST-05) on per-case differences in Dice points.

    `difference_points` is new − reference (M3 − M0) per patient, on the
    0-100 Dice-point scale, so the 1.0-point margin is passed as -1.0.
    Non-inferior only when the lower bound of the two-sided CI of the *mean*
    difference is strictly above the margin (equivalent to a one-sided test
    at (1 − confidence)/2). A CI that crosses the margin is inconclusive, not
    non-inferior; a CI entirely below it shows inferiority. The docs fix the
    margin but not the estimator; the mean is a proposed choice recorded in
    `ml.eval.protocol`.
    """
    if not margin_points < 0:
        raise ValueError("margin_points must be negative: it is the largest tolerated loss, e.g. -1.0 Dice point")
    ci = bootstrap_ci(difference_points, "mean", n_resamples=n_resamples, confidence=confidence, seed=seed)
    if ci.low > margin_points:
        conclusion = "non-inferior"
    elif ci.high < margin_points:
        conclusion = "inferior"
    else:
        conclusion = "inconclusive"
    return {
        "mean_difference_points": ci.estimate,
        "ci_low": ci.low,
        "ci_high": ci.high,
        "margin_points": margin_points,
        "non_inferior": conclusion == "non-inferior",
        "conclusion": conclusion,
        "n": ci.n,
    }


def worst_decile_mean(values) -> float:
    """Mean of the worst ⌈n/10⌉ cases (proposed definition of "worst-decile Dice")."""
    arr = np.sort(as_case_values(values))
    k = max(1, math.ceil(arr.size / 10))
    return float(arr[:k].mean())


def _worst_decile_rows(resamples: np.ndarray) -> np.ndarray:
    k = max(1, math.ceil(resamples.shape[-1] / 10))
    return np.sort(resamples, axis=-1)[:, :k].mean(axis=-1)


def fraction_below(values, threshold: float = 0.5) -> float:
    """Fraction of cases strictly below `threshold`."""
    arr = as_case_values(values)
    return float(np.count_nonzero(arr < threshold) / arr.size)


def describe_dice(
    values,
    *,
    threshold: float = 0.5,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict:
    """Mean, median, worst-decile and fraction below threshold, each with a case-bootstrap CI."""
    arr = as_case_values(values)
    mean = bootstrap_ci(arr, "mean", n_resamples=n_resamples, seed=seed)
    median = bootstrap_ci(arr, "median", n_resamples=n_resamples, seed=seed)
    worst = bootstrap_ci(arr, _worst_decile_rows, n_resamples=n_resamples, seed=seed)
    below = bootstrap_ci(
        arr, lambda a: (a < threshold).mean(axis=-1), n_resamples=n_resamples, seed=seed
    )
    return {
        "n": int(arr.size),
        "mean": mean.estimate,
        "mean_ci_low": mean.low,
        "mean_ci_high": mean.high,
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else math.nan,
        "median": median.estimate,
        "median_ci_low": median.low,
        "median_ci_high": median.high,
        "worst_decile_mean": worst.estimate,
        "worst_decile_ci_low": worst.low,
        "worst_decile_ci_high": worst.high,
        f"frac_below_{threshold:g}": below.estimate,
        f"frac_below_{threshold:g}_ci_low": below.low,
        f"frac_below_{threshold:g}_ci_high": below.high,
        "n_below": int(np.count_nonzero(arr < threshold)),
        "min": float(arr.min()),
    }


# -- the bootstrap test p-value (pvalue_percentile_inversion, D6) ------------------------------------------------------

CALIBRATED_N = 250  # inference_min_patients (D11): bootstrap-test claims need the realised n to equal the calibrated n
# RV-C, your D14: "The frozen matrix SHA-256 and NumPy version must be recorded for each calibrated n." Empty until T-1 records
# them under G1-EVAL-B; filled only by that act. "A hash mismatch at a frozen n must block the analysis."
FROZEN_INDEX_MATRICES: dict[int, str] = {}


class IndexMatrixMismatch(RuntimeError):
    """The index matrix drawn at a frozen n is not the frozen one; the analysis stops (RV-C D14 point 3)."""


def numpy_version() -> str:
    return np.__version__


def bootstrap_index_matrix(n: int, n_resamples: int = DEFAULT_N_RESAMPLES, seed: int = DEFAULT_BOOTSTRAP_SEED) -> np.ndarray:
    """Whole-patient resampling indices, one row per replicate (B x n), from numpy default_rng(seed); row b is replicate b."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1 or isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError("n and n_resamples must be positive integers")
    return np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))


def index_matrix_sha256(index_matrix: np.ndarray) -> str:
    """SHA-256 of the index matrix as little-endian int64, row-major, so it can be recorded and checked."""
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(index_matrix, dtype="<i8").tobytes()).hexdigest()


def bootstrap_test_pvalue(replicates) -> dict:
    """D6: p = min(1, 2·min(P−, P+)), P− = (1 + #{θ* ≤ 0})/(B + 1), P+ = (1 + #{θ* ≥ 0})/(B + 1).

    Ties count in both tails; a degenerate distribution (every replicate equal) gives p = 1; the tie mass #{θ* = 0}/B is
    returned with every p. Nothing here chooses a direction: that is the claim's own rule.
    """
    t = np.asarray(replicates, dtype=float)
    if t.ndim != 1 or t.size == 0 or not np.all(np.isfinite(t)):
        raise ValueError("replicates must be a non-empty 1-D array of finite values")
    b = t.size
    ties = int(np.count_nonzero(t == 0.0))
    p_minus = (1 + int(np.count_nonzero(t <= 0.0))) / (b + 1)
    p_plus = (1 + int(np.count_nonzero(t >= 0.0))) / (b + 1)
    if np.all(t == t[0]):
        return {"p_value": 1.0, "p_minus": p_minus, "p_plus": p_plus, "tie_mass": ties / b, "n_resamples": b, "status": "degenerate"}
    return {"p_value": min(1.0, 2.0 * min(p_minus, p_plus)), "p_minus": p_minus, "p_plus": p_plus, "tie_mass": ties / b,
            "n_resamples": b, "status": "ok"}
