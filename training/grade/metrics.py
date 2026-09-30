"""Binary metrics and confidence intervals for the WHO-grade task.

The metric set and the interval methods are not chosen here. They were fixed
in ``docs/grade_task_definition.md`` §6.1 before any grade model existed:

    Accuracy · **balanced accuracy (primary)** · sensitivity (grade-4 recall) ·
    specificity (grade-2/3 recall) · precision · NPV · F1 · ROC-AUC · PR-AUC ·
    confusion matrix, with 95 % confidence intervals on every proportion
    (Wilson) and on AUC (2000-sample patient-level bootstrap, percentile
    interval).

Why two interval methods rather than one
----------------------------------------
Sensitivity, specificity, precision, NPV and accuracy are each a proportion of
a countable denominator, so the **Wilson score interval** is exact enough,
needs no resampling, and — unlike the normal approximation — stays inside
[0, 1] and stays sensible when the count is 0 or equal to the denominator.
That last property matters here: the validation negative class has 20
patients, where a Wald interval on specificity would be actively misleading.

Balanced accuracy, F1, ROC-AUC and PR-AUC are not proportions of a single
denominator, so they get the **percentile bootstrap over patients**. The
resampling unit is the patient, never the slice: these baselines are already
patient-level, and a slice-level bootstrap would invent independent
observations that do not exist and shrink every interval by roughly the square
root of the slices per patient.

A bootstrap replicate that contains only one class cannot yield an AUC. Those
replicates are skipped and **counted**, and the count is reported next to the
interval, because silently dropping them narrows the interval without saying
so.

Nothing in this module knows which split it is given. The caller labels the
report, exactly as ``training/classification/metrics.py`` does, so that a
validation number cannot be relabelled as a test number by accident.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

#: Fixed by docs/grade_task_definition.md §6.1.
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20240517
CONFIDENCE = 0.95

#: The positive class is grade 4. Written here so a reader of this file alone
#: cannot mistake which way sensitivity points.
POSITIVE_LABEL = 1

#: Metrics that are a proportion of a countable denominator -> Wilson.
PROPORTION_METRICS = ("accuracy", "sensitivity", "specificity", "precision", "npv")
#: Metrics that are not -> patient-level percentile bootstrap.
BOOTSTRAP_METRICS = ("balanced_accuracy", "f1", "roc_auc", "pr_auc")


def wilson_interval(successes: int, total: int, confidence: float = CONFIDENCE) -> dict:
    """Wilson score interval for a binomial proportion.

    Returns the point estimate alongside the interval so the numerator and
    denominator that produced it stay attached to it.
    """
    if total <= 0:
        return {
            "point": None,
            "lower": None,
            "upper": None,
            "successes": successes,
            "total": total,
            "method": "wilson",
            "note": "undefined: empty denominator",
        }
    from scipy.stats import norm

    z = float(norm.ppf(0.5 + confidence / 2.0))
    proportion = successes / total
    denominator = 1.0 + z**2 / total
    centre = (proportion + z**2 / (2 * total)) / denominator
    half = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2))
        / denominator
    )
    return {
        "point": float(proportion),
        "lower": float(max(0.0, centre - half)),
        "upper": float(min(1.0, centre + half)),
        "successes": int(successes),
        "total": int(total),
        "method": "wilson",
        "confidence": confidence,
    }


def _metric_value(name: str, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray):
    """One bootstrap-able metric on one resample. ``None`` if undefined."""
    if name == "balanced_accuracy":
        if len(np.unique(y_true)) < 2:
            return None
        return float(balanced_accuracy_score(y_true, y_pred))
    if name == "f1":
        return float(f1_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0))
    if name == "roc_auc":
        if len(np.unique(y_true)) < 2:
            return None
        return float(roc_auc_score(y_true, y_prob))
    if name == "pr_auc":
        if len(np.unique(y_true)) < 2:
            return None
        return float(average_precision_score(y_true, y_prob))
    raise ValueError(f"unknown bootstrap metric {name!r}")


def bootstrap_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    metric: str,
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = CONFIDENCE,
) -> dict:
    """Percentile bootstrap over patients for one metric.

    The resampling unit is one row of ``y_true``, which by construction of the
    feature tables is one patient.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    n = y_true.size
    point = _metric_value(metric, y_true, y_pred, y_prob)

    rng = np.random.default_rng(seed)
    values: list[float] = []
    degenerate = 0
    for _ in range(samples):
        index = rng.integers(0, n, size=n)
        value = _metric_value(metric, y_true[index], y_pred[index], y_prob[index])
        if value is None:
            degenerate += 1
            continue
        values.append(value)

    if not values:  # pragma: no cover - needs a single-class validation split
        return {
            "point": point,
            "lower": None,
            "upper": None,
            "method": "patient-level percentile bootstrap",
            "samples": samples,
            "usable_samples": 0,
            "degenerate_samples": degenerate,
            "seed": seed,
            "note": "every resample held a single class",
        }

    array = np.asarray(values, dtype=np.float64)
    alpha = (1.0 - confidence) / 2.0
    return {
        "point": point,
        "lower": float(np.percentile(array, 100 * alpha)),
        "upper": float(np.percentile(array, 100 * (1 - alpha))),
        "method": "patient-level percentile bootstrap",
        "resampling_unit": "patient",
        "samples": samples,
        "usable_samples": int(array.size),
        "degenerate_samples": degenerate,
        "seed": seed,
        "confidence": confidence,
    }


def binary_report(
    y_true,
    y_pred,
    y_prob,
    *,
    split: str,
    model: str,
    threshold: float,
    with_intervals: bool = True,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict:
    """The full fixed metric set for one model on one split.

    ``split`` and ``model`` are recorded inside the returned report so a number
    can never be quoted without knowing what produced it.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    if not (y_true.shape == y_pred.shape == y_prob.shape):
        raise ValueError("y_true, y_pred and y_prob must have the same length")

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    (tn, fp), (fn, tp) = matrix.tolist()
    positives, negatives = tp + fn, tn + fp

    report: dict = {
        "model": model,
        "split": split,
        "threshold": float(threshold),
        "n_patients": int(y_true.size),
        "n_positive_grade_4": int(positives),
        "n_negative_grade_2_3": int(negatives),
        "positive_prevalence": float(positives / y_true.size) if y_true.size else None,
        "confusion_matrix": {
            "layout": "rows = true [grade 2/3, grade 4], cols = predicted",
            "matrix": matrix.tolist(),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "counts_for_proportions": {
            "accuracy": [int(tp + tn), int(y_true.size)],
            "sensitivity": [int(tp), int(positives)],
            "specificity": [int(tn), int(negatives)],
            "precision": [int(tp), int(tp + fp)],
            "npv": [int(tn), int(tn + fn)],
        },
    }

    metrics: dict = {}
    for name in PROPORTION_METRICS:
        successes, total = report["counts_for_proportions"][name]
        interval = wilson_interval(successes, total)
        metrics[name] = interval if with_intervals else {"point": interval["point"]}

    for name in BOOTSTRAP_METRICS:
        if with_intervals:
            metrics[name] = bootstrap_interval(
                y_true,
                y_pred,
                y_prob,
                name,
                samples=bootstrap_samples,
                seed=bootstrap_seed,
            )
        else:
            metrics[name] = {"point": _metric_value(name, y_true, y_pred, y_prob)}

    report["metrics"] = metrics
    report["primary_metric"] = "balanced_accuracy"
    report["interval_methods"] = {
        "proportions": "Wilson score, 95 %",
        "non_proportions": (
            f"patient-level percentile bootstrap, {bootstrap_samples} samples, "
            f"seed {bootstrap_seed}, 95 %"
        ),
        "source": "docs/grade_task_definition.md §6.1, fixed before any model existed",
    }
    return report


def ci_half_width(interval: dict) -> float | None:
    """Half the width of an interval, for the pre-committed escalation rule.

    ``docs/grade_training_plan.md`` §6: a more complex model replaces a simpler
    one only if its validation balanced accuracy exceeds the simpler model's by
    more than the 95 % CI half-width of the simpler model's estimate.
    """
    if interval.get("lower") is None or interval.get("upper") is None:
        return None
    return float((interval["upper"] - interval["lower"]) / 2.0)


def expected_calibration_error(y_true, y_prob, *, bins: int = 10) -> dict:
    """Equal-width-bin ECE. Preliminary, and labelled as such by the caller.

    This is a *measurement* of the probabilities a model happens to produce. It
    is not a calibration claim and no temperature scaling is fitted here; per
    the phase brief, calibration of the grade model is deferred. The released
    tumour-type classifier's ECE is a different model's number and has no
    bearing on this one.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = y_true.size
    error = 0.0
    detail = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        in_bin = (y_prob > lower) & (y_prob <= upper) if lower > 0 else (y_prob <= upper)
        count = int(in_bin.sum())
        if count == 0:
            detail.append({"lower": float(lower), "upper": float(upper), "count": 0})
            continue
        confidence = float(y_prob[in_bin].mean())
        accuracy = float(y_true[in_bin].mean())
        error += (count / total) * abs(accuracy - confidence)
        detail.append(
            {
                "lower": float(lower),
                "upper": float(upper),
                "count": count,
                "mean_predicted": confidence,
                "observed_positive_rate": accuracy,
            }
        )
    return {
        "ece": float(error),
        "bins": bins,
        "binning": "equal width on the predicted probability of grade 4",
        "status": "preliminary measurement; no calibration claim, no temperature scaling fitted",
        "bin_detail": detail,
    }
