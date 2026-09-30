"""Tests for the WHO-grade baseline models and their metrics.

Scope, stated plainly so the gaps are not mistaken for passes
-------------------------------------------------------------
This file covers ``training/grade/metrics.py`` and
``training/grade/baseline.py``: the Wilson interval against published values,
the patient-level bootstrap, the full binary metric set, the majority rule,
train-only standardisation, class-weight derivation, threshold selection,
model serialisation, and the escalation rule that gates the CNN phase.

Everything runs on small synthetic tables. Nothing needs the UCSF-PDGM
package, the external SSD, a fitted checkpoint or a network. Where the real
generated report is present on this host it is additionally asserted against.

It does **not** check that the baselines are *good*. It checks that what they
report is what they computed, and that nothing they touch reaches the frozen
test split.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
DOCS_DIR = REPO_ROOT / "docs"


def _load_grade_module(name: str):
    if str(TRAINING_DIR) not in sys.path:
        sys.path.insert(0, str(TRAINING_DIR))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    spec = importlib.util.spec_from_file_location(
        f"grade.{name}", TRAINING_DIR / "grade" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(f"grade.{name}", module)
    spec.loader.exec_module(module)
    return module


metrics = _load_grade_module("metrics")
baseline = _load_grade_module("baseline")

# Deliberately not _load_grade_module: baseline.py imports features as
# ``training.grade.features``, and a second copy loaded under another name
# would define a second, non-identical TestSplitAccessError class — so
# pytest.raises would not catch the one the code under test actually raises.
from training.grade import features  # noqa: E402


# --------------------------------------------------------------------------
# Confidence intervals
# --------------------------------------------------------------------------


def test_wilson_matches_published_values():
    """Checked against the standard worked example, not against our own code."""
    interval = metrics.wilson_interval(15, 20)
    assert interval["point"] == pytest.approx(0.75)
    assert interval["lower"] == pytest.approx(0.5313, abs=5e-4)
    assert interval["upper"] == pytest.approx(0.8881, abs=5e-4)


def test_wilson_stays_inside_the_unit_interval_at_the_boundaries():
    """The reason Wilson is used rather than Wald: 0/n and n/n stay sane."""
    zero = metrics.wilson_interval(0, 20)
    assert zero["lower"] == 0.0 and 0.0 < zero["upper"] < 1.0
    full = metrics.wilson_interval(20, 20)
    assert full["upper"] == 1.0 and 0.0 < full["lower"] < 1.0


def test_wilson_reports_an_empty_denominator_rather_than_dividing_by_zero():
    interval = metrics.wilson_interval(0, 0)
    assert interval["point"] is None
    assert "undefined" in interval["note"]


def test_wilson_keeps_the_numerator_and_denominator_attached():
    interval = metrics.wilson_interval(7, 9)
    assert interval["successes"] == 7 and interval["total"] == 9


def test_bootstrap_is_reproducible_from_its_seed():
    rng = np.random.default_rng(0)
    y = np.array([0] * 30 + [1] * 70)
    # Deliberately overlapping, so the interval has width to differ over. A
    # perfectly separable set pins every percentile at 1.0 for every seed and
    # would make the second assertion vacuous.
    prob = np.clip(y * 0.25 + rng.normal(0.35, 0.25, size=100), 0, 1)
    pred = (prob >= 0.5).astype(int)
    first = metrics.bootstrap_interval(y, pred, prob, "roc_auc", samples=200, seed=11)
    second = metrics.bootstrap_interval(y, pred, prob, "roc_auc", samples=200, seed=11)
    other = metrics.bootstrap_interval(y, pred, prob, "roc_auc", samples=200, seed=12)
    assert first["lower"] < first["point"] < first["upper"]
    assert first == second
    assert first["lower"] != other["lower"] or first["upper"] != other["upper"]


def test_bootstrap_brackets_its_point_estimate():
    rng = np.random.default_rng(3)
    y = np.array([0] * 40 + [1] * 60)
    prob = np.clip(y * 0.5 + rng.normal(0.25, 0.2, size=100), 0, 1)
    pred = (prob >= 0.5).astype(int)
    for metric in metrics.BOOTSTRAP_METRICS:
        interval = metrics.bootstrap_interval(y, pred, prob, metric, samples=400, seed=5)
        assert interval["lower"] <= interval["point"] <= interval["upper"]


def test_bootstrap_counts_rather_than_hides_single_class_resamples():
    """A resample with one class cannot yield an AUC; that has to be visible."""
    y = np.array([0] + [1] * 14)
    prob = np.linspace(0.1, 0.9, 15)
    pred = (prob >= 0.5).astype(int)
    interval = metrics.bootstrap_interval(y, pred, prob, "roc_auc", samples=300, seed=1)
    assert interval["degenerate_samples"] > 0
    assert interval["usable_samples"] + interval["degenerate_samples"] == 300


def test_bootstrap_resamples_patients():
    interval = metrics.bootstrap_interval(
        np.array([0, 1] * 20), np.array([0, 1] * 20), np.array([0.2, 0.8] * 20), "f1",
        samples=50, seed=2,
    )
    assert interval["resampling_unit"] == "patient"


def test_ci_half_width():
    assert metrics.ci_half_width({"lower": 0.4, "upper": 0.6}) == pytest.approx(0.1)
    assert metrics.ci_half_width({"lower": None, "upper": 0.6}) is None


# --------------------------------------------------------------------------
# The metric set
# --------------------------------------------------------------------------


def test_binary_report_computes_the_confusion_matrix_by_hand():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    pred = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0])
    prob = np.where(pred == 1, 0.9, 0.1)
    report = metrics.binary_report(
        y, pred, prob, split="val", model="t", threshold=0.5, with_intervals=False
    )
    cm = report["confusion_matrix"]
    assert (cm["true_negative"], cm["false_positive"]) == (3, 1)
    assert (cm["false_negative"], cm["true_positive"]) == (2, 4)
    m = report["metrics"]
    assert m["sensitivity"]["point"] == pytest.approx(4 / 6)
    assert m["specificity"]["point"] == pytest.approx(3 / 4)
    assert m["precision"]["point"] == pytest.approx(4 / 5)
    assert m["npv"]["point"] == pytest.approx(3 / 5)
    assert m["accuracy"]["point"] == pytest.approx(7 / 10)
    assert m["balanced_accuracy"]["point"] == pytest.approx((4 / 6 + 3 / 4) / 2)


def test_binary_report_labels_the_split_and_the_model():
    report = metrics.binary_report(
        [0, 1], [0, 1], [0.1, 0.9], split="val", model="logistic", threshold=0.5,
        with_intervals=False,
    )
    assert report["split"] == "val" and report["model"] == "logistic"
    assert report["primary_metric"] == "balanced_accuracy"


def test_binary_report_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        metrics.binary_report([0, 1], [0], [0.1, 0.9], split="val", model="t", threshold=0.5)


def test_majority_rule_scores_half_balanced_accuracy_whatever_the_prevalence():
    """The reason balanced accuracy is the primary metric, asserted."""
    for negatives, positives in ((20, 79), (2, 98), (50, 50)):
        y = np.array([0] * negatives + [1] * positives)
        pred = np.ones_like(y)
        prob = np.full(y.shape, y.mean())
        report = metrics.binary_report(
            y, pred, prob, split="val", model="majority", threshold=0.5,
            with_intervals=False,
        )
        assert report["metrics"]["balanced_accuracy"]["point"] == pytest.approx(0.5)
        assert report["metrics"]["accuracy"]["point"] == pytest.approx(
            positives / (negatives + positives)
        )


def test_expected_calibration_error_is_zero_for_perfect_calibration():
    """Calibrated means the predicted rate equals the observed rate in each bin."""
    # 100 patients at p = 0.75, of whom exactly 75 are positive; and 100 at
    # p = 0.25, of whom exactly 25 are. Both bins are exactly right.
    prob = np.concatenate([np.full(100, 0.75), np.full(100, 0.25)])
    y = np.concatenate(
        [np.array([1] * 75 + [0] * 25), np.array([1] * 25 + [0] * 75)]
    )
    assert metrics.expected_calibration_error(y, prob)["ece"] == pytest.approx(0.0, abs=1e-9)


def test_expected_calibration_error_measures_overconfidence():
    """A model that says 0.95 for a group that is 75 % positive is 0.2 off."""
    prob = np.full(100, 0.95)
    y = np.array([1] * 75 + [0] * 25)
    assert metrics.expected_calibration_error(y, prob)["ece"] == pytest.approx(0.2)


def test_expected_calibration_error_is_labelled_preliminary():
    result = metrics.expected_calibration_error(np.array([0, 1]), np.array([0.4, 0.6]))
    assert "no calibration claim" in result["status"]


# --------------------------------------------------------------------------
# Class weights, threshold, and what is fitted on what
# --------------------------------------------------------------------------


def test_balanced_class_weights_follow_the_recorded_formula():
    y = np.array([0] * 60 + [1] * 238)
    weights = baseline.balanced_class_weights(y)
    assert weights["fitted_on"] == "train"
    assert weights["weights"][0] == pytest.approx(298 / (2 * 60))
    assert weights["weights"][1] == pytest.approx(298 / (2 * 238))


def test_threshold_is_selected_by_balanced_accuracy_with_a_tie_break_towards_half():
    y = np.array([0] * 10 + [1] * 10)
    prob = np.concatenate([np.full(10, 0.2), np.full(10, 0.8)])
    threshold, score = baseline.select_threshold(y, prob)
    assert score == pytest.approx(1.0)
    # Every threshold in (0.2, 0.8] is perfect; the tie-break must pick 0.5.
    assert threshold == pytest.approx(0.5)


def test_standardiser_is_fitted_on_training_data_only():
    """The scaler sits inside the pipeline, so .fit() is the only thing it sees."""
    rng = np.random.default_rng(0)
    X_train = rng.normal(0, 1, size=(40, 3))
    y_train = np.array([0] * 20 + [1] * 20)
    X_val = rng.normal(50, 10, size=(15, 3))  # wildly different scale

    pipeline = baseline.fit_logistic(X_train, y_train, C=1.0, class_weight=None)
    scaler = pipeline.named_steps["scaler"]
    assert scaler.mean_ == pytest.approx(X_train.mean(axis=0))
    assert scaler.scale_ == pytest.approx(X_train.std(axis=0))

    # Predicting on validation must not move the fitted statistics.
    before = scaler.mean_.copy()
    pipeline.predict_proba(X_val)
    assert scaler.mean_ == pytest.approx(before)


def test_gbm_uses_balanced_sample_weights_only_when_asked():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 3))
    y = np.array([0] * 15 + [1] * 45)
    plain = baseline.fit_gbm(X, y, max_depth=1, class_weight=None)
    weighted = baseline.fit_gbm(X, y, max_depth=1, class_weight="balanced")
    assert not np.allclose(plain.predict_proba(X)[:, 1], weighted.predict_proba(X)[:, 1])


def test_fits_are_reproducible_from_the_seed():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 4))
    y = np.array([0] * 20 + [1] * 40)
    for fit in (
        lambda: baseline.fit_logistic(X, y, C=1.0, class_weight="balanced"),
        lambda: baseline.fit_gbm(X, y, max_depth=2, class_weight="balanced"),
    ):
        assert np.allclose(fit().predict_proba(X), fit().predict_proba(X))


# --------------------------------------------------------------------------
# Loading, and the frozen test split
# --------------------------------------------------------------------------


def _write_feature_csv(path: Path, rows: list[dict]) -> Path:
    import csv as _csv

    with path.open("w", newline="") as handle:
        writer = _csv.DictWriter(handle, fieldnames=list(features.TABLE_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(patient: str, split: str, grade: int, value: float = 1.0) -> dict:
    row = {name: value for name in features.MODEL_FEATURES + features.CONTEXT_FEATURES}
    row.update(
        patient_id=patient,
        study_id=f"{patient}-S",
        original_who_grade=grade,
        binary_grade=1 if grade == 4 else 0,
        dataset_split=split,
        segmentation_exposure_status="unexposed",
    )
    return row


def test_load_table_refuses_a_table_holding_a_test_patient(tmp_path):
    path = _write_feature_csv(
        tmp_path / "t.csv", [_row("P1", "train", 4), _row("P2", "test", 2)]
    )
    with pytest.raises(features.TestSplitAccessError, match="frozen"):
        baseline.load_table(path)


def test_load_table_refuses_a_repeated_patient(tmp_path):
    path = _write_feature_csv(
        tmp_path / "t.csv", [_row("P1", "train", 4), _row("P1", "train", 4)]
    )
    with pytest.raises(baseline.BaselineError, match="repeated patients"):
        baseline.load_table(path)


def test_load_table_accepts_a_clean_development_table(tmp_path):
    path = _write_feature_csv(
        tmp_path / "t.csv", [_row("P1", "train", 4), _row("P2", "val", 2)]
    )
    rows = baseline.load_table(path)
    assert [r["patient_id"] for r in rows] == ["P1", "P2"]
    assert rows[0]["binary_grade"] == 1 and rows[1]["binary_grade"] == 0


# --------------------------------------------------------------------------
# Serialisation
# --------------------------------------------------------------------------


def test_saved_model_round_trips_with_its_contract(tmp_path):
    import joblib

    rng = np.random.default_rng(4)
    X = rng.normal(size=(50, 3))
    y = np.array([0] * 20 + [1] * 30)
    model = baseline.fit_logistic(X, y, C=1.0, class_weight="balanced")
    record = baseline.save_model(
        model,
        tmp_path / "m.joblib",
        {"feature_order": ["a", "b", "c"], "threshold": 0.42, "test_split_seen": False},
    )
    assert record["sha256"] and record["bytes"] > 0

    bundle = joblib.load(tmp_path / "m.joblib")
    assert bundle["feature_order"] == ["a", "b", "c"]
    assert bundle["threshold"] == 0.42
    assert bundle["test_split_seen"] is False
    assert np.allclose(bundle["estimator"].predict_proba(X), model.predict_proba(X))


# --------------------------------------------------------------------------
# The escalation rule
# --------------------------------------------------------------------------


def _reports(majority: float, logistic: float, gbm: float, half: float) -> dict:
    def entry(point: float) -> dict:
        return {
            "metrics": {
                "balanced_accuracy": {
                    "point": point,
                    "lower": point - half,
                    "upper": point + half,
                }
            }
        }

    return {
        "majority": entry(majority),
        "logistic_regression": entry(logistic),
        "gradient_boosting": entry(gbm),
    }


def test_escalation_requires_more_than_the_incumbents_ci_half_width():
    decision = baseline.escalation_decision(_reports(0.50, 0.80, 0.82, 0.05))
    assert decision["steps"][0]["challenger_replaces_incumbent"] is True
    # +0.02 does not clear a 0.05 bar.
    assert decision["steps"][1]["challenger_replaces_incumbent"] is False
    assert decision["surviving_model"] == "logistic_regression"


def test_escalation_lets_a_clear_winner_through():
    decision = baseline.escalation_decision(_reports(0.50, 0.70, 0.90, 0.05))
    assert decision["surviving_model"] == "gradient_boosting"


def test_escalation_gives_a_tie_to_the_simpler_model():
    decision = baseline.escalation_decision(_reports(0.50, 0.80, 0.80, 0.05))
    assert decision["surviving_model"] == "logistic_regression"


# --------------------------------------------------------------------------
# The generated report, when this host has it
# --------------------------------------------------------------------------

RESULTS = DOCS_DIR / "grade_baseline_results.json"


@pytest.mark.skipif(not RESULTS.is_file(), reason="baselines not run on this host")
def test_generated_report_declares_the_test_split_untouched():
    payload = json.loads(RESULTS.read_text())
    assert payload["test_split"]["loaded"] is False
    assert payload["test_split"]["inspected"] is False
    assert payload["test_split"]["metrics_calculated"] is False
    assert payload["counts"]["train_patients"] == 298
    assert payload["counts"]["val_patients"] == 99


@pytest.mark.skipif(not RESULTS.is_file(), reason="baselines not run on this host")
def test_generated_report_carries_every_required_metric_with_an_interval():
    payload = json.loads(RESULTS.read_text())
    for row in payload["comparison"]:
        for metric in (
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "f1",
            "roc_auc",
            "pr_auc",
        ):
            assert metric in row, f"{row['model']} is missing {metric}"
            assert row[metric]["point"] is not None


@pytest.mark.skipif(not RESULTS.is_file(), reason="baselines not run on this host")
def test_generated_report_keeps_the_exposure_caveat():
    payload = json.loads(RESULTS.read_text())
    breakdown = payload["models"]["logistic_regression"]["exposure_breakdown"]
    assert breakdown["strata"]["exposed"]["grade_2_3"] == 0
    assert breakdown["strata"]["exposed"]["estimable"] is False
    assert "confounded" in breakdown["interpretation_limit"] or "confound" in (
        breakdown["interpretation_limit"]
    )
