"""Hand-computed checks for ml.eval.stats (RRD ST-01 to ST-07)."""

import math

import numpy as np
import pytest

from ml.eval import stats as s


def test_hodges_lehmann_hand_example():
    # Walsh averages of [1, 2, 9]: 1, 1.5, 5, 2, 5.5, 9 -> median of the six = (2 + 5) / 2
    assert s.hodges_lehmann([1, 2, 9]) == pytest.approx(3.5)
    assert s.hodges_lehmann([-0.02, -0.02, -0.02]) == pytest.approx(-0.02)


def test_holm_hand_example():
    adjusted = s.holm_adjust([0.01, 0.04, 0.03, 0.005])
    # sorted 0.005,0.01,0.03,0.04 -> x4,x3,x2,x1 = 0.02,0.03,0.06,0.04 -> running max 0.02,0.03,0.06,0.06
    assert adjusted.tolist() == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one_and_rejects_bad_input():
    assert s.holm_adjust([0.6, 0.7]).tolist() == [1.0, 1.0]
    with pytest.raises(ValueError):
        s.holm_adjust([0.1, math.nan])


def test_bootstrap_is_deterministic_and_brackets_the_estimate():
    values = np.linspace(0.5, 1.0, 50)
    a = s.bootstrap_ci(values, n_resamples=2000, seed=7)
    b = s.bootstrap_ci(values, n_resamples=2000, seed=7)
    assert a == b
    assert a.low < a.estimate < a.high
    assert a.estimate == pytest.approx(values.mean())


def test_bootstrap_of_constant_values_is_degenerate():
    res = s.bootstrap_ci([0.9] * 20, n_resamples=500)
    assert res.low == res.high == pytest.approx(0.9)


def test_statistics_refuse_undefined_values():
    with pytest.raises(ValueError, match="non-finite"):
        s.bootstrap_ci([0.9, math.nan, 0.8])
    with pytest.raises(ValueError, match="non-finite"):
        s.hodges_lehmann([0.1, math.inf])
    with pytest.raises(ValueError, match="1-D"):
        s.bootstrap_ci(np.ones((3, 3)))


def test_wilcoxon_reports_zero_differences_and_all_zero_case():
    x = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
    y = [0.9, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    out = s.wilcoxon_signed_rank(x, y)
    assert (out["n"], out["n_zero"], out["n_used"]) == (7, 1, 6)
    assert out["status"] == "ok" and 0 < out["pvalue"] < 0.05
    same = s.wilcoxon_signed_rank(x, x)
    assert same["status"].startswith("undefined") and math.isnan(same["pvalue"])


def test_wilcoxon_requires_pairs():
    with pytest.raises(ValueError, match="paired"):
        s.wilcoxon_signed_rank([0.1, 0.2], [0.1])


def test_paired_comparison_contains_hl_ci():
    rng = np.random.default_rng(1)
    base = rng.uniform(0.6, 0.95, 40)
    out = s.paired_comparison(base - 0.03, base, n_resamples=500)
    assert out["hodges_lehmann"] == pytest.approx(-0.03)
    assert out["hl_ci_low"] == pytest.approx(-0.03) and out["hl_ci_high"] == pytest.approx(-0.03)


def test_non_inferiority_margin_logic():
    ok = s.non_inferiority([-0.2, 0.1, -0.3, 0.0, 0.2, -0.1] * 10, -1.0, n_resamples=1000)
    assert ok["non_inferior"] and ok["ci_low"] > -1.0
    bad = s.non_inferiority([-1.5, -1.2, -2.0, -0.9] * 10, -1.0, n_resamples=1000)
    assert not bad["non_inferior"]


def test_non_inferiority_direction_and_three_way_conclusion():
    # differences are new - reference (M3 - M0) in Dice points
    better = s.non_inferiority([0.5, 0.2, 0.4, 0.3] * 10, -1.0, n_resamples=500)
    assert better["conclusion"] == "non-inferior" and better["mean_difference_points"] > 0
    crossing = s.non_inferiority([-3.0, 1.0, -2.0, 0.5, -1.5, 0.8] * 5, -1.0, n_resamples=2000)
    assert crossing["ci_low"] < -1.0 < crossing["ci_high"]
    assert crossing["conclusion"] == "inconclusive" and crossing["non_inferior"] is False
    worse = s.non_inferiority([-2.0, -2.5, -1.8, -2.2] * 10, -1.0, n_resamples=500)
    assert worse["conclusion"] == "inferior"


def test_non_inferiority_rejects_a_positive_margin():
    with pytest.raises(ValueError, match="negative"):
        s.non_inferiority([0.1, 0.2, 0.3], 1.0)


def test_paired_comparison_resamples_patients_jointly():
    # A shared per-patient offset cancels in the paired difference: the CI is degenerate.
    rng = np.random.default_rng(2)
    patient_effect = rng.uniform(0.2, 0.9, 50)
    out = s.paired_comparison(patient_effect + 0.01, patient_effect, n_resamples=300)
    assert out["hl_ci_low"] == pytest.approx(0.01) and out["hl_ci_high"] == pytest.approx(0.01)
    assert out["hl_kind"].startswith("paired")


def test_worst_decile_and_fraction_below():
    values = [0.1, 0.2] + [0.9] * 18  # n = 20 -> worst ceil(2) cases
    assert s.worst_decile_mean(values) == pytest.approx(0.15)
    assert s.worst_decile_mean([0.3] + [1.0] * 10) == pytest.approx((0.3 + 1.0) / 2)  # n = 11 -> 2 cases
    assert s.fraction_below(values, 0.5) == pytest.approx(0.1)
    assert s.fraction_below([0.5, 0.49], 0.5) == pytest.approx(0.5)  # strict inequality


def test_describe_dice_is_internally_consistent():
    values = np.r_[np.full(45, 0.9), np.full(5, 0.2)]
    out = s.describe_dice(values, n_resamples=500)
    assert out["n"] == 50 and out["n_below"] == 5
    assert out["frac_below_0.5"] == pytest.approx(0.1)
    assert out["worst_decile_mean"] == pytest.approx(0.2)
    assert out["mean_ci_low"] <= out["mean"] <= out["mean_ci_high"]
