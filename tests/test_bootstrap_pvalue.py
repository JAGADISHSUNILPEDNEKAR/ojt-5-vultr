"""The bootstrap-test p-value of D6 (pvalue_percentile_inversion), its gate (D7, D11) and its use in H2 and H3.
Synthetic numbers only; nothing reads case data."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from ml.eval import hypotheses as hy
from ml.eval import protocol, stats


def test_the_formula_counts_ties_in_both_tails():
    out = stats.bootstrap_test_pvalue([-1.0, 1.0, 2.0, 3.0])  # B = 4: P- = 2/5, P+ = 4/5
    assert (out["p_minus"], out["p_plus"], out["p_value"], out["tie_mass"], out["status"]) == (0.4, 0.8, 0.8, 0.0, "ok")
    tied = stats.bootstrap_test_pvalue([0.0, 1.0, 2.0, 3.0])  # a tie counts on both sides: P- = 2/5, P+ = 5/5
    assert (tied["p_minus"], tied["p_plus"], tied["p_value"], tied["tie_mass"]) == (0.4, 1.0, 0.8, 0.25)
    smallest = stats.bootstrap_test_pvalue(np.ones(9_999) + np.arange(9_999) * 1e-6)  # never below 2 / (B + 1)
    assert smallest["p_value"] == pytest.approx(2 / 10_000)


def test_a_degenerate_distribution_gives_one_and_bad_input_is_refused():
    assert stats.bootstrap_test_pvalue([0.3] * 50)["p_value"] == 1.0
    assert stats.bootstrap_test_pvalue([0.3] * 50)["status"] == "degenerate"
    for bad in ([], [1.0, float("nan")], [[1.0, 2.0]]):
        with pytest.raises(ValueError):
            stats.bootstrap_test_pvalue(bad)


def test_the_index_matrix_reproduces_the_earlier_row_by_row_draws_and_is_hashable():
    n, b, seed = 37, 500, 0
    rng = np.random.default_rng(seed)
    earlier = np.stack([rng.integers(0, n, size=n) for _ in range(b)])
    idx = stats.bootstrap_index_matrix(n, b, seed)
    assert np.array_equal(idx, earlier)  # so every CI computed before this patch is unchanged
    assert stats.index_matrix_sha256(idx) == stats.index_matrix_sha256(stats.bootstrap_index_matrix(n, b, seed))
    assert stats.index_matrix_sha256(idx) != stats.index_matrix_sha256(stats.bootstrap_index_matrix(n, b, seed + 1))
    with pytest.raises(ValueError):
        stats.bootstrap_index_matrix(0, 10)


def _approve(monkeypatch, keys=hy.PVALUE_KEYS + ("bootstrap_resamples",), b=None, freeze=True):
    if freeze:  # as G1-EVAL-B would after T-1: the n = 250 matrix frozen at B and seed 0
        monkeypatch.setattr(stats, "FROZEN_INDEX_MATRICES", {250: stats.index_matrix_sha256(stats.bootstrap_index_matrix(250, b or 10_000, 0))})
    table = dict(protocol.PARAMS_BY_KEY)
    for key in keys:
        table[key] = dataclasses.replace(table[key], status=protocol.STATUS_APPROVED)
    if b is not None:
        table["bootstrap_resamples"] = dataclasses.replace(table["bootstrap_resamples"], value=b)
    monkeypatch.setattr(protocol, "PARAMS_BY_KEY", table)


def _withdraw(monkeypatch, keys):
    table = dict(protocol.PARAMS_BY_KEY)
    for key in keys:
        table[key] = dataclasses.replace(table[key], status=protocol.STATUS_PROPOSED_HERE)
    monkeypatch.setattr(protocol, "PARAMS_BY_KEY", table)


def test_the_gate_names_each_reason_in_order(monkeypatch):
    # G1-EVAL-A approved the three p-value keys; B waits for G1-EVAL-B (after T-1)
    assert hy.pvalue_blocker("H3", 250, 10_000) == "BLOCKED: B is not the approved bootstrap_resamples"
    with monkeypatch.context() as m:
        _withdraw(m, hy.PVALUE_KEYS)
        assert hy.pvalue_blocker("H3", 250, 10_000) == "BLOCKED: pvalue_percentile_inversion is not approved"
        _approve(m, keys=("pvalue_percentile_inversion", "pvalue_sidedness"))
        assert hy.pvalue_blocker("H3", 250, 10_000) == "BLOCKED: inference_min_patients is not approved"
    _approve(monkeypatch)
    assert hy.pvalue_blocker("H3", 250, 10_000) is None
    assert hy.pvalue_blocker("H3", 250, 9_999) == "BLOCKED: B is not the approved bootstrap_resamples"
    assert "below H3's implementation guard of 95" in hy.pvalue_blocker("H3", 94, 10_000)
    assert "below H2's implementation guard of 100" in hy.pvalue_blocker("H2", 99, 10_000)
    assert "not the calibrated n = 250" in hy.pvalue_blocker("H3", 95, 10_000)  # D11: a floor is not an authorisation
    assert "not the calibrated n = 250" in hy.pvalue_blocker("H2", 251, 10_000)


def _h3_inputs(n_patients, better):
    rng = np.random.default_rng(1)
    rows, scores = [], []
    for i in range(n_patients):
        for c in hy.DETECTION_CONDITIONS:
            risk = float(rng.uniform(0, 1))
            dice = 1.0 - risk
            for region in ("ET", "TC"):
                rows.append({"case_id": f"P{i:04d}", "model_id": "M0", "condition_id": c, "region": region, "dice": dice})
            noise = rng.normal(0, 1.0)
            scores += [{"case_id": f"P{i:04d}", "model_id": "M0", "condition_id": c, "detector": "entropy", "score": risk + noise},
                       {"case_id": f"P{i:04d}", "model_id": "M0", "condition_id": c, "detector": "tta_disagreement",
                        "score": risk + (0.05 if better else 3.0) * rng.normal()},
                       {"case_id": f"P{i:04d}", "model_id": "M0", "condition_id": c, "detector": "ensemble_disagreement",
                        "score": risk + (0.05 if better else 3.0) * rng.normal()}]
    return pd.DataFrame(rows), pd.DataFrame(scores)


def test_h3_decides_only_at_the_calibrated_n_and_in_the_stated_direction(monkeypatch):
    _approve(monkeypatch, b=200)
    per_case, scores = _h3_inputs(250, better=True)
    out = hy.h3(per_case, scores, n_resamples=200)
    assert out["blocked_by"] is None and out["supported"] is True
    assert all(r["p_value"] is not None and r["aurc_difference"] > 0 and r["p_holm"] < 0.05 for r in out["rows"])
    worse_case, worse_scores = _h3_inputs(250, better=False)
    worse = hy.h3(worse_case, worse_scores, n_resamples=200)
    assert worse["blocked_by"] is None and worse["supported"] is False  # a small p in the wrong direction is not a claim
    small_case, small_scores = _h3_inputs(120, better=True)
    blocked = hy.h3(small_case, small_scores, n_resamples=200)
    assert blocked["supported"] is None and "not the calibrated n = 250" in blocked["blocked_by"]
    assert all(r["p_value"] is None for r in blocked["rows"])


def test_each_p_value_key_is_required_on_its_own(monkeypatch):
    keys = ("pvalue_percentile_inversion", "pvalue_sidedness", "inference_min_patients")  # D6, D7, D11, named here, not read from the code
    assert hy.PVALUE_KEYS == keys
    for missing in keys:
        with monkeypatch.context() as m:
            _approve(m)
            _withdraw(m, (missing,))
            assert hy.pvalue_blocker("H3", 250, 10_000) == f"BLOCKED: {missing} is not approved"


def test_h3_applies_holm_over_its_two_contrasts(monkeypatch):
    def contrast(per_case, scores, *, detector, **kw):
        p = {"tta_disagreement": 0.03, "ensemble_disagreement": 0.04}[detector]
        return {"detector": detector, "aurc_difference": 0.1, "ci_low": 0.01, "ci_high": 0.2, "p_value": p, "p_status": "ok"}
    monkeypatch.setattr(hy, "h3_contrast", contrast)
    out = hy.h3(None, None)
    assert [r["p_holm"] for r in out["rows"]] == [0.06, 0.06]  # unadjusted both would be below 0.05
    assert out["supported"] is False
