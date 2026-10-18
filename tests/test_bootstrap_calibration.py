"""The calibration study's candidate procedure and fast statistics: exactness, edge cases, determinism (synthetic)."""

import numpy as np
import pytest

from ml.eval import bootstrap_calibration as bc
from ml.eval import detection, hypotheses


def _cube(rng, n=40, c=5, zeros=0.15, ties=True):
    cube = rng.uniform(0.2, 1.0, size=(n, c, 2))
    if ties:
        cube = np.round(cube, 1)
    return np.where(rng.random((n, c, 2)) < zeros, 0.0, cube)


# -- exactness of the fast statistics --------------------------------------------------

def test_index_matrix_reproduces_the_sequential_stream_of_the_current_bootstrap():
    idx = bc.index_matrix(17, 6, seed=0)
    rng = np.random.default_rng(0)
    assert all(np.array_equal(idx[b], rng.integers(0, 17, size=17)) for b in range(6))
    counts = bc.resample_counts(idx)
    assert all(np.array_equal(counts[b], np.bincount(idx[b], minlength=17)) for b in range(6))
    assert bc.index_matrix_sha256(idx) == bc.index_matrix_sha256(bc.index_matrix(17, 6, seed=0)) != bc.index_matrix_sha256(bc.index_matrix(17, 6, seed=1))


@pytest.mark.parametrize("n", [30, 101])
def test_worst_decile_bootstrap_equals_explicit_resampling(n):
    rng = np.random.default_rng(n)
    cube = _cube(rng, n=n)
    idx = bc.index_matrix(n, 60, seed=3)
    idx[0] = n - 1  # a resample made of one high-ranked patient: forces the full-length fallback
    wd = bc.WorstDecileGain(cube)
    boots = wd.bootstrap(bc.resample_counts(idx))
    explicit = np.array([hypotheses._worst_decile_gain(cube[i]) for i in idx])
    assert np.allclose(boots, explicit, atol=1e-12) and wd.estimate() == pytest.approx(hypotheses._worst_decile_gain(cube))
    loo = np.array([hypotheses._worst_decile_gain(np.delete(cube, i, axis=0)) for i in range(n)])
    assert np.allclose(wd.jackknife(), loo, atol=1e-12)


def test_permutation_statistic_equals_explicit_arm_swaps():
    rng = np.random.default_rng(7)
    cube = _cube(rng, n=50)
    swaps = rng.random((5, 50)) < 0.5
    wd = bc.WorstDecileGain(cube)
    explicit = [hypotheses._worst_decile_gain(np.where(s[:, None, None], cube[:, :, ::-1], cube)) for s in swaps]
    assert np.allclose(wd.permutation(swaps), explicit, atol=1e-12)


@pytest.mark.parametrize("ties", [False, True])
def test_weighted_aurc_equals_the_reference_on_explicit_resamples(ties):
    rng = np.random.default_rng(11)
    n, c = 25, 4
    risk = rng.uniform(size=(n, c))
    base, det = risk + rng.normal(0, 0.3, (n, c)), risk + rng.normal(0, 0.2, (n, c))
    if ties:
        base, det = np.round(base, 1), np.round(det, 1)
    diff = bc.AURCDifference(risk, base, det)
    idx = bc.index_matrix(n, 30, seed=5)
    boots = diff.bootstrap(bc.resample_counts(idx))
    ref = lambda i, s: detection.aurc(risk[i].ravel(), -s[i].ravel())  # noqa: E731
    explicit = np.array([ref(i, base) - ref(i, det) for i in idx])
    assert np.allclose(boots, explicit, atol=1e-12)
    assert diff.estimate() == pytest.approx(ref(np.arange(n), base) - ref(np.arange(n), det), abs=1e-12)
    loo = np.array([ref(np.delete(np.arange(n), i), base) - ref(np.delete(np.arange(n), i), det) for i in range(n)])
    assert np.allclose(diff.jackknife(), loo, atol=1e-12)


def test_fraction_below_gain_equals_explicit_resampling():
    rng = np.random.default_rng(2)
    cube = _cube(rng, n=40)
    fb = bc.FractionBelowGain(cube)
    idx = bc.index_matrix(40, 20, seed=1)
    explicit = [np.mean((cube[i, :, 0] < 0.5).mean(axis=1) - (cube[i, :, 1] < 0.5).mean(axis=1)) for i in idx]
    assert np.allclose(fb.bootstrap(bc.resample_counts(idx)), explicit)


# -- the candidate p-value: edge cases ------------------------------------------------

def test_p_below_alpha_implies_the_percentile_interval_excludes_zero():
    rng = np.random.default_rng(0)
    for trial in range(3000):
        b = int(rng.choice([199, 999]))
        boots = np.round(rng.normal(rng.normal(0, 0.03), 0.01, b), 3) if trial % 2 else rng.normal(rng.normal(0, 0.03), 0.01, b)
        for conf in (0.95, 0.975, 1 - 0.05 / 3):
            out = bc.percentile_inversion(0.0, boots, confidence=conf)
            if out["p"] < 1 - conf:
                assert out["ci_low"] > 0 or out["ci_high"] < 0


def test_degenerate_and_tied_bootstrap_distributions():
    assert bc.percentile_inversion(0.0, np.zeros(999))["p"] == 1.0  # every replicate at 0: both tails full
    flat = bc.percentile_inversion(0.01, np.full(999, 0.01))
    assert flat["p"] == 1.0 and flat["status"] == "degenerate"  # no variability is never evidence
    half = bc.percentile_inversion(0.0, np.r_[np.zeros(500), np.full(499, 0.01)])
    assert half["tie_mass"] == pytest.approx(500 / 999) and half["p"] == 1.0  # ties count in both tails
    strong = bc.percentile_inversion(0.05, np.full(999, 0.05) + np.linspace(0, 1e-3, 999))
    assert strong["p"] == pytest.approx(2 / 1000)  # the smallest attainable value, 2 / (B + 1)
    assert bc.bca_inversion(0.0, np.zeros(99), np.zeros(10))["status"] == "degenerate"


def test_bca_reduces_to_the_percentile_p_without_bias_or_acceleration():
    rng = np.random.default_rng(4)
    boots = np.sort(rng.normal(0.02, 0.01, 9999))
    boots = np.r_[boots, 2 * 0.02 - boots][::2]  # symmetric about the estimate: z0 = 0
    jack = np.r_[np.linspace(-1, 1, 51)]  # symmetric influence: a = 0
    bca = bc.bca_inversion(0.02, boots, jack)
    assert abs(bca["a"]) < 1e-12 and abs(bca["z0"]) < 0.02
    assert bca["p"] == pytest.approx(bc.percentile_inversion(0.02, boots)["p"], rel=0.1)


def test_holm_directional_decisions_and_minimum_sizes():
    assert bc.holm_directional([0.001, 0.04], [0.02, 0.01]) == [True, True]
    assert bc.holm_directional([0.03, 0.04], [0.02, 0.01]) == [False, False]  # 0.03 x 2 > 0.05
    assert bc.holm_directional([0.001, 0.001], [-0.02, 0.01]) == [False, True]  # direction required
    assert bc.eligibility_status("H2", 99) == "insufficient patients" and bc.eligibility_status("H2", 100) == "ok"
    assert bc.eligibility_status("H3", 30) == "ok"


# -- generators and determinism ---------------------------------------------------------

def test_generators_hit_their_targets_and_exchangeable_nulls_are_zero():
    pop = bc.population_h2(bc.H2Spec(failure_rate=0.10), n=20_000, seed=1)
    assert all(abs(v["zero_rate_ref"] - 0.10) < 0.01 for v in pop.values())
    exch = bc.population_h2(bc.H2Spec(failure_rate=0.0), n=20_000, seed=2)
    assert all(abs(v["theta"]) < 0.003 and abs(v["fraction_below_gain"]) < 0.005 for v in exch.values())
    h3 = bc.population_h3(bc.H3Spec(), n=4_000, seed=3)
    assert abs(h3["theta_tta"]) < 0.003 and abs(h3["theta_ensemble"]) < 0.003


def test_trials_are_deterministic_and_record_every_method():
    counts = bc.resample_counts(bc.index_matrix(100, 99))
    a = bc.h2_trial(bc.H2Spec(), 100, 42, counts)
    b = bc.h2_trial(bc.H2Spec(), 100, 42, counts)
    assert a == b and set(a["regions"]["ET"]) >= {"p_pct", "p_bca", "p_fb", "tie_mass", "status"}
    h3 = bc.h3_trial(bc.H3Spec(), 40, 1, bc.resample_counts(bc.index_matrix(40, 99)))
    assert set(h3["contrasts"]) == {"tta_disagreement", "ensemble_disagreement"} and len(h3["family_supported"]) == 2


def test_quick_profile_runs_end_to_end():
    scenarios = [s for s in bc.default_scenarios("quick") if s.name in ("H2_null_exch_f05_n100", "H3_null_exch_n95")]
    rows = bc.run(scenarios, workers=1)
    summary = [bc.summarise(s, rows[s.name]) for s in scenarios]
    assert all(x["trials"] == 4 and x["resamples"] == 199 for x in summary)
    assert "reject_two_sided@0.0500" in summary[0]["members"]["ET"]["methods"]["p_pct"]
    again = bc.run(scenarios[:1], workers=1, done={scenarios[0].name: rows[scenarios[0].name][:2]})
    strip = lambda rs: [{k: v for k, v in r.items() if k != "seconds"} for r in rs]  # noqa: E731
    assert strip(again[scenarios[0].name]) == strip(rows[scenarios[0].name])  # resuming reproduces the trials it recomputes


def test_cli_writes_rows_and_renders_tables(tmp_path, capsys):
    out = str(tmp_path / "quick.json")
    assert bc.main(["--profile", "quick", "--workers", "1", "--only", "H3_null_exch_n95", "--out", out]) == 0
    capsys.readouterr()
    assert bc.main(["--tables", out]) == 0
    text = capsys.readouterr().out
    assert "H3_null_exch_n95" in text and "Gate (p_pct)" in text
