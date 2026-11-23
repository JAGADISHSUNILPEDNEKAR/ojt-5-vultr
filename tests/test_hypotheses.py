"""Tier-1 hypothesis tests H1–H3 on synthetic per-case tables (ml.eval.hypotheses)."""

import numpy as np
import pandas as pd
import pytest

from ml.eval import hypotheses as hy
from ml.eval.metrics import REGIONS
from ml.eval.protocol import CLEAN, CONDITIONS_BY_ID, PRIMARY_CONDITIONS

FAST = dict(n_resamples=300, seed=0)


def synthetic(n=40, seed=0, t1ce_extra=0.15, flair_extra=0.10, m3_tail_gain=0.0, m3_clean_shift=0.0):
    """Seed-averaged per-case rows for M0 and M3 over clean + the 23 primary conditions."""
    rs = np.random.RandomState(seed)
    rows = []
    for i in range(n):
        base = rs.uniform(0.45, 0.95)
        for region in REGIONS:
            clean0 = float(np.clip(base + rs.normal(0, 0.01), 0, 1))
            for model in ("M0", "M3"):
                clean = float(np.clip(clean0 + (m3_clean_shift if model == "M3" else 0.0) + rs.normal(0, 0.005), 0, 1))
                rows.append((f"c{i:03d}", model, CLEAN, region, clean))
                for cond in PRIMARY_CONDITIONS:
                    seq = CONDITIONS_BY_ID[cond].sequence
                    drop = 0.05 + rs.normal(0, 0.02)
                    drop += t1ce_extra if region in ("ET", "TC") and seq == "t1ce" else 0.0
                    drop += flair_extra if region == "WT" and seq in ("flair", "t2") else 0.0
                    dice = clean - drop
                    if model == "M3" and dice < 0.6:
                        dice += m3_tail_gain
                    rows.append((f"c{i:03d}", model, cond, region, float(np.clip(dice, 0, 1))))
    return pd.DataFrame(rows, columns=["case_id", "model_id", "condition_id", "region", "dice"]).assign(cohort="synthetic")


def test_h1_is_supported_when_t1ce_degradations_hurt_et_and_tc_most():
    out = hy.h1(synthetic(), **FAST)
    assert out["supported"] is True
    rows = {r["region"]: r for r in out["rows"]}
    assert rows["ET"]["hodges_lehmann_d"] == pytest.approx(0.15, abs=0.03) and rows["ET"]["p_holm"] < 0.05
    assert all(r["p_holm"] >= r["p_wilcoxon"] for r in out["rows"])  # Holm over the 3 regions
    assert rows["WT"]["target_sequences"] == ("flair", "t2")


def test_h1_is_not_supported_without_a_t1ce_effect():
    out = hy.h1(synthetic(t1ce_extra=0.0), **FAST)
    assert out["supported"] is False


def test_incomplete_or_duplicated_patients_are_refused_not_dropped():
    df = synthetic(n=12)
    with pytest.raises(ValueError, match="lack a required"):
        hy.h1(df[~((df.case_id == "c003") & (df.condition_id == "absent__t1ce"))], **FAST)
    with pytest.raises(ValueError, match="seed-average first"):
        hy.h1(pd.concat([df, df.head(1)]), **FAST)
    with pytest.raises(ValueError, match="one cohort"):
        hy.h1(pd.concat([df, df.assign(cohort="other")]), **FAST)


def test_h2_needs_non_inferiority_and_a_worst_decile_gain_in_every_region():
    out = hy.h2(synthetic(m3_tail_gain=0.10), **FAST)
    assert out["supported"] is True
    assert all(r["ni_conclusion"] == "non-inferior" and r["wd_ci_low"] > 0 for r in out["rows"])
    assert out["per_region_partial_claims"] == "BLOCKED: B is not the approved bootstrap_resamples"  # B waits for G1-EVAL-B (after T-1)
    worse_clean = hy.h2(synthetic(m3_tail_gain=0.10, m3_clean_shift=-0.03), **FAST)
    assert worse_clean["supported"] is False and {r["ni_conclusion"] for r in worse_clean["rows"]} == {"inferior"}
    assert hy.h2(synthetic(m3_tail_gain=0.0), **FAST)["supported"] is False


def test_h3_estimates_both_contrasts_but_waits_for_the_bootstrap_p_value_convention():
    df = synthetic(n=30)
    m0 = df[df.model_id == "M0"].pivot_table(index=["case_id", "condition_id"], columns="region", values="dice")
    risk = 1 - np.minimum(m0["ET"], m0["TC"])
    rs = np.random.RandomState(1)
    scores = pd.concat([
        pd.DataFrame({"case_id": risk.index.get_level_values(0), "condition_id": risk.index.get_level_values(1),
                      "model_id": "M0", "detector": name, "score": values})
        for name, values in (("entropy", rs.uniform(size=len(risk))),
                             ("tta_disagreement", risk.to_numpy() + rs.normal(0, 0.01, len(risk))),
                             ("ensemble_disagreement", risk.to_numpy() + rs.normal(0, 0.02, len(risk))))
    ])
    out = hy.h3(df, scores, **FAST)
    assert out["supported"] is None and out["blocked_by"] == "BLOCKED: B is not the approved bootstrap_resamples"  # G1-EVAL-B, after T-1
    for row in out["rows"]:
        assert row["n_conditions"] == 24 and row["aurc_difference"] > 0 and row["ci_excludes_zero"]
        assert row["aurc_detector"] < row["aurc_baseline"] and row["p_value"] is None


def test_the_bootstrap_resamples_whole_patients():
    rs = np.random.RandomState(2)
    plane = rs.uniform(size=(25, 6))
    cube = np.stack([plane, plane], axis=2)  # two identical planes per patient
    out = hy.patient_cluster_bootstrap(cube, lambda c: float(np.abs(c[:, :, 0] - c[:, :, 1]).max()), n_resamples=200)
    assert out["ci_low"] == out["ci_high"] == 0.0  # would not hold if conditions were resampled independently
    assert out["method"] == "percentile, patient-clustered" and out["n_patients"] == 25
