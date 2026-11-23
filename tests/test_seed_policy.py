"""SH-1's seed policy (DD-23). Synthetic per-case rows only."""
import inspect

import numpy as np
import pandas as pd
import pytest

from ml.eval import hypotheses as hy
from ml.eval import results
from ml.eval import seed_policy as sp

ALL_VALID = {"M0": {0: True, 1: True, 2: True}, "M1": {0: True}, "M3": {0: True, 1: True, 2: True}}


def _rows(arms=(("M0", (0, 1, 2)), ("M3", (0, 1, 2)), ("M1", (0,))), n=12, conditions=("clean", "absent__t1")):
    rng = np.random.default_rng(3)
    out = []
    for arm, seeds in arms:
        for seed in seeds:
            for i in range(n):
                for c in conditions:
                    for r in ("WT", "TC", "ET"):
                        out.append({"case_id": f"SYN-{i:04d}", "cohort": "synthetic", "model_id": arm, "seed": seed,
                                    "condition_id": c, "region": r, "dice": float(rng.uniform(0.5, 1.0))})
    return pd.DataFrame(out)


def test_verdicts_are_required_for_exactly_the_planned_seeds():
    assert sp.valid_seeds(ALL_VALID) == {"M0": (0, 1, 2), "M1": (0,), "M3": (0, 1, 2)}
    with pytest.raises(ValueError, match="exactly its planned seeds"):
        sp.valid_seeds({"M0": {0: True, 1: True}})  # a missing verdict is never a default
    with pytest.raises(ValueError, match="exactly its planned seeds"):
        sp.valid_seeds({"M1": {0: True, 1: True}})  # an unplanned seed
    with pytest.raises(ValueError, match="True or False"):
        sp.valid_seeds({"M1": {0: 1}})
    with pytest.raises(ValueError, match="planned arm"):
        sp.valid_seeds({"M9": {0: True}})


def test_within_one_arm_all_valid_seeds_between_arms_the_shared_ones():
    valid = sp.valid_seeds(ALL_VALID)
    assert sp.contrast_seeds(valid, "M0") == (0, 1, 2)  # H1
    assert sp.contrast_seeds(valid, "M3", "M0") == (0, 1, 2)  # H2 while both keep every seed
    assert sp.contrast_seeds(valid, "M3", "M1") == (0,)  # SH-1's example
    lost = sp.valid_seeds({**ALL_VALID, "M0": {0: True, 1: False, 2: True}})
    assert sp.contrast_seeds(lost, "M3", "M0") == (0, 2) and sp.contrast_seeds(lost, "M0") == (0, 2)


def test_no_shared_valid_seed_is_not_estimable_and_has_no_sensitivity_version():
    valid = sp.valid_seeds({"M1": {0: False}, "M3": {0: True, 1: True, 2: True}, "M0": {0: True, 1: True, 2: True}})
    with pytest.raises(sp.NotEstimable, match="not estimable"):
        sp.contrast_seeds(valid, "M3", "M1")
    with pytest.raises(sp.NotEstimable):
        sp.sensitivity_rows(_rows(arms=(("M3", (0, 1, 2)),)), valid, "M3", "M1")
    with pytest.raises(sp.NotEstimable, match="no valid seed"):
        sp.contrast_seeds(valid, "M1")


def test_seeds_are_chosen_from_validity_alone():
    assert list(inspect.signature(sp.contrast_seeds).parameters) == ["valid", "arm", "ref"]  # no outcome reaches the choice


def test_contrast_rows_equal_seed_average_over_the_shared_seeds():
    df = _rows()
    valid = sp.valid_seeds(ALL_VALID)
    out = sp.contrast_rows(df, valid, "M3", "M1")
    assert out["seeds"] == (0,) and out["label"] == sp.CONFIRMATORY
    expected = pd.concat([results.seed_average(df[df.model_id == "M3"], "dice", seeds=(0,)),
                          results.seed_average(df[df.model_id == "M1"], "dice", seeds=(0,))], ignore_index=True)
    pd.testing.assert_frame_equal(out["rows"], expected)
    assert set(out["rows"]["n_seeds"]) == {1}


def test_an_invalid_seeds_rows_are_refused_and_a_valid_seed_without_rows_is_refused():
    df = _rows()
    lost = sp.valid_seeds({**ALL_VALID, "M3": {0: True, 1: False, 2: True}})
    with pytest.raises(ValueError, match="never analysed"):
        sp.contrast_rows(df, lost, "M3", "M0")
    ok = sp.contrast_rows(df[~((df.model_id == "M3") & (df.seed == 1))], lost, "M3", "M0")
    assert ok["seeds"] == (0, 2)
    with pytest.raises(ValueError, match="lack one of the seeds"):
        sp.contrast_rows(df[~((df.model_id == "M0") & (df.seed == 2) & (df.case_id == "SYN-0003"))], sp.valid_seeds(ALL_VALID), "M3", "M0")


def test_the_sensitivity_version_is_labelled_and_uses_every_valid_seed():
    df = _rows()
    out = sp.sensitivity_rows(df, sp.valid_seeds(ALL_VALID), "M3", "M1")
    assert out["label"] == sp.SENSITIVITY and out["seeds"] == {"M3": (0, 1, 2), "M1": (0,)}
    assert set(out["rows"].loc[out["rows"].model_id == "M3", "n_seeds"]) == {3}
    with pytest.raises(ValueError, match="already uses"):
        sp.sensitivity_rows(df, sp.valid_seeds(ALL_VALID), "M0", "M0")


def test_seed_spread_reports_each_seed_and_the_sd_per_arm():
    df = _rows()
    out = sp.seed_spread(df, sp.valid_seeds(ALL_VALID), "M0")
    row = out[(out.condition_id == "clean") & (out.region == "ET")].iloc[0]
    means = [df[(df.model_id == "M0") & (df.seed == s) & (df.condition_id == "clean") & (df.region == "ET")].dice.mean() for s in (0, 1, 2)]
    assert row["seed_0_mean"] == pytest.approx(means[0]) and row["sd_over_seeds"] == pytest.approx(np.std(means, ddof=1))
    one = sp.seed_spread(df, sp.valid_seeds(ALL_VALID), "M1")
    assert one["sd_over_seeds"].isna().all() and set(one["n_seeds"]) == {1}


def test_h2_on_the_policys_rows_equals_h2_on_hand_averaged_rows():
    from tests.test_hypotheses import FAST, synthetic
    base = synthetic(n=30)
    rng = np.random.default_rng(5)
    seeded = pd.concat([base.assign(seed=s, dice=np.clip(base["dice"] + rng.normal(0, 0.01, len(base)), 0, 1)) for s in (0, 1, 2)],
                       ignore_index=True)
    lost = sp.valid_seeds({"M0": {0: True, 1: True, 2: False}, "M3": {0: True, 1: True, 2: True}})
    seeded = seeded[~((seeded.model_id == "M0") & (seeded.seed == 2))]  # the invalid seed's outputs do not exist
    out = sp.contrast_rows(seeded, lost, "M3", "M0")
    assert out["seeds"] == (0, 1)
    by_hand = seeded[seeded.seed.isin([0, 1])].groupby(["case_id", "cohort", "model_id", "condition_id", "region"], as_index=False)["dice"].mean()
    mine, theirs = hy.h2(out["rows"], **FAST), hy.h2(by_hand, **FAST)
    assert [r["ni_conclusion"] for r in mine["rows"]] == [r["ni_conclusion"] for r in theirs["rows"]]
    assert [r["worst_decile_gain"] for r in mine["rows"]] == pytest.approx([r["worst_decile_gain"] for r in theirs["rows"]])
