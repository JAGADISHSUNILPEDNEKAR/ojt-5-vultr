"""ET-presence reporting (Q6). Synthetic tables only."""
import numpy as np
import pandas as pd
import pytest

from ml.eval import et_presence as ep


def _table(ref, pred, model="M0", seed=0, condition="clean"):
    rows = [{"case_id": f"SYN-{i:04d}", "model_id": model, "seed": seed, "condition_id": condition, "region": "ET",
             "vol_ref_ml": r, "vol_pred_ml": p} for i, (r, p) in enumerate(zip(ref, pred))]
    other = [{**r, "region": "TC", "vol_ref_ml": 5.0, "vol_pred_ml": 0.0} for r in rows]  # ignored: not ET
    return pd.DataFrame(rows + other)


def test_wilson_intervals_match_known_values():
    lo, hi = ep.wilson_ci(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4) and hi == pytest.approx(0.9433, abs=1e-4)
    assert ep.wilson_ci(0, 10)[0] == 0.0 and ep.wilson_ci(10, 10)[1] == 1.0 and ep.wilson_ci(0, 0) == (None, None)
    with pytest.raises(ValueError):
        ep.wilson_ci(11, 10)


def test_the_two_by_two_table_sensitivity_and_specificity():
    ref = [1.0] * 6 + [0.0] * 4
    pred = [2.0, 1.0, 0.5, 3.0, 0.0, 0.0] + [0.0, 0.0, 0.0, 0.2]
    out = ep.et_presence(_table(ref, pred), model_id="M0")
    assert (out["tp"], out["fn"], out["fp"], out["tn"], out["n"]) == (4, 2, 1, 3, 10)
    assert out["sensitivity"] == pytest.approx(4 / 6) and out["specificity"] == pytest.approx(3 / 4)
    assert out["sensitivity_ci"] == pytest.approx(ep.wilson_ci(4, 6)) and out["specificity_ci"] == pytest.approx(ep.wilson_ci(3, 4))


def test_the_auroc_is_withheld_below_ten_absent_references_and_equals_the_present_class_auroc_above():
    out = ep.et_presence(_table([1.0] * 6 + [0.0] * 4, [1.0] * 10), model_id="M0")
    assert out["auroc_predicted_et_volume"] is None and "withheld" in out["auroc_status"] and out["n_reference_et_absent"] == 4
    rng = np.random.default_rng(0)
    ref = np.r_[np.ones(20), np.zeros(12)]
    pred = np.r_[rng.uniform(0.5, 3, 20), rng.uniform(0, 1, 12)]
    out = ep.et_presence(_table(ref, pred), model_id="M0")
    from sklearn.metrics import roc_auc_score
    assert out["auroc_status"] == "ok" and out["auroc_predicted_et_volume"] == pytest.approx(roc_auc_score(ref > 0, pred))


def test_only_the_named_model_seed_and_condition_and_one_row_per_case():
    t = pd.concat([_table([1.0, 0.0], [1.0, 0.0]), _table([1.0, 1.0], [0.0, 0.0], seed=1), _table([0.0], [1.0], condition="absent__t1")])
    out = ep.et_presence(t, model_id="M0")
    assert (out["tp"], out["tn"], out["n"]) == (1, 1, 2)
    with pytest.raises(ValueError, match="no ET rows"):
        ep.et_presence(t, model_id="M3")
    with pytest.raises(ValueError, match="more than one"):
        ep.et_presence(pd.concat([_table([1.0], [1.0]), _table([1.0], [1.0])]), model_id="M0")
