"""Patch 33: EVAL-1 Q5's calibration, wired into evaluate() and the scored group's runs (DD-21). Synthetic data, stub models."""
import json

import numpy as np
import pandas as pd
import pytest

from ml.eval import calibration_ece as ce
from ml.eval import evaluate as ev
from ml.eval import evaluate_group as eg
from ml.eval import table_integrity
from ml.train.data import preprocess
from tests._synthetic import SYN_VAL, synthetic_root, syn_locked  # noqa: F401
from tests.test_eval_batch1 import PATCH, BrainIsEnhancing, _source
from tests.test_evaluate_group import N, Threshold, _models, _specs

CONDS = ("clean", "absent__t1")


def _spec(model_id="M3", seed=0, conds=CONDS):
    return ev.EvaluationSpec(cohort="synthetic", model_id=model_id, seed=seed, purpose="development", conditions=conds,
                             checkpoint_sha256="stub")


def test_evaluate_writes_the_bins_and_leaves_the_per_case_table_unchanged(synthetic_root, syn_locked, tmp_path):
    model = Threshold(0.1)
    ev.evaluate(_source(synthetic_root, syn_locked, tmp_path, name="a"), model, _spec(), out_csv=tmp_path / "plain.csv", patch_size=PATCH)
    ev.evaluate(_source(synthetic_root, syn_locked, tmp_path, name="b"), model, _spec(), out_csv=tmp_path / "with.csv",
                patch_size=PATCH, calibration_csv=tmp_path / "cal.csv")
    strip = lambda p: pd.read_csv(p).drop(columns=["inference_seconds"])  # noqa: E731
    pd.testing.assert_frame_equal(strip(tmp_path / "plain.csv"), strip(tmp_path / "with.csv"))
    df, manifest, _ = table_integrity.read_verified_table(tmp_path / "cal.csv")
    assert ce.validate_bins(df, N) == [] and len(df) == N * 3 * ce.N_BINS
    assert manifest["analysis"] == ce.ANALYSIS and manifest["n_cases"] == N and manifest["spec"]["model_id"] == "M3"
    assert "BraTS2021" not in json.dumps(manifest)
    study = ce.read_study_ece(tmp_path / "cal.csv", n_resamples=200)
    assert set(study) == set(ce.REGIONS) and all(0.0 <= study[r]["ci_low"] <= study[r]["mean_ece"] <= study[r]["ci_high"] <= 1.0 for r in ce.REGIONS)


def test_the_bins_are_the_ones_computed_directly_from_the_softmax(synthetic_root, syn_locked, tmp_path):
    from ml.eval import metrics
    from ml.eval.inference import predict_case
    model = Threshold(0.1)
    ev.evaluate(_source(synthetic_root, syn_locked, tmp_path, name="c"), model, _spec(conds=("clean",)), out_csv=tmp_path / "x.csv",
                patch_size=PATCH, calibration_csv=tmp_path / "cal.csv")
    df, _, _ = table_integrity.read_verified_table(tmp_path / "cal.csv")
    src = _source(synthetic_root, syn_locked, tmp_path, name="d")
    case_id = src.case_ids[0]
    raw = src.load(case_id)
    _, probs = predict_case(preprocess(raw["volumes"], None), model, device="cpu", patch_size=PATCH, return_probs=True)
    direct = ce.case_bins(probs, metrics.to_raw_brats(raw["seg_raw"], "brats2021"), ce.brain_mask(raw["volumes"]))
    mine = df[df.case_id == case_id]
    for r in ce.REGIONS:
        g = mine[mine.region == r].sort_values("bin")
        assert g["count"].tolist() == direct[r]["count"].tolist()
        np.testing.assert_allclose(g["sum_p"], direct[r]["sum_p"], rtol=1e-12)
        np.testing.assert_allclose(g["sum_y"], direct[r]["sum_y"], rtol=1e-12)


@pytest.mark.parametrize("spec, match", [(_spec(model_id="M1"), "registered for"), (_spec(seed=1), "registered for"),
                                         (_spec(conds=("absent__t1",)), "clean condition")])
def test_calibration_outside_q5s_scope_is_refused_before_any_case_is_read(synthetic_root, syn_locked, tmp_path, spec, match):
    with pytest.raises(ValueError, match=match):
        ev.evaluate(_source(synthetic_root, syn_locked, tmp_path, name="e"), Threshold(0.1), spec, out_csv=tmp_path / "x.csv",
                    patch_size=PATCH, calibration_csv=tmp_path / "cal.csv")
    assert not (tmp_path / "x.csv").exists() and not (tmp_path / "cal.csv").exists()


def test_an_existing_calibration_table_is_never_replaced(synthetic_root, syn_locked, tmp_path):
    (tmp_path / "cal.csv").write_text("x")
    with pytest.raises(Exception, match="exists"):
        ev.evaluate(_source(synthetic_root, syn_locked, tmp_path, name="f"), Threshold(0.1), _spec(), out_csv=tmp_path / "x.csv",
                    patch_size=PATCH, calibration_csv=tmp_path / "cal.csv")
    assert not (tmp_path / "x.csv").exists()


def test_a_stopped_run_seals_its_partial_bins_and_they_are_never_read(synthetic_root, syn_locked, tmp_path, monkeypatch):
    calls = {"n": 0}
    real = ev.predict_case

    def second_case_breaks(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:  # the second case's clean pass
            raise TypeError("synthetic implementation error")
        return real(*a, **k)

    monkeypatch.setattr(ev, "predict_case", second_case_breaks)
    with pytest.raises(ev.EvaluationStopped):
        ev.evaluate(_source(synthetic_root, syn_locked, tmp_path, name="g"), Threshold(0.1), _spec(), out_csv=tmp_path / "x.csv",
                    patch_size=PATCH, calibration_csv=tmp_path / "cal.csv")
    sealed = tmp_path / "incomplete" / "cal.stopped.csv"
    assert sealed.exists() and not (tmp_path / "cal.csv").exists()
    assert json.loads(table_integrity.manifest_path(sealed).read_text())["status"] == "STOPPED"
    assert len(pd.read_csv(sealed)) == 3 * ce.N_BINS  # the first case's bins only
    with pytest.raises(table_integrity.ResultIntegrityError, match="STOPPED"):
        ce.read_study_ece(sealed)


def test_the_group_assembles_m0_seed_0s_bins_equal_to_evaluate(synthetic_root, syn_locked, tmp_path):
    eg.run_group_chunk(_source(synthetic_root, syn_locked, tmp_path, name="h"), _models(), _specs(), case_range=(0, N),
                       work_dir=tmp_path / "w", patch_size=PATCH)
    out = eg.assemble_group(_source(synthetic_root, syn_locked, tmp_path, name="i"), _specs(), work_dir=tmp_path / "w",
                            out_dir=tmp_path / "o", patch_size=PATCH)
    group, manifest, _ = table_integrity.read_verified_table(tmp_path / "o" / "M0_s0_calibration.csv")
    pd.testing.assert_frame_equal(group, out["calibration"].reset_index(drop=True), check_dtype=False)
    ev.evaluate(_source(synthetic_root, syn_locked, tmp_path, name="j"), _models()[0], _specs()[0], out_csv=tmp_path / "alone.csv",
                patch_size=PATCH, calibration_csv=tmp_path / "alone_cal.csv")
    alone, _, _ = table_integrity.read_verified_table(tmp_path / "alone_cal.csv")
    pd.testing.assert_frame_equal(group, alone)
    assert manifest["checkpoint_sha256"] == "stub0" and manifest["spec"]["seed"] == 0


def test_validation_names_each_problem():
    case = {"case_id": "SYN-0001", "cohort": "synthetic"}
    ones = {r: {"count": np.full(ce.N_BINS, 2), "sum_p": np.full(ce.N_BINS, 1.0), "sum_y": np.full(ce.N_BINS, 1.0)} for r in ce.REGIONS}
    good = pd.DataFrame(ce.bin_rows(case, "M0", 0, ones), columns=list(ce.BIN_COLUMNS))
    assert ce.validate_bins(good, 1) == []
    assert ce.validate_bins(good, 2) == ["1 patients, expected 2"]
    assert ce.validate_bins(good.drop(index=0), 1) == [f"each patient and region needs exactly the {ce.N_BINS} bins",
                                                       "a patient's regions do not share one brain mask (their counts differ)"]
    assert ce.validate_bins(good.assign(sum_y=3.0), 1) == ["a sum lies outside [0, count]"]
    assert ce.validate_bins(good.assign(model_id="M1"), 1) == [f"a table holds one model and seed from {ce.ARMS}"]
    assert ce.validate_bins(good.assign(condition_id="absent__t1"), 1) == ["a row is not the clean condition"]
    assert ce.validate_bins(good.assign(count=0, sum_p=0.0, sum_y=0.0), 1) == ["a patient has no voxel inside the brain mask"]
    assert ce.validate_bins(good[good.region != "ET"], 1) == ["each patient needs all three regions"]
    assert ce.validate_bins(good.assign(count=-1), 1)[0] == "a count is negative or not whole"
    with pytest.raises(ValueError, match="nothing written"):
        ce.require_valid([], 1)
