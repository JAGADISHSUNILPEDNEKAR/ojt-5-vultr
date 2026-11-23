"""failed_case_policy, REG-12 option P1: a failed case-condition gets the worst value of every metric in every region.
Synthetic arrays, synthetic cases and stub models only; nothing reads hold-out data or a real checkpoint."""
import numpy as np
import pandas as pd

from ml.eval import detection, lesionwise, metrics, protocol, results
from ml.eval import analysis
from ml.eval import evaluate as ev
from tests._synthetic import SYN_VAL, synthetic_root, syn_locked  # noqa: F401
from tests.test_eval_batch1 import CONDS, PATCH, AlwaysFails, BrainIsEnhancing, _errors, _source, _spec

SPACING = (1.0, 1.0, 1.0)


def _ref_without_et():
    ref = np.zeros((12, 12, 12), dtype=np.uint8)
    ref[3:8, 3:8, 3:8] = 2   # oedema
    ref[4:6, 4:6, 4:6] = 1   # necrotic core: TC present, ET absent
    return ref


def _scored(pred, ref):
    return lesionwise.merge_case_rows(metrics.score_case(pred, ref, SPACING), lesionwise.score_case_lesionwise(pred, ref, SPACING))


def test_an_empty_reference_region_scores_worst_not_both_empty_under_failure():
    ref = _ref_without_et()
    empty = np.zeros_like(ref)
    plain = {r["region"]: r for r in _scored(empty, ref)}
    assert plain["ET"]["dice"] == 1.0 and plain["ET"]["dice_tag"] == metrics.TAG_BOTH_EMPTY  # what an empty prediction would earn
    worst = {r["region"]: r for r in ev.worst_value_rows(_scored(empty, ref))}
    for region in ("WT", "TC", "ET"):
        r = worst[region]
        assert (r["dice"], r["hd95_mm"], r["dice_tag"], r["hd95_tag"]) == (0.0, 374.0, metrics.TAG_INFERENCE_FAILED, metrics.TAG_INFERENCE_FAILED)
        assert (r["sensitivity"], r["precision"]) == (0.0, 0.0)
        assert (r["lesion_dice"], r["lesion_hd95_mm"], r["lesion_tag"]) == (0.0, 374.0, lesionwise.TAG_INFERENCE_FAILED)
        assert r["lesion_n_detected"] == 0 and r["lesion_n_fp"] == 0 and r["lesion_n_missed"] == r["lesion_n_ref"]
        assert r["vol_pred_ml"] == 0.0 and r["vol_ref_ml"] == plain[region]["vol_ref_ml"]  # volumes stay as measured
    assert worst["WT"]["lesion_n_ref"] >= 1 and worst["ET"]["lesion_n_ref"] == 0


def test_the_worst_values_never_exceed_any_success_and_detection_counts_them_as_failures():
    assert detection.region_failed(0.0, metrics.TAG_INFERENCE_FAILED, 0.5) is True
    assert detection.region_failed(0.0, metrics.TAG_INFERENCE_FAILED, 1e-9) is True
    assert ev.WORST["dice"] == 0.0 and ev.WORST["hd95_mm"] == metrics.HD95_EMPTY_PENALTY_MM


def test_the_implemented_policy_is_the_registers_p1_value():
    assert ev.FAILED_CASE_POLICY_IMPLEMENTED == protocol.param("failed_case_policy")
    assert "worst value of each metric" in ev.FAILED_CASE_POLICY_IMPLEMENTED and "empty prediction" not in ev.FAILED_CASE_POLICY_IMPLEMENTED


def test_the_validator_refuses_the_old_empty_prediction_scoring_and_misplaced_tags(synthetic_root, syn_locked, tmp_path):
    from tests.test_eval_batch1 import _as_scored_failure
    t = _as_scored_failure(ev.evaluate(_source(synthetic_root, syn_locked, tmp_path, ids=SYN_VAL[:1], name="log_f"), BrainIsEnhancing(),
                                       _spec(conditions=("clean",)), out_csv=tmp_path / "f.csv", patch_size=PATCH))
    assert _errors(t).empty and (t.dice_tag == metrics.TAG_INFERENCE_FAILED).all()
    old = t.assign(dice_tag=metrics.TAG_BOTH_EMPTY, dice=1.0, hd95_mm=0.0)
    assert "failed inference not scored at the worst values" in set(_errors(old).check)
    ok = ev.evaluate(_source(synthetic_root, syn_locked, tmp_path, ids=SYN_VAL[:1], name="log2"), BrainIsEnhancing(),
                     _spec(conditions=("clean",)), out_csv=tmp_path / "s.csv", patch_size=PATCH)
    assert _errors(ok).empty
    stolen = ok.assign(dice_tag=metrics.TAG_INFERENCE_FAILED, dice=0.0, hd95_mm=374.0)
    assert "worst-value tag on a case-condition whose inference succeeded" in set(_errors(stolen).check)
    lesion_only = t.assign(dice_tag=metrics.TAG_OK)
    assert "lesion-wise worst-value tag without the whole-region one" in set(_errors(lesion_only).check)
    lesion_bad = t.assign(lesion_dice=1.0)
    assert "worst-value lesion row not at Dice 0 and HD95 374 with every reference lesion missed" in set(_errors(lesion_bad).check)


def test_failure_counts_are_reported_per_condition(synthetic_root, syn_locked, tmp_path):
    from tests.test_eval_batch1 import _as_scored_failure
    failed = _as_scored_failure(ev.evaluate(_source(synthetic_root, syn_locked, tmp_path), BrainIsEnhancing(), _spec(),
                                            out_csv=tmp_path / "a.csv", patch_size=PATCH))
    report = analysis.condition_effects(failed, model_id="M0", n_resamples=200)
    degraded = report[report["condition_id"] != "clean"] if "condition_id" in report.columns else report
    assert "n_inference_failed" in report.columns
    assert (degraded["n_inference_failed"].dropna() == len(SYN_VAL)).all() and len(degraded.dropna(subset=["n_inference_failed"])) > 0


def test_worst_value_rows_enforce_their_contract_whatever_rows_they_receive():
    # evaluate passes the empty prediction's rows, where detections and false positives are already 0; the function does not rely on it
    ref = _ref_without_et()
    perfect = {r["region"]: r for r in ev.worst_value_rows(_scored(ref.copy(), ref))}
    plain = {r["region"]: r for r in _scored(ref.copy(), ref)}
    assert plain["WT"]["lesion_n_detected"] >= 1  # the input really has detections to remove (TC's 8 voxels are below the size floor)
    for region in ("WT", "TC", "ET"):
        r = perfect[region]
        assert r["lesion_n_detected"] == 0 and r["lesion_n_fp"] == 0 and r["lesion_n_missed"] == r["lesion_n_ref"] == plain[region]["lesion_n_ref"]
        assert (r["dice"], r["lesion_dice"], r["lesion_hd95_mm"]) == (0.0, 0.0, 374.0)
