"""The confirmatory analysis driver and tier-2 Holm for two-arm contrasts (DD-24). Synthetic tables only."""
import itertools
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ml.eval import analysis, calibration_ece, caselists, metrics, protocol, stats, table_integrity
from ml.eval import confirmatory_analysis as ca
from ml.eval import evaluate as ev
from ml.eval.protocol import CLEAN, CONDITIONS_BY_ID, PRIMARY_CONDITIONS

N, GRID = 24, 12
CASES = [f"SYN-{i:04d}" for i in range(N)]
EXPLORATORY = ("noise__t1ce__l1", "blur__flair__l2")
DG10 = tuple(c.condition_id for c in protocol.SEQUENCE_SUBSET_CONDITIONS[:2])
_FOLDERS = itertools.count()
ARMS = {"M0": (0, 1, 2), "M1": (0,), "M3": (0, 1, 2)}
FAST = 200


def _per_case(arm, seed, conditions=None, cases=None):
    rng = np.random.default_rng(hash((arm, seed)) % 2**32)
    base = np.random.default_rng(7).uniform(0.7, 0.95, (N, 3))
    rows = []
    for i, case in enumerate(CASES):
        if cases is not None and case not in cases:
            continue
        for cond in conditions or ((CLEAN, *PRIMARY_CONDITIONS) + (EXPLORATORY if i < GRID else ())):
            seq = None if cond == CLEAN or cond not in CONDITIONS_BY_ID else CONDITIONS_BY_ID[cond].sequence
            for j, region in enumerate(("WT", "TC", "ET")):
                drop = 0.0 if cond == CLEAN else 0.05 + (0.15 if seq == "t1ce" and region in ("ET", "TC") else 0.0)
                if arm == "M3" and cond != CLEAN:
                    drop *= 0.6
                dice = float(np.clip(base[i, j] - drop + rng.normal(0, 0.01), 0, 1))
                ref = 0.0 if region == "ET" and i in (3, 9, 15) else 5.0
                tag = metrics.TAG_BOTH_EMPTY if ref == 0.0 else metrics.TAG_OK
                dice = 1.0 if ref == 0.0 else dice
                rows.append({"case_id": case, "cohort": "synthetic", "model_id": arm, "seed": seed, "condition_id": cond,
                             "region": region, "dice": dice, "dice_tag": tag, "vol_ref_ml": ref, "vol_pred_ml": 0.0 if ref == 0.0 else ref * dice,
                             "evidence_class": "development"})
    return pd.DataFrame(rows)


def _write(path, df, status=None, evidence="development"):
    """Write a verified pair and return its path relative to any index folder under the same tmp_path."""
    path.parent.mkdir(exist_ok=True)
    df = df.assign(evidence_class=evidence)
    manifest = {"evidence_class": evidence, "spec": {"purpose": "development"}, "protocol": {"register_sha256": "0" * 64},
                "case_list_sha256": caselists.case_list_sha256(sorted(set(df["case_id"])))}
    if status:
        manifest["status"] = status
    table_integrity.write_table_with_manifest(path, table_integrity.table_bytes(df), manifest)
    return f"../{path.parent.name}/{path.name}"


def _detectors():
    pc = _per_case("M0", 0)
    rows = []
    rng = np.random.default_rng(11)
    for (case, cond), g in pc[pc.condition_id.isin((CLEAN, *PRIMARY_CONDITIONS))].groupby(["case_id", "condition_id"]):
        risk = 1 - min(g[g.region == "ET"].dice.iloc[0], g[g.region == "TC"].dice.iloc[0])
        for d, noise in (("entropy", 0.3), ("tta_disagreement", 0.02), ("ensemble_disagreement", 0.03), ("tta_volume_variance", 0.1)):
            rows.append({"case_id": case, "cohort": "synthetic", "model_id": "M0", "seed": 0, "condition_id": cond, "detector": d,
                         "score": risk + rng.normal(0, noise), "source_file": "$DATA_ROOT/x", "source_sha256": "0" * 64, "status": "ok"})
    return pd.DataFrame(rows)


def _calibration(path):
    rng = np.random.default_rng(5)
    rows = []
    for case in CASES:
        counts = rng.integers(10, 50, calibration_ece.N_BINS)
        bins = {r: {"count": counts, "sum_p": counts * 0.5, "sum_y": counts * rng.uniform(0.3, 0.7)} for r in calibration_ece.REGIONS}
        rows += calibration_ece.bin_rows({"case_id": case, "cohort": "synthetic"}, "M0", 0, bins)
    spec = ev.EvaluationSpec(cohort="synthetic", model_id="M0", seed=0, purpose="development", conditions=(CLEAN,), checkpoint_sha256="x")
    calibration_ece.write_bins(rows, path, spec=spec, source=SimpleNamespace(case_ids=CASES), checkpoint="x", evidence="development",
                               determinism={})
    return f"../{path.parent.name}/{path.name}"


def _index(tmp_path, validity=None, per_case=None, extra=None):
    d = tmp_path / f"idx{next(_FOLDERS)}"
    d.mkdir()
    validity = validity or {arm: {str(s): True for s in seeds} for arm, seeds in ARMS.items()}
    if per_case is None:
        per_case = {}
        for arm, seeds in ARMS.items():
            for s in seeds:
                if validity[arm][str(s)]:
                    per_case.setdefault(arm, {})[str(s)] = [_write(d / f"{arm}_s{s}.csv", _per_case(arm, s))]
    idx = {"per_case": per_case, "validity": validity, "detectors": _write(d / "det.csv", _detectors()),
           "calibration": {"M0": _calibration(d / "cal_m0.csv")},
           "dg10": {"M0": [_write(d / "dg10_m0.csv", _per_case("M0", 0, conditions=DG10))]}, **(extra or {})}
    (d / "index.json").write_text(json.dumps(idx))
    return d / "index.json"


def test_one_run_produces_every_preregistered_section_without_claims_or_case_ids(tmp_path):
    out = tmp_path / "results.json"
    index = _index(tmp_path)
    res = ca.run(index, out, n_resamples=FAST)
    assert res["claims"] == ca.NO_CLAIM
    assert {"H1", "H2", "M3_vs_M1", "H3"} <= set(res["tier1"])
    assert res["tier1"]["H1"]["seeds"] == (0, 1, 2) and res["tier1"]["H2"]["seeds"] == (0, 1, 2) and res["tier1"]["M3_vs_M1"]["seeds"] == (0,)
    assert all(res["tier1"][k]["claim"] == ca.NO_CLAIM for k in ("H1", "H2", "H3")) and res["tier1"]["M3_vs_M1"]["role"] == ca.M3_VS_M1_ROLE
    for fam in ("M0_degraded_minus_clean", "M3_minus_M0", "M3_minus_M1"):
        assert set(res["tier2"][fam]["holm_family_size"]) == {69}, fam
    assert set(res["sensitivity"]) == {"M3_vs_M1"} and res["sensitivity"]["M3_vs_M1"]["seeds"] == {"M3": (0, 1, 2), "M1": (0,)}
    assert [e["model_id"] for e in res["descriptive"]["et_presence"]] == ["M0", "M1", "M3"]
    assert set(res["descriptive"]["calibration"]) == {"M0"} and len(res["descriptive"]["dg10"]) == len(DG10) * 3
    assert res["case_sets"]["full"]["n"] == N and res["case_sets"]["grid"]["n"] == GRID
    text = out.read_text()
    assert "SYN-0" not in text  # results hold no case IDs
    manifest = json.loads(table_integrity.manifest_path(out).read_text())
    assert manifest["numpy_version"] == np.__version__ and len(manifest["inputs"]) == 7 + 1 + 1 + 1 and {i["role"] for i in manifest["inputs"]} >= {"calibration M0 seed 0", "detectors M0 seed 0", "dg10 M0 seed 0"} and manifest["claims"] == ca.NO_CLAIM
    with pytest.raises(Exception, match="exists"):
        ca.run(index, out, n_resamples=FAST)


def test_an_invalid_m1_makes_m3_vs_m1_not_estimable_and_its_table_is_refused(tmp_path):
    validity = {arm: {str(s): not (arm == "M1") for s in seeds} for arm, seeds in ARMS.items()}
    res = ca.run(_index(tmp_path, validity=validity), tmp_path / "r.json", n_resamples=FAST)
    assert "M3_vs_M1" not in res["tier1"] and "M3_vs_M1" not in res["sensitivity"]
    assert [e["reason"] for e in res["not_estimable"] if e["analysis"] == "M3_vs_M1"] == [
        "M3 and M1 share no valid seed: the contrast is not estimable, and no unmatched-seed comparison is reported in its place (SH-1)"]
    assert [e["model_id"] for e in res["descriptive"]["et_presence"]] == ["M0", "M3"] and "M1" not in res["descriptive"]["seed_spread"]
    bad = {"M1": {"0": [_write(tmp_path / "in" / "m1.csv", _per_case("M1", 0))]}}
    with pytest.raises(ca.AnalysisInputError, match="never analysed"):
        ca.load_inputs(_index(tmp_path, validity=validity, per_case=bad))


def _refusal(tmp_path, per_case, match, exc=ca.AnalysisInputError):
    with pytest.raises(exc, match=match):
        ca.load_inputs(_index(tmp_path, per_case=per_case))


def test_inputs_that_do_not_form_one_complete_table_set_are_refused(tmp_path):
    d = tmp_path / "in"
    full = {arm: {str(s): [_write(d / f"{arm}_s{s}.csv", _per_case(arm, s))] for s in seeds} for arm, seeds in ARMS.items()}
    missing = {**full, "M3": {k: v for k, v in full["M3"].items() if k != "2"}}
    _refusal(tmp_path, missing, "valid seeds without tables")
    m0 = _per_case("M0", 0)
    overlap = {**full, "M0": {**full["M0"], "0": [_write(d / "a.csv", m0[m0.case_id < "SYN-0013"]), _write(d / "b.csv", m0[m0.case_id > "SYN-0010"])]}}
    _refusal(tmp_path, overlap, "more than once")
    short = {**full, "M1": {"0": [_write(d / "short.csv", _per_case("M1", 0, cases=CASES[1:]))]}}
    _refusal(tmp_path, short, "not the patients")
    stopped = {**full, "M1": {"0": [_write(d / "stopped.csv", _per_case("M1", 0), status="STOPPED")]}}
    _refusal(tmp_path, stopped, "STOPPED", exc=table_integrity.ResultIntegrityError)
    dg = {**full, "M3": {**full["M3"], "0": [_write(d / "dg.csv", pd.concat([_per_case("M3", 0), _per_case("M3", 0, conditions=DG10)]))]}}
    _refusal(tmp_path, dg, "outside the registered grid")
    m1 = _per_case("M1", 0)
    lacking = {**full, "M1": {"0": [_write(d / "lacking.csv", m1[m1.condition_id != PRIMARY_CONDITIONS[0]])]}}
    _refusal(tmp_path, lacking, "lacks 1 of clean and the 23 primary conditions")
    other = {**full, "M1": {"0": [_write(d / "other.csv", _per_case("M1", 0).assign(cohort="other"))]}}
    _refusal(tmp_path, other, "more than one cohort")


def test_claims_need_confirmatory_inputs_a_frozen_protocol_and_the_locked_patients(tmp_path, monkeypatch):
    d = tmp_path / "in"
    conf = {arm: {str(s): [_write(d / f"{arm}_s{s}.csv", _per_case(arm, s), evidence="confirmatory")] for s in seeds} for arm, seeds in ARMS.items()}
    index = _index(tmp_path, per_case=conf)
    assert ca.load_inputs(index)["claims"] is False  # development detector, calibration and DG-10 tables; not frozen
    idx = json.loads(index.read_text())
    idx["detectors"] = _write(d / "det_c.csv", _detectors(), evidence="confirmatory")
    idx["dg10"] = {"M0": [_write(d / "dg_c.csv", _per_case("M0", 0, conditions=DG10), evidence="confirmatory")]}
    idx["calibration"] = {}
    index.write_text(json.dumps(idx))
    assert ca.load_inputs(index)["claims"] is False  # still not frozen, and these are not the locked patients
    monkeypatch.setattr(protocol, "protocol_is_frozen", lambda: True)
    assert ca.load_inputs(index)["claims"] is False  # the patients are not the locked hold-out
    monkeypatch.setattr(ca, "LOCKED_TEST_SHA256", caselists.case_list_sha256(sorted(CASES)))
    assert ca.load_inputs(index)["claims"] is True
    monkeypatch.setattr(protocol, "protocol_is_frozen", lambda: False)
    assert ca.load_inputs(index)["claims"] is False  # the locked patients, but not frozen


def test_arm_comparison_holm_runs_over_its_own_primary_rows_only():
    rows = pd.concat([_per_case("M3", 0), _per_case("M0", 0)])
    out = analysis.arm_comparison(rows, model_a="M3", model_b="M0", n_resamples=FAST)
    prim = out[out.primary]
    assert out["holm_family_size"].iloc[0] == 69 == len(prim)
    np.testing.assert_allclose(prim.p_holm_primary, stats.holm_adjust(prim.p_wilcoxon.fillna(1.0).to_numpy()))
    assert out[~out.primary].p_holm_primary.isna().all()
    assert set(out.loc[out.condition_id == CLEAN, "family"]) == {"clean"}
    with pytest.raises(ValueError, match="never tested"):
        analysis.arm_comparison(pd.concat([rows, _per_case("M3", 0, conditions=DG10), _per_case("M0", 0, conditions=DG10)]),
                                model_a="M3", model_b="M0", n_resamples=FAST)
