"""Protocol registry, per-case schema, legacy loader and figure aggregation."""

import math

import numpy as np
import pandas as pd
import pytest

from ml.eval import figures, protocol as p, results as r


# -- protocol ------------------------------------------------------------------

def test_condition_grid_has_55_conditions_and_23_primary():
    assert len(p.CONDITIONS) == 55
    assert len(set(c.condition_id for c in p.CONDITIONS)) == 55
    assert len(p.PRIMARY_CONDITIONS) == 23
    families = pd.Series([c.family for c in p.CONDITIONS]).value_counts().to_dict()
    assert families == {"noise": 12, "blur": 12, "bias": 12, "ghost": 12, "absent": 4, "contrast_absent": 1, "swap": 2}


def test_open_parameters_block_rather_than_default():
    # Was keyed "ghosting_parameters", then "epoch_budget" (approved as REG-1 on 2026-10-30), then
    # "m3_swap_contrast_absent_aug_probability" (REG-9, entered under G1-M3); now an open value that stays open until its own decision.
    with pytest.raises(LookupError, match="open"):
        p.param("external_case_count")
    assert p.param("failure_threshold") == 0.5
    ghost = p.CONDITIONS_BY_ID["ghost__flair__l3"]
    assert ghost.parameter_status == p.PARAMS_BY_KEY["ghosting_intensity"].status
    assert (ghost.parameter is None) == (ghost.parameter_status == p.STATUS_OPEN)


def test_approvals_match_the_recorded_human_decision_and_nothing_is_frozen():
    # Replaces the pre-2026-10-17 "nothing is approved" test: approvals now come
    # only from APPROVED_DECISIONS (decisions of 2026-10-17 and 2026-10-30), and nothing is frozen.
    approved_keys = {k for keys in p.APPROVED_DECISIONS.values() for k in keys}
    assert set(p.APPROVAL_RECORDS) == set(p.APPROVED_DECISIONS)  # one approver and date per decision (AR-01-A)
    assert {x.key for x in p.PARAMS if x.status == p.STATUS_APPROVED} == approved_keys
    assert not any(x.status == p.STATUS_FROZEN for x in p.PARAMS) and not p.protocol_is_frozen()
    for x in p.PARAMS:
        if x.status == p.STATUS_APPROVED:
            assert x.decision and (x.approved_by, x.approved_on) == p.APPROVAL_RECORDS[x.decision]
        else:
            assert not (x.approved_by or x.approved_on or x.decision), f"{x.key} carries an approval record but is not approved"
    assert {x.review_status for x in p.PARAMS} <= {"APPROVED", "PROPOSED", "UNRESOLVED"}
    # decisions the reviewer explicitly kept provisional or unresolved
    for key in ("entropy_band_voxels", "entropy_signal", "tta_passes", "tta_transforms",
                "case_list_retention", "external_cohort",
                "freeze_tag"):
        assert p.review_status(key) == "PROPOSED", key
    for decision, date, keys in (("B4", "2026-11-12", ("degradation_order", "degradation_seed", "absent_definition")),  # G1-M3
                                 ("REG-8", "2026-11-12", ("bias_field_swing_definition",)),
                                 ("S7-M", "2026-11-12", ("noise_model", "blur_axis", "blur_method", "bias_field_order", "ghosting_axis", "ghosting_period", "ghosting_restore_halfwidth")),
                                 ("S7", "2026-11-21", ("noise_sigma_x_brain_sd", "blur_slice_downsample_factor", "bias_field_peak_swing", "ghosting_intensity")),
                                 ("S10a", "2026-11-12", ("degradation_aug_probability",)), ("REG-9", "2026-11-12", ("m3_swap_contrast_absent_aug_probability",)),
                                 ("REG-10", "2026-11-12", ("degradation_combination_rule",)), ("M3-SAMPLER", "2026-11-12", ("degradation_training_seed_rule",))):
        for key in keys:
            assert (p.PARAMS_BY_KEY[key].decision, p.PARAMS_BY_KEY[key].approved_by, p.PARAMS_BY_KEY[key].approved_on) == (decision, "Jagadish Sunil Pednekar", date), key
    assert p.param("ghosting_intensity") == (0.133, 0.262, 0.5) and p.param("m3_swap_contrast_absent_aug_probability") == 0.09375
    assert (p.param("degradation_combination_rule"), p.param("degradation_training_seed_rule")) == ("exclusive", "sample_stream")
    for decision, key in (('REG-1', 'epoch_budget'), ('REG-2', 'training_seeds'), ('REG-4', 'test_access_control'), ('REG-3', 'worker_seeding'), ('REG-5a', 'run_invalidation_criteria'), ('REG-5b', 'retry_policy'), ('REG-5c', 'compute_logging'), ('REG-5d', 'artifact_retention'), ('REG-6', 'training_recipe')):  # G1-TRAIN version 2
        assert (p.PARAMS_BY_KEY[key].decision, p.PARAMS_BY_KEY[key].approved_by, p.PARAMS_BY_KEY[key].approved_on) == (decision, "Jagadish Sunil Pednekar", "2026-10-30")
    assert p.PARAMS_BY_KEY["locked_test_list"].decision == "B1a"  # hold-out lock, approved 2026-10-17, explicitly
    assert p.PARAMS_BY_KEY["lesion_wise_hd95_distance"].decision == "S8a"  # approved 2026-10-17, explicitly
    for key in ("split_csv_commit", "external_case_count"):
        assert p.review_status(key) == "UNRESOLVED", key
    assert p.param("entropy_band_voxels") == 0  # S11 stays provisional at 0 voxels
    assert len(p.PARAMS_BY_KEY) == len(p.PARAMS), "parameter keys must be unique"


def test_seen_unseen_tags():
    assert p.exposure("M1", "absent__t1") == "seen"
    assert p.exposure("M1", "blur__t2__l2") == "unseen"
    assert p.exposure("M3", "swap__t2_flair") == "seen"
    assert p.exposure("M0", "noise__flair__l1") == "partial"
    assert p.exposure("M0", "clean") == "clean"


# -- legacy loader -------------------------------------------------------------

LEGACY_HEADER = "case_id,dice_wt,dice_wt_tag,hd95_wt_mm,dice_tc,dice_tc_tag,hd95_tc_mm,dice_et,dice_et_tag,hd95_et_mm\n"


def _write_legacy(tmp_path, body):
    path = tmp_path / "validation_metrics_brats_regions.csv"
    path.write_text(LEGACY_HEADER + body)
    return path


def _load(tmp_path, body):
    registry = r.InputRegistry(roots={"ROOT": tmp_path})
    path = _write_legacy(tmp_path, body)
    long = r.load_legacy_region_csv(
        path, registry=registry, model_id="legacy_e28", seed=42, cohort="c",
        evidence_class=p.EVIDENCE_EXPLORATORY_CONTAMINATED, checkpoint_sha256="abc",
    )
    return long, registry


def test_legacy_loader_keeps_values_and_derives_hd95_tags(tmp_path):
    long, registry = _load(
        tmp_path,
        "A,0.9,ok,2.0,0.8,ok,3.0,1.0,both_empty,0.0\n"
        "B,0.95,ok,1.0,0.0,one_sided_empty,,0.0,one_sided_empty,\n",
    )
    assert len(long) == 6
    b_et = long[(long.case_id == "B") & (long.region == "ET")].iloc[0]
    assert b_et.dice == 0.0 and math.isnan(b_et.hd95_mm) and b_et.hd95_tag == "one_sided_empty"
    a_et = long[(long.case_id == "A") & (long.region == "ET")].iloc[0]
    assert a_et.hd95_mm == 0.0 and a_et.hd95_tag == "both_empty"
    assert set(long.source_sha256) == {registry.table().sha256.iloc[0]}
    assert set(long.source_file) == {"$ROOT/validation_metrics_brats_regions.csv"}
    issues = r.validate_per_case(long).set_index("check")
    assert (issues.loc[issues.severity == "error", "n"] == 0).all()
    assert issues.loc["HD95 undefined (NaN), explained by an empty-mask tag", "n"] == 2


def test_rescore_374_only_touches_explained_nans(tmp_path):
    long, _ = _load(tmp_path, "A,0.9,ok,,0.8,ok,3.0,0.0,one_sided_empty,\n")
    out = r.rescore_hd95_374(long).set_index("region")
    assert out.at["ET", "hd95_mm"] == 374.0 and out.at["ET", "hd95_tag"] == "one_sided_empty_rescored_374"
    assert math.isnan(out.at["WT", "hd95_mm"]) and out.at["WT", "hd95_tag"] == "unresolved_nan"
    assert out.at["TC", "hd95_mm"] == 3.0
    assert set(out.hd95_convention) == {r.HD95_LEGACY_374}
    assert long.loc[long.region == "ET", "hd95_mm"].isna().all()  # input left untouched


def test_validate_flags_duplicates_and_tag_contradictions(tmp_path):
    long, _ = _load(tmp_path, "A,0.9,ok,2.0,0.8,ok,3.0,0.7,both_empty,0.0\n")
    bad = pd.concat([long, long[long.region == "WT"]], ignore_index=True)
    issues = r.validate_per_case(bad).set_index("check")["n"]
    assert issues["duplicate (case, cohort, model, seed, condition, region) keys"] == 1
    assert issues["both-empty tag with Dice != 1"] == 1


def test_split_integrity_detects_overlap():
    table = r.split_integrity(["a", "b", "c"], ["c", "d"], expected_total=4).set_index("check")["passed"]
    assert not table["train and held-out disjoint"]
    assert table["union covers the development pool"]


def test_registry_refuses_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="required input missing"):
        r.InputRegistry().add(tmp_path / "nope.csv", "x")


def test_discover_results_reports_absence(tmp_path):
    found = r.discover_results(tmp_path, r.InputRegistry())
    assert found["per_case"] is None and found["per_case_files"] == []


def test_seed_average_and_matched_cases():
    rows = [
        {"case_id": c, "cohort": "t", "model_id": m, "seed": s, "condition_id": "clean", "region": "WT", "dice": v}
        for c, m, s, v in [("a", "M0", 0, 0.8), ("a", "M0", 1, 0.9), ("b", "M0", 0, 0.7), ("a", "M3", 0, 0.85)]
    ]
    df = pd.DataFrame(rows)
    avg = r.seed_average(df).set_index(["case_id", "model_id"])
    assert avg.at[("a", "M0"), "dice"] == pytest.approx(0.85) and avg.at[("a", "M0"), "n_seeds"] == 2
    matched = r.check_matched_cases(df)
    assert not matched["matched"].iloc[0] and matched["n_common"].iloc[0] == 1


# -- figure aggregation (synthetic per-case data, tests only) ---------------------

def test_delta_dice_matrix_pairs_cases_and_counts_them():
    rows = []
    for case in ("a", "b", "c"):
        rows.append({"case_id": case, "model_id": "M0", "condition_id": "clean", "region": "ET", "dice": 0.9})
        rows.append({"case_id": case, "model_id": "M0", "condition_id": "noise__t1ce__l3", "region": "ET", "dice": 0.6})
    rows.append({"case_id": "d", "model_id": "M0", "condition_id": "noise__t1ce__l3", "region": "ET", "dice": 0.0})  # no clean pair
    rows.append({"case_id": "a", "model_id": "M0", "condition_id": "swap__t2_flair", "region": "ET", "dice": 0.5})
    matrix, counts, other = figures.delta_dice_matrix(pd.DataFrame(rows), model_id="M0", region="ET")
    assert matrix.at["T1ce", "Noise L3"] == pytest.approx(-0.3)
    assert counts.at["T1ce", "Noise L3"] == 3
    assert np.isnan(matrix.at["T1", "Noise L3"])
    assert other.set_index("condition_id").at["swap__t2_flair", "delta"] == pytest.approx(-0.4)
    fig = figures.plot_delta_heatmap({"ET": (matrix, counts)}, title="t", cohort="c", evidence="e")
    assert fig.axes
