"""Lesion-wise columns in the per-case schema: compatibility, validation, reporting guard (S8, S8a).

Synthetic label volumes only; rows are built the way an evaluation run would
build them (`metrics.score_case` merged with `lesionwise.score_case_lesionwise`).
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ml.eval import lesionwise as lw
from ml.eval import metrics as m
from ml.eval import protocol as p
from ml.eval import results as r
from ml.eval import table_integrity

SHAPE = (24, 24, 24)
ONE = (1.0, 1.0, 1.0)


def labels(*boxes):
    out = np.zeros(SHAPE, dtype=np.uint8)
    for (lo, hi), label in boxes:
        out[tuple(slice(a, b) for a, b in zip(lo, hi))] = label
    return out


TUMOUR = labels((((3, 3, 3), (11, 11, 11)), 2), (((5, 5, 5), (9, 9, 9)), 4))
SHIFTED = np.roll(TUMOUR, 1, axis=0)
EMPTY = labels()
CASES = {"matched": (SHIFTED, TUMOUR), "both_empty": (EMPTY, EMPTY), "ref_empty": (TUMOUR, EMPTY), "pred_empty": (EMPTY, TUMOUR)}


def per_case_rows(cases=CASES, lesions=True) -> pd.DataFrame:
    rows = []
    for case_id, (pred, ref) in cases.items():
        case_rows = m.score_case(pred, ref, ONE)
        if lesions:
            case_rows = lw.merge_case_rows(case_rows, lw.score_case_lesionwise(pred, ref, ONE))
        for row in case_rows:
            rows.append({"case_id": case_id, "cohort": "synthetic", "model_id": "M0", "seed": 0, "condition_id": "clean", **row,
                         "hd95_convention": r.HD95_ML_EVAL, "evidence_class": p.EVIDENCE_CONFIRMATORY,
                         "checkpoint_sha256": "c", "source_file": "synthetic", "source_sha256": "s"})
    return pd.DataFrame(rows)


def errors(df) -> pd.Series:
    issues = r.validate_per_case(df).set_index("check")
    return issues.loc[issues.severity == "error", "n"]


# -- compatibility -------------------------------------------------------------------

def test_tables_without_lesion_columns_are_validated_exactly_as_before():
    issues = r.validate_per_case(per_case_rows(lesions=False))
    assert not issues["check"].str.contains("lesion").any()
    assert (issues["severity"] != "error").all()


def test_real_rows_with_lesion_columns_pass_every_check():
    df = per_case_rows()
    assert set(r.LESION_COLUMNS) <= set(df.columns)
    assert errors(df).empty, errors(df)
    assert set(df["lesion_hd95_convention"]) == {r.HD95_LESION_BRATS2023} and set(df["hd95_convention"]) == {r.HD95_ML_EVAL}


def test_discover_results_reads_tables_with_and_without_lesion_columns(tmp_path):
    (tmp_path / "per_case").mkdir()
    for name, frame in (("with.csv", per_case_rows()), ("without.csv", per_case_rows(lesions=False).assign(seed=1))):
        table_integrity.write_table_with_manifest(tmp_path / "per_case" / name, table_integrity.table_bytes(frame), {})
    found = r.discover_results(tmp_path, r.InputRegistry())
    assert len(found["per_case"]) == 2 * 4 * 3
    # mixing them leaves lesion values missing in some rows, which validation reports
    assert errors(found["per_case"])["lesion-wise values missing in some rows"] == 12


def test_lesion_columns_are_all_or_none():
    df = per_case_rows().drop(columns=["lesion_n_small_excluded"])
    assert errors(df)["lesion-wise columns complete (all or none)"] == 1


# -- numeric, count and tag validation ---------------------------------------------

@pytest.mark.parametrize("column, value, check", [
    ("lesion_dice", 1.2, "lesion Dice non-finite or outside [0, 1]"),
    ("lesion_dice", np.inf, "lesion Dice non-finite or outside [0, 1]"),
    ("lesion_hd95_mm", 400.0, "lesion HD95 non-finite or outside [0, 374]"),
    ("lesion_hd95_mm", -1.0, "lesion HD95 non-finite or outside [0, 374]"),
    ("lesion_n_fp", -1, "lesion counts not non-negative integers"),
    ("lesion_n_missed", 0.5, "lesion counts not non-negative integers"),
    ("lesion_tag", "maybe", "unknown lesion tag"),
])
def test_out_of_range_values_are_errors(column, value, check):
    df = per_case_rows()
    if isinstance(value, float):
        df[column] = df[column].astype(float)  # e.g. a count read back from CSV as 0.5
    df.loc[0, column] = value
    assert errors(df)[check] >= 1


def test_count_identity_and_tag_consistency():
    df = per_case_rows()
    matched = df.index[(df.case_id == "matched") & (df.region == "WT")][0]
    df.loc[matched, "lesion_n_detected"] += 1
    assert errors(df)["lesion_n_ref != lesion_n_detected + lesion_n_missed"] == 1
    df = per_case_rows()
    both = df.index[df.case_id == "both_empty"][0]
    df.loc[both, "lesion_tag"] = lw.TAG_OK
    assert errors(df)["lesion tag disagrees with counts (nothing scored iff no scored lesion and no FP)"] == 1
    df = per_case_rows()
    df.loc[both, "lesion_dice"] = 0.0
    assert errors(df)["nothing-scored row with lesion Dice != 1 or HD95 != 0"] == 1
    df = per_case_rows()
    fp_only = df.index[df.case_id == "ref_empty"][0]
    df.loc[fp_only, "lesion_hd95_mm"] = 12.0
    assert errors(df)["false-positive-only row with lesion Dice != 0 or HD95 != 374"] == 1


def test_cross_checks_against_case_level_tags():
    df = per_case_rows()
    both = df.index[df.case_id == "both_empty"][0]
    df.loc[both, ["lesion_tag", "lesion_n_fp", "lesion_dice", "lesion_hd95_mm"]] = [lw.TAG_OK, 1, 0.0, 374.0]
    assert errors(df)["case both-empty, lesion-wise not nothing-scored"] == 1
    df = per_case_rows()
    ref_empty = df.index[df.case_id == "ref_empty"][0]
    df.loc[ref_empty, ["lesion_n_fp", "lesion_tag", "lesion_dice", "lesion_hd95_mm"]] = [0, lw.TAG_NOTHING_SCORED, 1.0, 0.0]
    assert errors(df)["case reference-empty, lesion-wise not false-positive-only"] == 1
    df = per_case_rows()
    pred_empty = df.index[df.case_id == "pred_empty"][0]
    df.loc[pred_empty, ["lesion_n_detected", "lesion_n_missed"]] = [1, 0]
    assert errors(df)["case prediction-empty, lesion-wise reports detections or false positives"] == 1


# -- conventions -------------------------------------------------------------------

def test_convention_labels_are_checked_and_never_mixed():
    df = per_case_rows()
    df.loc[0, "lesion_hd95_convention"] = r.HD95_ML_EVAL  # S12 label on a lesion-wise value
    e = errors(df)
    assert e["unknown lesion HD95 convention"] == 1 and e["mixed lesion HD95 conventions in one table"] == 1
    df = per_case_rows()
    df["hd95_convention"] = r.HD95_LESION_BRATS2023  # lesion label on whole-region HD95
    assert errors(df)["lesion HD95 convention used as the whole-region HD95 convention"] == len(df)
    df = per_case_rows()
    df.loc[0, "lesion_impl"] = "other"
    assert errors(df)["mixed lesion-wise implementations in one table"] == 1


def test_whole_region_hd95_is_still_s12_after_merging():
    df = per_case_rows()
    for case_id, (pred, ref) in CASES.items():
        for region in m.REGIONS:
            expected = m.hd95(m.region_mask(pred, region), m.region_mask(ref, region), ONE)[0]
            assert df[(df.case_id == case_id) & (df.region == region)]["hd95_mm"].item() == expected


# -- reporting guard ---------------------------------------------------------------

def _with_status(monkeypatch, key, status):
    monkeypatch.setitem(p.PARAMS_BY_KEY, key, replace(p.PARAMS_BY_KEY[key], status=status))


def test_lesion_hd95_is_reported_with_its_convention_when_approved():
    out = r.seed_average(per_case_rows(), value="lesion_hd95_mm")
    assert set(out["lesion_hd95_convention"]) == {r.HD95_LESION_BRATS2023}


def test_lesion_hd95_is_refused_unless_s8a_is_approved(monkeypatch):
    _with_status(monkeypatch, "lesion_wise_hd95_distance", p.STATUS_PROPOSED_HERE)
    df = per_case_rows()
    with pytest.raises(lw.LesionWiseNotReportable, match="lesion_wise_hd95_distance"):
        r.seed_average(df, value="lesion_hd95_mm")
    r.seed_average(df, value="lesion_dice")  # S8 still approved
    r.seed_average(df, value="dice")  # whole-region metrics are unaffected


def test_every_lesion_column_is_refused_unless_s8_is_approved(monkeypatch):
    _with_status(monkeypatch, "lesion_wise_definition", p.STATUS_PROPOSED_HERE)
    with pytest.raises(lw.LesionWiseNotReportable, match="lesion_wise_definition"):
        r.seed_average(per_case_rows(), value="lesion_dice")
    lw.require_reportable("hd95_mm")  # not a lesion-wise column: never refused


def test_lesion_hd95_from_another_convention_is_refused():
    df = per_case_rows()
    df.loc[0, "lesion_hd95_convention"] = "something_else"
    with pytest.raises(ValueError, match="one convention"):
        r.seed_average(df, value="lesion_hd95_mm")


def test_reporting_condition_and_guard_agree():
    # S8's condition ("not reportable until the implementation agrees with the pinned
    # official code") was recorded as satisfied in v1.10, on synthetic volumes only;
    # approval of S8 (and S8a for HD95) is then the only gate, and the guard follows it.
    note = p.PARAMS_BY_KEY["lesion_wise_definition"].note
    assert "was satisfied on 2026-10-17" in note and "not validated on real MRI cases" in note
    assert p.review_status("lesion_wise_definition") == p.review_status("lesion_wise_hd95_distance") == "APPROVED"
    for column in lw.LESION_COLUMNS:
        lw.require_reportable(column)
