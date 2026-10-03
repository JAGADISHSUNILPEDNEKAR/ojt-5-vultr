"""Pathology reconciliation tests.

Two properties carry the weight. The comparison must be made against the model's
**group** rather than a single grade, because the model cannot separate grade 2
from grade 3. And a recorded pathology must be able to **refute** the grade
model's cohort premise without altering the grade itself.
"""

from __future__ import annotations

from app.services.pathology import (
    check_cohort_premise,
    missing_markers,
    reconcile,
    reconcile_grade,
)


def record(**overrides) -> dict:
    base = {
        "tumour_family": "adult_diffuse_glioma",
        "who_grade": None,
        "idh_status": "unknown",
        "codeletion_1p19q": "unknown",
    }
    base.update(overrides)
    return base


# ── Cohort premise ───────────────────────────────────────────────────────────

def test_an_adult_diffuse_glioma_makes_the_premise_hold() -> None:
    check = check_cohort_premise("adult_diffuse_glioma")

    assert check.state == "holds"
    # Confirming the cohort does not improve the model's own limits.
    assert "0.474" in check.detail


def test_a_meningioma_refutes_the_premise() -> None:
    check = check_cohort_premise("meningioma")

    assert check.state == "refuted"
    assert "not an adult diffuse glioma" in check.detail
    # The derived malignancy statement rests on the same premise.
    assert "benign/malignant statement rests on the same premise" in check.detail


def test_an_unrecorded_family_leaves_the_premise_unchecked() -> None:
    for family in ("unknown", "other"):
        check = check_cohort_premise(family)
        assert check.state == "unknown"
        assert "remains unchecked" in check.detail


# ── Grade comparison against the model's group ───────────────────────────────

def test_grade_four_agrees_with_the_group_four() -> None:
    result = reconcile_grade(4, "4")

    assert result.agreement == "agrees"
    assert result.model_overcalled is None
    # One subject agreeing is not evidence of accuracy.
    assert "not evidence of accuracy" in result.detail


def test_grade_two_and_grade_three_both_agree_with_the_group_two_three() -> None:
    # The model cannot separate them, so both must count as agreement.
    assert reconcile_grade(2, "2-3").agreement == "agrees"
    assert reconcile_grade(3, "2-3").agreement == "agrees"


def test_the_model_overcalling_is_reported_with_its_direction() -> None:
    result = reconcile_grade(3, "4")

    assert result.agreement == "disagrees"
    assert result.model_overcalled is True
    assert "higher grade than the pathologist" in result.detail
    # The pathology is the reference standard; the model is not rewritten.
    assert "left unchanged" in result.detail


def test_the_model_undercalling_is_reported_with_its_direction() -> None:
    result = reconcile_grade(4, "2-3")

    assert result.agreement == "disagrees"
    assert result.model_overcalled is False
    assert "lower grade than the pathologist" in result.detail


def test_a_grade_one_tumour_is_outside_what_the_model_can_express() -> None:
    result = reconcile_grade(1, "2-3")

    # WHO grade 1 is not in the adult diffuse glioma family the model groups.
    assert result.agreement == "out_of_model_range"
    assert "outside the range it can express" in result.detail


def test_nothing_is_compared_when_either_side_is_missing() -> None:
    assert reconcile_grade(None, "4").agreement == "not_comparable"
    assert reconcile_grade(4, None).agreement == "not_comparable"
    assert "no grade was recorded" in reconcile_grade(None, "4").detail
    assert "no model grade exists" in reconcile_grade(4, None).detail


def test_an_unrecognised_stored_group_is_not_compared() -> None:
    # A stale or corrupted record must not produce a comparison.
    result = reconcile_grade(4, "3")

    assert result.agreement == "not_comparable"
    assert "not one this application recognises" in result.detail


# ── Completeness of the integrated diagnosis ─────────────────────────────────

def test_a_diffuse_glioma_without_idh_is_an_incomplete_diagnosis() -> None:
    missing = missing_markers(record(who_grade=4, idh_status="not_tested"))

    assert missing == ["IDH1/2 mutation status"]


def test_an_idh_mutant_glioma_also_needs_the_codeletion_result() -> None:
    missing = missing_markers(record(idh_status="mutant", codeletion_1p19q="unknown"))

    # 1p/19q separates oligodendroglioma from astrocytoma once IDH is mutant.
    assert any("1p/19q" in item for item in missing)


def test_an_idh_wildtype_glioma_does_not_require_the_codeletion_result() -> None:
    missing = missing_markers(record(idh_status="wildtype", codeletion_1p19q="not_tested"))

    assert missing == []


def test_a_tested_marker_is_not_reported_missing() -> None:
    assert missing_markers(record(idh_status="mutant", codeletion_1p19q="absent")) == []


def test_markers_are_not_demanded_of_a_non_glioma() -> None:
    # These markers are not what a meningioma's classification turns on.
    assert missing_markers(record(tumour_family="meningioma", idh_status="unknown")) == []


# ── The whole comparison ─────────────────────────────────────────────────────

def test_no_pathology_says_the_premise_is_unchecked() -> None:
    result = reconcile(None, "4")

    assert result.has_pathology is False
    assert result.grade is None
    assert "unchecked" in " ".join(result.notes)


def test_a_full_record_reconciles_grade_and_premise_together() -> None:
    result = reconcile(
        record(tumour_family="adult_diffuse_glioma", who_grade=4, idh_status="wildtype"),
        "4",
    )

    assert result.has_pathology is True
    assert result.cohort_premise.state == "holds"
    assert result.grade.agreement == "agrees"
    assert result.missing_for_integrated_diagnosis == []


def test_a_refuted_premise_and_an_agreeing_grade_are_both_reported() -> None:
    # A meningioma graded 2 by pathology, and the model said 2-3. The grades
    # coincide; the premise still fails, and both statements must survive.
    result = reconcile(record(tumour_family="meningioma", who_grade=2), "2-3")

    assert result.cohort_premise.state == "refuted"
    assert result.grade.agreement == "agrees"


def test_every_reconciliation_says_it_changes_no_model_output() -> None:
    result = reconcile(record(who_grade=4, idh_status="wildtype"), "2-3")

    assert any("never alters a model output" in note for note in result.notes)


def test_an_incomplete_diagnosis_is_called_incomplete() -> None:
    result = reconcile(record(who_grade=4, idh_status="unknown"), "4")

    joined = " ".join(result.notes)
    assert "molecularly defined" in joined
    assert "not a complete WHO CNS 2021 integrated" in joined
