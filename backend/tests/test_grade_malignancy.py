"""The benign/malignant derivation, and the ways it must refuse to speak.

These tests are mostly about what the derivation will NOT do. It emits a
statement that reads "Malignant" on a patient's result, so the valuable
assertions are the negative ones: that it carries no probability, never claims
to be a prediction, never produces "benign", and goes silent whenever the grade
it derives from is absent or incomplete.
"""

from __future__ import annotations

import pytest

from app.inference.grade.malignancy import (
    BASIS,
    LIMITATIONS,
    MALIGNANT,
    derive_malignancy,
    malignancy_for_group,
    premise_for_type,
)
from app.inference.classification.domain import CLINICAL_INPUT_DOMAIN
from app.schemas.grade import WhoGradeMalignancy
from app.services.result_service import build_who_grade_info

COMPLETED_GRADE_4 = {
    "status": "completed",
    "grade_group": "4",
    "classification": "WHO CNS Grade 4",
    "probability_grade_4": 0.518,
    "probability_grade_2_3": 0.482,
}

COMPLETED_GRADE_2_3 = {
    "status": "completed",
    "grade_group": "2-3",
    "classification": "WHO CNS Grade 2-3",
    "probability_grade_4": 0.118,
    "probability_grade_2_3": 0.882,
}


@pytest.mark.parametrize("group", ["4", "2-3"])
def test_every_predictable_grade_group_is_malignant(group: str):
    """Both groups the model can return are malignant under WHO CNS 2021.

    Grade 2, 3 and 4 diffuse gliomas are all malignant, so there is no grade
    group this model can produce that would make the call anything else. A
    future group that broke that would have to change this test deliberately.
    """
    result = derive_malignancy({"status": "completed", "grade_group": group})

    assert result["status"] == "derived"
    assert result["call"] == MALIGNANT
    assert result["derived_from"]["value"] == group


def test_the_derivation_carries_no_probability_of_any_kind():
    """No number means a client cannot render this as a model confidence.

    This is the single most important property of the block: it is a
    definition, and a percentage next to it would turn it into a claim nobody
    measured.
    """
    result = derive_malignancy(COMPLETED_GRADE_4)

    forbidden = {
        "probability",
        "confidence",
        "score",
        "probability_malignant",
        "certainty",
        "accuracy",
    }
    assert forbidden.isdisjoint(result)
    assert not any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in result.values())


def test_it_states_structurally_that_it_is_not_a_prediction():
    assert derive_malignancy(COMPLETED_GRADE_4)["is_prediction"] is False


def test_benign_is_never_produced():
    """There is no path to a benign call, because grade 1 is outside the cohort.

    A benign output would be an assertion about a tumour class the grade model
    has never seen, which is why the schema has no such value and the module
    has no branch that could build one.
    """
    for group in ("4", "2-3"):
        assert derive_malignancy({"status": "completed", "grade_group": group})["call"] != "benign"


@pytest.mark.parametrize(
    "grade",
    [
        None,
        {},
        {"status": "not_available"},
        {"status": "failed", "grade_group": "4"},
        {"status": "not_applicable"},
        {"status": "completed"},  # complete, but carries no group
        {"status": "completed", "grade_group": None},
        {"status": "completed", "grade_group": "1"},
        {"status": "completed", "grade_group": "2"},
        {"status": "completed", "grade_group": ""},
    ],
)
def test_nothing_is_derived_without_a_grade_group_the_model_can_produce(grade):
    """Every non-grade input yields a refusal, never a default of "malignant".

    ``"2"`` and ``"1"`` are in this list on purpose. The binary model cannot
    emit them, so their appearance means something upstream is wrong, and
    guessing "malignant" from a value this system does not issue would be the
    derivation inventing a premise for itself.
    """
    result = derive_malignancy(grade)

    assert result["status"] == "not_derivable"
    assert result["call"] is None
    assert result["is_prediction"] is False
    assert "NOT DERIVED" in result["reason"]


def test_the_premise_travels_with_every_derivation_and_is_stated_first():
    """The glioma premise is limitation #1, not a footnote.

    The whole statement is conditional on the tumour being a diffuse glioma,
    which this system cannot establish, so a client reading only the first
    limitation still reads the condition.
    """
    for grade in (COMPLETED_GRADE_4, None):
        limitations = derive_malignancy(grade)["limitations"]
        assert limitations[0].startswith("This is conditional on the tumour being a diffuse glioma")
        assert limitations == list(LIMITATIONS)


@pytest.mark.parametrize("tumour_type", ["glioma", "meningioma", "pituitary", None, "bogus"])
@pytest.mark.parametrize("group", ["4", "2-3", None])
def test_the_tumour_type_can_only_ever_suppress_a_call_never_create_one(tumour_type, group):
    """The refused mapping stays refused, stated as the property that matters.

    This used to be a signature test asserting the derivation never saw the
    tumour type at all. It now does see it — but only to WITHHOLD. The rule
    worth protecting was never "don't look at the type", it was "the type must
    not manufacture a malignancy", and that is what is checked here across
    every combination: whatever the type is, the resulting call is either the
    one the grade alone would give, or nothing.

    `grade_task_definition.md` §9.2 rules out chaining the classifier to GATE a
    prediction because it compounds two unmeasured error rates. Suppression
    carries the opposite risk: a type error costs a caveat, never a claim.
    """
    without_type = malignancy_for_group(group)["call"]
    with_type = malignancy_for_group(
        group, premise_for_type(tumour_type, tumour_type)
    )["call"]

    assert with_type in (without_type, None)
    assert with_type != "benign"


def test_a_non_glioma_prediction_withholds_the_malignancy_statement():
    for tumour_type in ("meningioma", "pituitary"):
        result = malignancy_for_group("4", premise_for_type(tumour_type, tumour_type))

        assert result["status"] == "withheld"
        assert result["call"] is None
        assert result["contradicted_by"]["value"] == tumour_type
        # The absence of a claim, not a finding of benignity.
        assert "not a finding that the tumour is benign" in result["reason"]


def test_a_glioma_prediction_does_not_by_itself_verify_the_premise():
    """Agreement between two models is not verification, and the payload says so."""
    premise = premise_for_type("glioma", "Glioma")

    assert premise["status"] == "supported"
    assert "not verification" in premise["message"]


def test_an_absent_or_unrecognised_type_leaves_the_premise_unchecked():
    for value in (None, "", "bogus", 7):
        assert premise_for_type(value)["status"] == "unknown"


def test_the_edition_is_named_so_the_definition_can_be_checked():
    assert "WHO CNS 2021" in BASIS
    assert "10.1093/neuonc/noab106" in BASIS


def test_the_payload_validates_against_the_api_schema():
    for grade in (COMPLETED_GRADE_4, None):
        model = WhoGradeMalignancy.model_validate(derive_malignancy(grade))
        assert model.is_prediction is False


# ── Through the result service, which is where clients actually see it ──────


def test_a_stored_result_gains_the_derivation_without_re_running_inference():
    """The block is computed on read, so records written before it existed
    carry it. That is what lets an old result render the line at all."""
    info = build_who_grade_info(COMPLETED_GRADE_4)

    assert info.malignancy is not None
    assert info.malignancy.status == "derived"
    assert info.malignancy.call == "malignant"


def test_a_stored_malignancy_that_disagrees_with_its_grade_is_discarded():
    """A blob cannot smuggle in a malignancy of its own.

    The stored value is ignored and the definition re-applied, so a record
    that was hand-edited, written by an older build, or corrupted cannot make
    the page display a call its own grade group does not support.
    """
    tampered = {
        **COMPLETED_GRADE_4,
        "malignancy": {
            "status": "derived",
            "call": "malignant",
            "is_prediction": False,
            "derived_from": {"field": "who_grade.grade_group", "value": "2-3"},
        },
    }
    info = build_who_grade_info(tampered)

    assert info.malignancy.derived_from["value"] == "4"


@pytest.mark.parametrize("status", ["not_available", "failed", "not_applicable"])
def test_an_ungraded_result_reports_not_derivable_rather_than_omitting_the_field(status):
    """An explicit refusal, not a missing key — the same rule the grade block
    itself follows, so a client never has to tell "absent" from "unknown"."""
    info = build_who_grade_info({"status": status, "message": "no grade here"})

    assert info.malignancy is not None
    assert info.malignancy.status == "not_derivable"
    assert info.malignancy.call is None


def test_a_record_claiming_completion_without_a_grade_is_not_derived_from():
    info = build_who_grade_info({"status": "completed", "grade_group": "4"})

    assert info.status == "failed"
    assert info.malignancy.status == "not_derivable"


# ── The serving module must not look like it writes a classification ────────


def test_the_group_entry_point_needs_no_payload():
    """`malignancy_for_group` exists so a serving module never has to build a
    dict shaped like a service response just to ask about one grade."""
    assert malignancy_for_group("4") == derive_malignancy(COMPLETED_GRADE_4)
    assert malignancy_for_group(None)["status"] == "not_derivable"
    assert malignancy_for_group("2")["status"] == "not_derivable"


def test_result_service_does_not_fabricate_a_completed_status_literal():
    """Regression guard for `test_a_completed_status_is_only_ever_written_by_the
    _real_service`, which greps the served modules for that literal.

    An earlier version of the malignancy wiring passed
    `{"status": "completed", "grade_group": ...}` into the derivation. It was
    only ever an argument to a pure function, never a status being written —
    but a grep cannot tell those apart, and the rule it protects (only the
    trained services may emit a completed status) is worth more than the
    convenience. This test fails in the same place the grep would, with a
    message that says why.
    """
    import re
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1]
        / "app" / "services" / "result_service.py"
    ).read_text(encoding="utf-8")

    assert not re.search(r'"status"\s*:\s*"completed"', source), (
        "result_service.py contains a literal completed-status dict; pass the "
        "grade group to malignancy_for_group() instead of building a payload"
    )


# ── The cohort premise, through the result service ──────────────────────────


def _classification(class_key: str, label: str) -> dict:
    return {
        "status": "completed",
        "prediction": {"class_key": class_key, "label": label, "confidence": 0.93},
    }


def _in_domain(raw: dict, classification: dict):
    """Grade a study as if it had arrived through an in-domain upload path.

    ``build_who_grade_info`` reads the tumour type only when the call is
    asserted, and no upload this application accepts produces that. Passing
    the clinical domain explicitly keeps the premise logic under test instead
    of letting it become unreachable code that quietly rots.
    """
    return build_who_grade_info(
        raw, classification, input_domain=CLINICAL_INPUT_DOMAIN
    )


@pytest.mark.parametrize(
    "class_key, label", [("meningioma", "Meningioma"), ("pituitary", "Pituitary")]
)
def test_an_out_of_domain_type_no_longer_touches_the_grade_or_the_malignancy(
    class_key, label
):
    """The tumour-type classifier may not qualify the grade on BraTS input.

    This inverts what this file asserted before, on evidence. The grade model
    is the in-domain one for every study this application accepts; the type
    classifier is not, and was right on six of ten BraTS cases of known
    glioma. Letting the weaker signal withhold the better-supported one told
    a reader to distrust the wrong half of the page.

    The protection the old behaviour provided has not been dropped, it has
    been moved somewhere it always applies: the grade panel states its cohort
    unconditionally, which also covers a genuine non-glioma the classifier
    failed to flag — the case a classifier-driven caution could never catch.
    """
    info = build_who_grade_info(COMPLETED_GRADE_4, _classification(class_key, label))

    assert info.cohort_premise.status == "unknown"
    assert info.malignancy.status == "derived"
    assert info.warnings == []
    # Untouched, as always.
    assert info.grade_group == "4"
    assert info.probability_grade_4 == pytest.approx(0.518)
    assert info.status == "completed"


def test_the_premise_still_withholds_when_a_type_is_actually_asserted():
    """The withholding machinery is intact for an in-domain upload path.

    Scoped out of today's behaviour by the domain gate, not deleted: if a
    clinical (non-BraTS) upload path is ever added, a meningioma prediction
    must still suppress the malignancy statement.
    """
    info = _in_domain(COMPLETED_GRADE_4, _classification("meningioma", "Meningioma"))

    assert info.cohort_premise.status == "contradicted"
    assert info.malignancy.status == "withheld"
    assert info.malignancy.call is None
    assert any("not a diffuse glioma" in w for w in info.warnings)
    assert any("outside the cohort" in w for w in info.warnings)
    assert info.grade_group == "4"


def test_a_glioma_type_derives_the_malignancy_as_before():
    info = build_who_grade_info(COMPLETED_GRADE_4, _classification("glioma", "Glioma"))

    # Out of domain, so the agreement is not read as agreement.
    assert info.cohort_premise.status == "unknown"
    assert info.malignancy.status == "derived"
    assert info.malignancy.call == "malignant"
    assert info.warnings == []


def test_no_tumour_type_can_manufacture_a_malignancy_call():
    """The asymmetry, restated for the domain gate.

    Whatever the type classifier says, and whatever domain it says it in, it
    may only ever remove a claim. Nothing it returns may add or upgrade one.
    """
    for class_key, label in [
        ("glioma", "Glioma"),
        ("meningioma", "Meningioma"),
        ("pituitary", "Pituitary"),
    ]:
        block = _classification(class_key, label)
        for info in (
            build_who_grade_info(COMPLETED_GRADE_2_3, block),
            _in_domain(COMPLETED_GRADE_2_3, block),
        ):
            assert info.malignancy.call in (None, "malignant")
            assert info.grade_group == "2-3"
            assert info.probability_grade_4 == pytest.approx(0.118)


def test_no_classification_leaves_the_premise_unknown_and_the_behaviour_unchanged():
    """A result with no tumour type must behave exactly as it did before this
    feature existed, so adding the check cannot regress an older record."""
    info = build_who_grade_info(COMPLETED_GRADE_4, None)

    assert info.cohort_premise.status == "unknown"
    assert info.malignancy.status == "derived"
    assert info.warnings == []


@pytest.mark.parametrize(
    "classification",
    [
        {},
        {"status": "not_available"},
        {"status": "completed"},
        {"status": "completed", "prediction": None},
        {"status": "completed", "prediction": "glioma"},
        "glioma",
        42,
    ],
)
def test_a_malformed_classification_block_never_breaks_the_grade(classification):
    """A bad tumour-type block leaves the premise unchecked rather than
    failing the grade, which must render regardless."""
    info = build_who_grade_info(COMPLETED_GRADE_4, classification)

    assert info.status == "completed"
    assert info.grade_group == "4"
    assert info.cohort_premise.status == "unknown"
