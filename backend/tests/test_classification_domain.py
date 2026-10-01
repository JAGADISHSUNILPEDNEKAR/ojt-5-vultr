"""Whether a tumour type may be stated, and the defect that makes it matter.

WHO CNS 2021 grades meningioma 1-3. There is no grade 4 meningioma. The
tumour-type panel and the WHO grade panel come from two models trained on
different datasets, neither aware of the other, so the product was capable of
printing "Meningioma" above "WHO CNS Grade 4" — a pair that cannot exist, with
nothing on screen to say which half was wrong.

These tests pin the resolution: on every input this application accepts, the
tumour type is not asserted, so the pair cannot be rendered. The prediction
itself is untouched and still served.
"""

from __future__ import annotations

import pytest

from app.core.constants import REQUIRED_MODALITIES
from app.inference.classification.domain import (
    BRATS_INPUT_DOMAIN,
    CLINICAL_INPUT_DOMAIN,
    MEASURED_ON_BRATS,
    tumour_type_call,
)
from app.services.result_service import build_classification_info

MENINGIOMA = {
    "class_key": "meningioma",
    "label": "Meningioma",
    "confidence": 0.979,
    "description": "Extra-axial tumour arising from the meninges.",
    "probabilities": [
        {"class_key": "meningioma", "label": "Meningioma", "probability": 0.979},
        {"class_key": "glioma", "label": "Glioma", "probability": 0.011},
        {"class_key": "pituitary", "label": "Pituitary tumour", "probability": 0.010},
    ],
}


def _completed(prediction: dict | None = None) -> dict:
    return {"status": "completed", "prediction": prediction or dict(MENINGIOMA), "warnings": []}


# ── The upload contract is what makes this unconditional ────────────────────


def test_the_app_accepts_only_brats_format_input():
    """The premise of the whole module, asserted rather than assumed.

    If a clinical upload path is ever added, this fails and whoever adds it
    has to decide deliberately whether the classifier is in domain for it.
    """
    assert set(REQUIRED_MODALITIES) == {"t1", "t1ce", "t2", "flair"}


# ── The call ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("class_key", ["meningioma", "glioma", "pituitary"])
def test_every_class_is_withheld_on_brats_input(class_key: str):
    """Including glioma.

    Suppressing only the predictions that look wrong would be using ground
    truth this system does not have, and would turn the panel into a
    rubber stamp for the answer we expected.
    """
    call = tumour_type_call({"class_key": class_key})

    assert call["status"] == "withheld"
    assert call["input_domain"] == BRATS_INPUT_DOMAIN


def test_an_in_domain_input_is_asserted():
    call = tumour_type_call({"class_key": "glioma"}, input_domain=CLINICAL_INPUT_DOMAIN)

    assert call["status"] == "asserted"
    assert "reason" not in call


@pytest.mark.parametrize("prediction", [None, {}, "meningioma", 7, {"label": "x"}])
def test_a_malformed_prediction_is_never_asserted(prediction):
    assert tumour_type_call(prediction)["status"] == "withheld"
    assert (
        tumour_type_call(prediction, input_domain=CLINICAL_INPUT_DOMAIN)["status"]
        == "withheld"
    )


def test_the_withheld_call_quantifies_the_cost():
    """An unquantified "unreliable" invites the reader to pick their own
    discount, and most will pick a gentler one than six in ten."""
    measured = tumour_type_call({"class_key": "meningioma"})["measured"]

    assert measured["studies"] == 10
    assert measured["correct"] == 6
    assert {c["name"] for c in measured["cohorts"]} == {"BraTS 2021", "BraTS-Africa"}
    africa = next(c for c in measured["cohorts"] if c["name"] == "BraTS-Africa")
    assert africa == {"name": "BraTS-Africa", "studies": 3, "correct": 0}


def test_the_measured_block_is_copied_not_shared():
    """A caller mutating the returned dict must not edit the constant."""
    call = tumour_type_call({"class_key": "glioma"})
    call["measured"]["correct"] = 10

    assert MEASURED_ON_BRATS["correct"] == 6


# ── Through the result service ──────────────────────────────────────────────


def test_the_prediction_survives_withholding_untouched():
    """Withholding denies that the output is a finding. It does not deny that
    the model produced it, and the distribution is still served."""
    info = build_classification_info(_completed())

    assert info.call.status == "withheld"
    assert info.prediction.label == "Meningioma"
    assert info.prediction.confidence == pytest.approx(0.979)
    assert len(info.prediction.probabilities) == 3


def test_a_stored_blob_cannot_assert_a_type_the_domain_rules_withhold():
    """Decided on read, so a record written by any earlier version — or a
    hand-edited one — cannot resurrect an asserted tumour type."""
    stored = _completed()
    stored["call"] = {"status": "asserted", "note": "trust me"}

    assert build_classification_info(stored).call.status == "withheld"


def test_a_result_written_before_this_field_existed_gains_it():
    info = build_classification_info(_completed())

    assert info.call is not None


@pytest.mark.parametrize("status", ["not_available", "failed", "not_applicable"])
def test_no_call_is_attached_where_there_is_no_prediction(status: str):
    info = build_classification_info({"status": status, "prediction": None})

    assert info.call is None
    assert info.prediction is None
