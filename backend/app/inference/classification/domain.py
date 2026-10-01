"""Whether the tumour-type prediction may be asserted for a given input.

The tumour-type classifier is a figshare ResNet18 trained on **non-skull-
stripped clinical T1ce slices at 0.49 mm in-plane**. This application accepts
only **skull-stripped BraTS-format studies at 1.0 mm**: ``REQUIRED_MODALITIES``
in ``app/core/constants.py`` is ``(t1, t1ce, t2, flair)``, and a case cannot
reach READY without all four. There is therefore no upload path on which this
classifier is in domain, which is why the two warnings in ``service.py`` are
emitted unconditionally rather than detected per case — the condition they
describe is always true.

What that costs, measured
-------------------------
Hand-checked on 2026-10-01 against ten studies whose tumour type is glioma by
dataset construction:

====================  =======  =======================================
Cohort                Studies  Tumour type returned
====================  =======  =======================================
BraTS 2021                  7  6 glioma, 1 meningioma (low confidence)
BraTS-Africa                3  3 meningioma
====================  =======  =======================================

Six of ten, against a held-out macro F1 of 0.958 on the classifier's own
figshare test split. BraTS-Africa is nought for three, consistent with a wider
acquisition gap there (different scanners, frequently lower field strength).

Why the headline is withheld rather than cautioned
--------------------------------------------------
A softmax over an out-of-domain input still sums to one, so the model reports
97.9 % on a study it has no basis to classify. Confidence is not evidence here,
and a caution printed underneath a 3xl "Meningioma" does not survive a reader
who takes the headline — which is the reader this matters for.

The clinical form of the failure is specific and not recoverable by wording:
WHO CNS 2021 grades meningioma 1-3. There is no grade 4 meningioma. So a
meningioma headline beside the grade panel's "WHO CNS Grade 4" asserts a pair
that cannot exist, and the reader has no way to tell which half is wrong.
Withholding the headline removes the pair structurally; nothing else does.

The distribution is still served, and the panel still renders it, because it
remains a true statement about the model. It is framed as what it measures:
the classifier, not the patient.

This is the same asymmetry ``grade/malignancy.py`` argues for and the opposite
direction of travel. Withholding can only ever cost a caveat; it can never
manufacture a claim.
"""

from __future__ import annotations

from typing import Any

#: The domain the checkpoint was trained on: non-skull-stripped clinical T1ce.
CLINICAL_INPUT_DOMAIN = "clinical-t1ce"

#: The domain this application accepts, enforced by ``REQUIRED_MODALITIES``.
BRATS_INPUT_DOMAIN = "brats-format"

WITHHELD_REASON = (
    "WITHHELD — this classifier was trained on non-skull-stripped clinical "
    "T1ce slices at 0.49 mm in-plane. This application accepts only "
    "skull-stripped BraTS-format studies at 1.0 mm, so the classifier is out "
    "of domain on every case it is given here and its output is not asserted "
    "as this study's tumour type. The class probabilities below are still "
    "shown: they describe the model's behaviour on out-of-domain input, not a "
    "finding about this patient."
)

WITHHELD_SUMMARY = (
    "Not predicted — the tumour-type classifier is out of domain on every "
    "study this application accepts."
)

#: Carried on the withheld call so a client can state the cost rather than
#: assert an unquantified "unreliable". Hand-checked, and labelled as such:
#: ten studies is an indication, not an evaluation.
MEASURED_ON_BRATS: dict[str, Any] = {
    "checked_on": "2026-10-01",
    "method": "hand-check against studies whose type is glioma by construction",
    "studies": 10,
    "correct": 6,
    "cohorts": [
        {"name": "BraTS 2021", "studies": 7, "correct": 6},
        {"name": "BraTS-Africa", "studies": 3, "correct": 0},
    ],
    "comparison_figshare_test_macro_f1": 0.958,
    "note": (
        "Ten studies is an indication of the domain gap, not a formal "
        "evaluation. It is reported because an unquantified 'unreliable' "
        "invites a reader to discount it."
    ),
}

ASSERTED_NOTE = (
    "The classifier is in its training domain for this input, so the "
    "prediction is asserted as this study's tumour type."
)


def tumour_type_call(
    prediction: object,
    *,
    input_domain: str = BRATS_INPUT_DOMAIN,
) -> dict[str, Any]:
    """Decide whether the tumour-type prediction may be stated as a finding.

    ``prediction`` is the stored prediction block, or anything at all — a
    malformed one must never produce an asserted call, so the only input that
    can reach ``asserted`` is a dict carrying a ``class_key``.

    ``input_domain`` defaults to what this application actually accepts. The
    in-domain branch is real rather than dead code: it is the branch a
    non-BraTS upload path would take, and keeping it means that path changes
    one argument instead of rediscovering this decision.

    Returns a block with ``status`` ``"asserted"`` or ``"withheld"``. It never
    alters the prediction or the probabilities, and there is no branch on
    WHICH class was predicted — suppressing only the predictions that look
    wrong would be using ground truth this system does not have.
    """
    usable = isinstance(prediction, dict) and bool(prediction.get("class_key"))

    if input_domain == CLINICAL_INPUT_DOMAIN and usable:
        return {
            "status": "asserted",
            "input_domain": input_domain,
            "note": ASSERTED_NOTE,
        }

    return {
        "status": "withheld",
        "input_domain": input_domain,
        "reason": WITHHELD_REASON,
        "summary": WITHHELD_SUMMARY,
        "measured": dict(MEASURED_ON_BRATS),
    }
