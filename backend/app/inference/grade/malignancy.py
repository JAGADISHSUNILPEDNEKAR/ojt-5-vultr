"""Benign / malignant — a definition applied, not a model prediction.

Why this is not a classifier
----------------------------
Neither dataset in this repository carries a benign/malignant label, so there
is nothing to train on and nothing to measure against:

* **UCSF-PDGM** (the WHO-grade cohort) is diffuse glioma only. All 501 studies
  are Glioblastoma IDH-wildtype (374), Astrocytoma IDH-mutant (90), Astrocytoma
  IDH-wildtype (24) or Oligodendroglioma IDH-mutant 1p/19q-codeleted (13).
  Under WHO CNS 2021 every one of those, at every grade the cohort contains,
  is malignant. A head trained on this cohort would learn a constant: 100 %
  accuracy, zero information, and no ability to recognise a benign tumour it
  had never seen.
* **The figshare tumour-type dataset** (Cheng et al., DOI
  10.6084/m9.figshare.1512427.v8) carries no such annotation at all, which is
  why the tumour-type panel reports ``not_implemented`` and continues to.

The tempting shortcut is to map the tumour-type classifier's output —
meningioma and pituitary to "benign", glioma to "malignant". This module does
not do that, for the reason ``grade_task_definition.md`` §2.3 gives for
refusing the HGG/LGG mapping: it is an unvalidated label mapping with no ground
truth to measure its error rate against. It is also wrong often enough to
matter, since roughly a fifth of meningiomas are WHO grade 2 or 3 (atypical or
anaplastic) rather than benign grade 1.

What is left that is honest
---------------------------
One thing, and this module does exactly it. WHO CNS 2021 defines diffuse
gliomas of grade 2 and above as malignant. The grade model's own task
definition places every case it can speak about inside that cohort. So when the
grade pipeline returns a grade group, the malignancy of that grade group
follows **by definition of the classification system**, with no model involved
and no probability attached.

That makes the output a *derivation*, and the payload says so structurally
rather than in prose: :attr:`is_prediction` is ``False``, there is no
confidence field for a caller to render as one, and the premise the whole
statement rests on travels with it as a required field. A client that wants to
show a number has none to show.

The premise, stated plainly
---------------------------
**The derivation is conditional on the tumour being a diffuse glioma, and this
system cannot establish that.** The tumour-type classifier predicts glioma /
meningioma / pituitary on an unrelated 2-D dataset and has never been evaluated
as a gate for the grade model; chaining them would compound two error rates
that nothing here has measured. So the premise is reported as a premise, on
every payload, and a caller that drops it is misrepresenting the output.
"""

from __future__ import annotations

from typing import Any

from .config import GRADE_GROUP_2_3, GRADE_GROUP_4

#: The WHO CNS 2021 grades this repository's grade model can return, each with
#: the malignancy that edition assigns it for a diffuse glioma. There is no
#: "benign" key: grade 1 entities (e.g. pilocytic astrocytoma) are outside the
#: UCSF-PDGM cohort entirely, so no model here can produce one and no mapping
#: here may imply otherwise.
MALIGNANT_GRADE_GROUPS = (GRADE_GROUP_4, GRADE_GROUP_2_3)

MALIGNANT = "malignant"

#: The source of the definition, named so a reader can check it rather than
#: take this module's word for it.
BASIS = (
    "WHO Classification of Tumours of the Central Nervous System, 5th edition "
    "(WHO CNS 2021), doi:10.1093/neuonc/noab106"
)

DERIVATION = (
    "Diffuse gliomas are graded 2, 3 or 4 under WHO CNS 2021, and all three "
    "grades are malignant. The predicted grade group is therefore malignant by "
    "definition of the grading system, not by a model decision."
)

#: Carried on every derived payload. The first entry is the premise the whole
#: statement rests on and is deliberately first.
LIMITATIONS: tuple[str, ...] = (
    "This is conditional on the tumour being a diffuse glioma. The system "
    "cannot establish that: the tumour-type classifier was trained on an "
    "unrelated dataset and has never been evaluated as a gate for the grade "
    "model, so it is not used as one. On a meningioma, a pituitary tumour, a "
    "metastasis or a non-tumour finding, the premise fails and this statement "
    "does not apply.",
    "This is a definition applied to a model's output, not a measurement. It "
    "inherits every error the grade prediction makes, and it carries no "
    "accuracy figure of its own because no benign/malignant ground truth "
    "exists in either training dataset.",
    "No benign result is possible here. WHO CNS grade 1 entities are outside "
    "the grade model's cohort, so the absence of a benign call is a limit of "
    "the cohort and not evidence that a tumour is malignant.",
    "Malignant is not a statement about prognosis, stage or treatment. No "
    "cancer stage is produced anywhere in this system.",
)

NOT_DERIVABLE_REASON = (
    "NOT DERIVED — a benign/malignant statement here is a WHO CNS 2021 "
    "definition applied to a predicted grade group, so it exists only when a "
    "grade was predicted. No grade is available for this study."
)

# --------------------------------------------------------------------------
# The glioma premise, checked against the tumour-type prediction
# --------------------------------------------------------------------------

#: The tumour-type classifier's key for the one cohort the grade model was
#: built on. `backend/app/inference/classification/config.py` owns the
#: vocabulary; this is the single member of it that supports the premise.
GLIOMA_TYPE_KEY = "glioma"

#: Types whose presence CONTRADICTS the premise. Neither is a diffuse glioma,
#: so the grade model's cohort does not contain them and the WHO CNS 2021
#: diffuse-glioma definition does not apply to them. Roughly four in five
#: meningiomas are WHO grade 1 (benign), and pituitary adenomas are benign
#: almost without exception — so asserting "malignant" on either is not a
#: conservative error, it is the dangerous direction.
PREMISE_CONTRADICTING_TYPES = ("meningioma", "pituitary")

#: Why the type classifier may only ever SUPPRESS a malignancy call.
#:
#: `grade_task_definition.md` §9.2 rules out chaining the tumour-type
#: classifier to GATE a grade prediction, because that compounds two error
#: rates nobody has measured. Using it to withhold a statement is the opposite
#: operation and carries the opposite risk: a type error can only ever cost a
#: caveat, never manufacture a claim. The asymmetry is the justification, it is
#: enforced by `premise_for_type` returning no `call`, and a test asserts that
#: no tumour type can produce or change one.
WITHHELD_REASON_TEMPLATE = (
    "WITHHELD — a benign/malignant statement here is the WHO CNS 2021 "
    "definition for diffuse gliomas, applied to the predicted grade group. "
    "The tumour-type classifier predicts {label}, which is not a diffuse "
    "glioma, so the premise behind that definition is contradicted and no "
    "malignancy is asserted for this study. This is not a finding that the "
    "tumour is benign: it is the absence of a claim."
)

PREMISE_CONTRADICTED_MESSAGE = (
    "The tumour-type classifier predicts {label}, which is not a diffuse "
    "glioma. The WHO CNS grade model was developed and evaluated on adult "
    "diffuse glioma only, so a grade for this study falls outside the cohort "
    "the model was built on and should not be read as a WHO CNS 2021 grade "
    "for a {label}."
)

PREMISE_UNKNOWN_MESSAGE = (
    "No tumour type is available for this study, so the premise behind the "
    "grade — that the tumour is a diffuse glioma — could not be checked."
)

PREMISE_SUPPORTED_MESSAGE = (
    "The tumour-type classifier predicts glioma, which is consistent with the "
    "grade model's cohort. That is agreement between two models, not "
    "verification: the classifier was trained on an unrelated dataset and has "
    "never been evaluated as a gate for the grade model."
)


def premise_for_type(tumour_type: object, label: object = None) -> dict[str, Any]:
    """Classify the glioma premise against the tumour-type prediction.

    Returns one of three states — ``supported``, ``contradicted`` or
    ``unknown`` — and never a malignancy call. It is the single place that
    reads the tumour type, so both the malignancy statement and the grade
    panel's cohort caution derive from one decision rather than two that could
    drift apart.
    """
    display = str(label) if label else (str(tumour_type) if tumour_type else None)
    if tumour_type in PREMISE_CONTRADICTING_TYPES:
        return {
            "status": "contradicted",
            "tumour_type": tumour_type,
            "tumour_type_label": display,
            "message": PREMISE_CONTRADICTED_MESSAGE.format(label=display),
        }
    if tumour_type == GLIOMA_TYPE_KEY:
        return {
            "status": "supported",
            "tumour_type": tumour_type,
            "tumour_type_label": display,
            "message": PREMISE_SUPPORTED_MESSAGE,
        }
    return {
        "status": "unknown",
        "tumour_type": None,
        "tumour_type_label": None,
        "message": PREMISE_UNKNOWN_MESSAGE,
    }


def malignancy_for_group(group: object, premise: dict[str, Any] | None = None) -> dict[str, Any]:
    """Derive the malignancy statement from a grade group alone.

    This is the whole definition, and it is the entry point for a caller that
    already holds a validated grade group — which is every caller that is not
    reading a raw service payload. Taking the group rather than a payload is
    deliberate: it means such a caller never has to build a dict shaped like a
    service response in order to ask a question about one grade. (A fabricated
    ``{"status": "completed", ...}`` in a serving module also trips the
    anti-fabrication grep in ``test_classification_no_mock.py``, and rightly —
    only the trained services may write a completed status.)

    Anything that is not one of the two groups this model can emit yields
    ``not_derivable``. That includes ``None`` and the grade numerals ``"2"``
    and ``"3"``, which the binary model cannot issue: guessing "malignant"
    from a value this system does not produce would be the derivation
    inventing a premise for itself.

    ``premise`` is the result of :func:`premise_for_type`. When it reports
    ``contradicted`` the call is **withheld**: the grade may well be a real
    model output, but the WHO CNS 2021 diffuse-glioma definition is not
    applicable to a tumour the type classifier says is not a diffuse glioma.
    Withholding is the only thing the premise can do — it never produces a
    call, never changes one, and never yields "benign".

    Pure, and does no I/O: it is a definition lookup, and anything heavier
    would misrepresent what it does.
    """
    if premise and premise.get("status") == "contradicted":
        return {
            "status": "withheld",
            "call": None,
            "is_prediction": False,
            "reason": WITHHELD_REASON_TEMPLATE.format(
                label=premise.get("tumour_type_label") or premise.get("tumour_type")
            ),
            "contradicted_by": {
                "field": "classification.prediction.class_key",
                "value": premise.get("tumour_type"),
                "label": premise.get("tumour_type_label"),
            },
            "basis": BASIS,
            "limitations": list(LIMITATIONS),
        }

    if group not in MALIGNANT_GRADE_GROUPS:
        return {
            "status": "not_derivable",
            "call": None,
            "is_prediction": False,
            "reason": NOT_DERIVABLE_REASON,
            "basis": BASIS,
            "limitations": list(LIMITATIONS),
        }

    return {
        "status": "derived",
        "call": MALIGNANT,
        # Structural, not prose. A client cannot render this as a model
        # confidence, because there is no number here to render.
        "is_prediction": False,
        "derived_from": {
            "field": "who_grade.grade_group",
            "value": group,
            "display": (
                "WHO CNS Grade 4" if group == GRADE_GROUP_4 else "WHO CNS Grade 2–3"
            ),
        },
        "basis": BASIS,
        "derivation": DERIVATION,
        "limitations": list(LIMITATIONS),
    }


def derive_malignancy(
    grade: dict[str, Any] | None,
    premise: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive the malignancy statement from a WHO-grade payload.

    ``grade`` is the dict :meth:`WhoGradeService.predict` returns, or any
    payload carrying ``status`` — including the ``not_available``, ``failed``
    and ``not_applicable`` ones, which all yield ``not_derivable``. ``None`` is
    accepted and treated the same way, so a caller that has no grade block at
    all does not have to special-case it.

    A payload must be complete *and* carry a usable group; this is the only
    place the status is consulted, and :func:`malignancy_for_group` holds the
    definition itself.
    """
    payload = grade or {}
    if payload.get("status") != "completed":
        return malignancy_for_group(None, premise)
    return malignancy_for_group(payload.get("grade_group"), premise)
