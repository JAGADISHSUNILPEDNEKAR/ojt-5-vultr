"""Demographic and clinical context that no model in this application reads.

The record is entered by a user and displayed for reference. This module does
not reconcile it with a prediction, does not score it, and does not adjust a
grade. The grade ensemble and the tumour-type classifier are image-only.

The wording in ``CLINICAL_CONTEXT_DISCLAIMER`` is target.md §7.10. Do not
paraphrase it.
"""

from __future__ import annotations

AGE_UNIT = "years"
AGE_YEARS_MAX = 130
# Karnofsky Performance Status is defined in steps of 10.
KPS_VALUES = frozenset(range(0, 101, 10))
SYMPTOMS_MAX_LENGTH = 500
# One unit, fixed. A missing dose is null, not a conversion into something else.
STEROID_DOSE_UNIT = "mg/day dexamethasone-equivalent"
NOT_RECORDED = "not recorded"

# target.md §7.10, verbatim.
CLINICAL_CONTEXT_DISCLAIMER = (
    "Entered by a user and displayed for reference. The grade and tumour-type models "
    "are image-only: they take no demographic or clinical covariates and did not see "
    "any of these values. Nothing on this result is adjusted for them."
)

_SEX_LABELS = {
    "female": "Female",
    "male": "Male",
    "other": "Other",
    "unknown": "Unknown",
}


def display_optional_number(value: float | int | None) -> str:
    """Show a stored number, keeping zero and leaving a null as not recorded."""
    if value is None:
        return NOT_RECORDED
    if value == 0:
        return "0"
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text or "0"


def display_sex(value: str | None) -> str:
    """An explicit unknown stays unknown. A blank field stays not recorded."""
    if value is None:
        return NOT_RECORDED
    return _SEX_LABELS.get(value, value)


def display_symptoms(value: str | None) -> str:
    if value is None or value == "":
        return NOT_RECORDED
    return value
