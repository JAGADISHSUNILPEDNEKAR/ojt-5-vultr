"""Inbound molecular pathology, reconciled against the existing record.

``target.md`` item 22's second acceptance criterion: "Inbound molecular data is
reconciled against the existing pathology record, never silently overwriting a
human entry."

So this module **never writes**. It compares and returns a proposal. Each field
lands in exactly one bucket:

``fill``
    the stored value is absent or ``unknown`` and the message supplies one. Safe
    to apply, because nothing a human entered is replaced.
``agree``
    both sides say the same thing. Nothing to do.
``conflict``
    both sides have a value and they differ. **Never auto-applied.** A human
    decides, because the stored value may be the one a pathologist typed from
    the signed report and the inbound one may be an earlier draft.
``ignored``
    a field this application does not model, or a value it cannot parse. Carried
    through so the proposal accounts for everything in the message.

Applying a proposal is a separate, explicit act by a user with
``CLINICAL_WRITE``, and it applies only the ``fill`` entries unless the user
resolves each conflict individually.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: The marker fields this application models, and the values each accepts.
TRISTATE = ("positive", "negative", "unknown")
MARKER_FIELDS: dict[str, tuple[str, ...]] = {
    "idh_status": ("mutant", "wildtype", "unknown"),
    "codeletion_1p19q": ("codeleted", "intact", "unknown"),
    "mgmt_promoter": ("methylated", "unmethylated", "unknown"),
    "atrx_status": ("lost", "retained", "unknown"),
    "tert_promoter": TRISTATE,
    "egfr_amplification": TRISTATE,
    "cdkn2a_b_deletion": TRISTATE,
    "h3k27m": TRISTATE,
}

#: Synonyms seen in real lab feeds, mapped onto the values above. Anything not
#: listed is ``ignored`` rather than guessed.
SYNONYMS: dict[str, dict[str, str]] = {
    "idh_status": {
        "mut": "mutant", "mutated": "mutant", "idh-mutant": "mutant", "positive": "mutant",
        "wt": "wildtype", "wild-type": "wildtype", "wild type": "wildtype", "negative": "wildtype",
    },
    "codeletion_1p19q": {
        "codeletion": "codeleted", "co-deleted": "codeleted", "deleted": "codeleted",
        "present": "codeleted", "positive": "codeleted",
        "non-codeleted": "intact", "not codeleted": "intact", "absent": "intact",
        "negative": "intact", "retained": "intact",
    },
    "mgmt_promoter": {
        "methylation": "methylated", "positive": "methylated", "hypermethylated": "methylated",
        "unmethylation": "unmethylated", "negative": "unmethylated",
    },
    "atrx_status": {
        "loss": "lost", "lost expression": "lost", "negative": "lost",
        "intact": "retained", "positive": "retained", "preserved": "retained",
    },
}

UNSET = ("", "unknown", "not_tested", "not tested", "none", "n/a", "na", "pending")

FILL = "fill"
AGREE = "agree"
CONFLICT = "conflict"
IGNORED = "ignored"


@dataclass(frozen=True)
class FieldProposal:
    field_name: str
    disposition: str
    stored: object
    incoming: object
    detail: str = ""


@dataclass
class Reconciliation:
    subject_id: str
    entries: list[FieldProposal] = field(default_factory=list)

    def of(self, disposition: str) -> list[FieldProposal]:
        return [item for item in self.entries if item.disposition == disposition]

    @property
    def fills(self) -> dict[str, object]:
        """The only changes that may be applied without a human resolving them."""
        return {item.field_name: item.incoming for item in self.of(FILL)}

    @property
    def has_conflicts(self) -> bool:
        return bool(self.of(CONFLICT))

    def payload(self) -> dict:
        return {
            "subject_id": self.subject_id,
            "applied_automatically": False,
            "safe_to_fill": self.fills,
            "conflicts": [
                {
                    "field": item.field_name,
                    "stored": item.stored,
                    "incoming": item.incoming,
                    "detail": item.detail,
                }
                for item in self.of(CONFLICT)
            ],
            "agreements": [item.field_name for item in self.of(AGREE)],
            "ignored": [
                {"field": item.field_name, "incoming": item.incoming, "detail": item.detail}
                for item in self.of(IGNORED)
            ],
            "note": (
                "Nothing has been written. Fields under safe_to_fill replace no human "
                "entry and may be applied. Every conflict needs a person to choose, "
                "because the stored value may be the one typed from a signed report."
            ),
        }


def _normalise(name: str, value: object) -> str | None:
    """A recognised value, or ``None`` when it cannot be mapped without guessing."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text in UNSET:
        return "unknown"
    allowed = MARKER_FIELDS.get(name, ())
    if text in allowed:
        return text
    mapped = SYNONYMS.get(name, {}).get(text)
    if mapped in allowed:
        return mapped
    return None


def _is_unset(value: object) -> bool:
    return value is None or str(value).strip().lower() in UNSET


def reconcile_molecular(
    *, subject_id: str, stored: dict | None, incoming: dict
) -> Reconciliation:
    """Compare an inbound molecular payload with the stored pathology record."""
    record = dict(stored or {})
    result = Reconciliation(subject_id=subject_id)

    for name, value in sorted(incoming.items()):
        if name == "ki67_percent":
            result.entries.append(_numeric(name, record.get(name), value))
            continue
        if name == "who_grade":
            result.entries.append(_grade(name, record.get(name), value))
            continue
        if name not in MARKER_FIELDS:
            result.entries.append(
                FieldProposal(name, IGNORED, record.get(name), value,
                              "This application does not model that field.")
            )
            continue

        normalised = _normalise(name, value)
        if normalised is None:
            result.entries.append(
                FieldProposal(name, IGNORED, record.get(name), value,
                              "The value is not one this application recognises, and it "
                              "was not guessed at.")
            )
            continue
        current = record.get(name)
        if normalised == "unknown":
            result.entries.append(
                FieldProposal(name, IGNORED, current, value,
                              "The message reports no result for that marker.")
            )
        elif _is_unset(current):
            result.entries.append(FieldProposal(name, FILL, current, normalised))
        elif str(current).strip().lower() == normalised:
            result.entries.append(FieldProposal(name, AGREE, current, normalised))
        else:
            result.entries.append(
                FieldProposal(name, CONFLICT, current, normalised,
                              "The stored value and the inbound value disagree.")
            )
    return result


def _numeric(name: str, stored: object, incoming: object) -> FieldProposal:
    try:
        value = float(str(incoming).strip().rstrip("%"))
    except (TypeError, ValueError):
        return FieldProposal(name, IGNORED, stored, incoming, "Not a number.")
    if not 0.0 <= value <= 100.0:
        return FieldProposal(name, IGNORED, stored, incoming, "Outside 0-100 per cent.")
    value = round(value, 1)
    if stored is None:
        return FieldProposal(name, FILL, stored, value)
    try:
        if abs(float(stored) - value) < 0.05:
            return FieldProposal(name, AGREE, stored, value)
    except (TypeError, ValueError):
        return FieldProposal(name, CONFLICT, stored, value, "The stored value is not a number.")
    return FieldProposal(name, CONFLICT, stored, value, "The stored and inbound values disagree.")


def _grade(name: str, stored: object, incoming: object) -> FieldProposal:
    text = str(incoming).strip().upper().removeprefix("WHO").strip()
    roman = {"I": 1, "II": 2, "III": 3, "IV": 4}
    value = roman.get(text)
    if value is None:
        try:
            value = int(text)
        except (TypeError, ValueError):
            return FieldProposal(name, IGNORED, stored, incoming, "Not a WHO grade.")
    if value not in (1, 2, 3, 4):
        return FieldProposal(name, IGNORED, stored, incoming, "Not a WHO grade from 1 to 4.")
    if stored is None:
        return FieldProposal(name, FILL, stored, value)
    if int(stored) == value:
        return FieldProposal(name, AGREE, stored, value)
    return FieldProposal(
        name, CONFLICT, stored, value,
        "The stored grade and the inbound grade disagree. A grade drives the "
        "cohort premise check, so this one is never applied automatically.",
    )
