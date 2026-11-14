"""Metadata-only modality assignment.

Evidence is text and numeric DICOM attributes. Pixel values are never read.
A description token by itself is a candidate, not an identification: timing,
inversion time, sequence name, or contrast has to agree before a slot is
filled without a reader. Two series for one slot, or a description that
disagrees with the timing, stays unresolved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.dicom.contract import (
    INVALID_MODALITY_ASSIGNMENT,
    MISSING_REQUIRED_MODALITY,
    MODALITY_ORDER,
)

_T1 = re.compile(r"(?<![A-Z0-9])T1(W|_)?(?![A-Z0-9])")
_T2 = re.compile(r"(?<![A-Z0-9])T2(W|_)?(?![A-Z0-9])")
_FLAIR = re.compile(r"FLAIR")
_CONTRAST_TEXT = re.compile(r"GAD|GADOLINIUM|\+C\b|POST(?:\s|-)?CON|CONTRAST|T1CE|T1C(?![A-Z])")
_VENDOR_T1 = ("MPRAGE", "MP-RAGE", "BRAVO", "SPGR", "FSPGR", "TFE")
_VENDOR_T2 = ("CUBE T2", "SPACE T2")
_VENDOR_FLAIR = ("CUBE FLAIR", "SPACE FLAIR")


@dataclass
class SeriesEvidence:
    series_instance_uid: str
    series_description: str | None
    protocol_name: str | None
    sequence_name: str | None
    scanning_sequence: str | None
    sequence_variant: str | None
    echo_time: float | None
    repetition_time: float | None
    inversion_time: float | None
    contrast_agent: str | None
    image_type: tuple[str, ...]
    excluded: bool
    excluded_reason: str | None = None


@dataclass
class ModalityDecision:
    series_instance_uid: str
    state: str
    modality: str | None
    evidence: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    excluded_reason: str | None = None


@dataclass
class SlotAssignment:
    """How the four model slots were filled, or why they were not."""

    state: str
    slots: dict[str, str]
    decisions: list[ModalityDecision]
    refusal_code: str | None = None
    reader_intervention_possible: bool = False


@dataclass
class ReaderOverride:
    series_instance_uid: str
    modality: str
    actor: str
    recorded_at: str
    reason: str | None = None


def decide_series(evidence: SeriesEvidence) -> ModalityDecision:
    """Score one series from its header. Does not look at any other series."""
    if evidence.excluded:
        return ModalityDecision(
            series_instance_uid=evidence.series_instance_uid,
            state="excluded",
            modality=None,
            evidence=["localizer_or_scout"],
            excluded_reason=evidence.excluded_reason or "localizer",
        )
    text = " ".join(
        part.upper()
        for part in (
            evidence.series_description or "",
            evidence.protocol_name or "",
            evidence.sequence_name or "",
        )
        if part
    )
    reasons: dict[str, list[str]] = {name: [] for name in MODALITY_ORDER}
    flair = bool(_FLAIR.search(text)) or any(token in text for token in _VENDOR_FLAIR)
    t1 = bool(_T1.search(text)) or any(token in text for token in _VENDOR_T1)
    t2 = bool(_T2.search(text)) or any(token in text for token in _VENDOR_T2)
    contrast = bool(_CONTRAST_TEXT.search(text)) or bool(evidence.contrast_agent)
    te = evidence.echo_time
    tr = evidence.repetition_time
    ti = evidence.inversion_time

    if flair:
        reasons["flair"].append("description_or_sequence:FLAIR")
    if t1 and not flair:
        reasons["t1"].append("description_or_sequence:T1")
    if t2 and not flair:
        reasons["t2"].append("description_or_sequence:T2")
    if contrast and (t1 or (not t2 and not flair)):
        reasons["t1ce"].append(
            "contrast_agent" if evidence.contrast_agent else "description:contrast"
        )
    if te is not None and te <= 30:
        reasons["t1"].append("echo_time<=30")
        reasons["t1ce"].append("echo_time<=30")
    if te is not None and te >= 80:
        reasons["t2"].append("echo_time>=80")
        reasons["flair"].append("echo_time>=80")
    if tr is not None and tr >= 2000:
        reasons["t2"].append("repetition_time>=2000")
        reasons["flair"].append("repetition_time>=2000")
    if tr is not None and tr < 1500:
        reasons["t1"].append("repetition_time<1500")
        reasons["t1ce"].append("repetition_time<1500")
    if ti is not None and ti >= 1500:
        reasons["flair"].append("inversion_time>=1500")
    if ti is not None and ti < 1200 and t1:
        reasons["t1"].append("inversion_time<1200_with_T1")

    conflicts: list[str] = []
    if flair and t1 and (ti is None or ti < 1500):
        conflicts.append("description_names_T1_and_FLAIR_without_long_inversion_time")
    if t1 and te is not None and te >= 80 and not flair:
        conflicts.append("description_names_T1_but_echo_time_is_long")
    if t2 and ti is not None and ti >= 1500:
        conflicts.append("description_names_T2_but_inversion_time_is_long")
    if flair and contrast:
        conflicts.append("FLAIR_description_with_contrast_metadata")
    if t1 and not contrast and "contrast_agent" in reasons["t1ce"]:
        conflicts.append("T1_description_with_contrast_agent")

    # A slot is identified only when an identity token agrees with at least
    # one timing or contrast token. An identity token alone is a candidate.
    # A timing token alone is not an identity.
    supported: dict[str, list[str]] = {}
    for modality, items in reasons.items():
        identity = [item for item in items if _is_identity(item)]
        corroboration = [item for item in items if item not in identity]
        if identity and corroboration:
            supported[modality] = identity + corroboration
    if "t1" in supported and "t1ce" in supported:
        # Short TE and TR match both. Contrast decides which slot, and it
        # does not leave both of them identified.
        kept = "t1ce" if contrast else "t1"
        supported = {kept: supported[kept]}

    if conflicts:
        return ModalityDecision(
            series_instance_uid=evidence.series_instance_uid,
            state="ambiguous",
            modality=None,
            evidence=sorted({item for items in reasons.values() for item in items}),
            conflicts=conflicts,
        )
    if len(supported) == 1:
        modality, items = next(iter(supported.items()))
        return ModalityDecision(
            series_instance_uid=evidence.series_instance_uid,
            state="identified",
            modality=modality,
            evidence=items,
        )
    if len(supported) > 1:
        return ModalityDecision(
            series_instance_uid=evidence.series_instance_uid,
            state="ambiguous",
            modality=None,
            evidence=sorted({item for items in supported.values() for item in items}),
            conflicts=["metadata_supports_more_than_one_slot"],
        )
    named_only = [
        modality
        for modality, items in reasons.items()
        if any(_is_identity(item) for item in items)
    ]
    if len(named_only) == 1:
        modality = named_only[0]
        return ModalityDecision(
            series_instance_uid=evidence.series_instance_uid,
            state="candidate",
            modality=modality,
            evidence=reasons[modality],
            conflicts=["description_without_supporting_timing_or_contrast"],
        )
    if reasons_flat(reasons):
        return ModalityDecision(
            series_instance_uid=evidence.series_instance_uid,
            state="candidate",
            modality=None,
            evidence=reasons_flat(reasons),
            conflicts=["timing_without_a_series_description"],
        )
    return ModalityDecision(
        series_instance_uid=evidence.series_instance_uid,
        state="unsupported",
        modality=None,
        evidence=[],
        conflicts=["no_modality_metadata"],
    )


def reasons_flat(reasons: dict[str, list[str]]) -> list[str]:
    return sorted({item for items in reasons.values() for item in items})


def _is_identity(item: str) -> bool:
    return item.startswith("description") or item.startswith("contrast_agent")


def assign_slots(
    decisions: list[ModalityDecision],
    overrides: list[ReaderOverride] | None = None,
) -> SlotAssignment:
    """Fill T1, T1ce, T2, and FLAIR, or leave the study for a reader."""
    if overrides:
        return _from_overrides(decisions, overrides)
    by_slot: dict[str, list[ModalityDecision]] = {name: [] for name in MODALITY_ORDER}
    for decision in decisions:
        if decision.state == "identified" and decision.modality in by_slot:
            by_slot[decision.modality].append(decision)
    slots: dict[str, str] = {}
    ambiguous: list[str] = []
    for name, group in by_slot.items():
        if len(group) == 1:
            slots[name] = group[0].series_instance_uid
        elif len(group) > 1:
            ambiguous.append(name)
    for decision in decisions:
        if decision.state == "candidate" and decision.modality in slots:
            ambiguous.append(decision.modality)
            slots.pop(decision.modality, None)
    missing = [name for name in MODALITY_ORDER if name not in slots]
    usable = [item for item in decisions if item.state != "excluded"]
    if not usable:
        return SlotAssignment(
            state="refused",
            slots={},
            decisions=decisions,
            refusal_code=MISSING_REQUIRED_MODALITY,
            reader_intervention_possible=False,
        )
    if not missing and not ambiguous:
        return SlotAssignment(state="identified", slots=slots, decisions=decisions)
    return SlotAssignment(
        state="needs_reader",
        slots=slots,
        decisions=decisions,
        reader_intervention_possible=True,
    )


def _from_overrides(
    decisions: list[ModalityDecision],
    overrides: list[ReaderOverride],
) -> SlotAssignment:
    known = {item.series_instance_uid: item for item in decisions}
    slots: dict[str, str] = {}
    used: set[str] = set()
    for override in overrides:
        if override.modality not in MODALITY_ORDER:
            return SlotAssignment(
                state="refused",
                slots={},
                decisions=decisions,
                refusal_code=INVALID_MODALITY_ASSIGNMENT,
                reader_intervention_possible=True,
            )
        decision = known.get(override.series_instance_uid)
        if decision is None or decision.state == "excluded":
            return SlotAssignment(
                state="refused",
                slots={},
                decisions=decisions,
                refusal_code=INVALID_MODALITY_ASSIGNMENT,
                reader_intervention_possible=True,
            )
        if override.modality in slots or override.series_instance_uid in used:
            return SlotAssignment(
                state="refused",
                slots={},
                decisions=decisions,
                refusal_code=INVALID_MODALITY_ASSIGNMENT,
                reader_intervention_possible=True,
            )
        slots[override.modality] = override.series_instance_uid
        used.add(override.series_instance_uid)
    if set(slots) != set(MODALITY_ORDER):
        return SlotAssignment(
            state="refused",
            slots=slots,
            decisions=decisions,
            refusal_code=MISSING_REQUIRED_MODALITY,
            reader_intervention_possible=True,
        )
    return SlotAssignment(
        state="reader_confirmed",
        slots=slots,
        decisions=decisions,
    )
