"""De-identification profile for documents that leave the application.

This is a profile applied to an export. It does not edit the stored case, the
subject, or any clinical record, and it does not claim the result is anonymous.

Ingest uses a different profile, ``ingest-nifti-v1``, which rewrites NIfTI
header bytes when a study volume is stored. ``packet-v1`` on a packet does
not mean that ingest profile was applied. A case with no ingest record says
so. Neither profile is anonymisation.

Ingest de-identification is a different profile, `ingest-nifti-v1`, applied
when a NIfTI study volume is stored. This module does not edit those volumes.
A packet that names `packet-v1` does not prove `ingest-nifti-v1` ran.

`packet-v1` is the profile the tumor board packet always uses. There is no
switch that selects another profile or turns this one off.

What it removes
    * The free-text subject label. That field is a study identifier a person
      can type a name into, so the packet identifies the subject by its server
      id and does not copy the label.
    * Account display names and email addresses. A person who entered a record
      is shown as a stable reader token derived from the account id.
    * Original filenames and storage paths. They are never copied.
    * Email addresses, telephone numbers, labelled record numbers (MRN,
      accession, date of birth) and long digit strings inside free text that
      the meeting still needs: timepoint labels, treatment notes, the
      diagnosis line, and capture captions.

What it keeps, and why that is not anonymisation
    * Study dates, treatment dates and pathology report dates. The meeting
      uses them for chronology, the RANO post-radiotherapy window and the
      72-hour resection check. Shifting them would change those calculations,
      so they stay, and the packet says they are a residual identifier.
    * Server-generated case, subject, result and capture ids.
    * Clinical words that do not match an identifier pattern. A name written
      into a treatment note without an email, a phone number or a labelled
      record number is not detected. The packet states that limit.
    * The pixels of a stored capture. Image content, including facial
      structure, is not removed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

PROFILE_ID = "packet-v1"
PROFILE_VERSION = "1"
PROFILE_LABEL = f"{PROFILE_ID} version {PROFILE_VERSION}"

# Replacement visible in the document. It is not a clinical word.
REDACTED = "[redacted]"

RESIDUAL_LIMITATIONS: tuple[str, ...] = (
    "Study dates, treatment dates and pathology report dates are retained. "
    "The meeting uses them for chronology, the RANO window and the 72-hour "
    "resection check, and shifting them would change those calculations. "
    "Dates are a residual identifier.",
    "Captured MRI pixels are included as stored. This profile does not alter "
    "image content, and facial structure or other anatomy can remain identifying.",
    "A person's name written into free text without an email address, a "
    "telephone number or a labelled record number is not detected.",
    "This is de-identification, not anonymisation. The packet is not anonymous data.",
)

# Always recorded, whether or not the source field happened to be filled.
# The omitted value itself is not copied into this list.
STANDING_OMISSIONS: tuple[str, ...] = (
    "Subject label omitted. The packet identifies the subject by its server id only.",
    "Account display names and email addresses omitted. Entered-by is a reader "
    "token derived from the account id, not a name.",
    "Original filenames and storage paths omitted.",
    "No device identifier or institution field exists on these records, so none is included.",
)

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_LABELLED_ID = re.compile(
    r"\b(?:mrn|medical record(?: number)?|accession(?: number)?|dob|date of birth|"
    r"ssn|social security)\b\s*[:#]?\s*[A-Za-z0-9\-]+",
    re.IGNORECASE,
)
# A telephone number, not an ISO date. Dates are four digits, a hyphen, two, a hyphen, two.
_PHONE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]\d{3}[\s.\-]\d{4}\b"
)
_LONG_DIGITS = re.compile(r"\b\d{6,}\b")
_PATH = re.compile(r"(?:[A-Za-z]:\\|/(?:[\w.\-]+/){1,})[\w.\-]+")


@dataclass
class Scrub:
    """Free text after the profile, plus what was removed, without the removed value."""

    text: str | None
    omissions: list[str] = field(default_factory=list)


def profile_statement() -> str:
    """The sentence the preview and the packet both show. It cannot be turned off."""
    return (
        f"De-identification profile {PROFILE_LABEL} is applied to this packet and "
        "cannot be turned off. This is de-identification, not anonymisation. "
        "Dates and image content may remain identifying. Do not treat the packet "
        "as anonymous data."
    )


def reader_token(user_id: str | None) -> str:
    """A stable stand-in for the account that entered a record.

    The account's name and email are not inputs to this. An absent account
    stays absent: the token is not invented for a record nobody entered.
    """
    if not user_id or not str(user_id).strip():
        return "not recorded"
    compact = str(user_id).replace("-", "")
    return f"reader-{compact[:8]}"


def scrub_free_text(value: str | None, *, field_name: str) -> Scrub:
    """Remove identifier-shaped tokens from text the meeting still needs.

    Clinical words are left as entered. A blank input stays blank. The
    omission names the field and the kind of token, never the token.
    """
    if value is None:
        return Scrub(text=None)
    text = value.strip()
    if not text:
        return Scrub(text=None)

    omissions: list[str] = []

    def _replace(pattern: re.Pattern[str], kind: str, current: str) -> str:
        if pattern.search(current) is None:
            return current
        omissions.append(f"A {kind} was removed from {field_name}.")
        return pattern.sub(REDACTED, current)

    text = _replace(_PATH, "file path", text)
    text = _replace(_EMAIL, "email address", text)
    text = _replace(_LABELLED_ID, "labelled record number", text)
    text = _replace(_PHONE, "telephone number", text)
    text = _replace(_LONG_DIGITS, "long digit string", text)
    collapsed = " ".join(text.split())
    return Scrub(text=collapsed or None, omissions=omissions)


def cover_disclaimer(
    *,
    entered_by: str,
    entered_on: str,
    criteria_version: str,
) -> str:
    """§7.6 of target.md, with the profile filled in. The profile is not a parameter a caller chooses."""
    return (
        "Prepared for discussion from a research prototype. Not a medical device and not "
        "clinically validated. De-identification profile: "
        f"{PROFILE_LABEL}. This packet combines automated, mask-derived measurements with criteria "
        f"entered by {entered_by} on {entered_on}. Response category is calculated from those "
        f"entered criteria under {criteria_version} — it is not a model prediction. No item in "
        "this packet is a diagnosis."
    )
