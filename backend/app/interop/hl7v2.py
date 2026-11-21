"""An HL7 v2.5.1 ORU^R01 observation result message.

Encoding notes that matter for a real interface engine:

* Segments are separated by a carriage return, not a newline. An interface that
  receives LF-separated segments usually rejects the message.
* The field separator and encoding characters are declared in MSH-1 and MSH-2
  and every value is escaped against them. A radiology narrative containing a
  ``|`` or ``^`` otherwise silently truncates the field.
* ``OBR-25`` is ``P`` (preliminary) and every ``OBX-11`` is ``P`` as well, for
  the same reason the FHIR report is preliminary: nothing here is signed.
* The §7.16 designation is carried as an ``NTE`` **attached to each OBX**, not a
  single note at the end of the message. Interface engines routinely map OBX
  rows into discrete result fields and drop trailing notes.

This module builds the message only. Sending it is a separate, configured act
(see ``app.services.interop_service``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.interop.designation import SHORT, disclaimer

FIELD = "|"
COMPONENT = "^"
REPEAT = "~"
ESCAPE = "\\"
SUBCOMPONENT = "&"
SEGMENT = "\r"

ENCODING_CHARACTERS = f"{COMPONENT}{REPEAT}{ESCAPE}{SUBCOMPONENT}"

_ESCAPES = (
    (ESCAPE, f"{ESCAPE}E{ESCAPE}"),   # backslash first, or it doubles the rest
    (FIELD, f"{ESCAPE}F{ESCAPE}"),
    (COMPONENT, f"{ESCAPE}S{ESCAPE}"),
    (REPEAT, f"{ESCAPE}R{ESCAPE}"),
    (SUBCOMPONENT, f"{ESCAPE}T{ESCAPE}"),
    ("\r", f"{ESCAPE}X0D{ESCAPE}"),
    ("\n", f"{ESCAPE}X0A{ESCAPE}"),
)


def escape(value: object) -> str:
    text = "" if value is None else str(value)
    for raw, replacement in _ESCAPES:
        text = text.replace(raw, replacement)
    return text


def components(*values: object) -> str:
    r"""Join components with ``^``, escaping each value but not the separator.

    A coded field is ``code^text^system``. Those carets are structure, so they
    must survive; the values between them must not be able to introduce more.
    Escaping the whole assembled string instead turns ``wt-volume^WT volume^L``
    into one literal component with ``\S\`` in the middle, which is what a
    receiving system then shows the clinician.
    """
    return COMPONENT.join(escape(value) for value in values)


@dataclass
class MessageInput:
    case_id: str
    subject_identifier: str
    model_version: str
    checkpoint_id: str
    volumes_ml: dict[str, float] = field(default_factory=dict)
    findings_text: str = ""
    sending_application: str = "BRAINTUMOR-RESEARCH"
    sending_facility: str = "RESEARCH"
    receiving_application: str = ""
    receiving_facility: str = ""
    message_control_id: str = ""
    effective_at: datetime | None = None
    accession_number: str = ""
    author: str = ""
    study_instance_uid: str | None = None


def _timestamp(value: datetime | None) -> str:
    moment = value or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y%m%d%H%M%S")


def _segment(name: str, fields: list[str]) -> str:
    return FIELD.join([name, *fields])


def _indexed(name: str, values: dict[int, str]) -> str:
    """Build a segment by field *number*, padding the gaps.

    Counting commas to reach OBR-25 is how a message ends up with its result
    status in OBR-23. Fields are placed by index here so the segment reads the
    way the standard numbers it.
    """
    if not values:
        return name
    highest = max(values)
    fields = [values.get(index, "") for index in range(1, highest + 1)]
    return FIELD.join([name, *fields])


def build_oru(data: MessageInput) -> str:
    """One ORU^R01 message, CR-separated, fields escaped."""
    stamp = _timestamp(data.effective_at)
    control = escape(data.message_control_id or f"{data.case_id}-{stamp}")
    text = disclaimer(data.model_version, data.checkpoint_id)

    segments: list[str] = []
    # MSH-1 is the field separator itself, so it is not joined like a value.
    segments.append(
        FIELD.join(
            [
                "MSH",
                ENCODING_CHARACTERS,
                escape(data.sending_application),
                escape(data.sending_facility),
                escape(data.receiving_application),
                escape(data.receiving_facility),
                stamp,
                "",
                "ORU^R01^ORU_R01",
                control,
                "P",          # processing ID: this is not production-certified output
                "2.5.1",
            ]
        )
    )
    # No patient name or birth date: the application does not store them, and a
    # fabricated PID-5 would be worse than an absent one.
    segments.append(_indexed("PID", {1: "1", 3: escape(data.subject_identifier)}))
    segments.append(
        _indexed(
            "OBR",
            {
                1: "1",
                2: escape(data.accession_number or data.case_id),
                4: components("24590-2", "MR Brain WO and W contrast IV", "LN"),
                7: stamp,                      # observation date/time
                22: stamp,                     # results report/status change
                25: "P",                       # result status: preliminary
                32: escape(data.author),       # principal result interpreter
            },
        )
    )
    segments.append(_segment("NTE", ["1", "L", escape(f"{SHORT}. {text}")]))

    index = 0
    for key, millilitres in sorted(data.volumes_ml.items()):
        index += 1
        segments.append(
            _indexed(
                "OBX",
                {
                    1: str(index),
                    2: "NM",
                    3: components(f"{key.lower()}-volume", f"{key} volume (segmented)", "L"),
                    4: "1",
                    5: escape(f"{float(millilitres):.2f}"),
                    6: components("mL", "milliliter", "UCUM"),
                    # OBX-7 is left empty on purpose: there is no reference range
                    # for a segmented tumour volume, and an invented one would be
                    # read as a normal range.
                    11: "P",                   # observation result status
                    14: stamp,
                },
            )
        )
        # Attached to this OBX, so an engine that maps OBX rows carries it along.
        segments.append(_segment("NTE", [str(index), "L", escape(text)]))

    if data.findings_text:
        index += 1
        segments.append(
            _indexed(
                "OBX",
                {
                    1: str(index),
                    2: "TX",
                    3: components("findings", "Findings (research prototype)", "L"),
                    4: "1",
                    5: escape(data.findings_text),
                    11: "P",
                    14: stamp,
                },
            )
        )
        segments.append(_segment("NTE", [str(index), "L", escape(text)]))

    return SEGMENT.join(segments) + SEGMENT


def parse_segments(message: str) -> list[list[str]]:
    """Split a message into segments and fields. Used by the tests and the reader."""
    rows: list[list[str]] = []
    for raw in message.replace("\n", "\r").split("\r"):
        if not raw.strip():
            continue
        rows.append(raw.split(FIELD))
    return rows
