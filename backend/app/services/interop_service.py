"""Item 22 -- build a FHIR or HL7 payload for a case, and record the act.

Three separations this service keeps, each of them deliberate:

**Building is not sending.** A payload is a local document and anyone who may
export may build one. Transmission writes into a patient's hospital record, so it
is a distinct act, off by default, refused without a configured endpoint, and
recorded as its own audit row. ``target.md`` item 22 requires item 16 for exactly
this reason: "writing to an EHR is an attributable act".

**Inbound is never an overwrite.** ``reconcile_molecular`` returns a proposal.
This service applies only the fields it classified as ``fill`` -- those where the
stored value was absent -- and never a conflict. A conflict needs a person,
because the stored value may be the one a pathologist typed from a signed report.

**Status is never "final".** Both payloads are preliminary. Nothing in this
application has been signed by a reader, and ``final`` is the flag that tells a
clinician a result stands on its own.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

from app.interop.designation import SHORT, disclaimer
from app.interop.fhir import ReportInput, build_bundle, build_diagnostic_report
from app.interop.hl7v2 import MessageInput, build_oru
from app.interop.inbound_molecular import Reconciliation, reconcile_molecular

TRANSMIT_DISABLED = "interop_transmission_not_enabled"
TRANSMIT_NO_ENDPOINT = "interop_endpoint_not_configured"
UNKNOWN_SUBJECT = "subject_not_found"

REFUSAL_DETAIL = {
    TRANSMIT_DISABLED: (
        "Transmission to a record system is disabled. Building the payload is "
        "always available; sending it writes into a patient's chart, so it is an "
        "explicit deployment decision, not a default."
    ),
    TRANSMIT_NO_ENDPOINT: (
        "No destination is configured for that format. There is no default "
        "endpoint, because a guessed destination is a patient-safety problem."
    ),
    UNKNOWN_SUBJECT: "That subject is not in this application.",
}


@dataclass(frozen=True)
class InteropRefusal:
    code: str
    detail: str

    @property
    def is_refusal(self) -> bool:
        return True


@dataclass(frozen=True)
class Payload:
    fmt: str
    body: str
    media_type: str
    filename: str
    designation: str

    @property
    def is_refusal(self) -> bool:
        return False


def build_fhir_payload(
    *,
    case_id: str,
    subject_identifier: str,
    model_version: str,
    checkpoint_id: str,
    volumes_ml: dict[str, float],
    findings_text: str = "",
    study_instance_uid: str | None = None,
    series_instance_uids: tuple[str, ...] = (),
    author: str = "",
    author_role: str = "",
    bundle: bool = True,
    effective_at: datetime | None = None,
) -> Payload:
    data = ReportInput(
        case_id=case_id,
        subject_identifier=subject_identifier,
        model_version=model_version,
        checkpoint_id=checkpoint_id,
        volumes_ml=volumes_ml,
        findings_text=findings_text,
        study_instance_uid=study_instance_uid,
        series_instance_uids=series_instance_uids,
        author=author,
        author_role=author_role,
        effective_at=effective_at,
    )
    document = build_bundle(data) if bundle else build_diagnostic_report(data)
    return Payload(
        fmt="fhir",
        body=json.dumps(document, indent=2, sort_keys=False),
        media_type="application/fhir+json",
        filename=f"{case_id}_diagnostic_report.json",
        designation=disclaimer(model_version, checkpoint_id),
    )


def build_hl7_payload(
    *,
    case_id: str,
    subject_identifier: str,
    model_version: str,
    checkpoint_id: str,
    volumes_ml: dict[str, float],
    findings_text: str = "",
    accession_number: str = "",
    author: str = "",
    sending_facility: str = "RESEARCH",
    receiving_application: str = "",
    receiving_facility: str = "",
    study_instance_uid: str | None = None,
    effective_at: datetime | None = None,
) -> Payload:
    message = build_oru(
        MessageInput(
            case_id=case_id,
            subject_identifier=subject_identifier,
            model_version=model_version,
            checkpoint_id=checkpoint_id,
            volumes_ml=volumes_ml,
            findings_text=findings_text,
            accession_number=accession_number,
            author=author,
            sending_facility=sending_facility,
            receiving_application=receiving_application,
            receiving_facility=receiving_facility,
            study_instance_uid=study_instance_uid,
            effective_at=effective_at,
        )
    )
    return Payload(
        fmt="hl7v2",
        body=message,
        media_type="text/plain; charset=utf-8",
        filename=f"{case_id}_oru_r01.hl7",
        designation=disclaimer(model_version, checkpoint_id),
    )


def transmission_target(settings, fmt: str) -> str | InteropRefusal:
    """The configured destination, or a refusal. Never a default."""
    if not getattr(settings, "interop_transmit_enabled", False):
        return InteropRefusal(TRANSMIT_DISABLED, REFUSAL_DETAIL[TRANSMIT_DISABLED])
    endpoint = (
        getattr(settings, "interop_fhir_base_url", None)
        if fmt == "fhir"
        else getattr(settings, "interop_hl7_endpoint", None)
    )
    if not endpoint or not str(endpoint).strip():
        return InteropRefusal(TRANSMIT_NO_ENDPOINT, REFUSAL_DETAIL[TRANSMIT_NO_ENDPOINT])
    return str(endpoint).strip()


def receive_molecular(
    *, subject_id: str, stored: dict | None, incoming: dict
) -> Reconciliation:
    return reconcile_molecular(subject_id=subject_id, stored=stored, incoming=incoming)


def apply_fills(record, reconciliation: Reconciliation) -> list[str]:
    """Write only the ``fill`` fields onto ``record``. Returns what changed.

    A conflict is never applied here, whatever the caller asks for. That is the
    whole point of the bucket.
    """
    changed: list[str] = []
    for name, value in reconciliation.fills.items():
        if not hasattr(record, name):
            continue
        if getattr(record, name) == value:
            continue
        setattr(record, name, value)
        changed.append(name)
    return sorted(changed)


def payload_summary(payload: Payload) -> dict:
    return {
        "format": payload.fmt,
        "filename": payload.filename,
        "media_type": payload.media_type,
        "bytes": len(payload.body.encode("utf-8")),
        "status": "preliminary",
        "designation": payload.designation,
        "designation_short": SHORT,
        "transmitted": False,
    }
