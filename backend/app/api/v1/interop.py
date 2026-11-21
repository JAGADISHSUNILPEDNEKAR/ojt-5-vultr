"""Item 22 -- FHIR DiagnosticReport and HL7 ORU endpoints.

Building a payload and transmitting one are different routes with different
permissions, because they are different acts: one produces a local document, the
other writes into a patient's hospital record.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Query, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import get_activity_service, get_result_service
from app.auth.authorization import require_permission
from app.auth.dependencies import get_current_user
from app.auth.models import User
from app.auth.roles import Permission
from app.core.config import Settings, get_settings
from app.core.constants import ErrorCode
from app.core.errors import AppError
from app.db.models import DicomStudyRecord, PathologyRecord
from app.db.session import get_session
from app.interop.designation import SHORT
from app.services.activity import ActivityService
from app.services.interop_service import (
    InteropRefusal,
    apply_fills,
    build_fhir_payload,
    build_hl7_payload,
    receive_molecular,
    transmission_target,
)
from app.services.result_service import ResultService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["interop"], dependencies=[Depends(get_current_user)])


class MolecularIn(BaseModel):
    """An inbound molecular payload, as a lab feed would supply it."""

    subject_id: str = Field(min_length=1, max_length=64)
    values: dict[str, str | int | float | None] = Field(default_factory=dict)
    source: str = Field(default="", max_length=120)
    apply_fills: bool = Field(
        default=False,
        description=(
            "Apply only the fields whose stored value was absent. Conflicts are "
            "never applied by this flag; each needs a person to resolve it."
        ),
    )


def _volumes(response) -> dict[str, float]:
    """Composite region volumes in millilitres, from the result's measurements.

    ``measurements`` is a ``MeasurementsInfo`` object, not a list: the composite
    regions live on ``.composites`` as ``CompositeRegionStats`` with a ``key`` of
    WT, TC or ET, and the non-enhancing measurement (item 11) on
    ``.non_enhancing``. Volumes are recorded in cubic centimetres, and one cubic
    centimetre is one millilitre exactly, so the UCUM ``mL`` value is the same
    number -- no conversion factor is applied or implied.

    A region that is not present is skipped rather than reported as 0 mL, because
    "absent" and "measured as zero" are different statements.
    """
    measurements = getattr(response, "measurements", None)
    if measurements is None:
        return {}
    volumes: dict[str, float] = {}
    for item in getattr(measurements, "composites", None) or []:
        if not getattr(item, "present", False):
            continue
        millilitres = getattr(item, "volume_cm3", None)
        if millilitres is None:
            continue
        volumes[str(item.key)] = float(millilitres)
    non_enhancing = getattr(measurements, "non_enhancing", None)
    if non_enhancing is not None:
        millilitres = getattr(non_enhancing, "volume_cm3", None)
        if millilitres is not None:
            volumes["NE"] = float(millilitres)
    return volumes


def _identity(session: Session, service: ResultService, result_id: str):
    result = service.get_result(result_id)
    response = service.to_response(result)
    study = (
        session.query(DicomStudyRecord)
        .filter(DicomStudyRecord.case_id == result.case_id)
        .one_or_none()
    )
    model_version = ""
    checkpoint_id = ""
    if response.provenance is not None:
        model_version = getattr(response.provenance, "model_version", "") or ""
        checkpoint_id = getattr(response.provenance, "checkpoint_id", "") or ""
    return result, response, study, model_version, checkpoint_id


@router.post(
    "/results/{result_id}/interop/fhir",
    dependencies=[Depends(require_permission(Permission.EXPORT))],
)
def build_fhir(
    result_id: str,
    bundle: bool = Query(default=True, description="Return a transaction Bundle."),
    service: ResultService = Depends(get_result_service),
    session: Session = Depends(get_session),
    activity: ActivityService = Depends(get_activity_service),
    user: User = Depends(get_current_user),
) -> Response:
    """A FHIR R4 DiagnosticReport, status ``preliminary``, designation inside it."""
    result, response, study, model_version, checkpoint_id = _identity(
        session, service, result_id
    )
    payload = build_fhir_payload(
        case_id=result.case_id,
        subject_identifier=result.case_id,
        model_version=model_version,
        checkpoint_id=checkpoint_id,
        volumes_ml=_volumes(response),
        study_instance_uid=study.study_instance_uid if study else None,
        author=user.email,
        author_role=getattr(user, "role", "") or "",
        bundle=bundle,
    )
    activity.record(
        "interop.fhir_report_built",
        entity_type="result",
        entity_id=result_id,
        detail=f"case {result.case_id}; bundle={bundle}; not transmitted",
    )
    return Response(
        content=payload.body,
        media_type=payload.media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{payload.filename}"',
            "X-Content-Type-Options": "nosniff",
            "X-Research-Use-Only": "true",
            "X-Report-Status": "preliminary",
            "X-Transmitted": "false",
        },
    )


@router.post(
    "/results/{result_id}/interop/hl7-oru",
    dependencies=[Depends(require_permission(Permission.EXPORT))],
)
def build_hl7(
    result_id: str,
    service: ResultService = Depends(get_result_service),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    activity: ActivityService = Depends(get_activity_service),
    user: User = Depends(get_current_user),
) -> Response:
    """An HL7 v2.5.1 ORU^R01 message, result status ``P``, notes per OBX."""
    result, response, study, model_version, checkpoint_id = _identity(
        session, service, result_id
    )
    payload = build_hl7_payload(
        case_id=result.case_id,
        subject_identifier=result.case_id,
        model_version=model_version,
        checkpoint_id=checkpoint_id,
        volumes_ml=_volumes(response),
        author=user.email,
        sending_facility=settings.interop_sending_facility,
        receiving_application=settings.interop_receiving_application,
        receiving_facility=settings.interop_receiving_facility,
        study_instance_uid=study.study_instance_uid if study else None,
    )
    activity.record(
        "interop.hl7_oru_built",
        entity_type="result",
        entity_id=result_id,
        detail=f"case {result.case_id}; not transmitted",
    )
    return Response(
        content=payload.body,
        media_type=payload.media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{payload.filename}"',
            "X-Content-Type-Options": "nosniff",
            "X-Research-Use-Only": "true",
            "X-Report-Status": "preliminary",
            "X-Transmitted": "false",
        },
    )


@router.post(
    "/results/{result_id}/interop/transmit",
    dependencies=[Depends(require_permission(Permission.EXPORT))],
)
def transmit(
    result_id: str,
    fmt: str = Query(default="fhir", pattern="^(fhir|hl7v2)$"),
    service: ResultService = Depends(get_result_service),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    activity: ActivityService = Depends(get_activity_service),
) -> dict:
    """Send a payload to a configured record system.

    Refuses when transmission is disabled or no endpoint is configured. There is
    no default destination: guessing one would write a research payload into
    whatever happened to answer.
    """
    result = service.get_result(result_id)
    target = transmission_target(settings, fmt)
    if isinstance(target, InteropRefusal):
        activity.record(
            "interop.transmission_refused",
            entity_type="result",
            entity_id=result_id,
            detail=f"{fmt}; {target.code}",
        )
        raise AppError(
            ErrorCode.INTEROP_TRANSMISSION_REFUSED,
            target.detail,
            status_code=409,
            case_id=result.case_id,
        )
    # Reaching here means an operator configured a destination. Actually posting
    # is deliberately not implemented: this repository has no record system to
    # test against, and an untested write into a patient's chart is the one thing
    # item 22 must not ship. The route exists so the gate is testable and the
    # refusal path is the only path that can run today.
    activity.record(
        "interop.transmission_refused",
        entity_type="result",
        entity_id=result_id,
        detail=f"{fmt}; endpoint configured but no verified transport",
    )
    raise AppError(
        ErrorCode.INTEROP_TRANSMISSION_REFUSED,
        (
            "A destination is configured, but this build has no verified transport "
            "to a record system and will not write into a patient's chart "
            "untested. Download the payload and send it through an interface "
            "engine that has been validated against your system."
        ),
        status_code=501,
        case_id=result.case_id,
    )


@router.post(
    "/interop/molecular",
    dependencies=[Depends(require_permission(Permission.CLINICAL_WRITE))],
)
def receive_molecular_payload(
    body: MolecularIn,
    session: Session = Depends(get_session),
    activity: ActivityService = Depends(get_activity_service),
) -> dict:
    """Reconcile inbound molecular pathology. Never overwrites a human entry."""
    record = (
        session.query(PathologyRecord)
        .filter(PathologyRecord.subject_id == body.subject_id)
        .one_or_none()
    )
    stored = (
        {
            column.name: getattr(record, column.name)
            for column in PathologyRecord.__table__.columns
        }
        if record is not None
        else None
    )
    reconciliation = receive_molecular(
        subject_id=body.subject_id, stored=stored, incoming=dict(body.values)
    )
    activity.record(
        "interop.molecular_received",
        entity_type="subject",
        entity_id=body.subject_id,
        detail=(
            f"source {body.source or 'unspecified'}; "
            f"{len(reconciliation.fills)} fillable; "
            f"{len(reconciliation.of('conflict'))} conflict(s)"
        ),
    )

    payload = reconciliation.payload()
    payload["designation"] = SHORT
    if body.apply_fills and record is not None and reconciliation.fills:
        changed = apply_fills(record, reconciliation)
        if changed:
            session.flush()
            activity.record(
                "interop.molecular_filled",
                entity_type="subject",
                entity_id=body.subject_id,
                changed_fields=changed,
                detail=f"source {body.source or 'unspecified'}; no conflict applied",
            )
        payload["applied"] = changed
        payload["applied_automatically"] = bool(changed)
    else:
        payload["applied"] = []
    return payload
