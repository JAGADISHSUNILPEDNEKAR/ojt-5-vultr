"""Item 21 -- DICOM-SEG and RTSTRUCT download endpoints.

Both routes either return a conformant object or refuse with a reason code and
HTTP 409. There is no third behaviour: an object that cannot reference its source
series is not a lesser export, it is a wrong one.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from app.auth.authorization import require_permission
from app.auth.dependencies import get_current_user
from app.auth.models import User
from app.auth.roles import Permission
from app.core.errors import AppError
from app.core.constants import ErrorCode
from app.db.models import DicomPreprocessingRunRecord, DicomStudyRecord
from app.db.session import get_session
from app.services.activity import ActivityService
from app.api.deps import get_activity_service, get_result_service
from app.services.result_service import ResultService
from app.dicom.export_eligibility import DETAIL, NOT_A_DICOM_CASE
from app.services.structure_export import (
    ORIGIN_MODEL,
    ORIGIN_READER,
    RTSTRUCT,
    SEG,
    ExportResult,
    build_exports,
    export_payload,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/results",
    tags=["structure-export"],
    dependencies=[Depends(get_current_user)],
)


def _latest_run(session: Session, case_id: str) -> DicomPreprocessingRunRecord | None:
    """The newest preprocessing run for this case, whatever its status.

    A refused run can still carry usable export geometry: the grid is recorded
    when the series are assembled, before the contract gates. The eligibility
    gate decides what is usable, not this lookup.
    """
    study = (
        session.query(DicomStudyRecord)
        .filter(DicomStudyRecord.case_id == case_id)
        .one_or_none()
    )
    if study is None:
        return None
    return (
        session.query(DicomPreprocessingRunRecord)
        .filter(DicomPreprocessingRunRecord.study_row_id == study.study_row_id)
        .order_by(
            DicomPreprocessingRunRecord.attempt.desc(),
            DicomPreprocessingRunRecord.created_at.desc(),
        )
        .first()
    )


def _export(
    *,
    object_type: str,
    result_id: str,
    origin: str,
    modality: str,
    series_instance_uid: str | None,
    service: ResultService,
    session: Session,
    activity: ActivityService,
    user: User,
) -> Response:
    result = service.get_result(result_id)
    response = service.to_response(result)

    if origin == ORIGIN_READER:
        mask_path = service.get_correction_file(result_id)
    else:
        mask_path = service.get_segmentation_file(result_id)

    run = _latest_run(session, result.case_id)
    if run is None:
        activity.record(
            "export.structure_refused",
            entity_type="result",
            entity_id=result_id,
            detail=f"{object_type}; {NOT_A_DICOM_CASE}",
        )
        raise AppError(
            ErrorCode.STRUCTURE_EXPORT_REFUSED,
            DETAIL[NOT_A_DICOM_CASE],
            status_code=409,
            case_id=result.case_id,
        )

    provenance = run.provenance_json
    model_version = ""
    checkpoint_id = ""
    if response.provenance is not None:
        model_version = getattr(response.provenance, "model_version", "") or ""
        checkpoint_id = getattr(response.provenance, "checkpoint_id", "") or ""

    outcome = build_exports(
        mask_path=mask_path,
        provenance=provenance,
        run_id=run.run_id,
        object_type=object_type,
        origin=origin,
        model_version=model_version,
        checkpoint_id=checkpoint_id,
        case_id=result.case_id,
        modality=modality,
        series_instance_uid=series_instance_uid,
        interpreter=user.email if origin == ORIGIN_READER else "",
    )

    if not isinstance(outcome, ExportResult):
        activity.record(
            "export.structure_refused",
            entity_type="result",
            entity_id=result_id,
            detail=f"{object_type}; {outcome.code}",
        )
        raise AppError(
            ErrorCode.STRUCTURE_EXPORT_REFUSED,
            outcome.detail,
            status_code=409,
            case_id=result.case_id,
        )

    action = "export.dicom_seg" if object_type == SEG else "export.dicom_rtstruct"
    activity.record(
        action,
        entity_type="result",
        entity_id=result_id,
        detail=(
            f"case {result.case_id}; {origin}; series "
            f"{outcome.series_instance_uid_source}; "
            f"{'/'.join(outcome.structures)}"
        ),
    )
    summary = export_payload(outcome)
    return Response(
        content=outcome.content,
        media_type="application/dicom",
        headers={
            "Content-Disposition": f'attachment; filename="{outcome.filename}"',
            "X-Content-Type-Options": "nosniff",
            "X-Result-Id": result_id,
            "X-Structure-Origin": origin,
            "X-Research-Use-Only": "true",
            "X-Source-Series-Instance-UID": outcome.series_instance_uid_source or "",
            "X-Structures": ",".join(outcome.structures),
            "X-Preprocessing-Run-Id": summary["preprocessing_run_id"],
        },
    )


@router.post(
    "/{result_id}/export/dicom-seg",
    dependencies=[Depends(require_permission(Permission.EXPORT))],
)
def export_dicom_seg(
    result_id: str,
    origin: str = Query(default=ORIGIN_MODEL, pattern="^(model|reader)$"),
    modality: str = Query(default="t1ce", max_length=16),
    series_instance_uid: str | None = Query(default=None, max_length=128),
    service: ResultService = Depends(get_result_service),
    session: Session = Depends(get_session),
    activity: ActivityService = Depends(get_activity_service),
    user: User = Depends(get_current_user),
) -> Response:
    """A DICOM Segmentation on the source series' grid, or a refusal."""
    return _export(
        object_type=SEG,
        result_id=result_id,
        origin=origin,
        modality=modality,
        series_instance_uid=series_instance_uid,
        service=service,
        session=session,
        activity=activity,
        user=user,
    )


@router.post(
    "/{result_id}/export/rtstruct",
    dependencies=[Depends(require_permission(Permission.EXPORT))],
)
def export_rtstruct(
    result_id: str,
    origin: str = Query(default=ORIGIN_MODEL, pattern="^(model|reader)$"),
    modality: str = Query(default="t1ce", max_length=16),
    series_instance_uid: str | None = Query(default=None, max_length=128),
    service: ResultService = Depends(get_result_service),
    session: Session = Depends(get_session),
    activity: ActivityService = Depends(get_activity_service),
    user: User = Depends(get_current_user),
) -> Response:
    """An RT Structure Set tracing the mask's voxel boundaries, or a refusal."""
    return _export(
        object_type=RTSTRUCT,
        result_id=result_id,
        origin=origin,
        modality=modality,
        series_instance_uid=series_instance_uid,
        service=service,
        session=session,
        activity=activity,
        user=user,
    )


@router.get(
    "/{result_id}/export/structure-eligibility",
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def structure_eligibility(
    result_id: str,
    modality: str = Query(default="t1ce", max_length=16),
    service: ResultService = Depends(get_result_service),
    session: Session = Depends(get_session),
    activity: ActivityService = Depends(get_activity_service),
) -> dict:
    """Whether a conformant object could be built, without building one.

    The viewer calls this to decide whether to offer the buttons at all, so a
    reader is told why an export is unavailable before they try it.

    This names one case and reports its source series, so it is a read event like
    any other per-case GET, coalesced because the viewer may poll it.
    """
    from app.dicom.export_eligibility import Refusal, plan_export

    result = service.get_result(result_id)
    activity.record_read(
        "structure_export.eligibility_viewed",
        entity_type="result",
        entity_id=result_id,
    )
    run = _latest_run(session, result.case_id)
    if run is None:
        return {
            "eligible": False,
            "reason_code": "not_a_dicom_case",
            "detail": (
                "This case has no DICOM ingest record, so there are no source SOP "
                "Instance UIDs to reference."
            ),
        }
    plan = plan_export(
        provenance=run.provenance_json, run_id=run.run_id, modality=modality
    )
    if isinstance(plan, Refusal):
        return {"eligible": False, "reason_code": plan.code, "detail": plan.detail}
    return {
        "eligible": True,
        "modality": plan.modality,
        "source_series_instance_uid": plan.grid.series_instance_uid,
        "frame_of_reference_uid": plan.grid.frame_of_reference_uid,
        "slices": plan.grid.shape[2],
        "preprocessing_run_id": plan.run_id,
        "profile": plan.profile,
    }
