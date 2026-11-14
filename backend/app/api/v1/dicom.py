"""DICOM study upload, review, and optional DICOMweb retrieval."""

from __future__ import annotations

import logging

import httpx
from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import get_job_queue
from app.auth.authorization import require_permission
from app.auth.dependencies import get_current_user
from app.auth.models import User
from app.auth.roles import Permission
from app.core.config import Settings, get_settings
from app.core.constants import ErrorCode, JobType
from app.core.errors import AppError
from app.db.session import get_session
from app.dicom.contract import (
    DISPLAY_CALIBRATION_NOTE,
    PROFILE_ID,
    PROFILE_VERSION,
    DEID_PROFILE_ID,
    DEID_PROFILE_VERSION,
    SUPPORTED_TRANSFER_SYNTAXES,
    MR_IMAGE_STORAGE_UID,
    SRI24_UNAVAILABLE_REASON,
    SKULL_STRIP_UNAVAILABLE_REASON,
)
from app.dicom.dicomweb import DicomwebError, qido_series, qido_studies, wado_series_instances
from app.dicom.service import DicomIngestService, study_payload
from app.services.job_queue import JobQueue

logger = logging.getLogger(__name__)

router = APIRouter(tags=["dicom"], dependencies=[Depends(get_current_user)])


class AssignmentIn(BaseModel):
    series_instance_uid: str = Field(min_length=1, max_length=128)
    modality: str = Field(min_length=2, max_length=16)
    reason: str | None = Field(default=None, max_length=200)


class ConfirmationIn(BaseModel):
    assignments: list[AssignmentIn] = Field(min_length=1, max_length=8)


class RetrieveIn(BaseModel):
    study_instance_uid: str = Field(min_length=1, max_length=128)


def _service(session: Session, settings: Settings, user: User) -> DicomIngestService:
    return DicomIngestService(
        session,
        settings,
        owner_id=user.id,
        actor_role=user.role,
    )


def _enqueue(queue: JobQueue, payload: dict) -> None:
    if payload.get("status") != "queued" and payload.get("status") != "preprocessing":
        return
    job_id = payload.get("job_id")
    if not job_id:
        return
    queue.enqueue(job_id, payload["case_id"], JobType.DICOM_PREPROCESS)


@router.get("/dicom/profile")
def dicom_profile(_user: User = Depends(require_permission(Permission.PATIENT_DATA_READ))) -> dict:
    """Supported transport and the gates this profile will not pretend to pass."""
    return {
        "profile": PROFILE_ID,
        "profile_version": PROFILE_VERSION,
        "deidentification_profile": DEID_PROFILE_ID,
        "deidentification_version": DEID_PROFILE_VERSION,
        "transports": ["upload", "dicomweb"],
        "dicomweb_configured": bool(get_settings().dicomweb_base_url),
        "sop_class_uid": MR_IMAGE_STORAGE_UID,
        "transfer_syntaxes": sorted(SUPPORTED_TRANSFER_SYNTAXES),
        "enhanced_mr": "refused",
        "model_inputs": ["t1", "t1ce", "t2", "flair"],
        "sri24_registration": SRI24_UNAVAILABLE_REASON,
        "skull_stripping": SKULL_STRIP_UNAVAILABLE_REASON,
        "display_calibration_note": DISPLAY_CALIBRATION_NOTE,
        "clinical_validation": False,
    }


@router.post(
    "/dicom/studies",
    dependencies=[Depends(require_permission(Permission.CASE_WRITE))],
)
async def upload_dicom_study(
    files: list[UploadFile] = File(...),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
    queue: JobQueue = Depends(get_job_queue),
) -> JSONResponse:
    payloads: list[tuple[str, bytes]] = []
    total = 0
    limit = settings.max_upload_size_mb * 1024 * 1024
    for upload in files:
        data = await upload.read()
        total += len(data)
        if total > limit:
            raise AppError(
                ErrorCode.CASE_TOO_LARGE,
                "The DICOM upload exceeds the configured size limit.",
                status_code=413,
            )
        payloads.append((upload.filename or "upload.dcm", data))
    study = _service(session, settings, user).accept_uploads(payloads)
    session.commit()
    payload = study_payload(session, study)
    _enqueue(queue, payload)
    code = 202 if payload["status"] in {"queued", "preprocessing"} else 200
    return JSONResponse(status_code=code, content=payload)


@router.get(
    "/dicom/studies/{study_row_id}",
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def read_dicom_study(
    study_row_id: str,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
) -> dict:
    return _service(session, settings, user).get_study(study_row_id)


@router.post(
    "/dicom/studies/{study_row_id}/modality-confirmation",
    dependencies=[Depends(require_permission(Permission.CASE_WRITE))],
)
def confirm_modalities(
    study_row_id: str,
    body: ConfirmationIn,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
    queue: JobQueue = Depends(get_job_queue),
) -> JSONResponse:
    study = _service(session, settings, user).confirm(
        study_row_id,
        [item.model_dump() for item in body.assignments],
        actor=user.id,
    )
    session.commit()
    payload = study_payload(session, study)
    _enqueue(queue, payload)
    return JSONResponse(status_code=202, content=payload)


@router.get(
    "/dicomweb/studies",
    dependencies=[Depends(require_permission(Permission.CASE_WRITE))],
)
def discover_studies(
    settings: Settings = Depends(get_settings),
    _user: User = Depends(get_current_user),
) -> dict:
    if not settings.dicomweb_base_url:
        raise AppError(
            ErrorCode.DICOMWEB_NOT_CONFIGURED,
            "No DICOMweb server is configured. DICOM files can still be uploaded.",
            status_code=409,
        )
    token = (
        settings.dicomweb_bearer_token.get_secret_value()
        if settings.dicomweb_bearer_token
        else None
    )
    try:
        with httpx.Client(timeout=settings.dicomweb_timeout_seconds) as client:
            studies = qido_studies(settings.dicomweb_base_url, token=token, client=client)
    except DicomwebError as exc:
        logger.warning("dicomweb_query_failed", extra={"reason": exc.code})
        raise AppError(
            "retrieval_failed",
            "The configured DICOMweb server did not return a study list.",
            status_code=502,
        ) from exc
    return {
        "transport": "dicomweb",
        "studies": studies,
        "display_calibration_note": DISPLAY_CALIBRATION_NOTE,
    }


@router.post(
    "/dicomweb/retrieve",
    dependencies=[Depends(require_permission(Permission.CASE_WRITE))],
)
def retrieve_study(
    body: RetrieveIn,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
    queue: JobQueue = Depends(get_job_queue),
) -> JSONResponse:
    if not settings.dicomweb_base_url:
        raise AppError(
            ErrorCode.DICOMWEB_NOT_CONFIGURED,
            "No DICOMweb server is configured. DICOM files can still be uploaded.",
            status_code=409,
        )
    token = (
        settings.dicomweb_bearer_token.get_secret_value()
        if settings.dicomweb_bearer_token
        else None
    )
    partial = False
    blobs: list[bytes] = []
    try:
        with httpx.Client(timeout=settings.dicomweb_timeout_seconds) as client:
            series = qido_series(
                settings.dicomweb_base_url,
                body.study_instance_uid,
                token=token,
                client=client,
            )
            for item in series:
                try:
                    blobs.extend(
                        wado_series_instances(
                            settings.dicomweb_base_url,
                            body.study_instance_uid,
                            item["series_instance_uid"],
                            token=token,
                            client=client,
                            expected_count=item.get("instance_count"),
                        )
                    )
                except DicomwebError as exc:
                    if exc.code == "partial_transfer":
                        partial = True
                        break
                    raise
    except DicomwebError as exc:
        logger.warning("dicomweb_retrieve_failed", extra={"reason": exc.code})
        raise AppError(
            "retrieval_failed",
            "The configured DICOMweb server did not return the study.",
            status_code=502,
        ) from exc
    study = _service(session, settings, user).accept_retrieved(blobs, partial=partial)
    session.commit()
    payload = study_payload(session, study)
    _enqueue(queue, payload)
    code = 202 if payload["status"] in {"queued", "preprocessing"} else 200
    return JSONResponse(status_code=code, content=payload)
