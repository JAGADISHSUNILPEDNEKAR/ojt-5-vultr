import logging
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, Form, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse

from app.api.deps import (
    get_activity_service,
    get_case_service,
    get_key_image_store,
    get_measurement_store,
    get_reference_volume_service,
    get_result_service,
    get_slice_capture_store,
    get_subject_service,
)
from app.auth.authorization import require_permission
from app.auth.dependencies import get_current_user
from app.auth.models import User
from app.auth.roles import Permission
from app.auth.security import create_upload_token
from app.core.config import Settings, get_settings
from app.schemas.cases import CaseCreateResponse, CaseListResponse, CaseResponse
from app.core.constants import ErrorCode
from app.core.errors import AppError
from app.schemas.reference_volume import ReferenceVolumeView
from app.services.reference_volume import ReferenceVolumeService
from app.services.rano import CRITERIA_VERSION_RANO_2_0
from app.services.rano_lgg import CRITERIA_VERSION_RANO_LGG
from app.schemas.subjects import (
    CaseTimepointUpdate,
    RanoAssessmentInput,
    RanoAssessmentRecordResponse,
)
from app.schemas.tumor_board import TumorBoardPacketRequest, TumorBoardPreview
from app.schemas.key_images import (
    KeyImageInput,
    KeyImageListResponse,
    KeyImageResponse,
)
from app.schemas.measurements import (
    ReaderMeasurementInput,
    ReaderMeasurementListResponse,
    ReaderMeasurementResponse,
)
from app.services.activity import ActivityService
from app.services.case_service import CaseService
from app.services.deidentify import PROFILE_ID
from app.services.result_service import ResultService
from app.services.slice_capture_store import SliceCaptureStore
from app.services.tumor_board_pdf import packet_filename, tumor_board_pdf
from app.services.tumor_board_service import TumorBoardService
from app.services.key_image_store import KeyImageStore
from app.services.measurement_store import MeasurementStore
from app.services.subject_service import SubjectService
from app.services.result_service import ResultService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/cases", tags=["cases"], dependencies=[Depends(get_current_user)])

# Query keys that would select or disable de-identification. They are refused
# on both the preview and the PDF so a client cannot turn the profile off.
_DEIDENTIFY_QUERY_KEYS = frozenset(
    {
        "deidentify",
        "deidentified",
        "anonymize",
        "anonymise",
        "anonymous",
        "profile",
        "deidentification",
        "deidentification_profile",
    }
)


def _reject_deidentification_override(request: Request) -> None:
    present = {key.lower() for key in request.query_params}
    if present & _DEIDENTIFY_QUERY_KEYS:
        raise AppError(
            ErrorCode.PACKET_DEIDENTIFICATION_LOCKED,
            "De-identification is applied to every tumor board packet and cannot "
            "be turned off or replaced.",
            status_code=422,
        )


def _tumor_board_service(
    session_subjects: SubjectService,
    results: ResultService,
    captures: SliceCaptureStore,
) -> TumorBoardService:
    return TumorBoardService(
        session_subjects.session,
        owner_id=session_subjects.owner_id,
        subjects=session_subjects,
        results=results,
        captures=captures,
    )


@router.post(
    "",
    response_model=CaseCreateResponse,
    status_code=201,
    dependencies=[Depends(require_permission(Permission.CASE_WRITE))],
)
def create_case(
    request: Request,
    user: User = Depends(get_current_user),
    service: CaseService = Depends(get_case_service),
    settings: Settings = Depends(get_settings),
) -> CaseCreateResponse:
    case = service.create_case()
    upload_token = create_upload_token(settings, user_id=user.id, case_id=case.case_id)

    # Determine the public direct backend URL for large uploads.
    # 1. Explicitly configured DIRECT_UPLOAD_BASE_URL
    # 2. Hugging Face Spaces standard SPACE_HOST (e.g. jagadish16-ojt-5-backend.hf.space)
    # 3. Host header if not pointing back to a Vercel proxy rewrite
    import os

    upload_base_url: str | None = None
    if settings.direct_upload_base_url:
        upload_base_url = settings.direct_upload_base_url.rstrip("/")
    elif os.environ.get("SPACE_HOST"):
        upload_base_url = f"https://{os.environ['SPACE_HOST']}"
    else:
        host = request.headers.get("host")
        if host and not host.endswith(".vercel.app") and not host.startswith("0.0.0.0"):
            proto = request.headers.get("x-forwarded-proto", "https" if "hf.space" in host else request.url.scheme)
            upload_base_url = f"{proto}://{host}"
        else:
            base = str(request.base_url).rstrip("/")
            if not base.endswith(".vercel.app") and not "0.0.0.0" in base:
                upload_base_url = base

    return CaseCreateResponse(
        case_id=case.case_id,
        status=case.status,
        created_at=case.created_at,
        modalities_present=[],
        has_ground_truth=False,
        upload_token=upload_token,
        upload_base_url=upload_base_url,
    )


@router.get(
    "",
    response_model=CaseListResponse,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def list_cases(
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    service: CaseService = Depends(get_case_service),
    activity: ActivityService = Depends(get_activity_service),
) -> CaseListResponse:
    """The signed-in account's cases, newest first.

    Owner-scoped like every other case route, so this lists one account's work
    and never reveals that another account's case exists.
    """
    cases = service.list_cases(limit=limit, offset=offset)
    activity.record_read(
        "case.listed",
        entity_type="case",
        entity_id=activity.owner_id or "worklist",
        detail=f"limit={limit};offset={offset}",
    )
    return CaseListResponse(
        cases=[service.to_summary(case) for case in cases],
        total=service.count_cases(),
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{case_id}",
    response_model=CaseResponse,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_case(
    case_id: str,
    service: CaseService = Depends(get_case_service),
    activity: ActivityService = Depends(get_activity_service),
) -> CaseResponse:
    case = service.get_case(case_id)
    activity.record_read("case.viewed", entity_type="case", entity_id=case.case_id)
    return service.to_response(case)


@router.patch(
    "/{case_id}",
    response_model=CaseResponse,
    dependencies=[Depends(require_permission(Permission.CASE_WRITE))],
)
def update_case_timepoint(
    case_id: str,
    payload: CaseTimepointUpdate,
    service: CaseService = Depends(get_case_service),
    subjects: SubjectService = Depends(get_subject_service),
) -> CaseResponse:
    """Attach a case to a subject and place it in time.

    Changes only the grouping, the acquisition date and the timepoint label.
    Nothing here touches the uploaded volumes, any result or any prediction, so
    it is safe to correct a date after an analysis has already run.
    """
    case = service.get_case(case_id)
    subjects.assign_case(
        case,
        subject_id=payload.subject_id,
        study_date=payload.study_date,
        timepoint_label=payload.timepoint_label,
        detach=payload.detach,
    )
    return service.to_response(case)


@router.put(
    "/{case_id}/rano",
    response_model=RanoAssessmentRecordResponse,
    dependencies=[Depends(require_permission(Permission.RANO_WRITE))],
)
def save_rano_assessment(
    case_id: str,
    payload: RanoAssessmentInput,
    service: CaseService = Depends(get_case_service),
    subjects: SubjectService = Depends(get_subject_service),
) -> RanoAssessmentRecordResponse:
    """Store the reader's RANO criteria for this study.

    The criteria version in the body chooses the row. RANO 2010, RANO 2.0 and
    RANO-LGG are stored separately, and saving one does not replace the others.
    The category is computed when the series is read and is never stored. The
    model's WHO grade is not read.
    """
    case = service.get_case(case_id)
    if payload.criteria_version == CRITERIA_VERSION_RANO_2_0:
        record = subjects.upsert_rano_2(case, payload)
    elif payload.criteria_version == CRITERIA_VERSION_RANO_LGG:
        record = subjects.upsert_rano_lgg(case, payload)
    else:
        record = subjects.upsert_rano(case, payload)
    return subjects.rano_record_response(record)


@router.get(
    "/{case_id}/rano",
    response_model=RanoAssessmentRecordResponse | None,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_rano_assessment(
    case_id: str,
    service: CaseService = Depends(get_case_service),
    subjects: SubjectService = Depends(get_subject_service),
    activity: ActivityService = Depends(get_activity_service),
    criteria_version: (
        Literal[
            "RANO 2010 (high-grade glioma)",
            "RANO 2.0 (2023)",
            "RANO-LGG (2011)",
        ]
        | None
    ) = Query(default=None),
) -> RanoAssessmentRecordResponse | None:
    """The reader's stored criteria for this study, or null if none were entered.

    With no query, this is the RANO 2010 row, including a historical row whose
    version column is null. RANO 2.0 and RANO-LGG are returned only when that
    version is named. The model's WHO grade does not choose the row.
    """
    case = service.get_case(case_id)
    activity.record_read("rano.viewed", entity_type="case", entity_id=case.case_id)
    if criteria_version == CRITERIA_VERSION_RANO_2_0:
        record = case.rano_2_assessment
    elif criteria_version == CRITERIA_VERSION_RANO_LGG:
        record = case.rano_lgg_assessment
    else:
        record = case.rano_assessment
    return subjects.rano_record_response(record) if record is not None else None


@router.get(
    "/{case_id}/tumor-board-packet",
    response_model=TumorBoardPreview,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def preview_tumor_board_packet(
    case_id: str,
    request: Request,
    service: CaseService = Depends(get_case_service),
    subjects: SubjectService = Depends(get_subject_service),
    results: ResultService = Depends(get_result_service),
    captures: SliceCaptureStore = Depends(get_slice_capture_store),
    activity: ActivityService = Depends(get_activity_service),
) -> TumorBoardPreview:
    """What a tumor board packet for this case would contain.

    De-identification is already applied to the preview. The response does not
    include a subject label, an account name, an email, a filename or a path.
    """
    _reject_deidentification_override(request)
    case = service.get_case(case_id)
    activity.record_read("tumor_board.viewed", entity_type="case", entity_id=case.case_id)
    board = _tumor_board_service(subjects, results, captures)
    packet = board.build(
        case,
        capture_ids=None,
        generated_at=datetime.now(timezone.utc),
    )
    return board.preview(packet)


@router.post(
    "/{case_id}/tumor-board-packet.pdf",
    dependencies=[Depends(require_permission(Permission.EXPORT))],
)
def export_tumor_board_packet(
    case_id: str,
    request: Request,
    body: TumorBoardPacketRequest,
    service: CaseService = Depends(get_case_service),
    subjects: SubjectService = Depends(get_subject_service),
    results: ResultService = Depends(get_result_service),
    captures: SliceCaptureStore = Depends(get_slice_capture_store),
    activity: ActivityService = Depends(get_activity_service),
) -> Response:
    """Assemble a tumor board packet and return it as a PDF.

    The case is resolved for the signed-in account. Captures, measurements,
    criteria and clinical records are read from stored rows. Provenance is
    taken from those rows, not from the request. De-identification profile
    packet-v1 is applied and cannot be turned off. Source records are not modified.
    """
    _reject_deidentification_override(request)
    case = service.get_case(case_id)
    board = _tumor_board_service(subjects, results, captures)
    generated_at = datetime.now(timezone.utc)
    try:
        packet = board.build(
            case,
            capture_ids=body.capture_ids,
            generated_at=generated_at,
        )
        pdf_bytes = tumor_board_pdf(packet)
    except AppError:
        raise
    except Exception:
        logger.exception("tumor_board_pdf_failed", extra={"case_id": case_id})
        raise AppError(
            ErrorCode.PACKET_PDF_FAILED,
            "The tumor board packet could not be assembled.",
            status_code=500,
            case_id=case_id,
        ) from None
    result_ids = ",".join(item.result_id for item in packet.provenance)
    activity.record(
        "export.tumor_board_packet",
        entity_type="case",
        entity_id=case_id,
        changed_fields=["deidentification_profile"],
        detail=(
            f"profile {PROFILE_ID}; {len(packet.captures)} capture(s); results {result_ids}"
        )[:256],
    )
    filename = packet_filename(case_id)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
            "X-Deidentification-Profile": PROFILE_ID,
            "X-Case-Id": case_id,
        },
    )


@router.delete(
    "/{case_id}",
    status_code=204,
    dependencies=[Depends(require_permission(Permission.CASE_DELETE))],
)
def delete_case(
    case_id: str,
    service: CaseService = Depends(get_case_service),
) -> Response:
    """Delete a case, its jobs, its results and every file on disk.

    Irreversible. Owner-scoped, so another account's case is a 404 exactly as
    it is on read. A case whose analysis is still QUEUED or RUNNING is refused
    with 409 rather than deleted from under the worker.
    """
    service.delete_case(case_id)
    return Response(status_code=204)


@router.post(
    "/{case_id}/files/{modality}",
    response_model=CaseResponse,
    dependencies=[Depends(require_permission(Permission.CASE_WRITE))],
)
async def upload_case_file(
    case_id: str,
    modality: str,
    file: UploadFile,
    service: CaseService = Depends(get_case_service),
) -> CaseResponse:
    case = await service.add_file(case_id, modality, file)
    return service.to_response(case)


@router.post(
    "/{case_id}/complete",
    response_model=CaseResponse,
    dependencies=[Depends(require_permission(Permission.CASE_WRITE))],
)
def complete_case(case_id: str, service: CaseService = Depends(get_case_service)) -> CaseResponse:
    case = service.complete_case(case_id)
    return service.to_response(case)


@router.get(
    "/{case_id}/artifacts/{artifact}",
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_case_artifact(
    case_id: str,
    artifact: str,
    service: CaseService = Depends(get_case_service),
    result_service: ResultService = Depends(get_result_service),
    activity: ActivityService = Depends(get_activity_service),
) -> FileResponse:
    """Stream an allowlisted NIfTI artifact. Does not expose storage paths.

    `segmentation` is kept for API compatibility and resolves to the case's
    most recent result (named in the `X-Result-Id` header). Clients that view
    a specific result must use GET /results/{result_id}/artifacts/segmentation.
    """
    headers = {"X-Content-Type-Options": "nosniff"}
    if artifact == "segmentation":
        service.get_case(case_id)
        latest = result_service.latest_result_for_case(case_id)
        if latest is not None:
            path = result_service.get_segmentation_file(latest.result_id)
            headers["X-Result-Id"] = latest.result_id
        else:
            path = service.get_artifact_file(case_id, artifact)
    else:
        path = service.get_artifact_file(case_id, artifact)
    media_type = "application/gzip" if path.name.endswith(".gz") else "application/octet-stream"
    activity.record_read(
        "case.volume_viewed",
        entity_type="case",
        entity_id=case_id,
        detail=artifact,
    )
    return FileResponse(
        path=path,
        media_type=media_type,
        filename=path.name,
        content_disposition_type="inline",
        headers=headers,
    )


@router.get(
    "/{case_id}/measurements",
    response_model=ReaderMeasurementListResponse,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def list_measurements(
    case_id: str,
    service: CaseService = Depends(get_case_service),
    store: MeasurementStore = Depends(get_measurement_store),
    activity: ActivityService = Depends(get_activity_service),
) -> ReaderMeasurementListResponse:
    """The reader measurements stored on this case, newest first."""
    case = service.get_case(case_id)
    activity.record_read("measurement.viewed", entity_type="case", entity_id=case.case_id)
    return store.list_for_case(case)


@router.post(
    "/{case_id}/measurements",
    response_model=ReaderMeasurementResponse,
    status_code=201,
    dependencies=[Depends(require_permission(Permission.SEGMENTATION_WRITE))],
)
def add_measurement(
    case_id: str,
    payload: ReaderMeasurementInput,
    service: CaseService = Depends(get_case_service),
    store: MeasurementStore = Depends(get_measurement_store),
    activity: ActivityService = Depends(get_activity_service),
) -> ReaderMeasurementResponse:
    """Store a measurement a reader made on this case's MRI.

    Attached to the case rather than to a result, because the imaging is what was
    measured and it is immutable once the case is READY — so the measurement
    survives a re-run of the analysis.
    """
    case = service.get_case(case_id)
    record = store.add(case, payload)
    activity.record(
        "measurement.added",
        entity_type="case",
        entity_id=case_id,
        detail=f"{payload.tool} on {payload.modality} {payload.plane}",
    )
    return store.to_response(record)


@router.delete(
    "/measurements/{measurement_id}",
    status_code=204,
    dependencies=[Depends(require_permission(Permission.SEGMENTATION_WRITE))],
)
def delete_measurement(
    measurement_id: str,
    store: MeasurementStore = Depends(get_measurement_store),
    activity: ActivityService = Depends(get_activity_service),
) -> Response:
    """Remove one reader measurement."""
    case_id = store.delete(measurement_id)
    activity.record("measurement.deleted", entity_type="case", entity_id=case_id)
    return Response(status_code=204)


@router.get(
    "/{case_id}/key-images",
    response_model=KeyImageListResponse,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def list_key_images(
    case_id: str,
    service: CaseService = Depends(get_case_service),
    store: KeyImageStore = Depends(get_key_image_store),
    activity: ActivityService = Depends(get_activity_service),
) -> KeyImageListResponse:
    """The key images marked on this case, newest first."""
    case = service.get_case(case_id)
    activity.record_read("key_image.viewed", entity_type="case", entity_id=case.case_id)
    return store.list_for_case(case)


@router.post(
    "/{case_id}/key-images",
    response_model=KeyImageResponse,
    status_code=201,
    dependencies=[Depends(require_permission(Permission.SEGMENTATION_WRITE))],
)
def add_key_image(
    case_id: str,
    payload: KeyImageInput,
    service: CaseService = Depends(get_case_service),
    store: KeyImageStore = Depends(get_key_image_store),
    activity: ActivityService = Depends(get_activity_service),
) -> KeyImageResponse:
    """Mark a view of this case as worth coming back to.

    Stored as a reference — sequence, plane, slice and the display window — and
    re-rendered from the study's own volume, so it cannot disagree with the
    imaging it points at.
    """
    case = service.get_case(case_id)
    record = store.add(case, payload)
    activity.record(
        "key_image.added",
        entity_type="case",
        entity_id=case_id,
        detail=f"{payload.modality} {payload.plane} slice {payload.slice_index}",
    )
    return store.to_response(record)


@router.get(
    "/{case_id}/reference-volume",
    response_model=ReferenceVolumeView,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_reference_volume(
    case_id: str,
    service: ReferenceVolumeService = Depends(get_reference_volume_service),
    activity: ActivityService = Depends(get_activity_service),
) -> ReferenceVolumeView:
    """The study's optional reference volume, or `present: false` when it has none.

    Owner-scoped. The body carries the §7.11 disclaimer and no filesystem path.
    """
    view = service.get_view(case_id)
    activity.record_read("reference_volume.viewed", entity_type="case", entity_id=case_id)
    return view


@router.post(
    "/{case_id}/reference-volume",
    response_model=ReferenceVolumeView,
    dependencies=[Depends(require_permission(Permission.REFERENCE_WRITE))],
)
async def upload_reference_volume(
    case_id: str,
    file: UploadFile,
    reference_type: str = Form(...),
    service: ReferenceVolumeService = Depends(get_reference_volume_service),
) -> ReferenceVolumeView:
    """Store or replace the study's optional reference volume.

    Does not change the four modality files, does not start inference, and does
    not resample. A volume whose geometry does not match the study is stored
    and marked incompatible so the viewer can withhold it.
    """
    return await service.store(case_id, file, reference_type)


@router.get(
    "/{case_id}/reference-volume/file",
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_reference_volume_file(
    case_id: str,
    service: ReferenceVolumeService = Depends(get_reference_volume_service),
    activity: ActivityService = Depends(get_activity_service),
) -> FileResponse:
    """Stream the stored reference NIfTI. The path is not the original filename."""
    path, row = service.file_path(case_id)
    activity.record_read(
        "reference_volume.file_viewed",
        entity_type="case",
        entity_id=case_id,
        detail=row.reference_type,
    )
    media_type = "application/gzip" if path.name.endswith(".gz") else "application/octet-stream"
    extension = ".nii.gz" if path.name.endswith(".nii.gz") else ".nii"
    download_name = f"reference-{row.reference_type}{extension}"
    return FileResponse(
        path=path,
        media_type=media_type,
        filename=download_name,
        content_disposition_type="inline",
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.delete(
    "/{case_id}/reference-volume",
    status_code=204,
    dependencies=[Depends(require_permission(Permission.REFERENCE_WRITE))],
)
def delete_reference_volume(
    case_id: str,
    service: ReferenceVolumeService = Depends(get_reference_volume_service),
) -> Response:
    """Remove the reference volume only. Primary MRI and results stay."""
    service.delete(case_id)
    return Response(status_code=204)


@router.delete(
    "/key-images/{key_image_id}",
    status_code=204,
    dependencies=[Depends(require_permission(Permission.SEGMENTATION_WRITE))],
)
def delete_key_image(
    key_image_id: str,
    store: KeyImageStore = Depends(get_key_image_store),
    activity: ActivityService = Depends(get_activity_service),
) -> Response:
    """Remove one key image. The imaging it referred to is untouched."""
    case_id = store.delete(key_image_id)
    activity.record("key_image.deleted", entity_type="case", entity_id=case_id)
    return Response(status_code=204)
