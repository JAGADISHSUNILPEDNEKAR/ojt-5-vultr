import logging
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Query, UploadFile
from fastapi.responses import FileResponse, Response

from app.api.deps import (
    get_activity_service,
    get_correction_service,
    get_result_service,
    get_slice_capture_store,
)
from app.auth.authorization import assert_permission, require_permission
from app.auth.dependencies import get_current_user
from app.auth.models import User
from app.auth.roles import Permission
from app.core.constants import ErrorCode
from app.core.errors import AppError
from app.db.models import ResultRecord, SliceCaptureRecord
from app.schemas.results import ProvenanceInfo, ReportPdfRequest, ReportResponse, ResultResponse
from app.schemas.slice_captures import SliceCaptureView
from app.services.export_service import (
    FILENAME_TEMPLATE,
    ReportCapture,
    measurements_csv,
    report_pdf,
    report_pdf_filename,
)
from app.services.activity import ActivityService
from app.services.correction_service import CorrectionService
from app.services.result_service import ResultService
from app.services.slice_capture_store import MAX_CAPTURE_BYTES, SliceCaptureStore, read_png_facts

logger = logging.getLogger(__name__)


class SliceCaptureSubmission(SliceCaptureView):
    """The multipart body of a capture upload: the image and its stated view.

    One model rather than a file plus loose form fields, so FastAPI's own
    validation is what enforces the rule that a PNG never arrives without its
    full view reference — a missing field is a 422 naming the field, and no
    file is read.
    """

    file: UploadFile


router = APIRouter(prefix="/results", tags=["results"], dependencies=[Depends(get_current_user)])


@router.get(
    "/{result_id}",
    response_model=ResultResponse,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_result(
    result_id: str,
    service: ResultService = Depends(get_result_service),
    activity: ActivityService = Depends(get_activity_service),
) -> ResultResponse:
    """Get the result of a completed inference job.

    Returns measurements, evaluation, and provenance data.
    Does not expose raw filesystem paths.
    Returns 404 RESULT_NOT_FOUND for unknown result IDs.
    """
    result = service.get_result(result_id)
    activity.record_read("result.viewed", entity_type="result", entity_id=result.result_id)
    return service.to_response(result)


@router.get(
    "/{result_id}/measurements",
    response_model=dict,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_measurements(
    result_id: str,
    service: ResultService = Depends(get_result_service),
    activity: ActivityService = Depends(get_activity_service),
) -> dict:
    """Get the measurements of a completed inference job."""
    result = service.get_result(result_id)
    activity.record_read(
        "result.measurements_viewed", entity_type="result", entity_id=result.result_id
    )
    response = service.to_response(result)
    return response.measurements.model_dump(mode="json")


def _report_for(service: ResultService, result: ResultRecord) -> ReportResponse:
    """The report payload, shared by the JSON report and the PDF.

    Same fields the report page already reads. Nothing is added and nothing
    is recomputed on the way into the document.
    """
    response = service.to_response(result)
    return ReportResponse(
        result_id=response.result_id,
        case_id=response.case_id,
        job_id=response.job_id,
        status=response.status,
        measurements=response.measurements,
        evaluation=response.evaluation,
        classification=response.classification,
        who_grade=response.who_grade,
        input_similarity=response.input_similarity,
        slot_plausibility=response.slot_plausibility,
        provenance=response.provenance,
        created_at=response.created_at,
    )


@router.get(
    "/{result_id}/report",
    response_model=dict,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_report(
    result_id: str,
    service: ResultService = Depends(get_result_service),
    activity: ActivityService = Depends(get_activity_service),
) -> dict:
    """Get the structured report data for a completed inference job."""
    result = service.get_result(result_id)
    activity.record_read("report.viewed", entity_type="result", entity_id=result.result_id)
    return _report_for(service, result).model_dump(mode="json")


@router.post(
    "/{result_id}/report.pdf",
    dependencies=[Depends(require_permission(Permission.EXPORT))],
)
def export_report_pdf(
    result_id: str,
    body: ReportPdfRequest,
    service: ResultService = Depends(get_result_service),
    captures: SliceCaptureStore = Depends(get_slice_capture_store),
    activity: ActivityService = Depends(get_activity_service),
) -> Response:
    """Assemble a PDF of this result and return it.

    The browser rendered the slices. This route checks that every capture
    belongs to this result and to the caller, re-reads the stored PNG, and
    asks the composer to place those bytes next to the result's own numbers.
    Provenance, the model version and the checkpoint come from the result,
    not from the request body.
    """
    result = service.get_result(result_id)
    response = service.to_response(result)
    if response.provenance is None or response.created_at is None:
        raise AppError(
            ErrorCode.REPORT_PROVENANCE_UNAVAILABLE,
            "This result has no provenance record, so a report is not assembled "
            "with a verdict or a timestamp filled in.",
            status_code=409,
            case_id=result.case_id,
        )
    report = _report_for(service, result)
    attached = [
        _capture_for_report(result, capture_id, response.provenance, captures)
        for capture_id in body.capture_ids
    ]
    generated_at = datetime.now(timezone.utc)
    try:
        pdf_bytes = report_pdf(report, attached, generated_at=generated_at)
    except AppError:
        raise
    except Exception:
        # The client sees a fixed sentence. The traceback stays in the log.
        logger.exception("report_pdf_failed", extra={"result_id": result_id})
        raise AppError(
            ErrorCode.REPORT_PDF_FAILED,
            "The report PDF could not be assembled.",
            status_code=500,
            case_id=result.case_id,
        ) from None
    activity.record(
        "export.report_pdf",
        entity_type="result",
        entity_id=result_id,
        detail=(
            f"case {report.case_id}; {len(attached)} capture(s); "
            f"{report.provenance.status}"
        ),
    )
    filename = report_pdf_filename(result_id)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
            "X-Result-Id": result_id,
            "X-Provenance-Verdict": report.provenance.status,
        },
    )


def _capture_for_report(
    result: ResultRecord,
    capture_id: str,
    provenance: ProvenanceInfo,
    captures: SliceCaptureStore,
) -> ReportCapture:
    """Load one capture for this result, or refuse it.

    `get` is owner-scoped and result-scoped: another account's capture and a
    capture from a different result are both 404. The bytes are checked
    against the hash taken when they were stored, then against the PNG
    header, before they are eligible for a page.
    """
    record = captures.get(result, capture_id)
    _assert_capture_current(record, provenance, case_id=result.case_id)
    png = captures.file_for(record).read_bytes()
    if len(png) > MAX_CAPTURE_BYTES:
        raise AppError(
            ErrorCode.CAPTURE_TOO_LARGE,
            f"A capture may not exceed {MAX_CAPTURE_BYTES // (1024 * 1024)} MB.",
            status_code=413,
            case_id=result.case_id,
        )
    read_png_facts(png)
    view = captures.to_response(record)
    return ReportCapture(
        modality=view.modality,
        plane=view.plane,
        slice_index=view.slice_index,
        window_p_low=view.window_p_low,
        window_p_high=view.window_p_high,
        brightness=view.brightness,
        contrast=view.contrast,
        overlay_visible=view.overlay_visible,
        overlay_opacity=view.overlay_opacity,
        view_mode=view.view_mode,
        regions_visible=tuple(view.regions_visible),
        caption=view.caption,
        provenance_verdict=view.provenance_verdict,
        model_version=view.model_version,
        checkpoint_id=view.checkpoint_id,
        png=png,
    )


def _assert_capture_current(
    record: SliceCaptureRecord,
    provenance: ProvenanceInfo,
    *,
    case_id: str,
) -> None:
    """The image's stamp must still be this result's provenance.

    A client cannot supply a different verdict to paper over a stale capture.
    """
    if (
        record.provenance_verdict != provenance.status
        or (record.model_version or None) != (provenance.model_version or None)
        or (record.checkpoint_id or None) != (provenance.checkpoint_id or None)
    ):
        raise AppError(
            ErrorCode.CAPTURE_VIEW_STALE,
            "A capture in this report was taken under a provenance verdict or "
            "model identity that is not this result's. Reload the result and "
            "capture the view again. The report is not stamped with a verdict "
            "the images were not taken under.",
            status_code=409,
            case_id=case_id,
        )
    if not record.modality or not record.plane:
        raise AppError(
            ErrorCode.INVALID_CAPTURE,
            "This capture is missing its view reference, so it cannot be placed in a report.",
            status_code=422,
            case_id=case_id,
        )


@router.get(
    "/{result_id}/classification",
    response_model=dict,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_classification(
    result_id: str,
    service: ResultService = Depends(get_result_service),
    activity: ActivityService = Depends(get_activity_service),
) -> dict:
    """The tumour-type classification for a completed job.

    Always 200 for a result that exists, even when no classification was
    produced: the body's `status` field carries that fact. A 404 here would
    be indistinguishable from an unknown result id, and a client polling for
    classification would have no way to tell "no classifier on this server"
    from "wrong URL".
    """
    result = service.get_result(result_id)
    activity.record_read(
        "result.classification_viewed", entity_type="result", entity_id=result.result_id
    )
    return service.to_response(result).classification.model_dump(mode="json")


@router.get(
    "/{result_id}/who-grade",
    response_model=dict,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_who_grade(
    result_id: str,
    service: ResultService = Depends(get_result_service),
    activity: ActivityService = Depends(get_activity_service),
) -> dict:
    """The WHO CNS grade group for a completed job.

    Always 200 for a result that exists, even when no grade was produced: the
    body's `status` field carries that fact. A 404 here would be
    indistinguishable from an unknown result id, and a client polling for the
    grade would have no way to tell "no grade model on this server" from
    "wrong URL".
    """
    result = service.get_result(result_id)
    activity.record_read("result.who_grade_viewed", entity_type="result", entity_id=result.result_id)
    return service.to_response(result).who_grade.model_dump(mode="json")


@router.get(
    "/{result_id}/measurements.csv",
    dependencies=[Depends(require_permission(Permission.EXPORT))],
)
def export_measurements_csv(
    result_id: str,
    service: ResultService = Depends(get_result_service),
    activity: ActivityService = Depends(get_activity_service),
) -> Response:
    """Download this result's regions, extents and metrics as CSV.

    One row per region, with the case, result and model identifiers on every
    row so rows from several cases concatenate into one self-describing sheet.
    It serialises the result rather than recomputing anything, so an export
    cannot disagree with what the result page shows.
    """
    response = service.to_response(service.get_result(result_id))
    body = measurements_csv(response)
    filename = FILENAME_TEMPLATE.format(result_id=result_id)
    # An export is the moment data leaves this application, which makes it the
    # event most worth having a record of.
    activity.record(
        "export.measurements_csv",
        entity_type="result",
        entity_id=result_id,
        detail=f"case {response.case_id}",
    )
    return Response(
        content=body,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get(
    "/{result_id}/artifacts/segmentation",
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_result_segmentation(
    result_id: str,
    download: bool = Query(
        default=False,
        description="Serve as an attachment instead of inline. The viewer streams "
        "this file inline; a download button asks for the attachment form.",
    ),
    service: ResultService = Depends(get_result_service),
    activity: ActivityService = Depends(get_activity_service),
    user: User = Depends(get_current_user),
) -> FileResponse:
    """Stream the segmentation produced by exactly this result's job.

    The file lives in the job's own directory and is checked against the
    SHA-256 recorded when the job ran; the viewer uses this endpoint so it can
    never display a different job's segmentation.
    """
    path = service.get_segmentation_file(result_id)
    if download:
        assert_permission(user, Permission.EXPORT)
        activity.record(
            "export.segmentation", entity_type="result", entity_id=result_id
        )
    else:
        # One access event per viewing window. Slice changes do not append.
        activity.record_read(
            "segmentation.viewed", entity_type="result", entity_id=result_id
        )
    return FileResponse(
        path=path,
        media_type="application/gzip" if path.name.endswith(".gz") else "application/octet-stream",
        # A downloaded file is named after the result it came from, so two
        # downloads from different jobs cannot land on disk as the same name.
        filename=f"segmentation_{result_id}.nii.gz" if download else path.name,
        content_disposition_type="attachment" if download else "inline",
        headers={"X-Content-Type-Options": "nosniff", "X-Result-Id": result_id},
    )


@router.put(
    "/{result_id}/correction",
    response_model=dict,
    dependencies=[Depends(require_permission(Permission.SEGMENTATION_WRITE))],
)
async def upload_correction(
    result_id: str,
    file: UploadFile,
    note: str | None = Query(default=None, max_length=256),
    service: ResultService = Depends(get_result_service),
    corrections: CorrectionService = Depends(get_correction_service),
    activity: ActivityService = Depends(get_activity_service),
) -> dict:
    """Store a reader's corrected segmentation for this result.

    The model's own mask is kept unchanged beside it. The correction must be on
    exactly the same grid — same shape and affine — because this application
    resamples nothing; a mismatch is refused rather than reconciled.

    Volumes are recomputed from the corrected mask and reported beside the
    originals. The WHO grade and the tumour type are **not** recomputed: they
    came from the model's mask, and running them on a corrected one would be a
    different inference that has not been performed.
    """
    result = service.get_result(result_id)
    record = await service.store_correction(
        result=result, upload=file, note=note, corrections=corrections
    )
    activity.record(
        "result.corrected",
        entity_type="result",
        entity_id=result_id,
        detail=(
            f"+{record.voxels_added} / -{record.voxels_removed} / "
            f"~{record.voxels_relabelled} voxels"
        ),
    )
    return service.correction_info(record).model_dump(mode="json")


@router.delete(
    "/{result_id}/correction",
    status_code=204,
    dependencies=[Depends(require_permission(Permission.SEGMENTATION_WRITE))],
)
def delete_correction(
    result_id: str,
    service: ResultService = Depends(get_result_service),
    activity: ActivityService = Depends(get_activity_service),
) -> Response:
    """Remove a correction. The model's own segmentation is untouched by this."""
    result = service.get_result(result_id)
    service.delete_correction(result)
    activity.record("result.correction_removed", entity_type="result", entity_id=result_id)
    return Response(status_code=204)


@router.get(
    "/{result_id}/artifacts/segmentation-corrected",
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_corrected_segmentation(
    result_id: str,
    download: bool = Query(default=False),
    service: ResultService = Depends(get_result_service),
    activity: ActivityService = Depends(get_activity_service),
    user: User = Depends(get_current_user),
) -> FileResponse:
    """Stream the reader-corrected segmentation, when one exists."""
    path = service.get_correction_file(result_id)
    if download:
        assert_permission(user, Permission.EXPORT)
        activity.record(
            "export.segmentation_corrected", entity_type="result", entity_id=result_id
        )
    else:
        activity.record_read(
            "segmentation.corrected_viewed", entity_type="result", entity_id=result_id
        )
    return FileResponse(
        path=path,
        media_type="application/gzip",
        filename=(
            f"segmentation_corrected_{result_id}.nii.gz" if download else path.name
        ),
        content_disposition_type="attachment" if download else "inline",
        headers={"X-Content-Type-Options": "nosniff", "X-Result-Id": result_id},
    )


# ── Captured slice images ────────────────────────────────────────────────────
#
# The browser is the renderer (§3.3 of target.md): the client draws the slice
# on a 2D canvas, so `toBlob()` yields exactly what the reader saw and the
# server never re-implements the affine-derived orientation, the percentile
# normalisation or the overlay compositing. This endpoint stores what it is
# given, stamps provenance onto it, and serves it back.


@router.post(
    "/{result_id}/captures",
    response_model=dict,
    status_code=201,
    dependencies=[Depends(require_permission(Permission.SEGMENTATION_WRITE))],
)
async def create_slice_capture(
    result_id: str,
    submission: Annotated[SliceCaptureSubmission, Form()],
    service: ResultService = Depends(get_result_service),
    captures: SliceCaptureStore = Depends(get_slice_capture_store),
    activity: ActivityService = Depends(get_activity_service),
) -> dict:
    """Store a PNG of one rendered slice, beside the view reference it came from.

    The view reference is **mandatory and complete**: sequence, plane, slice
    index, the percentile window, brightness, contrast and the overlay state.
    A submission missing any of it is refused before the image is read.

    The provenance verdict, model version, checkpoint and the SHA-256 of the
    mask that was drawn are stamped from this result's own metadata, so a
    stored image cannot be separated from whether its segmentation was
    verified. The client declares the verdict it had on screen and a
    disagreement is refused as stale rather than reconciled.
    """
    result = service.get_result(result_id)
    png = await submission.file.read(MAX_CAPTURE_BYTES + 1)
    if len(png) > MAX_CAPTURE_BYTES:
        raise AppError(
            ErrorCode.CAPTURE_TOO_LARGE,
            f"A capture may not exceed {MAX_CAPTURE_BYTES // (1024 * 1024)} MB.",
            status_code=413,
            case_id=result.case_id,
        )
    record = captures.add(
        result=result,
        view=SliceCaptureView.model_validate(
            submission.model_dump(exclude={"file"})
        ),
        # The single authority on what this result's provenance is; the route
        # does not assemble a verdict of its own.
        provenance=service.to_response(result).provenance,
        png=png,
    )
    activity.record(
        "capture.created",
        entity_type="result",
        entity_id=result_id,
        detail=(
            f"{record.modality} {record.plane} slice {record.slice_index} "
            f"at {record.window_p_low:g}-{record.window_p_high:g}% "
            f"({record.provenance_verdict})"
        ),
    )
    return captures.to_response(record).model_dump(mode="json")


@router.get(
    "/{result_id}/captures",
    response_model=dict,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def list_slice_captures(
    result_id: str,
    service: ResultService = Depends(get_result_service),
    captures: SliceCaptureStore = Depends(get_slice_capture_store),
    activity: ActivityService = Depends(get_activity_service),
) -> dict:
    """This result's captures, newest first, with what a capture is.

    Both notes are returned even when there are none: the client renders them
    from here rather than from its own copy, so the two cannot drift.
    """
    result = service.get_result(result_id)
    activity.record_read("capture.listed", entity_type="result", entity_id=result.result_id)
    return captures.list_for_result(result).model_dump(mode="json")


@router.get(
    "/{result_id}/captures/{capture_id}",
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_slice_capture_image(
    result_id: str,
    capture_id: str,
    download: bool = Query(
        default=False,
        description="Serve as an attachment instead of inline. The captures "
        "panel shows this image inline; a download button asks for the "
        "attachment form.",
    ),
    service: ResultService = Depends(get_result_service),
    captures: SliceCaptureStore = Depends(get_slice_capture_store),
    activity: ActivityService = Depends(get_activity_service),
    user: User = Depends(get_current_user),
) -> FileResponse:
    """Serve one stored capture, checked against the hash taken when it was stored."""
    result = service.get_result(result_id)
    record = captures.get(result, capture_id)
    path = captures.file_for(record)
    if download:
        assert_permission(user, Permission.EXPORT)
        activity.record("export.capture", entity_type="result", entity_id=result_id)
    else:
        activity.record_read(
            "capture.viewed",
            entity_type="result",
            entity_id=result_id,
            detail=capture_id,
        )
    return FileResponse(
        path=path,
        media_type="image/png",
        # Named by the result and the view, so two captures from different
        # results cannot land on disk as the same name.
        filename=(
            f"capture_{result_id}_{record.modality}_{record.plane}_"
            f"{record.slice_index}.png"
        ),
        content_disposition_type="attachment" if download else "inline",
        headers={
            "X-Content-Type-Options": "nosniff",
            "X-Result-Id": result_id,
            # The verdict travels with the bytes, so a client that renders the
            # image without reading the list response still has it.
            "X-Provenance-Verdict": record.provenance_verdict,
        },
    )


@router.delete(
    "/{result_id}/captures/{capture_id}",
    status_code=204,
    dependencies=[Depends(require_permission(Permission.SEGMENTATION_WRITE))],
)
def delete_slice_capture(
    result_id: str,
    capture_id: str,
    service: ResultService = Depends(get_result_service),
    captures: SliceCaptureStore = Depends(get_slice_capture_store),
    activity: ActivityService = Depends(get_activity_service),
) -> Response:
    """Remove a capture and its file. The result and its segmentation are untouched."""
    result = service.get_result(result_id)
    captures.delete(result, capture_id)
    activity.record("capture.deleted", entity_type="result", entity_id=result_id)
    return Response(status_code=204)
