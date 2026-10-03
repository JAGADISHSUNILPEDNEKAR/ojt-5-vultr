from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, Response

from app.api.deps import get_activity_service, get_result_service
from app.auth.dependencies import get_current_user
from app.schemas.results import ResultResponse
from app.services.export_service import FILENAME_TEMPLATE, measurements_csv
from app.services.activity import ActivityService
from app.services.result_service import ResultService

router = APIRouter(prefix="/results", tags=["results"], dependencies=[Depends(get_current_user)])


@router.get("/{result_id}", response_model=ResultResponse)
def get_result(
    result_id: str,
    service: ResultService = Depends(get_result_service),
) -> ResultResponse:
    """Get the result of a completed inference job.

    Returns measurements, evaluation, and provenance data.
    Does not expose raw filesystem paths.
    Returns 404 RESULT_NOT_FOUND for unknown result IDs.
    """
    result = service.get_result(result_id)
    return service.to_response(result)


@router.get("/{result_id}/measurements", response_model=dict)
def get_measurements(
    result_id: str,
    service: ResultService = Depends(get_result_service),
) -> dict:
    """Get the measurements of a completed inference job."""
    result = service.get_result(result_id)
    response = service.to_response(result)
    return response.measurements.model_dump(mode="json")


@router.get("/{result_id}/report", response_model=dict)
def get_report(
    result_id: str,
    service: ResultService = Depends(get_result_service),
) -> dict:
    """Get the structured report data for a completed inference job."""
    result = service.get_result(result_id)
    response = service.to_response(result)
    
    from app.schemas.results import ReportResponse
    report = ReportResponse(
        result_id=response.result_id,
        case_id=response.case_id,
        job_id=response.job_id,
        status=response.status,
        measurements=response.measurements,
        evaluation=response.evaluation,
        classification=response.classification,
        who_grade=response.who_grade,
        input_similarity=response.input_similarity,
        provenance=response.provenance,
        created_at=response.created_at,
    )
    return report.model_dump(mode="json")


@router.get("/{result_id}/classification", response_model=dict)
def get_classification(
    result_id: str,
    service: ResultService = Depends(get_result_service),
) -> dict:
    """The tumour-type classification for a completed job.

    Always 200 for a result that exists, even when no classification was
    produced: the body's `status` field carries that fact. A 404 here would
    be indistinguishable from an unknown result id, and a client polling for
    classification would have no way to tell "no classifier on this server"
    from "wrong URL".
    """
    result = service.get_result(result_id)
    return service.to_response(result).classification.model_dump(mode="json")


@router.get("/{result_id}/who-grade", response_model=dict)
def get_who_grade(
    result_id: str,
    service: ResultService = Depends(get_result_service),
) -> dict:
    """The WHO CNS grade group for a completed job.

    Always 200 for a result that exists, even when no grade was produced: the
    body's `status` field carries that fact. A 404 here would be
    indistinguishable from an unknown result id, and a client polling for the
    grade would have no way to tell "no grade model on this server" from
    "wrong URL".
    """
    result = service.get_result(result_id)
    return service.to_response(result).who_grade.model_dump(mode="json")


@router.get("/{result_id}/measurements.csv")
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


@router.get("/{result_id}/artifacts/segmentation")
def get_result_segmentation(
    result_id: str,
    download: bool = Query(
        default=False,
        description="Serve as an attachment instead of inline. The viewer streams "
        "this file inline; a download button asks for the attachment form.",
    ),
    service: ResultService = Depends(get_result_service),
    activity: ActivityService = Depends(get_activity_service),
) -> FileResponse:
    """Stream the segmentation produced by exactly this result's job.

    The file lives in the job's own directory and is checked against the
    SHA-256 recorded when the job ran; the viewer uses this endpoint so it can
    never display a different job's segmentation.
    """
    path = service.get_segmentation_file(result_id)
    if download:
        # Only the attachment form is an export; the viewer streams this file
        # inline on every slice change and would otherwise flood the feed.
        activity.record(
            "export.segmentation", entity_type="result", entity_id=result_id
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
