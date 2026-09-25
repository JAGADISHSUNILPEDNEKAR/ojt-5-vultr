from fastapi import APIRouter, Depends, UploadFile
from fastapi.responses import FileResponse

from app.api.deps import get_case_service, get_result_service
from app.auth.dependencies import get_current_user
from app.schemas.cases import CaseCreateResponse, CaseResponse
from app.services.case_service import CaseService
from app.services.result_service import ResultService

router = APIRouter(prefix="/cases", tags=["cases"], dependencies=[Depends(get_current_user)])


@router.post("", response_model=CaseCreateResponse, status_code=201)
def create_case(service: CaseService = Depends(get_case_service)) -> CaseCreateResponse:
    case = service.create_case()
    return CaseCreateResponse(
        case_id=case.case_id,
        status=case.status,
        created_at=case.created_at,
        modalities_present=[],
        has_ground_truth=False,
    )


@router.get("/{case_id}", response_model=CaseResponse)
def get_case(case_id: str, service: CaseService = Depends(get_case_service)) -> CaseResponse:
    return service.to_response(service.get_case(case_id))


@router.post("/{case_id}/files/{modality}", response_model=CaseResponse)
async def upload_case_file(
    case_id: str,
    modality: str,
    file: UploadFile,
    service: CaseService = Depends(get_case_service),
) -> CaseResponse:
    case = await service.add_file(case_id, modality, file)
    return service.to_response(case)


@router.post("/{case_id}/complete", response_model=CaseResponse)
def complete_case(case_id: str, service: CaseService = Depends(get_case_service)) -> CaseResponse:
    case = service.complete_case(case_id)
    return service.to_response(case)


@router.get("/{case_id}/artifacts/{artifact}")
def get_case_artifact(
    case_id: str,
    artifact: str,
    service: CaseService = Depends(get_case_service),
    result_service: ResultService = Depends(get_result_service),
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
    return FileResponse(
        path=path,
        media_type=media_type,
        filename=path.name,
        content_disposition_type="inline",
        headers=headers,
    )
