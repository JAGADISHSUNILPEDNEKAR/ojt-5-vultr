from fastapi import APIRouter, Depends, Query

from app.api.deps import get_job_service
from app.auth.authorization import require_permission
from app.auth.dependencies import get_current_user
from app.auth.roles import Permission
from app.schemas.jobs import JobStatusResponse
from app.services.job_service import JobService

router = APIRouter(prefix="/jobs", tags=["jobs"], dependencies=[Depends(get_current_user)])


@router.get(
    "",
    response_model=list[JobStatusResponse],
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def list_jobs(
    limit: int = Query(default=20, ge=1, le=100),
    service: JobService = Depends(get_job_service),
) -> list[JobStatusResponse]:
    """The signed-in user's most recent jobs, newest first."""
    return [service.to_response(job) for job in service.list_jobs(limit=limit)]


@router.get(
    "/{job_id}",
    response_model=JobStatusResponse,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_job_status(
    job_id: str,
    service: JobService = Depends(get_job_service),
) -> JobStatusResponse:
    """Get the status of an inference job.

    Returns 200 with job details. Includes result_id when COMPLETED.
    Returns 404 JOB_NOT_FOUND for unknown job IDs.
    """
    job = service.get_job(job_id)
    return service.to_response(job)
