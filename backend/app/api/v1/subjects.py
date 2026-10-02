from fastapi import APIRouter, Depends, Response

from app.api.deps import get_subject_service
from app.auth.dependencies import get_current_user
from app.schemas.subjects import (
    SubjectCreate,
    SubjectRanoResponse,
    SubjectListResponse,
    SubjectResponse,
    SubjectTimelineResponse,
    SubjectUpdate,
)
from app.services.subject_service import SubjectService

router = APIRouter(
    prefix="/subjects", tags=["subjects"], dependencies=[Depends(get_current_user)]
)


@router.post("", response_model=SubjectResponse, status_code=201)
def create_subject(
    payload: SubjectCreate,
    service: SubjectService = Depends(get_subject_service),
) -> SubjectResponse:
    """Create a subject so several studies can be compared over time.

    The label is a pseudonymous study identifier. This application has no PHI
    handling — no de-identification, no audit log, no roles — so it must not be
    given a patient name or a medical record number.
    """
    return service.to_response(service.create_subject(payload.label))


@router.get("", response_model=SubjectListResponse)
def list_subjects(
    service: SubjectService = Depends(get_subject_service),
) -> SubjectListResponse:
    """The signed-in account's subjects, newest first."""
    return service.list_subjects()


@router.get("/{subject_id}", response_model=SubjectResponse)
def get_subject(
    subject_id: str,
    service: SubjectService = Depends(get_subject_service),
) -> SubjectResponse:
    return service.to_response(service.get_subject(subject_id))


@router.patch("/{subject_id}", response_model=SubjectResponse)
def update_subject(
    subject_id: str,
    payload: SubjectUpdate,
    service: SubjectService = Depends(get_subject_service),
) -> SubjectResponse:
    """Rename a subject, or record when its radiotherapy course ended.

    The radiotherapy end date opens the 12-week window in which RANO will not
    call progression from imaging alone, so it changes what a response assessment
    is allowed to assert.
    """
    return service.to_response(
        service.update_subject(
            subject_id,
            label=payload.label,
            radiotherapy_end_date=payload.radiotherapy_end_date,
            clear_radiotherapy_end_date=payload.clear_radiotherapy_end_date,
        )
    )


@router.delete("/{subject_id}", status_code=204)
def delete_subject(
    subject_id: str,
    service: SubjectService = Depends(get_subject_service),
) -> Response:
    """Delete a subject grouping. Never deletes imaging.

    Refused with 409 while studies are still attached: silently detaching
    several cases is not what "delete this group" should be read to mean.
    """
    service.delete_subject(subject_id)
    return Response(status_code=204)


@router.get("/{subject_id}/timeline", response_model=SubjectTimelineResponse)
def get_timeline(
    subject_id: str,
    service: SubjectService = Depends(get_subject_service),
) -> SubjectTimelineResponse:
    """A subject's studies in time order, with volume change between them.

    Dated studies come first in date order, undated ones after in upload order.
    A change is stated only between two dated studies; every entry without one
    carries the reason why. Volumes are compared, images are not co-registered,
    and no response category is produced.
    """
    return service.timeline(subject_id)


@router.get("/{subject_id}/rano", response_model=SubjectRanoResponse)
def get_rano_series(
    subject_id: str,
    service: SubjectService = Depends(get_subject_service),
) -> SubjectRanoResponse:
    """RANO response assessment for the subject's series.

    Computed on every read from the criteria a reader entered, never stored, so a
    corrected threshold cannot leave a stale category behind. Undated studies are
    excluded and listed; studies with no entered assessment are listed too.
    """
    return service.rano_series(subject_id)
