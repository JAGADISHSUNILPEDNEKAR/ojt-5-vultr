from collections.abc import Generator

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_user
from app.auth.models import User
from app.core.config import Settings, get_settings
from app.db.session import get_session
from app.services.case_service import CaseService
from app.services.job_queue import JobQueue
from app.services.job_service import JobService
from app.services.result_service import ResultService
from app.services.activity import ActivityService
from app.services.correction_service import CorrectionService
from app.services.key_image_store import KeyImageStore
from app.services.measurement_store import MeasurementStore
from app.services.reference_volume import ReferenceVolumeService
from app.services.slice_capture_store import SliceCaptureStore
from app.services.subject_service import SubjectService


# Every data service handed to a route is scoped to the authenticated user.
# Requiring get_current_user here means a route cannot obtain a case, job or
# result service without authentication, CSRF and ownership checks applying.


def get_case_service(
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
) -> Generator[CaseService, None, None]:
    yield CaseService(session, settings, owner_id=user.id)


def get_job_service(
    session: Session = Depends(get_session),
    user: User = Depends(get_current_user),
) -> Generator[JobService, None, None]:
    yield JobService(session, owner_id=user.id)


def get_result_service(
    session: Session = Depends(get_session),
    user: User = Depends(get_current_user),
) -> Generator[ResultService, None, None]:
    yield ResultService(session, owner_id=user.id)


def get_subject_service(
    session: Session = Depends(get_session),
    user: User = Depends(get_current_user),
) -> Generator[SubjectService, None, None]:
    yield SubjectService(session, owner_id=user.id)


def get_activity_service(
    session: Session = Depends(get_session),
    user: User = Depends(get_current_user),
) -> Generator[ActivityService, None, None]:
    yield ActivityService(session, owner_id=user.id, actor_role=user.role)


def get_correction_service(
    session: Session = Depends(get_session),
    user: User = Depends(get_current_user),
) -> Generator[CorrectionService, None, None]:
    yield CorrectionService(session, owner_id=user.id)


def get_measurement_store(
    session: Session = Depends(get_session),
    user: User = Depends(get_current_user),
) -> Generator[MeasurementStore, None, None]:
    yield MeasurementStore(session, owner_id=user.id)


def get_key_image_store(
    session: Session = Depends(get_session),
    user: User = Depends(get_current_user),
) -> Generator[KeyImageStore, None, None]:
    yield KeyImageStore(session, owner_id=user.id)


def get_slice_capture_store(
    session: Session = Depends(get_session),
    user: User = Depends(get_current_user),
) -> Generator[SliceCaptureStore, None, None]:
    yield SliceCaptureStore(session, owner_id=user.id)


def get_job_queue(request: Request) -> JobQueue:
    """Retrieve the process-local job queue from app state."""
    return request.app.state.job_queue


def get_classification_service(request: Request):
    """Retrieve the process-local tumour-type classifier from app state.

    Read-only for routes, exactly like get_inference_service: classification
    runs inside the job, never inline in a request.
    """
    return request.app.state.classification_service


def get_who_grade_service(request: Request):
    """Retrieve the process-local WHO-grade ensemble from app state.

    Read-only for routes, exactly like the other two inference services:
    grading runs inside the job, never inline in a request.
    """
    return request.app.state.who_grade_service


def get_reference_volume_service(
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    user: User = Depends(get_current_user),
) -> Generator[ReferenceVolumeService, None, None]:
    yield ReferenceVolumeService(session, settings, owner_id=user.id)


def get_inference_service(request: Request):
    """Retrieve the process-local inference backend from app state.

    Routes use this only to read provenance (which backend is registered,
    whether a checkpoint actually loaded) — never to run inference inline.
    Inference always goes through the job queue.
    """
    return request.app.state.inference_service
