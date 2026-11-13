from fastapi import APIRouter, Depends, Response

from app.api.deps import get_activity_service, get_subject_service
from app.auth.authorization import require_permission
from app.auth.dependencies import get_current_user
from app.auth.roles import Permission
from app.schemas.subjects import (
    ClinicalContextInput,
    ClinicalContextView,
    PathologyInput,
    PathologyReconciliationResponse,
    PathologyResponse,
    SubjectCreate,
    SubjectListResponse,
    SubjectRanoResponse,
    SubjectResectionResponse,
    SubjectResponse,
    SubjectTimelineResponse,
    SubjectUpdate,
    TreatmentEventInput,
    TreatmentEventListResponse,
    TreatmentEventResponse,
)
from app.services.activity import ActivityService
from app.services.subject_service import SubjectService

router = APIRouter(
    prefix="/subjects", tags=["subjects"], dependencies=[Depends(get_current_user)]
)


@router.post(
    "",
    response_model=SubjectResponse,
    status_code=201,
    dependencies=[Depends(require_permission(Permission.SUBJECT_WRITE))],
)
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


@router.get(
    "",
    response_model=SubjectListResponse,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def list_subjects(
    service: SubjectService = Depends(get_subject_service),
    activity: ActivityService = Depends(get_activity_service),
) -> SubjectListResponse:
    """The signed-in account's subjects, newest first."""
    body = service.list_subjects()
    activity.record_read(
        "subject.listed",
        entity_type="subject",
        entity_id=activity.owner_id or "subject-list",
    )
    return body


@router.get(
    "/{subject_id}",
    response_model=SubjectResponse,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_subject(
    subject_id: str,
    service: SubjectService = Depends(get_subject_service),
    activity: ActivityService = Depends(get_activity_service),
) -> SubjectResponse:
    subject = service.get_subject(subject_id)
    activity.record_read("subject.viewed", entity_type="subject", entity_id=subject.subject_id)
    return service.to_response(subject)


@router.patch(
    "/{subject_id}",
    response_model=SubjectResponse,
    dependencies=[Depends(require_permission(Permission.SUBJECT_WRITE))],
)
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


@router.delete(
    "/{subject_id}",
    status_code=204,
    dependencies=[Depends(require_permission(Permission.SUBJECT_WRITE))],
)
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


@router.get(
    "/{subject_id}/timeline",
    response_model=SubjectTimelineResponse,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_timeline(
    subject_id: str,
    service: SubjectService = Depends(get_subject_service),
    activity: ActivityService = Depends(get_activity_service),
) -> SubjectTimelineResponse:
    """A subject's studies in time order, with volume change between them.

    Dated studies come first in date order, undated ones after in upload order.
    A change is stated only between two dated studies; every entry without one
    carries the reason why. Volumes are compared, images are not co-registered,
    and no response category is produced.
    """
    body = service.timeline(subject_id)
    activity.record_read("subject.timeline_viewed", entity_type="subject", entity_id=subject_id)
    return body


@router.get(
    "/{subject_id}/rano",
    response_model=SubjectRanoResponse,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_rano_series(
    subject_id: str,
    service: SubjectService = Depends(get_subject_service),
    activity: ActivityService = Depends(get_activity_service),
) -> SubjectRanoResponse:
    """RANO response assessment for the subject's series.

    Computed on every read from the criteria a reader entered, never stored, so a
    corrected threshold cannot leave a stale category behind. Undated studies are
    excluded and listed; studies with no entered assessment are listed too.
    """
    body = service.rano_series(subject_id)
    activity.record_read("rano.series_viewed", entity_type="subject", entity_id=subject_id)
    return body


@router.get(
    "/{subject_id}/treatment",
    response_model=TreatmentEventListResponse,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def list_treatment_events(
    subject_id: str,
    service: SubjectService = Depends(get_subject_service),
    activity: ActivityService = Depends(get_activity_service),
) -> TreatmentEventListResponse:
    """The subject's treatment events, earliest first.

    Also reports every radiotherapy course end the RANO window is taken from, and
    which source supplied them, so a legacy single date is distinguishable from
    real courses.
    """
    body = service.treatment_events(subject_id)
    activity.record_read("treatment.viewed", entity_type="subject", entity_id=subject_id)
    return body


@router.post(
    "/{subject_id}/treatment",
    response_model=TreatmentEventResponse,
    status_code=201,
    dependencies=[Depends(require_permission(Permission.TREATMENT_WRITE))],
)
def add_treatment_event(
    subject_id: str,
    payload: TreatmentEventInput,
    service: SubjectService = Depends(get_subject_service),
) -> TreatmentEventResponse:
    """Record a treatment event.

    A radiotherapy event changes what a response assessment may assert, because
    its end opens the 12-week window in which RANO will not call progression from
    imaging alone.
    """
    return service.treatment_event_response(service.add_treatment_event(subject_id, payload))


@router.put(
    "/treatment/{event_id}",
    response_model=TreatmentEventResponse,
    dependencies=[Depends(require_permission(Permission.TREATMENT_WRITE))],
)
def update_treatment_event(
    event_id: str,
    payload: TreatmentEventInput,
    service: SubjectService = Depends(get_subject_service),
) -> TreatmentEventResponse:
    return service.treatment_event_response(service.update_treatment_event(event_id, payload))


@router.delete(
    "/treatment/{event_id}",
    status_code=204,
    dependencies=[Depends(require_permission(Permission.TREATMENT_WRITE))],
)
def delete_treatment_event(
    event_id: str,
    service: SubjectService = Depends(get_subject_service),
) -> Response:
    """Delete a treatment event. Never touches imaging or an assessment."""
    service.delete_treatment_event(event_id)
    return Response(status_code=204)


@router.get(
    "/{subject_id}/pathology",
    response_model=PathologyReconciliationResponse,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_pathology(
    subject_id: str,
    service: SubjectService = Depends(get_subject_service),
    activity: ActivityService = Depends(get_activity_service),
) -> PathologyReconciliationResponse:
    """The recorded pathology, reconciled against what the models predicted.

    A comparison, never a correction: no model output is altered by anything
    recorded here. The grade compared is the one from the subject's most recent
    dated study with a completed grade, and that study is named in the response.
    """
    body = service.pathology_reconciliation(subject_id)
    activity.record_read("pathology.viewed", entity_type="subject", entity_id=subject_id)
    return body


@router.put(
    "/{subject_id}/pathology",
    response_model=PathologyResponse,
    dependencies=[Depends(require_permission(Permission.CLINICAL_WRITE))],
)
def save_pathology(
    subject_id: str,
    payload: PathologyInput,
    service: SubjectService = Depends(get_subject_service),
) -> PathologyResponse:
    """Record the confirmed pathology and molecular profile.

    Entered, never predicted — no model in this application produces a molecular
    marker. Recording the tumour family makes the grade model's cohort premise
    checkable, and recording IDH status is what WHO CNS 2021 grading of diffuse
    glioma turns on.
    """
    return service.pathology_response(service.upsert_pathology(subject_id, payload))


@router.delete(
    "/{subject_id}/pathology",
    status_code=204,
    dependencies=[Depends(require_permission(Permission.CLINICAL_WRITE))],
)
def delete_pathology(
    subject_id: str,
    service: SubjectService = Depends(get_subject_service),
) -> Response:
    """Remove the recorded pathology. Never touches imaging or a prediction."""
    service.delete_pathology(subject_id)
    return Response(status_code=204)


@router.get(
    "/{subject_id}/clinical-context",
    response_model=ClinicalContextView,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_clinical_context(
    subject_id: str,
    service: SubjectService = Depends(get_subject_service),
    activity: ActivityService = Depends(get_activity_service),
) -> ClinicalContextView:
    """The demographic and clinical context a user recorded for this subject.

    Entered, never predicted. The grade and tumour-type models do not read it.
    When no record has been saved, the response says so and leaves every field
    null. It does not invent an age, a sex, a KPS, symptoms, or a steroid dose.
    """
    body = service.clinical_context_view(subject_id)
    activity.record_read("clinical_context.viewed", entity_type="subject", entity_id=subject_id)
    return body


@router.put(
    "/{subject_id}/clinical-context",
    response_model=ClinicalContextView,
    dependencies=[Depends(require_permission(Permission.CLINICAL_WRITE))],
)
def save_clinical_context(
    subject_id: str,
    payload: ClinicalContextInput,
    service: SubjectService = Depends(get_subject_service),
) -> ClinicalContextView:
    """Record or update demographic and clinical context.

    Does not start inference and does not modify a segmentation, a grade, or a
    tumour type. Keys omitted from the body are left as stored. An explicit
    null clears that field. A missing steroid dose is stored as null, not zero.
    """
    record = service.upsert_clinical_context(subject_id, payload)
    return service.to_clinical_context_view(record)


@router.delete(
    "/{subject_id}/clinical-context",
    status_code=204,
    dependencies=[Depends(require_permission(Permission.CLINICAL_WRITE))],
)
def delete_clinical_context(
    subject_id: str,
    service: SubjectService = Depends(get_subject_service),
) -> Response:
    """Remove the context record. Never touches imaging or a prediction."""
    service.delete_clinical_context(subject_id)
    return Response(status_code=204)


@router.get(
    "/{subject_id}/resection",
    response_model=SubjectResectionResponse,
    dependencies=[Depends(require_permission(Permission.PATIENT_DATA_READ))],
)
def get_resection(
    subject_id: str,
    service: SubjectService = Depends(get_subject_service),
    activity: ActivityService = Depends(get_activity_service),
) -> SubjectResectionResponse:
    """Extent of resection across every recorded surgery.

    Surgeries come from treatment events, volumes from each dated study's
    completed result. No gross-total or subtotal category is assigned; the
    percentage and the residual volume are reported, with the post-operative
    study's timing against the 72-hour window.
    """
    body = service.resection(subject_id)
    activity.record_read("resection.viewed", entity_type="subject", entity_id=subject_id)
    return body
