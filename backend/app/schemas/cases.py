from datetime import date, datetime

from pydantic import BaseModel, Field

from app.schemas.deidentification import IngestDeidentificationView


class CaseCreateResponse(BaseModel):
    case_id: str
    status: str
    created_at: datetime
    modalities_present: list[str]
    has_ground_truth: bool
    # Short-lived HMAC-signed token for direct file uploads to the backend,
    # bypassing the Vercel proxy's 4.5 MB body limit.
    upload_token: str | None = None
    # Absolute URL of the backend for direct uploads (e.g. the HF Space URL).
    # When null the frontend should use its own origin (same-origin uploads).
    upload_base_url: str | None = None


class ModalityFileInfo(BaseModel):
    modality: str
    # Storage basename (`t1.nii.gz`). Not the name the client sent.
    original_filename: str
    size_bytes: int
    shape: list[int] | None = None
    spacing: list[float] | None = None
    warnings: list[str] = Field(default_factory=list)


class SpatialChecks(BaseModel):
    shape_consistent: bool | None = None
    affine_consistent: bool | None = None
    spacing_consistent: bool | None = None
    notes: list[str] = Field(default_factory=list)


class CaseValidationReport(BaseModel):
    modalities: dict[str, bool]
    spatial: SpatialChecks
    warnings: list[str] = Field(default_factory=list)
    ready_for_prediction: bool
    ready_for_evaluation: bool


class CaseResponse(BaseModel):
    case_id: str
    status: str
    created_at: datetime
    # Longitudinal placement. All nullable: a standalone case is the normal
    # case, and every case uploaded before subjects existed has none.
    subject_id: str | None = None
    subject_label: str | None = None
    study_date: date | None = None
    timepoint_label: str | None = None
    modalities_present: list[str]
    has_ground_truth: bool
    total_bytes: int
    files: list[ModalityFileInfo]
    validation: CaseValidationReport | None = None
    error: str | None = None
    detail: str | None = None
    inference: str = "not_started"
    # Null-equivalent default is "no ingest profile recorded". A response
    # built without this field must not invent a profile.
    ingest_deidentification: IngestDeidentificationView = Field(
        default_factory=IngestDeidentificationView
    )


class CaseSummary(BaseModel):
    """One row of the worklist.

    Deliberately cheaper than `CaseResponse`: no per-file detail and no
    validation report, so listing many cases does not read every case's
    metadata. A row carries enough to decide what to open — status, what was
    uploaded, and where its most recent analysis got to.
    """

    case_id: str
    status: str
    created_at: datetime
    updated_at: datetime
    subject_id: str | None = None
    subject_label: str | None = None
    study_date: date | None = None
    timepoint_label: str | None = None
    modalities_present: list[str]
    has_ground_truth: bool
    total_bytes: int
    job_count: int
    # The most recent job for this case, if any. `latest_result_id` is present
    # only when that job completed, so a client can link straight to a result
    # without a second request per row.
    latest_job_id: str | None = None
    latest_job_status: str | None = None
    latest_job_progress: int | None = None
    latest_result_id: str | None = None
    error_code: str | None = None


class CaseListResponse(BaseModel):
    """A page of the signed-in account's cases, newest first."""

    cases: list[CaseSummary]
    total: int
    limit: int
    offset: int


class PredictAcceptedResponse(BaseModel):
    """Phase 3 predict/evaluate response.

    Returns HTTP 202 Accepted with a real job_id and status QUEUED.
    """

    job_id: str
    case_id: str
    status: str
    inference: str
    message: str
