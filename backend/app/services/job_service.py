from __future__ import annotations

import logging
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy.orm import Session

from app.core.constants import ErrorCode, JobStatus, JobType
from app.core.errors import AppError
from app.db.models import JobRecord
from app.schemas.jobs import JobStatusResponse
from app.services.leases import utcnow

logger = logging.getLogger(__name__)


def _as_aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)

# Valid state transitions. A queued job must never jump directly to COMPLETED.
_VALID_TRANSITIONS: dict[JobStatus, set[JobStatus]] = {
    JobStatus.QUEUED: {JobStatus.RUNNING},
    JobStatus.RUNNING: {JobStatus.COMPLETED, JobStatus.FAILED},
}


class JobService:
    """Job lifecycle management with explicit state transitions."""

    def __init__(self, session: Session, *, owner_id: str | None = None) -> None:
        """`owner_id` scopes lookups to one account's jobs (set for every API
        request). The job-queue worker runs unscoped: it only ever handles
        job ids that an authorized request already created."""
        self.session = session
        self.owner_id = owner_id

    def create_job(
        self,
        case_id: str,
        job_type: JobType,
        *,
        inference_source: str = "mock",
        model_version: str | None = None,
        user_id: str | None = None,
    ) -> JobRecord:
        """Persist a new QUEUED job.

        `inference_source` and `model_version` are recorded from the backend
        that is actually registered in this process, so a job row never claims
        PyTorch inference for a synthetic result or vice versa.
        """
        now = datetime.now(timezone.utc)
        job = JobRecord(
            job_id=str(uuid4()),
            case_id=case_id,
            user_id=user_id if user_id is not None else self.owner_id,
            job_type=job_type.value,
            status=JobStatus.QUEUED.value,
            created_at=now,
            progress=0,
            inference_source=inference_source,
            model_version=model_version,
        )
        self.session.add(job)
        self.session.flush()
        logger.info(
            "job_created",
            extra={
                "job_id": job.job_id,
                "case_id": case_id,
                "job_type": job_type.value,
                "inference_source": inference_source,
            },
        )
        return job

    def get_job(self, job_id: str) -> JobRecord:
        """Look up a job by UUID. Raises JOB_NOT_FOUND on miss."""
        job = self.session.get(JobRecord, job_id)
        if job is None or (self.owner_id is not None and job.user_id != self.owner_id):
            raise AppError(
                ErrorCode.JOB_NOT_FOUND,
                "No job exists for the given identifier.",
                status_code=404,
            )
        return job

    def transition(
        self,
        job_id: str,
        from_status: JobStatus,
        to_status: JobStatus,
        *,
        progress: int | None = None,
    ) -> JobRecord:
        """Explicitly transition a job between valid states."""
        job = self.get_job(job_id)
        current = JobStatus(job.status)

        if current != from_status:
            raise AppError(
                ErrorCode.INVALID_JOB_STATE,
                f"Job is {current.value}, expected {from_status.value}.",
                status_code=409,
            )

        valid_targets = _VALID_TRANSITIONS.get(current, set())
        if to_status not in valid_targets:
            raise AppError(
                ErrorCode.INVALID_JOB_STATE,
                f"Transition {current.value} → {to_status.value} is not allowed.",
                status_code=409,
            )

        now = datetime.now(timezone.utc)
        job.status = to_status.value
        if to_status == JobStatus.RUNNING:
            job.started_at = now
        if to_status in (JobStatus.COMPLETED, JobStatus.FAILED):
            job.completed_at = now
            job.worker_id = None
            job.lease_token = None
            job.lease_expires_at = None
            job.execution_phase = None
        if progress is not None:
            job.progress = progress
        self.session.flush()
        return job

    def complete_job(self, job_id: str) -> JobRecord:
        """Mark a job as COMPLETED with progress 100."""
        job = self.transition(
            job_id, JobStatus.RUNNING, JobStatus.COMPLETED, progress=100
        )
        logger.info(
            "job_completed",
            extra={
                "job_id": job.job_id,
                "case_id": job.case_id,
                "job_type": job.job_type,
                "inference_source": job.inference_source,
            },
        )
        return job

    def fail_job(
        self, job_id: str, error_code: str, error_message: str
    ) -> JobRecord:
        """Mark a job as FAILED with a safe user-facing error message."""
        job = self.get_job(job_id)
        current = JobStatus(job.status)

        # Allow failure from QUEUED or RUNNING
        if current not in (JobStatus.QUEUED, JobStatus.RUNNING):
            raise AppError(
                ErrorCode.INVALID_JOB_STATE,
                f"Cannot fail a job in state {current.value}.",
                status_code=409,
            )

        now = datetime.now(timezone.utc)
        job.status = JobStatus.FAILED.value
        job.completed_at = now
        if current == JobStatus.QUEUED:
            job.started_at = now
        job.error_code = error_code
        job.error_message = error_message
        job.worker_id = None
        job.lease_token = None
        job.lease_expires_at = None
        job.execution_phase = None
        self.session.flush()

        logger.warning(
            "job_failed",
            extra={
                "job_id": job.job_id,
                "case_id": job.case_id,
                "job_type": job.job_type,
                "inference_source": job.inference_source,
                "error": error_code,
            },
        )
        return job

    def update_progress(self, job_id: str, progress: int) -> None:
        """Update the progress percentage of a running job."""
        job = self.get_job(job_id)
        job.progress = min(max(progress, 0), 100)
        self.session.flush()

    def list_jobs(self, *, limit: int = 50) -> list[JobRecord]:
        """Most recent jobs of the scoped owner. Refuses to run unscoped."""
        if self.owner_id is None:
            raise RuntimeError("list_jobs requires an owner scope")
        return (
            self.session.query(JobRecord)
            .filter(JobRecord.user_id == self.owner_id)
            .order_by(JobRecord.created_at.desc())
            .limit(limit)
            .all()
        )

    def claim_for_execution(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_token: str,
        ttl_seconds: int,
    ) -> bool:
        """Move QUEUED to RUNNING for this worker, or confirm we already own it.

        A second delivery for a job this worker does not own returns False
        and does not start inference. The row is locked for the update.
        """
        from datetime import timedelta

        job = (
            self.session.query(JobRecord)
            .filter(JobRecord.job_id == job_id)
            .with_for_update()
            .one_or_none()
        )
        if job is None:
            return False
        now = utcnow()
        if job.status == JobStatus.RUNNING.value:
            return (
                job.worker_id == worker_id
                and job.lease_token == lease_token
                and job.lease_expires_at is not None
                and _as_aware(job.lease_expires_at) > now
            )
        if job.status != JobStatus.QUEUED.value:
            return False
        job.status = JobStatus.RUNNING.value
        job.started_at = now
        job.progress = 10
        job.worker_id = worker_id
        job.lease_token = lease_token
        job.lease_expires_at = now + timedelta(seconds=ttl_seconds)
        job.execution_phase = "claimed"
        self.session.flush()
        logger.info(
            "job_claimed",
            extra={"job_id": job.job_id, "case_id": job.case_id, "worker_id": worker_id},
        )
        return True

    def recover_stale_jobs(self) -> int:
        """Recover interrupted jobs. Does not fail a job that is still leased.

        Returns how many jobs were requeued, completed from an existing
        result, failed, or republished. A QUEUED job with a pending outbox
        row is left QUEUED.
        """
        from pathlib import Path

        from app.core.config import get_settings
        from app.services.job_recovery import recover_jobs

        settings = get_settings()
        report = recover_jobs(
            self.session,
            upload_root=Path(settings.upload_dir),
            max_attempts=settings.max_job_recovery_attempts,
            visibility_timeout_seconds=settings.queue_visibility_timeout_seconds,
        )
        return report.changed

    def to_response(self, job: JobRecord) -> JobStatusResponse:
        """Convert a JobRecord to an API response."""
        result_id: str | None = None
        if job.result is not None:
            result_id = job.result.result_id

        return JobStatusResponse(
            job_id=job.job_id,
            case_id=job.case_id,
            job_type=job.job_type,
            status=job.status,
            progress=job.progress,
            inference_source=job.inference_source,
            model_version=job.model_version,
            result_id=result_id,
            error_code=job.error_code,
            error_message=job.error_message,
            created_at=job.created_at,
            started_at=job.started_at,
            completed_at=job.completed_at,
        )
