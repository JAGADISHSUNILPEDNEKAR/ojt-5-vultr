"""Restart recovery for jobs left QUEUED or RUNNING.

A live lease is left alone. A committed result is marked completed and is
not run again. An interrupted job with no result row is requeued once after
its unreferenced output directory is removed. If that directory cannot be
removed, or the job was already requeued once, it is failed with
``JOB_INTERRUPTED`` and an inspectable message. Queued jobs are never failed
merely because the process restarted; their outbox row is republished.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy.orm import Session

from app.auth.roles import JOB_RECOVERY_ACTOR
from app.core.constants import ErrorCode, JobStatus
from app.db.models import CaseRecord, JobOutboxRecord, JobRecord, ResultRecord
from app.services.activity import ActivityService
from app.services.leases import as_utc, utcnow
from app.services.outbox import PENDING, attach_outbox

logger = logging.getLogger(__name__)

_INTERRUPTED_MESSAGE = (
    "This analysis was interrupted and could not be safely resumed. "
    "No result was stored. This is not a clinical result."
)
_EXHAUSTED_MESSAGE = (
    "This analysis was interrupted more than once before a result could be "
    "stored. It was not run again. This is not a clinical result."
)
_CASE_GONE_MESSAGE = (
    "This analysis was interrupted and the case is no longer available. "
    "No result was stored."
)


@dataclass
class RecoveryReport:
    requeued: list[str] = field(default_factory=list)
    completed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    left_running: list[str] = field(default_factory=list)
    republished: list[str] = field(default_factory=list)

    @property
    def changed(self) -> int:
        return len(self.requeued) + len(self.completed) + len(self.failed) + len(self.republished)


def recover_jobs(
    session: Session,
    *,
    upload_root: Path,
    max_attempts: int,
    visibility_timeout_seconds: int,
    now: datetime | None = None,
) -> RecoveryReport:
    """Inspect non-terminal jobs. The caller commits."""
    moment = now or utcnow()
    report = RecoveryReport()
    jobs = (
        session.query(JobRecord)
        .filter(JobRecord.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]))
        .all()
    )
    for job in jobs:
        if job.status == JobStatus.QUEUED.value:
            _recover_queued(
                session,
                job,
                report,
                now=moment,
                visibility=timedelta(seconds=visibility_timeout_seconds),
            )
            continue
        _recover_running(
            session,
            job,
            report,
            upload_root=upload_root,
            max_attempts=max_attempts,
            now=moment,
        )
    if report.changed:
        session.flush()
    return report


def _recover_queued(
    session: Session,
    job: JobRecord,
    report: RecoveryReport,
    *,
    now: datetime,
    visibility: timedelta,
) -> None:
    case = session.get(CaseRecord, job.case_id)
    if case is None:
        _fail(session, job, report, ErrorCode.JOB_INTERRUPTED, _CASE_GONE_MESSAGE, "case_missing")
        return
    outbox = session.query(JobOutboxRecord).filter(JobOutboxRecord.job_id == job.job_id).one_or_none()
    if outbox is None or outbox.status == PENDING:
        if outbox is None:
            attach_outbox(session, job.job_id)
            report.republished.append(job.job_id)
            logger.info("queue_publication_retry", extra={"job_id": job.job_id, "reason": "missing_outbox"})
        return
    published = as_utc(outbox.published_at)
    if published is None or published <= now - visibility:
        outbox.status = PENDING
        outbox.available_at = now
        outbox.published_at = None
        report.republished.append(job.job_id)
        logger.info(
            "queue_publication_retry",
            extra={"job_id": job.job_id, "reason": "visibility_timeout"},
        )


def _recover_running(
    session: Session,
    job: JobRecord,
    report: RecoveryReport,
    *,
    upload_root: Path,
    max_attempts: int,
    now: datetime,
) -> None:
    expiry = as_utc(job.lease_expires_at)
    if expiry is not None and expiry > now and job.worker_id:
        report.left_running.append(job.job_id)
        return
    if job.job_type == "DICOM_PREPROCESS":
        from app.dicom.service import dicom_recovery_decision

        decision = dicom_recovery_decision(session, job)
        if decision == "complete":
            job.status = JobStatus.COMPLETED.value
            job.completed_at = job.completed_at or now
            job.progress = 100
            job.worker_id = None
            job.lease_token = None
            job.lease_expires_at = None
            job.execution_phase = None
            report.completed.append(job.job_id)
            _activity(session, job, "job.recovered", "dicom_decision_stored")
            return
        if decision == "fail":
            _fail(
                session,
                job,
                report,
                ErrorCode.JOB_INTERRUPTED,
                "DICOM preprocessing was interrupted and was not run again. No inference was started.",
                "dicom_preprocess_failed",
            )
            return
    result = session.query(ResultRecord).filter(ResultRecord.job_id == job.job_id).one_or_none()
    if result is not None:
        job.status = JobStatus.COMPLETED.value
        job.completed_at = job.completed_at or now
        job.progress = 100
        job.error_code = None
        job.error_message = None
        job.worker_id = None
        job.lease_token = None
        job.lease_expires_at = None
        job.execution_phase = None
        report.completed.append(job.job_id)
        _activity(session, job, "job.recovered", "completed_from_result")
        logger.info(
            "job_recovered_completed",
            extra={"job_id": job.job_id, "case_id": job.case_id, "reason": "result_already_stored"},
        )
        return
    case = session.get(CaseRecord, job.case_id)
    if case is None:
        _fail(session, job, report, ErrorCode.JOB_INTERRUPTED, _CASE_GONE_MESSAGE, "case_missing")
        return
    if int(job.attempt or 0) >= max_attempts:
        _fail(session, job, report, ErrorCode.JOB_INTERRUPTED, _EXHAUSTED_MESSAGE, "retry_exhausted")
        return
    if not _discard_outputs(upload_root, job.case_id, job.job_id):
        _fail(session, job, report, ErrorCode.JOB_INTERRUPTED, _INTERRUPTED_MESSAGE, "outputs_uncertain")
        return
    job.attempt = int(job.attempt or 0) + 1
    job.status = JobStatus.QUEUED.value
    job.started_at = None
    job.completed_at = None
    job.progress = 0
    job.error_code = None
    job.error_message = None
    job.worker_id = None
    job.lease_token = None
    job.lease_expires_at = None
    job.execution_phase = None
    attach_outbox(session, job.job_id)
    report.requeued.append(job.job_id)
    _activity(session, job, "job.requeued", "interrupted_before_result")
    logger.info(
        "job_requeued",
        extra={
            "job_id": job.job_id,
            "case_id": job.case_id,
            "attempt": job.attempt,
            "reason": "interrupted_before_result",
        },
    )


def _fail(
    session: Session,
    job: JobRecord,
    report: RecoveryReport,
    code: ErrorCode,
    message: str,
    reason: str,
) -> None:
    now = utcnow()
    job.status = JobStatus.FAILED.value
    job.completed_at = now
    if job.started_at is None:
        job.started_at = now
    job.error_code = code.value
    job.error_message = message
    job.worker_id = None
    job.lease_token = None
    job.lease_expires_at = None
    report.failed.append(job.job_id)
    _activity(session, job, "job.recovery_failed", reason)
    logger.warning(
        "job_recovery_failed",
        extra={"job_id": job.job_id, "case_id": job.case_id, "reason": reason, "error": code.value},
    )


def _activity(session: Session, job: JobRecord, action: str, reason: str) -> None:
    ActivityService(session, owner_id=job.user_id, actor_role=JOB_RECOVERY_ACTOR).record(
        action,
        entity_type="case",
        entity_id=job.case_id,
        detail=f"job_id={job.job_id};reason={reason}",
    )


def _discard_outputs(upload_root: Path, case_id: str, job_id: str) -> bool:
    """Remove an output directory that no result row references.

    False means the directory is still there, so a retry could mix two writes.
    """
    try:
        from app.storage.filesystem import CaseStorage

        directory = CaseStorage(upload_root).job_output_dir(case_id, job_id)
    except Exception:
        logger.warning(
            "job_recovery_failed",
            extra={"job_id": job_id, "case_id": case_id, "reason": "output_path"},
        )
        return False
    if not directory.exists():
        return True
    try:
        shutil.rmtree(directory)
    except OSError:
        logger.warning(
            "job_recovery_failed",
            extra={"job_id": job_id, "case_id": case_id, "reason": "output_cleanup"},
        )
        return False
    return True
