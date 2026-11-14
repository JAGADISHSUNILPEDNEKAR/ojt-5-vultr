"""In-process retention sweep. Reuses `CaseService.delete_case`.

There is no approved retention period in this repository, so the sweep does no
destructive work until an operator sets both `RETENTION_SWEEP_ENABLED` and
`RETENTION_WINDOW_DAYS`. The window is the age of `cases.created_at` — when
the case row was stored — and nothing else. `updated_at` is the last row
mutation. `study_date` is a clinical date the user typed. Neither is last
use, and this module does not treat them as the retention clock.

Celery is not the retention scheduler. One asyncio task in each API process
waits the configured interval and runs one bounded sweep. On PostgreSQL a
session-level advisory lock means a second API replica skips the sweep
instead of deleting the same case twice. The lock is not an inference
worker and it does not take the GPU slot.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.auth.roles import RETENTION_SWEEP_ACTOR
from app.core.config import Settings
from app.core.constants import ErrorCode
from app.core.errors import AppError
from app.db.session import SessionLocal
from app.services.activity import ActivityService
from app.services.case_service import CaseService

logger = logging.getLogger(__name__)

_sweep_lock = threading.Lock()
_RETENTION_ADVISORY_KEY = 190720


def _try_postgres_sweep_lock():
    """Hold a session advisory lock for the sweep. False if another replica has it.

    SQLite returns None and relies on the process lock. The PostgreSQL
    connection is dedicated so the lock is not returned to the pool still held.
    """
    from app.db.session import SessionLocal

    probe = SessionLocal()
    try:
        bind = probe.get_bind()
        if bind is None or bind.dialect.name != "postgresql":
            return None
        connection = bind.connect()
    finally:
        probe.close()
    try:
        got = connection.execute(
            text("SELECT pg_try_advisory_lock(:key)"),
            {"key": _RETENTION_ADVISORY_KEY},
        ).scalar()
        connection.commit()
        if not got:
            connection.close()
            return False
        return connection
    except Exception:
        connection.close()
        logger.exception("retention_sweep_lock_failed")
        return False


def _release_postgres_sweep_lock(connection) -> None:
    if connection is None or connection is False:
        return
    try:
        connection.execute(
            text("SELECT pg_advisory_unlock(:key)"),
            {"key": _RETENTION_ADVISORY_KEY},
        )
        connection.commit()
    except Exception:
        logger.exception("retention_sweep_lock_failed")
    finally:
        connection.close()

_REASON_ACTIVE_JOB = "active_job"
_REASON_UNUSABLE = "timestamp_unusable"
_REASON_ORPHANED = "case_files_orphaned"
_REASON_UNEXPECTED = "unexpected"
_REASON_SWEEP_FAILED = "sweep_failed"


@dataclass
class SweepSummary:
    """Counts only. No case ids, filenames, or patient data."""

    sweep_id: str
    enabled: bool
    examined: int = 0
    deleted: int = 0
    skipped_active_job: int = 0
    skipped_ineligible: int = 0
    files_orphaned: int = 0
    unexpected_failures: int = 0
    within_window: int = 0
    absent: int = 0
    overlap_skipped: bool = False
    activity_dropped: int = 0

    def status_line(self) -> str:
        return (
            f"examined={self.examined};deleted={self.deleted};"
            f"skipped_active_job={self.skipped_active_job};"
            f"skipped_ineligible={self.skipped_ineligible};"
            f"files_orphaned={self.files_orphaned};"
            f"unexpected={self.unexpected_failures}"
        )


def classify_created_at(value: object, *, cutoff: datetime) -> str:
    """`eligible`, `within_window`, or `unusable`.

    A missing or unparseable timestamp is `unusable` and must not be treated
    as expired. Naive datetimes are UTC, matching the rest of the audit trail.
    The exact cutoff instant is eligible (`created_at <= cutoff`).
    """
    parsed = _coerce_timestamp(value)
    if parsed is None:
        return "unusable"
    if parsed <= cutoff:
        return "eligible"
    return "within_window"


def run_retention_sweep(settings: Settings, *, now: datetime | None = None) -> SweepSummary:
    """Run one bounded sweep, or do nothing when retention is not configured.

    Overlapping calls in this process return without deleting. The caller is
    the scheduler; there is no HTTP route.
    """
    if not _sweep_active(settings):
        return SweepSummary(sweep_id="", enabled=False)
    if not _sweep_lock.acquire(blocking=False):
        logger.info("retention_sweep_overlap", extra={"reason": "already_running"})
        return SweepSummary(sweep_id="", enabled=True, overlap_skipped=True)
    connection = _try_postgres_sweep_lock()
    if connection is False:
        _sweep_lock.release()
        logger.info("retention_sweep_overlap", extra={"reason": "other_replica"})
        return SweepSummary(sweep_id="", enabled=True, overlap_skipped=True)
    try:
        return _execute_sweep(settings, now=now)
    finally:
        _release_postgres_sweep_lock(connection)
        _sweep_lock.release()


class RetentionScheduler:
    """One background task. Starts only when the sweep is configured."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._interval_seconds = float(getattr(settings, "retention_sweep_interval_seconds", 3600) or 3600)

    @property
    def started(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> None:
        if self.started:
            return
        if not _sweep_active(self._settings):
            reason = (
                "window_not_configured"
                if getattr(self._settings, "retention_sweep_enabled", False)
                else "disabled"
            )
            logger.info("retention_sweep_disabled", extra={"reason": reason})
            return
        self._stop = asyncio.Event()
        self._interval_seconds = float(self._settings.retention_sweep_interval_seconds)
        self._task = asyncio.create_task(self._loop(), name="retention_sweep")
        logger.info(
            "retention_sweep_started",
            extra={
                "status": (
                    f"window_days={self._settings.retention_window_days};"
                    f"interval_seconds={int(self._interval_seconds)};"
                    f"batch={self._settings.retention_sweep_batch_size}"
                )
            },
        )

    async def stop(self) -> None:
        """Wake the wait, let an in-flight sweep finish, then cancel if it sticks."""
        self._stop.set()
        task = self._task
        self._task = None
        if task is None:
            return
        try:
            await asyncio.wait_for(task, timeout=30)
        except asyncio.TimeoutError:
            logger.warning("retention_sweep_shutdown_timeout")
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        logger.info("retention_sweep_stopped")

    async def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(
                    self._stop.wait(),
                    timeout=max(self._interval_seconds, 0.001),
                )
            except TimeoutError:
                pass
            else:
                break
            if self._stop.is_set():
                break
            try:
                await asyncio.to_thread(run_retention_sweep, self._settings)
            except Exception:
                logger.exception("retention_sweep_failed")


def _execute_sweep(settings: Settings, *, now: datetime | None) -> SweepSummary:
    sweep_id = str(uuid4())
    summary = SweepSummary(sweep_id=sweep_id, enabled=True)
    session = SessionLocal()
    try:
        _run_session(session, settings, summary, now=now)
    except Exception:
        logger.exception("retention_sweep_failed")
        summary.unexpected_failures += 1
        try:
            session.rollback()
        except Exception:
            logger.warning("retention_sweep_failed", extra={"reason": "activity_unavailable"})
        _record_outcome(
            session,
            summary,
            user_id=None,
            action="retention.sweep_failed",
            entity_type="retention",
            entity_id=sweep_id,
            detail=_REASON_SWEEP_FAILED,
        )
        _commit_quietly(session)
    finally:
        session.close()
    return summary


def _run_session(
    session: Session,
    settings: Settings,
    summary: SweepSummary,
    *,
    now: datetime | None,
) -> None:
    as_of = _coerce_timestamp(now) or datetime.now(timezone.utc)
    window_days = int(settings.retention_window_days or 0)
    cutoff = as_of - timedelta(days=window_days)
    batch = int(settings.retention_sweep_batch_size)
    interval = int(settings.retention_sweep_interval_seconds)

    _record_outcome(
        session,
        summary,
        user_id=None,
        action="retention.sweep_started",
        entity_type="retention",
        entity_id=summary.sweep_id,
        detail=f"window_days={window_days};interval_seconds={interval};batch={batch}",
    )
    session.commit()

    # Oldest non-null timestamps first, bounded. Raw SQL so a value the
    # DateTime processor cannot parse never aborts the sweep. Null
    # `created_at` is not a candidate: a missing clock is not an expiry.
    # Python re-checks each row so a string SQLite will order, but not parse,
    # is skipped rather than deleted. The cutoff is applied in Python because
    # SQLite stores the datetime as text and a bind-format mismatch must not
    # become a deletion.
    rows = session.execute(
        text(
            "SELECT case_id FROM cases "
            "WHERE created_at IS NOT NULL "
            "ORDER BY created_at ASC, case_id ASC "
            "LIMIT :batch"
        ),
        {"batch": batch},
    ).all()
    case_ids = [row[0] for row in rows]
    session.rollback()

    service = CaseService(session, settings, owner_id=None)
    for case_id in case_ids:
        summary.examined += 1
        _consider_case(session, service, summary, case_id, cutoff=cutoff)

    _record_outcome(
        session,
        summary,
        user_id=None,
        action="retention.sweep_completed",
        entity_type="retention",
        entity_id=summary.sweep_id,
        detail=summary.status_line(),
    )
    session.commit()
    logger.info(
        "retention_sweep_completed",
        extra={"status": summary.status_line(), "count": summary.deleted},
    )


def _consider_case(
    session: Session,
    service: CaseService,
    summary: SweepSummary,
    case_id: str,
    *,
    cutoff: datetime,
) -> None:
    found = session.execute(
        text("SELECT created_at, user_id FROM cases WHERE case_id = :id"),
        {"id": case_id},
    ).one_or_none()
    if found is None:
        summary.absent += 1
        session.rollback()
        return
    raw_created, user_id = found[0], found[1]
    decision = classify_created_at(raw_created, cutoff=cutoff)
    if decision == "unusable":
        summary.skipped_ineligible += 1
        _record_outcome(
            session,
            summary,
            user_id=user_id,
            action="retention.skipped_ineligible",
            entity_type="case",
            entity_id=case_id,
            detail=_REASON_UNUSABLE,
        )
        session.commit()
        logger.info("retention_case_skipped", extra={"reason": _REASON_UNUSABLE})
        return
    if decision != "eligible":
        summary.within_window += 1
        session.rollback()
        return

    try:
        outcome = service.delete_case(case_id, record_activity=False)
    except AppError as exc:
        if exc.status_code == 409 and exc.error == ErrorCode.CASE_HAS_ACTIVE_JOB:
            summary.skipped_active_job += 1
            session.rollback()
            _record_outcome(
                session,
                summary,
                user_id=user_id,
                action="retention.skipped_active_job",
                entity_type="case",
                entity_id=case_id,
                detail=_REASON_ACTIVE_JOB,
            )
            session.commit()
            logger.info("retention_case_skipped", extra={"reason": _REASON_ACTIVE_JOB})
            return
        if exc.status_code == 404:
            summary.absent += 1
            session.rollback()
            return
        session.rollback()
        summary.unexpected_failures += 1
        _record_case_failure(session, summary, user_id=user_id, case_id=case_id, reason=exc.error)
        return
    except Exception:
        session.rollback()
        summary.unexpected_failures += 1
        _record_case_failure(
            session,
            summary,
            user_id=user_id,
            case_id=case_id,
            reason=_REASON_UNEXPECTED,
        )
        return

    summary.deleted += 1
    _record_outcome(
        session,
        summary,
        user_id=user_id,
        action="retention.case_deleted",
        entity_type="case",
        entity_id=case_id,
        detail=f"jobs={outcome.jobs_deleted}",
    )
    if outcome.files_orphaned:
        summary.files_orphaned += 1
        _record_outcome(
            session,
            summary,
            user_id=user_id,
            action="retention.files_orphaned",
            entity_type="case",
            entity_id=case_id,
            detail=_REASON_ORPHANED,
        )
        logger.warning("retention_files_orphaned", extra={"reason": _REASON_ORPHANED})
    session.commit()


def _record_case_failure(
    session: Session,
    summary: SweepSummary,
    *,
    user_id: str | None,
    case_id: str,
    reason: str,
) -> None:
    safe = _safe_reason(reason)
    _record_outcome(
        session,
        summary,
        user_id=user_id,
        action="retention.case_failed",
        entity_type="case",
        entity_id=case_id,
        detail=safe,
    )
    _commit_quietly(session)
    logger.warning("retention_case_failed", extra={"reason": safe})


def _record_outcome(
    session: Session,
    summary: SweepSummary,
    *,
    user_id: str | None,
    action: str,
    entity_type: str,
    entity_id: str,
    detail: str,
) -> None:
    service = ActivityService(
        session,
        owner_id=user_id,
        actor_role=RETENTION_SWEEP_ACTOR,
    )
    event = service.record(
        action,
        entity_type=entity_type,
        entity_id=entity_id,
        detail=detail,
    )
    if event is None:
        summary.activity_dropped += 1


def _commit_quietly(session: Session) -> None:
    try:
        session.commit()
    except Exception:
        session.rollback()
        logger.warning("retention_sweep_failed", extra={"reason": "activity_unavailable"})


def _safe_reason(reason: str | None) -> str:
    if reason and reason.replace("_", "").isalnum() and len(reason) <= 64:
        return reason
    return _REASON_UNEXPECTED


def _sweep_active(settings: object) -> bool:
    active = getattr(settings, "retention_sweep_active", None)
    if isinstance(active, bool):
        return active
    return bool(
        getattr(settings, "retention_sweep_enabled", False)
        and getattr(settings, "retention_window_days", None)
    )


def _coerce_timestamp(value: object) -> datetime | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        text_value = value.strip()
        if not text_value:
            return None
        normalized = text_value.replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    return None
