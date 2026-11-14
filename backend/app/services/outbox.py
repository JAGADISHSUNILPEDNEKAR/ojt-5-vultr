"""Transactional outbox.

The job row and this row commit together. Publishing to the broker happens
afterwards. A failed publish leaves the row pending and is retried. Duplicate
publishes are safe because a worker claims the job once.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from sqlalchemy.orm import Session

from app.db.models import JobOutboxRecord
from app.db.session import SessionLocal
from app.services.broker import BrokerError, get_broker

logger = logging.getLogger(__name__)

PENDING = "pending"
PUBLISHED = "published"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def payload_for(job_id: str) -> str:
    """The only bytes that may enter the broker."""
    return json.dumps({"job_id": job_id}, separators=(",", ":"), ensure_ascii=True)


def attach_outbox(session: Session, job_id: str) -> JobOutboxRecord:
    """Insert or reset the publication row. Caller commits with the job."""
    now = _utcnow()
    row = session.query(JobOutboxRecord).filter(JobOutboxRecord.job_id == job_id).one_or_none()
    body = payload_for(job_id)
    if row is None:
        row = JobOutboxRecord(
            id=str(uuid4()),
            job_id=job_id,
            payload_json=body,
            status=PENDING,
            attempts=0,
            last_error=None,
            available_at=now,
            published_at=None,
        )
        session.add(row)
    else:
        row.payload_json = body
        row.status = PENDING
        row.last_error = None
        row.available_at = now
        row.published_at = None
    session.flush()
    logger.info("job_outbox_enqueued", extra={"job_id": job_id})
    return row


def publish_pending(*, limit: int = 20) -> int:
    """Publish due outbox rows. Failures stay pending and are retried later."""
    from app.core.config import get_settings

    settings = get_settings()
    broker = get_broker(settings)
    now = _utcnow()
    session = SessionLocal()
    try:
        query = session.query(JobOutboxRecord).filter(JobOutboxRecord.status == PENDING)
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            query = query.with_for_update(skip_locked=True)
        rows = query.order_by(JobOutboxRecord.created_at.asc()).all()
        ids: list[str] = []
        for row in rows:
            available = _as_utc(row.available_at)
            if available is not None and available > now:
                continue
            ids.append(row.id)
            if len(ids) >= limit:
                break
    finally:
        session.close()

    published = 0
    for outbox_id in ids:
        if _publish_one(broker, outbox_id):
            published += 1
    return published


def _publish_one(broker, outbox_id: str) -> bool:
    session = SessionLocal()
    try:
        row = session.get(JobOutboxRecord, outbox_id)
        if row is None or row.status != PENDING:
            return False
        available = _as_utc(row.available_at)
        if available is not None and available > _utcnow():
            return False
        try:
            body = json.loads(row.payload_json)
        except json.JSONDecodeError:
            row.status = PUBLISHED
            row.last_error = "payload_rejected"
            row.published_at = _utcnow()
            session.commit()
            logger.error("queue_message_rejected", extra={"job_id": row.job_id, "reason": "payload"})
            return False
        if set(body) != {"job_id"} or body.get("job_id") != row.job_id:
            row.last_error = "payload_rejected"
            row.available_at = _utcnow() + timedelta(hours=1)
            session.commit()
            logger.error("queue_message_rejected", extra={"job_id": row.job_id, "reason": "payload"})
            return False
        try:
            broker.publish(row.job_id)
        except BrokerError as exc:
            row.attempts = int(row.attempts or 0) + 1
            row.last_error = type(exc).__name__[:128]
            delay = min(60, 2 ** min(int(row.attempts), 5))
            row.available_at = _utcnow() + timedelta(seconds=delay)
            session.commit()
            logger.warning(
                "queue_publication_failed",
                extra={"job_id": row.job_id, "attempts": row.attempts, "reason": row.last_error},
            )
            return False
        row.status = PUBLISHED
        row.published_at = _utcnow()
        row.last_error = None
        session.commit()
        logger.info("queue_publication_succeeded", extra={"job_id": row.job_id})
        return True
    except Exception:
        session.rollback()
        logger.exception("queue_publication_failed", extra={"reason": "publisher"})
        return False
    finally:
        session.close()
