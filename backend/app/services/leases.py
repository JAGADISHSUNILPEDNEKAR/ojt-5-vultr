"""GPU capacity and worker liveness.

One GPU slot is the supported limit. Parallel inference exhausts a single
accelerator, which is why the previous queue ran one job at a time. The
slot is a row in PostgreSQL (or SQLite, in tests), so a second process
cannot take it while the holder's lease is unexpired. The in-process
threading lock is not this mechanism.

The worker that loaded model weights holds the slot until it shuts down
or stops heartbeating. Releasing it between jobs would let a second
process load a second copy of the checkpoints onto the same GPU.
"""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from app.db.models import ResourceLeaseRecord, WorkerHeartbeatRecord

logger = logging.getLogger(__name__)

# Not configurable. Raising it requires a measured memory budget this
# repository does not have.
GPU_CONCURRENCY_LIMIT = 1
GPU_RESOURCE = "gpu"

_WORKER_ID = uuid.uuid4().hex
_WORKER_LOCK = threading.Lock()


def current_worker_id() -> str:
    return _WORKER_ID


def set_worker_id(worker_id: str) -> None:
    global _WORKER_ID
    with _WORKER_LOCK:
        _WORKER_ID = worker_id


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def try_acquire_gpu(session: Session, *, worker_id: str, token: str, ttl_seconds: int) -> bool:
    """Take the single GPU slot if it is free, already ours, or expired.

    The update matches the holder and expiry that were read. A concurrent
    renew changes the expiry and the update matches nothing. Returns False
    when another live holder has the slot. Does not load a model.
    """
    now = utcnow()
    lease = session.get(ResourceLeaseRecord, GPU_RESOURCE)
    if lease is None:
        session.rollback()
        logger.error("gpu_lease_missing", extra={"worker_id": worker_id})
        return False
    expires = as_utc(lease.expires_at)
    held_by_other = (
        lease.holder_worker_id not in (None, worker_id)
        and expires is not None
        and expires > now
    )
    if held_by_other:
        session.rollback()
        logger.info(
            "gpu_lease_denied",
            extra={"worker_id": worker_id, "reason": "held", "limit": GPU_CONCURRENCY_LIMIT},
        )
        return False
    query = session.query(ResourceLeaseRecord).filter(
        ResourceLeaseRecord.resource_name == GPU_RESOURCE
    )
    if lease.holder_worker_id is None:
        query = query.filter(ResourceLeaseRecord.holder_worker_id.is_(None))
    else:
        query = query.filter(ResourceLeaseRecord.holder_worker_id == lease.holder_worker_id)
    if lease.token is None:
        query = query.filter(ResourceLeaseRecord.token.is_(None))
    else:
        query = query.filter(ResourceLeaseRecord.token == lease.token)
    if lease.expires_at is None:
        query = query.filter(ResourceLeaseRecord.expires_at.is_(None))
    else:
        query = query.filter(ResourceLeaseRecord.expires_at == lease.expires_at)
    updated = query.update(
        {
            ResourceLeaseRecord.holder_worker_id: worker_id,
            ResourceLeaseRecord.token: token,
            ResourceLeaseRecord.job_id: None,
            ResourceLeaseRecord.acquired_at: now,
            ResourceLeaseRecord.expires_at: now + timedelta(seconds=ttl_seconds),
        },
        synchronize_session=False,
    )
    session.commit()
    if updated != 1:
        logger.info(
            "gpu_lease_denied",
            extra={"worker_id": worker_id, "reason": "race", "limit": GPU_CONCURRENCY_LIMIT},
        )
        return False
    logger.info(
        "gpu_lease_acquired",
        extra={"worker_id": worker_id, "limit": GPU_CONCURRENCY_LIMIT},
    )
    return True


def renew_gpu(session: Session, *, worker_id: str, token: str, ttl_seconds: int) -> bool:
    """Extend the slot. False means this process no longer owns it."""
    now = utcnow()
    updated = (
        session.query(ResourceLeaseRecord)
        .filter(
            ResourceLeaseRecord.resource_name == GPU_RESOURCE,
            ResourceLeaseRecord.holder_worker_id == worker_id,
            ResourceLeaseRecord.token == token,
        )
        .update(
            {ResourceLeaseRecord.expires_at: now + timedelta(seconds=ttl_seconds)},
            synchronize_session=False,
        )
    )
    return updated == 1


def release_gpu(session: Session, *, worker_id: str, token: str) -> None:
    updated = (
        session.query(ResourceLeaseRecord)
        .filter(
            ResourceLeaseRecord.resource_name == GPU_RESOURCE,
            ResourceLeaseRecord.holder_worker_id == worker_id,
            ResourceLeaseRecord.token == token,
        )
        .update(
            {
                ResourceLeaseRecord.holder_worker_id: None,
                ResourceLeaseRecord.token: None,
                ResourceLeaseRecord.job_id: None,
                ResourceLeaseRecord.acquired_at: None,
                ResourceLeaseRecord.expires_at: None,
            },
            synchronize_session=False,
        )
    )
    session.commit()
    if updated:
        logger.info("gpu_lease_released", extra={"worker_id": worker_id})


def record_heartbeat(
    session: Session,
    *,
    worker_id: str,
    status: str,
    inference_source: str | None,
    model_loaded: bool,
    app_role: str,
) -> None:
    now = utcnow()
    row = session.get(WorkerHeartbeatRecord, worker_id)
    if row is None:
        row = WorkerHeartbeatRecord(
            worker_id=worker_id,
            started_at=now,
            last_seen_at=now,
            status=status,
            inference_source=inference_source,
            model_loaded=model_loaded,
            app_role=app_role,
        )
        session.add(row)
    else:
        row.last_seen_at = now
        row.status = status
        row.inference_source = inference_source
        row.model_loaded = model_loaded
        row.app_role = app_role
    session.commit()
    logger.info(
        "worker_heartbeat",
        extra={"worker_id": worker_id, "status": status, "model_loaded": model_loaded},
    )


def commit_allowed(
    session: Session,
    *,
    job_worker_id: str | None,
    job_token: str | None,
    job_expires_at: datetime | None,
    job_status: str,
    worker_id: str,
    lease_token: str | None,
) -> bool:
    """True only when this worker still owns a live GPU slot and the job."""
    if not lease_token or job_worker_id != worker_id or job_token != lease_token:
        return False
    if job_status != "RUNNING":
        return False
    now = utcnow()
    job_expiry = as_utc(job_expires_at)
    if job_expiry is None or job_expiry <= now:
        return False
    lease = session.get(ResourceLeaseRecord, GPU_RESOURCE)
    if lease is None or lease.holder_worker_id != worker_id or lease.token != lease_token:
        return False
    lease_expiry = as_utc(lease.expires_at)
    if lease_expiry is None or lease_expiry <= now:
        return False
    return True
