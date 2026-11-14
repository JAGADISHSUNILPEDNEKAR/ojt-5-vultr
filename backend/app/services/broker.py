"""External job delivery.

PostgreSQL is the source of truth for job status. A broker message carries
only a job id. Delivery is at-least-once: a crash after delivery and before
acknowledgement can redeliver, and recovery can publish the same id again.
Workers treat that as a duplicate and do not run inference twice.

Redis Streams are the deployment broker. With no ``REDIS_URL`` the process
uses an in-memory stand-in so single-process tests and local runs still
exercise the same outbox and claim path. That stand-in is not shared across
processes and is not a durable broker.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

MESSAGE_KEY = "job_id"
_MEMORY: dict[str, "MemoryBroker"] = {}
_MEMORY_GUARD = threading.Lock()


class BrokerError(RuntimeError):
    """The broker refused or could not accept a publish."""


class BrokerFull(BrokerError):
    """The in-memory stand-in is at its depth limit. The outbox row stays pending."""


@dataclass(frozen=True)
class BrokerMessage:
    """One delivery. ``job_id`` is the only application field."""

    job_id: str
    delivery_id: str


def _validate_job_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not job_id or len(job_id) > 64:
        raise BrokerError("refusing a broker payload that is not a job id")
    if any(separator in job_id for separator in (" ", "\n", "\r", "\t")):
        raise BrokerError("refusing a broker payload that is not a job id")
    return job_id


class MemoryBroker:
    """Process-local stand-in with the same publish / reserve / ack shape as Redis.

    Unacknowledged messages become available again after the visibility
    timeout. Pending depth is capped so a runaway publisher cannot hold an
    unbounded list of ids in RAM. MRI bytes are never stored here.
    """

    maxsize = 100

    def __init__(self, *, visibility_timeout: float = 120.0) -> None:
        self._visibility = visibility_timeout
        self._cond = threading.Condition()
        self._pending: list[str] = []
        self._inflight: dict[str, tuple[str, float]] = {}
        self._seq = 0

    def publish(self, job_id: str) -> None:
        job_id = _validate_job_id(job_id)
        with self._cond:
            if len(self._pending) + len(self._inflight) >= self.maxsize:
                raise BrokerFull("memory broker is at maxsize")
            self._pending.append(job_id)
            self._cond.notify()

    def reserve(self, timeout: float) -> BrokerMessage | None:
        deadline = time.monotonic() + max(timeout, 0.0)
        with self._cond:
            while True:
                self._reclaim_locked()
                if self._pending:
                    job_id = self._pending.pop(0)
                    self._seq += 1
                    delivery_id = str(self._seq)
                    self._inflight[delivery_id] = (job_id, time.monotonic() + self._visibility)
                    logger.info(
                        "job_delivered",
                        extra={"job_id": job_id, "broker": "memory"},
                    )
                    return BrokerMessage(job_id=job_id, delivery_id=delivery_id)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(min(remaining, 0.05))

    def ack(self, message: BrokerMessage) -> None:
        with self._cond:
            self._inflight.pop(message.delivery_id, None)

    def health(self) -> str:
        return "ok"

    def kind(self) -> str:
        return "memory"

    def _reclaim_locked(self) -> None:
        now = time.monotonic()
        expired = [key for key, (_, deadline) in self._inflight.items() if deadline <= now]
        for key in expired:
            job_id, _deadline = self._inflight.pop(key)
            self._pending.append(job_id)
            logger.info("queue_delivery_reclaimed", extra={"job_id": job_id, "broker": "memory"})


class RedisStreamBroker:
    """Redis Stream consumer group. Acknowledgement is ``XACK``.

    This is at-least-once. Redis does not provide exactly-once delivery.
    A message stays pending in the group until it is acknowledged, and a
    worker crash leaves it for ``XAUTOCLAIM``.
    """

    maxsize = 100
    STREAM = "mts:jobs"
    GROUP = "mts-workers"

    def __init__(self, url: str, *, visibility_timeout: float = 120.0) -> None:
        import redis

        self._visibility_ms = int(visibility_timeout * 1000)
        self._client = redis.Redis.from_url(url, decode_responses=True)
        self._ensure_group()

    def _ensure_group(self) -> None:
        try:
            self._client.xgroup_create(self.STREAM, self.GROUP, id="0", mkstream=True)
        except Exception as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def publish(self, job_id: str) -> None:
        job_id = _validate_job_id(job_id)
        try:
            self._client.xadd(self.STREAM, {MESSAGE_KEY: job_id})
        except Exception as exc:
            logger.warning(
                "broker_unavailable",
                extra={"job_id": job_id, "reason": type(exc).__name__},
            )
            raise BrokerError(type(exc).__name__) from exc

    def reserve(self, timeout: float) -> BrokerMessage | None:
        consumer = _consumer_name()
        try:
            claimed = self._client.xautoclaim(
                self.STREAM,
                self.GROUP,
                consumer,
                min_idle_time=self._visibility_ms,
                start_id="0-0",
                count=1,
            )
        except Exception as exc:
            logger.warning("broker_unavailable", extra={"reason": type(exc).__name__})
            raise BrokerError(type(exc).__name__) from exc
        messages = _autoclaim_messages(claimed)
        if not messages:
            try:
                response = self._client.xreadgroup(
                    self.GROUP,
                    consumer,
                    {self.STREAM: ">"},
                    count=1,
                    block=max(int(timeout * 1000), 1),
                )
            except Exception as exc:
                logger.warning("broker_unavailable", extra={"reason": type(exc).__name__})
                raise BrokerError(type(exc).__name__) from exc
            messages = _readgroup_messages(response)
        if not messages:
            return None
        delivery_id, fields = messages[0]
        job_id = fields.get(MESSAGE_KEY)
        if set(fields) != {MESSAGE_KEY} or not job_id:
            logger.error("queue_message_rejected", extra={"reason": "payload_not_job_id"})
            self._client.xack(self.STREAM, self.GROUP, delivery_id)
            return None
        logger.info("job_delivered", extra={"job_id": job_id, "broker": "redis"})
        return BrokerMessage(job_id=str(job_id), delivery_id=str(delivery_id))

    def ack(self, message: BrokerMessage) -> None:
        self._client.xack(self.STREAM, self.GROUP, message.delivery_id)

    def health(self) -> str:
        try:
            return "ok" if self._client.ping() else "error"
        except Exception:
            logger.warning("broker_unavailable", extra={"reason": "ping_failed"})
            return "error"

    def kind(self) -> str:
        return "redis"


_consumer = "unscoped"


def set_broker_consumer(worker_id: str) -> None:
    """Name this process inside the Redis consumer group."""
    global _consumer
    _consumer = worker_id


def _consumer_name() -> str:
    return _consumer


def _autoclaim_messages(claimed) -> list[tuple[str, dict]]:
    # redis-py has returned both (next, messages) and (next, messages, deleted).
    if not claimed or not isinstance(claimed, (list, tuple)) or len(claimed) < 2:
        return []
    messages = claimed[1] or []
    return [(entry[0], entry[1]) for entry in messages if entry and len(entry) >= 2]


def _readgroup_messages(response) -> list[tuple[str, dict]]:
    if not response:
        return []
    out: list[tuple[str, dict]] = []
    for _stream, entries in response:
        for entry in entries:
            out.append((entry[0], entry[1]))
    return out


def get_broker(settings) -> MemoryBroker | RedisStreamBroker:
    """The broker for this process. One memory broker per database URL."""
    url = (settings.redis_url or "").strip()
    visibility = float(settings.queue_visibility_timeout_seconds)
    if url:
        return RedisStreamBroker(url, visibility_timeout=visibility)
    key = settings.database_url
    with _MEMORY_GUARD:
        broker = _MEMORY.get(key)
        if broker is None:
            broker = MemoryBroker(visibility_timeout=visibility)
            _MEMORY[key] = broker
        return broker


def reset_memory_brokers() -> None:
    """Drop in-memory brokers. Tests use a fresh database URL instead."""
    with _MEMORY_GUARD:
        _MEMORY.clear()
