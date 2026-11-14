"""Redis Streams delivery. Skipped unless REDIS_TEST_URL is set.

The URL should be a disposable Redis database, for example database 15.
The test deletes the ``mts:jobs`` stream on that database when it finishes.
"""

from __future__ import annotations

import os
import time
from uuid import uuid4

import pytest

pytest.importorskip("redis")

REDIS_URL = os.environ.get("REDIS_TEST_URL", "").strip()
pytestmark = pytest.mark.skipif(not REDIS_URL, reason="REDIS_TEST_URL is not set")


@pytest.fixture
def broker():
    import redis

    from app.services.broker import RedisStreamBroker

    client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    client.delete("mts:jobs")
    instance = RedisStreamBroker(REDIS_URL, visibility_timeout=1.0)
    try:
        yield instance
    finally:
        client.delete("mts:jobs")
        client.close()


def test_a_message_is_only_a_job_id_and_a_crash_redelivers_it(broker) -> None:
    job_id = str(uuid4())
    broker.publish(job_id)
    first = broker.reserve(1)
    assert first is not None
    assert first.job_id == job_id
    # Still pending in the group: a second immediate read does not take it.
    assert broker.reserve(0.2) is None
    time.sleep(1.2)
    second = broker.reserve(1)
    assert second is not None
    assert second.job_id == job_id
    assert second.delivery_id == first.delivery_id
    broker.ack(second)
    assert broker.reserve(0.2) is None


def test_a_down_broker_raises_and_does_not_invent_a_message(broker) -> None:
    import redis

    from app.services.broker import BrokerError

    broker._client = redis.Redis.from_url(
        "redis://127.0.0.1:6399/15",
        decode_responses=True,
        socket_connect_timeout=0.3,
    )
    with pytest.raises(BrokerError):
        broker.publish(str(uuid4()))
