"""Process-kill recovery.

The worker is a real subprocess. It is stopped with SIGKILL after it has
claimed a job and before inference. A second worker must not leave that job
QUEUED or RUNNING, and must not store two results.

The default run uses SQLite and the in-memory broker. The outbox in the
database is what survives the kill; the in-memory broker does not. A run
with POSTGRES_TEST_URL and REDIS_TEST_URL uses those services instead.
"""

from __future__ import annotations

import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from tests.conftest import authenticate, create_ready_case_files


@pytest.fixture
def api_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("APP_ROLE", "api")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("REDIS_URL", "")
    monkeypatch.setenv("QUEUE_VISIBILITY_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("LEASE_TTL_SECONDS", "4")
    monkeypatch.setenv("LEASE_HEARTBEAT_SECONDS", "1")
    monkeypatch.setenv("MAX_JOB_RECOVERY_ATTEMPTS", "1")
    get_settings.cache_clear()
    from app.main import create_app

    application = create_app()
    yield application
    get_settings.cache_clear()


@pytest.fixture
def api_client(api_app) -> TestClient:
    with TestClient(api_app) as test_client:
        authenticate(test_client)
        yield test_client


def _worker_env(pause: Path | None) -> dict[str, str]:
    settings = get_settings()
    env = os.environ.copy()
    env.update(
        {
            "DATABASE_URL": settings.database_url,
            "UPLOAD_DIR": settings.upload_dir,
            "RESULTS_DIR": settings.results_dir,
            "INFERENCE_BACKEND": "mock",
            "APP_ROLE": "worker",
            "REDIS_URL": settings.redis_url or "",
            "QUEUE_VISIBILITY_TIMEOUT_SECONDS": "5",
            "LEASE_TTL_SECONDS": "4",
            "LEASE_HEARTBEAT_SECONDS": "1",
            "MAX_JOB_RECOVERY_ATTEMPTS": "1",
            "ENVIRONMENT": "development",
            "CLASSIFIER_ENABLED": "false",
            "CLASSIFIER_MODEL_PATH": "",
            "WHO_GRADE_ENABLED": "false",
            "MODEL_PATH": "",
        }
    )
    if pause is None:
        env.pop("JOB_PAUSE_FILE", None)
    else:
        env["JOB_PAUSE_FILE"] = str(pause)
    return env


def _spawn(env: dict[str, str], log_path: Path) -> subprocess.Popen:
    log = log_path.open("w", encoding="utf-8")
    return subprocess.Popen(
        [sys.executable, "-m", "app.worker"],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )


def _job_status(database_url: str, job_id: str) -> str | None:
    if not database_url.startswith("sqlite"):
        from sqlalchemy import create_engine, text

        engine = create_engine(database_url)
        with engine.connect() as connection:
            row = connection.execute(
                text("SELECT status FROM jobs WHERE job_id = :job_id"),
                {"job_id": job_id},
            ).one_or_none()
        engine.dispose()
        return None if row is None else str(row[0])
    path = database_url.split("sqlite:///", 1)[-1]
    connection = sqlite3.connect(path, timeout=30)
    try:
        row = connection.execute(
            "SELECT status FROM jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
    finally:
        connection.close()
    return None if row is None else str(row[0])


def _wait_status(database_url: str, job_id: str, wanted: set[str], timeout: float) -> str:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = _job_status(database_url, job_id)
        if last in wanted:
            return last
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} stayed {last}, wanted {wanted}")


def _kill(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGKILL)
    process.wait(timeout=10)


def test_sigkill_after_claim_is_recovered_by_the_next_worker(
    api_client: TestClient, tmp_path: Path
) -> None:
    _run_kill(api_client, tmp_path)


@pytest.fixture
def postgres_api_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    database_url = os.environ.get("POSTGRES_CRASH_URL", "").strip()
    redis_url = os.environ.get("REDIS_TEST_URL", "").strip()
    if not database_url or not redis_url:
        pytest.skip("POSTGRES_CRASH_URL and REDIS_TEST_URL are not set")
    monkeypatch.setenv("APP_ROLE", "api")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setenv("REDIS_URL", redis_url)
    monkeypatch.setenv("QUEUE_VISIBILITY_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("LEASE_TTL_SECONDS", "4")
    monkeypatch.setenv("LEASE_HEARTBEAT_SECONDS", "1")
    monkeypatch.setenv("MAX_JOB_RECOVERY_ATTEMPTS", "1")
    get_settings.cache_clear()
    from app.main import create_app

    application = create_app()
    yield application
    get_settings.cache_clear()


@pytest.fixture
def postgres_api_client(postgres_api_app) -> TestClient:
    with TestClient(postgres_api_app) as test_client:
        authenticate(test_client)
        yield test_client


def test_sigkill_against_postgres_and_redis(
    postgres_api_client: TestClient, tmp_path: Path
) -> None:
    import redis

    client = redis.Redis.from_url(os.environ["REDIS_TEST_URL"], decode_responses=True)
    client.delete("mts:jobs")
    client.close()
    _run_kill(postgres_api_client, tmp_path)


def _result_count(database_url: str, job_id: str) -> int:
    if database_url.startswith("sqlite"):
        connection = sqlite3.connect(database_url.split("sqlite:///", 1)[-1], timeout=30)
        try:
            return int(
                connection.execute(
                    "SELECT COUNT(*) FROM results WHERE job_id = ?",
                    (job_id,),
                ).fetchone()[0]
            )
        finally:
            connection.close()
    from sqlalchemy import create_engine, text

    engine = create_engine(database_url)
    with engine.connect() as connection:
        count = connection.execute(
            text("SELECT COUNT(*) FROM results WHERE job_id = :job_id"),
            {"job_id": job_id},
        ).scalar_one()
    engine.dispose()
    return int(count)


def _run_kill(api_client: TestClient, tmp_path: Path) -> None:
    files = create_ready_case_files(api_client, tmp_path)
    created = api_client.post("/api/v1/cases")
    assert created.status_code == 201, created.text
    case_id = created.json()["case_id"]
    for name, payload in files.items():
        uploaded = api_client.post(
            f"/api/v1/cases/{case_id}/files/{name}",
            files={"file": payload},
        )
        assert uploaded.status_code == 200, uploaded.text
    completed = api_client.post(f"/api/v1/cases/{case_id}/complete")
    assert completed.status_code == 200, completed.text
    predicted = api_client.post(f"/api/v1/cases/{case_id}/predict")
    assert predicted.status_code == 202, predicted.text
    job_id = predicted.json()["job_id"]

    settings = get_settings()
    # The API published into its own in-memory broker. The worker process
    # cannot see that message. Recovery republishes once the visibility
    # timeout has passed.
    time.sleep(6)
    pause = tmp_path / "pause"
    first = _spawn(_worker_env(pause), tmp_path / "worker-1.log")
    try:
        status = _wait_status(settings.database_url, job_id, {"RUNNING"}, timeout=30)
        assert status == "RUNNING"
        assert pause.is_file()
        _kill(first)
    finally:
        _kill(first)

    time.sleep(5)
    second = _spawn(_worker_env(None), tmp_path / "worker-2.log")
    try:
        status = _wait_status(
            settings.database_url,
            job_id,
            {"COMPLETED", "FAILED"},
            timeout=40,
        )
    finally:
        if second.poll() is None:
            second.send_signal(signal.SIGTERM)
            try:
                second.wait(timeout=15)
            except subprocess.TimeoutExpired:
                _kill(second)
    if status != "COMPLETED":
        log = (tmp_path / "worker-2.log").read_text(encoding="utf-8")
        raise AssertionError(f"job ended {status}\n{log[-4000:]}")
    finished = _job_status(settings.database_url, job_id)
    assert finished == "COMPLETED"
    assert _result_count(settings.database_url, job_id) == 1
