"""Item 19 queue, lease, and crash-recovery behaviour.

These tests drive the real database session and the real recovery function.
Broker delivery uses the in-memory stand-in unless a test says otherwise.
They are not a substitute for a killed worker against PostgreSQL.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.core.constants import JobStatus, JobType
from app.db.models import CaseRecord, JobOutboxRecord, JobRecord, ResultRecord
from app.db.session import SessionLocal
from app.services.broker import BrokerError, MemoryBroker
from app.services.job_recovery import recover_jobs
from app.services.leases import commit_allowed, try_acquire_gpu, utcnow
from app.services.outbox import publish_pending
from tests.conftest import create_ready_case_files, wait_for_job


def _ready(client: TestClient, tmp_path: Path) -> str:
    files = create_ready_case_files(client, tmp_path)
    created = client.post("/api/v1/cases")
    assert created.status_code == 201
    case_id = created.json()["case_id"]
    for name, payload in files.items():
        response = client.post(f"/api/v1/cases/{case_id}/files/{name}", files={"file": payload})
        assert response.status_code == 200, response.text
    completed = client.post(f"/api/v1/cases/{case_id}/complete")
    assert completed.status_code == 200, completed.text
    return case_id


def test_a_broker_outage_leaves_the_committed_job_queued(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_publish(self, job_id: str) -> None:  # noqa: ANN001, ARG002
        raise BrokerError("down")

    monkeypatch.setattr(MemoryBroker, "publish", fail_publish)
    case_id = _ready(client, tmp_path)
    response = client.post(f"/api/v1/cases/{case_id}/predict")
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "QUEUED"
    session = SessionLocal()
    try:
        job = session.get(JobRecord, body["job_id"])
        outbox = session.query(JobOutboxRecord).filter_by(job_id=body["job_id"]).one()
        assert job.status == JobStatus.QUEUED.value
        assert outbox.status == "pending"
        assert outbox.attempts >= 1
        payload = json.loads(outbox.payload_json)
        assert payload == {"job_id": body["job_id"]}
    finally:
        session.close()


def test_duplicate_delivery_does_not_run_inference_twice(
    client: TestClient, app, tmp_path: Path
) -> None:
    case_id = _ready(client, tmp_path)
    calls = {"n": 0}
    service = app.state.inference_service
    original = service.predict

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    service.predict = counting
    response = client.post(f"/api/v1/cases/{case_id}/predict")
    job_id = response.json()["job_id"]
    final = wait_for_job(client, job_id)
    assert final["status"] == "COMPLETED"
    assert calls["n"] == 1

    from app.core.config import get_settings
    from app.services.broker import get_broker

    get_broker(get_settings()).publish(job_id)
    import time

    time.sleep(0.6)
    final = wait_for_job(client, job_id, timeout=2)
    assert final["status"] == "COMPLETED"
    assert calls["n"] == 1


def test_an_expired_running_job_with_a_result_is_completed_not_rerun(app) -> None:
    session = SessionLocal()
    try:
        case_id = str(uuid4())
        job_id = str(uuid4())
        session.add(
            CaseRecord(
                case_id=case_id,
                status="READY",
                has_ground_truth=False,
                total_bytes=1,
            )
        )
        session.add(
            JobRecord(
                job_id=job_id,
                case_id=case_id,
                job_type=JobType.PREDICT.value,
                status=JobStatus.RUNNING.value,
                progress=80,
                inference_source="mock",
                worker_id="dead-worker",
                lease_token="stale",
                lease_expires_at=utcnow() - timedelta(seconds=5),
                execution_phase="persisting",
            )
        )
        session.add(
            ResultRecord(
                result_id=str(uuid4()),
                job_id=job_id,
                case_id=case_id,
                segmentation_path="jobs/x/segmentation.nii.gz",
                measurements_json="{}",
                metadata_json="{}",
            )
        )
        session.commit()
        report = recover_jobs(
            session,
            upload_root=Path(app.state.job_queue._upload_root) if False else Path("/tmp"),
            max_attempts=1,
            visibility_timeout_seconds=120,
        )
        session.commit()
        job = session.get(JobRecord, job_id)
        assert job.status == JobStatus.COMPLETED.value
        assert report.completed == [job_id]
        again = recover_jobs(
            session,
            upload_root=Path("/tmp"),
            max_attempts=1,
            visibility_timeout_seconds=120,
        )
        assert again.changed == 0
    finally:
        session.close()


def test_an_expired_running_job_without_a_result_is_requeued_once(app, tmp_path: Path) -> None:
    session = SessionLocal()
    try:
        case_id = str(uuid4())
        job_id = str(uuid4())
        session.add(
            CaseRecord(
                case_id=case_id,
                status="READY",
                has_ground_truth=False,
                total_bytes=1,
            )
        )
        session.add(
            JobRecord(
                job_id=job_id,
                case_id=case_id,
                job_type=JobType.PREDICT.value,
                status=JobStatus.RUNNING.value,
                progress=30,
                inference_source="mock",
                worker_id="dead-worker",
                lease_token="stale",
                lease_expires_at=utcnow() - timedelta(seconds=5),
                execution_phase="inferring",
                attempt=0,
            )
        )
        session.commit()
        from app.storage.filesystem import CaseStorage

        output = CaseStorage(tmp_path).job_output_dir(case_id, job_id)
        output.mkdir(parents=True)
        (output / "segmentation.nii.gz").write_bytes(b"partial")
        report = recover_jobs(
            session,
            upload_root=tmp_path,
            max_attempts=1,
            visibility_timeout_seconds=120,
        )
        session.commit()
        job = session.get(JobRecord, job_id)
        assert report.requeued == [job_id]
        assert job.status == JobStatus.QUEUED.value
        assert job.attempt == 1
        assert not output.exists()
        outbox = session.query(JobOutboxRecord).filter_by(job_id=job_id).one()
        assert json.loads(outbox.payload_json) == {"job_id": job_id}

        job.status = JobStatus.RUNNING.value
        job.lease_expires_at = utcnow() - timedelta(seconds=5)
        job.worker_id = "dead-again"
        session.commit()
        output.mkdir(parents=True)
        (output / "segmentation.nii.gz").write_bytes(b"partial-again")
        second = recover_jobs(
            session,
            upload_root=tmp_path,
            max_attempts=1,
            visibility_timeout_seconds=120,
        )
        session.commit()
        job = session.get(JobRecord, job_id)
        assert second.failed == [job_id]
        assert job.status == JobStatus.FAILED.value
        assert job.error_code == "JOB_INTERRUPTED"
        assert "more than once" in job.error_message
    finally:
        session.close()


def test_a_live_lease_is_not_recovered(app) -> None:
    session = SessionLocal()
    try:
        case_id = str(uuid4())
        job_id = str(uuid4())
        session.add(
            CaseRecord(
                case_id=case_id,
                status="READY",
                has_ground_truth=False,
                total_bytes=1,
            )
        )
        session.add(
            JobRecord(
                job_id=job_id,
                case_id=case_id,
                job_type=JobType.PREDICT.value,
                status=JobStatus.RUNNING.value,
                progress=10,
                inference_source="mock",
                worker_id="live-worker",
                lease_token="live",
                lease_expires_at=utcnow() + timedelta(seconds=60),
                execution_phase="claimed",
            )
        )
        session.commit()
        report = recover_jobs(
            session,
            upload_root=Path("/tmp"),
            max_attempts=1,
            visibility_timeout_seconds=120,
        )
        session.commit()
        job = session.get(JobRecord, job_id)
        assert job.status == JobStatus.RUNNING.value
        assert report.left_running == [job_id]
        assert report.changed == 0
    finally:
        session.close()


def test_only_one_worker_can_hold_the_gpu_slot(app) -> None:
    first = SessionLocal()
    second = SessionLocal()
    try:
        assert try_acquire_gpu(first, worker_id="worker-a", token="token-a", ttl_seconds=60)
        assert try_acquire_gpu(second, worker_id="worker-b", token="token-b", ttl_seconds=60) is False
        assert commit_allowed(
            second,
            job_worker_id="worker-b",
            job_token="token-b",
            job_expires_at=utcnow() + timedelta(seconds=30),
            job_status="RUNNING",
            worker_id="worker-b",
            lease_token="token-b",
        ) is False
    finally:
        first.close()
        second.close()


def test_a_queued_job_with_a_pending_outbox_is_not_failed(app) -> None:
    session = SessionLocal()
    try:
        case_id = str(uuid4())
        job_id = str(uuid4())
        session.add(
            CaseRecord(
                case_id=case_id,
                status="READY",
                has_ground_truth=False,
                total_bytes=1,
            )
        )
        session.add(
            JobRecord(
                job_id=job_id,
                case_id=case_id,
                job_type=JobType.PREDICT.value,
                status=JobStatus.QUEUED.value,
                progress=0,
                inference_source="mock",
            )
        )
        session.commit()
        from app.services.outbox import attach_outbox

        attach_outbox(session, job_id)
        session.commit()
        report = recover_jobs(
            session,
            upload_root=Path("/tmp"),
            max_attempts=1,
            visibility_timeout_seconds=120,
        )
        session.commit()
        job = session.get(JobRecord, job_id)
        assert job.status == JobStatus.QUEUED.value
        assert job_id not in report.failed
        published = publish_pending(limit=10)
        assert published == 1
        outbox = session.get(JobOutboxRecord, session.query(JobOutboxRecord).filter_by(job_id=job_id).one().id)
        session.refresh(outbox)
        assert outbox.status == "published"
    finally:
        session.close()


def test_a_published_job_past_visibility_is_republished(app) -> None:
    session = SessionLocal()
    try:
        case_id = str(uuid4())
        job_id = str(uuid4())
        session.add(
            CaseRecord(
                case_id=case_id,
                status="READY",
                has_ground_truth=False,
                total_bytes=1,
            )
        )
        session.add(
            JobRecord(
                job_id=job_id,
                case_id=case_id,
                job_type=JobType.PREDICT.value,
                status=JobStatus.QUEUED.value,
                progress=0,
                inference_source="mock",
            )
        )
        session.commit()
        from app.services.outbox import attach_outbox

        outbox = attach_outbox(session, job_id)
        outbox.status = "published"
        outbox.published_at = utcnow() - timedelta(seconds=30)
        session.commit()
        report = recover_jobs(
            session,
            upload_root=Path("/tmp"),
            max_attempts=1,
            visibility_timeout_seconds=5,
        )
        session.commit()
        session.refresh(outbox)
        assert job_id in report.republished
        assert outbox.status == "pending"
        assert json.loads(outbox.payload_json) == {"job_id": job_id}
        job = session.get(JobRecord, job_id)
        assert job.status == JobStatus.QUEUED.value
    finally:
        session.close()


def test_cleanup_failure_fails_the_job_instead_of_rerunning(
    app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args, **_kwargs):
        raise OSError("busy")

    monkeypatch.setattr("app.services.job_recovery.shutil.rmtree", refuse)
    session = SessionLocal()
    try:
        case_id = str(uuid4())
        job_id = str(uuid4())
        session.add(
            CaseRecord(
                case_id=case_id,
                status="READY",
                has_ground_truth=False,
                total_bytes=1,
            )
        )
        session.add(
            JobRecord(
                job_id=job_id,
                case_id=case_id,
                job_type=JobType.PREDICT.value,
                status=JobStatus.RUNNING.value,
                progress=40,
                inference_source="mock",
                lease_expires_at=utcnow() - timedelta(seconds=5),
                execution_phase="outputs_on_disk",
                attempt=0,
            )
        )
        session.commit()
        from app.storage.filesystem import CaseStorage

        output = CaseStorage(tmp_path).job_output_dir(case_id, job_id)
        output.mkdir(parents=True)
        (output / "segmentation.nii.gz").write_bytes(b"partial")
        report = recover_jobs(
            session,
            upload_root=tmp_path,
            max_attempts=1,
            visibility_timeout_seconds=120,
        )
        session.commit()
        job = session.get(JobRecord, job_id)
        assert report.failed == [job_id]
        assert job.status == JobStatus.FAILED.value
        assert job.error_code == "JOB_INTERRUPTED"
        assert output.is_dir()
    finally:
        session.close()
