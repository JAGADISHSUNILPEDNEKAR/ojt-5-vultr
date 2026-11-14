"""Scheduled retention sweep.

The sweep is CaseService.delete_case on a clock. These tests cover that
clock, the 409 guard, rows-then-files, and the activity events. They do not
add a second deletion implementation to assert against.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.auth.roles import RETENTION_SWEEP_ACTOR, permissions_for
from app.core.config import get_settings
from app.core.constants import ErrorCode, JobType
from app.core.errors import AppError
from app.db.models import (
    ActivityEventRecord,
    CaseFileRecord,
    CaseRecord,
    JobRecord,
    ResultRecord,
)
from app.db.session import SessionLocal
from app.services.audit_chain import verify_chain
from app.services.case_guard import case_files_guard
from app.services.case_service import CaseService
from app.services.job_service import JobService
from app.services.retention import (
    RetentionScheduler,
    SweepSummary,
    classify_created_at,
    run_retention_sweep,
)
from app.storage.filesystem import CaseStorage
from tests.conftest import authenticate, create_ready_case_files

NOW = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
WINDOW_DAYS = 30


def _arm(*, enabled: bool = True, days: int | None = WINDOW_DAYS, batch: int = 25) -> None:
    settings = get_settings()
    settings.retention_sweep_enabled = enabled
    settings.retention_window_days = days
    settings.retention_sweep_batch_size = batch
    settings.retention_sweep_interval_seconds = 3600


def _case(client: TestClient) -> str:
    response = client.post("/api/v1/cases")
    assert response.status_code == 201, response.text
    return response.json()["case_id"]


def _ready(client: TestClient, tmp_path: Path) -> str:
    case_id = _case(client)
    files = create_ready_case_files(client, tmp_path)
    for modality, payload in files.items():
        response = client.post(
            f"/api/v1/cases/{case_id}/files/{modality}",
            files={"file": payload},
        )
        assert response.status_code == 200, response.text
    assert client.post(f"/api/v1/cases/{case_id}/complete").status_code == 200
    return case_id


def _stamp(case_id: str, when: datetime | None) -> None:
    session = SessionLocal()
    try:
        case = session.get(CaseRecord, case_id)
        assert case is not None
        case.created_at = when
        session.commit()
    finally:
        session.close()


def _case_dir(case_id: str) -> Path:
    return Path(get_settings().upload_dir) / "cases" / case_id


def _events() -> list[ActivityEventRecord]:
    session = SessionLocal()
    try:
        return (
            session.query(ActivityEventRecord)
            .order_by(ActivityEventRecord.sequence.asc())
            .all()
        )
    finally:
        session.close()


def _retention_events() -> list[ActivityEventRecord]:
    return [event for event in _events() if event.action.startswith("retention.")]


def _assert_payloads_carry_no_file_or_patient_text(events: list[ActivityEventRecord]) -> None:
    for event in events:
        blob = " ".join(
            part
            for part in (event.detail, event.changed_fields, event.action, event.actor_role)
            if part
        ).lower()
        assert ".nii" not in blob
        assert "patient" not in blob
        assert "mrn" not in blob
        assert "/" not in (event.detail or "")
        assert "\\" not in (event.detail or "")


# ── Policy ───────────────────────────────────────────────────────────────────


def test_exact_cutoff_is_eligible_and_anything_newer_is_not() -> None:
    cutoff = NOW - timedelta(days=WINDOW_DAYS)

    assert classify_created_at(cutoff, cutoff=cutoff) == "eligible"
    assert classify_created_at(cutoff + timedelta(microseconds=1), cutoff=cutoff) == "within_window"
    assert classify_created_at(cutoff - timedelta(seconds=1), cutoff=cutoff) == "eligible"


def test_missing_and_malformed_timestamps_are_not_expired() -> None:
    cutoff = NOW - timedelta(days=WINDOW_DAYS)

    for value in (None, "", "   ", "not-a-date", "0000", 0, object()):
        assert classify_created_at(value, cutoff=cutoff) == "unusable"


def test_a_naive_timestamp_is_read_as_utc() -> None:
    cutoff = NOW - timedelta(days=WINDOW_DAYS)
    naive = cutoff.replace(tzinfo=None)

    assert classify_created_at(naive, cutoff=cutoff) == "eligible"


def test_a_shorter_window_makes_the_same_timestamp_eligible() -> None:
    created = NOW - timedelta(days=10)
    long_cutoff = NOW - timedelta(days=30)
    short_cutoff = NOW - timedelta(days=5)

    assert classify_created_at(created, cutoff=long_cutoff) == "within_window"
    assert classify_created_at(created, cutoff=short_cutoff) == "eligible"


def test_retention_sweep_actor_is_not_a_permission() -> None:
    assert permissions_for(RETENTION_SWEEP_ACTOR) == frozenset()


def test_disabled_retention_does_not_delete(client: TestClient) -> None:
    case_id = _case(client)
    _stamp(case_id, NOW - timedelta(days=400))
    marker = _case_dir(case_id) / "input" / "marker.bin"
    marker.write_bytes(b"keep")

    summary = run_retention_sweep(get_settings(), now=NOW)

    assert summary.enabled is False
    assert summary.deleted == 0
    assert summary.examined == 0
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 200
    assert marker.is_file()
    assert _retention_events() == []


def test_enabled_without_a_window_does_not_delete(client: TestClient) -> None:
    case_id = _case(client)
    _stamp(case_id, NOW - timedelta(days=400))
    _arm(enabled=True, days=None)

    summary = run_retention_sweep(get_settings(), now=NOW)

    assert summary.enabled is False
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 200


def test_an_old_case_is_deleted_and_a_new_case_is_not(client: TestClient) -> None:
    old = _case(client)
    young = _case(client)
    _stamp(old, NOW - timedelta(days=WINDOW_DAYS))
    _stamp(young, NOW - timedelta(days=WINDOW_DAYS) + timedelta(hours=1))
    old_marker = _case_dir(old) / "input" / "marker.bin"
    young_marker = _case_dir(young) / "input" / "marker.bin"
    old_marker.write_bytes(b"old")
    young_marker.write_bytes(b"young")
    _arm()

    summary = run_retention_sweep(get_settings(), now=NOW)

    assert summary.deleted == 1
    assert summary.within_window == 1
    assert client.get(f"/api/v1/cases/{old}").status_code == 404
    assert client.get(f"/api/v1/cases/{young}").status_code == 200
    assert not old_marker.exists()
    assert young_marker.is_file()


def test_changing_the_configured_window_changes_who_is_deleted(client: TestClient) -> None:
    case_id = _case(client)
    _stamp(case_id, NOW - timedelta(days=10))
    _arm(days=30)

    first = run_retention_sweep(get_settings(), now=NOW)
    assert first.deleted == 0
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 200

    _arm(days=10)
    second = run_retention_sweep(get_settings(), now=NOW)

    assert second.deleted == 1
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 404


def test_a_null_created_at_is_not_deleted(client: TestClient) -> None:
    # `cases.created_at` is NOT NULL, so a missing clock cannot be stored and
    # therefore cannot be selected. The classifier still treats None as
    # unusable if a row were ever read that way.
    case_id = _case(client)
    session = SessionLocal()
    try:
        with pytest.raises(IntegrityError):
            session.execute(
                text("UPDATE cases SET created_at = NULL WHERE case_id = :id"),
                {"id": case_id},
            )
            session.commit()
        session.rollback()
    finally:
        session.close()
    _arm()

    summary = run_retention_sweep(get_settings(), now=NOW)

    assert summary.deleted == 0
    assert summary.skipped_ineligible == 0
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 200
    assert not any(event.action == "retention.case_deleted" for event in _retention_events())


def test_an_unparseable_timestamp_is_skipped_and_kept(client: TestClient) -> None:
    broken = _case(client)
    old = _case(client)
    session = SessionLocal()
    try:
        session.execute(
            text("UPDATE cases SET created_at = 'not-a-date' WHERE case_id = :id"),
            {"id": broken},
        )
        session.commit()
    finally:
        session.close()
    _stamp(old, NOW - timedelta(days=400))
    _arm()

    summary = run_retention_sweep(get_settings(), now=NOW)

    assert summary.skipped_ineligible == 1
    assert summary.deleted == 1
    # The DateTime processor cannot load this value, so the row is checked in SQL.
    session = SessionLocal()
    try:
        still = session.execute(
            text("SELECT created_at FROM cases WHERE case_id = :id"),
            {"id": broken},
        ).scalar_one()
    finally:
        session.close()
    assert still == "not-a-date"
    assert client.get(f"/api/v1/cases/{old}").status_code == 404
    skipped = [event for event in _retention_events() if event.action == "retention.skipped_ineligible"]
    assert len(skipped) == 1
    assert skipped[0].entity_id == broken
    assert skipped[0].detail == "timestamp_unusable"
    assert skipped[0].actor_role == RETENTION_SWEEP_ACTOR


def test_the_batch_is_bounded_and_ordered(client: TestClient) -> None:
    oldest = _case(client)
    middle = _case(client)
    newest_old = _case(client)
    _stamp(oldest, NOW - timedelta(days=90))
    _stamp(middle, NOW - timedelta(days=80))
    _stamp(newest_old, NOW - timedelta(days=70))
    _arm(batch=2)

    first = run_retention_sweep(get_settings(), now=NOW)
    assert first.examined == 2
    assert first.deleted == 2
    assert client.get(f"/api/v1/cases/{oldest}").status_code == 404
    assert client.get(f"/api/v1/cases/{middle}").status_code == 404
    assert client.get(f"/api/v1/cases/{newest_old}").status_code == 200

    second = run_retention_sweep(get_settings(), now=NOW)
    assert second.deleted == 1
    assert client.get(f"/api/v1/cases/{newest_old}").status_code == 404


# ── Deletion integration ─────────────────────────────────────────────────────


def test_the_sweep_calls_delete_case_without_recording_a_user_delete(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_id = _case(client)
    _stamp(case_id, NOW - timedelta(days=400))
    _arm()
    seen: list[tuple[str, bool]] = []
    original = CaseService.delete_case

    def wrapped(self, case_id: str, record_activity: bool = True):  # noqa: ANN001
        seen.append((case_id, record_activity))
        return original(self, case_id, record_activity=record_activity)

    monkeypatch.setattr(CaseService, "delete_case", wrapped)

    run_retention_sweep(get_settings(), now=NOW)

    assert seen == [(case_id, False)]
    assert not any(event.action == "case.deleted" for event in _events() if event.entity_id == case_id)


def test_related_rows_cascade_and_the_subject_remains(client: TestClient) -> None:
    case_id = _case(client)
    subject_id = client.post("/api/v1/subjects", json={"label": "RET-SUBJECT"}).json()["subject_id"]
    session = SessionLocal()
    try:
        case = session.get(CaseRecord, case_id)
        assert case is not None
        owner_id = case.user_id
        case.subject_id = subject_id
        case.created_at = NOW - timedelta(days=400)
        case.ingest_deidentification_json = '{"profile_id":"ingest-nifti-v1","state":"applied"}'
        job_id = str(uuid4())
        session.add(
            JobRecord(
                job_id=job_id,
                case_id=case_id,
                user_id=owner_id,
                job_type="predict",
                status="COMPLETED",
                inference_source="mock",
            )
        )
        session.add(
            ResultRecord(
                result_id=str(uuid4()),
                job_id=job_id,
                case_id=case_id,
                segmentation_path="jobs/secret/segmentation.nii.gz",
            )
        )
        session.add(
            CaseFileRecord(
                case_id=case_id,
                modality="t1",
                stored_relpath=f"cases/{case_id}/input/t1.nii.gz",
                original_filename="patient-secret.nii.gz",
                size_bytes=4,
            )
        )
        session.commit()
    finally:
        session.close()
    young = _case(client)
    session = SessionLocal()
    try:
        young_row = session.get(CaseRecord, young)
        assert young_row is not None
        young_row.ingest_deidentification_json = '{"state":"not_recorded"}'
        session.commit()
    finally:
        session.close()
    _arm()

    run_retention_sweep(get_settings(), now=NOW)

    session = SessionLocal()
    try:
        assert session.get(CaseRecord, case_id) is None
        assert session.get(JobRecord, job_id) is None
        assert session.query(ResultRecord).filter(ResultRecord.case_id == case_id).count() == 0
        assert session.query(CaseFileRecord).filter(CaseFileRecord.case_id == case_id).count() == 0
        assert session.get(type(young_row), young) is not None
        kept = session.get(CaseRecord, young)
        assert kept is not None
        assert kept.ingest_deidentification_json == '{"state":"not_recorded"}'
        from app.db.models import SubjectRecord

        assert session.get(SubjectRecord, subject_id) is not None
    finally:
        session.close()
    _assert_payloads_carry_no_file_or_patient_text(_retention_events())
    assert all("patient-secret" not in (event.detail or "") for event in _events())
    assert all("segmentation.nii.gz" not in (event.detail or "") for event in _events())


def test_a_queued_job_and_a_running_job_are_skipped(client: TestClient) -> None:
    queued = _case(client)
    running = _case(client)
    _stamp(queued, NOW - timedelta(days=400))
    _stamp(running, NOW - timedelta(days=400))
    session = SessionLocal()
    try:
        owner = session.get(CaseRecord, queued).user_id
        session.add(
            JobRecord(
                job_id=str(uuid4()),
                case_id=queued,
                user_id=owner,
                job_type="predict",
                status="QUEUED",
                inference_source="mock",
            )
        )
        session.add(
            JobRecord(
                job_id=str(uuid4()),
                case_id=running,
                user_id=owner,
                job_type="predict",
                status="RUNNING",
                inference_source="mock",
            )
        )
        session.commit()
    finally:
        session.close()
    queued_marker = _case_dir(queued) / "input" / "marker.bin"
    running_marker = _case_dir(running) / "input" / "marker.bin"
    queued_marker.write_bytes(b"q")
    running_marker.write_bytes(b"r")
    _arm()

    summary = run_retention_sweep(get_settings(), now=NOW)

    assert summary.deleted == 0
    assert summary.skipped_active_job == 2
    assert queued_marker.is_file()
    assert running_marker.is_file()
    assert client.get(f"/api/v1/cases/{queued}").status_code == 200
    assert client.get(f"/api/v1/cases/{running}").status_code == 200
    reasons = [event.detail for event in _retention_events() if event.action == "retention.skipped_active_job"]
    assert reasons == ["active_job", "active_job"]


def test_the_public_delete_route_stays_owner_scoped_and_refuses_an_active_job(
    client: TestClient, app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_id = _ready(client, tmp_path)
    other = TestClient(app)
    authenticate(other, email="other-retention@example.com")
    refused = other.delete(f"/api/v1/cases/{case_id}")
    assert refused.status_code == 404
    assert refused.json()["error"] == "CASE_NOT_FOUND"

    import asyncio

    from app.services import job_queue as job_queue_module

    async def never_runs(self, item):  # noqa: ANN001, ARG001
        await asyncio.sleep(0)

    monkeypatch.setattr(job_queue_module.JobQueue, "_execute_job", never_runs)
    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    assert client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "QUEUED"

    response = client.delete(f"/api/v1/cases/{case_id}")
    assert response.status_code == 409
    assert response.json()["error"] == "CASE_HAS_ACTIVE_JOB"
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 200

    paths = [getattr(route, "path", "") for route in app.routes]
    assert not any("retention" in path for path in paths)


def test_a_job_committed_under_the_guard_cannot_be_deleted_out_from_under_it(
    client: TestClient,
) -> None:
    case_id = _case(client)
    marker = _case_dir(case_id) / "input" / "marker.bin"
    marker.write_bytes(b"live")
    session = SessionLocal()
    try:
        owner = session.get(CaseRecord, case_id).user_id
    finally:
        session.close()
    settings = get_settings()
    holding = threading.Event()
    release = threading.Event()
    outcome: list[object] = []

    def submit() -> None:
        local = SessionLocal()
        try:
            with case_files_guard():
                holding.set()
                JobService(local, owner_id=owner).create_job(
                    case_id,
                    JobType.PREDICT,
                    inference_source="mock",
                )
                local.commit()
                assert release.wait(5)
        finally:
            local.close()

    def delete() -> None:
        assert holding.wait(5)
        local = SessionLocal()
        try:
            outcome.append(CaseService(local, settings, owner_id=owner).delete_case(case_id))
        except AppError as exc:
            outcome.append(exc)
        finally:
            local.close()

    starter = threading.Thread(target=submit)
    deleter = threading.Thread(target=delete)
    starter.start()
    deleter.start()
    assert holding.wait(5)
    time.sleep(0.05)
    release.set()
    starter.join(5)
    deleter.join(5)

    assert len(outcome) == 1
    assert isinstance(outcome[0], AppError)
    assert outcome[0].status_code == 409
    assert outcome[0].error == ErrorCode.CASE_HAS_ACTIVE_JOB
    assert marker.is_file()


def test_after_rows_commit_a_new_job_cannot_attach_before_files_are_removed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_id = _case(client)
    _stamp(case_id, NOW - timedelta(days=400))
    _arm()
    from app.api.v1.predict import _commit_queued_job

    observed: list[int] = []
    real = CaseStorage.delete_case

    def wrapped(self, target: str) -> bool:  # noqa: ANN001
        local = SessionLocal()
        try:
            owner = None
            with pytest.raises(AppError) as caught:
                CaseService(local, get_settings(), owner_id=owner).get_case(target)
            observed.append(caught.value.status_code)
        finally:
            local.close()
        return real(self, target)

    monkeypatch.setattr(CaseStorage, "delete_case", wrapped)

    summary = run_retention_sweep(get_settings(), now=NOW)

    assert summary.deleted == 1
    assert observed == [404]
    # The production submission path uses the same guard and the same lookup.
    local = SessionLocal()
    try:
        with pytest.raises(AppError) as missed:
            _commit_queued_job(
                local,
                CaseService(local, get_settings(), owner_id=None),
                JobService(local),
                case_id,
                JobType.PREDICT,
                inference_source="mock",
                model_version=None,
                require_ready=False,
            )
        assert missed.value.status_code == 404
    finally:
        local.close()


def test_one_case_failing_does_not_stop_the_sweep(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = _case(client)
    good = _case(client)
    _stamp(bad, NOW - timedelta(days=500))
    _stamp(good, NOW - timedelta(days=400))
    _arm()
    original = CaseService.delete_case

    def wrapped(self, case_id: str, record_activity: bool = True):  # noqa: ANN001
        if case_id == bad:
            raise RuntimeError("boom")
        return original(self, case_id, record_activity=record_activity)

    monkeypatch.setattr(CaseService, "delete_case", wrapped)

    summary = run_retention_sweep(get_settings(), now=NOW)

    assert summary.unexpected_failures == 1
    assert summary.deleted == 1
    assert client.get(f"/api/v1/cases/{bad}").status_code == 200
    assert client.get(f"/api/v1/cases/{good}").status_code == 404
    failed = [event for event in _retention_events() if event.action == "retention.case_failed"]
    assert len(failed) == 1
    assert failed[0].detail == "unexpected"
    assert failed[0].entity_id == bad

    monkeypatch.setattr(CaseService, "delete_case", original)
    _arm()
    again = run_retention_sweep(get_settings(), now=NOW)
    assert again.deleted == 1
    assert client.get(f"/api/v1/cases/{bad}").status_code == 404


def test_a_sweep_level_exception_is_logged_and_recorded(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _arm()

    def boom(session, settings, summary, *, now):  # noqa: ANN001, ARG001
        raise RuntimeError("database down")

    monkeypatch.setattr("app.services.retention._run_session", boom)
    with caplog.at_level(logging.ERROR):
        summary = run_retention_sweep(get_settings(), now=NOW)

    assert summary.enabled is True
    assert summary.unexpected_failures == 1
    assert any(record.message == "retention_sweep_failed" for record in caplog.records)
    failed = [event for event in _retention_events() if event.action == "retention.sweep_failed"]
    assert len(failed) == 1
    assert failed[0].actor_role == RETENTION_SWEEP_ACTOR
    assert failed[0].user_id is None
    assert failed[0].detail == "sweep_failed"


# ── Filesystem ───────────────────────────────────────────────────────────────


def test_rows_are_committed_before_the_directory_is_removed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_id = _case(client)
    _stamp(case_id, NOW - timedelta(days=400))
    marker = _case_dir(case_id) / "input" / "marker.bin"
    marker.write_bytes(b"bytes")
    _arm()
    real = CaseStorage.delete_case
    seen_gone: list[bool] = []

    def wrapped(self, target: str) -> bool:  # noqa: ANN001
        local = SessionLocal()
        try:
            seen_gone.append(local.get(CaseRecord, target) is None)
        finally:
            local.close()
        return real(self, target)

    monkeypatch.setattr(CaseStorage, "delete_case", wrapped)

    run_retention_sweep(get_settings(), now=NOW)

    assert seen_gone == [True]
    assert not marker.exists()


def test_a_missing_directory_still_deletes_the_rows(client: TestClient) -> None:
    case_id = _case(client)
    _stamp(case_id, NOW - timedelta(days=400))
    shutil.rmtree(_case_dir(case_id))
    _arm()

    summary = run_retention_sweep(get_settings(), now=NOW)

    assert summary.deleted == 1
    assert summary.files_orphaned == 0
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 404
    assert not any(event.action == "retention.files_orphaned" for event in _retention_events())


def test_a_filesystem_error_does_not_restore_rows_and_records_case_files_orphaned(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    case_id = _case(client)
    _stamp(case_id, NOW - timedelta(days=400))
    marker = _case_dir(case_id) / "input" / "marker.bin"
    marker.write_bytes(b"stuck")
    _arm()

    def explode(self, target: str) -> bool:  # noqa: ANN001, ARG001
        raise PermissionError("denied")

    monkeypatch.setattr(CaseStorage, "delete_case", explode)
    with caplog.at_level(logging.ERROR):
        summary = run_retention_sweep(get_settings(), now=NOW)

    assert summary.deleted == 1
    assert summary.files_orphaned == 1
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 404
    assert marker.is_file()
    assert any(record.message == "case_files_orphaned" for record in caplog.records)
    orphan = [event for event in _retention_events() if event.action == "retention.files_orphaned"]
    assert len(orphan) == 1
    assert orphan[0].detail == "case_files_orphaned"
    assert orphan[0].entity_id == case_id


def test_a_later_sweep_stays_safe_after_an_orphaned_directory(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    orphan = _case(client)
    other = _case(client)
    young = _case(client)
    _stamp(orphan, NOW - timedelta(days=500))
    _stamp(other, NOW - timedelta(days=400))
    young_marker = _case_dir(young) / "input" / "marker.bin"
    young_marker.write_bytes(b"young")
    orphan_dir = _case_dir(orphan)
    (orphan_dir / "input" / "marker.bin").write_bytes(b"orphan")
    _arm()
    real = CaseStorage.delete_case

    def explode_once(self, target: str) -> bool:  # noqa: ANN001
        if target == orphan:
            raise PermissionError("denied")
        return real(self, target)

    monkeypatch.setattr(CaseStorage, "delete_case", explode_once)
    first = run_retention_sweep(get_settings(), now=NOW)
    assert first.files_orphaned == 1
    assert first.deleted == 2
    assert orphan_dir.is_dir()
    assert client.get(f"/api/v1/cases/{orphan}").status_code == 404

    monkeypatch.setattr(CaseStorage, "delete_case", real)
    second = run_retention_sweep(get_settings(), now=NOW)

    assert second.deleted == 0
    assert second.unexpected_failures == 0
    assert young_marker.is_file()
    assert orphan_dir.is_dir()
    session = SessionLocal()
    try:
        assert session.get(CaseRecord, orphan) is None
    finally:
        session.close()


def test_symlink_escape_and_path_traversal_do_not_leave_the_upload_root(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _case(client)
    _stamp(case_id, NOW - timedelta(days=400))
    outside = tmp_path / "outside-keep"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    case_dir = _case_dir(case_id)
    relocated = tmp_path / "relocated-case"
    case_dir.rename(relocated)
    case_dir.symlink_to(outside, target_is_directory=True)
    _arm()

    summary = run_retention_sweep(get_settings(), now=NOW)

    assert summary.deleted == 0
    assert (outside / "keep.txt").read_text() == "keep"
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 200
    storage = CaseStorage(Path(get_settings().upload_dir))
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_text("sentinel")
    for identifier in ("..", "../..", "a/../../etc"):
        with pytest.raises(AppError):
            storage.delete_case(identifier)
    assert sentinel.read_text() == "sentinel"
    assert (outside / "keep.txt").read_text() == "keep"


def test_an_interior_symlink_is_removed_and_its_target_is_not(client: TestClient, tmp_path: Path) -> None:
    case_id = _case(client)
    _stamp(case_id, NOW - timedelta(days=400))
    target = tmp_path / "shared.txt"
    target.write_text("shared")
    link = _case_dir(case_id) / "input" / "alias"
    link.symlink_to(target)
    other = _case(client)
    other_marker = _case_dir(other) / "input" / "marker.bin"
    other_marker.write_bytes(b"other")
    _arm()

    run_retention_sweep(get_settings(), now=NOW)

    assert target.read_text() == "shared"
    assert not _case_dir(case_id).exists()
    assert other_marker.is_file()


# ── Activity ─────────────────────────────────────────────────────────────────


def test_every_sweep_action_is_an_activity_event_and_the_chain_still_verifies(
    client: TestClient,
) -> None:
    case_id = _case(client)
    _stamp(case_id, NOW - timedelta(days=400))
    _arm(days=30, batch=25)

    summary = run_retention_sweep(get_settings(), now=NOW)

    actions = [event.action for event in _retention_events()]
    assert actions[0] == "retention.sweep_started"
    assert "retention.case_deleted" in actions
    assert actions[-1] == "retention.sweep_completed"
    deleted = next(event for event in _retention_events() if event.action == "retention.case_deleted")
    assert deleted.actor_role == RETENTION_SWEEP_ACTOR
    assert deleted.entity_id == case_id
    assert deleted.entity_type == "case"
    assert deleted.detail == "jobs=0"
    assert deleted.user_id is not None
    started = next(event for event in _retention_events() if event.action == "retention.sweep_started")
    assert started.user_id is None
    assert started.entity_type == "retention"
    assert started.entity_id == summary.sweep_id
    assert "window_days=30" in (started.detail or "")
    assert "interval_seconds=3600" in (started.detail or "")
    _assert_payloads_carry_no_file_or_patient_text(_retention_events())

    listing = client.get("/api/v1/activity").json()
    listed = [event["action"] for event in listing["events"]]
    assert "retention.case_deleted" in listed
    assert "retention.sweep_started" not in listed
    role = next(event["actor_role"] for event in listing["events"] if event["action"] == "retention.case_deleted")
    assert role == RETENTION_SWEEP_ACTOR

    session = SessionLocal()
    try:
        verification = verify_chain(session)
    finally:
        session.close()
    assert verification.valid is True

    manual = _case(client)
    assert client.delete(f"/api/v1/cases/{manual}").status_code == 204
    body = client.get("/api/v1/activity", params={"entity_id": manual}).json()
    user_delete = next(event for event in body["events"] if event["action"] == "case.deleted")
    assert user_delete["actor_role"] == "researcher"


def test_another_account_does_not_see_the_sweep_event(client: TestClient, app) -> None:
    case_id = _case(client)
    _stamp(case_id, NOW - timedelta(days=400))
    _arm()
    run_retention_sweep(get_settings(), now=NOW)

    other = TestClient(app)
    authenticate(other, email="audit-other@example.com")
    listed = [event["action"] for event in other.get("/api/v1/activity").json()["events"]]
    assert "retention.case_deleted" not in listed


def test_sweep_logs_do_not_include_the_case_id(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    case_id = _case(client)
    _stamp(case_id, NOW - timedelta(days=400))
    _arm()
    with caplog.at_level(logging.INFO):
        run_retention_sweep(get_settings(), now=NOW)

    completed = [record for record in caplog.records if record.message == "retention_sweep_completed"]
    assert completed
    for record in completed:
        assert case_id not in record.message
        assert case_id not in str(getattr(record, "status", ""))


# ── Scheduler ────────────────────────────────────────────────────────────────


def _scheduler_settings(*, interval: float = 3600) -> SimpleNamespace:
    return SimpleNamespace(
        retention_sweep_enabled=True,
        retention_window_days=30,
        retention_sweep_active=True,
        retention_sweep_interval_seconds=interval,
        retention_sweep_batch_size=25,
    )


def test_the_scheduler_does_not_start_when_disabled(client: TestClient) -> None:
    assert client.app.state.retention_scheduler.started is False
    assert client.app.state.job_queue._worker_task is not None
    assert not client.app.state.job_queue._worker_task.done()


def test_the_scheduler_starts_when_enabled_and_shutdown_stops_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("DEV_OUTBOX_DIR", str(tmp_path / "outbox"))
    monkeypatch.setenv("EMAIL_PROVIDER", "console")
    monkeypatch.setenv("RETENTION_SWEEP_ENABLED", "true")
    monkeypatch.setenv("RETENTION_WINDOW_DAYS", "30")
    monkeypatch.setenv("RETENTION_SWEEP_INTERVAL_SECONDS", "3600")
    get_settings.cache_clear()
    from app.main import create_app

    application = create_app()
    with TestClient(application) as test_client:
        scheduler = test_client.app.state.retention_scheduler
        queue = test_client.app.state.job_queue
        assert scheduler.started is True
        assert queue._worker_task is not None and not queue._worker_task.done()
        assert test_client.get("/api/v1/health").status_code == 200
    assert scheduler.started is False
    assert queue._worker_task is None
    get_settings.cache_clear()


def test_enabled_without_a_window_does_not_start_the_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'scheduler.db'}")
    monkeypatch.setenv("DEV_OUTBOX_DIR", str(tmp_path / "outbox"))
    monkeypatch.setenv("EMAIL_PROVIDER", "console")
    monkeypatch.setenv("RETENTION_SWEEP_ENABLED", "true")
    monkeypatch.delenv("RETENTION_WINDOW_DAYS", raising=False)
    get_settings.cache_clear()
    from app.main import create_app

    application = create_app()
    with TestClient(application) as test_client:
        assert test_client.app.state.retention_scheduler.started is False
        assert test_client.get("/api/v1/health").status_code == 200
    get_settings.cache_clear()


def test_the_scheduler_waits_before_the_first_sweep_and_keeps_running_after_a_failure() -> None:
    calls = {"n": 0}

    def flaky(settings, now=None):  # noqa: ANN001, ARG001
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return SweepSummary(sweep_id="x", enabled=True)

    settings = _scheduler_settings(interval=0.05)
    scheduler = RetentionScheduler(settings)

    async def scenario() -> None:
        import app.services.retention as retention_module

        original = retention_module.run_retention_sweep
        retention_module.run_retention_sweep = flaky  # type: ignore[assignment]
        try:
            await scheduler.start()
            await asyncio.sleep(0.01)
            assert calls["n"] == 0
            await asyncio.sleep(0.4)
            assert calls["n"] >= 2
            started = time.monotonic()
            await scheduler.stop()
            assert time.monotonic() - started < 2
        finally:
            retention_module.run_retention_sweep = original  # type: ignore[assignment]
            if scheduler.started:
                await scheduler.stop()

    asyncio.run(scenario())
    assert not scheduler.started


def test_stop_waits_for_an_in_flight_sweep() -> None:
    started = threading.Event()
    release = threading.Event()

    def slow(settings, now=None):  # noqa: ANN001, ARG001
        started.set()
        assert release.wait(5)
        return SweepSummary(sweep_id="x", enabled=True)

    settings = _scheduler_settings(interval=0.01)
    scheduler = RetentionScheduler(settings)

    async def scenario() -> None:
        import app.services.retention as retention_module

        original = retention_module.run_retention_sweep
        retention_module.run_retention_sweep = slow  # type: ignore[assignment]
        try:
            await scheduler.start()
            assert await asyncio.to_thread(started.wait, 2)
            stop_task = asyncio.create_task(scheduler.stop())
            await asyncio.sleep(0.05)
            assert not stop_task.done()
            release.set()
            await asyncio.wait_for(stop_task, timeout=2)
        finally:
            retention_module.run_retention_sweep = original  # type: ignore[assignment]
            release.set()

    asyncio.run(scenario())
    assert not scheduler.started


def test_two_sweeps_cannot_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    started = threading.Event()
    release = threading.Event()
    calls = {"n": 0}

    def slow(settings, *, now=None):  # noqa: ANN001, ARG001
        calls["n"] += 1
        if calls["n"] == 1:
            started.set()
            assert release.wait(5)
        return SweepSummary(sweep_id="x", enabled=True)

    monkeypatch.setattr("app.services.retention._execute_sweep", slow)
    settings = _scheduler_settings()

    def first() -> None:
        run_retention_sweep(settings)  # type: ignore[arg-type]

    worker = threading.Thread(target=first)
    worker.start()
    assert started.wait(2)
    skipped = run_retention_sweep(settings)  # type: ignore[arg-type]
    assert skipped.overlap_skipped is True
    assert calls["n"] == 1
    release.set()
    worker.join(5)
    third = run_retention_sweep(settings)  # type: ignore[arg-type]
    assert third.overlap_skipped is False
    assert calls["n"] == 2
