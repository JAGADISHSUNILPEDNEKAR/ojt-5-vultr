"""PostgreSQL integration. Skipped unless POSTGRES_TEST_URL is set.

The URL must point at an empty database this process may create tables in.
Example:

    POSTGRES_TEST_URL=postgresql+psycopg://mts:mts@127.0.0.1:54329/mts_test \\
        pytest tests/test_item19_postgres.py
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("psycopg")

POSTGRES_URL = os.environ.get("POSTGRES_TEST_URL", "").strip()
pytestmark = pytest.mark.skipif(not POSTGRES_URL, reason="POSTGRES_TEST_URL is not set")


def test_migrations_are_repeatable_and_constraints_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sqlalchemy import text

    from app.core.config import get_settings
    from app.db.models import CaseRecord, JobRecord
    from app.db.session import SessionLocal, configure_database
    from app.services.audit_chain import verify_chain
    from app.services.case_guard import case_files_guard

    monkeypatch.setenv("DATABASE_URL", POSTGRES_URL)
    get_settings.cache_clear()
    engine = configure_database(POSTGRES_URL)
    with engine.connect() as connection:
        names = {
            row[0]
            for row in connection.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
            )
        }
    assert {"cases", "jobs", "job_outbox", "resource_leases", "activity_events", "schema_migrations"} <= names

    # A second upgrade is a no-op and does not raise.
    configure_database(POSTGRES_URL)

    session = SessionLocal()
    try:
        case_id = str(uuid4())
        job_id = str(uuid4())
        moment = datetime.now(timezone.utc)
        session.add(
            CaseRecord(
                case_id=case_id,
                status="READY",
                has_ground_truth=False,
                total_bytes=4,
                ingest_deidentification_json='{"profile_id":"ingest-nifti-v1","profile_version":1}',
                created_at=moment,
            )
        )
        session.add(
            JobRecord(
                job_id=job_id,
                case_id=case_id,
                job_type="PREDICT",
                status="QUEUED",
                progress=0,
                inference_source="mock",
                created_at=moment,
            )
        )
        session.commit()
        stored = session.get(CaseRecord, case_id)
        assert stored.ingest_deidentification_json.startswith('{"profile_id"')
        assert stored.created_at is not None
        with pytest.raises(Exception):
            session.add(
                JobRecord(
                    job_id=str(uuid4()),
                    case_id=str(uuid4()),
                    job_type="PREDICT",
                    status="QUEUED",
                    progress=0,
                    inference_source="mock",
                )
            )
            session.commit()
        session.rollback()

        other = SessionLocal()
        try:
            with case_files_guard(session):
                session.execute(text("SELECT 1"))
                acquired = other.execute(text("SELECT pg_try_advisory_lock(190719)")).scalar()
                assert acquired is False
        finally:
            other.close()
        assert verify_chain(session).valid is True
    finally:
        session.close()
        # Leave the database usable for a retry of this module, but do not
        # drop it: the operator owns the server. Tests that need a clean
        # database should point POSTGRES_TEST_URL at a disposable one.
        get_settings.cache_clear()


def test_sqlite_rows_copy_without_rewriting_hashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copy_url = os.environ.get("POSTGRES_COPY_URL", "").strip()
    if not copy_url:
        pytest.skip("POSTGRES_COPY_URL is not set")
    from sqlalchemy import create_engine, text

    from app.auth.models import User
    from app.core.config import get_settings
    from app.db.models import CaseRecord
    from app.db.session import SessionLocal, configure_database
    from app.db.sqlite_to_postgres import MigrationError, migrate
    from app.services.activity import ActivityService
    from app.services.audit_chain import verify_chain

    source_path = tmp_path / "source.db"
    source_url = f"sqlite:///{source_path}"
    monkeypatch.setenv("DATABASE_URL", source_url)
    get_settings.cache_clear()
    configure_database(source_url)
    session = SessionLocal()
    try:
        user_id = str(uuid4())
        case_id = str(uuid4())
        provenance = '{"profile_id":"ingest-nifti-v1","profile_version":"1","status":"applied"}'
        session.add(
            User(
                id=user_id,
                full_name="Copy Researcher",
                email=f"{user_id}@example.com",
                password_hash="not-a-real-hash",
                role="researcher",
                is_active=True,
            )
        )
        session.add(
            CaseRecord(
                case_id=case_id,
                user_id=user_id,
                status="READY",
                has_ground_truth=False,
                total_bytes=12,
                ingest_deidentification_json=provenance,
            )
        )
        event = ActivityService(session, owner_id=user_id, actor_role="researcher").record(
            "case.created",
            entity_type="case",
            entity_id=case_id,
        )
        session.commit()
        original_hash = event.event_hash
        original_sequence = int(event.sequence)
    finally:
        session.close()

    before = source_path.read_bytes()
    counts = migrate(source_url, copy_url)
    assert source_path.read_bytes() == before
    assert counts["cases"] == 1
    assert counts["users"] == 1
    assert counts["activity_events"] >= 1

    engine = create_engine(copy_url)
    with engine.connect() as connection:
        case = connection.execute(
            text(
                "SELECT user_id, ingest_deidentification_json FROM cases WHERE case_id = :case_id"
            ),
            {"case_id": case_id},
        ).one()
        copied = connection.execute(
            text(
                "SELECT sequence, event_hash FROM activity_events WHERE sequence = :sequence"
            ),
            {"sequence": original_sequence},
        ).one()
    engine.dispose()
    assert case.user_id == user_id
    assert case.ingest_deidentification_json == provenance
    assert int(copied.sequence) == original_sequence
    assert copied.event_hash == original_hash

    from sqlalchemy.orm import Session

    pg = Session(create_engine(copy_url))
    try:
        report = verify_chain(pg)
        assert report.valid is True, report.reason
    finally:
        pg.close()

    with pytest.raises(MigrationError, match="already has"):
        migrate(source_url, copy_url)
    assert source_path.read_bytes() == before


def test_a_failed_copy_rolls_back_and_leaves_sqlite_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fail_url = os.environ.get("POSTGRES_COPY_FAIL_URL", "").strip()
    if not fail_url:
        pytest.skip("POSTGRES_COPY_FAIL_URL is not set")
    from sqlalchemy import create_engine, text

    from app.core.config import get_settings
    from app.db.models import CaseRecord
    from app.db.session import SessionLocal, configure_database
    from app.db.sqlite_to_postgres import MigrationError, migrate

    source_path = tmp_path / "source.db"
    source_url = f"sqlite:///{source_path}"
    monkeypatch.setenv("DATABASE_URL", source_url)
    get_settings.cache_clear()
    configure_database(source_url)
    session = SessionLocal()
    try:
        session.add(
            CaseRecord(
                case_id=str(uuid4()),
                status="READY",
                has_ground_truth=False,
                total_bytes=1,
            )
        )
        session.commit()
    finally:
        session.close()
    before = source_path.read_bytes()

    import app.db.sqlite_to_postgres as copy_mod

    original = copy_mod._verify_audit

    def explode(*_args, **_kwargs):
        raise MigrationError("injected failure before commit")

    monkeypatch.setattr(copy_mod, "_verify_audit", explode)
    try:
        with pytest.raises(MigrationError, match="injected failure"):
            migrate(source_url, fail_url)
    finally:
        monkeypatch.setattr(copy_mod, "_verify_audit", original)
    assert source_path.read_bytes() == before
    engine = create_engine(fail_url)
    with engine.connect() as connection:
        count = connection.execute(text("SELECT COUNT(*) FROM cases")).scalar_one()
    engine.dispose()
    assert int(count) == 0
    # The rolled-back database can be retried. A second attempt without the
    # injected failure is what an operator does after fixing the cause.
    counts = migrate(source_url, fail_url)
    assert counts["cases"] == 1
    assert source_path.read_bytes() == before
