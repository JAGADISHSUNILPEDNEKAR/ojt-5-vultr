"""Versioned schema upgrades.

``create_all`` creates missing tables and never alters an existing one.
Production upgrades go through this module. Each version runs once and is
recorded in ``schema_migrations``. Running it again is a no-op.

SQLite data is not copied here. That is ``python -m app.db.sqlite_to_postgres``,
and it is never invoked from application startup.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from app.db.base import Base

logger = logging.getLogger(__name__)

# Columns added after the first release. Applied only when missing. Nothing
# is dropped or rewritten. Historical audit hashes are not touched.
_ADDITIVE_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("cases", "user_id", "VARCHAR(36) REFERENCES users(id)"),
    ("jobs", "user_id", "VARCHAR(36) REFERENCES users(id)"),
    ("case_files", "content_sha256", "VARCHAR(64)"),
    ("cases", "subject_id", "VARCHAR(36) REFERENCES subjects(subject_id)"),
    ("cases", "study_date", "DATE"),
    ("cases", "timepoint_label", "VARCHAR(64)"),
    ("subjects", "radiotherapy_end_date", "DATE"),
    ("key_images", "window_p_low", "FLOAT"),
    ("key_images", "window_p_high", "FLOAT"),
    ("rano_assessments", "criteria_version", "VARCHAR(64)"),
    ("users", "role", "VARCHAR(32) NOT NULL DEFAULT 'researcher'"),
    ("activity_events", "actor_role", "VARCHAR(32)"),
    ("activity_events", "prev_hash", "VARCHAR(64)"),
    ("activity_events", "event_hash", "VARCHAR(64)"),
    ("activity_events", "request_id", "VARCHAR(64)"),
    ("activity_events", "outcome", "VARCHAR(16)"),
    ("cases", "ingest_deidentification_json", "TEXT"),
    ("jobs", "worker_id", "VARCHAR(64)"),
    ("jobs", "lease_token", "VARCHAR(64)"),
    ("jobs", "attempt", "INTEGER NOT NULL DEFAULT 0"),
    ("jobs", "execution_phase", "VARCHAR(32)"),
)

_VERSIONS = ("0001_baseline", "0002_queue_infrastructure", "0003_dicom_ingest")


def upgrade(engine: Engine) -> list[str]:
    """Apply any missing versions. Returns the versions applied this call."""
    _ensure_migrations_table(engine)
    applied = _applied_versions(engine)
    fresh: list[str] = []
    if "0001_baseline" not in applied:
        _migration_0001(engine)
        _stamp(engine, "0001_baseline")
        fresh.append("0001_baseline")
    if "0002_queue_infrastructure" not in applied:
        _migration_0002(engine)
        _stamp(engine, "0002_queue_infrastructure")
        fresh.append("0002_queue_infrastructure")
    if "0003_dicom_ingest" not in applied:
        _migration_0003(engine)
        _stamp(engine, "0003_dicom_ingest")
        fresh.append("0003_dicom_ingest")
    # Idempotent. A database that already applied 0002 still receives a
    # coordination row added after that version.
    _seed_coordination(engine)
    unknown = sorted(set(_applied_versions(engine)) - set(_VERSIONS))
    if unknown:
        logger.warning("schema_version_unknown", extra={"status": ",".join(unknown)})
    return fresh


def _ensure_migrations_table(engine: Engine) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version VARCHAR(64) PRIMARY KEY, "
                "applied_at VARCHAR(40) NOT NULL)"
            )
        )


def _applied_versions(engine: Engine) -> set[str]:
    with engine.connect() as connection:
        rows = connection.execute(text("SELECT version FROM schema_migrations")).all()
    return {str(row[0]) for row in rows}


def _stamp(engine: Engine, version: str) -> None:
    applied_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO schema_migrations (version, applied_at) "
                "VALUES (:version, :applied_at)"
            ),
            {"version": version, "applied_at": applied_at},
        )
    logger.info("schema_migration_applied", extra={"status": version})


def _migration_0001(engine: Engine) -> None:
    """Create any table the models describe that is not already present.

    An existing table is left alone, including a legacy SQLite file whose
    ``users`` and ``activity_events`` tables predate later columns. Those
    columns are added by 0002.
    """
    from app.auth import models as _auth_models  # noqa: F401
    from app.db import models as _models  # noqa: F401

    Base.metadata.create_all(engine)


def _migration_0002(engine: Engine) -> None:
    """Queue, lease, and worker tables, plus any column still missing."""
    from app.auth import models as _auth_models  # noqa: F401
    from app.db import models as _models  # noqa: F401

    Base.metadata.create_all(engine)
    _add_missing_columns(engine)
    _seed_coordination(engine)


def _migration_0003(engine: Engine) -> None:
    """DICOM study and preprocessing-run tables. Existing rows are not rewritten."""
    from app.auth import models as _auth_models  # noqa: F401
    from app.db import models as _models  # noqa: F401

    Base.metadata.create_all(engine)


def _datetime_type(engine: Engine) -> str:
    if engine.dialect.name == "postgresql":
        return "TIMESTAMP WITH TIME ZONE"
    return "DATETIME"


def _add_missing_columns(engine: Engine) -> None:
    inspector = inspect(engine)
    inspector.clear_cache()
    tables = set(inspector.get_table_names())
    statements: list[tuple[str, str]] = []
    for table, column, ddl in _ADDITIVE_COLUMNS:
        if table not in tables:
            continue
        existing = {col["name"] for col in inspector.get_columns(table)}
        if column in existing:
            continue
        statements.append((table, f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))
        statements.append(
            (table, f"CREATE INDEX IF NOT EXISTS ix_{table}_{column} ON {table} ({column})")
        )
    if "jobs" in tables:
        existing_jobs = {col["name"] for col in inspector.get_columns("jobs")}
        if "lease_expires_at" not in existing_jobs:
            ddl = _datetime_type(engine)
            statements.append(
                ("jobs", f"ALTER TABLE jobs ADD COLUMN lease_expires_at {ddl}")
            )
    if not statements:
        return
    with engine.begin() as connection:
        for table, statement in statements:
            connection.execute(text(statement))
            logger.warning("schema_column_added", extra={"status": f"{table}"})


def _seed_coordination(engine: Engine) -> None:
    with engine.begin() as connection:
        tables = set(inspect(engine).get_table_names())
        if "coordination_locks" in tables:
            for name in ("case_files", "job_recovery"):
                connection.execute(
                    text(
                        "INSERT INTO coordination_locks (name) "
                        "SELECT CAST(:name AS VARCHAR) WHERE NOT EXISTS "
                        "(SELECT 1 FROM coordination_locks WHERE name = CAST(:name AS VARCHAR))"
                    ),
                    {"name": name},
                )
        if "resource_leases" in tables:
            for name in ("gpu", "retention_sweep"):
                connection.execute(
                    text(
                        "INSERT INTO resource_leases (resource_name) "
                        "SELECT CAST(:name AS VARCHAR) WHERE NOT EXISTS "
                        "(SELECT 1 FROM resource_leases WHERE resource_name = CAST(:name AS VARCHAR))"
                    ),
                    {"name": name},
                )
