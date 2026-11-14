from collections.abc import Generator

import logging

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.errors import AppError
from app.db.base import Base
from app.db import models as _models  # noqa: F401 — register metadata
from app.auth import models as _auth_models  # noqa: F401 — register metadata

logger = logging.getLogger(__name__)

# Columns added after the first release. The project has no migration
# framework; `create_all` creates missing TABLES but never alters existing
# ones, so these additive, nullable columns are applied idempotently at
# startup. Nothing is ever dropped or rewritten.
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
)

_engine: Engine | None = None
SessionLocal = sessionmaker(autocommit=False, autoflush=False, class_=Session)


def configure_database(database_url: str) -> Engine:
    global _engine
    if _engine is not None:
        _engine.dispose()

    connect_args = {}
    if database_url.startswith("sqlite"):
        # timeout is sqlite3's busy wait, in seconds. Chain appends take a
        # write lock on audit_chain_head; a second writer waits instead of
        # forking the chain. The lock is the application's, not an assumption
        # that SQLite's default isolation supplies it.
        connect_args = {"check_same_thread": False, "timeout": 30}

    _engine = create_engine(database_url, connect_args=connect_args, future=True)
    SessionLocal.configure(bind=_engine)
    Base.metadata.create_all(_engine)
    _apply_additive_columns(_engine)
    from app.services.audit_chain import ensure_audit_chain

    ensure_audit_chain(_engine)
    return _engine


def _apply_additive_columns(engine: Engine) -> None:
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    with engine.begin() as connection:
        for table, column, ddl in _ADDITIVE_COLUMNS:
            if table not in tables:
                continue
            existing = {col["name"] for col in inspector.get_columns(table)}
            if column in existing:
                continue
            connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))
            connection.execute(
                text(f"CREATE INDEX IF NOT EXISTS ix_{table}_{column} ON {table} ({column})")
            )
            logger.warning("schema_column_added", extra={"status": f"{table}.{column}"})


def get_session() -> Generator[Session, None, None]:
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except AppError:
        session.commit()
        raise
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
