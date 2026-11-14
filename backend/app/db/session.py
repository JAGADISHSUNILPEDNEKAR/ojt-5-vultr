from collections.abc import Generator

import logging

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.errors import AppError
from app.db.migrate import upgrade
from app.db import models as _models  # noqa: F401 — register metadata
from app.auth import models as _auth_models  # noqa: F401 — register metadata

logger = logging.getLogger(__name__)

_engine: Engine | None = None
SessionLocal = sessionmaker(autocommit=False, autoflush=False, class_=Session)


def normalize_database_url(database_url: str) -> str:
    """Use the psycopg v3 driver for PostgreSQL URLs."""
    if database_url.startswith("postgres://"):
        database_url = "postgresql://" + database_url[len("postgres://") :]
    if database_url.startswith("postgresql://"):
        return "postgresql+psycopg://" + database_url[len("postgresql://") :]
    if database_url.startswith("postgresql+psycopg2://"):
        return "postgresql+psycopg://" + database_url[len("postgresql+psycopg2://") :]
    return database_url


def configure_database(database_url: str) -> Engine:
    global _engine
    database_url = normalize_database_url(database_url)
    if _engine is not None:
        _engine.dispose()

    connect_args = {}
    engine_kwargs: dict = {"future": True, "pool_pre_ping": True}
    if database_url.startswith("sqlite"):
        # timeout is sqlite3's busy wait, in seconds. Chain appends take a
        # write lock on audit_chain_head; a second writer waits instead of
        # forking the chain. The lock is the application's, not an assumption
        # that SQLite's default isolation supplies it.
        connect_args = {"check_same_thread": False, "timeout": 30}
        engine_kwargs["connect_args"] = connect_args
    else:
        engine_kwargs["pool_size"] = 5
        engine_kwargs["max_overflow"] = 10

    _engine = create_engine(database_url, **engine_kwargs)
    SessionLocal.configure(bind=_engine)
    upgrade(_engine)
    from app.services.audit_chain import ensure_audit_chain

    ensure_audit_chain(_engine)
    return _engine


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
