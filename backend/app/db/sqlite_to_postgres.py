"""Copy an existing SQLite database into PostgreSQL.

The source file is opened read-only and is never deleted or overwritten.
The target schema must already be empty of application rows (seeds for the
coordination tables are replaced only when the source has those tables).
The copy runs in one PostgreSQL transaction. A failure rolls that
transaction back, leaves the source untouched, and can be retried against
the same empty target.

Historical audit hashes are copied. They are not recomputed.

    python -m app.db.sqlite_to_postgres \\
        --source sqlite:////data/app.db \\
        --target postgresql+psycopg://USER:PASSWORD@HOST:5432/DB
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine, func, inspect, select, text
from sqlalchemy.engine import Connection, Engine

from app.db.base import Base
from app.db.migrate import upgrade
from app.db.session import normalize_database_url


class MigrationError(RuntimeError):
    """The copy did not finish. The source database was not modified."""


# Rows created by schema setup. Replaced from the source when the source has
# the table; otherwise left in place so a fresh PostgreSQL database still has
# its gpu lease row.
_SEED_TABLES = frozenset({"coordination_locks", "resource_leases"})

_SERIAL_TABLES = (
    "activity_events",
    "reader_measurements",
    "key_images",
    "slice_captures",
)


def migrate(source_url: str, target_url: str) -> dict[str, int]:
    """Copy every mapped table. Returns source row counts, which match the target."""
    source_url = _require_sqlite(source_url)
    target_url = _require_postgres(target_url)
    source_path = _sqlite_path(source_url)
    if not source_path.is_file():
        raise MigrationError(f"SQLite source does not exist: {source_path}")

    from app.auth import models as _auth_models  # noqa: F401
    from app.db import models as _models  # noqa: F401

    source = _readonly_sqlite(source_path)
    target = create_engine(target_url, future=True, pool_pre_ping=True)
    try:
        upgrade(target)
        source_tables = set(inspect(source).get_table_names())
        _refuse_nonempty_target(target, source_tables)
        counts = _copy(source, target, source_tables)
        _assert_source_unchanged(source, counts)
        return counts
    finally:
        source.dispose()
        target.dispose()


def _readonly_sqlite(path: Path) -> Engine:
    """Open the source so this process cannot write it."""
    import sqlite3

    def connect() -> sqlite3.Connection:
        return sqlite3.connect(f"file:{path}?mode=ro", uri=True)

    return create_engine("sqlite://", creator=connect, future=True)


def _require_sqlite(url: str) -> str:
    if not url.startswith("sqlite:"):
        raise MigrationError("The source must be a sqlite: URL. It was not modified.")
    return url


def _require_postgres(url: str) -> str:
    normalized = normalize_database_url(url)
    if not normalized.startswith("postgresql"):
        raise MigrationError("The target must be a PostgreSQL URL. The source was not modified.")
    return normalized


def _sqlite_path(url: str) -> Path:
    raw = url.split("sqlite:///", 1)[-1]
    return Path(raw)


def _refuse_nonempty_target(engine: Engine, source_tables: set[str]) -> None:
    """Refuse when a previous copy left application rows behind.

    Seed tables are allowed to hold the rows ``upgrade`` inserts. Any other
    mapped table must be empty so a retry cannot mix two copies.
    """
    with engine.connect() as connection:
        for table in Base.metadata.sorted_tables:
            if table.name not in source_tables:
                continue
            if table.name in _SEED_TABLES:
                continue
            count = connection.execute(select(func.count()).select_from(table)).scalar_one()
            if int(count) > 0:
                raise MigrationError(
                    f"Target table {table.name} already has {count} rows. "
                    "Use a fresh database or truncate it, then retry. "
                    "The SQLite source was not modified."
                )


def _copy(source: Engine, target: Engine, source_tables: set[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    try:
        with target.begin() as target_conn:
            with source.connect() as source_conn:
                for table in Base.metadata.sorted_tables:
                    if table.name not in source_tables:
                        continue
                    if table.name in _SEED_TABLES:
                        target_conn.execute(table.delete())
                    rows = source_conn.execute(select(table)).mappings().all()
                    payload = [_normalize_row(table, row) for row in rows]
                    if payload:
                        target_conn.execute(table.insert(), payload)
                    counts[table.name] = len(payload)
                _verify_counts(source_conn, target_conn, counts)
                _verify_audit(source_conn, target_conn)
    except MigrationError:
        raise
    except Exception as exc:
        raise MigrationError(
            "PostgreSQL copy failed and was rolled back. "
            f"The SQLite source was not modified. {type(exc).__name__}: {exc}"
        ) from exc
    _reset_sequences(target)
    return counts


def _normalize_row(table, row) -> dict:
    item = {}
    for column in table.columns:
        value = row[column.name]
        if isinstance(value, datetime) and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        item[column.name] = value
    return item


def _verify_counts(source: Connection, target: Connection, copied: dict[str, int]) -> None:
    for name, expected in copied.items():
        table = Base.metadata.tables[name]
        source_count = int(source.execute(select(func.count()).select_from(table)).scalar_one())
        target_count = int(target.execute(select(func.count()).select_from(table)).scalar_one())
        if source_count != expected or target_count != expected:
            raise MigrationError(
                f"Row count mismatch for {name}: "
                f"source={source_count} copied={expected} target={target_count}. "
                "The copy was rolled back. The SQLite source was not modified."
            )


def _verify_audit(source: Connection, target: Connection) -> None:
    """Confirm copied hashes match the source and still verify. Hashes are not rewritten."""
    if "activity_events" not in Base.metadata.tables:
        return
    source_rows = source.execute(
        text(
            "SELECT sequence, event_hash, prev_hash FROM activity_events ORDER BY sequence"
        )
    ).all()
    target_rows = target.execute(
        text(
            "SELECT sequence, event_hash, prev_hash FROM activity_events ORDER BY sequence"
        )
    ).all()
    if not source_rows:
        return
    if list(source_rows) != list(target_rows):
        raise MigrationError(
            "Audit event hashes or sequence values changed during copy. "
            "The copy was rolled back. The SQLite source was not modified."
        )
    from sqlalchemy.orm import Session

    from app.services.audit_chain import verify_chain

    session = Session(bind=target)
    try:
        report = verify_chain(session)
    finally:
        session.close()
    if not report.valid:
        raise MigrationError(
            "Copied audit chain does not verify "
            f"({report.reason}). Hashes were not rewritten. "
            "The copy was rolled back. The SQLite source was not modified."
        )


def _reset_sequences(engine: Engine) -> None:
    """Point serial sequences at the copied maximum so the next insert does not collide."""
    with engine.begin() as connection:
        for table in _SERIAL_TABLES:
            if table not in Base.metadata.tables:
                continue
            pk = list(Base.metadata.tables[table].primary_key.columns)[0].name
            sequence = connection.execute(
                text("SELECT pg_get_serial_sequence(:table, :column)"),
                {"table": table, "column": pk},
            ).scalar()
            if not sequence:
                continue
            connection.execute(
                text(
                    "SELECT setval(CAST(:sequence AS regclass), "
                    "GREATEST(COALESCE((SELECT MAX(" + pk + ") FROM " + table + "), 1), 1), "
                    "true)"
                ),
                {"sequence": sequence},
            )


def _assert_source_unchanged(source: Engine, counts: dict[str, int]) -> None:
    with source.connect() as connection:
        for name, expected in counts.items():
            table = Base.metadata.tables[name]
            found = int(connection.execute(select(func.count()).select_from(table)).scalar_one())
            if found != expected:
                raise MigrationError(
                    f"SQLite source table {name} changed during the copy "
                    f"(expected {expected}, found {found}). The target transaction "
                    "already committed; do not rerun until the target is inspected."
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Copy SQLite application data into PostgreSQL.")
    parser.add_argument("--source", required=True, help="sqlite:/// path to the existing database")
    parser.add_argument("--target", required=True, help="PostgreSQL URL. This database receives the copy.")
    args = parser.parse_args(argv)
    try:
        counts = migrate(args.source, args.target)
    except MigrationError as exc:
        print(f"migration failed: {exc}", file=sys.stderr)
        return 1
    print("migration completed")
    for name in sorted(counts):
        print(f"  {name}: {counts[name]}")
    print("source database was not deleted")
    print("audit hashes were copied, not regenerated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
