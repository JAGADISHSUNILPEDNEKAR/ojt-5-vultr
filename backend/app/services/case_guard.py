"""Guard between case deletion and job submission.

Job submission and `CaseService.delete_case` take this guard and commit
inside it. A job cannot become QUEUED after the deletion check has decided
the case is idle and before the case rows are committed.

On PostgreSQL the guard is a transaction-scoped advisory lock, so two API
processes exclude each other. On SQLite the same critical section updates
`coordination_locks` (a write lock held until commit) and also takes the
process lock the single-process tests already use. The lock is not held
while files are removed. The worker does not take it: a QUEUED or RUNNING
row is still the 409.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# Stable 31-bit key. Not a secret.
_CASE_FILES_ADVISORY_KEY = 190719

_guard = threading.Lock()


@contextmanager
def case_files_guard(session: Session | None = None) -> Iterator[None]:
    """Hold the deletion/submission guard for one critical section."""
    _guard.acquire()
    try:
        if session is not None:
            _lock_database(session)
        yield
    finally:
        _guard.release()


def _lock_database(session: Session) -> None:
    bind = session.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        session.execute(
            text("SELECT pg_advisory_xact_lock(:key)"),
            {"key": _CASE_FILES_ADVISORY_KEY},
        )
        return
    result = session.execute(
        text("UPDATE coordination_locks SET name = name WHERE name = :name"),
        {"name": "case_files"},
    )
    if result.rowcount != 1:
        logger.error("case_files_lock_missing", extra={"reason": "coordination_locks"})
