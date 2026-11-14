"""Process-wide guard between case deletion and job submission.

The deployment has one process and one inference worker. A retention sweep
and `DELETE /cases/{id}` both call `CaseService.delete_case`. Job submission
commits a QUEUED row and then hands the job to that worker, which reads the
case directory.

The active-job check is only safe if a job cannot be committed after the
check has decided the case is idle and before the case rows are committed.
This lock is that gap. It is not held across filesystem deletion: by the time
the directory is removed, the case row is already gone, so a new job cannot
attach to it. The worker never takes this lock. A QUEUED or RUNNING row,
whichever is visible once the lock is held, is still the 409 guard.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

_guard = threading.Lock()


@contextmanager
def case_files_guard() -> Iterator[None]:
    """Hold the deletion/submission guard for one critical section."""
    _guard.acquire()
    try:
        yield
    finally:
        _guard.release()
