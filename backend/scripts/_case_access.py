"""Locked-hold-out guard for maintenance scripts that read local BraTS 2021 cases (Item 20G, F-2).

These scripts are diagnostics and reference builders, not authorised training or
evaluation entry points. They still must not read a locked hold-out case, or an
identifier whose relationship to the hold-out is unknown, without the same
decision the training and evaluation pipeline makes. Every BraTS 2021 case a
script is about to open is passed to `ml.eval.runs.check_case_access` first.
A refusal stops the script before any image is read.

The decision is logged as counts and hashes (never case IDs) to, in order:
`$PAPER_ACCESS_LOG_DIR`, `$PAPER_RESULTS_ROOT/access_logs`, or
`~/.ojt5_access_logs`, always outside the repository.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

COHORT_LABEL = "maintenance-script (not an evaluation path)"


def access_log_path(script: str) -> Path:
    if os.environ.get("PAPER_ACCESS_LOG_DIR"):
        base = Path(os.environ["PAPER_ACCESS_LOG_DIR"]).expanduser()
    elif os.environ.get("PAPER_RESULTS_ROOT"):
        base = Path(os.environ["PAPER_RESULTS_ROOT"]).expanduser() / "access_logs"
    else:
        base = Path.home() / ".ojt5_access_logs"
    return base / f"{script}.jsonl"


def guard_cases(case_ids, *, purpose: str, script: str) -> dict:
    """Allow the read only if `check_case_access` allows it; otherwise exit before any image is opened."""
    from ml.eval.runs import AccessDenied, check_case_access

    try:
        return check_case_access(list(case_ids), purpose=purpose, log_path=access_log_path(script),
                                 cohort_label=COHORT_LABEL, script=f"backend/scripts/{script}.py")
    except AccessDenied as exc:
        raise SystemExit(f"access refused ({script}): {exc}") from None
