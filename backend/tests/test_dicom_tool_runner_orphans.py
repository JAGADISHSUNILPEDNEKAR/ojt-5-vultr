"""A tool runner that dies (or finishes) while a child it spawned is still alive must not hang the
worker: _run returns as soon as the runner exits and kills the leftover process group.

Regression for 2026-11-20: CPU HD-BET was killed mid-prediction, an orphaned nnU-Net worker kept the
runner's stdout pipe open, and the DICOM job waited for the full tool timeout.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from app.dicom.contract import PREPROCESSING_TIMEOUT, SKULL_STRIPPING_FAILURE
from app.dicom.preprocess_engine import RESULT_MARKER, _run

RUNNER = """
import json, os, subprocess, sys
mode = json.loads(sys.stdin.read())["mode"]
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])   # inherits stdout
open(os.environ["HOME"] + "/grandchild.pid", "w").write(str(child.pid))
if mode == "ok":
    print("{marker}" + json.dumps({{"ok": True}}), flush=True)
    sys.exit(0)
if mode == "crash":
    sys.exit(3)
import time; time.sleep(120)
"""


def _script(tmp_path: Path) -> Path:
    path = tmp_path / "fake_runner.py"
    path.write_text(RUNNER.format(marker=RESULT_MARKER))
    return path


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _grandchild(tmp_path: Path) -> int:
    return int((tmp_path / "grandchild.pid").read_text())


def _call(tmp_path, monkeypatch, mode: str, timeout_s: int = 60):
    monkeypatch.setenv("HOME", str(tmp_path))
    started = time.monotonic()
    outcome = _run(Path(sys.executable), _script(tmp_path), {"mode": mode}, timeout_s, 1, SKULL_STRIPPING_FAILURE)
    return outcome, time.monotonic() - started


def _gone(pid: int) -> bool:
    for _ in range(50):
        if not _alive(pid):
            return True
        time.sleep(0.1)
    return False


def test_success_with_a_lingering_child_returns_promptly(tmp_path, monkeypatch):
    outcome, seconds = _call(tmp_path, monkeypatch, "ok")
    assert outcome.ok and seconds < 20
    assert _gone(_grandchild(tmp_path))


def test_crash_with_a_lingering_child_fails_promptly(tmp_path, monkeypatch):
    outcome, seconds = _call(tmp_path, monkeypatch, "crash")
    assert not outcome.ok and outcome.reason_code == SKULL_STRIPPING_FAILURE and seconds < 20
    assert "no result" in outcome.detail
    assert _gone(_grandchild(tmp_path))


def test_timeout_kills_the_whole_group(tmp_path, monkeypatch):
    outcome, seconds = _call(tmp_path, monkeypatch, "hang", timeout_s=3)
    assert not outcome.ok and outcome.reason_code == PREPROCESSING_TIMEOUT and seconds < 20
    assert _gone(_grandchild(tmp_path))
