"""systemic_failure_stop_rule (SFR-1 version 2; F-3 options D-A1-a to D-A8-a; DD-16): how an evaluation run meets an error.

- **Classification:** checked in the order C5, C3, C2, C4, C1, C6; the first class that fits applies.
  - C5 (external): an interrupt or exit signal, or the session ending.
  - C3 (implementation): TypeError, AttributeError, NameError, ImportError, NotImplementedError, AssertionError, SyntaxError.
  - C2 (systemic runtime): an accelerator or runtime fault other than out-of-memory (the markers below), or a host MemoryError.
  - C4 (case inference): GPU out-of-memory raised by inference on one case-condition, and nothing else.
  - C1 (data path): any other error while reading or verifying a case, degrading, preprocessing, validating or writing.
  - C6 (unclassified): anything else.
- **Retry:** only C4, once, on identical inputs after the GPU cache is freed. A second out-of-memory is C2. Nothing is scored.
- **Stops:** C1, C2, C3, C5 and C6 stop the run at once (T1). After each case-condition, T5 checks whether recovered
  out-of-memory retries now exceed 1% of the planned case-conditions. T2 to T4 count *scored* C4 failures; this pipeline
  scores none (D-A2-a), so they cannot fire.
- **A stopped run** is FAILED. Its stop record and its partial rows are written sealed, as one verified pair whose manifest
  says STOPPED, under incomplete/, never under per_case/ or detectors/. The results reader refuses a STOPPED manifest.
"""

from __future__ import annotations

import hashlib
import re

import torch

CLASS_ORDER = ("C5", "C3", "C2", "C4", "C1", "C6")
C3_TYPES = (TypeError, AttributeError, NameError, ImportError, NotImplementedError, AssertionError, SyntaxError)
C2_MARKERS = ("CUDA error", "CUBLAS_STATUS", "CUDNN_STATUS", "device-side assert", "illegal memory access", "NCCL error")
DATA_STAGES = ("read", "verify", "degrade", "preprocess", "validate", "write")
INFERENCE_STAGE = "inference"
STAGES = (*DATA_STAGES, INFERENCE_STAGE)
STOP_CLASSES = ("C1", "C2", "C3", "C5", "C6")
T5_FRACTION = 0.01
STATUS_STOPPED = "STOPPED"
_CASE_ID = re.compile(r"BraTS[-_A-Za-z0-9]*\d{5}[-_0-9]*")
_PATH = re.compile(r"(?:/[^\s'\"]+)+")


class SecondOutOfMemory(RuntimeError):
    """A C4 retry ran out of memory again: C2 under D-A2-a."""


def is_out_of_memory(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def classify(exc: BaseException, stage: str) -> str:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    if not isinstance(exc, Exception):
        return "C5"
    if isinstance(exc, C3_TYPES):
        return "C3"
    if isinstance(exc, (MemoryError, SecondOutOfMemory)) or (not is_out_of_memory(exc) and any(m in str(exc) for m in C2_MARKERS)):
        return "C2"
    if stage == INFERENCE_STAGE and is_out_of_memory(exc):
        return "C4"
    if stage in DATA_STAGES:
        return "C1"
    return "C6"


def run_with_retry(call, *, free_memory=None):
    """(result, attempts): `call()` once; a C4 error retries it once after `free_memory()`; anything else propagates."""
    try:
        return call(), 1
    except Exception as exc:  # noqa: BLE001 - classified here, re-raised unless it is C4
        if classify(exc, INFERENCE_STAGE) != "C4":
            raise
    (free_memory or _empty_cuda_cache)()
    try:
        return call(), 2
    except Exception as exc:  # noqa: BLE001
        if is_out_of_memory(exc):
            raise SecondOutOfMemory("out-of-memory again on the retry") from exc
        raise


def _empty_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def t5_fired(n_recovered: int, n_planned: int) -> bool:
    return n_planned > 0 and n_recovered > T5_FRACTION * n_planned


def masked_message(exc: BaseException) -> tuple[str, str]:
    """(message with case IDs and paths masked, SHA-256 of the unmasked message)."""
    raw = str(exc)
    return _PATH.sub("<path>", _CASE_ID.sub("<case>", raw))[:500], hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()


def stop_record(exc: BaseException | None, *, stage: str, trigger: str, case_index, condition_id, counts: dict, cls: str | None = None) -> dict:
    message, digest = masked_message(exc) if exc is not None else ("", None)
    klass = cls or classify(exc, stage)
    return {"status": STATUS_STOPPED, "class": klass, "trigger": trigger, "stage": stage, "case_index": case_index,
            "condition_id": condition_id, "exception_type": type(exc).__name__ if exc is not None else None,
            "message_masked": message, "message_sha256": digest, "counts": counts}
