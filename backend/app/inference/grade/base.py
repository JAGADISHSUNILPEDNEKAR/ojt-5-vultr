"""The WHO-grade boundary.

Separate from the segmentation and classification protocols on purpose: three
independent pipelines with different inputs, different checkpoints and
different failure modes. Sharing one protocol would couple their lifecycles
and make "segmentation succeeded, tumour type succeeded, grade failed" hard to
express.

Accessors mirror the classification ones so call sites read the same way, and
each falls back to the conservative answer for an implementation that omits
the attribute.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class WhoGradeProtocol(Protocol):
    """Protocol for all WHO CNS grade implementations."""

    def predict(
        self,
        *,
        case_dir: Path,
        segmentation_path: Path,
        case_id: str,
    ) -> dict[str, Any]:
        """Grade one segmented study.

        Returns the WHO-grade payload stored on the result. Raises
        ``WhoGradeError`` (or a subclass) when this study cannot be graded —
        callers must treat that as non-fatal.
        """
        ...


def who_grade_available(service: object) -> bool:
    """False when no grade model is registered or its checkpoints failed to load."""
    return bool(getattr(service, "available", False))


def who_grade_model_loaded(service: object) -> bool:
    """True only when all three frozen, hash-verified checkpoints are loaded."""
    return bool(getattr(service, "model_loaded", False))


def who_grade_model_version(service: object) -> str | None:
    version = getattr(service, "model_version", None)
    return str(version) if version else None


def describe_who_grade(service: object) -> dict[str, Any]:
    describe = getattr(service, "describe", None)
    if callable(describe):
        described = describe()
        if isinstance(described, dict):
            return described
    return {}
