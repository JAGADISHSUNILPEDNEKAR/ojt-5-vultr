"""The classification boundary.

Separate from ``app/inference/base.py`` on purpose. Segmentation and
classification are two independent pipelines with different inputs, different
checkpoints and different failure modes; sharing one protocol would couple
their lifecycles and make "segmentation succeeded, classification failed" hard
to express.

Accessors mirror the segmentation ones so call sites read the same way, and
each falls back to the conservative answer for an implementation that omits
the attribute.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ClassificationService(Protocol):
    """Protocol for all tumour-type classification implementations."""

    def classify(
        self,
        *,
        case_dir: Path,
        segmentation_path: Path,
        case_id: str,
    ) -> dict[str, Any]:
        """Classify one segmented case.

        Returns the classification payload stored on the result. Raises
        ``ClassificationError`` (or a subclass) when this case cannot be
        classified — callers must treat that as non-fatal.
        """
        ...


def classifier_available(service: object) -> bool:
    """False when no classifier is registered or its checkpoint failed to load."""
    return bool(getattr(service, "available", False))


def classifier_model_loaded(service: object) -> bool:
    """True only when a real trained classifier checkpoint was loaded."""
    return bool(getattr(service, "model_loaded", False))


def classifier_model_version(service: object) -> str | None:
    version = getattr(service, "model_version", None)
    return str(version) if version else None


def describe_classifier(service: object) -> dict[str, Any]:
    describe = getattr(service, "describe", None)
    if callable(describe):
        described = describe()
        if isinstance(described, dict):
            return described
    return {}
