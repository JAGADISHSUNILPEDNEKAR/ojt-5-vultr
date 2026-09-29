"""Placeholder for a classifier that is not registered or could not load.

Classification is an ADDITIVE feature: a server with no classifier checkpoint
is a fully functional segmentation server. So, unlike the segmentation
backend, an unavailable classifier is not an error state — it is the default
state, and the only requirement is that it says so rather than inventing a
prediction.

Every result produced on such a server carries
``classification.status = "not_available"`` with this service's ``reason`` as
the message, and no prediction object at all.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

NOT_REGISTERED_REASON = (
    "No tumour-type classifier is registered on this server, so classification "
    "was not run. Segmentation, measurements and visualisation are unaffected."
)


class ClassifierUnavailableError(RuntimeError):
    """Raised if a job somehow reaches an unavailable classifier."""


class UnavailableClassificationService:
    """Conforms to the ClassificationService protocol; always refuses."""

    classifier_source = "unavailable"
    synthetic = False
    model_loaded = False
    available = False
    model_version = None

    def __init__(self, reason: str | None = None, detail: str | None = None) -> None:
        # `reason` is client-facing and must stay free of filesystem paths.
        # `detail` is the operator diagnostic: logged, never returned over HTTP.
        self.reason = reason or NOT_REGISTERED_REASON
        self.detail = detail or self.reason

    def describe(self) -> dict[str, Any]:
        return {
            "classifier_source": self.classifier_source,
            "model_loaded": False,
            "model_version": None,
            "checkpoint_id": None,
            "task": "tumour type (3-way): meningioma / glioma / pituitary",
            "who_grade": "not_implemented",
            "benign_malignant": "not_implemented",
            "message": self.reason,
        }

    def classify(
        self,
        *,
        case_dir: Path,
        segmentation_path: Path,
        case_id: str,
    ) -> dict[str, Any]:
        raise ClassifierUnavailableError(self.reason)
