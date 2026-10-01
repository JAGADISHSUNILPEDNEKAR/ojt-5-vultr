"""Placeholder for a WHO-grade ensemble that is not registered or could not load.

WHO-grade prediction is an ADDITIVE feature, exactly like tumour-type
classification: a server with no grade checkpoints is a fully functional
segmentation-and-classification server. So an unavailable grade model is not
an error state — it is the default state, and the only requirement is that it
says so rather than inventing a grade.

There is deliberately no mock. A synthetic segmentation is a recognisable
geometric shape that a viewer can see is fake; a synthetic
"WHO CNS Grade 4 — 91%" is indistinguishable from a real prediction on screen,
and this one carries more weight than most. The only two states are "the
locked three-model ensemble graded this study" and "no grade was produced".
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.inference.grade.config import (
    GRADE_GROUP_2_3,
    GRADE_GROUP_4,
    GRADE_GROUP_DISPLAY,
    TASK_DESCRIPTION,
    WHO_GRADE_MODEL_VERSION,
)

NOT_REGISTERED_REASON = (
    "No WHO CNS grade model is registered on this server, so no grade was "
    "predicted. Segmentation, tumour-type classification, measurements and "
    "visualisation are unaffected."
)


class WhoGradeUnavailableError(RuntimeError):
    """Raised if a job somehow reaches an unavailable WHO-grade service."""


class UnavailableWhoGradeService:
    """Conforms to the WhoGradeService surface; always refuses."""

    grade_source = "unavailable"
    synthetic = False
    model_loaded = False
    available = False
    model_version = WHO_GRADE_MODEL_VERSION
    ensemble_size = 0
    device = None

    def __init__(self, reason: str | None = None, detail: str | None = None) -> None:
        # `reason` is client-facing and must stay free of filesystem paths.
        # `detail` is the operator diagnostic: logged, never returned over HTTP.
        self.reason = reason or NOT_REGISTERED_REASON
        self.detail = detail or self.reason

    def describe(self) -> dict[str, Any]:
        return {
            "grade_source": self.grade_source,
            "model_loaded": False,
            "model_version": None,
            "task": TASK_DESCRIPTION,
            "grade_groups": [
                GRADE_GROUP_DISPLAY[GRADE_GROUP_4],
                GRADE_GROUP_DISPLAY[GRADE_GROUP_2_3],
            ],
            "checkpoint_ids": {},
            "ensemble_size": 0,
            "device": None,
            "message": self.reason,
        }

    def predict(
        self,
        *,
        case_dir: Path,
        segmentation_path: Path,
        case_id: str,
    ) -> dict[str, Any]:
        raise WhoGradeUnavailableError(self.reason)
