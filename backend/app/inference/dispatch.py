"""Availability reported by an API process that does not load checkpoints.

The worker process loads the models after it holds the GPU lease. The API
still needs an inference source name so a queued job is labelled with the
backend that will run, and so a missing configuration is refused before
upload. ``model_loaded`` stays false here; ``/health`` reads the worker
heartbeat for the loaded flag when this process is not the worker.
"""

from __future__ import annotations

from pathlib import Path

from app.core.config import Settings
from app.inference.base import InferenceResult


class ConfiguredBackend:
    """Describes the configured backend without allocating accelerator memory."""

    synthetic = False
    model_loaded = False

    def __init__(self, settings: Settings) -> None:
        backend = (settings.inference_backend or "").strip().lower()
        if backend == "mock":
            self.inference_source = "mock"
            self.available = True
            self.model_version = None
            self.reason = "Mock inference is configured. The worker process runs it."
        elif backend == "pytorch" and settings.model_path:
            self.inference_source = "pytorch"
            self.available = True
            self.model_version = settings.model_version
            self.reason = "The trained model is configured. The worker process loads it."
        else:
            self.inference_source = "unavailable"
            self.available = False
            self.model_version = None
            self.reason = "Inference is not available on this server."

    def describe(self) -> dict[str, object]:
        return {
            "inference_source": self.inference_source,
            "model_loaded": False,
            "model_version": self.model_version,
            "message": self.reason,
        }

    def predict(
        self,
        case_dir: Path,
        output_dir: Path,
        case_id: str,
        *,
        has_ground_truth: bool = False,
    ) -> InferenceResult:
        raise RuntimeError("The API process does not run inference.")
