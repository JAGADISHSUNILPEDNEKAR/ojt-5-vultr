from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])
    model_loaded: bool = Field(
        description="True only when a real inference implementation has loaded a checkpoint."
    )
    inference_source: str = Field(
        description="unavailable | mock | pytorch."
    )
    classifier_loaded: bool = Field(
        default=False,
        description=(
            "True only when a trained tumour-type classifier checkpoint has "
            "loaded. False is a normal state: classification is additive and "
            "segmentation is unaffected by it."
        ),
    )
    who_grade_loaded: bool = Field(
        default=False,
        description=(
            "True only when all three frozen WHO CNS grade checkpoints have "
            "been hash-verified and loaded. False is a normal state: the "
            "grade model is additive and both other pipelines are unaffected "
            "by it. A partial ensemble is never reported as loaded."
        ),
    )
    database: str = Field(
        default="ok",
        description="ok or error. PostgreSQL (or the configured database) answered.",
    )
    broker: str = Field(
        default="memory",
        description="ok, error, or memory. memory is the single-process stand-in.",
    )
    worker: str = Field(
        default="embedded",
        description="available, unavailable, or embedded. embedded means this process runs inference.",
    )
    gpu_concurrency_limit: int = Field(
        default=1,
        description="How many inference jobs may hold the accelerator. This is 1.",
    )


class ModelInfoResponse(BaseModel):
    checkpoint_id: str | None = None
    dataset_version: str | None = None
    trained_on_split: str | None = None
    headline_metrics: dict[str, float] | None = Field(
        default=None,
        description="Registered checkpoint metrics only. Null when no checkpoint is loaded.",
    )
    num_classes: int = 4
    input_modalities: list[str] = Field(default_factory=lambda: ["T1", "T1ce", "T2", "FLAIR"])
    model_loaded: bool
    inference_source: str
    model_version: str | None = None
    compat_fingerprint: str | None = Field(default=None, description="Model compatibility fingerprint")
    parameter_count: int | None = Field(default=None, description="Number of model parameters")
    backend: str | None = Field(default=None, description="Inference backend used")
    patch_size: list[int] | None = Field(default=None, description="Inference patch size")
    device: str | None = Field(default=None, description="Compute device used")
    message: str
    details: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Backend-reported provenance (architecture, checkpoint, device, "
            "patch geometry). Measured values only; absent for mock inference."
        ),
    )
    classification: dict[str, Any] | None = Field(
        default=None,
        description=(
            "The tumour-type classifier registered on this server: its task, "
            "class labels, checkpoint provenance and held-out test metrics. "
            "Reports model_loaded=false when no classifier is registered."
        ),
    )
    who_grade: dict[str, Any] | None = Field(
        default=None,
        description=(
            "The WHO CNS grade ensemble registered on this server: its "
            "binary grade-4 vs grade-2-3 task, the locked ROI / epoch / seeds "
            "/ threshold, checkpoint ids, limitations and held-out test "
            "metrics. Reports model_loaded=false when no grade model is "
            "registered."
        ),
    )
