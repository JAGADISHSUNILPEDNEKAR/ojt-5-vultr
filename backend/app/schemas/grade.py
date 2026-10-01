"""API schemas for the WHO CNS grade-group result.

Design rules these types enforce structurally, not by convention:

* ``status`` is required and is the FIRST thing a client reads. A grade is
  present only when ``status == "completed"``; every other status carries
  ``grade_group = None`` and no probability at all, so there is no shape in
  which a client can render a grade that no model produced.
* The outcome is a GROUP, never a single grade number: ``grade_group`` is
  ``"4"`` or ``"2-3"`` and nothing else. The model was trained on grade 2 and
  grade 3 as one class, so a schema that admitted ``"2"`` or ``"3"`` would
  invite a client to split a distinction the model cannot make.
* The probability field is named ``probability_grade_4``, not ``confidence``.
  It is the model's uncalibrated output (Brier 0.0783, ECE 0.0621, no
  post-hoc calibration), and ``confidence`` reads as a calibrated statement
  about this patient.
* ``limitations`` is a required list rather than prose a client may omit.
  Specificity on the grade 2-3 group is 0.474; that is not a footnote.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

WhoGradeStatus = Literal[
    "completed",       # the locked three-model ensemble graded this study
    "not_available",   # no grade model is registered / loaded on this server
    "failed",          # a grade model is loaded but this study could not be graded
    "not_applicable",  # the segmentation holds no region the locked rule can score
]

#: The only two outcomes. Not "2", not "3" — the model cannot tell them apart.
GradeGroup = Literal["4", "2-3"]


class WhoGradePerModel(BaseModel):
    """One ensemble member's patient probability. Diagnostic, never the headline."""

    seed: int
    probability_grade_4: float = Field(ge=0.0, le=1.0)
    checkpoint_id: str | None = None


class WhoGradePerSlice(BaseModel):
    """One scored axial slice. Diagnostic: the prediction is patient level."""

    slice_index: int
    probability_grade_4: float = Field(ge=0.0, le=1.0)


class WhoGradeProvenance(BaseModel):
    """Where a grade came from. Every field is measured or locked, never guessed.

    This is the record that makes an inference reproducible: the exact ROI
    geometry, the exact slices, the exact ensemble and the exact decision
    rule. Checkpoint identity appears as a 12-char prefix only — the full
    SHA-256 digests are an operator audit record and stay in the logs.
    """

    model_version: str | None = None
    phase: str | None = None
    experiment: str | None = None
    architecture: str | None = None
    task: str | None = None
    grading_edition: str | None = None
    dataset_version: str | None = None
    dataset_doi: str | None = None
    dataset_license: str | None = None
    preprocessing: str | None = None
    preprocessing_version: str | None = None
    input_channels: list[str] | None = None
    roi_context_factor: float | None = None
    roi_size: int | None = None
    min_tumour_pixels_per_slice: int | None = None
    max_slices: int | None = None
    valid_slices: int | None = None
    """How many axial slices were actually scored for this study."""
    selected_slices: list[int] | None = None
    dropped_slices: int | None = None
    tumour_voxels: int | None = None
    roi_box: list[int] | None = None
    epoch: int | None = None
    ensemble_size: int | None = None
    seeds: list[int] | None = None
    per_model: list[WhoGradePerModel] | None = None
    slice_aggregation: str | None = None
    ensemble_aggregation: str | None = None
    threshold: float | None = None
    checkpoint_ids: dict[str, str] | None = None
    channel_statistics_id: str | None = None
    channel_statistics_source: str | None = None
    mask_source: str | None = None
    """Where the whole-tumour mask came from — THIS job's segmentation."""
    compat_fingerprint: str | None = None
    held_out_test_metrics: dict[str, Any] | None = None
    """The ensemble's own held-out test figures. DATASET level: they describe
    the 98-patient cohort, never the study on screen."""
    inference_seconds: float | None = None
    inference_timestamp: str | None = None
    device: str | None = None


class WhoGradeInfo(BaseModel):
    """The WHO CNS grade block of a result. Read ``status`` first."""

    status: WhoGradeStatus
    classification: str | None = None
    """Display string: "WHO CNS Grade 4" or "WHO CNS Grade 2-3"."""
    grade_group: GradeGroup | None = None
    description: str | None = None
    probability_grade_4: float | None = Field(default=None, ge=0.0, le=1.0)
    probability_grade_2_3: float | None = Field(default=None, ge=0.0, le=1.0)
    threshold: float | None = None
    provenance: WhoGradeProvenance | None = None
    per_slice: list[WhoGradePerSlice] | None = None
    message: str | None = None
    """User-facing explanation for any status other than completed."""
    disclaimer: str = (
        "Research decision-support output — not a clinical diagnosis. This "
        "is a model-predicted WHO CNS grade group from a single-centre "
        "research model that has not been clinically validated, and it must "
        "be reviewed by a qualified medical professional."
    )
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
