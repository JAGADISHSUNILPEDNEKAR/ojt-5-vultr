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
    grade_2_3_separation: dict[str, Any] | None = None
    """Why grade 2 and grade 3 are one group, as a measurement rather than an
    assertion: the Phase 25 exploratory result (AUC 0.489, 95% CI
    0.363-0.629, out-of-fold on 80 lower-grade development patients). Also
    DATASET level — a property of the model, not of this study."""
    inference_seconds: float | None = None
    inference_timestamp: str | None = None
    device: str | None = None


class WhoGradeCohortPremise(BaseModel):
    """Whether this study falls in the cohort the grade model was built on.

    The grade model was developed and evaluated on adult diffuse glioma only,
    and it runs on any segmented study — it has no tumour-type gate. This block
    records what the tumour-type classifier says about that premise, so both
    the grade group and the malignancy statement can be qualified from one
    decision instead of two that could drift apart.

    ``supported`` is agreement between two models, never verification: the
    classifier was trained on an unrelated dataset and has never been evaluated
    as a gate for the grade model (``grade_task_definition.md`` §9.2). The one
    action this block drives is **withholding** — a contradicted premise
    suppresses the malignancy statement and cautions the grade. It can never
    add or change a prediction.
    """

    status: Literal["supported", "contradicted", "unknown"]
    tumour_type: str | None = None
    tumour_type_label: str | None = None
    message: str | None = None


class WhoGradeMalignancy(BaseModel):
    """Benign / malignant — a WHO CNS 2021 definition applied, not a prediction.

    The shape is what keeps this honest, and it is deliberately not the shape
    of a prediction:

    * there is **no probability or confidence field**, because there is no
      model here to be confident. Under WHO CNS 2021 every diffuse glioma of
      grade 2 and above is malignant, so the call follows from the predicted
      grade group by definition. A number would be a category error, and the
      schema makes it unavailable rather than merely discouraged.
    * ``is_prediction`` is a required ``False``. A client reads it structurally
      instead of parsing prose to work out what it is holding.
    * ``call`` is ``"malignant"`` or ``None``. There is no ``"benign"`` value,
      because WHO CNS grade 1 entities are outside the grade model's cohort —
      the absence of a benign call is a limit of the cohort and must never read
      as evidence against one.
    * ``limitations`` is required and its first entry is the premise the whole
      statement rests on: that the tumour is a diffuse glioma, which this
      system cannot establish. A client that drops it misrepresents the output.
    """

    status: Literal["derived", "not_derivable", "withheld"]
    call: Literal["malignant"] | None = None
    is_prediction: Literal[False] = False
    derived_from: dict[str, Any] | None = None
    basis: str | None = None
    derivation: str | None = None
    reason: str | None = None
    """Why nothing was stated. Present on ``not_derivable`` and ``withheld``."""
    contradicted_by: dict[str, Any] | None = None
    """On ``withheld``: the tumour-type prediction that contradicted the
    glioma premise. Present so a client can say which signal withheld the
    statement rather than reporting an unexplained absence."""
    limitations: list[str] = Field(default_factory=list)


class WhoGradeSeedAgreement(BaseModel):
    """Whether the three ensemble members agree on the side of the threshold.

    The locked primary model is the MEAN of the three seeds' probabilities
    (pre-registration §10), so the mean can cross the threshold while most
    members sit on the other side. Measured on `BraTS-SSA-00040`: mean 0.5176,
    seeds 0.4106 / 0.7762 / 0.3660 — two of three predict grade 2-3.

    This qualifies the call and never overturns it: the group and the
    probability stay exactly what the locked ensemble produced.
    """

    unanimous: bool
    total: int
    above_threshold: int
    below_threshold: int
    per_seed: list[dict[str, Any]] = Field(default_factory=list)
    spread: float | None = None


class WhoGradeCalibrationBin(BaseModel):
    """The model's own observed grade-4 rate among probabilities like this one.

    Typed rather than a loose dict, because the fields that keep it honest are
    the ones a loose dict lets a server omit:

    * ``n`` is the number of evaluation patients that populate the bin, and it
      is required. A rate without its sample size is the thing this block
      exists to replace.
    * ``support`` is ``"none"`` for an empty bin, ``"thin"`` below ten
      patients, ``"measured"`` at or above it. A client reads the tier
      structurally instead of deciding for itself what a small n means.
    * ``support_statement`` is required and is the server's wording. An empty
      bin must reach the reader as "no evaluation patients in this probability
      band" and never as a percentage, so the sentence is not the client's to
      compose.
    * ``observed_patients`` is the count behind ``observed``. At n = 6 the
      count is the measurement and the rate is a presentation of it.
    * ``support_bar`` is a width in [0, 1] relative to the best-populated bin.
      It is a number to draw, not a statistic to quote.
    """

    lower: float = Field(ge=0.0, le=1.0)
    upper: float = Field(ge=0.0, le=1.0)
    n: int = Field(ge=0)
    predicted: float | None = Field(default=None, ge=0.0, le=1.0)
    observed: float | None = Field(default=None, ge=0.0, le=1.0)
    observed_patients: int | None = Field(default=None, ge=0)
    support: Literal["none", "thin", "measured"]
    support_statement: str
    support_bar: float = Field(ge=0.0, le=1.0)


class WhoGradeReliability(BaseModel):
    """How much weight this study's probability can carry.

    Read-only. Nothing here changes the grade, the group or the probability;
    it describes a number already computed, so that a reader can tell a
    near-certainty from a coin flip that the 0.5 threshold rendered as the
    same string.

    * ``status`` is ``"unresolved"`` when the ensemble members disagree about
      which side of the threshold this study falls on, ``"decisive"`` when
      they agree, ``"unknown"`` when the stored record cannot be read.
    * ``calibration_bin`` is the model's OWN observed grade-4 rate among
      patients it gave a similar probability to, carrying how many evaluation
      patients stand behind it and the sentence that states it. Bins are small
      and come from the inner calibration subset, so ``calibration_source``
      states that wherever the bin is shown.
    * ``operating_point`` is DATASET level: what this model does across its
      test split, never a statement about this study.
    """

    status: Literal["decisive", "unresolved", "unknown"]
    probability: float | None = None
    threshold: float | None = None
    distance_from_threshold: float | None = None
    seed_agreement: WhoGradeSeedAgreement | None = None
    calibration_bin: WhoGradeCalibrationBin | None = None
    calibration_source: str | None = None
    calibration_patients: int | None = None
    """Evaluation patients across all bins — what ``calibration_bin.n`` is a
    fraction of."""
    calibration_note: str | None = None
    """The note that must render in the same view as the readout. Server copy,
    so the two cannot drift; the client renders it rather than its own."""
    operating_point: dict[str, Any] | None = None
    message: str | None = None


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
    malignancy: WhoGradeMalignancy | None = None
    """Benign/malignant, derived from ``grade_group`` by definition. Never a
    model output; see :class:`WhoGradeMalignancy`."""
    reliability: WhoGradeReliability | None = None
    """How much weight the probability can carry: ensemble agreement, the
    model's observed accuracy at this probability, and its operating point.
    Qualifies the grade; never changes it. See :class:`WhoGradeReliability`."""
    cohort_premise: WhoGradeCohortPremise | None = None
    """Whether the tumour-type prediction supports the diffuse-glioma cohort
    this grade model was built on. Qualifies the grade; never changes it."""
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
