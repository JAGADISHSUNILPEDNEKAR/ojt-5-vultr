"""API schemas for the tumour-type classification result.

Design rules these types enforce structurally, not by convention:

* ``status`` is required and is the FIRST thing a client reads. A prediction
  is present only when ``status == "completed"``; every other status carries
  ``prediction = None``, so there is no shape in which a client can render a
  confidence that no model produced.
* ``who_grade`` and ``benign_malignant`` are not optional prediction fields
  that happen to be null — they are explicit ``not_implemented`` statuses with
  a reason string. The selected dataset carries no such labels (see
  ``app/inference/classification/config.py``), and a field that is merely
  absent invites a future contributor to fill it in from tumour volume.
* Confidence is a probability in [0, 1] and is always accompanied by the full
  per-class distribution, so the UI can show a prediction as a distribution
  rather than as a verdict.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ClassificationStatus = Literal[
    "completed",       # a trained model classified this case's MRI
    "not_available",   # no classifier is registered / loaded on this server
    "failed",          # a classifier is loaded but this case could not be classified
    "not_applicable",  # there is no tumour region to classify
]

NotImplementedStatus = Literal["not_implemented"]


class ClassProbability(BaseModel):
    """One class's probability. The full set always sums to ~1."""

    class_key: str
    label: str
    probability: float = Field(ge=0.0, le=1.0)


class TumourTypePrediction(BaseModel):
    """The model's tumour-type output. Present only when status == completed."""

    class_key: str
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    description: str
    probabilities: list[ClassProbability]


class TumourTypeCall(BaseModel):
    """Whether the tumour-type prediction may be stated as this study's type.

    The classifier was trained on non-skull-stripped clinical T1ce; this
    application accepts only skull-stripped BraTS-format studies, so it is out
    of domain on every case it receives. ``app/inference/classification/
    domain.py`` owns that decision and the measurement behind it.

    The shape keeps the two facts apart, because a client must be able to show
    the distribution without stating a type:

    * ``status`` is ``"withheld"`` or ``"asserted"``, read structurally. A
      client renders a headline tumour type ONLY on ``"asserted"``.
    * ``prediction`` on the parent block stays populated either way. It is the
      model's output and it is true as such; what ``withheld`` denies is that
      it is a finding about the patient.
    * ``measured`` carries the observed cost of the domain gap, so a client
      can quantify the caveat instead of asserting a bare "unreliable".
    """

    status: Literal["asserted", "withheld"]
    input_domain: str | None = None
    reason: str | None = None
    """Why nothing was stated. Present on ``withheld``."""
    summary: str | None = None
    """A short headline replacement, for the slot the type would have filled."""
    note: str | None = None
    """Present on ``asserted``."""
    measured: dict[str, Any] | None = None


class UnsupportedTask(BaseModel):
    """A task the selected dataset does not support, stated explicitly."""

    status: NotImplementedStatus = "not_implemented"
    reason: str


class ClassificationProvenance(BaseModel):
    """Where a classification came from. Every field is measured, never guessed."""

    model_version: str | None = None
    checkpoint_id: str | None = None
    dataset_version: str | None = None
    dataset_doi: str | None = None
    dataset_license: str | None = None
    preprocessing_version: str | None = None
    label_mapping_version: str | None = None
    architecture: str | None = None
    source_modality: str | None = None
    """Which of the case's four modalities the classifier actually read."""
    slices_used: int | None = None
    """How many axial slices were aggregated for this case."""
    slice_indices: list[int] | None = None
    roi_source: str | None = None
    """Where the tumour ROI came from — the segmentation produced for THIS job."""
    inference_seconds: float | None = None
    inference_timestamp: str | None = None
    device: str | None = None
    held_out_test_macro_f1: float | None = None
    """The checkpoint's own held-out test macro F1, at PATIENT level.

    A dataset-level figure — it is NOT this case's confidence and must never
    be shown as one. Patient level because that is how the product predicts
    (several slices aggregated into one answer); see
    ``held_out_test_macro_f1_level``, which names the level explicitly so a
    client never has to assume.
    """
    held_out_test_macro_f1_level: str | None = None
    """Which level ``held_out_test_macro_f1`` was computed at: "patient"."""
    held_out_test_macro_f1_slice_level: float | None = None
    """The same metric computed per slice. Secondary analysis, kept so the
    two can be compared, never the headline."""


class ClassificationInfo(BaseModel):
    """The classification block of a result. Read ``status`` first."""

    status: ClassificationStatus
    prediction: TumourTypePrediction | None = None
    call: TumourTypeCall | None = None
    """Whether ``prediction`` may be read as this study's tumour type.

    Separate from ``prediction`` on purpose: the model's output and the
    claim that the output describes this patient are different statements,
    and out-of-domain input makes the second one false while leaving the
    first one true. See :class:`TumourTypeCall`."""
    who_grade: UnsupportedTask
    benign_malignant: UnsupportedTask
    provenance: ClassificationProvenance | None = None
    message: str | None = None
    """Operator/user-facing explanation for any status other than completed."""
    disclaimer: str = (
        "AI-assisted analysis. This is a model prediction with an associated "
        "confidence, not a diagnosis, and it has not been clinically validated. "
        "It must be reviewed by a qualified medical professional."
    )
    warnings: list[str] = Field(default_factory=list)
