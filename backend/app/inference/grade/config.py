"""The frozen Phase 24 WHO CNS grade contract, as production constants.

This module is a transcription, not a decision. Every value below is quoted
from the locked research artefacts and may not be changed to improve an
output:

* ``docs/grade_resnet18_roi_v2_final_model_lock.md`` — the lock itself
* ``docs/grade_resnet18_roi_v2_stage_b_record.md``   — the three frozen fits
* ``docs/grade_resnet18_roi_v2_final_test_result.md`` — the one-time test
* ``training/grade/final_test.py::LOCK``              — the same lock in code

Why transcribed rather than imported
------------------------------------
``training/`` is not shipped. The container copies ``backend/app``,
``backend/scripts`` and ``models`` only (see ``Dockerfile``), so an import of
``training.grade.*`` would work on a developer's laptop and fail in
production. The same rule already applies in the other direction:
``training/grade/preprocess.py`` restates the classifier's ROI geometry rather
than importing ``app/inference/classification/``.

Transcription without a check is how two implementations drift, so the
drift is tested rather than trusted. ``backend/tests/test_grade_production_parity.py``
imports BOTH this package and ``training/grade/`` and asserts bit-identical
preprocessing output and identical constants. If this file is edited and the
research code is not, that test fails.

What the model is, in one paragraph
-----------------------------------
A three-member ensemble of 4-channel ResNet-18s that reads
``[T1c, FLAIR, T2, whole-tumour mask]`` from up to 20 axial 128x128 ROI crops
of one study and emits one probability that the patient's tumour is WHO CNS
2021 **grade 4** rather than **grade 2-3**. It is binary. It does not
distinguish grade 2 from grade 3, and no part of the system may present it as
if it did.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

# ── Identity ────────────────────────────────────────────────────────────────

#: Served on every prediction. A future model MUST take a new version string
#: rather than silently replacing this one behind the same name.
WHO_GRADE_MODEL_VERSION = "who-grade-resnet18-roi-v2"

#: The research phase that produced the weights.
PHASE = "24"
EXPERIMENT = "grade_resnet18_roi_v2"

#: Development dataset. Single centre; see LIMITATIONS.
DATASET_VERSION = "UCSF-PDGM-v5"
DATASET_DOI = "10.7937/tcia.bdgf-8v37"
DATASET_LICENSE = "CC BY 4.0"
GRADING_EDITION = "WHO CNS 2021 (doi:10.1093/neuonc/noab106)"

#: Pins the manifest the frozen weights were fitted against.
MANIFEST_SHA256 = "5ca48a57c8247d7eecfba6ed5017dd8295055beae0a12050295a11b9a72c4096"

# ── The target ──────────────────────────────────────────────────────────────

#: The two outcomes, and nothing else. There is no "grade 2" or "grade 3"
#: output: the positive class is grade 4 and the negative class is the
#: grade 2-3 group taken together.
GRADE_GROUP_4 = "4"
GRADE_GROUP_2_3 = "2-3"

GRADE_GROUP_DISPLAY = {
    GRADE_GROUP_4: "WHO CNS Grade 4",
    GRADE_GROUP_2_3: "WHO CNS Grade 2–3",
}

GRADE_GROUP_DESCRIPTION = {
    GRADE_GROUP_4: (
        "The model places this study in the WHO CNS 2021 grade 4 group. The "
        "model is binary and does not identify the tumour's histological or "
        "molecular type."
    ),
    GRADE_GROUP_2_3: (
        "The model places this study in the WHO CNS 2021 grade 2-3 group. The "
        "model does not distinguish grade 2 from grade 3 — it was trained "
        "on the two as a single class."
    ),
}

TASK_DESCRIPTION = (
    "Binary WHO CNS 2021 grade group: grade 4 versus grade 2-3. Not a "
    "three-class grade 2 / grade 3 / grade 4 classifier."
)

# ── Pre-registered inference geometry ───────────────────────────────────────


@dataclass(frozen=True)
class GradeRoiConfig:
    """ROI geometry. Identical to the cache the frozen weights were fitted on.

    Changing any field here invalidates the checkpoints. It is hashed into
    :func:`grade_compat_fingerprint`, and the parity test asserts each value
    against ``training/grade/`` directly.
    """

    #: Pre-registration section 10: the ROI selected by the complete 18-cell
    #: Stage A train-only design (mean patient ROC-AUC 0.9367). NOT 1.25, NOT
    #: 2.8 - those are other candidates from the same search.
    context_factor: float = 1.75
    #: Crop side after resampling.
    input_size: int = 128
    #: Floor on the pre-resize crop side, in source voxels.
    min_crop_pixels: int = 32
    #: An axial slice qualifies only with at least this many tumour voxels.
    min_tumour_pixels_per_slice: int = 32
    #: At most this many qualifying slices per study.
    max_slices: int = 20
    #: One box per study, shared by all its slices (the label is patient level).
    box_mode: str = "volume"
    #: Per-crop intensity normalisation window.
    clip_percentile_low: float = 0.5
    clip_percentile_high: float = 99.5


@dataclass(frozen=True)
class GradeModelConfig:
    """Network shape. Mirrored exactly by ``model.build_grade_resnet18``."""

    architecture: str = "resnet18"
    #: [T1c, FLAIR, T2, whole-tumour mask]
    in_channels: int = 4
    #: One logit -> sigmoid -> P(grade 4)
    num_outputs: int = 1
    pretrained_init: str = "imagenet-resnet18 (training time only)"


@dataclass(frozen=True)
class GradeEnsembleConfig:
    """The ensemble and the decision rule. Fixed before any result was seen."""

    #: Pre-registration section 9. Three independently trained realisations of
    #: one locked specification; none was selected over the others.
    seeds: tuple[int, ...] = (20240517, 20240518, 20240519)
    #: Stage A section 10: median of the selected ROI's 15 ROC-AUC-selected
    #: epochs, rounded down on a .5 tie.
    epoch: int = 8
    #: Cosine schedule T_max the fit ran under (recorded, not used at inference).
    schedule_epochs: int = 15
    #: Pre-registration section 11. Fixed, never tuned, not re-derivable here.
    threshold: float = 0.5
    #: Slice -> patient: arithmetic mean of sigmoid probabilities.
    slice_aggregation: str = "mean"
    #: Model -> ensemble: arithmetic mean of the three patient PROBABILITIES.
    #: Not logits, not a majority vote, and nothing is rounded first.
    ensemble_aggregation: str = "mean_probability"
    #: Batch size for the forward pass. Affects speed only.
    batch_size: int = 32


@dataclass(frozen=True)
class GradeConfig:
    roi: GradeRoiConfig = field(default_factory=GradeRoiConfig)
    model: GradeModelConfig = field(default_factory=GradeModelConfig)
    ensemble: GradeEnsembleConfig = field(default_factory=GradeEnsembleConfig)


GRADE_CONFIG = GradeConfig()

# ── Channels ────────────────────────────────────────────────────────────────

#: What the Phase 21B/24 cache stores, in order. T1 is channel 4 and is cached
#: for analysis only; it is never an input.
CACHE_CHANNELS: tuple[str, ...] = ("t1c", "flair", "t2", "mask", "t1")

#: The model input: positions 0-3 of the cache, so it is a prefix, not a gather.
MODEL_INPUT_CHANNELS: tuple[str, ...] = ("t1c", "flair", "t2", "mask")
N_MODEL_CHANNELS = len(MODEL_INPUT_CHANNELS)
MASK_CHANNEL_INDEX = 3
MRI_CHANNEL_INDICES: tuple[int, ...] = (0, 1, 2)

#: The mask is stored as float16 0/1 and re-binarised on load at this value,
#: rather than trusted, so a float16 round-trip cannot leave 0.9999 in a
#: channel the rest of the pipeline treats as a label.
MASK_BINARISE_AT = 0.5

#: A cached slice must still hold at least this many mask pixels at 128x128.
#: A guard against a resampling artefact, not a tuned threshold.
MIN_MASK_PIXELS_AFTER_RESAMPLE = 1

#: Which uploaded modality supplies each image channel. The application stores
#: BraTS-style stems; the research manifest calls T1ce "t1c".
CHANNEL_TO_CASE_MODALITY = {
    "t1c": "t1ce",
    "flair": "flair",
    "t2": "t2",
    "t1": "t1",
}

#: Modalities this pipeline must be able to read. T1 is loaded because the
#: cache geometry builds all five channels in one pass; it is dropped before
#: the network sees anything.
REQUIRED_CASE_MODALITIES: tuple[str, ...] = ("t1ce", "flair", "t2", "t1")

# ── Training-derived channel statistics ─────────────────────────────────────

#: The per-channel mean and standard deviation the three frozen models were
#: fitted under, over the 298 TRAINING patients of the cf=1.75 ROI cache and
#: nothing else.
#:
#: These are recovered values, not recomputed ones: they were read back from
#: the training cache with ``training/grade/cnn_data.py::channel_statistics``
#: and their digest matched the value Stage B recorded
#: (:data:`CHANNEL_STATISTICS_SHA256`) before being pinned here. They must
#: NEVER be re-estimated from validation data, from test data, or from the
#: patient being predicted: doing so would normalise each upload by its own
#: statistics and silently change what the frozen weights see.
#:
#: The dict is stored verbatim, in the shape the research code produced, so
#: :func:`channel_statistics_digest` can reproduce the recorded hash exactly.
CHANNEL_STATISTICS: dict = {
    "fitted_on": "train",
    "n_train_patients": 298,
    "n_pixels_per_channel": 97370112,
    "channels": ["t1c", "flair", "t2"],
    "mean": [
        0.2874152361568429,
        0.2837893515896256,
        0.20465600651229773,
    ],
    "std": [
        0.2933127126143115,
        0.29965041799010983,
        0.2331811774475748,
    ],
    "mask_channel": {
        "index": 3,
        "standardised": False,
        "reason": (
            "the mask is a binary label, not an intensity; standardising it "
            "would map 'no tumour' to a nonzero value"
        ),
    },
}

#: As recorded by Stage B and re-verified by the final test evaluation
#: (``training/grade/final_test.py::STAGE_B_CHANNEL_STATISTICS_SHA256``).
CHANNEL_STATISTICS_SHA256 = (
    "d64458f8f983e79aed65077e7887a3cdaf6467766d1211d46e19c77f8c84ad64"
)


def channel_statistics_digest(statistics: dict | None = None) -> str:
    """SHA-256 of the channel statistics, in the research code's encoding.

    ``json.dumps(..., sort_keys=True)`` with default separators is what
    Stage B and the final test hashed. Reproducing the encoding is the point:
    a digest computed any other way could not be compared with the recorded
    one, and the comparison is the whole guarantee.
    """
    payload = CHANNEL_STATISTICS if statistics is None else statistics
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


class ChannelStatisticsError(RuntimeError):
    """The pinned training statistics are not the ones the models were fitted under."""


def verify_channel_statistics() -> str:
    """Fail closed unless the pinned statistics hash to the recorded value.

    Called before the first inference. There is deliberately no fallback that
    derives statistics from the uploaded study: that path would always
    "work", would always be wrong, and would be invisible on screen.
    """
    digest = channel_statistics_digest()
    if digest != CHANNEL_STATISTICS_SHA256:
        raise ChannelStatisticsError(
            "the pinned WHO-grade channel statistics hash to "
            f"{digest}, not the {CHANNEL_STATISTICS_SHA256} the frozen models "
            "were fitted under"
        )
    return digest


# ── The frozen checkpoints ──────────────────────────────────────────────────

#: SHA-256 of each Stage B artifact as it was frozen and reviewed. A file
#: whose bytes differ is NOT the reviewed model: the service refuses to load
#: it rather than scoring with it, regenerating it or retraining it.
LOCKED_CHECKPOINT_SHA256: dict[int, str] = {
    20240517: "7a66ec5a208f5075219bb99dfbf9f0ea9f9c1212d9e439c1f78d7bd1b191a775",
    20240518: "3e8eafda31b6d063a5c6119598fb8ff74d0e31f23415660fb2ea5717a743f82a",
    20240519: "c7d45c9dff5bfd65c425dc60233ff59f2f5bcdeb5f4fa126b45bff358e551f58",
}


def checkpoint_filename(seed: int) -> str:
    """Deterministic Stage B artifact name for one seed."""
    factor = f"{float(GRADE_CONFIG.roi.context_factor):g}".replace(".", "p")
    return f"stage_b_cf_{factor}_seed{int(seed)}.pth"


#: The contract that must travel inside a checkpoint for it to be the lock.
EXPECTED_CHECKPOINT_CONTRACT = {
    "architecture": "resnet18",
    "in_channels": 4,
    "input_channel_order": ["t1c", "flair", "t2", "mask"],
    "role": "stage_b_final_model",
    "phase": PHASE,
    "context_factor": 1.75,
    "epochs": 8,
    "manifest_sha256": MANIFEST_SHA256,
}

# ── Descriptions served to clients ──────────────────────────────────────────

ARCHITECTURE_DESCRIPTION = (
    "Ensemble of 3 ResNet-18 networks (torchvision layout, ImageNet "
    "initialisation at training time) with a 4-channel stem "
    "[T1c, FLAIR, T2, whole-tumour mask] and a single-logit head. Each "
    "network scores every selected axial slice; the slice probabilities are "
    "averaged into one patient probability per network, and the three "
    "patient probabilities are averaged into the reported figure."
)

PREPROCESSING_DESCRIPTION = (
    "Each modality and the segmentation are reoriented to canonical RAS. The "
    "whole-tumour mask is (segmentation > 0). Its in-plane projection gives "
    "one bounding box per study, squared, scaled by 1.75x for context and "
    "slid inside the slice. Up to 20 axial slices holding at least 32 tumour "
    "voxels are chosen by np.linspace over the qualifying set. Each crop is "
    "resampled to 128x128 (bilinear for the MRI channels, nearest for the "
    "mask, re-binarised at 0.5), clipped to its own 0.5/99.5 percentiles and "
    "min-max scaled to [0, 1]. The MRI channels are then standardised by the "
    "channel statistics fitted on the 298 training patients; the mask is not."
)

PREPROCESSING_VERSION = "roi_v2_cf1.75_volume_box_128_clip0.5-99.5_minmax_mask_unstandardised"

ROI_SOURCE_DESCRIPTION = (
    "whole-tumour mask derived from the segmentation this job's 3D U-Net "
    "produced for the uploaded study"
)

#: Held-out test performance of exactly this ensemble, from the single
#: authorised evaluation. DATASET-level figures: they describe the cohort, not
#: the case on screen, and the UI must never render them as this patient's
#: confidence.
HELD_OUT_TEST_METRICS: dict = {
    "n_patients": 98,
    "balanced_accuracy": 0.7242,
    "roc_auc": 0.9487,
    "sensitivity_grade_4": 0.9747,
    "specificity_grade_2_3": 0.4737,
    "brier_score": 0.0783,
    "expected_calibration_error": 0.0621,
    "calibrated": False,
    "primary_metric": "balanced_accuracy",
    "evaluated_once_on": "2026-10-01",
}

#: Why grade 2 and grade 3 are reported as one group — the Phase 25 measurement,
#: not an assertion.
#:
#: The grouping began as a statement about the frozen test split: 8 grade-3
#: patients cannot measure a grade-3 recall. Phase 25 asked the separate
#: question of whether the model could make the distinction at all, out-of-fold
#: on the 80 lower-grade development patients, and the answer was no. Serving
#: the number means the panel can explain the grouping with evidence instead of
#: asserting it.
#:
#: Every field is quoted from docs/grade_3class_exploratory_results.md. Nothing
#: here describes the study on screen: it is a property of the model, measured
#: once on a 397-patient development cohort, and the schema says so.
GRADE_2_3_SEPARATION: dict = {
    "measured": True,
    "verdict": "no_separation",
    "auc_2_vs_3": 0.4889,
    "ci_95": [0.3626, 0.6294],
    "n_patients": 80,
    "n_grade_2": 45,
    "n_grade_3": 35,
    "grade_3_recall": 0.0,
    "grade_3_recall_ci": [0.0, 0.099],
    "evaluation": (
        "out-of-fold, repeated 5-fold stratified cross-validation over the 397 "
        "development patients; the frozen test split was not opened"
    ),
    "phase": "25",
    "experiment": "grade_3class_exploratory",
    "status": "exploratory",
    "reference": "docs/grade_3class_exploratory_results.md",
    "summary": (
        "A 3-class model trained on the same ROI could not separate grade 2 "
        "from grade 3: AUC 0.489 (95% CI 0.363-0.629), an interval that "
        "contains chance. It identified none of the 35 grade-3 patients. "
        "Grade 2-3 is reported as one group because the distinction is not "
        "recoverable here, not only because the test split is too small to "
        "measure it."
    ),
}

#: Shown with every grade, not only the ones a reader might doubt.
DISCLAIMER = (
    "Research decision-support output — not a clinical diagnosis. This is "
    "a model-predicted WHO CNS grade group from a single-centre research "
    "model that has not been clinically validated, and it must be reviewed by "
    "a qualified medical professional."
)

#: Rendered alongside the prediction. Every entry is quoted from section 6 of
#: docs/grade_resnet18_roi_v2_final_test_result.md.
LIMITATIONS: tuple[str, ...] = (
    "Single-centre development and evaluation (UCSF-PDGM). Nothing measures "
    "transfer to another scanner, protocol or population.",
    "Binary target. The model predicts grade 4 versus grade 2-3 as one group "
    "and cannot distinguish grade 2 from grade 3. This was measured, not "
    "assumed: a 3-class model on the same ROI separated the two at AUC 0.489 "
    "(95% CI 0.363-0.629) out-of-fold on 80 lower-grade patients, and "
    "identified none of the 35 grade-3 patients.",
    "The grade 2-3 class is small: 19 patients in the held-out test cohort. "
    "At the locked 0.5 threshold the ensemble reached 0.474 specificity on "
    "that class, so a grade 2-3 study is often called grade 4.",
    "The tumour segmentation is a model input, so the grade presumes a "
    "segmentation of the quality present in the development dataset.",
    "The reported probability is uncalibrated (Brier 0.0783, ECE 0.0621). It "
    "is the model's output, not a clinically calibrated probability for this "
    "patient.",
    "No clinical validation and no claim of clinical effectiveness.",
)


def grade_compat_fingerprint(config: GradeConfig | None = None) -> str:
    """12-char digest over everything that would invalidate the checkpoints."""
    resolved = config or GRADE_CONFIG
    subset = {
        "model_version": WHO_GRADE_MODEL_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "model_input_channels": list(MODEL_INPUT_CHANNELS),
        "roi": asdict(resolved.roi),
        "model": asdict(resolved.model),
        "ensemble": {
            **asdict(resolved.ensemble),
            "seeds": list(resolved.ensemble.seeds),
        },
        "channel_statistics_sha256": CHANNEL_STATISTICS_SHA256,
    }
    serialized = json.dumps(subset, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode()).hexdigest()[:12]


EXPECTED_COMPAT_FINGERPRINT = grade_compat_fingerprint(GRADE_CONFIG)
