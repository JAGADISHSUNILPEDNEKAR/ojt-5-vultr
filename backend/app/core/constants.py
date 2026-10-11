"""Case, NIfTI validation, and job lifecycle constants.

HARD failures reject the upload/case.
WARNINGS are recorded and returned but do not block READY.
"""

from collections.abc import Iterable

try:
    from enum import StrEnum
except ImportError:
    from enum import Enum

    class StrEnum(str, Enum):  # type: ignore[no-redef]
        pass

import numpy as np

# ── Modalities ────────────────────────────────────────────────────────────────
REQUIRED_MODALITIES: tuple[str, ...] = ("t1", "t1ce", "t2", "flair")
OPTIONAL_MODALITIES: tuple[str, ...] = ("seg",)
ALL_MODALITIES: tuple[str, ...] = REQUIRED_MODALITIES + OPTIONAL_MODALITIES

# ── BraTS segmentation labels ────────────────────────────────────────────────
# Canonical labels (the BraTS 2021 numbering). Everything this service writes,
# measures, scores and displays uses these, and nothing else.
BRATS_SEG_LABELS: frozenset[int] = frozenset({0, 1, 2, 4})

# BraTS 2023 and later — which is what BraTS-Africa (BraTS-SSA) ships — number
# enhancing tumour 3 instead of 4. Labels 1 (NCR) and 2 (ED) are unchanged, and
# no release uses 3 and 4 together, so the two sets identify the convention a
# file was written in.
BRATS2023_ET = 3
BRATS2023_SEG_LABELS: frozenset[int] = frozenset({0, 1, 2, 3})

LABEL_CONVENTION_2021 = "brats2021"
LABEL_CONVENTION_2023 = "brats2023"

# Shown to the reader whenever a 2023-convention segmentation is accepted. The
# API and the UI render this string rather than their own wording.
BRATS2023_LABEL_NOTE = (
    "Segmentation uses the BraTS 2023 label convention (3 = enhancing tumour), "
    "as BraTS-Africa does. Label 3 is read as enhancing tumour for scoring and "
    "display; the uploaded file itself is stored exactly as supplied."
)

# Internal labels used during synthetic segmentation generation.
# Label 3 is used internally for ET; it is remapped to 4 on export.
INTERNAL_BACKGROUND = 0
INTERNAL_NCR = 1
INTERNAL_ED = 2
INTERNAL_ET = 3

# BraTS export labels
BRATS_BACKGROUND = 0
BRATS_NCR = 1
BRATS_ED = 2
BRATS_ET = 4

# Human-readable region names for measurements
REGION_NAMES: dict[int, str] = {
    BRATS_NCR: "NCR (Necrotic Core)",
    BRATS_ED: "ED (Peritumoral Edema)",
    BRATS_ET: "ET (Enhancing Tumor)",
}

# ── Composite (nested) regions ───────────────────────────────────────────────
# Unions of the labels above. This is the BraTS evaluation convention and the
# grouping a clinical reader uses: whole tumour, tumour core, enhancing tumour.
# Reported alongside the per-label numbers, never in place of them.
COMPOSITE_REGIONS: dict[str, tuple[int, ...]] = {
    "WT": (BRATS_NCR, BRATS_ED, BRATS_ET),
    "TC": (BRATS_NCR, BRATS_ET),
    "ET": (BRATS_ET,),
}

COMPOSITE_REGION_NAMES: dict[str, str] = {
    "WT": "WT (Whole Tumor)",
    "TC": "TC (Tumor Core)",
    "ET": "ET (Enhancing Tumor)",
}

ALLOWED_NIFTI_EXTENSIONS: tuple[str, ...] = (".nii", ".nii.gz")

# Controlled viewer artifacts. Keys are the only values accepted in the URL.
# Values: (folder, stored stem) — never built from raw user path segments.
VIEWER_ARTIFACTS: dict[str, tuple[str, str]] = {
    "t1": ("input", "t1"),
    "t1ce": ("input", "t1ce"),
    "t2": ("input", "t2"),
    "flair": ("input", "flair"),
    "segmentation": ("output", "segmentation"),
}

# ── Spatial tolerances ────────────────────────────────────────────────────────
AFFINE_RTOL = 1e-5
AFFINE_ATOL = 1e-4
SPACING_RTOL = 1e-5
SPACING_ATOL = 1e-4


# ── Case states ──────────────────────────────────────────────────────────────
class CaseStatus(StrEnum):
    CREATED = "CREATED"
    UPLOADING = "UPLOADING"
    VALIDATING = "VALIDATING"
    READY = "READY"
    FAILED = "FAILED"


# ── Job states ───────────────────────────────────────────────────────────────
class JobStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


# ── Job types ────────────────────────────────────────────────────────────────
class JobType(StrEnum):
    PREDICT = "PREDICT"
    EVALUATE = "EVALUATE"


# ── Error codes ──────────────────────────────────────────────────────────────
class ErrorCode(StrEnum):
    # Case errors (Phase 2)
    CASE_NOT_FOUND = "CASE_NOT_FOUND"
    MISSING_MODALITY = "MISSING_MODALITY"
    DUPLICATE_MODALITY = "DUPLICATE_MODALITY"
    INVALID_EXTENSION = "INVALID_EXTENSION"
    INVALID_NIFTI = "INVALID_NIFTI"
    INVALID_DIMENSION = "INVALID_DIMENSION"
    SHAPE_MISMATCH = "SHAPE_MISMATCH"
    AFFINE_MISMATCH = "AFFINE_MISMATCH"
    SPACING_MISMATCH = "SPACING_MISMATCH"
    INVALID_SEGMENTATION_LABEL = "INVALID_SEGMENTATION_LABEL"
    CASE_TOO_LARGE = "CASE_TOO_LARGE"
    STORAGE_ERROR = "STORAGE_ERROR"
    INVALID_MODALITY = "INVALID_MODALITY"
    CASE_NOT_MUTABLE = "CASE_NOT_MUTABLE"
    INVALID_CASE_STATE = "INVALID_CASE_STATE"
    # Deletion refused because the case's own analysis still holds its files.
    CASE_HAS_ACTIVE_JOB = "CASE_HAS_ACTIVE_JOB"

    # Subject / longitudinal errors
    SUBJECT_NOT_FOUND = "SUBJECT_NOT_FOUND"
    # Deleting a subject must never delete the imaging attached to it.
    SUBJECT_HAS_CASES = "SUBJECT_HAS_CASES"
    TREATMENT_EVENT_NOT_FOUND = "TREATMENT_EVENT_NOT_FOUND"
    MEASUREMENT_NOT_FOUND = "MEASUREMENT_NOT_FOUND"
    KEY_IMAGE_NOT_FOUND = "KEY_IMAGE_NOT_FOUND"

    # Job/inference errors (Phase 3)
    JOB_NOT_FOUND = "JOB_NOT_FOUND"
    RESULT_NOT_FOUND = "RESULT_NOT_FOUND"
    JOB_CREATION_FAILED = "JOB_CREATION_FAILED"
    INFERENCE_FAILED = "INFERENCE_FAILED"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    RESULT_CREATION_FAILED = "RESULT_CREATION_FAILED"
    INVALID_JOB_STATE = "INVALID_JOB_STATE"

    # Measurements and Metrics (Phase 5)
    MEASUREMENT_FAILED = "MEASUREMENT_FAILED"
    METRICS_FAILED = "METRICS_FAILED"
    SEGMENTATION_UNAVAILABLE = "SEGMENTATION_UNAVAILABLE"

    # Artifact access (Phase 4)
    INVALID_ARTIFACT = "INVALID_ARTIFACT"
    ARTIFACT_NOT_FOUND = "ARTIFACT_NOT_FOUND"
    ARTIFACT_INTEGRITY_ERROR = "ARTIFACT_INTEGRITY_ERROR"

    # Input content (hardening)
    EMPTY_VOLUME = "EMPTY_VOLUME"


def to_brats_labels(mask: np.ndarray) -> np.ndarray:
    """Remap internal label 3 (ET) → BraTS label 4 (ET).

    This is the single, centralized location for internal → BraTS label
    conversion. Both MockInferenceService and the future
    RealBraTSInferenceService must call this function when writing exported
    segmentation artifacts.

    Internal labels: {0, 1, 2, 3}
    BraTS labels:    {0, 1, 2, 4}

    This is the same arithmetic as `canonical_brats_mask()` but a different
    claim: here 3 is *this application's* internal ET class, not a label any
    file arrived with. Use `canonical_brats_mask()` for uploaded data.
    """
    out = mask.copy()
    out[mask == INTERNAL_ET] = BRATS_ET
    return out


def detect_label_convention(labels: Iterable[int]) -> str | None:
    """Which BraTS numbering a segmentation's label set was written in.

    Returns ``LABEL_CONVENTION_2021`` for a subset of ``{0, 1, 2, 4}``,
    ``LABEL_CONVENTION_2023`` for a subset of ``{0, 1, 2, 3}``, and ``None``
    for anything else — including a mask holding both 3 and 4, where the two
    conventions disagree about what 3 means and a guess would silently
    relabel tumour.

    A mask of only ``{0, 1, 2}`` is reported as 2021: the conventions agree on
    those labels, and nothing is remapped either way.
    """
    present = {int(value) for value in labels}
    if present <= BRATS_SEG_LABELS:
        return LABEL_CONVENTION_2021
    if present <= BRATS2023_SEG_LABELS:
        return LABEL_CONVENTION_2023
    return None


def canonical_brats_mask(mask: np.ndarray) -> tuple[np.ndarray, str | None]:
    """Return ``(mask in canonical labels, the convention it arrived in)``.

    The only rewrite is BraTS 2023's ET 3 → canonical ET 4, so a BraTS-Africa
    ground truth is scored against the model's output label for label. A mask
    already canonical, or in no recognised convention, is returned untouched —
    this never invents a mapping it cannot justify.
    """
    convention = detect_label_convention(np.unique(mask))
    if convention != LABEL_CONVENTION_2023:
        return mask, convention
    out = mask.copy()
    out[mask == BRATS2023_ET] = BRATS_ET
    return out, convention
