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
        def __str__(self) -> str:
            return str(self.value)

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
# enhancing tumour 3 instead of 4. Labels 1 (NCR) and 2 (ED) are unchanged, so
# the two sets identify the convention a file was written in.
BRATS2023_ET = 3
BRATS2023_SEG_LABELS: frozenset[int] = frozenset({0, 1, 2, 3})

# BraTS 2024's post-treatment glioma release (BraTS-GLI 2024) keeps enhancing
# tumour at 3 and adds 4 for the **resection cavity** — a surgical void, not
# tumour, and a class no release before it had. So 4 means two different things
# depending on the release: enhancing tumour in 2021, resection cavity in 2024.
# A mask holding 3 and 4 at once is therefore not ambiguous, it is 2024: no
# other release uses both.
BRATS2024_ET = 3
BRATS2024_RC = 4
BRATS2024_SEG_LABELS: frozenset[int] = frozenset({0, 1, 2, 3, 4})

LABEL_CONVENTION_2021 = "brats2021"
LABEL_CONVENTION_2023 = "brats2023"
LABEL_CONVENTION_2024 = "brats2024"

# Shown to the reader whenever a 2023-convention segmentation is accepted. The
# API and the UI render this string rather than their own wording.
BRATS2023_LABEL_NOTE = (
    "Segmentation uses the BraTS 2023 label convention (3 = enhancing tumour), "
    "as BraTS-Africa does. Label 3 is read as enhancing tumour for scoring and "
    "display; the uploaded file itself is stored exactly as supplied."
)

BRATS2024_LABEL_NOTE = (
    "Segmentation uses the BraTS 2024 post-treatment label convention "
    "(3 = enhancing tumour, 4 = resection cavity). Label 3 is read as enhancing "
    "tumour for scoring and display. Label 4 is a surgical cavity rather than "
    "tumour and this service's model has no resection-cavity class, so those "
    "voxels are scored as background and anything predicted inside the cavity "
    "counts against the prediction; the uploaded file itself is stored exactly "
    "as supplied."
)

# Which note belongs to an accepted convention. 2021 is canonical and needs no
# note — nothing was reinterpreted.
LABEL_CONVENTION_NOTES: dict[str, str] = {
    LABEL_CONVENTION_2023: BRATS2023_LABEL_NOTE,
    LABEL_CONVENTION_2024: BRATS2024_LABEL_NOTE,
}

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

# Non-enhancing / T2-FLAIR signal. Not a BraTS evaluation region and not a
# member of COMPOSITE_REGIONS. The stored labels that are not enhancing tumour
# are 1 (NCR; BraTS merged necrotic core with the former non-enhancing tumour
# label, and this project does not split them) and 2 (peritumoral edema).
# Label 4 is excluded. This is mask-derived signal, not a tumour diagnosis.
NON_ENHANCING_KEY = "NE"
NON_ENHANCING_LABELS: tuple[int, ...] = (BRATS_NCR, BRATS_ED)
NON_ENHANCING_REGION_NAME = "NE (Non-enhancing / T2-FLAIR signal)"
NON_ENHANCING_CAVEAT = (
    "T2/FLAIR signal is not specific to tumour. "
    "It may include treatment effect and gliosis."
)
NON_ENHANCING_SOURCE = "segmentation_mask"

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
    # DICOM ingest. These are not READY and cannot be submitted for inference.
    PREPROCESSING = "PREPROCESSING"
    AWAITING_REVIEW = "AWAITING_REVIEW"
    REFUSED = "REFUSED"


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
    # CPU preprocessing. It does not load a checkpoint and does not write model inputs.
    DICOM_PREPROCESS = "DICOM_PREPROCESS"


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
    # Crash recovery refused to run the job again, or the case was already gone.
    JOB_INTERRUPTED = "JOB_INTERRUPTED"

    # Measurements and Metrics (Phase 5)
    MEASUREMENT_FAILED = "MEASUREMENT_FAILED"
    METRICS_FAILED = "METRICS_FAILED"
    SEGMENTATION_UNAVAILABLE = "SEGMENTATION_UNAVAILABLE"

    # Artifact access (Phase 4)
    INVALID_ARTIFACT = "INVALID_ARTIFACT"
    ARTIFACT_NOT_FOUND = "ARTIFACT_NOT_FOUND"
    ARTIFACT_INTEGRITY_ERROR = "ARTIFACT_INTEGRITY_ERROR"

    # Captured slice images (item 5)
    CAPTURE_NOT_FOUND = "CAPTURE_NOT_FOUND"
    # The bytes are not a PNG this viewer could have rendered.
    INVALID_CAPTURE = "INVALID_CAPTURE"
    CAPTURE_TOO_LARGE = "CAPTURE_TOO_LARGE"
    # The view the client says it captured disagrees with this result as it
    # stands now, so the page that rendered it is stale.
    CAPTURE_VIEW_STALE = "CAPTURE_VIEW_STALE"

    # Server-assembled PDF report (item 6). The composer serialises; it does
    # not invent a verdict or a measurement when the record does not have one.
    REPORT_PDF_FAILED = "REPORT_PDF_FAILED"
    REPORT_PROVENANCE_UNAVAILABLE = "REPORT_PROVENANCE_UNAVAILABLE"
    REPORT_CAPTURES_REQUIRED = "REPORT_CAPTURES_REQUIRED"

    # Tumor board packet (item 7). De-identification is mandatory; the composer
    # serialises stored records and stored PNGs.
    PACKET_PDF_FAILED = "PACKET_PDF_FAILED"
    PACKET_DEIDENTIFICATION_LOCKED = "PACKET_DEIDENTIFICATION_LOCKED"

    # Input content (hardening)
    EMPTY_VOLUME = "EMPTY_VOLUME"

    # Optional reference sequence (item 15). Not a modality and not a model input.
    INVALID_REFERENCE_TYPE = "INVALID_REFERENCE_TYPE"
    REFERENCE_VOLUME_NOT_FOUND = "REFERENCE_VOLUME_NOT_FOUND"

    # Roles and the audit trail (item 16). An invalid role fails closed.
    ROLE_FORBIDDEN = "ROLE_FORBIDDEN"
    INVALID_ROLE = "INVALID_ROLE"
    # A patient-data read whose audit event could not be stored.
    AUDIT_UNAVAILABLE = "AUDIT_UNAVAILABLE"
    # Ingest de-identification refused the NIfTI. The upload is not stored.
    METADATA_REQUIRES_REVIEW = "METADATA_REQUIRES_REVIEW"
    DICOM_STUDY_NOT_FOUND = "DICOM_STUDY_NOT_FOUND"
    DICOMWEB_NOT_CONFIGURED = "DICOMWEB_NOT_CONFIGURED"
    # Item 21: a structure object could not be built so that it references its
    # source series. The reason code from app.dicom.export_eligibility travels
    # in the message; the refusal is deliberate, not a failure.
    STRUCTURE_EXPORT_REFUSED = "STRUCTURE_EXPORT_REFUSED"
    # Item 22: a payload was built but transmission is disabled or unconfigured.
    INTEROP_TRANSMISSION_REFUSED = "INTEROP_TRANSMISSION_REFUSED"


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
    ``LABEL_CONVENTION_2023`` for a subset of ``{0, 1, 2, 3}``,
    ``LABEL_CONVENTION_2024`` for a mask carrying **both** 3 and 4 within
    ``{0, 1, 2, 3, 4}``, and ``None`` for any label outside that range.

    3-and-4 together identifies 2024 because no earlier release uses the two
    at once: there, 3 is enhancing tumour and 4 the resection cavity.

    A mask of only ``{0, 1, 2}`` is reported as 2021: the conventions agree on
    those labels, and nothing is rewritten either way.

    Known limit — ``{0, 1, 2, 4}`` is read as 2021, so a 2024 post-treatment
    mask whose case has a resection cavity but *no* enhancing tumour is
    indistinguishable from a 2021 mask and its cavity would be read as
    enhancing tumour. Nothing in the label set can separate the two; closing
    it needs the reader to state the release, not a better guess here.
    """
    present = {int(value) for value in labels}
    if not present <= BRATS2024_SEG_LABELS:
        return None
    if BRATS2024_ET in present and BRATS2024_RC in present:
        return LABEL_CONVENTION_2024
    if present <= BRATS_SEG_LABELS:
        return LABEL_CONVENTION_2021
    return LABEL_CONVENTION_2023


def canonical_brats_mask(mask: np.ndarray) -> tuple[np.ndarray, str | None]:
    """Return ``(mask in canonical labels, the convention it arrived in)``.

    Two rewrites, both of them forced by the canonical label set:

    * BraTS 2023's ET 3 → canonical ET 4, so a BraTS-Africa ground truth is
      scored against the model's output label for label.
    * BraTS 2024 post-treatment: ET 3 → 4 as above, and the resection cavity 4
      → background. The cavity is not tumour, the canonical set has no number
      for it, and this service's model has no such class — so it is dropped
      rather than folded into a tumour label it is not. Cavity voxels then
      score as background, and a prediction that fills the cavity is counted
      wrong, which is the honest reading of a model that cannot name it.

    A mask already canonical, or in no recognised convention, is returned
    untouched — this never invents a mapping it cannot justify. The caller's
    array is never modified in place.
    """
    convention = detect_label_convention(np.unique(mask))
    if convention == LABEL_CONVENTION_2023:
        out = mask.copy()
        out[mask == BRATS2023_ET] = BRATS_ET
        return out, convention
    if convention == LABEL_CONVENTION_2024:
        # Both conditions read `mask`, never the partly-rewritten `out`, so
        # the cavity cannot swallow the ET voxels just written at 4.
        out = mask.copy()
        out[mask == BRATS2024_RC] = BRATS_BACKGROUND
        out[mask == BRATS2024_ET] = BRATS_ET
        return out, convention
    return mask, convention
