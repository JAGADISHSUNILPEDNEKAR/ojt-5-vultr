"""Clinical DICOM ingest contract.

The segmentation network was trained on BraTS volumes that were already
1 mm isotropic, LPS, skull-stripped, and co-registered. The notebook
transcribed in ``app.inference.brats`` does not perform those steps. It
z-scores non-zero voxels and crops. See ``docs/dicom_preprocessing_contract.md``.

``clinical-dicom-v1`` records every stage it actually runs. It does not
invent an SRI24 registration or a skull-stripping method. A study that
cannot be brought to the training contract is refused before inference.
"""

from __future__ import annotations

PROFILE_ID = "clinical-dicom-v1"
PROFILE_VERSION = 1
# Item 20: the registered path, used only when a pinned, verified toolchain is configured.
PROFILE_V2_ID = "clinical-dicom-v2"
PROFILE_V2_VERSION = 1
DEID_PROFILE_ID = "ingest-dicom-v1"
DEID_PROFILE_VERSION = 1
# 2 adds export_geometry: the source grid, SOP Instance UIDs and frame of
# reference of each assigned series, which a DICOM-SEG or RTSTRUCT export
# (Item 21) needs and version 1 did not record.
PROVENANCE_SCHEMA_VERSION = 2

MODALITY_ORDER: tuple[str, ...] = ("t1", "t1ce", "t2", "flair")

# Classic single-frame MR Image Storage. Enhanced MR is a different object.
MR_IMAGE_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.4"
ENHANCED_MR_IMAGE_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.4.1"

# Uncompressed transfer syntaxes pydicom decodes without an extra codec.
SUPPORTED_TRANSFER_SYNTAXES: frozenset[str] = frozenset(
    {
        "1.2.840.10008.1.2",  # Implicit VR Little Endian
        "1.2.840.10008.1.2.1",  # Explicit VR Little Endian
        "1.2.840.10008.1.2.2",  # Explicit VR Big Endian
    }
)

TARGET_SPACING_MM = 1.0
SPACING_TOLERANCE_MM = 1e-3
TARGET_ORIENTATION = ("L", "P", "S")

# Existing input-similarity statuses. ``not_available`` is never a pass.
# ``below_reference`` stays a caution: the check does not gate NIfTI jobs.
ADVISORY_SIMILARITY_STATUSES: frozenset[str] = frozenset(
    {"below_reference", "within_reference", "above_reference"}
)

# Stable refusal codes. HTTP and the provenance record share these strings.
UNSUPPORTED_SOP_CLASS = "unsupported_sop_class"
UNSUPPORTED_TRANSFER_SYNTAX = "unsupported_transfer_syntax"
CORRUPT_DICOM = "corrupt_dicom"
INCOMPLETE_SERIES = "incomplete_series"
DUPLICATE_INSTANCE = "duplicate_instance"
INCONSISTENT_SLICE_GEOMETRY = "inconsistent_slice_geometry"
MISSING_REQUIRED_MODALITY = "missing_required_modality"
AMBIGUOUS_MODALITY = "ambiguous_modality"
INVALID_MODALITY_ASSIGNMENT = "invalid_modality_assignment"
UNSUPPORTED_MULTIFRAME = "unsupported_multiframe"
REGISTRATION_FAILURE = "registration_failure"
REGISTRATION_QUALITY_FAILURE = "registration_quality_failure"
SKULL_STRIPPING_FAILURE = "skull_stripping_failure"
INVALID_FINAL_SPACING = "invalid_final_spacing"
INVALID_ORIENTATION = "invalid_orientation"
INCOMPATIBLE_REFERENCE_GEOMETRY = "incompatible_reference_space_geometry"
FAILED_COREGISTRATION = "failed_coregistration"
NON_FINITE_PIXELS = "non_finite_pixel_values"
INVALID_DIMENSIONS = "invalid_dimensions"
INPUT_SIMILARITY_FAILED = "failed_input_similarity_check"
MISSING_PREPROCESSING_DEPENDENCY = "missing_preprocessing_dependency"
MISSING_TRAINING_CONTRACT_PARAMETER = "missing_required_training_contract_parameter"
PREPROCESSING_TIMEOUT = "preprocessing_timeout"
PREPROCESSING_RESOURCE_FAILURE = "preprocessing_resource_failure"
MIXED_STUDY = "mixed_study"
INCOMPATIBLE_FRAME_OF_REFERENCE = "incompatible_frame_of_reference"
UNSUPPORTED_IDENTIFYING_CONTENT = "unsupported_identifying_content"
PARTIAL_TRANSFER = "partial_transfer"
RETRIEVAL_FAILED = "retrieval_failed"
WORKER_INTERRUPTED = "worker_interrupted"
# Item 20: the study met the preprocessing contract, but this build does not hand converted studies to inference.
DICOM_INFERENCE_HANDOFF_NOT_ENABLED = "dicom_inference_handoff_not_enabled"
# ED-15: the handoff is enabled but the recorded model inputs could not be verified,
# attached or validated as a case. Nothing reached the model.
DICOM_INFERENCE_HANDOFF_FAILED = "dicom_inference_handoff_failed"
# ED-15: the handoff is enabled but no inference backend is available in this process.
DICOM_INFERENCE_UNAVAILABLE = "dicom_inference_unavailable"

# ED-15: the only handoff mode, and the label every handed-off result carries.
HANDOFF_MODE_RESEARCH_DEMO = "research_demo"
RESEARCH_DEMO_LABEL = "Research Demonstration \u2014 Not Clinically Validated"
RESEARCH_DEMO_NOTE = (
    "This segmentation was produced from a DICOM study converted by clinical-dicom-v2 "
    "(SRI24 registration, HD-BET skull stripping) under the experimental research-demonstration "
    "switch. The registration and brain-mask acceptance bounds are proposed, not approved; "
    "accuracy on converted studies has not been externally validated (Item 20 Gate E); "
    "the overlay is shown on the SRI24 model-input grid, not on the original scanner grid."
)

REFUSAL_CODES: frozenset[str] = frozenset(
    {
        UNSUPPORTED_SOP_CLASS,
        UNSUPPORTED_TRANSFER_SYNTAX,
        CORRUPT_DICOM,
        INCOMPLETE_SERIES,
        DUPLICATE_INSTANCE,
        INCONSISTENT_SLICE_GEOMETRY,
        MISSING_REQUIRED_MODALITY,
        AMBIGUOUS_MODALITY,
        INVALID_MODALITY_ASSIGNMENT,
        UNSUPPORTED_MULTIFRAME,
        REGISTRATION_FAILURE,
        REGISTRATION_QUALITY_FAILURE,
        SKULL_STRIPPING_FAILURE,
        INVALID_FINAL_SPACING,
        INVALID_ORIENTATION,
        INCOMPATIBLE_REFERENCE_GEOMETRY,
        FAILED_COREGISTRATION,
        NON_FINITE_PIXELS,
        INVALID_DIMENSIONS,
        INPUT_SIMILARITY_FAILED,
        MISSING_PREPROCESSING_DEPENDENCY,
        MISSING_TRAINING_CONTRACT_PARAMETER,
        PREPROCESSING_TIMEOUT,
        PREPROCESSING_RESOURCE_FAILURE,
        MIXED_STUDY,
        INCOMPATIBLE_FRAME_OF_REFERENCE,
        UNSUPPORTED_IDENTIFYING_CONTENT,
        PARTIAL_TRANSFER,
        RETRIEVAL_FAILED,
        WORKER_INTERRUPTED,
        DICOM_INFERENCE_HANDOFF_NOT_ENABLED,
        DICOM_INFERENCE_HANDOFF_FAILED,
        DICOM_INFERENCE_UNAVAILABLE,
    }
)

# Reader confirmation can resolve these. It cannot supply SRI24 or a skull strip.
READER_RESOLVABLE: frozenset[str] = frozenset(
    {
        AMBIGUOUS_MODALITY,
        MISSING_REQUIRED_MODALITY,
        INVALID_MODALITY_ASSIGNMENT,
    }
)

DISCLAIMER_PREFIX = (
    "This study was converted and preprocessed to the input contract the models "
    "were trained on: "
)
DISCLAIMER_REST = (
    "Preprocessing changes the images the models see. Segmentation accuracy on "
    "studies converted this way has not been separately validated against the "
    "published evaluation, which used already-preprocessed research data. Check the "
    "input-similarity result for this case before relying on anything below."
)

DISPLAY_CALIBRATION_NOTE = (
    "This viewer runs on an uncalibrated display. It does not implement the DICOM "
    "Part 14 Grayscale Standard Display Function, and the browser's own colour "
    "management is outside its control. Subtle low-contrast findings may not be "
    "visible here that are visible on a calibrated diagnostic display. This is a "
    "limitation of the platform, not a setting."
)

SRI24_UNAVAILABLE_REASON = (
    "The training notebook measured inputs that were already co-registered to "
    "SRI24. It did not run that registration. The atlas file, transform type, "
    "similarity metric, optimizer, interpolation, and software version used by "
    "the BraTS organizers are not in this repository, so this stage was not run."
)

SKULL_STRIP_UNAVAILABLE_REASON = (
    "The training notebook measured inputs that were already skull-stripped and "
    "treated non-zero voxels as brain. It did not run skull stripping. No "
    "skull-stripping method or tool version from that preprocessing is in this "
    "repository, so this stage was not run and no substitute mask was applied."
)


def preprocessing_disclaimer(steps_parameters_versions: str) -> str:
    """§7.14, with the placeholder filled from a real run record.

    ``steps_parameters_versions`` is the recorded summary. When the run did
    not finish the contract, that summary has to say so. It is not a generic
    stand-in for a successful conversion.
    """
    body = steps_parameters_versions.strip().rstrip(".")
    return f"{DISCLAIMER_PREFIX}{body}. {DISCLAIMER_REST}"
