import type {
  ClassificationInfo,
  TumourTypeCall,
  TumourTypePrediction,
} from "../types/api";

/**
 * Classification fixtures for the frontend tests.
 *
 * Mirrors the backend's real shapes (`app/schemas/classification.py`) rather
 * than a convenient subset, so a test passing here means the component can
 * render what the API actually sends. The `who_grade` and `benign_malignant`
 * reasons are the backend's verbatim wording — if the backend ever softened
 * them, these fixtures would still say NOT IMPLEMENTED and the medical-safety
 * assertions would keep passing against a lie, so the API tests assert the
 * backend's own copy independently.
 */

export const DISCLAIMER =
  "AI-assisted analysis. This is a model prediction with an associated " +
  "confidence, not a diagnosis, and it has not been clinically validated. " +
  "It must be reviewed by a qualified medical professional.";

const WHO_GRADE_REASON =
  "NOT IMPLEMENTED — the figshare dataset (DOI 10.6084/m9.figshare.1512427.v8) " +
  "carries no WHO grade annotation. No grade is predicted, inferred from " +
  "tumour volume, or displayed.";

const BENIGN_MALIGNANT_REASON =
  "NOT IMPLEMENTED — the figshare dataset carries no benign/malignant " +
  "annotation. No malignancy call is predicted or displayed.";

function unsupportedTasks() {
  return {
    who_grade: { status: "not_implemented" as const, reason: WHO_GRADE_REASON },
    benign_malignant: {
      status: "not_implemented" as const,
      reason: BENIGN_MALIGNANT_REASON,
    },
  };
}

export function glioomaPrediction(
  overrides: Partial<TumourTypePrediction> = {},
): TumourTypePrediction {
  return {
    class_key: "glioma",
    label: "Glioma",
    confidence: 0.8123,
    description: "Intra-axial tumour of glial origin.",
    probabilities: [
      { class_key: "meningioma", label: "Meningioma", probability: 0.1 },
      { class_key: "glioma", label: "Glioma", probability: 0.8123 },
      { class_key: "pituitary", label: "Pituitary tumour", probability: 0.0877 },
    ],
    ...overrides,
  };
}

/**
 * The call block the backend sends for every real case.
 *
 * Withheld, because this application accepts only BraTS-format studies and
 * the classifier was trained on clinical T1ce. `completedClassification`
 * defaults to it for that reason: a fixture that defaulted to `asserted`
 * would be testing a shape production never produces.
 */
export function withheldCall(overrides: Partial<TumourTypeCall> = {}): TumourTypeCall {
  return {
    status: "withheld",
    input_domain: "brats-format",
    reason:
      "WITHHELD — this classifier was trained on non-skull-stripped clinical " +
      "T1ce slices at 0.49 mm in-plane. This application accepts only " +
      "skull-stripped BraTS-format studies at 1.0 mm, so the classifier is out " +
      "of domain on every case it is given here and its output is not asserted " +
      "as this study's tumour type. The class probabilities below are still " +
      "shown: they describe the model's behaviour on out-of-domain input, not a " +
      "finding about this patient.",
    summary:
      "Not predicted — the tumour-type classifier is out of domain on every " +
      "study this application accepts.",
    measured: {
      checked_on: "2026-10-01",
      method: "hand-check against studies whose type is glioma by construction",
      studies: 10,
      correct: 6,
      cohorts: [
        { name: "BraTS 2021", studies: 7, correct: 6 },
        { name: "BraTS-Africa", studies: 3, correct: 0 },
      ],
      comparison_figshare_test_macro_f1: 0.958,
    },
    ...overrides,
  };
}

/**
 * The in-domain call. No upload path produces this today; it exists so the
 * asserted rendering path stays under test rather than becoming unreachable
 * code that quietly rots.
 */
export function assertedCall(overrides: Partial<TumourTypeCall> = {}): TumourTypeCall {
  return {
    status: "asserted",
    input_domain: "clinical-t1ce",
    note:
      "The classifier is in its training domain for this input, so the " +
      "prediction is asserted as this study's tumour type.",
    ...overrides,
  };
}

export function completedClassification(
  overrides: Partial<ClassificationInfo> = {},
): ClassificationInfo {
  return {
    status: "completed",
    prediction: glioomaPrediction(),
    call: withheldCall(),
    ...unsupportedTasks(),
    provenance: {
      model_version: "tumour-type-resnet18-ep21-f10.940",
      checkpoint_id: "a1b2c3d4e5f6",
      dataset_version: "figshare-1512427-v8",
      dataset_doi: "10.6084/m9.figshare.1512427.v8",
      dataset_license: "CC BY 4.0",
      preprocessing_version: "roi-t1ce-2ch-v1",
      label_mapping_version: "cheng2015-3class-v1",
      architecture: "ResNet-18",
      source_modality: "t1ce",
      slices_used: 5,
      slice_indices: [70, 71, 72, 73, 74],
      roi_source: "segmentation produced by this job's 3D U-Net inference",
      inference_seconds: 0.42,
      inference_timestamp: "2026-01-01T00:00:03Z",
      device: "cpu",
      held_out_test_macro_f1: 0.9412,
    },
    message: null,
    disclaimer: DISCLAIMER,
    warnings: [],
    ...overrides,
  };
}

/** The default state of a server with no classifier registered. */
export function unavailableClassification(
  overrides: Partial<ClassificationInfo> = {},
): ClassificationInfo {
  return {
    status: "not_available",
    prediction: null,
    ...unsupportedTasks(),
    provenance: null,
    message:
      "No tumour-type classifier is registered on this server, so classification " +
      "was not run. Segmentation, measurements and visualisation are unaffected.",
    disclaimer: DISCLAIMER,
    warnings: [],
    ...overrides,
  };
}

export function failedClassification(
  overrides: Partial<ClassificationInfo> = {},
): ClassificationInfo {
  return {
    ...unavailableClassification(),
    status: "failed",
    message:
      "Tumour-type classification could not be completed for this case. The " +
      "segmentation, measurements and visualisation below are unaffected.",
    ...overrides,
  };
}

export function notApplicableClassification(
  overrides: Partial<ClassificationInfo> = {},
): ClassificationInfo {
  return {
    ...unavailableClassification(),
    status: "not_applicable",
    message:
      "The segmentation for this case contains no tumour voxels, so there is " +
      "no region to classify.",
    ...overrides,
  };
}
