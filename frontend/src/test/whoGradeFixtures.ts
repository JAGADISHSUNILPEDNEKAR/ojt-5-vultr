import type { WhoGradeInfo, WhoGradeProvenance } from "../types/api";

/**
 * WHO CNS grade fixtures for the frontend tests.
 *
 * Mirrors the backend's real shape (`app/schemas/grade.py`) rather than a
 * convenient subset, so a test passing here means the panel can render what
 * the API actually sends. The disclaimer and the limitations are the
 * backend's verbatim wording; the backend asserts its own copy independently,
 * because a fixture that drifted could otherwise keep the medical-safety
 * assertions passing against a lie.
 */

export const GRADE_DISCLAIMER =
  "Research decision-support output — not a clinical diagnosis. This is a " +
  "model-predicted WHO CNS grade group from a single-centre research model " +
  "that has not been clinically validated, and it must be reviewed by a " +
  "qualified medical professional.";

export const GRADE_LIMITATIONS = [
  "Single-centre development and evaluation (UCSF-PDGM). Nothing measures transfer to another scanner, protocol or population.",
  "Binary target. The model predicts grade 4 versus grade 2-3 as one group and cannot distinguish grade 2 from grade 3.",
  "The grade 2-3 class is small: 19 patients in the held-out test cohort. At the locked 0.5 threshold the ensemble reached 0.474 specificity on that class, so a grade 2-3 study is often called grade 4.",
  "The tumour segmentation is a model input, so the grade presumes a segmentation of the quality present in the development dataset.",
  "The reported probability is uncalibrated (Brier 0.0783, ECE 0.0621). It is the model's output, not a clinically calibrated probability for this patient.",
  "No clinical validation and no claim of clinical effectiveness.",
];

export function gradeProvenance(
  overrides: Partial<WhoGradeProvenance> = {},
): WhoGradeProvenance {
  return {
    model_version: "who-grade-resnet18-roi-v2",
    phase: "24",
    experiment: "grade_resnet18_roi_v2",
    architecture:
      "Ensemble of 3 ResNet-18 networks with a 4-channel stem and a single-logit head.",
    task: "Binary WHO CNS 2021 grade group: grade 4 versus grade 2-3.",
    grading_edition: "WHO CNS 2021 (doi:10.1093/neuonc/noab106)",
    dataset_version: "UCSF-PDGM-v5",
    dataset_doi: "10.7937/tcia.bdgf-8v37",
    dataset_license: "CC BY 4.0",
    preprocessing: "ROI crop at 1.75x, 128x128, training-fitted standardisation.",
    preprocessing_version: "roi_v2_cf1.75_volume_box_128_clip0.5-99.5_minmax_mask_unstandardised",
    input_channels: ["t1c", "flair", "t2", "mask"],
    roi_context_factor: 1.75,
    roi_size: 128,
    min_tumour_pixels_per_slice: 32,
    max_slices: 20,
    valid_slices: 20,
    selected_slices: Array.from({ length: 20 }, (_, i) => 40 + i),
    dropped_slices: 0,
    tumour_voxels: 48213,
    roi_box: [52, 180, 44, 172],
    epoch: 8,
    ensemble_size: 3,
    seeds: [20240517, 20240518, 20240519],
    per_model: [
      { seed: 20240517, probability_grade_4: 0.92, checkpoint_id: "7a66ec5a208f" },
      { seed: 20240518, probability_grade_4: 0.9, checkpoint_id: "3e8eafda31b0" },
      { seed: 20240519, probability_grade_4: 0.91, checkpoint_id: "c7d45c9dff5b" },
    ],
    slice_aggregation: "mean",
    ensemble_aggregation: "mean_probability",
    threshold: 0.5,
    checkpoint_ids: {
      "20240517": "7a66ec5a208f",
      "20240518": "3e8eafda31b0",
      "20240519": "c7d45c9dff5b",
    },
    channel_statistics_id: "d64458f8f983",
    channel_statistics_source:
      "fitted on 298 training patients; never recomputed from validation, test or uploaded data",
    mask_source:
      "whole-tumour mask derived from the segmentation this job's 3D U-Net produced for the uploaded study",
    compat_fingerprint: "57d2d3a1bd6c",
    held_out_test_metrics: {
      n_patients: 98,
      balanced_accuracy: 0.7242,
      roc_auc: 0.9487,
      sensitivity_grade_4: 0.9747,
      specificity_grade_2_3: 0.4737,
      brier_score: 0.0783,
      expected_calibration_error: 0.0621,
      calibrated: false,
    },
    inference_seconds: 3.21,
    inference_timestamp: "2026-10-01T09:15:00+00:00",
    device: "cpu",
    ...overrides,
  };
}

export function grade4(overrides: Partial<WhoGradeInfo> = {}): WhoGradeInfo {
  return {
    status: "completed",
    classification: "WHO CNS Grade 4",
    grade_group: "4",
    description:
      "The model places this study in the WHO CNS 2021 grade 4 group. The model is binary and does not identify the tumour's histological or molecular type.",
    probability_grade_4: 0.91,
    probability_grade_2_3: 0.09,
    threshold: 0.5,
    provenance: gradeProvenance(),
    per_slice: null,
    message: null,
    disclaimer: GRADE_DISCLAIMER,
    limitations: GRADE_LIMITATIONS,
    warnings: [],
    ...overrides,
  };
}

export function grade23(overrides: Partial<WhoGradeInfo> = {}): WhoGradeInfo {
  return grade4({
    classification: "WHO CNS Grade 2–3",
    grade_group: "2-3",
    description:
      "The model places this study in the WHO CNS 2021 grade 2-3 group. The model does not distinguish grade 2 from grade 3 — it was trained on the two as a single class.",
    probability_grade_4: 0.2,
    probability_grade_2_3: 0.8,
    ...overrides,
  });
}

export function unavailableGrade(
  status: WhoGradeInfo["status"] = "not_available",
  message: string | null = null,
): WhoGradeInfo {
  return {
    status,
    classification: null,
    grade_group: null,
    description: null,
    probability_grade_4: null,
    probability_grade_2_3: null,
    threshold: null,
    provenance: null,
    per_slice: null,
    message,
    disclaimer: GRADE_DISCLAIMER,
    limitations: GRADE_LIMITATIONS,
    warnings: [],
  };
}
