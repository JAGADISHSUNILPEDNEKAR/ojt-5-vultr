import type {
  WhoGradeCohortPremise,
  WhoGradeInfo,
  WhoGradeMalignancy,
  WhoGradeProvenance,
} from "../types/api";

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
    // The Phase 25 exploratory finding, verbatim from the backend's
    // GRADE_2_3_SEPARATION. The backend asserts its own copy independently.
    grade_2_3_separation: {
      verdict: "no_separation",
      auc_2_vs_3: 0.4889,
      ci_95: [0.3626, 0.6294],
      n_patients: 80,
      n_grade_2: 45,
      n_grade_3: 35,
      grade_3_recall: 0,
      status: "exploratory",
      evaluation:
        "out-of-fold, repeated 5-fold stratified cross-validation over the 397 development patients; the frozen test split was not opened",
      summary:
        "A 3-class model trained on the same ROI could not separate grade 2 from grade 3: AUC 0.489 (95% CI 0.363-0.629), an interval that contains chance. It identified none of the 35 grade-3 patients. Grade 2-3 is reported as one group because the distinction is not recoverable here, not only because the test split is too small to measure it.",
      reference: "docs/grade_3class_exploratory_results.md",
    },
    inference_seconds: 3.21,
    inference_timestamp: "2026-10-01T09:15:00+00:00",
    device: "cpu",
    ...overrides,
  };
}

/**
 * The backend's verbatim malignancy limitations. The glioma premise is first
 * here because it is first there, and the panel renders `limitations[0]` as
 * the premise line — a reordering would silently change what the page shows.
 */
export const MALIGNANCY_LIMITATIONS = [
  "This is conditional on the tumour being a diffuse glioma. The system cannot establish that: the tumour-type classifier was trained on an unrelated dataset and has never been evaluated as a gate for the grade model, so it is not used as one. On a meningioma, a pituitary tumour, a metastasis or a non-tumour finding, the premise fails and this statement does not apply.",
  "This is a definition applied to a model's output, not a measurement. It inherits every error the grade prediction makes, and it carries no accuracy figure of its own because no benign/malignant ground truth exists in either training dataset.",
  "No benign result is possible here. WHO CNS grade 1 entities are outside the grade model's cohort, so the absence of a benign call is a limit of the cohort and not evidence that a tumour is malignant.",
  "Malignant is not a statement about prognosis, stage or treatment. No cancer stage is produced anywhere in this system.",
];

export function derivedMalignancy(
  group: "4" | "2-3" = "4",
  overrides: Partial<WhoGradeMalignancy> = {},
): WhoGradeMalignancy {
  return {
    status: "derived",
    call: "malignant",
    is_prediction: false,
    derived_from: {
      field: "who_grade.grade_group",
      value: group,
      display: group === "4" ? "WHO CNS Grade 4" : "WHO CNS Grade 2\u20133",
    },
    basis:
      "WHO Classification of Tumours of the Central Nervous System, 5th edition (WHO CNS 2021), doi:10.1093/neuonc/noab106",
    derivation:
      "Diffuse gliomas are graded 2, 3 or 4 under WHO CNS 2021, and all three grades are malignant. The predicted grade group is therefore malignant by definition of the grading system, not by a model decision.",
    reason: null,
    limitations: MALIGNANCY_LIMITATIONS,
    ...overrides,
  };
}

export function notDerivableMalignancy(): WhoGradeMalignancy {
  return {
    status: "not_derivable",
    call: null,
    is_prediction: false,
    derived_from: null,
    basis:
      "WHO Classification of Tumours of the Central Nervous System, 5th edition (WHO CNS 2021), doi:10.1093/neuonc/noab106",
    derivation: null,
    reason:
      "NOT DERIVED \u2014 a benign/malignant statement here is a WHO CNS 2021 definition applied to a predicted grade group, so it exists only when a grade was predicted. No grade is available for this study.",
    limitations: MALIGNANCY_LIMITATIONS,
  };
}

export function supportedPremise(): WhoGradeCohortPremise {
  return {
    status: "supported",
    tumour_type: "glioma",
    tumour_type_label: "Glioma",
    message:
      "The tumour-type classifier predicts glioma, which is consistent with the grade model's cohort. That is agreement between two models, not verification: the classifier was trained on an unrelated dataset and has never been evaluated as a gate for the grade model.",
  };
}

export function contradictedPremise(
  tumourType: "meningioma" | "pituitary" = "meningioma",
): WhoGradeCohortPremise {
  const label = tumourType === "meningioma" ? "Meningioma" : "Pituitary";
  return {
    status: "contradicted",
    tumour_type: tumourType,
    tumour_type_label: label,
    message:
      `The tumour-type classifier predicts ${label}, which is not a diffuse ` +
      "glioma. The WHO CNS grade model was developed and evaluated on adult " +
      "diffuse glioma only, so a grade for this study falls outside the cohort " +
      `the model was built on and should not be read as a WHO CNS 2021 grade for a ${label}.`,
  };
}

export function withheldMalignancy(
  tumourType: "meningioma" | "pituitary" = "meningioma",
): WhoGradeMalignancy {
  const label = tumourType === "meningioma" ? "Meningioma" : "Pituitary";
  return {
    status: "withheld",
    call: null,
    is_prediction: false,
    derived_from: null,
    contradicted_by: {
      field: "classification.prediction.class_key",
      value: tumourType,
      label,
    },
    basis:
      "WHO Classification of Tumours of the Central Nervous System, 5th edition (WHO CNS 2021), doi:10.1093/neuonc/noab106",
    derivation: null,
    reason:
      "WITHHELD \u2014 a benign/malignant statement here is the WHO CNS 2021 " +
      "definition for diffuse gliomas, applied to the predicted grade group. " +
      `The tumour-type classifier predicts ${label}, which is not a diffuse ` +
      "glioma, so the premise behind that definition is contradicted and no " +
      "malignancy is asserted for this study. This is not a finding that the " +
      "tumour is benign: it is the absence of a claim.",
    limitations: MALIGNANCY_LIMITATIONS,
  };
}

export const CALIBRATION_SOURCE =
  "75-patient inner calibration subset (not the test split). Bin counts are " +
  "small, so these are indicative of where the model is trustworthy, not a " +
  "measured error rate for this study.";

/** The backend's verbatim §7.1 copy, from `inference/grade/reliability.py`. */
export const CALIBRATION_SUPPORT_NOTE =
  "The probability above is the ensemble's output. The bar beside it is how " +
  "much evaluation data supports a probability in that band. Where the count " +
  "is zero, this model's accuracy at this probability has not been measured \u2014 " +
  "the number is not wrong, it is unverified. A probability near the decision " +
  "threshold with no evaluation support behind it should not be read as a " +
  "borderline case; it should be read as a case this model was not evaluated " +
  "on.";

/** The trustworthy top bin: 47 of 49 evaluation patients were grade 4. */
export const MEASURED_BIN = {
  lower: 0.9,
  upper: 1.0,
  n: 49,
  predicted: 0.97,
  observed: 0.959,
  observed_patients: 47,
  support: "measured" as const,
  support_statement:
    "47 of 49 evaluation patients in the 90-100% band were grade 4 (96%).",
  support_bar: 1.0,
};

/**
 * The 0.5-0.6 band: zero evaluation patients, which is where the real
 * BraTS-SSA studies land and where the 0.5 threshold hides the problem.
 */
export const EMPTY_BIN = {
  lower: 0.5,
  upper: 0.6,
  n: 0,
  predicted: null,
  observed: null,
  observed_patients: null,
  support: "none" as const,
  support_statement:
    "No evaluation patients in this probability band. This model's accuracy " +
    "between 50% and 60% has not been measured.",
  support_bar: 0.0,
};

/** n = 6, observed 0.5 — three patients wearing a percentage sign. */
export const THIN_BIN = {
  lower: 0.7,
  upper: 0.8,
  n: 6,
  predicted: 0.757,
  observed: 0.5,
  observed_patients: 3,
  support: "thin" as const,
  support_statement:
    "3 of 6 evaluation patients in the 70-80% band were grade 4. One patient " +
    "moves that fraction by 17 points, so it describes those 6 patients and " +
    "is not an accuracy for this band.",
  support_bar: 0.1224,
};

export const OPERATING_POINT = {
  test_patients: 98,
  sensitivity_grade_4: 0.9747,
  specificity_grade_2_3: 0.4737,
  predicted_grade_4_rate: 87 / 98,
  test_prevalence_grade_4: 79 / 98,
  training_patients_grade_4: 396,
  training_patients_lower_grade: 99,
  summary:
    "On its own 98-patient test split this model returned grade 4 for 87 of " +
    "98 studies and identified fewer than half of the grade 2/3 patients " +
    "(specificity 0.47, sensitivity 0.97). It was trained on 396 grade-4 " +
    "against 99 lower-grade patients. Grade 4 is its majority answer, so a " +
    "grade-4 result carries less information than a grade 2-3 one.",
};

/** A unanimous ensemble in the one calibration bin that is trustworthy. */
export function decisiveReliability(
  overrides: Partial<NonNullable<WhoGradeInfo["reliability"]>> = {},
): NonNullable<WhoGradeInfo["reliability"]> {
  return {
    status: "decisive",
    probability: 0.91,
    threshold: 0.5,
    distance_from_threshold: 0.41,
    seed_agreement: {
      unanimous: true,
      total: 3,
      above_threshold: 3,
      below_threshold: 0,
      per_seed: [
        { seed: 20240517, probability_grade_4: 0.93 },
        { seed: 20240518, probability_grade_4: 0.9 },
        { seed: 20240519, probability_grade_4: 0.9 },
      ],
      spread: 0.03,
    },
    calibration_bin: MEASURED_BIN,
    calibration_source: CALIBRATION_SOURCE,
    calibration_patients: 75,
    calibration_note: CALIBRATION_SUPPORT_NOTE,
    operating_point: OPERATING_POINT,
    message: "All 3 models in the ensemble place this study on the same side of the decision threshold.",
    ...overrides,
  };
}

/**
 * The real `BraTS-SSA-00040`: mean 0.5176 from seeds 0.4106 / 0.7762 / 0.3660,
 * so two of three members predict grade 2-3 while the panel says grade 4.
 */
export function unresolvedReliability(
  overrides: Partial<NonNullable<WhoGradeInfo["reliability"]>> = {},
): NonNullable<WhoGradeInfo["reliability"]> {
  return {
    status: "unresolved",
    probability: 0.5176,
    threshold: 0.5,
    distance_from_threshold: 0.0176,
    seed_agreement: {
      unanimous: false,
      total: 3,
      above_threshold: 1,
      below_threshold: 2,
      per_seed: [
        { seed: 20240517, probability_grade_4: 0.4106 },
        { seed: 20240518, probability_grade_4: 0.7762 },
        { seed: 20240519, probability_grade_4: 0.366 },
      ],
      spread: 0.4102,
    },
    calibration_bin: EMPTY_BIN,
    calibration_source: CALIBRATION_SOURCE,
    calibration_patients: 75,
    calibration_note: CALIBRATION_SUPPORT_NOTE,
    operating_point: OPERATING_POINT,
    message:
      "The three models in this ensemble do not agree on which side of the " +
      "decision threshold this study falls: 2 of 3 predict grade 2-3. The " +
      "reported group is the mean of their probabilities, which is the locked " +
      "output and is unchanged — but it is one threshold crossing away from " +
      "the opposite answer, and should not be read as a settled call.",
    ...overrides,
  };
}

/** The real `BraTS-SSA-00040`, end to end. */
export function unresolvedGrade4(overrides: Partial<WhoGradeInfo> = {}): WhoGradeInfo {
  return grade4({
    probability_grade_4: 0.5176,
    probability_grade_2_3: 0.4824,
    reliability: unresolvedReliability(),
    ...overrides,
  });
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
    malignancy: derivedMalignancy("4"),
    reliability: decisiveReliability(),
    cohort_premise: supportedPremise(),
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
    malignancy: derivedMalignancy("2-3"),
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
    malignancy: notDerivableMalignancy(),
    cohort_premise: null,
    provenance: null,
    per_slice: null,
    message,
    disclaimer: GRADE_DISCLAIMER,
    limitations: GRADE_LIMITATIONS,
    warnings: [],
  };
}
