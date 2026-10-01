import type { WhoGradeInfo } from "../types/api";

/**
 * The verbatim `who_grade` block the production API returned for a real
 * end-to-end run.
 *
 * Captured from the smoke test recorded in
 * `docs/who_grade_production_integration.md`: a real UCSF-PDGM study
 * (UCSF-PDGM-004, TRAIN split — the held-out test cohort was not touched)
 * uploaded through `POST /api/v1/predict`, segmented by the trained 3D U-Net,
 * and graded by the three frozen Phase 24 checkpoints.
 *
 * It exists so that one frontend test renders what the backend ACTUALLY
 * sends rather than what a hand-written fixture says it sends. The two can
 * drift — a renamed field, a nested shape, a probability arriving as a string
 * — and a fixture written against the schema would not notice. Do not
 * "tidy" this object: its value is that nobody wrote it.
 *
 * UCSF-PDGM is a public dataset (DOI 10.7937/tcia.bdgf-8v37, CC BY 4.0) and
 * this payload carries no patient identifier.
 *
 * The `malignancy` block and `provenance.grade_2_3_separation` were added by
 * re-running the captured payload through `build_who_grade_info` — the backend
 * function that serves every `who_grade` block — with the live
 * `GRADE_2_3_SEPARATION` constant, and pasting its output. Neither was
 * hand-written, which is the property this fixture exists to preserve. The
 * malignancy is computed on read, and the separation finding is a constant the
 * service attaches to every provenance, so this is what the API now returns for
 * that same run.
 */
export const REAL_WHO_GRADE_PAYLOAD = {
  "status": "completed",
  "classification": "WHO CNS Grade 4",
  "grade_group": "4",
  "description": "The model places this study in the WHO CNS 2021 grade 4 group. The model is binary and does not identify the tumour's histological or molecular type.",
  "probability_grade_4": 0.998901244997978,
  "probability_grade_2_3": 0.001098755002021945,
  "threshold": 0.5,
  "malignancy": {
    "status": "derived",
    "call": "malignant",
    "is_prediction": false,
    "derived_from": {
      "field": "who_grade.grade_group",
      "value": "4",
      "display": "WHO CNS Grade 4"
    },
    "basis": "WHO Classification of Tumours of the Central Nervous System, 5th edition (WHO CNS 2021), doi:10.1093/neuonc/noab106",
    "derivation": "Diffuse gliomas are graded 2, 3 or 4 under WHO CNS 2021, and all three grades are malignant. The predicted grade group is therefore malignant by definition of the grading system, not by a model decision.",
    "reason": null,
    "contradicted_by": null,
    "limitations": [
      "This is conditional on the tumour being a diffuse glioma. The system cannot establish that: the tumour-type classifier was trained on an unrelated dataset and has never been evaluated as a gate for the grade model, so it is not used as one. On a meningioma, a pituitary tumour, a metastasis or a non-tumour finding, the premise fails and this statement does not apply.",
      "This is a definition applied to a model's output, not a measurement. It inherits every error the grade prediction makes, and it carries no accuracy figure of its own because no benign/malignant ground truth exists in either training dataset.",
      "No benign result is possible here. WHO CNS grade 1 entities are outside the grade model's cohort, so the absence of a benign call is a limit of the cohort and not evidence that a tumour is malignant.",
      "Malignant is not a statement about prognosis, stage or treatment. No cancer stage is produced anywhere in this system."
    ]
  },
  "cohort_premise": {
    "status": "unknown",
    "tumour_type": null,
    "tumour_type_label": null,
    "message": "No tumour type is available for this study, so the premise behind the grade \u2014 that the tumour is a diffuse glioma \u2014 could not be checked."
  },
  "provenance": {
    "model_version": "who-grade-resnet18-roi-v2",
    "phase": "24",
    "experiment": "grade_resnet18_roi_v2",
    "architecture": "Ensemble of 3 ResNet-18 networks (torchvision layout, ImageNet initialisation at training time) with a 4-channel stem [T1c, FLAIR, T2, whole-tumour mask] and a single-logit head. Each network scores every selected axial slice; the slice probabilities are averaged into one patient probability per network, and the three patient probabilities are averaged into the reported figure.",
    "task": "Binary WHO CNS 2021 grade group: grade 4 versus grade 2-3. Not a three-class grade 2 / grade 3 / grade 4 classifier.",
    "grading_edition": "WHO CNS 2021 (doi:10.1093/neuonc/noab106)",
    "dataset_version": "UCSF-PDGM-v5",
    "dataset_doi": "10.7937/tcia.bdgf-8v37",
    "dataset_license": "CC BY 4.0",
    "preprocessing": "Each modality and the segmentation are reoriented to canonical RAS. The whole-tumour mask is (segmentation > 0). Its in-plane projection gives one bounding box per study, squared, scaled by 1.75x for context and slid inside the slice. Up to 20 axial slices holding at least 32 tumour voxels are chosen by np.linspace over the qualifying set. Each crop is resampled to 128x128 (bilinear for the MRI channels, nearest for the mask, re-binarised at 0.5), clipped to its own 0.5/99.5 percentiles and min-max scaled to [0, 1]. The MRI channels are then standardised by the channel statistics fitted on the 298 training patients; the mask is not.",
    "preprocessing_version": "roi_v2_cf1.75_volume_box_128_clip0.5-99.5_minmax_mask_unstandardised",
    "input_channels": [
      "t1c",
      "flair",
      "t2",
      "mask"
    ],
    "roi_context_factor": 1.75,
    "roi_size": 128,
    "min_tumour_pixels_per_slice": 32,
    "max_slices": 20,
    "valid_slices": 20,
    "selected_slices": [
      85,
      87,
      89,
      91,
      94,
      96,
      98,
      100,
      102,
      104,
      107,
      109,
      111,
      113,
      115,
      117,
      120,
      122,
      124,
      126
    ],
    "dropped_slices": 0,
    "tumour_voxels": 38694,
    "roi_box": [
      35,
      123,
      38,
      126
    ],
    "epoch": 8,
    "ensemble_size": 3,
    "seeds": [
      20240517,
      20240518,
      20240519
    ],
    "per_model": [
      {
        "seed": 20240517,
        "probability_grade_4": 0.9999874591827392,
        "checkpoint_id": "7a66ec5a208f"
      },
      {
        "seed": 20240518,
        "probability_grade_4": 0.9999621540307999,
        "checkpoint_id": "3e8eafda31b6"
      },
      {
        "seed": 20240519,
        "probability_grade_4": 0.9967541217803955,
        "checkpoint_id": "c7d45c9dff5b"
      }
    ],
    "slice_aggregation": "mean",
    "ensemble_aggregation": "mean_probability",
    "threshold": 0.5,
    "checkpoint_ids": {
      "20240517": "7a66ec5a208f",
      "20240518": "3e8eafda31b6",
      "20240519": "c7d45c9dff5b"
    },
    "channel_statistics_id": "d64458f8f983",
    "channel_statistics_source": "fitted on 298 training patients; never recomputed from validation, test or uploaded data",
    "mask_source": "whole-tumour mask derived from the segmentation this job's 3D U-Net produced for the uploaded study",
    "compat_fingerprint": "57d2d3a1bd6c",
    "held_out_test_metrics": {
      "n_patients": 98,
      "balanced_accuracy": 0.7242,
      "roc_auc": 0.9487,
      "sensitivity_grade_4": 0.9747,
      "specificity_grade_2_3": 0.4737,
      "brier_score": 0.0783,
      "expected_calibration_error": 0.0621,
      "calibrated": false,
      "primary_metric": "balanced_accuracy",
      "evaluated_once_on": "2026-10-01"
    },
    "grade_2_3_separation": {
      "measured": true,
      "verdict": "no_separation",
      "auc_2_vs_3": 0.4889,
      "ci_95": [
        0.3626,
        0.6294
      ],
      "n_patients": 80,
      "n_grade_2": 45,
      "n_grade_3": 35,
      "grade_3_recall": 0.0,
      "grade_3_recall_ci": [
        0.0,
        0.099
      ],
      "evaluation": "out-of-fold, repeated 5-fold stratified cross-validation over the 397 development patients; the frozen test split was not opened",
      "phase": "25",
      "experiment": "grade_3class_exploratory",
      "status": "exploratory",
      "reference": "docs/grade_3class_exploratory_results.md",
      "summary": "A 3-class model trained on the same ROI could not separate grade 2 from grade 3: AUC 0.489 (95% CI 0.363-0.629), an interval that contains chance. It identified none of the 35 grade-3 patients. Grade 2-3 is reported as one group because the distinction is not recoverable here, not only because the test split is too small to measure it."
    },
    "inference_seconds": 1.216,
    "inference_timestamp": "2026-10-01T06:14:16.415775+00:00",
    "device": "cpu"
  },
  "per_slice": [
    {
      "slice_index": 85,
      "probability_grade_4": 0.97880885998408
    },
    {
      "slice_index": 87,
      "probability_grade_4": 0.9993311762809753
    },
    {
      "slice_index": 89,
      "probability_grade_4": 0.9999129176139832
    },
    {
      "slice_index": 91,
      "probability_grade_4": 0.9999920924504598
    },
    {
      "slice_index": 94,
      "probability_grade_4": 0.9999984502792358
    },
    {
      "slice_index": 96,
      "probability_grade_4": 0.9999988079071045
    },
    {
      "slice_index": 98,
      "probability_grade_4": 0.9999965826670328
    },
    {
      "slice_index": 100,
      "probability_grade_4": 0.9999967416127523
    },
    {
      "slice_index": 102,
      "probability_grade_4": 0.9999981721242269
    },
    {
      "slice_index": 104,
      "probability_grade_4": 0.9999993244806925
    },
    {
      "slice_index": 107,
      "probability_grade_4": 0.9999993244806925
    },
    {
      "slice_index": 109,
      "probability_grade_4": 0.9999962647755941
    },
    {
      "slice_index": 111,
      "probability_grade_4": 0.9999993244806925
    },
    {
      "slice_index": 113,
      "probability_grade_4": 1.0
    },
    {
      "slice_index": 115,
      "probability_grade_4": 1.0
    },
    {
      "slice_index": 117,
      "probability_grade_4": 1.0
    },
    {
      "slice_index": 120,
      "probability_grade_4": 0.9999999602635702
    },
    {
      "slice_index": 122,
      "probability_grade_4": 1.0
    },
    {
      "slice_index": 124,
      "probability_grade_4": 0.9999991655349731
    },
    {
      "slice_index": 126,
      "probability_grade_4": 0.9999977350234985
    }
  ],
  "message": null,
  "disclaimer": "Research decision-support output \u2014 not a clinical diagnosis. This is a model-predicted WHO CNS grade group from a single-centre research model that has not been clinically validated, and it must be reviewed by a qualified medical professional.",
  "limitations": [
    "Single-centre development and evaluation (UCSF-PDGM). Nothing measures transfer to another scanner, protocol or population.",
    "Binary target. The model predicts grade 4 versus grade 2-3 as one group and cannot distinguish grade 2 from grade 3.",
    "The grade 2-3 class is small: 19 patients in the held-out test cohort. At the locked 0.5 threshold the ensemble reached 0.474 specificity on that class, so a grade 2-3 study is often called grade 4.",
    "The tumour segmentation is a model input, so the grade presumes a segmentation of the quality present in the development dataset.",
    "The reported probability is uncalibrated (Brier 0.0783, ECE 0.0621). It is the model's output, not a clinically calibrated probability for this patient.",
    "No clinical validation and no claim of clinical effectiveness."
  ],
  "warnings": []
} as unknown as WhoGradeInfo;
