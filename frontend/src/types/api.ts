export type InferenceSource = "unavailable" | "mock" | "pytorch";

export type CaseStatus = "CREATED" | "UPLOADING" | "VALIDATING" | "READY" | "FAILED" | string;

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  inference_source: InferenceSource | string;
  /** False is a normal state: classification is additive to segmentation. */
  classifier_loaded?: boolean;
  /** False is a normal state: the WHO-grade ensemble is additive too. */
  who_grade_loaded?: boolean;
  /** ok or error. Present when the API probed the database. */
  database?: string;
  /** ok, error, or memory. memory is the single-process stand-in. */
  broker?: string;
  /** available, unavailable, or embedded. */
  worker?: string;
  /** Simultaneous inference jobs allowed on the accelerator. This is 1. */
  gpu_concurrency_limit?: number;
}

export interface ModelInfoResponse {
  checkpoint_id: string | null;
  dataset_version: string | null;
  trained_on_split: string | null;
  headline_metrics: Record<string, number> | null;
  num_classes: number;
  input_modalities: string[];
  model_loaded: boolean;
  inference_source: InferenceSource | string;
  message: string;
  classification?: Record<string, unknown> | null;
  who_grade?: Record<string, unknown> | null;
}

/** Ingest profile record. Absent fields mean no profile was recorded. */
export interface IngestFileProvenance {
  slot: string;
  nifti_version: 1 | 2;
  fields_cleared: string[];
  extension_ecodes_cleared: number[];
  pre_voxel_gap_cleared: boolean;
}

export interface IngestDeidentification {
  recorded: boolean;
  profile_id: string | null;
  profile_version: string | null;
  status: "applied" | "not_recorded";
  applied_at: string | null;
  passed: boolean | null;
  categories_removed: string[];
  categories_retained: string[];
  unsupported_fields: string[];
  files: IngestFileProvenance[];
  disclaimer: string | null;
  statement: string;
  packet_note: string;
  residual_limitations: string[];
}

export interface IngestProfileDocument {
  profile_id: string;
  profile_version: string;
  label: string;
  inventory_path: string;
  disclaimer: string;
  description: string;
  removed: { field: string; where: string; action: string }[];
  retained: { field: string; where: string; action: string }[];
  rejected: { condition: string; behavior: string }[];
  residual_limitations: string[];
  historical_cases: string;
  filename_handling: string;
  reference_volumes: string;
  packet_distinction: string;
  out_of_scope: string[];
}

export interface ModalityFileInfo {
  modality: string;
  /** Storage basename. Not the name supplied by the client. */
  original_filename: string;
  size_bytes: number;
  shape: number[] | null;
  spacing: number[] | null;
  warnings: string[];
}

export interface SpatialChecks {
  shape_consistent: boolean | null;
  affine_consistent: boolean | null;
  spacing_consistent: boolean | null;
  notes: string[];
}

export interface CaseValidationReport {
  modalities: Record<string, boolean>;
  spatial: SpatialChecks;
  warnings: string[];
  ready_for_prediction: boolean;
  ready_for_evaluation: boolean;
}

export type ReferenceType = "adc" | "rcbv" | "mrs_map";

/** A stored reference map. No filesystem path and no derived statistic. */
export interface ReferenceVolumeInfo {
  reference_id: string;
  reference_type: ReferenceType;
  reference_label: string;
  original_filename: string;
  size_bytes: number;
  content_sha256: string;
  shape: number[];
  spacing: number[];
  geometry_compatible: boolean;
  geometry_detail: string;
  created_at: string;
  updated_at: string;
}

/** target.md §7.11 is `disclaimer`. `volume` is null when the study has none. */
export interface ReferenceVolumeView {
  present: boolean;
  disclaimer: string;
  volume: ReferenceVolumeInfo | null;
}

export interface CaseResponse {
  case_id: string;
  status: CaseStatus;
  created_at: string;
  subject_id?: string | null;
  subject_label?: string | null;
  study_date?: string | null;
  timepoint_label?: string | null;
  modalities_present: string[];
  has_ground_truth: boolean;
  total_bytes: number;
  files: ModalityFileInfo[];
  validation: CaseValidationReport | null;
  error: string | null;
  detail: string | null;
  inference: string;
  ingest_deidentification?: IngestDeidentification;
}

export interface CaseCreateResponse {
  case_id: string;
  status: CaseStatus;
  created_at: string;
  modalities_present: string[];
  has_ground_truth: boolean;
  /** Short-lived HMAC-signed token for direct file uploads to the backend. */
  upload_token: string | null;
  /** Absolute URL of the backend for direct uploads (bypasses Vercel proxy). */
  upload_base_url: string | null;
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string | null;
  readonly caseId: string | null;
  /** Server-side validation messages keyed by field name (never echoes values). */
  readonly fields: Record<string, string>;

  constructor(
    message: string,
    status: number,
    code: string | null = null,
    caseId: string | null = null,
    fields: Record<string, string> = {},
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.caseId = caseId;
    this.fields = fields;
  }
}

export function parseApiError(status: number, body: unknown): ApiError {
  if (typeof body === "object" && body !== null) {
    const record = body as Record<string, unknown>;
    const detail = typeof record.detail === "string" ? record.detail : `Request failed (${status}).`;
    const code = typeof record.error === "string" ? record.error : null;
    const caseId = typeof record.case_id === "string" ? record.case_id : null;
    const fields: Record<string, string> = {};
    if (Array.isArray(record.fields)) {
      for (const item of record.fields) {
        if (item && typeof item.field === "string" && typeof item.message === "string") {
          fields[item.field] ??= item.message;
        }
      }
    }
    return new ApiError(detail, status, code, caseId, fields);
  }
  return new ApiError(`Request failed (${status}).`, status);
}

// ── Authentication ──────────────────────────────────────────────────────────

export interface AuthUser {
  id: string;
  full_name: string;
  email: string;
  role: string;
  created_at: string | null;
  last_login_at: string | null;
}

export interface AuthSessionResponse {
  user: AuthUser;
  csrf_token: string;
  session_expires_at: string;
}

export interface MessageResponse {
  message: string;
}

export type JobStatus = "QUEUED" | "RUNNING" | "COMPLETED" | "FAILED" | string;

export interface JobStatusResponse {
  job_id: string;
  case_id: string;
  job_type: string;
  status: JobStatus;
  progress: number;
  inference_source: InferenceSource | string;
  model_version: string | null;
  result_id: string | null;
  error_code: string | null;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

/** Key of a nested BraTS region. Matches `TumorRegionDef.short`. */
export type CompositeRegionKey = "WT" | "TC" | "ET";

/**
 * Automated extent of a mask, in mm. Distances are between voxel *centres*,
 * so each is up to one voxel width shorter than an edge-to-edge caliper
 * reading. `bidimensional_product_mm2` is not a RANO measurement: RANO needs
 * a reader-chosen slice and reader-drawn perpendiculars.
 */
export interface ExtentStats {
  max_3d_mm: number;
  major_axis_mm: number;
  minor_axis_mm: number;
  bidimensional_product_mm2: number;
  reference_slice_index: number;
  reference_slice_axis: number;
}

export interface RegionMeasurement {
  region: string;
  label: number;
  voxel_count: number;
  volume_mm3: number;
  volume_cm3: number;
  present: boolean;
  bounding_box: { min: number[]; max: number[] } | null;
  /** Voxel index × spacing, with no affine applied. Not a scanner coordinate. */
  centroid_voxel_mm_offset: number[] | null;
  /** The same centroid through the affine; null when none was recorded. */
  centroid_scanner_mm: number[] | null;
  extent: ExtentStats | null;
}

/**
 * Non-enhancing / T2-FLAIR signal: stored labels 1 and 2, excluding label 4.
 *
 * Reported beside WT, TC and ET. Not one of those regions, and not a tumour
 * diagnosis. `caveat` is the specificity limit that travels with the number.
 */
export interface NonEnhancingMeasurement {
  key: "NE";
  region: string;
  labels: number[];
  source: "segmentation_mask";
  voxel_count: number;
  volume_mm3: number;
  volume_cm3: number;
  present: boolean;
  bounding_box: { min: number[]; max: number[] } | null;
  centroid_voxel_mm_offset: number[] | null;
  centroid_scanner_mm: number[] | null;
  extent: ExtentStats | null;
  caveat: string;
}

/** A nested region: the union of several BraTS labels, with no single label. */
export interface CompositeRegionMeasurement {
  key: CompositeRegionKey;
  region: string;
  labels: number[];
  voxel_count: number;
  volume_mm3: number;
  volume_cm3: number;
  present: boolean;
  bounding_box: { min: number[]; max: number[] } | null;
  centroid_voxel_mm_offset: number[] | null;
  centroid_scanner_mm: number[] | null;
  extent: ExtentStats | null;
}

/**
 * Ratios off the volumes. A ratio whose denominator is empty is `null`, never
 * 0 — "no core was segmented" and "the core is 0% necrotic" differ.
 */
export interface DerivedMeasures {
  enhancing_tumor_present: boolean;
  necrotic_fraction_of_core: number | null;
  edema_to_core_ratio: number | null;
}

export interface Measurements {
  synthetic: boolean;
  description: string | null;
  voxel_spacing_mm: number[] | null;
  voxel_volume_mm3: number;
  foreground_voxels: number;
  foreground_volume_mm3: number;
  foreground_volume_cm3: number;
  regions: RegionMeasurement[] | null;
  composites: CompositeRegionMeasurement[] | null;
  /**
   * Absent on results stored before this measurement existed. Missing stays
   * null and must not be shown as 0.
   */
  non_enhancing?: NonEnhancingMeasurement | null;
  derived: DerivedMeasures | null;
}

export interface DiceMetric {
  value: number;
  both_empty: boolean;
}

export interface HD95Metric {
  value_mm: number | null;
  defined: boolean;
  reason: string | null;
}

export interface PerClassMetrics {
  class_name: string;
  label: number;
  dice: DiceMetric | null;
  hd95: HD95Metric | null;
}

export interface CompositeMetrics {
  key: CompositeRegionKey;
  class_name: string;
  labels: number[];
  dice: DiceMetric | null;
  hd95: HD95Metric | null;
}

/**
 * Which BraTS numbering a segmentation was written in: 2021 labels enhancing
 * tumour 4, 2023 (what BraTS-Africa ships) labels it 3, and 2024 post-treatment
 * labels it 3 with a resection cavity at 4. Uploads may use any of the three;
 * everything this app displays is on the 2021 labels.
 */
export type LabelConvention = "brats2021" | "brats2023" | "brats2024";

export interface EvaluationInfo {
  available: boolean;
  ground_truth_available: boolean;
  per_class: PerClassMetrics[] | null;
  /** Mean over the per-label classes. Not the BraTS-convention mean. */
  mean_dice: DiceMetric | null;
  mean_hd95: HD95Metric | null;
  per_composite: CompositeMetrics[] | null;
  /** Mean over WT/TC/ET — the BraTS convention. A different number. */
  mean_composite_dice: DiceMetric | null;
  mean_composite_hd95: HD95Metric | null;
  /**
   * Which BraTS numbering the uploaded ground truth used. "brats2023" (as
   * BraTS-Africa ships) means its enhancing tumour was read from label 3, and
   * "brats2024" that it was read from label 3 with label 4 taken as a resection
   * cavity. The metrics above are always on the canonical labels either way.
   */
  ground_truth_label_convention?: LabelConvention | null;
  /**
   * Ground-truth voxels labelled resection cavity, which were scored as
   * background because no class names them. Only set for "brats2024"; null
   * means the question does not arise, not that the count was zero.
   */
  ground_truth_resection_cavity_voxels?: number | null;
}

/**
 * How much this study's intensity distribution resembles the reference set.
 *
 * Indicative, never a gate and never a verdict. `not_available` means no
 * comparison was made — it is NOT a passing result, and the UI must not render
 * it as one.
 */
export type InputSimilarityStatus =
  | "below_reference"
  | "within_reference"
  | "above_reference"
  | "not_available";

export interface InputSimilarityInfo {
  status: InputSimilarityStatus;
  /** Mean of IQR / (p95 - p5) over the four modalities' foreground. */
  mean_bulk_fraction: number | null;
  per_modality_bulk_fraction: Record<string, number>;
  reference_range: number[] | null;
  reference_n: number | null;
  comparison_domain: string | null;
  comparison_range: number[] | null;
  detail: string;
}

export type SlotPlausibilityStatus = "plausible" | "implausible" | "not_available";

/** One intensity relationship the slot check measures, in plain language. */
export interface SlotRelation {
  id: string;
  asserts: string;
}

/** What a given slot swap did in testing. `of` is the denominator, always 15. */
export interface SlotSwapDetection {
  swap: string[];
  caught: number;
  of: number;
}

/**
 * Whether the four volumes look like the slots they were declared in.
 *
 * A reader who uploads T1ce into the T2 slot gets a confident, completely
 * invalid segmentation; this is the warning for that. Three things it is not:
 *
 *  - It is **not a gate and not a reassignment.** Slot identity stays the
 *    user's declaration; this only reports that the declaration and the images
 *    disagree. Never render it as a suggested correction.
 *  - `plausible` is the **absence of a contradiction, not a confirmation.**
 *    `blind_spot` states what the check cannot see — a T1/T1ce swap was caught
 *    in 1 of 15 studies — and must be rendered with a passing result, not only
 *    with a failing one.
 *  - `not_available` means no check was made. Never style it as a pass.
 *
 * `note` carries the server's exact wording for an implausible result and is
 * null otherwise. Render it; do not write your own.
 */
export interface SlotPlausibilityInfo {
  status: SlotPlausibilityStatus;
  /** Signed margin per relation; positive means the relation held. */
  margins: Record<string, number>;
  failed_relations: string[];
  relations: SlotRelation[];
  swap_detection: SlotSwapDetection[];
  evidence?: string | null;
  blind_spot?: string | null;
  detail: string;
  note?: string | null;
}

/**
 * The backend's authoritative provenance verdict for a stored result
 * (backend/app/services/provenance.py). Anything other than these literal
 * values must be treated as invalid by clients.
 */
export type ProvenanceStatus = "verified_real" | "synthetic" | "invalid";

export interface ProvenanceInfo {
  /** "pytorch" | "mock" as recorded, or "unknown" when it was missing. */
  inference_source: string;
  model_version: string | null;
  checkpoint_id: string | null;
  /** null when the result never recorded the flag — never defaulted. */
  synthetic: boolean | null;
  inference_timestamp: string | null;
  description: string | null;
  status: ProvenanceStatus;
  issues: string[];
  case_id: string | null;
  job_id: string | null;
  input_sha256: Record<string, string> | null;
  segmentation_sha256: string | null;
}

// ── Tumour-type classification ──────────────────────────────────────────────
//
// A SECOND, independent pipeline from segmentation. Read `status` first:
// `prediction` is non-null only when status is "completed". Every other
// status means no model produced a label for this case, and the UI must say
// so rather than rendering an empty or placeholder prediction.
//
//   completed       a trained classifier read this case's MRI
//   not_available   no classifier is registered on the server
//   failed          a classifier is loaded but this case could not be classified
//   not_applicable  the segmentation holds no tumour region to classify

export type ClassificationStatus =
  | "completed"
  | "not_available"
  | "failed"
  | "not_applicable";

export interface ClassProbability {
  class_key: string;
  label: string;
  probability: number;
}

export interface TumourTypePrediction {
  class_key: string;
  label: string;
  /** Mean probability across the aggregated slices, in [0, 1]. */
  confidence: number;
  description: string;
  probabilities: ClassProbability[];
}

/**
 * A task the selected dataset does not support. This is NOT an optional
 * prediction that happens to be missing — the backend states it explicitly so
 * a client can render "not implemented" rather than inventing a value.
 */
export interface UnsupportedTask {
  status: "not_implemented";
  reason: string;
}

export interface ClassificationProvenance {
  model_version: string | null;
  checkpoint_id: string | null;
  dataset_version: string | null;
  dataset_doi: string | null;
  dataset_license: string | null;
  preprocessing_version: string | null;
  label_mapping_version: string | null;
  architecture: string | null;
  /** Which of the case's four modalities the classifier actually read. */
  source_modality: string | null;
  slices_used: number | null;
  slice_indices: number[] | null;
  roi_source: string | null;
  inference_seconds: number | null;
  inference_timestamp: string | null;
  device: string | null;
  /**
   * The checkpoint's held-out test macro F1 at PATIENT level — a
   * DATASET-level figure. Never render this as the confidence for the case
   * on screen, and always render the level alongside it: patient level is
   * how the product predicts, and the slice-level number below is lower.
   */
  held_out_test_macro_f1: number | null;
  /** Which level the figure above was computed at, e.g. "patient". */
  held_out_test_macro_f1_level?: string | null;
  /** The same metric per slice. Secondary analysis, never the headline. */
  held_out_test_macro_f1_slice_level?: number | null;
}

/**
 * Whether the tumour-type prediction may be read as this study's tumour type.
 *
 * The classifier was trained on non-skull-stripped clinical T1ce at 0.49 mm.
 * This application accepts only skull-stripped BraTS-format studies at 1.0 mm
 * (all four modalities are required to upload), so the classifier is out of
 * domain on every case it is ever given here.
 *
 * Read `status` structurally and render a headline tumour type ONLY on
 * "asserted". `prediction` stays populated on "withheld": the model really did
 * output that distribution, and the UI still shows it. What "withheld" denies
 * is that the output is a finding about the patient.
 *
 * Why the headline and not just a caution: WHO CNS 2021 grades meningioma
 * 1-3, so a "Meningioma" headline beside the grade panel's "WHO CNS Grade 4"
 * asserts a combination that does not exist, and a caveat underneath does not
 * reach a reader who takes the headline.
 */
export interface TumourTypeCall {
  status: "asserted" | "withheld";
  input_domain?: string | null;
  reason?: string | null;
  summary?: string | null;
  note?: string | null;
  measured?: {
    checked_on?: string;
    method?: string;
    studies?: number;
    correct?: number;
    cohorts?: { name: string; studies: number; correct: number }[];
    comparison_figshare_test_macro_f1?: number;
    note?: string;
  } | null;
}

export interface ClassificationInfo {
  status: ClassificationStatus;
  prediction: TumourTypePrediction | null;
  call?: TumourTypeCall | null;
  who_grade: UnsupportedTask;
  benign_malignant: UnsupportedTask;
  provenance: ClassificationProvenance | null;
  message: string | null;
  disclaimer: string;
  warnings: string[];
}

// ── WHO CNS grade group ─────────────────────────────────────────────────────
//
// A THIRD independent pipeline, separate from both segmentation and the
// tumour-type classifier. Read `status` first: a grade appears only when
// status is "completed". Every other status means no model produced a grade
// for this study, and the UI must say so rather than rendering a placeholder.
//
//   completed       the locked three-model ensemble graded this study
//   not_available   no grade model is registered on the server
//   failed          a grade model is loaded but this study could not be graded
//   not_applicable  the segmentation holds no region the locked rule can score
//
// The model is BINARY: grade 4 versus grade 2-3 as one class. `grade_group`
// is therefore "4" or "2-3" and never "2" or "3", and no part of the UI may
// split the 2-3 group into two predictions the model cannot make.

export type WhoGradeStatus =
  | "completed"
  | "not_available"
  | "failed"
  | "not_applicable";

export type WhoGradeGroup = "4" | "2-3";

export interface WhoGradePerModel {
  seed: number;
  probability_grade_4: number;
  checkpoint_id: string | null;
}

export interface WhoGradePerSlice {
  slice_index: number;
  probability_grade_4: number;
}

export interface WhoGradeProvenance {
  model_version: string | null;
  phase?: string | null;
  experiment?: string | null;
  architecture: string | null;
  task?: string | null;
  grading_edition?: string | null;
  dataset_version: string | null;
  dataset_doi?: string | null;
  dataset_license?: string | null;
  preprocessing?: string | null;
  preprocessing_version?: string | null;
  input_channels?: string[] | null;
  roi_context_factor: number | null;
  roi_size?: number | null;
  min_tumour_pixels_per_slice?: number | null;
  max_slices?: number | null;
  /** How many axial slices were actually scored for this study. */
  valid_slices: number | null;
  selected_slices?: number[] | null;
  dropped_slices?: number | null;
  tumour_voxels?: number | null;
  roi_box?: number[] | null;
  epoch?: number | null;
  ensemble_size: number | null;
  seeds?: number[] | null;
  per_model?: WhoGradePerModel[] | null;
  slice_aggregation?: string | null;
  ensemble_aggregation?: string | null;
  threshold?: number | null;
  checkpoint_ids?: Record<string, string> | null;
  channel_statistics_id?: string | null;
  channel_statistics_source?: string | null;
  /** Where the whole-tumour mask came from — THIS job's segmentation. */
  mask_source?: string | null;
  compat_fingerprint?: string | null;
  /**
   * The ensemble's own held-out test figures. DATASET-level: they describe
   * the 98-patient cohort, never the study on screen, and must never be
   * rendered as this patient's probability.
   */
  held_out_test_metrics?: Record<string, number | boolean | string> | null;
  /**
   * Why grade 2 and grade 3 are reported as one group, as a measurement
   * rather than an assertion: the Phase 25 exploratory out-of-fold result on
   * 80 lower-grade development patients. Also DATASET level — a property of
   * the model, never of the study on screen.
   */
  grade_2_3_separation?: {
    verdict?: string;
    auc_2_vs_3?: number;
    ci_95?: number[];
    n_patients?: number;
    n_grade_2?: number;
    n_grade_3?: number;
    grade_3_recall?: number;
    summary?: string;
    evaluation?: string;
    status?: string;
    reference?: string;
  } | null;
  inference_seconds: number | null;
  inference_timestamp: string | null;
  device: string | null;
}

/**
 * Benign / malignant — a WHO CNS 2021 definition applied to the predicted
 * grade group, NOT a model prediction.
 *
 * The shape is the safeguard. There is no probability or confidence field,
 * because there is no model here to be confident: under WHO CNS 2021 every
 * diffuse glioma of grade 2 and above is malignant, so the call follows from
 * `grade_group` by definition. `is_prediction` is a literal `false` so a
 * client reads that structurally instead of parsing prose, and `call` has no
 * `"benign"` member — WHO CNS grade 1 entities are outside the grade model's
 * cohort, so the absence of a benign call is a limit of the cohort and must
 * never be rendered as evidence against one.
 */
export interface WhoGradeMalignancy {
  status: "derived" | "not_derivable" | "withheld";
  call: "malignant" | null;
  is_prediction: false;
  derived_from?: {
    field?: string;
    value?: string;
    display?: string;
  } | null;
  basis?: string | null;
  derivation?: string | null;
  /** Why nothing was stated. Present on `not_derivable` and `withheld`. */
  reason?: string | null;
  /**
   * On `withheld`: the tumour-type prediction that contradicted the glioma
   * premise, so a client can name what withheld the statement rather than
   * reporting an unexplained absence.
   */
  contradicted_by?: {
    field?: string;
    value?: string;
    label?: string;
  } | null;
  /**
   * Required, and its first entry is the premise the statement rests on: that
   * the tumour is a diffuse glioma, which this system cannot establish. A
   * client that drops it misrepresents the output.
   */
  limitations: string[];
}

/**
 * Whether this study falls in the cohort the grade model was built on.
 *
 * The grade model was developed on adult diffuse glioma and runs on any
 * segmented study — it has no tumour-type gate. This records what the
 * tumour-type classifier says about that premise. `supported` is agreement
 * between two models, never verification. The only action it drives is
 * **withholding**: a contradicted premise suppresses the malignancy statement
 * and cautions the grade. It can never add or change a prediction.
 */
export interface WhoGradeCohortPremise {
  status: "supported" | "contradicted" | "unknown";
  tumour_type?: string | null;
  tumour_type_label?: string | null;
  message?: string | null;
}

/**
 * Whether the three ensemble members agree on the side of the threshold.
 *
 * The locked primary model is the MEAN of the three seeds' probabilities, so
 * the mean can cross the threshold while most members sit on the other side.
 * Measured on `BraTS-SSA-00040`: mean 0.5176, seeds 0.4106 / 0.7762 / 0.3660
 * — two of three predict grade 2-3, and the UI printed "WHO CNS Grade 4".
 */
export interface WhoGradeSeedAgreement {
  unanimous: boolean;
  total: number;
  above_threshold: number;
  below_threshold: number;
  per_seed: { seed?: number | null; probability_grade_4: number }[];
  spread?: number | null;
}

/**
 * The model's own observed grade-4 rate among probabilities like this one.
 *
 * `n` is how many evaluation patients populate the bin, and it is the field
 * that makes the rest readable — "50% were grade 4" out of six patients is
 * three patients. `support` says which of the three cases this is and
 * `support_statement` is the server's wording for it.
 *
 * Render `support_statement`, do not compose one. An empty bin must reach the
 * reader as "no evaluation patients in this probability band" and never as a
 * percentage, and that is a sentence the server owns.
 */
export interface WhoGradeCalibrationBin {
  lower: number;
  upper: number;
  /** Evaluation patients in this band. Zero is a real and important value. */
  n: number;
  predicted?: number | null;
  observed?: number | null;
  /** The count behind `observed`. At small n the count is the measurement. */
  observed_patients?: number | null;
  /** `"none"` = empty · `"thin"` = under ten patients · `"measured"`. */
  support: "none" | "thin" | "measured";
  /** The server's sentence for this bin. Rendered verbatim. */
  support_statement: string;
  /** Bar width in [0, 1], relative to the best-populated bin. To draw, not to quote. */
  support_bar: number;
}

/**
 * How much weight the grade probability can carry.
 *
 * Qualifies the grade and never changes it. Render `status === "unresolved"`
 * as a grade that is one threshold crossing from the opposite answer, not as
 * a settled call, and show `calibration_bin` so a reader can tell p = 0.52
 * from p = 0.99 — the 0.5 threshold renders both as the same string.
 */
export interface WhoGradeReliability {
  status: "decisive" | "unresolved" | "unknown";
  probability?: number | null;
  threshold?: number | null;
  distance_from_threshold?: number | null;
  seed_agreement?: WhoGradeSeedAgreement | null;
  calibration_bin?: WhoGradeCalibrationBin | null;
  calibration_source?: string | null;
  /** Evaluation patients across all bins — what `calibration_bin.n` is a
   * fraction of. */
  calibration_patients?: number | null;
  /**
   * The note that must render in the same view as the readout. Server copy:
   * render it, never a local paraphrase, so the two cannot drift.
   */
  calibration_note?: string | null;
  operating_point?: {
    test_patients?: number;
    sensitivity_grade_4?: number;
    specificity_grade_2_3?: number;
    predicted_grade_4_rate?: number;
    test_prevalence_grade_4?: number;
    training_patients_grade_4?: number;
    training_patients_lower_grade?: number;
    summary?: string;
  } | null;
  message?: string | null;
}

export interface WhoGradeInfo {
  status: WhoGradeStatus;
  /** "WHO CNS Grade 4" or "WHO CNS Grade 2–3". */
  classification: string | null;
  grade_group: WhoGradeGroup | null;
  description: string | null;
  /**
   * The ensemble's uncalibrated output. Deliberately NOT called
   * "confidence": it is a model probability, not a calibrated statement
   * about this patient.
   */
  probability_grade_4: number | null;
  probability_grade_2_3: number | null;
  threshold: number | null;
  malignancy?: WhoGradeMalignancy | null;
  reliability?: WhoGradeReliability | null;
  cohort_premise?: WhoGradeCohortPremise | null;
  provenance: WhoGradeProvenance | null;
  per_slice?: WhoGradePerSlice[] | null;
  message: string | null;
  disclaimer: string;
  limitations: string[];
  warnings: string[];
}

export interface ResultResponse {
  result_id: string;
  job_id: string;
  case_id: string;
  status: string;
  inference_source: InferenceSource | string;
  model_version: string | null;
  segmentation: { available: boolean };
  measurements: Measurements;
  evaluation: EvaluationInfo;
  classification?: ClassificationInfo | null;
  who_grade?: WhoGradeInfo | null;
  input_similarity?: InputSimilarityInfo | null;
  slot_plausibility?: SlotPlausibilityInfo | null;
  correction?: CorrectionInfo | null;
  provenance: ProvenanceInfo | null;
  /** Present only for a DICOM-derived research-demonstration result (ED-15). */
  research_demo?: ResearchDemoInfo | null;
  created_at: string;
}

export interface ResearchDemoInfo {
  label: string;
  note: string;
  source: string;
  profile: string | null;
  display_space: string | null;
}

// ─── Subjects and longitudinal comparison ───────────────────────────────────

export interface SubjectResponse {
  subject_id: string;
  label: string;
  /** End of the radiotherapy course; opens the 12-week pseudoprogression window. */
  radiotherapy_end_date: string | null;
  created_at: string;
  updated_at: string;
  case_count: number;
  /** How many studies carry an acquisition date. Below two, no change can be stated. */
  dated_case_count: number;
}

export interface SubjectListResponse {
  subjects: SubjectResponse[];
  total: number;
}

export interface TimepointVolumes {
  whole_tumor_cm3: number | null;
  tumor_core_cm3: number | null;
  enhancing_cm3: number | null;
}

/**
 * Change from the previous timepoint. Populated only when BOTH studies carry an
 * acquisition date — upload order is not time order, and a change with the wrong
 * sign is worse than none.
 */
export interface TimepointChange {
  whole_tumor_cm3: number | null;
  whole_tumor_percent: number | null;
  tumor_core_cm3: number | null;
  tumor_core_percent: number | null;
  enhancing_cm3: number | null;
  enhancing_percent: number | null;
  days_since_previous: number | null;
  whole_tumor_cm3_per_30_days: number | null;
}

export interface TimelineEntry {
  case_id: string;
  study_date: string | null;
  timepoint_label: string | null;
  created_at: string;
  ordering_basis: "study_date" | "upload_time";
  job_id: string | null;
  result_id: string | null;
  analysis_status: string;
  volumes: TimepointVolumes | null;
  change_from_previous: TimepointChange | null;
  change_unavailable_reason: string | null;
  input_similarity_status: InputSimilarityStatus | null;
}

export interface SubjectTimelineResponse {
  subject: SubjectResponse;
  entries: TimelineEntry[];
  /** True when every study carries a date, so the order is time order. */
  fully_dated: boolean;
  registration_note: string;
  response_assessment_note: string;
}

// ─── RANO response assessment ───────────────────────────────────────────────

export type RanoCategory = "CR" | "PR" | "MR" | "SD" | "PD" | "not_evaluable";
export type ClinicalStatus = "improved" | "stable" | "worse";
export type MeasurementSource = "reader_entered" | "automated_extent";
export const RANO_2010_VERSION = "RANO 2010 (high-grade glioma)";
export const RANO_2_VERSION = "RANO 2.0 (2023)";
export const RANO_LGG_VERSION = "RANO-LGG (2011)";
export type CriteriaVersion =
  | typeof RANO_2010_VERSION
  | typeof RANO_2_VERSION
  | typeof RANO_LGG_VERSION;
export type RanoClinicalSetting = "newly_diagnosed_radiotherapy" | "pretreatment";

/** What a reader enters for one study. Inputs only; the category is computed. */
export interface RanoAssessmentInput {
  spd_mm2: number | null;
  measurement_source: MeasurementSource;
  measurable_disease: boolean;
  new_lesion: boolean;
  non_enhancing_progression: boolean;
  steroid_dose_mg: number | null;
  clinical_status: ClinicalStatus;
  criteria_version: CriteriaVersion;
  /** RANO 2.0 baseline rule. Null for RANO 2010 and RANO-LGG. */
  clinical_setting: RanoClinicalSetting | null;
  antiangiogenic_assessment: boolean;
  /**
   * RANO-LGG only. Reader-entered product of perpendicular diameters of the
   * T2/FLAIR target lesion. Not the enhancing SPD and not the automated NE
   * measurement. Omitted by RANO 2010 and RANO 2.0 saves.
   */
  t2_flair_spd_mm2?: number | null;
  new_or_increased_enhancement?: boolean;
  unequivocal_nonmeasurable_progression?: boolean;
  /** Null when the reader did not say. Not the same as false. */
  residual_enhancement?: boolean | null;
}

export interface RanoAssessmentRecordResponse extends RanoAssessmentInput {
  case_id: string;
  updated_at: string;
}

/**
 * What the criteria support saying about one study. When confirmation is
 * outstanding, `category` is "not_evaluable" and `provisional_category` carries
 * what the imaging suggests — a withheld headline, not a hidden one.
 */
export interface RanoTimepointAssessment {
  case_id: string;
  study_date: string;
  timepoint_label: string | null;
  category: RanoCategory;
  provisional_category: Exclude<RanoCategory, "not_evaluable"> | null;
  confirmation_required: boolean;
  confirmed: boolean | null;
  pseudoprogression: boolean;
  is_baseline: boolean;
  spd_mm2: number | null;
  baseline_spd_mm2: number | null;
  nadir_spd_mm2: number | null;
  nadir_date: string | null;
  percent_change_from_baseline: number | null;
  percent_change_from_nadir: number | null;
  days_since_baseline: number | null;
  within_post_radiotherapy_window: boolean;
  /** Which radiotherapy course opened the window this study falls in. */
  post_radiotherapy_window_from: string | null;
  measurement_source: string;
  reasons: string[];
  criteria_version: string;
  /** `reader_entered_t2_flair_product` for RANO-LGG. */
  measurement_basis?: string;
  clinical_setting?: string | null;
  pre_baseline?: boolean;
  antiangiogenic_assessment?: boolean;
  non_enhancing_evaluated?: boolean;
}

export interface RanoCriteriaSet {
  criteria_version: string;
  assessments: RanoTimepointAssessment[];
  excluded_undated_case_ids: string[];
  missing_assessment_case_ids: string[];
  calculator_note: string;
  limitations: string[];
}

export interface SubjectRanoResponse {
  subject: SubjectResponse;
  criteria_version: string;
  assessments: RanoTimepointAssessment[];
  excluded_undated_case_ids: string[];
  missing_assessment_case_ids: string[];
  radiotherapy_end_dates: string[];
  radiotherapy_window_source: RadiotherapyWindowSource;
  calculator_note: string;
  /** Both criteria sets. The fields above remain the RANO 2010 set. */
  criteria_sets?: RanoCriteriaSet[];
  disclaimer?: string;
}

// ─── Key images ─────────────────────────────────────────────────────────────

/**
 * A view a reader marked as worth returning to. A **reference**, not a picture:
 * it is re-rendered from the study's own volume, so it cannot disagree with the
 * imaging it points at.
 */
export interface KeyImageInput {
  modality: "t1" | "t1ce" | "t2" | "flair";
  plane: "axial" | "coronal" | "sagittal";
  slice_index: number;
  brightness: number;
  contrast: number;
  /**
   * The percentile pair the view was windowed at. Optional because key images
   * saved before per-sequence windowing existed do not carry one — those
   * restore at the default rather than at whatever is on screen.
   */
  window_p_low?: number | null;
  window_p_high?: number | null;
  overlay_visible: boolean;
  caption?: string | null;
}

export interface KeyImageResponse extends KeyImageInput {
  key_image_id: string;
  case_id: string;
  created_at: string;
}

export interface KeyImageListResponse {
  key_images: KeyImageResponse[];
  total: number;
  /** Says these are references, since "key image" usually means a picture. */
  storage_note: string;
}

// ─── Captured slice images ──────────────────────────────────────────────────

export type ProvenanceVerdict = "verified_real" | "synthetic" | "invalid";

/**
 * How the overlay was drawn. The same union as the viewer's own
 * `SegmentationViewMode`, declared here because this module is the wire
 * contract and does not import from the viewer's types.
 */
export type CaptureViewMode = "overlay" | "contour" | "mask";

/**
 * The stated view a captured PNG is a rendering of.
 *
 * Every field is required — there is no optional half of a view reference.
 * A key image may lack a percentile pair and restore at the viewer's default;
 * a PNG was rendered at one window, and the server refuses an image that
 * cannot say which. `overlay_visible` means overlay pixels are **in the
 * image**, not that a toggle was on.
 */
export interface SliceCaptureView {
  modality: "t1" | "t1ce" | "t2" | "flair";
  plane: "axial" | "coronal" | "sagittal";
  slice_index: number;
  window_p_low: number;
  window_p_high: number;
  brightness: number;
  contrast: number;
  overlay_visible: boolean;
  /** Null when no overlay was drawn: an absent overlay has no opacity. */
  overlay_opacity: number | null;
  view_mode: CaptureViewMode | null;
  /** Which labels were drawn. Empty when the overlay was off. */
  regions_visible: number[];
  /** What the reader had on screen; the server refuses a stale verdict. */
  displayed_provenance_verdict: ProvenanceVerdict;
  caption?: string | null;
}

/**
 * One stored capture. The provenance block and the image's dimensions are the
 * server's own — stamped from the result's metadata and read from the PNG
 * header — not values the client asserted.
 */
export interface SliceCaptureResponse
  extends Omit<SliceCaptureView, "displayed_provenance_verdict"> {
  capture_id: string;
  result_id: string;
  case_id: string;
  created_at: string;
  provenance_verdict: ProvenanceVerdict;
  model_version: string | null;
  checkpoint_id: string | null;
  segmentation_sha256: string | null;
  sha256: string;
  byte_size: number;
  width: number;
  height: number;
  /** §7.4: what this image is and is not. Rendered as sent. */
  note: string;
}

export interface SliceCaptureListResponse {
  captures: SliceCaptureResponse[];
  total: number;
  /** §7.4, present even when the list is empty. */
  capture_note: string;
  /** What is stored with a capture, and that zoom is not baked into it. */
  storage_note: string;
}

// ─── Reader measurements ────────────────────────────────────────────────────

export type MeasurementToolKind = "distance" | "region";

/**
 * A measurement a reader made on a case's MRI. Attached to the case, not a
 * result, so it survives a re-run. `modality` is part of the measurement:
 * intensity statistics are of whichever sequence was displayed.
 */
export interface ReaderMeasurementInput {
  tool: MeasurementToolKind;
  plane: "axial" | "coronal" | "sagittal";
  slice_index: number;
  modality: "t1" | "t1ce" | "t2" | "flair";
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  millimetres?: number | null;
  area_mm2?: number | null;
  voxel_count?: number | null;
  mean_intensity?: number | null;
  sd_intensity?: number | null;
  min_intensity?: number | null;
  max_intensity?: number | null;
  label?: string | null;
}

export interface ReaderMeasurementResponse extends ReaderMeasurementInput {
  measurement_id: string;
  case_id: string;
  created_at: string;
}

export interface ReaderMeasurementListResponse {
  measurements: ReaderMeasurementResponse[];
  total: number;
  /** Says what the numbers are; a bare mean would read as a unit it lacks. */
  intensity_units_note: string;
}

// ─── Reader corrections ─────────────────────────────────────────────────────

/**
 * A reader's correction to a result's segmentation.
 *
 * Sits BESIDE the model's own mask and measurements, never in place of them.
 * `grade_and_type_recomputed` is always false and is a field rather than prose,
 * so a client reads structurally that the grade and tumour type came from the
 * model's mask and not from the corrected one.
 */
export interface CorrectionInfo {
  available: boolean;
  corrected_at: string;
  voxels_added: number;
  voxels_removed: number;
  voxels_relabelled: number;
  note: string | null;
  sha256: string | null;
  base_segmentation_sha256: string | null;
  measurements: Measurements | null;
  grade_and_type_recomputed: boolean;
  detail: string;
}

// ─── Extent of resection ────────────────────────────────────────────────────

export type ResectionTiming = "within_window" | "borderline" | "outside_window" | "unknown";

export interface RegionResectionResponse {
  key: "ET" | "TC" | "WT";
  pre_op_cm3: number;
  residual_cm3: number;
  removed_cm3: number;
  /** Null when the pre-operative volume was zero: a percentage of nothing. */
  percent_removed: number | null;
}

/**
 * One surgery's extent of resection. **No gross-total / subtotal category** is
 * returned — published thresholds disagree — so the percentage and the residual
 * volume stand on their own.
 */
export interface ResectionAssessmentResponse {
  surgery_event_id: string;
  surgery_date: string;
  surgery_label: string | null;
  pre_op_case_id: string | null;
  pre_op_date: string | null;
  post_op_case_id: string | null;
  post_op_date: string | null;
  days_before_surgery: number | null;
  days_after_surgery: number | null;
  timing: ResectionTiming;
  regions: RegionResectionResponse[];
  reasons: string[];
}

export interface SubjectResectionResponse {
  subject: SubjectResponse;
  assessments: ResectionAssessmentResponse[];
  surgery_count: number;
  note: string;
}

// ─── Audit trail ────────────────────────────────────────────────────────────

/**
 * One recorded action. `changed_fields` names the fields a write touched and
 * deliberately carries no values, so the feed is never a second copy of clinical
 * data. `entity_id` may refer to something since deleted — that is the point.
 * `actor_role` is the role stored on the event, not the account's role now.
 */
export interface ActivityEventResponse {
  event_id: string;
  /** Monotonic. A gap means a row was removed from an append-only table. */
  sequence: number;
  occurred_at: string;
  action: string;
  entity_type: string;
  entity_id: string;
  actor_role: string | null;
  outcome: string | null;
  request_id: string | null;
  changed_fields: string[];
  detail: string | null;
}

/** Recompute of the whole chain. Valid is true only after that recompute succeeds. */
export interface AuditVerificationResponse {
  valid: boolean;
  scope: string;
  algorithm: string;
  checked_through_sequence: number;
  chain_head_sequence: number;
  chain_head_matches: boolean;
  first_invalid_sequence: number | null;
  reason: string | null;
  event_count: number;
}

export interface ActivityListResponse {
  events: ActivityEventResponse[];
  total: number;
  limit: number;
  offset: number;
  /** §7.12 disclaimer, verbatim. */
  scope_note: string;
  verification: AuditVerificationResponse;
}

// ─── Pathology and molecular profile ────────────────────────────────────────

/** A marker nobody looked at is distinct from one that came back negative. */
export type MarkerPresence = "present" | "absent" | "not_tested" | "unknown";
export type IdhStatus = "mutant" | "wildtype" | "not_tested" | "unknown";
export type MethylationStatus = "methylated" | "unmethylated" | "not_tested" | "unknown";
export type RetentionStatus = "retained" | "loss" | "not_tested" | "unknown";
export type MutationStatus = "mutant" | "wildtype" | "not_tested" | "unknown";

export type TumourFamily =
  | "adult_diffuse_glioma"
  | "other_glioma"
  | "meningioma"
  | "pituitary"
  | "metastasis"
  | "other"
  | "unknown";

export interface PathologyInput {
  diagnosis: string | null;
  tumour_family: TumourFamily;
  who_grade: number | null;
  idh_status: IdhStatus;
  codeletion_1p19q: MarkerPresence;
  mgmt_promoter: MethylationStatus;
  atrx_status: RetentionStatus;
  tert_promoter: MutationStatus;
  egfr_amplification: MarkerPresence;
  cdkn2a_b_deletion: MarkerPresence;
  h3k27m: MutationStatus;
  ki67_percent: number | null;
  report_date: string | null;
}

export interface PathologyResponse extends PathologyInput {
  subject_id: string;
  updated_at: string;
}

export interface GradeReconciliationResponse {
  agreement: "agrees" | "disagrees" | "out_of_model_range" | "not_comparable";
  pathology_grade: number | null;
  model_grade_group: string | null;
  model_overcalled: boolean | null;
  detail: string;
}

export interface CohortPremiseCheckResponse {
  state: "holds" | "refuted" | "unknown";
  recorded_family: TumourFamily;
  detail: string;
}

/** A comparison, never a correction. No model output is altered by any of this. */
export interface PathologyReconciliationResponse {
  has_pathology: boolean;
  pathology: PathologyResponse | null;
  grade: GradeReconciliationResponse | null;
  cohort_premise: CohortPremiseCheckResponse | null;
  missing_for_integrated_diagnosis: string[];
  notes: string[];
  compared_case_id: string | null;
  compared_study_date: string | null;
}

// ─── Demographic and clinical context ───────────────────────────────────────

/** An explicit answer. Null on the record means the field was left blank. */
export type RecordedSex = "female" | "male" | "other" | "unknown";

export interface ClinicalContextInput {
  age_years?: number | null;
  sex?: RecordedSex | null;
  kps?: number | null;
  presenting_symptoms?: string | null;
  baseline_steroid_dose_mg?: number | null;
}

export interface ClinicalContextResponse {
  clinical_context_id: string;
  subject_id: string;
  age_years: number | null;
  sex: RecordedSex | null;
  kps: number | null;
  presenting_symptoms: string | null;
  baseline_steroid_dose_mg: number | null;
  created_at: string;
  updated_at: string;
}

/** Present whether or not a record has been saved. The disclaimer is §7.10. */
export interface ClinicalContextView {
  has_record: boolean;
  context: ClinicalContextResponse | null;
  disclaimer: string;
  age_unit: "years";
  steroid_dose_unit: "mg/day dexamethasone-equivalent";
}

// ─── Treatment events ───────────────────────────────────────────────────────

export type TreatmentEventType =
  | "surgery"
  | "radiotherapy"
  | "systemic_therapy"
  | "other";

export type RadiotherapyWindowSource = "treatment_events" | "subject_field" | "none";

export interface TreatmentEventInput {
  event_type: TreatmentEventType;
  start_date: string;
  end_date: string | null;
  label: string | null;
}

export interface TreatmentEventResponse extends TreatmentEventInput {
  event_id: string;
  subject_id: string;
  created_at: string;
  updated_at: string;
}

export interface TreatmentEventListResponse {
  events: TreatmentEventResponse[];
  /** Every radiotherapy course end the RANO window is taken from. */
  radiotherapy_end_dates: string[];
  radiotherapy_window_source: RadiotherapyWindowSource;
}

export interface SubjectUpdate {
  label?: string;
  radiotherapy_end_date?: string | null;
  clear_radiotherapy_end_date?: boolean;
}

export interface CaseTimepointUpdate {
  subject_id?: string | null;
  study_date?: string | null;
  timepoint_label?: string | null;
  detach?: boolean;
}

/** One row of the worklist. Cheaper than `CaseResponse` by design. */
export interface CaseSummary {
  case_id: string;
  status: string;
  created_at: string;
  updated_at: string;
  subject_id: string | null;
  subject_label: string | null;
  study_date: string | null;
  timepoint_label: string | null;
  modalities_present: string[];
  has_ground_truth: boolean;
  total_bytes: number;
  job_count: number;
  latest_job_id: string | null;
  latest_job_status: string | null;
  latest_job_progress: number | null;
  latest_result_id: string | null;
  error_code: string | null;
}

export interface CaseListResponse {
  cases: CaseSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface ReportResponse {
  result_id: string;
  case_id: string;
  job_id: string;
  status: string;
  measurements: Measurements;
  evaluation: EvaluationInfo;
  classification?: ClassificationInfo | null;
  who_grade?: WhoGradeInfo | null;
  input_similarity?: InputSimilarityInfo | null;
  slot_plausibility?: SlotPlausibilityInfo | null;
  correction?: CorrectionInfo | null;
  provenance: ProvenanceInfo;
  created_at: string;
}

/** Preview of a tumor board packet. De-identification is already applied. */
export interface TumorBoardSectionPreview {
  id: string;
  title: string;
  status: "included" | "partial" | "unavailable";
  detail: string;
}

export interface TumorBoardCapturePreview {
  capture_id: string;
  result_id: string;
  case_id: string;
  modality: string;
  plane: string;
  slice_index: number;
  provenance_verdict: string;
  model_version?: string | null;
  checkpoint_id?: string | null;
}

export interface TumorBoardPreview {
  case_id: string;
  subject_id: string | null;
  deidentification: {
    profile_id: string;
    version: string;
    enabled: boolean;
    can_disable: boolean;
    statement: string;
    omissions: string[];
    residual_limitations: string[];
  };
  /** Ingest profile for the case this packet was opened on. Omitted only by older fixtures. */
  ingest_deidentification?: IngestDeidentification;
  sections: TumorBoardSectionPreview[];
  captures: TumorBoardCapturePreview[];
  disclaimer: string;
  capture_omission: string | null;
}
