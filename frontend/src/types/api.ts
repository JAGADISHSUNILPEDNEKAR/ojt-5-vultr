export type InferenceSource = "unavailable" | "mock" | "pytorch";

export type CaseStatus = "CREATED" | "UPLOADING" | "VALIDATING" | "READY" | "FAILED" | string;

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  inference_source: InferenceSource | string;
  /** False is a normal state: classification is additive to segmentation. */
  classifier_loaded?: boolean;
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
}

export interface ModalityFileInfo {
  modality: string;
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

export interface CaseResponse {
  case_id: string;
  status: CaseStatus;
  created_at: string;
  modalities_present: string[];
  has_ground_truth: boolean;
  total_bytes: number;
  files: ModalityFileInfo[];
  validation: CaseValidationReport | null;
  error: string | null;
  detail: string | null;
  inference: string;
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

export interface RegionMeasurement {
  region: string;
  label: number;
  voxel_count: number;
  volume_mm3: number;
  volume_cm3: number;
  present: boolean;
  bounding_box: { min: number[]; max: number[] } | null;
  centroid_mm: number[] | null;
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

export interface EvaluationInfo {
  available: boolean;
  ground_truth_available: boolean;
  per_class: PerClassMetrics[] | null;
  mean_dice: DiceMetric | null;
  mean_hd95: HD95Metric | null;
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

export interface ClassificationInfo {
  status: ClassificationStatus;
  prediction: TumourTypePrediction | null;
  who_grade: UnsupportedTask;
  benign_malignant: UnsupportedTask;
  provenance: ClassificationProvenance | null;
  message: string | null;
  disclaimer: string;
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
  provenance: ProvenanceInfo | null;
  created_at: string;
}

export interface ReportResponse {
  result_id: string;
  case_id: string;
  job_id: string;
  status: string;
  measurements: Measurements;
  evaluation: EvaluationInfo;
  classification?: ClassificationInfo | null;
  provenance: ProvenanceInfo;
  created_at: string;
}
