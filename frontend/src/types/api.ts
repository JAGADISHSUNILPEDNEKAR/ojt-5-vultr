export type InferenceSource = "unavailable" | "mock" | "pytorch";

export type CaseStatus = "CREATED" | "UPLOADING" | "VALIDATING" | "READY" | "FAILED" | string;

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  inference_source: InferenceSource | string;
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
  provenance: ProvenanceInfo;
  created_at: string;
}
