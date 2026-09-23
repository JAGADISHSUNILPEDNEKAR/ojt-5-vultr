/**
 * Provenance gate for the medical viewer.
 *
 * The backend's `provenance.status` is authoritative, but the viewer does not
 * take a single field on trust: a result is shown as a real prediction only
 * when the backend verdict AND the underlying fields agree, and the result
 * belongs to the case and job the viewer was opened for. Every other state —
 * missing, malformed, unknown or contradictory — is `invalid`, and the viewer
 * withholds the segmentation instead of guessing.
 */

import type { JobStatusResponse, ResultResponse } from "../types/api";

export type ProvenanceKind =
  /** No job selected: only the case's MRI inputs are shown. */
  | "none"
  /** Job/result/provenance still being fetched. */
  | "loading"
  /** Trained-model output with verified, consistent provenance. */
  | "real"
  /** Explicitly synthetic (mock) output. Shown, clearly labelled. */
  | "synthetic"
  /** Anything that cannot be verified. Segmentation is withheld. */
  | "invalid";

export interface ProvenanceAssessment {
  kind: ProvenanceKind;
  issues: string[];
  resultId: string | null;
  modelVersion: string | null;
  checkpointId: string | null;
  inferenceSource: string | null;
}

export const NO_RESULT: ProvenanceAssessment = {
  kind: "none",
  issues: [],
  resultId: null,
  modelVersion: null,
  checkpointId: null,
  inferenceSource: null,
};

export const LOADING_RESULT: ProvenanceAssessment = { ...NO_RESULT, kind: "loading" };

export function invalidResult(issues: string[], resultId: string | null = null): ProvenanceAssessment {
  return { ...NO_RESULT, kind: "invalid", issues, resultId };
}

/** Whether the segmentation of a result in this state may be displayed. */
export function canDisplaySegmentation(assessment: ProvenanceAssessment): boolean {
  return assessment.kind === "real" || assessment.kind === "synthetic";
}

/** Reject a job that cannot supply a result for this viewer. */
export function checkJob(job: JobStatusResponse, caseId: string, jobId: string): string[] {
  const issues: string[] = [];
  if (job.job_id !== jobId) issues.push("The job returned does not match the requested job.");
  if (job.case_id !== caseId) issues.push("This job belongs to a different case.");
  if (job.status !== "COMPLETED") issues.push(`The job has not completed (status: ${job.status}).`);
  if (!job.result_id) issues.push("The job has no result.");
  return issues;
}

export function assessResultProvenance(
  result: ResultResponse,
  expected: { caseId: string; jobId: string },
): ProvenanceAssessment {
  const provenance = result.provenance;
  const issues: string[] = [];

  if (result.case_id !== expected.caseId) issues.push("The result belongs to a different case.");
  if (result.job_id !== expected.jobId) issues.push("The result belongs to a different job.");
  if (!result.segmentation?.available) issues.push("The result has no segmentation artifact.");

  if (!provenance) {
    issues.push("The result carries no provenance information.");
    return invalidResult(issues, result.result_id);
  }

  issues.push(...(Array.isArray(provenance.issues) ? provenance.issues : []));
  if (provenance.case_id !== expected.caseId) issues.push("Recorded case_id does not match this case.");
  if (provenance.job_id !== expected.jobId) issues.push("Recorded job_id does not match this job.");
  if (!provenance.segmentation_sha256) issues.push("No segmentation integrity hash was recorded.");

  const base = {
    issues,
    resultId: result.result_id,
    modelVersion: provenance.model_version,
    checkpointId: provenance.checkpoint_id,
    inferenceSource: provenance.inference_source,
  };

  const isReal =
    provenance.status === "verified_real" &&
    provenance.inference_source === "pytorch" &&
    provenance.synthetic === false &&
    Boolean(provenance.model_version) &&
    Boolean(provenance.checkpoint_id);
  const isSynthetic =
    provenance.status === "synthetic" &&
    provenance.inference_source === "mock" &&
    provenance.synthetic === true;

  if (issues.length === 0 && isReal) return { ...base, kind: "real" };
  if (issues.length === 0 && isSynthetic) return { ...base, kind: "synthetic" };

  if (issues.length === 0) {
    issues.push(
      `Provenance is ambiguous (status: ${String(provenance.status)}, source: ` +
        `${String(provenance.inference_source)}, synthetic: ${String(provenance.synthetic)}).`,
    );
  }
  return { ...base, kind: "invalid" };
}
