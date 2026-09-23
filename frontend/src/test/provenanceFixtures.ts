/**
 * Provenance payloads in the exact shape the backend returns
 * (backend/app/schemas/results.py ProvenanceInfo).
 */
import type { ProvenanceInfo } from "../types/api";

const HASHES = { t1: "a".repeat(64), t1ce: "b".repeat(64), t2: "c".repeat(64), flair: "d".repeat(64) };

export function syntheticProvenance(caseId: string, jobId: string, overrides: Partial<ProvenanceInfo> = {}): ProvenanceInfo {
  return {
    inference_source: "mock",
    model_version: null,
    checkpoint_id: null,
    synthetic: true,
    inference_timestamp: "2026-01-01T00:00:01Z",
    description: null,
    status: "synthetic",
    issues: [],
    case_id: caseId,
    job_id: jobId,
    input_sha256: HASHES,
    segmentation_sha256: "e".repeat(64),
    ...overrides,
  };
}

export function realProvenance(caseId: string, jobId: string, overrides: Partial<ProvenanceInfo> = {}): ProvenanceInfo {
  return syntheticProvenance(caseId, jobId, {
    inference_source: "pytorch",
    model_version: "unet3d-ep19-daebd45d19f8",
    checkpoint_id: "daebd45d19f8",
    synthetic: false,
    status: "verified_real",
    ...overrides,
  });
}
