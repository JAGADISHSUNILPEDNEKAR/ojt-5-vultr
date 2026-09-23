import { describe, expect, it } from "vitest";

import { assessResultProvenance, canDisplaySegmentation, checkJob } from "./provenance";
import { realProvenance, syntheticProvenance } from "../test/provenanceFixtures";
import type { JobStatusResponse, ResultResponse } from "../types/api";

const CASE = "case-1";
const JOB = "job-1";

function result(overrides: Partial<ResultResponse> = {}): ResultResponse {
  return {
    result_id: "result-1",
    job_id: JOB,
    case_id: CASE,
    status: "COMPLETED",
    inference_source: "pytorch",
    model_version: "unet3d-ep19-daebd45d19f8",
    segmentation: { available: true },
    measurements: {
      synthetic: false, description: null, voxel_spacing_mm: null, voxel_volume_mm3: 1,
      foreground_voxels: 0, foreground_volume_mm3: 0, foreground_volume_cm3: 0, regions: null,
    },
    evaluation: { available: false, ground_truth_available: false, per_class: null, mean_dice: null, mean_hd95: null },
    provenance: realProvenance(CASE, JOB),
    created_at: "2026-01-01T00:00:00Z",
    ...overrides,
  };
}

const assess = (r: ResultResponse) => assessResultProvenance(r, { caseId: CASE, jobId: JOB });

describe("assessResultProvenance", () => {
  it("accepts a consistent real result", () => {
    const a = assess(result());
    expect(a.kind).toBe("real");
    expect(canDisplaySegmentation(a)).toBe(true);
  });

  it("accepts an explicitly synthetic result as synthetic, never as real", () => {
    const a = assess(result({ provenance: syntheticProvenance(CASE, JOB) }));
    expect(a.kind).toBe("synthetic");
    expect(canDisplaySegmentation(a)).toBe(true);
  });

  it.each([
    ["no provenance", { provenance: null }],
    ["backend says invalid", { provenance: realProvenance(CASE, JOB, { status: "invalid", issues: ["x"] }) }],
    ["unrecognised status", { provenance: realProvenance(CASE, JOB, { status: "trusted" as never }) }],
    ["source unknown", { provenance: realProvenance(CASE, JOB, { inference_source: "unknown" }) }],
    ["synthetic flag missing", { provenance: realProvenance(CASE, JOB, { synthetic: null }) }],
    ["real claimed but synthetic", { provenance: realProvenance(CASE, JOB, { synthetic: true }) }],
    ["mock claimed but not synthetic", { provenance: syntheticProvenance(CASE, JOB, { synthetic: false }) }],
    ["real without model version", { provenance: realProvenance(CASE, JOB, { model_version: null }) }],
    ["real without checkpoint", { provenance: realProvenance(CASE, JOB, { checkpoint_id: null }) }],
    ["no segmentation hash", { provenance: realProvenance(CASE, JOB, { segmentation_sha256: null }) }],
    ["artifact missing", { segmentation: { available: false } }],
    ["other case", { case_id: "case-2" }],
    ["other job", { job_id: "job-2" }],
    ["provenance names another job", { provenance: realProvenance(CASE, "job-2") }],
  ])("treats %s as invalid", (_label, overrides) => {
    const a = assess(result(overrides as Partial<ResultResponse>));
    expect(a.kind).toBe("invalid");
    expect(a.issues.length).toBeGreaterThan(0);
    expect(canDisplaySegmentation(a)).toBe(false);
  });
});

describe("checkJob", () => {
  const job: JobStatusResponse = {
    job_id: JOB, case_id: CASE, job_type: "PREDICT", status: "COMPLETED", progress: 100,
    inference_source: "pytorch", model_version: "v", result_id: "result-1", error_code: null,
    error_message: null, created_at: "", started_at: null, completed_at: null,
  };

  it("accepts a completed job of this case", () => {
    expect(checkJob(job, CASE, JOB)).toEqual([]);
  });

  it("rejects running, foreign or result-less jobs", () => {
    expect(checkJob({ ...job, status: "RUNNING" }, CASE, JOB)).not.toEqual([]);
    expect(checkJob({ ...job, case_id: "other" }, CASE, JOB)).not.toEqual([]);
    expect(checkJob({ ...job, result_id: null }, CASE, JOB)).not.toEqual([]);
  });
});
