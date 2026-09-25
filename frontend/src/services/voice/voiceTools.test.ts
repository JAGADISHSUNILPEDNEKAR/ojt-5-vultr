import { describe, expect, it, vi } from "vitest";

import type { HealthResponse, JobStatusResponse, Measurements } from "../../types/api";
import type { ViewerContext, ViewerController, ViewerSnapshot } from "../../types/voice";
import { executeTool, VOICE_TOOL_NAMES, type ToolDeps } from "./voiceTools";

const MEASUREMENTS: Measurements = {
  synthetic: false,
  description: null,
  voxel_spacing_mm: [1, 1, 1],
  voxel_volume_mm3: 1,
  foreground_voxels: 12345,
  foreground_volume_mm3: 12345,
  foreground_volume_cm3: 12.345,
  regions: [
    { region: "NCR", label: 1, voxel_count: 2000, volume_mm3: 2000, volume_cm3: 2, present: true, bounding_box: { min: [1, 2, 3], max: [4, 5, 6] }, centroid_mm: [1, 1, 1] },
    { region: "ED", label: 2, voxel_count: 8345, volume_mm3: 8345, volume_cm3: 8.345, present: true, bounding_box: null, centroid_mm: null },
    { region: "ET", label: 4, voxel_count: 2000, volume_mm3: 2000, volume_cm3: 2, present: true, bounding_box: null, centroid_mm: null },
  ],
};

function context(overrides: Partial<ViewerContext> = {}): ViewerContext {
  return {
    caseId: "case-1",
    jobId: "job-1",
    modality: "T1",
    mriStatus: "loaded",
    view: "axial",
    activePlane: "axial",
    currentSlice: 78,
    totalSlices: 155,
    slices: {
      axial: { current: 78, total: 155 },
      coronal: { current: 120, total: 240 },
      sagittal: { current: 120, total: 240 },
    },
    segmentationAvailable: true,
    segmentationVisible: false,
    inferenceStatus: "completed",
    inferenceSource: "real",
    modelVersion: "unet-ep28",
    ...overrides,
  };
}

/** A controller over a mutable snapshot; modality changes "load" instantly unless told otherwise. */
function fakeController(ctx: Partial<ViewerContext> = {}, extra: Partial<ViewerSnapshot> = {}) {
  const snap: ViewerSnapshot = { context: context(ctx), measurements: MEASUREMENTS, provenanceIssues: [], ...extra };
  let loadOutcome: "loaded" | "error" | "never" = "loaded";
  const controller: ViewerController & { snap: ViewerSnapshot; failNextLoad(o: typeof loadOutcome): void } = {
    snap,
    failNextLoad: (o) => { loadOutcome = o; },
    getSnapshot: () => snap,
    setModality: vi.fn((m) => {
      snap.context = { ...snap.context, modality: m, mriStatus: "loading" };
      if (loadOutcome !== "never") {
        setTimeout(() => { snap.context = { ...snap.context, mriStatus: loadOutcome as "loaded" | "error" }; }, 5);
      }
    }),
    setSlice: vi.fn((plane, index) => {
      const slices = { ...snap.context.slices!, [plane]: { ...snap.context.slices![plane], current: index + 1 } };
      snap.context = { ...snap.context, slices };
    }),
    setView: vi.fn(),
    setSegmentationVisible: vi.fn(),
    waitFor: (predicate, timeoutMs) =>
      new Promise((resolve, reject) => {
        const start = Date.now();
        const poll = () => {
          if (predicate(snap)) return resolve(snap);
          if (Date.now() - start > timeoutMs) return reject(new Error("timeout"));
          setTimeout(poll, 1);
        };
        poll();
      }),
  };
  return controller;
}

function deps(controller: ViewerController, over: Partial<ToolDeps> = {}): ToolDeps {
  return {
    controller,
    fetchJob: vi.fn(async () => ({ status: "COMPLETED", progress: 100, error_code: null }) as JobStatusResponse),
    fetchHealth: vi.fn(async () => ({ status: "ok", model_loaded: true, inference_source: "pytorch" }) as HealthResponse),
    timeoutMs: 200,
    ...over,
  };
}

const run = (name: string, args: unknown, d: ToolDeps) =>
  executeTool(name, typeof args === "string" ? args : JSON.stringify(args), d);

describe("tool registry and dispatch", () => {
  it("exposes exactly the tools the backend declares to the model", () => {
    expect(VOICE_TOOL_NAMES).toEqual([
      "get_viewer_state",
      "change_modality",
      "change_slice",
      "change_view",
      "toggle_segmentation",
      "get_measurements",
      "get_analysis_status",
    ]);
  });

  it("refuses unknown tools, including prototype keys", async () => {
    const d = deps(fakeController());
    expect(await run("eval", {}, d)).toMatchObject({ ok: false, error: expect.stringMatching(/unknown tool/i) });
    expect(await run("constructor", {}, d)).toMatchObject({ ok: false });
    expect(await run("__proto__", {}, d)).toMatchObject({ ok: false });
  });

  it("refuses malformed or non-object arguments", async () => {
    const d = deps(fakeController());
    expect(await run("change_slice", "{not json", d)).toMatchObject({ ok: false, error: expect.stringMatching(/json/i) });
    expect(await run("change_slice", "[1]", d)).toMatchObject({ ok: false });
    expect(await run("change_slice", "5", d)).toMatchObject({ ok: false });
  });

  it("refuses unexpected arguments", async () => {
    const d = deps(fakeController());
    expect(await run("change_view", { view: "axial", script: "x" }, d)).toMatchObject({ ok: false });
    expect(d.controller.setView).not.toHaveBeenCalled();
  });

  it("turns an unexpected handler failure into a generic error", async () => {
    const c = fakeController();
    c.setView = vi.fn(() => { throw new Error("boom at internal/path.ts:12"); });
    const result = await run("change_view", { view: "sagittal" }, deps(c));
    expect(result).toEqual({ ok: false, error: "The action could not be completed." });
  });
});

describe("get_viewer_state", () => {
  it("returns the live context", async () => {
    const c = fakeController({ modality: "FLAIR", currentSlice: 82, segmentationVisible: true });
    const result = await run("get_viewer_state", {}, deps(c));
    expect(result).toMatchObject({ ok: true, modality: "FLAIR", currentSlice: 82, view: "axial", segmentationVisible: true, inferenceSource: "real" });
  });

  it("flags mock output explicitly", async () => {
    const result = await run("get_viewer_state", {}, deps(fakeController({ inferenceSource: "mock" })));
    expect(result.note).toMatch(/mock pipeline, not a real model prediction/);
  });
});

describe("change_modality", () => {
  it("switches and reports only after the volume loaded", async () => {
    const c = fakeController();
    const result = await run("change_modality", { modality: "FLAIR" }, deps(c));
    expect(c.setModality).toHaveBeenCalledWith("FLAIR");
    expect(result).toMatchObject({ ok: true, modality: "FLAIR" });
  });

  it("accepts case-insensitive names", async () => {
    const c = fakeController();
    expect(await run("change_modality", { modality: "t1ce" }, deps(c))).toMatchObject({ ok: true, modality: "T1CE" });
  });

  it("rejects an invalid modality without touching the viewer", async () => {
    const c = fakeController();
    for (const modality of ["DWI", "", 3, null]) {
      expect(await run("change_modality", { modality }, deps(c))).toMatchObject({ ok: false });
    }
    expect(c.setModality).not.toHaveBeenCalled();
  });

  it("reports a volume that failed to load", async () => {
    const c = fakeController();
    c.failNextLoad("error");
    expect(await run("change_modality", { modality: "T2" }, deps(c))).toMatchObject({ ok: false, error: expect.stringMatching(/could not be loaded/) });
  });

  it("reports a load that never finishes", async () => {
    const c = fakeController();
    c.failNextLoad("never");
    expect(await run("change_modality", { modality: "T2" }, deps(c))).toMatchObject({ ok: false });
  });

  it("is a no-op when already displayed", async () => {
    const c = fakeController({ modality: "T2" });
    expect(await run("change_modality", { modality: "T2" }, deps(c))).toMatchObject({ ok: true });
    expect(c.setModality).not.toHaveBeenCalled();
  });
});

describe("change_slice", () => {
  it("converts the 1-based slice to a 0-based index on the active plane", async () => {
    const c = fakeController();
    expect(await run("change_slice", { slice: 80 }, deps(c))).toEqual({ ok: true, plane: "axial", currentSlice: 80, totalSlices: 155 });
    expect(c.setSlice).toHaveBeenCalledWith("axial", 79);
  });

  it("goes to the middle, first and last slice", async () => {
    const c = fakeController();
    await run("change_slice", { position: "middle" }, deps(c));
    expect(c.setSlice).toHaveBeenLastCalledWith("axial", 77);
    await run("change_slice", { position: "first", plane: "coronal" }, deps(c));
    expect(c.setSlice).toHaveBeenLastCalledWith("coronal", 0);
    await run("change_slice", { position: "last", plane: "sagittal" }, deps(c));
    expect(c.setSlice).toHaveBeenLastCalledWith("sagittal", 239);
  });

  it.each([[0], [-5], [156], [1000]])("rejects out-of-range slice %s", async (slice) => {
    const c = fakeController();
    const result = await run("change_slice", { slice }, deps(c));
    expect(result).toMatchObject({ ok: false, error: expect.stringMatching(/1 to 155/) });
    expect(c.setSlice).not.toHaveBeenCalled();
  });

  it.each([[80.5], ["80"], [true]])("rejects non-integer slice %s", async (slice) => {
    const c = fakeController();
    expect(await run("change_slice", { slice }, deps(c))).toMatchObject({ ok: false });
    expect(c.setSlice).not.toHaveBeenCalled();
  });

  it("validates the plane range, not just the active plane", async () => {
    const c = fakeController();
    expect(await run("change_slice", { slice: 200, plane: "coronal" }, deps(c))).toMatchObject({ ok: true, currentSlice: 200 });
    expect(await run("change_slice", { slice: 200, plane: "axial" }, deps(c))).toMatchObject({ ok: false });
    expect(await run("change_slice", { slice: 2, plane: "oblique" }, deps(c))).toMatchObject({ ok: false });
  });

  it("requires exactly one of slice or position", async () => {
    const c = fakeController();
    expect(await run("change_slice", {}, deps(c))).toMatchObject({ ok: false });
    expect(await run("change_slice", { slice: 3, position: "middle" }, deps(c))).toMatchObject({ ok: false });
  });

  it("waits for a loading volume, then navigates", async () => {
    const c = fakeController({ mriStatus: "loading", slices: null });
    setTimeout(() => {
      c.snap.context = { ...context(), mriStatus: "loaded" };
    }, 5);
    expect(await run("change_slice", { position: "middle" }, deps(c))).toMatchObject({ ok: true });
  });

  it("fails when no volume is loaded", async () => {
    const c = fakeController({ mriStatus: "error", slices: null });
    expect(await run("change_slice", { slice: 3 }, deps(c))).toMatchObject({ ok: false });
  });
});

describe("change_view", () => {
  it("switches plane or opens 3D", async () => {
    const c = fakeController();
    expect(await run("change_view", { view: "sagittal" }, deps(c))).toEqual({ ok: true, view: "sagittal" });
    expect(await run("change_view", { view: "3D" }, deps(c))).toMatchObject({ ok: true, view: "3d" });
    expect(c.setView).toHaveBeenCalledWith("3d");
  });

  it("notes when 3D has no tumor model", async () => {
    const c = fakeController({ segmentationAvailable: false, inferenceSource: "none" });
    const result = await run("change_view", { view: "3d" }, deps(c));
    expect(result.note).toMatch(/No analysis result is open/);
  });

  it("rejects an invalid view", async () => {
    const c = fakeController();
    expect(await run("change_view", { view: "oblique" }, deps(c))).toMatchObject({ ok: false });
    expect(c.setView).not.toHaveBeenCalled();
  });
});

describe("toggle_segmentation", () => {
  it("shows an available segmentation", async () => {
    const c = fakeController();
    expect(await run("toggle_segmentation", { enabled: true }, deps(c))).toMatchObject({ ok: true, segmentationVisible: true });
    expect(c.setSegmentationVisible).toHaveBeenCalledWith(true);
  });

  it.each([
    ["none", /No analysis result is open/],
    ["loading", /still loading/],
    ["unverified", /could not verify.*Reason: hash mismatch/],
  ] as const)("refuses to show when source is %s", async (inferenceSource, reason) => {
    const c = fakeController({ inferenceSource, segmentationAvailable: false }, { provenanceIssues: ["hash mismatch"] });
    const result = await run("toggle_segmentation", { enabled: true }, deps(c));
    expect(result).toMatchObject({ ok: false, error: expect.stringMatching(reason) });
    expect(c.setSegmentationVisible).not.toHaveBeenCalled();
  });

  it("refuses when the job failed", async () => {
    const c = fakeController({ inferenceStatus: "failed", inferenceSource: "real", segmentationAvailable: false });
    expect(await run("toggle_segmentation", { enabled: true }, deps(c))).toMatchObject({ ok: false, error: expect.stringMatching(/failed/) });
  });

  it("can always hide", async () => {
    const c = fakeController({ segmentationAvailable: false, inferenceSource: "none" });
    expect(await run("toggle_segmentation", { enabled: false }, deps(c))).toMatchObject({ ok: true });
  });

  it("rejects a non-boolean", async () => {
    const c = fakeController();
    expect(await run("toggle_segmentation", { enabled: "yes" }, deps(c))).toMatchObject({ ok: false });
  });
});

describe("get_measurements", () => {
  it("returns the application's own numbers, unaltered", async () => {
    const result = await run("get_measurements", {}, deps(fakeController()));
    expect(result).toMatchObject({ ok: true, inferenceSource: "real", totalVolumeCm3: 12.345, totalVoxelCount: 12345 });
    expect(result.regions).toEqual([
      expect.objectContaining({ label: 1, voxelCount: 2000, volumeCm3: 2, boundingBoxVoxels: { min: [1, 2, 3], max: [4, 5, 6] } }),
      expect.objectContaining({ label: 2, voxelCount: 8345, volumeCm3: 8.345 }),
      expect.objectContaining({ label: 4, voxelCount: 2000 }),
    ]);
  });

  it("labels mock measurements as synthetic", async () => {
    const result = await run("get_measurements", {}, deps(fakeController({ inferenceSource: "mock" })));
    expect(result).toMatchObject({ ok: true, inferenceSource: "mock" });
    expect(String(result.note)).toMatch(/not a real model prediction/);
  });

  it.each(["none", "loading", "unverified"] as const)("is unavailable when source is %s", async (inferenceSource) => {
    const result = await run("get_measurements", {}, deps(fakeController({ inferenceSource })));
    expect(result).toMatchObject({ ok: false, error: expect.stringMatching(/unavailable/) });
    expect(result).not.toHaveProperty("totalVolumeCm3");
  });

  it("does not invent measurements the result lacks", async () => {
    const result = await run("get_measurements", {}, deps(fakeController({}, { measurements: null })));
    expect(result).toEqual({ ok: false, error: "This result does not include measurements." });
  });
});

describe("get_analysis_status", () => {
  it("combines live job status, backend health and verified source", async () => {
    const d = deps(fakeController());
    const result = await run("get_analysis_status", {}, d);
    expect(d.fetchJob).toHaveBeenCalledWith("job-1");
    expect(result).toMatchObject({ ok: true, status: "completed", inferenceSource: "real", modelLoaded: true, modelVersion: "unet-ep28" });
  });

  it("reports running and failed jobs", async () => {
    const running = deps(fakeController(), { fetchJob: vi.fn(async () => ({ status: "RUNNING", progress: 40, error_code: null }) as JobStatusResponse) });
    expect(await run("get_analysis_status", {}, running)).toMatchObject({ status: "running", progress: 40 });
    const failed = deps(fakeController(), { fetchJob: vi.fn(async () => ({ status: "FAILED", progress: 0, error_code: "INFERENCE_FAILED" }) as JobStatusResponse) });
    expect(await run("get_analysis_status", {}, failed)).toMatchObject({ status: "failed", errorCode: "INFERENCE_FAILED" });
  });

  it("says so when there is no job", async () => {
    const d = deps(fakeController({ jobId: null, inferenceSource: "none" }));
    expect(await run("get_analysis_status", {}, d)).toMatchObject({ ok: true, status: "idle" });
    expect(d.fetchJob).not.toHaveBeenCalled();
  });

  it("degrades when the backend is unreachable", async () => {
    const d = deps(fakeController(), {
      fetchJob: vi.fn(async () => { throw new Error("network"); }),
      fetchHealth: vi.fn(async () => { throw new Error("network"); }),
    });
    expect(await run("get_analysis_status", {}, d)).toMatchObject({ ok: true, status: "unknown", backendReachable: false });
  });
});
