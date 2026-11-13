/**
 * The imaging assistant driving the real ViewerPage.
 *
 * Only the network, the realtime provider and the canvases are replaced: the
 * tool calls go through the real tool layer, the real viewer controller and
 * the page's own state, so these tests show that what the assistant does and
 * reports is what the viewer shows. Scripted in the order of the demo flow.
 */

import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ViewerPage } from "./ViewerPage";
import { realProvenance, syntheticProvenance } from "../test/provenanceFixtures";
import { unavailableClassification } from "../test/classificationFixtures";
import { FakeTransport, TEST_CREDENTIALS } from "../test/fakeTransport";
import type { JobStatusResponse, Measurements, ResultResponse } from "../types/api";
import type { NiftiVolume } from "../types/viewer";

vi.mock("../lib/nifti", () => ({
  loadNiftiFromUrl: vi.fn(),
  loadReferenceNifti: vi.fn(),
  loadResultSegmentation: vi.fn(),
  NIFTI_DATATYPE: { UINT8: 2, INT16: 4, INT32: 8, FLOAT32: 16, FLOAT64: 64, UINT16: 512 },
}));
vi.mock("../lib/api", () => ({
  fetchCase: vi.fn(),
  fetchJob: vi.fn(),
  fetchResult: vi.fn(),
  fetchHealth: vi.fn(),
  fetchReferenceVolume: vi.fn(async () => ({ present: false, disclaimer: "", volume: null })),
  uploadReferenceVolume: vi.fn(),
  deleteReferenceVolume: vi.fn(),
}));
vi.mock("../services/voice/voiceSession", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../services/voice/voiceSession")>()),
  fetchVoiceCredentials: vi.fn(async () => TEST_CREDENTIALS),
}));
vi.mock("../services/voice/transports", () => ({
  transportFor: () => (handlers: ConstructorParameters<typeof FakeTransport>[0]) => new FakeTransport(handlers),
}));
vi.mock("../components/viewer/PlaneView", () => ({
  PlaneView: (p: { plane: string; sliceIndex: number; totalSlices: number; overlayVisible: boolean; segVolume: unknown; active: boolean }) => (
    <div
      data-testid={`plane-${p.plane}`}
      data-slice={p.sliceIndex + 1}
      data-total={p.totalSlices}
      data-overlay={String(p.overlayVisible && p.segVolume !== null)}
      data-active={String(p.active)}
    />
  ),
}));
vi.mock("../components/viewer/Tumor3DViewer", () => ({ Tumor3DViewer: () => <div data-testid="viewer-3d" /> }));

import { loadNiftiFromUrl, loadResultSegmentation } from "../lib/nifti";
import { fetchCase, fetchHealth, fetchJob, fetchResult } from "../lib/api";

const CASE = "case-1";
const JOB = "job-1";
const LPS = new Float64Array([-1, 0, 0, 0, 0, -1, 0, 239, 0, 0, 1, 0, 0, 0, 0, 1]);

const MEASUREMENTS: Measurements = {
  synthetic: false, description: null, voxel_spacing_mm: [1, 1, 1], voxel_volume_mm3: 1,
  foreground_voxels: 41210, foreground_volume_mm3: 41210, foreground_volume_cm3: 41.21,
  regions: [
    { region: "NCR", label: 1, voxel_count: 5210, volume_mm3: 5210, volume_cm3: 5.21, present: true, bounding_box: null, centroid_mm: null },
    { region: "ED", label: 2, voxel_count: 30000, volume_mm3: 30000, volume_cm3: 30, present: true, bounding_box: null, centroid_mm: null },
    { region: "ET", label: 4, voxel_count: 6000, volume_mm3: 6000, volume_cm3: 6, present: true, bounding_box: null, centroid_mm: null },
  ],
};

const volume = (shape: [number, number, number]): NiftiVolume => ({
  data: new Float32Array(shape[0] * shape[1] * shape[2]), shape, affine: LPS, spacing: [1, 1, 1],
});

function job(overrides: Partial<JobStatusResponse> = {}): JobStatusResponse {
  return {
    job_id: JOB, case_id: CASE, job_type: "PREDICT", status: "COMPLETED", progress: 100,
    inference_source: "pytorch", model_version: "unet3d-ep28", result_id: `result-${JOB}`,
    error_code: null, error_message: null, created_at: "", started_at: null, completed_at: null,
    ...overrides,
  };
}

function result(overrides: Partial<ResultResponse> = {}): ResultResponse {
  return {
    result_id: `result-${JOB}`, job_id: JOB, case_id: CASE, status: "COMPLETED",
    inference_source: "pytorch", model_version: "unet3d-ep28", segmentation: { available: true },
    measurements: MEASUREMENTS,
    evaluation: { available: false, ground_truth_available: false, per_class: null, mean_dice: null, mean_hd95: null },
    classification: unavailableClassification(),
    provenance: realProvenance(CASE, JOB),
    created_at: "",
    ...overrides,
  };
}

const modalitySelect = () => screen.getByLabelText(/^modality$/i) as HTMLSelectElement;
const axial = () => screen.getByTestId("plane-axial");

async function openViewerAndConnect() {
  const user = userEvent.setup();
  render(
    <MemoryRouter initialEntries={[`/cases/${CASE}/viewer?job=${JOB}`]}>
      <Routes>
        <Route path="/cases/:caseId/viewer" element={<ViewerPage />} />
      </Routes>
    </MemoryRouter>,
  );
  await screen.findByTestId("plane-axial");
  await user.click(screen.getByRole("button", { name: /open imaging assistant/i }));
  await user.type(screen.getByLabelText(/ask about this scan/i), "hello{Enter}");
  await waitFor(() => expect(FakeTransport.instances).toHaveLength(1));
  return FakeTransport.last;
}

/**
 * One model turn that calls a single tool; returns the tool's result.
 * Not wrapped in act(): tools such as change_modality wait for the viewer to
 * re-render, and act() would hold those renders until the tool returned.
 * waitFor lets React render normally while it polls.
 */
async function call(t: FakeTransport, name: string, args: unknown = {}) {
  let settled: { value: Awaited<ReturnType<FakeTransport["reply"]>>[number] } | null = null;
  void t.reply(`r-${name}-${Math.random()}`, "", [{ name, args }]).then(([value]) => {
    settled = { value: value! };
  });
  await waitFor(() => expect(settled).not.toBeNull(), { timeout: 4000 });
  return settled!.value;
}

beforeEach(() => {
  vi.clearAllMocks();
  // jsdom has no WebRTC; the assistant's support check requires it.
  vi.stubGlobal("RTCPeerConnection", function RTCPeerConnection() {});
  FakeTransport.reset();
  sessionStorage.clear();
  vi.mocked(fetchCase).mockRejectedValue(new Error("not needed"));
  vi.mocked(fetchHealth).mockResolvedValue({ status: "ok", model_loaded: true, inference_source: "pytorch" });
  vi.mocked(fetchJob).mockResolvedValue(job());
  vi.mocked(fetchResult).mockResolvedValue(result());
  const shapes: Record<string, [number, number, number]> = { t1: [16, 16, 10], t1ce: [16, 16, 10], t2: [16, 16, 10], flair: [16, 16, 12] };
  vi.mocked(loadNiftiFromUrl).mockImplementation(async (_c, m) => volume(shapes[m]!));
  vi.mocked(loadResultSegmentation).mockResolvedValue(volume([16, 16, 12]));
});

afterEach(() => vi.unstubAllGlobals());

describe("assistant ↔ viewer, demo flow", () => {
  it("describes, switches, navigates, shows segmentation and reads real measurements", async () => {
    const t = await openViewerAndConnect();
    await waitFor(() => expect(axial()).toHaveAttribute("data-overlay", "true"));

    // "What am I looking at?"
    const state = await call(t, "get_viewer_state");
    expect(state).toMatchObject({
      ok: true, modality: "FLAIR", view: "axial", currentSlice: 7, totalSlices: 12,
      segmentationAvailable: true, segmentationVisible: true, inferenceStatus: "completed", inferenceSource: "real",
    });

    // The assistant's context follows manual changes too.
    await userEvent.selectOptions(modalitySelect(), "t1");
    await waitFor(() => expect(axial()).toHaveAttribute("data-total", "10"));
    expect(await call(t, "get_viewer_state")).toMatchObject({ modality: "T1", totalSlices: 10 });

    // "Show me FLAIR."
    expect(await call(t, "change_modality", { modality: "FLAIR" })).toMatchObject({ ok: true, modality: "FLAIR", totalSlices: 12 });
    expect(modalitySelect().value).toBe("flair");
    expect(axial()).toHaveAttribute("data-total", "12");

    // "Go to slice 2", then "the middle slice."
    expect(await call(t, "change_slice", { slice: 2 })).toMatchObject({ ok: true, currentSlice: 2 });
    expect(axial()).toHaveAttribute("data-slice", "2");
    expect(await call(t, "change_slice", { position: "middle" })).toMatchObject({ ok: true, currentSlice: 7 });
    expect(axial()).toHaveAttribute("data-slice", "7");
    expect(await call(t, "change_slice", { slice: 13 })).toMatchObject({ ok: false });
    expect(axial()).toHaveAttribute("data-slice", "7");

    // "Hide / show the tumor segmentation."
    expect(await call(t, "toggle_segmentation", { enabled: false })).toMatchObject({ ok: true });
    expect(axial()).toHaveAttribute("data-overlay", "false");
    expect(await call(t, "get_viewer_state")).toMatchObject({ segmentationVisible: false });
    expect(await call(t, "toggle_segmentation", { enabled: true })).toMatchObject({ ok: true });
    expect(axial()).toHaveAttribute("data-overlay", "true");

    // "How large is the detected region?"
    expect(await call(t, "get_measurements")).toMatchObject({
      ok: true, inferenceSource: "real", totalVolumeCm3: 41.21, totalVoxelCount: 41210,
    });

    // Views.
    expect(await call(t, "change_view", { view: "sagittal" })).toMatchObject({ ok: true });
    expect(screen.getByTestId("plane-sagittal")).toHaveAttribute("data-active", "true");
    expect(await call(t, "change_view", { view: "3d" })).toMatchObject({ ok: true });
    expect(screen.getByTestId("viewer-3d")).toBeInTheDocument();
    expect(await call(t, "get_viewer_state")).toMatchObject({ view: "3d" });

    // Status from the backend.
    expect(await call(t, "get_analysis_status")).toMatchObject({ ok: true, status: "completed", modelLoaded: true, inferenceSource: "real" });
  });
});

describe("assistant honesty about the result", () => {
  it("labels a mock result as mock everywhere", async () => {
    vi.mocked(fetchResult).mockResolvedValue(
      result({ inference_source: "mock", provenance: syntheticProvenance(CASE, JOB), measurements: { ...MEASUREMENTS, synthetic: true } }),
    );
    const t = await openViewerAndConnect();
    await waitFor(() => expect(axial()).toHaveAttribute("data-overlay", "true"));

    expect(await call(t, "get_viewer_state")).toMatchObject({ inferenceSource: "mock", note: expect.stringMatching(/not a real model prediction/) });
    expect(await call(t, "get_measurements")).toMatchObject({ ok: true, inferenceSource: "mock", note: expect.stringMatching(/mock pipeline/) });
  });

  it("claims no segmentation or measurements for a failed job", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job({ status: "FAILED", result_id: null, error_code: "INFERENCE_FAILED" }));
    const t = await openViewerAndConnect();
    await screen.findByText(/The job has not completed \(status: FAILED\)/);

    expect(await call(t, "get_viewer_state")).toMatchObject({ inferenceStatus: "failed", segmentationAvailable: false, segmentationVisible: false });
    expect(await call(t, "toggle_segmentation", { enabled: true })).toMatchObject({ ok: false });
    expect(await call(t, "get_measurements")).toMatchObject({ ok: false });
    expect(await call(t, "get_analysis_status")).toMatchObject({ status: "failed" });
  });

  it("claims no segmentation when no analysis is open", async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={[`/cases/${CASE}/viewer`]}>
        <Routes><Route path="/cases/:caseId/viewer" element={<ViewerPage />} /></Routes>
      </MemoryRouter>,
    );
    await screen.findByTestId("plane-axial");
    await user.click(screen.getByRole("button", { name: /open imaging assistant/i }));
    await user.type(screen.getByLabelText(/ask about this scan/i), "hi{Enter}");
    await waitFor(() => expect(FakeTransport.instances).toHaveLength(1));
    const t = FakeTransport.last;

    expect(await call(t, "get_viewer_state")).toMatchObject({ inferenceSource: "none", inferenceStatus: "idle", segmentationAvailable: false });
    expect(await call(t, "toggle_segmentation", { enabled: true })).toMatchObject({ ok: false, error: expect.stringMatching(/No analysis result is open/) });
  });

  it("sends the model no file names or voxel data", async () => {
    vi.mocked(fetchCase).mockResolvedValue({
      case_id: CASE, status: "READY", created_at: "", modalities_present: [], has_ground_truth: false, total_bytes: 1,
      files: [{ modality: "flair", original_filename: "JaneDoe_MRN12345_flair.nii.gz", size_bytes: 1, shape: null, spacing: null, warnings: [] }],
      validation: null, error: null, detail: null, inference: "",
    });
    const t = await openViewerAndConnect();
    await waitFor(() => expect(axial()).toHaveAttribute("data-overlay", "true"));
    const payload = JSON.stringify([
      await call(t, "get_viewer_state"),
      await call(t, "get_measurements"),
      await call(t, "get_analysis_status"),
    ]);
    expect(payload).not.toMatch(/JaneDoe|MRN|\.nii/);
    expect(payload.length).toBeLessThan(4000);
  });
});
