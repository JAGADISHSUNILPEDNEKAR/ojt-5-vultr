/**
 * ViewerPage data-provenance tests.
 *
 * PlaneView and Tumor3DViewer are replaced by probes that report WHICH volume
 * objects they received, so these tests prove the wiring: each modality shows
 * its own volume, the segmentation comes from the result being viewed, it is
 * withheld when provenance cannot be verified, and switching cases never
 * leaves the previous case's data on screen. Pixel/mesh correctness is
 * covered by the sliceExtraction and meshGeneration unit tests.
 */

import { act, render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes, useNavigate } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { ViewerPage } from "./ViewerPage";
import { realProvenance, syntheticProvenance } from "../test/provenanceFixtures";
import { unavailableClassification } from "../test/classificationFixtures";
import type { JobStatusResponse, ResultResponse } from "../types/api";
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
  fetchReferenceVolume: vi.fn(async () => ({ present: false, disclaimer: "", volume: null })),
  uploadReferenceVolume: vi.fn(),
  deleteReferenceVolume: vi.fn(),
}));

type Tagged = NiftiVolume & { tag: string };
const tagOf = (volume: NiftiVolume | null) => (volume ? (volume as Tagged).tag : "none");

vi.mock("../components/viewer/PlaneView", () => ({
  PlaneView: (props: { plane: string; mriVolume: NiftiVolume | null; segVolume: NiftiVolume | null; totalSlices: number }) => (
    <div
      data-testid={`plane-${props.plane}`}
      data-mri={tagOf(props.mriVolume)}
      data-seg={tagOf(props.segVolume)}
      data-total={props.totalSlices}
    />
  ),
}));
vi.mock("../components/viewer/Tumor3DViewer", () => ({
  Tumor3DViewer: (props: {
    mriVolume: NiftiVolume | null;
    segVolume: NiftiVolume | null;
    error: string | null;
    modalityVolumes?: Record<string, NiftiVolume>;
  }) => (
    <div
      data-testid="viewer-3d"
      data-mri={tagOf(props.mriVolume)}
      data-seg={tagOf(props.segVolume)}
      data-error={props.error ?? ""}
      data-modalities={Object.entries(props.modalityVolumes ?? {})
        .map(([m, v]) => `${m}=${tagOf(v)}`)
        .sort()
        .join(",")}
    />
  ),
}));

import { loadNiftiFromUrl, loadResultSegmentation } from "../lib/nifti";
import { fetchCase, fetchJob, fetchResult } from "../lib/api";

const LPS = new Float64Array([-1, 0, 0, 0, 0, -1, 0, 239, 0, 0, 1, 0, 0, 0, 0, 1]);

function volume(tag: string, shape: [number, number, number] = [8, 8, 8]): Tagged {
  return { tag, data: new Float32Array(shape[0] * shape[1] * shape[2]), shape, affine: LPS, spacing: [1, 1, 1] };
}

function job(caseId: string, jobId: string, overrides: Partial<JobStatusResponse> = {}): JobStatusResponse {
  return {
    job_id: jobId,
    case_id: caseId,
    job_type: "PREDICT",
    status: "COMPLETED",
    progress: 100,
    inference_source: "pytorch",
    model_version: "unet3d-ep19-daebd45d19f8",
    result_id: `result-${jobId}`,
    error_code: null,
    error_message: null,
    created_at: "2026-01-01T00:00:00Z",
    started_at: "2026-01-01T00:00:01Z",
    completed_at: "2026-01-01T00:00:02Z",
    ...overrides,
  };
}

function result(caseId: string, jobId: string, overrides: Partial<ResultResponse> = {}): ResultResponse {
  return {
    result_id: `result-${jobId}`,
    job_id: jobId,
    case_id: caseId,
    status: "COMPLETED",
    inference_source: "pytorch",
    model_version: "unet3d-ep19-daebd45d19f8",
    segmentation: { available: true },
    measurements: {
      synthetic: false, description: null, voxel_spacing_mm: [1, 1, 1], voxel_volume_mm3: 1,
      foreground_voxels: 0, foreground_volume_mm3: 0, foreground_volume_cm3: 0, regions: null,
    },
    evaluation: { available: false, ground_truth_available: false, per_class: null, mean_dice: null, mean_hd95: null },
    classification: unavailableClassification(),
    provenance: realProvenance(caseId, jobId),
    created_at: "2026-01-01T00:00:02Z",
    ...overrides,
  };
}

let navigateTo: (to: string) => void = () => {};
function Navigator() {
  navigateTo = useNavigate();
  return null;
}

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Navigator />
      <Routes>
        <Route path="/cases/:caseId/viewer" element={<ViewerPage />} />
      </Routes>
    </MemoryRouter>,
  );
}

/** Per-case, per-modality MRI with distinct shapes so the displayed volume is observable. */
function mockCaseVolumes() {
  const shapes: Record<string, [number, number, number]> = {
    flair: [8, 8, 8], t1: [8, 8, 6], t1ce: [8, 8, 5], t2: [8, 8, 4],
  };
  vi.mocked(loadNiftiFromUrl).mockImplementation(async (caseId, modality) =>
    volume(`${caseId}:${modality}`, caseId === "case-B" ? [6, 6, 3] : shapes[modality]),
  );
  vi.mocked(loadResultSegmentation).mockImplementation(async (resultId) =>
    volume(`seg:${resultId}`),
  );
}

beforeEach(() => {
  vi.clearAllMocks();
  sessionStorage.clear();
  vi.mocked(fetchCase).mockRejectedValue(new Error("metadata not needed"));
  mockCaseVolumes();
});

const plane = (name: string) => screen.getByTestId(`plane-${name}`);

describe("segmentation provenance gate", () => {
  it("shows the segmentation of the requested result when it is verified real", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job("case-A", "job-1"));
    vi.mocked(fetchResult).mockResolvedValue(result("case-A", "job-1"));
    renderAt("/cases/case-A/viewer?job=job-1");

    expect(await screen.findByText(/trained 3d u-net segmentation/i)).toBeInTheDocument();
    await waitFor(() => expect(plane("axial").dataset.seg).toBe("seg:result-job-1"));
    expect(loadResultSegmentation).toHaveBeenCalledWith("result-job-1");
    expect(screen.getByTestId("provenance-badge")).toHaveTextContent(/trained model/i);
    expect(screen.queryByText(/synthetic/i)).not.toBeInTheDocument();
  });

  it("shows a synthetic result only with an explicit synthetic label", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job("case-A", "job-1", { inference_source: "mock" }));
    vi.mocked(fetchResult).mockResolvedValue(
      result("case-A", "job-1", { provenance: syntheticProvenance("case-A", "job-1") }),
    );
    renderAt("/cases/case-A/viewer?job=job-1");

    expect(await screen.findByText(/synthetic demo segmentation/i)).toBeInTheDocument();
    await waitFor(() => expect(plane("axial").dataset.seg).toBe("seg:result-job-1"));
    expect(screen.getByTestId("provenance-badge")).toHaveTextContent(/synthetic demo/i);
  });

  it.each([
    ["missing provenance", { provenance: null }],
    ["backend verdict invalid", { provenance: realProvenance("case-A", "job-1", { status: "invalid", issues: ["No segmentation integrity hash was recorded (legacy result)."] }) }],
    ["unknown source", { provenance: realProvenance("case-A", "job-1", { inference_source: "unknown", status: "verified_real" }) }],
    ["synthetic flag missing", { provenance: realProvenance("case-A", "job-1", { synthetic: null }) }],
    ["real without model version", { provenance: realProvenance("case-A", "job-1", { model_version: null }) }],
    ["contradictory real+synthetic", { provenance: realProvenance("case-A", "job-1", { synthetic: true }) }],
    ["no segmentation artifact", { segmentation: { available: false } }],
    ["result from another job", { job_id: "job-2", provenance: realProvenance("case-A", "job-2") }],
  ])("withholds the segmentation when provenance is ambiguous: %s", async (_label, overrides) => {
    vi.mocked(fetchJob).mockResolvedValue(job("case-A", "job-1"));
    vi.mocked(fetchResult).mockResolvedValue(result("case-A", "job-1", overrides as Partial<ResultResponse>));
    renderAt("/cases/case-A/viewer?job=job-1");

    expect(await screen.findByText(/segmentation withheld/i)).toBeInTheDocument();
    expect(screen.getByTestId("provenance-badge")).toHaveTextContent(/unverified/i);
    await screen.findByTestId("plane-axial");
    expect(plane("axial").dataset.seg).toBe("none");
    expect(loadResultSegmentation).not.toHaveBeenCalled();
    // The patient's MRI itself is still shown.
    expect(plane("axial").dataset.mri).toBe("case-A:flair");
  });

  it("refuses a job that belongs to a different case", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job("case-OTHER", "job-1"));
    renderAt("/cases/case-A/viewer?job=job-1");

    expect(await screen.findByText(/belongs to a different case/i)).toBeInTheDocument();
    expect(fetchResult).not.toHaveBeenCalled();
    expect(loadResultSegmentation).not.toHaveBeenCalled();
  });

  it("never loads a segmentation when no job is selected", async () => {
    renderAt("/cases/case-A/viewer");
    await screen.findByTestId("plane-axial");
    expect(fetchJob).not.toHaveBeenCalled();
    expect(loadResultSegmentation).not.toHaveBeenCalled();
    expect(plane("axial").dataset.seg).toBe("none");
  });

  it("withholds the 3D tumor too when provenance is invalid", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job("case-A", "job-1"));
    vi.mocked(fetchResult).mockResolvedValue(result("case-A", "job-1", { provenance: null }));
    renderAt("/cases/case-A/viewer?job=job-1");
    await screen.findByText(/segmentation withheld/i);

    fireEvent.click(screen.getByRole("button", { name: /open 3d viewer/i }));
    const viewer3d = screen.getByTestId("viewer-3d");
    expect(viewer3d.dataset.seg).toBe("none");
    expect(viewer3d.dataset.error).toMatch(/withheld/i);
    expect(viewer3d.dataset.mri).toBe("case-A:flair");
  });
});

describe("modality selection", () => {
  it("each modality displays its own volume", async () => {
    renderAt("/cases/case-A/viewer");
    await waitFor(() => expect(plane("axial").dataset.mri).toBe("case-A:flair"));

    for (const [modality, axialSlices] of [["t1", "6"], ["t1ce", "5"], ["t2", "4"], ["flair", "8"]] as const) {
      fireEvent.change(screen.getByLabelText(/modality/i), { target: { value: modality } });
      await waitFor(() => expect(plane("axial").dataset.mri).toBe(`case-A:${modality}`));
      for (const name of ["axial", "coronal", "sagittal"]) {
        expect(plane(name).dataset.mri).toBe(`case-A:${modality}`);
      }
      // The volume really changed, not just a label: its geometry differs.
      expect(plane("axial").dataset.total).toBe(axialSlices);
      expect(loadNiftiFromUrl).toHaveBeenCalledWith("case-A", modality);
    }
  });

  it("the 3D brain is built from the currently selected modality's volume", async () => {
    renderAt("/cases/case-A/viewer");
    await waitFor(() => expect(plane("axial").dataset.mri).toBe("case-A:flair"));
    fireEvent.click(screen.getByRole("button", { name: /open 3d viewer/i }));
    expect(screen.getByTestId("viewer-3d").dataset.mri).toBe("case-A:flair");

    // The 3D panel stays open across the switch and follows the new volume.
    fireEvent.change(screen.getByLabelText(/modality/i), { target: { value: "t2" } });
    await waitFor(() => expect(plane("axial").dataset.mri).toBe("case-A:t2"));
    expect(screen.getByTestId("viewer-3d").dataset.mri).toBe("case-A:t2");
  });
});

describe("3D multi-modality loading", () => {
  it("loads this case's other modalities when 3D opens and shares them with the viewer", async () => {
    renderAt("/cases/case-A/viewer");
    await waitFor(() => expect(plane("axial").dataset.mri).toBe("case-A:flair"));
    expect(loadNiftiFromUrl).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: /open 3d viewer/i }));
    await waitFor(() =>
      expect(screen.getByTestId("viewer-3d").dataset.modalities).toBe(
        "flair=case-A:flair,t1=case-A:t1,t1ce=case-A:t1ce,t2=case-A:t2",
      ),
    );

    // Switching the 2D modality reuses the already-parsed volume (no refetch).
    const calls = vi.mocked(loadNiftiFromUrl).mock.calls.length;
    fireEvent.change(screen.getByLabelText(/modality/i), { target: { value: "t2" } });
    await waitFor(() => expect(plane("axial").dataset.mri).toBe("case-A:t2"));
    expect(vi.mocked(loadNiftiFromUrl).mock.calls.length).toBe(calls);
  });
});

describe("cross-case isolation", () => {
  it("switching to case B replaces MRI, segmentation, brain and tumor inputs with case B's", async () => {
    vi.mocked(fetchJob).mockImplementation(async (jobId) =>
      jobId === "job-A" ? job("case-A", "job-A") : job("case-B", "job-B"),
    );
    vi.mocked(fetchResult).mockImplementation(async (resultId) =>
      resultId === "result-job-A" ? result("case-A", "job-A") : result("case-B", "job-B"),
    );

    renderAt("/cases/case-A/viewer?job=job-A");
    await waitFor(() => expect(plane("axial").dataset.seg).toBe("seg:result-job-A"));
    expect(plane("axial").dataset.mri).toBe("case-A:flair");
    fireEvent.click(screen.getByRole("button", { name: /open 3d viewer/i }));
    expect(screen.getByTestId("viewer-3d").dataset.seg).toBe("seg:result-job-A");

    // Case B's MRI is held pending so the in-between state is observable.
    let releaseB!: () => void;
    const pendingB = new Promise<void>((resolve) => { releaseB = resolve; });
    vi.mocked(loadNiftiFromUrl).mockImplementation(async (caseId, modality) => {
      if (caseId === "case-B") await pendingB;
      return volume(`${caseId}:${modality}`, caseId === "case-B" ? [6, 6, 3] : [8, 8, 8]);
    });

    act(() => navigateTo("/cases/case-B/viewer?job=job-B"));

    // Nothing from case A may remain on screen while case B loads.
    await screen.findByText(/loading mri volumes/i);
    expect(screen.queryByTestId("plane-axial")).not.toBeInTheDocument();
    expect(screen.queryByTestId("viewer-3d")).not.toBeInTheDocument();

    await act(async () => releaseB());
    await waitFor(() => expect(plane("axial").dataset.mri).toBe("case-B:flair"));
    await waitFor(() => expect(plane("axial").dataset.seg).toBe("seg:result-job-B"));
    expect(plane("axial").dataset.total).toBe("3");
    expect(loadResultSegmentation).toHaveBeenLastCalledWith("result-job-B");

    // The 3D panel (still open from case A) now receives only case B's data.
    const viewer3d = screen.getByTestId("viewer-3d");
    expect(viewer3d.dataset.mri).toBe("case-B:flair");
    expect(viewer3d.dataset.seg).toBe("seg:result-job-B");
  });

  it("drops case A's segmentation even if case B's result cannot be verified", async () => {
    vi.mocked(fetchJob).mockImplementation(async (jobId) =>
      jobId === "job-A" ? job("case-A", "job-A") : job("case-B", "job-B"),
    );
    vi.mocked(fetchResult).mockImplementation(async (resultId) =>
      resultId === "result-job-A"
        ? result("case-A", "job-A")
        : result("case-B", "job-B", { provenance: null }),
    );

    renderAt("/cases/case-A/viewer?job=job-A");
    await waitFor(() => expect(plane("axial").dataset.seg).toBe("seg:result-job-A"));

    act(() => navigateTo("/cases/case-B/viewer?job=job-B"));
    await screen.findByText(/segmentation withheld/i);
    await waitFor(() => expect(plane("axial").dataset.mri).toBe("case-B:flair"));
    expect(plane("axial").dataset.seg).toBe("none");
  });
});
