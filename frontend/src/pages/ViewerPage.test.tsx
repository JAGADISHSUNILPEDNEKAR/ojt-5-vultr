/**
 * ViewerPage integration tests.
 *
 * Tests component rendering, loading states, disclaimer visibility,
 * and control presence. Does NOT test canvas rendering or WebGL
 * (those are tested through the unit tests on sliceExtraction and meshGeneration).
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, within as getWithin } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";

import { ViewerPage } from "./ViewerPage";

// Mock the nifti loader to avoid real network requests
vi.mock("../lib/nifti", () => ({
  loadNiftiFromUrl: vi.fn(),
  loadReferenceNifti: vi.fn(),
  loadResultSegmentation: vi.fn(),
  NIFTI_DATATYPE: { UINT8: 2, INT16: 4, INT32: 8, FLOAT32: 16, FLOAT64: 64, UINT16: 512 },
}));

// Metadata panel calls the API client; keep it off the network.
vi.mock("../lib/api", () => ({
  fetchCase: vi.fn(),
  fetchJob: vi.fn(),
  fetchResult: vi.fn(),
  fetchSliceCaptures: vi.fn(),
  uploadSliceCapture: vi.fn(),
  deleteSliceCapture: vi.fn(),
  downloadSliceCapture: vi.fn(),
  fetchSliceCaptureImage: vi.fn(),
  fetchReferenceVolume: vi.fn(async () => ({
    present: false,
    disclaimer: "",
    volume: null,
  })),
  uploadReferenceVolume: vi.fn(),
  deleteReferenceVolume: vi.fn(),
}));

// Mock react-three-fiber since jsdom doesn't support WebGL
vi.mock("@react-three/fiber", () => ({
  Canvas: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="three-canvas">{children}</div>
  ),
}));

vi.mock("@react-three/drei", () => ({
  OrbitControls: () => null,
}));

import userEventDefault from "@testing-library/user-event";
import { loadNiftiFromUrl, loadReferenceNifti, loadResultSegmentation } from "../lib/nifti";
import {
  fetchCase,
  fetchJob,
  fetchReferenceVolume,
  fetchResult,
  fetchSliceCaptures,
  uploadSliceCapture,
} from "../lib/api";
import type { CaseResponse, JobStatusResponse, ReferenceVolumeView, ResultResponse } from "../types/api";
import { ApiError } from "../types/api";
import { REFERENCE_SEQUENCE_DISCLAIMER } from "../lib/referenceSequence";
import type { NiftiVolume } from "../types/viewer";
import { capture, captureList } from "../test/captureFixtures";
import { realProvenance } from "../test/provenanceFixtures";

const mockCase: CaseResponse = {
  case_id: "test-case-123",
  status: "READY",
  created_at: "2026-01-01T09:30:00Z",
  modalities_present: ["flair", "t1", "t1ce", "t2"],
  has_ground_truth: false,
  total_bytes: 1024,
  files: [],
  validation: null,
  error: null,
  detail: null,
  inference: "not_started",
};

const mockVolume: NiftiVolume = {
  data: new Float32Array(8 * 8 * 8),
  shape: [8, 8, 8],
  affine: new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
  spacing: [1, 1, 1],
};

/** Same geometry, but every voxel carries a value the readout can report. */
const valuedVolume: NiftiVolume = {
  ...mockVolume,
  data: Float32Array.from({ length: 8 * 8 * 8 }, (_, i) => i + 1),
};

function renderViewer(caseId = "test-case-123", search = "") {
  return render(
    <MemoryRouter initialEntries={[`/cases/${caseId}/viewer${search}`]}>
      <Routes>
        <Route path="/cases/:caseId/viewer" element={<ViewerPage />} />
      </Routes>
    </MemoryRouter>,
  );
}

describe("ViewerPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchCase).mockResolvedValue(mockCase);
    vi.mocked(fetchJob).mockResolvedValue(
      undefined as never, // no ?job= in the test URL, so this is never called
    );
  });

  it("shows loading state initially", () => {
    const mockedLoad = vi.mocked(loadNiftiFromUrl);
    mockedLoad.mockReturnValue(new Promise(() => {})); // Never resolves

    renderViewer();

    expect(screen.getByText(/loading mri volumes/i)).toBeInTheDocument();
  });

  it("states that only MRI is shown when no inference result is selected", async () => {
    const mockedLoad = vi.mocked(loadNiftiFromUrl);
    mockedLoad.mockResolvedValue(mockVolume);

    renderViewer();

    expect(
      await screen.findByText(/mri only — no inference result selected/i),
    ).toBeInTheDocument();
    expect(screen.queryByText(/synthetic/i)).not.toBeInTheDocument();
  });

  it("shows modality selector after loading", async () => {
    const mockedLoad = vi.mocked(loadNiftiFromUrl);
    mockedLoad.mockResolvedValue(mockVolume);

    renderViewer();

    const selector = await screen.findByLabelText(/modality/i);
    expect(selector).toBeInTheDocument();
  });

  it("shows error state on load failure", async () => {
    const mockedLoad = vi.mocked(loadNiftiFromUrl);
    mockedLoad.mockRejectedValue(new Error("Network error"));

    renderViewer();

    expect(
      await screen.findByText(/failed to load viewer/i),
    ).toBeInTheDocument();
  });

  it("renders three plane views after loading", async () => {
    const mockedLoad = vi.mocked(loadNiftiFromUrl);
    mockedLoad.mockResolvedValue(mockVolume);

    renderViewer();

    expect(await screen.findByText("AXIAL")).toBeInTheDocument();
    expect(screen.getByText("CORONAL")).toBeInTheDocument();
    expect(screen.getByText("SAGITTAL")).toBeInTheDocument();
  });

  it("renders slice controls after loading", async () => {
    const mockedLoad = vi.mocked(loadNiftiFromUrl);
    mockedLoad.mockResolvedValue(mockVolume);

    renderViewer();

    expect(
      await screen.findByText(/slice navigation/i),
    ).toBeInTheDocument();
  });

  it("renders overlay toggle after loading", async () => {
    const mockedLoad = vi.mocked(loadNiftiFromUrl);
    mockedLoad.mockResolvedValue(mockVolume);

    renderViewer();

    expect(
      await screen.findByRole("switch", { name: /toggle segmentation overlay/i }),
    ).toBeInTheDocument();
  });

  it("renders region visibility controls after loading", async () => {
    const mockedLoad = vi.mocked(loadNiftiFromUrl);
    mockedLoad.mockResolvedValue(mockVolume);

    renderViewer();

    expect(
      await screen.findByText(/region visibility/i),
    ).toBeInTheDocument();
    // Label 1 is the necrotic / non-enhancing core. It is not the tumour
    // core, which is the union of labels 1 and 4 and is reported separately.
    expect(screen.getByLabelText(/toggle necrotic core/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/toggle edema/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/toggle enhancing tumor/i)).toBeInTheDocument();
  });

  it("offers overlay, contour, and mask display modes", async () => {
    const mockedLoad = vi.mocked(loadNiftiFromUrl);
    mockedLoad.mockResolvedValue(mockVolume);

    renderViewer();

    expect(await screen.findByRole("button", { name: "Overlay" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "Contour" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Mask" })).toBeInTheDocument();
  });

  it("renders open 3D view button after loading", async () => {
    const mockedLoad = vi.mocked(loadNiftiFromUrl);
    mockedLoad.mockResolvedValue(mockVolume);

    renderViewer();

    expect(
      await screen.findByRole("button", { name: /open 3d/i }),
    ).toBeInTheDocument();
  });

  it("shows case ID in toolbar", async () => {
    const mockedLoad = vi.mocked(loadNiftiFromUrl);
    mockedLoad.mockResolvedValue(mockVolume);

    renderViewer("abcdef12-3456-7890-abcd-ef1234567890");

    expect(
      await screen.findByText("abcdef12…"),
    ).toBeInTheDocument();
  });
});

describe("ViewerPage case metadata", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(loadNiftiFromUrl).mockResolvedValue(mockVolume);
  });

  it("lists the modalities present on the case", async () => {
    vi.mocked(fetchCase).mockResolvedValue(mockCase);
    renderViewer();

    // Scoped to the panel: the modality selector renders these labels too.
    const panel = await screen.findByRole("region", { name: /case metadata/i });
    const within = getWithin(panel);
    for (const label of ["T1", "T1ce", "T2", "FLAIR"]) {
      expect(within.getByText(label)).toBeInTheDocument();
    }
    expect(within.getByText("test-case-123")).toBeInTheDocument();
    expect(within.getByText(/not started/i)).toBeInTheDocument();
  });

  it("keeps the viewer usable when case metadata fails to load", async () => {
    vi.mocked(fetchCase).mockRejectedValue(new Error("boom"));
    renderViewer();

    expect(
      await screen.findByText(/case details are unavailable/i),
    ).toBeInTheDocument();
    // Viewer itself still renders.
    expect(await screen.findByText(/slice navigation/i)).toBeInTheDocument();
  });
});

describe("ViewerPage keyboard slice navigation", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchCase).mockResolvedValue(mockCase);
    vi.mocked(loadNiftiFromUrl).mockResolvedValue(mockVolume);
  });

  /** The axial slider is the authoritative readout of the axial index. */
  function axialSlider(): HTMLInputElement {
    return screen.getByLabelText(/axial slice slider/i) as HTMLInputElement;
  }

  it("steps the active plane forward with KeyL and back with KeyJ", async () => {
    const user = userEventDefault.setup();
    renderViewer();
    await screen.findByText(/slice navigation/i);

    // 8-voxel volume: initial axial index is the centre, 4.
    expect(axialSlider().value).toBe("4");

    await user.keyboard("{l>}{/l}");
    expect(axialSlider().value).toBe("5");

    await user.keyboard("{j>}{/j}");
    await user.keyboard("{j>}{/j}");
    expect(axialSlider().value).toBe("3");
  });

  it("clamps at the volume bounds instead of wrapping", async () => {
    const user = userEventDefault.setup();
    renderViewer();
    await screen.findByText(/slice navigation/i);

    for (let i = 0; i < 10; i += 1) await user.keyboard("{j>}{/j}");
    expect(axialSlider().value).toBe("0");

    for (let i = 0; i < 20; i += 1) await user.keyboard("{l>}{/l}");
    expect(axialSlider().value).toBe("7");
  });

  it("cycles the active plane with KeyK so all three are reachable", async () => {
    const user = userEventDefault.setup();
    renderViewer();
    await screen.findByText(/slice navigation/i);

    const coronal = screen.getByLabelText(/coronal slice slider/i) as HTMLInputElement;
    expect(coronal.value).toBe("4");

    // Axial -> coronal, then step coronal rather than axial.
    await user.keyboard("{k>}{/k}");
    await user.keyboard("{l>}{/l}");

    expect(coronal.value).toBe("5");
    expect(axialSlider().value).toBe("4");
  });
});

describe("ViewerPage back navigation to results", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    sessionStorage.clear();
    vi.mocked(fetchCase).mockResolvedValue(mockCase);
    vi.mocked(loadNiftiFromUrl).mockResolvedValue(mockVolume);
  });

  it("renders back to inference results link when opened with a job query param", async () => {
    vi.mocked(fetchJob).mockResolvedValue({
      job_id: "test-job-456",
      case_id: "test-case-123",
      job_type: "inference",
      status: "COMPLETED",
      progress: 100,
      inference_source: "mock",
      model_version: "v1",
      result_id: "res-123",
      error_code: null,
      error_message: null,
      created_at: "2026-01-01T10:00:00Z",
      started_at: "2026-01-01T10:00:01Z",
      completed_at: "2026-01-01T10:00:05Z",
    });

    renderViewer("test-case-123", "?job=test-job-456");

    // Main back link to inference results
    const backToResultsLink = await screen.findByRole("link", {
      name: /back to inference results/i,
    });
    expect(backToResultsLink).toBeInTheDocument();
    expect(backToResultsLink).toHaveAttribute(
      "href",
      "/app/cases/test-case-123/jobs/test-job-456",
    );

    // Toolbar back to results button
    const toolbarBackLink = screen.getByRole("link", {
      name: /back to results/i,
    });
    expect(toolbarBackLink).toBeInTheDocument();
    expect(toolbarBackLink).toHaveAttribute(
      "href",
      "/app/cases/test-case-123/jobs/test-job-456",
    );

    // Full report link
    const reportLink = screen.getByRole("link", {
      name: /view full report/i,
    });
    expect(reportLink).toBeInTheDocument();
    expect(reportLink).toHaveAttribute(
      "href",
      "/app/cases/test-case-123/jobs/test-job-456/report",
    );
  });

  it("renders link to results in metadata panel when job is completed", async () => {
    vi.mocked(fetchJob).mockResolvedValue({
      job_id: "test-job-456",
      case_id: "test-case-123",
      job_type: "inference",
      status: "COMPLETED",
      progress: 100,
      inference_source: "mock",
      model_version: "v1",
      result_id: "res-123",
      error_code: null,
      error_message: null,
      created_at: "2026-01-01T10:00:00Z",
      started_at: "2026-01-01T10:00:01Z",
      completed_at: "2026-01-01T10:00:05Z",
    });

    renderViewer("test-case-123", "?job=test-job-456");

    const metadataResultLink = await screen.findByRole("link", {
      name: /view results/i,
    });
    expect(metadataResultLink).toBeInTheDocument();
    expect(metadataResultLink).toHaveAttribute(
      "href",
      "/app/cases/test-case-123/jobs/test-job-456",
    );
  });

  it("falls back to back to home when no job is associated", async () => {
    vi.mocked(fetchJob).mockResolvedValue(undefined as never);

    renderViewer("test-case-123", "");

    const backHomeLinks = await screen.findAllByRole("link", {
      name: /back to home/i,
    });
    expect(backHomeLinks.length).toBeGreaterThanOrEqual(1);
    for (const link of backHomeLinks) {
      expect(link).toHaveAttribute("href", "/app");
    }
  });

  describe("Wheel interactions on slice viewports", () => {
    beforeEach(() => {
      vi.mocked(fetchCase).mockResolvedValue(mockCase);
      vi.mocked(loadNiftiFromUrl).mockResolvedValue(mockVolume);
      vi.mocked(fetchJob).mockResolvedValue(undefined as never);
    });

    it("navigates to next slice on normal vertical wheel down", async () => {
      renderViewer();

      await screen.findByText(/slice navigation/i);

      const viewports = screen.getAllByTitle(/scroll to navigate slices/i);
      expect(viewports.length).toBe(3);

      const axialViewport = viewports[0];
      const axialCounter = axialViewport.closest(".viewer-plane-card")?.querySelector(".viewer-plane-slice-counter");
      expect(axialCounter?.textContent).toBe("5/8");

      fireEvent.wheel(axialViewport, { deltaY: 50 });

      expect(axialCounter?.textContent).toBe("6/8");
    });

    it("navigates to previous slice on normal vertical wheel up", async () => {
      renderViewer();

      await screen.findByText(/slice navigation/i);

      const viewports = screen.getAllByTitle(/scroll to navigate slices/i);
      const axialViewport = viewports[0];
      const axialCounter = axialViewport.closest(".viewer-plane-card")?.querySelector(".viewer-plane-slice-counter");
      expect(axialCounter?.textContent).toBe("5/8");

      fireEvent.wheel(axialViewport, { deltaY: -50 });

      expect(axialCounter?.textContent).toBe("4/8");
    });

    it("does not change slice when Ctrl key is held (zoom mode)", async () => {
      renderViewer();

      await screen.findByText(/slice navigation/i);

      const viewports = screen.getAllByTitle(/scroll to navigate slices/i);
      const axialViewport = viewports[0];
      const axialCounter = axialViewport.closest(".viewer-plane-card")?.querySelector(".viewer-plane-slice-counter");
      expect(axialCounter?.textContent).toBe("5/8");

      fireEvent.wheel(axialViewport, { deltaY: 50, ctrlKey: true });

      expect(axialCounter?.textContent).toBe("5/8");
    });

    it("does not change slice when Cmd (meta) key is held (macOS zoom mode)", async () => {
      renderViewer();

      await screen.findByText(/slice navigation/i);

      const viewports = screen.getAllByTitle(/scroll to navigate slices/i);
      const axialViewport = viewports[0];
      const axialCounter = axialViewport.closest(".viewer-plane-card")?.querySelector(".viewer-plane-slice-counter");
      expect(axialCounter?.textContent).toBe("5/8");

      fireEvent.wheel(axialViewport, { deltaY: 50, metaKey: true });

      expect(axialCounter?.textContent).toBe("5/8");
    });

    it("does not change slice on horizontal trackpad drift", async () => {
      renderViewer();

      await screen.findByText(/slice navigation/i);

      const viewports = screen.getAllByTitle(/scroll to navigate slices/i);
      const axialViewport = viewports[0];
      const axialCounter = axialViewport.closest(".viewer-plane-card")?.querySelector(".viewer-plane-slice-counter");
      expect(axialCounter?.textContent).toBe("5/8");

      fireEvent.wheel(axialViewport, { deltaX: 80, deltaY: 10 });

      expect(axialCounter?.textContent).toBe("5/8");
    });

    it("clamps slice index at the boundary and never produces invalid indices", async () => {
      renderViewer();

      await screen.findByText(/slice navigation/i);

      const viewports = screen.getAllByTitle(/scroll to navigate slices/i);
      const axialViewport = viewports[0];
      const axialCounter = axialViewport.closest(".viewer-plane-card")?.querySelector(".viewer-plane-slice-counter");

      // Repeatedly scroll down past the max slice (total = 8)
      for (let i = 0; i < 15; i++) {
        fireEvent.wheel(axialViewport, { deltaY: 50 });
      }

      expect(axialCounter?.textContent).toBe("8/8");

      // Repeatedly scroll up past the minimum slice (1)
      for (let i = 0; i < 20; i++) {
        fireEvent.wheel(axialViewport, { deltaY: -50 });
      }

      expect(axialCounter?.textContent).toBe("1/8");
    });

    it("activates the wheeled plane for subsequent keyboard shortcuts", async () => {
      renderViewer();

      await screen.findByText(/slice navigation/i);

      const viewports = screen.getAllByTitle(/scroll to navigate slices/i);
      const coronalViewport = viewports[1];

      fireEvent.wheel(coronalViewport, { deltaY: 50 });

      expect(
        screen.getByText("(active for keyboard navigation)"),
      ).toBeInTheDocument();
    });
  });

  describe("Measurement interactions", () => {
    it("places first mark, prompts for second point, and completes measurement on click", async () => {
      const mockedLoad = vi.mocked(loadNiftiFromUrl);
      mockedLoad.mockResolvedValue(mockVolume);

      renderViewer();
      await screen.findByText("AXIAL");

      // Activate Distance measurement tool
      const distanceBtn = screen.getByRole("button", { name: /distance/i });
      fireEvent.click(distanceBtn);

      const axialPlane = screen.getByText("AXIAL").closest(".viewer-plane-card")!;
      const canvasArea = axialPlane.querySelector(".viewer-plane-canvas-area")!;
      vi.spyOn(canvasArea, "getBoundingClientRect").mockReturnValue({
        left: 0,
        top: 0,
        right: 200,
        bottom: 200,
        width: 200,
        height: 200,
      } as DOMRect);

      // Click first point
      fireEvent.click(canvasArea, { clientX: 50, clientY: 50 });

      expect(await screen.findByTestId("measurement-overlay")).toBeInTheDocument();
      expect(screen.getByText(/click a second point to measure/i)).toBeInTheDocument();

      // Click second point on the same plane
      fireEvent.click(canvasArea, { clientX: 100, clientY: 100 });

      const overlay = screen.getByTestId("measurement-overlay");
      expect(overlay.querySelector("line")).toBeInTheDocument();
      expect(overlay.querySelectorAll("circle")).toHaveLength(2);

      const readout = screen.getByTestId("measurement-readout");
      expect(readout).toHaveTextContent(/in-plane/i);
      expect(screen.getByRole("button", { name: /save/i })).toBeInTheDocument();
      expect(screen.getByPlaceholderText(/label \(optional\)/i)).toBeInTheDocument();
    });
  });
});



/**
 * Per-sequence window, presets and readout — target.md item 3.
 *
 * The behaviour that matters is that the window belongs to the sequence. A
 * reader windows FLAIR for oedema, switches to T1ce to judge enhancement, and
 * comes back: FLAIR must still be where they left it. This is also what item 4
 * depends on — four panes each want their own window, and if the state were
 * global the grid would have to rebuild it.
 */
describe("ViewerPage — per-sequence display window", () => {
  beforeEach(() => {
    vi.mocked(loadNiftiFromUrl).mockResolvedValue(mockVolume);
  });

  it("names the window panel after the sequence on screen", async () => {
    renderViewer();
    await screen.findByText("AXIAL");

    expect(screen.getByTestId("image-controls")).toHaveAttribute("data-modality", "flair");
    expect(screen.getByRole("heading", { name: /FLAIR window/i })).toBeInTheDocument();
  });

  it("keeps each sequence's window when the reader switches between them", async () => {
    const user = userEvent.setup();
    renderViewer();
    await screen.findByText("AXIAL");

    // Window FLAIR at 2-98%.
    await user.click(screen.getByRole("button", { name: "FLAIR, 2–98%" }));
    expect(screen.getByRole("button", { name: "FLAIR, 2–98%" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );

    // T1ce arrives at its OWN default, not wearing FLAIR's window.
    await user.selectOptions(await screen.findByLabelText(/modality/i), "t1ce");
    expect(await screen.findByRole("heading", { name: /T1ce window/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "T1ce, 1–99%" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getByRole("button", { name: "T1ce, 2–98%" })).toHaveAttribute(
      "aria-pressed",
      "false",
    );

    // Window T1ce differently again.
    await user.click(screen.getByRole("button", { name: "T1ce, 5–95%" }));

    // Back to FLAIR: still 2-98%, exactly where it was left.
    await user.selectOptions(screen.getByLabelText(/modality/i), "flair");
    expect(await screen.findByRole("button", { name: "FLAIR, 2–98%" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );

    // And T1ce kept its own.
    await user.selectOptions(screen.getByLabelText(/modality/i), "t1ce");
    expect(await screen.findByRole("button", { name: "T1ce, 5–95%" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
  });

  it("keeps brightness per sequence too, not just the percentile pair", async () => {
    const user = userEvent.setup();
    renderViewer();
    await screen.findByText("AXIAL");

    fireEvent.change(screen.getByLabelText("FLAIR brightness"), { target: { value: "40" } });
    expect(screen.getByLabelText("FLAIR brightness")).toHaveValue("40");

    await user.selectOptions(await screen.findByLabelText(/modality/i), "t2");
    expect(await screen.findByLabelText("T2 brightness")).toHaveValue("0");

    await user.selectOptions(screen.getByLabelText(/modality/i), "flair");
    expect(await screen.findByLabelText("FLAIR brightness")).toHaveValue("40");
  });

  it("resets one sequence without touching another", async () => {
    const user = userEvent.setup();
    renderViewer();
    await screen.findByText("AXIAL");

    await user.click(screen.getByRole("button", { name: "FLAIR, 5–95%" }));
    await user.selectOptions(await screen.findByLabelText(/modality/i), "t1");
    await user.click(await screen.findByRole("button", { name: "T1, 2–98%" }));
    await user.click(screen.getByRole("button", { name: /reset T1/i }));

    expect(screen.getByRole("button", { name: "T1, 1–99%" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );

    await user.selectOptions(screen.getByLabelText(/modality/i), "flair");
    expect(await screen.findByRole("button", { name: "FLAIR, 5–95%" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
  });

  it("ships the window disclaimer in the viewer, not in a footer", async () => {
    renderViewer();
    await screen.findByText("AXIAL");

    const disclaimer = screen.getByTestId("window-disclaimer");
    expect(disclaimer).toHaveTextContent(/percentile ranges of this volume/i);
    expect(disclaimer).toHaveTextContent(/arbitrary units/i);
  });
});

describe("ViewerPage — cursor intensity readout", () => {
  it("reports the stored voxel value under the cursor, in arbitrary units", async () => {
    vi.mocked(loadNiftiFromUrl).mockResolvedValue(valuedVolume);

    renderViewer();
    await screen.findByText("AXIAL");

    const axialPlane = screen.getByText("AXIAL").closest(".viewer-plane-card")!;
    const canvasArea = axialPlane.querySelector(".viewer-plane-canvas-area")!;
    vi.spyOn(canvasArea, "getBoundingClientRect").mockReturnValue({
      left: 0, top: 0, right: 200, bottom: 200, width: 200, height: 200,
      x: 0, y: 0, toJSON: () => {},
    } as DOMRect);

    // Nothing before the cursor is over the image.
    expect(screen.queryByTestId("axial-intensity-readout")).not.toBeInTheDocument();

    fireEvent.mouseMove(canvasArea, { clientX: 100, clientY: 100 });

    const readout = screen.getByTestId("axial-intensity-readout");
    expect(readout).toHaveTextContent("a.u.");
    expect(readout).toHaveAttribute(
      "title",
      expect.stringMatching(/stored voxel value/i),
    );
    // A real number from the volume, not a placeholder.
    expect(readout.textContent).toMatch(/\d/);
  });

  it("drops the readout when the cursor leaves the image", async () => {
    vi.mocked(loadNiftiFromUrl).mockResolvedValue(valuedVolume);

    renderViewer();
    await screen.findByText("AXIAL");

    const axialPlane = screen.getByText("AXIAL").closest(".viewer-plane-card")!;
    const canvasArea = axialPlane.querySelector(".viewer-plane-canvas-area")!;
    vi.spyOn(canvasArea, "getBoundingClientRect").mockReturnValue({
      left: 0, top: 0, right: 200, bottom: 200, width: 200, height: 200,
      x: 0, y: 0, toJSON: () => {},
    } as DOMRect);

    fireEvent.mouseMove(canvasArea, { clientX: 100, clientY: 100 });
    expect(screen.getByTestId("axial-intensity-readout")).toBeInTheDocument();

    fireEvent.mouseLeave(canvasArea);
    expect(screen.queryByTestId("axial-intensity-readout")).not.toBeInTheDocument();
  });

  it("never labels the readout as a calibrated or physical quantity", async () => {
    // §3.2: the handoff's "calibrated cursor intensity readout" was struck
    // from scope, not deferred. The viewer may DENY calibration — the
    // disclaimer does, in those words — but nothing may assert one.
    vi.mocked(loadNiftiFromUrl).mockResolvedValue(valuedVolume);

    const { container } = renderViewer();
    await screen.findByText("AXIAL");

    const axialPlane = screen.getByText("AXIAL").closest(".viewer-plane-card")!;
    const canvasArea = axialPlane.querySelector(".viewer-plane-canvas-area")!;
    vi.spyOn(canvasArea, "getBoundingClientRect").mockReturnValue({
      left: 0, top: 0, right: 200, bottom: 200, width: 200, height: 200,
      x: 0, y: 0, toJSON: () => {},
    } as DOMRect);
    fireEvent.mouseMove(canvasArea, { clientX: 100, clientY: 100 });

    // No absolute-unit vocabulary anywhere on the page.
    for (const banned of [/hounsfield/i, /\bHU\b/, /signal intensity unit/i]) {
      expect(container.textContent).not.toMatch(banned);
    }
    // Calibration is denied: the tissue-window sentence, plus the standing
    // §7.17 note (uncalibrated display; a calibrated diagnostic display is
    // somewhere else). The readout itself does not use the word.
    expect(container.textContent).toMatch(/not calibrated tissue windows/i);
    expect(container.textContent).toMatch(/uncalibrated display/i);
    expect(container.textContent).toMatch(/calibrated diagnostic display/i);
    expect(container.textContent?.match(/calibrated/gi)).toHaveLength(3);
    expect(screen.getByTestId("axial-intensity-readout").textContent).not.toMatch(/calibrated/i);
    // And the readout itself is labelled in arbitrary units.
    expect(screen.getByTestId("axial-intensity-readout")).toHaveTextContent("a.u.");
  });
});

/**
 * The 2×2 linked multi-sequence grid — target.md item 4.
 *
 * The single largest gap between this viewer and a reading view: a reader
 * cannot separate true enhancement from intrinsic T1 hyperintensity without T1
 * and T1ce simultaneously, nor non-enhancing tumour from vasogenic oedema
 * without T2 and FLAIR alongside. These pin the four acceptance conditions —
 * panes stay linked through zoom, pan and slice change; a sequence that failed
 * to load renders an explicit empty pane and never a blank one; each pane
 * carries its own window; and no measurement is implied across panes.
 */
async function openSequenceGrid(user: ReturnType<typeof userEvent.setup>) {
  renderViewer();
  await screen.findByText("AXIAL");
  await user.click(screen.getByRole("button", { name: /4 sequences/i }));
  return screen.getByTestId("sequence-grid");
}

describe("ViewerPage — the multi-sequence grid", () => {
  beforeEach(() => {
    vi.mocked(fetchCase).mockResolvedValue(mockCase);
    vi.mocked(loadNiftiFromUrl).mockResolvedValue(mockVolume);
  });

  it("shows the three-plane layout until the reader asks for the grid", async () => {
    renderViewer();
    await screen.findByText("AXIAL");

    expect(screen.getByTestId("plane-grid")).toBeInTheDocument();
    expect(screen.queryByTestId("sequence-grid")).not.toBeInTheDocument();
  });

  it("renders one pane per sequence, in reading-pair order", async () => {
    const user = userEvent.setup();
    const grid = await openSequenceGrid(user);

    // T1 beside T1ce, T2 beside FLAIR: each pair is the comparison a reader
    // actually makes, so neither question sits diagonally across the grid.
    const labels = Array.from(grid.querySelectorAll(".viewer-plane-label")).map(
      (node) => node.textContent,
    );
    expect(labels).toEqual(["T1", "T1ce", "T2", "FLAIR"]);
    expect(screen.queryByTestId("plane-grid")).not.toBeInTheDocument();
  });

  it("shows one plane across all four panes", async () => {
    const user = userEvent.setup();
    const grid = await openSequenceGrid(user);

    const planes = Array.from(grid.querySelectorAll(".viewer-plane-card")).map(
      (node) => (node as HTMLElement).dataset.plane,
    );
    expect(planes).toEqual(["axial", "axial", "axial", "axial"]);

    await user.selectOptions(screen.getByLabelText(/plane/i), "coronal");
    const switched = Array.from(
      screen.getByTestId("sequence-grid").querySelectorAll(".viewer-plane-card"),
    ).map((node) => (node as HTMLElement).dataset.plane);
    expect(switched).toEqual(["coronal", "coronal", "coronal", "coronal"]);
  });

  it("keeps the slice index linked across every pane", async () => {
    const user = userEvent.setup();
    const grid = await openSequenceGrid(user);

    const counters = () =>
      Array.from(
        screen.getByTestId("sequence-grid").querySelectorAll(".viewer-plane-slice-counter"),
      ).map((node) => node.textContent);

    expect(counters()).toEqual(["5/8", "5/8", "5/8", "5/8"]);

    // A wheel on one pane moves all four: the four volumes are on one voxel
    // grid, so the same index is the same anatomy.
    fireEvent.wheel(grid.querySelectorAll(".viewer-plane-canvas-area")[0]!, { deltaY: 30 });

    expect(counters()).toEqual(["6/8", "6/8", "6/8", "6/8"]);
  });

  it("keeps zoom and pan linked across every pane", async () => {
    const user = userEvent.setup();
    const grid = await openSequenceGrid(user);

    const transforms = () =>
      Array.from(
        screen.getByTestId("sequence-grid").querySelectorAll(".origin-top-left"),
      ).map((node) => (node as HTMLElement).style.transform);

    // Every pane starts at the same identity transform.
    const before = transforms();
    expect(new Set(before).size).toBe(1);

    // Ctrl+wheel zooms, and it must zoom all four: four sequences of the same
    // slice are only comparable while they show the same part of it.
    fireEvent.wheel(grid.querySelectorAll(".viewer-plane-canvas-area")[1]!, {
      deltaY: -200,
      ctrlKey: true,
    });

    const after = transforms();
    expect(new Set(after).size).toBe(1);
    expect(after[0]).not.toBe(before[0]);
    expect(after[0]).toMatch(/scale\(/);
  });

  it("does not link zoom across the three independent planes", async () => {
    // The other half of the same rule: those panes show different geometry,
    // so locking their pans together would be meaningless.
    renderViewer();
    await screen.findByText("AXIAL");
    const planeGrid = screen.getByTestId("plane-grid");

    fireEvent.wheel(planeGrid.querySelectorAll(".viewer-plane-canvas-area")[0]!, {
      deltaY: -200,
      ctrlKey: true,
    });

    const transforms = Array.from(
      screen.getByTestId("plane-grid").querySelectorAll(".origin-top-left"),
    ).map((node) => (node as HTMLElement).style.transform);
    expect(new Set(transforms).size).toBeGreaterThan(1);
  });

  it("gives each pane its own window, from item 3's per-sequence state", async () => {
    const user = userEvent.setup();
    renderViewer();
    await screen.findByText("AXIAL");

    // Window FLAIR at 2-98% while it is the displayed sequence.
    await user.click(screen.getByRole("button", { name: "FLAIR, 2–98%" }));
    await user.click(screen.getByRole("button", { name: /4 sequences/i }));

    const windows = Object.fromEntries(
      Array.from(
        screen.getByTestId("sequence-grid").querySelectorAll(".viewer-plane-card"),
      ).map((node) => [
        node.querySelector(".viewer-plane-label")?.textContent,
        (node as HTMLElement).dataset.window,
      ]),
    );

    expect(windows).toEqual({
      T1: "1-99",
      T1ce: "1-99",
      T2: "1-99",
      FLAIR: "2-98",
    });
  });

  it("toggles the overlay per pane, under the master switch", async () => {
    const user = userEvent.setup();
    await openSequenceGrid(user);

    const t1ce = screen.getByTestId("pane-overlay-t1ce");
    expect(t1ce).toHaveAttribute("aria-pressed", "true");

    await user.click(t1ce);

    expect(screen.getByTestId("pane-overlay-t1ce")).toHaveAttribute(
      "aria-pressed",
      "false",
    );
    // Only that pane: the point is reading one sequence clean while keeping
    // the model's output on another.
    expect(screen.getByTestId("pane-overlay-t2")).toHaveAttribute(
      "aria-pressed",
      "true",
    );
  });

  it("offers no measurement in the grid, and says why", async () => {
    const user = userEvent.setup();
    await openSequenceGrid(user);

    expect(screen.getByTestId("measurement-unavailable")).toHaveTextContent(
      /measurement is of one sequence/i,
    );
    expect(screen.queryByRole("button", { name: /^distance$/i })).not.toBeInTheDocument();
  });

  it("returns the measurement tools with the three-plane layout", async () => {
    const user = userEvent.setup();
    await openSequenceGrid(user);

    await user.click(screen.getByRole("button", { name: /3 planes/i }));

    expect(screen.getByRole("button", { name: /distance/i })).toBeInTheDocument();
    expect(screen.queryByTestId("measurement-unavailable")).not.toBeInTheDocument();
  });
});

describe("ViewerPage — a pane with no image", () => {
  it("states that a sequence was never uploaded, rather than showing black", async () => {
    const user = userEvent.setup();
    vi.mocked(fetchCase).mockResolvedValue({
      ...mockCase,
      modalities_present: ["flair", "t1", "t1ce"],
    });
    vi.mocked(loadNiftiFromUrl).mockResolvedValue(mockVolume);

    const grid = await openSequenceGrid(user);

    expect(getWithin(grid).getByTestId("axial-empty-pane")).toHaveTextContent(
      /T2 was not uploaded for this case/i,
    );
  });

  it("states that a sequence could not be loaded", async () => {
    const user = userEvent.setup();
    vi.mocked(fetchCase).mockResolvedValue(mockCase);
    vi.mocked(loadNiftiFromUrl).mockImplementation(async (_caseId, modality) => {
      if (modality === "t2") throw new Error("boom");
      return mockVolume;
    });

    const grid = await openSequenceGrid(user);

    expect(await getWithin(grid).findByTestId("axial-empty-pane")).toHaveTextContent(
      /T2 could not be loaded/i,
    );
  });

  it("names the unavailable sequence above the grid too", async () => {
    const user = userEvent.setup();
    vi.mocked(fetchCase).mockResolvedValue({
      ...mockCase,
      modalities_present: ["flair", "t1", "t1ce"],
    });
    vi.mocked(loadNiftiFromUrl).mockResolvedValue(mockVolume);

    await openSequenceGrid(user);

    expect(screen.getByTestId("layout-unavailable")).toHaveTextContent(
      /T2 is not available/i,
    );
  });
});

/**
 * Slice capture — target.md item 5.
 *
 * The primitive the PDF report and the tumour-board packet both need: the
 * canvas as a PNG, stored beside the view reference rather than in place of it.
 * These pin what makes that defensible rather than a second copy of imaging
 * data — the capture carries the pane's own sequence, window and overlay
 * state, it carries the provenance verdict that was on screen, and it is not
 * offered at all where either of those cannot be stated.
 */

const COMPLETED_JOB: JobStatusResponse = {
  job_id: "job-1",
  case_id: "test-case-123",
  job_type: "inference",
  status: "COMPLETED",
  progress: 100,
  inference_source: "pytorch",
  model_version: "unet3d-ep19-daebd45d19f8",
  result_id: "res-123",
  error_code: null,
  error_message: null,
  created_at: "2026-01-01T10:00:00Z",
  started_at: "2026-01-01T10:00:01Z",
  completed_at: "2026-01-01T10:00:05Z",
};

const VERIFIED_RESULT = {
  result_id: "res-123",
  job_id: "job-1",
  case_id: "test-case-123",
  status: "COMPLETED",
  inference_source: "pytorch",
  model_version: "unet3d-ep19-daebd45d19f8",
  segmentation: { available: true },
  measurements: null,
  evaluation: null,
  provenance: realProvenance("test-case-123", "job-1"),
  created_at: "2026-01-01T10:00:05Z",
} as unknown as ResultResponse;

/** A segmentation volume on the MRI's grid, so an overlay really is drawn. */
const segVolume: NiftiVolume = {
  ...mockVolume,
  data: Float32Array.from({ length: 8 * 8 * 8 }, (_, i) => (i % 7 === 0 ? 1 : 0)),
};

function stubCanvasExport() {
  const toBlob = vi.fn(function (
    this: HTMLCanvasElement,
    callback: (blob: Blob | null) => void,
  ) {
    callback(new Blob(["png-bytes"], { type: "image/png" }));
  });
  HTMLCanvasElement.prototype.toBlob = toBlob as unknown as HTMLCanvasElement["toBlob"];
  return toBlob;
}

async function openViewerWithResult() {
  renderViewer("test-case-123", "?job=job-1");
  await screen.findByText("AXIAL");
  // The capture button appears once the server has said what a capture is.
  await screen.findByTestId("axial-capture-button");
}

describe("ViewerPage — capturing a slice", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    sessionStorage.clear();
    stubCanvasExport();
    vi.mocked(fetchCase).mockResolvedValue(mockCase);
    vi.mocked(loadNiftiFromUrl).mockResolvedValue(valuedVolume);
    vi.mocked(loadResultSegmentation).mockResolvedValue(segVolume);
    vi.mocked(fetchJob).mockResolvedValue(COMPLETED_JOB);
    vi.mocked(fetchResult).mockResolvedValue(VERIFIED_RESULT);
    vi.mocked(fetchSliceCaptures).mockResolvedValue(captureList([]));
    vi.mocked(uploadSliceCapture).mockResolvedValue(capture());
  });

  it("stores the PNG with the view the pane was rendered at", async () => {
    const user = userEvent.setup();
    await openViewerWithResult();

    await user.click(screen.getByTestId("axial-capture-button"));

    expect(uploadSliceCapture).toHaveBeenCalledTimes(1);
    const [resultId, blob, view] = vi.mocked(uploadSliceCapture).mock.calls[0]!;
    expect(resultId).toBe("res-123");
    expect(blob.type).toBe("image/png");
    // The default sequence and window of this viewer, as drawn.
    expect(view.modality).toBe("flair");
    expect(view.plane).toBe("axial");
    expect(view.window_p_low).toBe(1);
    expect(view.window_p_high).toBe(99);
    expect(view.displayed_provenance_verdict).toBe("verified_real");
  });

  it("records the overlay that was actually drawn over the slice", async () => {
    const user = userEvent.setup();
    await openViewerWithResult();

    await user.click(screen.getByTestId("axial-capture-button"));

    const view = vi.mocked(uploadSliceCapture).mock.calls[0]![2];
    expect(view.overlay_visible).toBe(true);
    expect(view.overlay_opacity).toBeCloseTo(0.38);
    expect(view.view_mode).toBe("overlay");
    expect(view.regions_visible).toEqual([1, 2, 4]);
  });

  it("records no overlay when the reader had it hidden", async () => {
    const user = userEvent.setup();
    await openViewerWithResult();

    await user.click(screen.getByRole("switch", { name: /toggle segmentation overlay/i }));
    await user.click(screen.getByTestId("axial-capture-button"));

    const view = vi.mocked(uploadSliceCapture).mock.calls[0]![2];
    expect(view.overlay_visible).toBe(false);
    // An overlay that was not drawn has no settings to report.
    expect(view.overlay_opacity).toBeNull();
    expect(view.view_mode).toBeNull();
    expect(view.regions_visible).toEqual([]);
  });

  it("records the slice the pane was showing, not the one it started on", async () => {
    const user = userEvent.setup();
    await openViewerWithResult();

    // Eight slices, so the viewer opens on index 4; two steps down is 6.
    const axial = screen.getAllByTitle(/scroll to navigate slices/i)[0]!;
    fireEvent.wheel(axial, { deltaY: 60 });
    await user.click(screen.getByTestId("axial-capture-button"));

    expect(vi.mocked(uploadSliceCapture).mock.calls[0]![2].slice_index).toBe(6);
  });

  it("captures each grid pane at its own sequence and window", async () => {
    const user = userEvent.setup();
    await openViewerWithResult();
    await user.click(screen.getByRole("button", { name: /4 sequences/i }));

    // One capture button per pane, each belonging to a different sequence.
    const grid = screen.getByTestId("sequence-grid");
    const buttons = getWithin(grid).getAllByRole("button", { name: /capture this .* slice/i });
    expect(buttons.map((button) => button.getAttribute("aria-label"))).toEqual([
      "Capture this T1 slice as an image",
      "Capture this T1ce slice as an image",
      "Capture this T2 slice as an image",
      "Capture this FLAIR slice as an image",
    ]);

    await user.click(buttons[1]!);

    // The T1ce pane captures T1ce, whatever sequence the single-plane layout
    // was on.
    expect(vi.mocked(uploadSliceCapture).mock.calls[0]![2].modality).toBe("t1ce");
  });

  it("records a pane's own overlay toggle, not the global one", async () => {
    const user = userEvent.setup();
    await openViewerWithResult();
    await user.click(screen.getByRole("button", { name: /4 sequences/i }));

    // Turn the T1 pane's overlay off; the other three keep theirs.
    await user.click(screen.getByTestId("pane-overlay-t1"));
    const grid = screen.getByTestId("sequence-grid");
    const buttons = getWithin(grid).getAllByRole("button", { name: /capture this .* slice/i });
    await user.click(buttons[0]!);
    await user.click(buttons[1]!);

    const [t1View, t1ceView] = [
      vi.mocked(uploadSliceCapture).mock.calls[0]![2],
      vi.mocked(uploadSliceCapture).mock.calls[1]![2],
    ];
    expect(t1View.overlay_visible).toBe(false);
    expect(t1ceView.overlay_visible).toBe(true);
  });

  it("lists the stored capture with its view and verdict", async () => {
    const user = userEvent.setup();
    vi.mocked(fetchSliceCaptures)
      .mockResolvedValueOnce(captureList([]))
      .mockResolvedValue(captureList([capture()]));
    await openViewerWithResult();

    await user.click(screen.getByTestId("axial-capture-button"));

    const row = await screen.findByTestId("slice-capture-cap-1");
    expect(row).toHaveTextContent("FLAIR · axial slice 93 · 2–98%");
    expect(row).toHaveTextContent(/Verified model output/i);
  });

  it("shows the server's refusal rather than failing silently", async () => {
    const user = userEvent.setup();
    vi.mocked(uploadSliceCapture).mockRejectedValue(
      new Error(
        "The provenance verdict displayed when this image was captured is no " +
          "longer this result's verdict.",
      ),
    );
    await openViewerWithResult();

    await user.click(screen.getByTestId("axial-capture-button"));

    expect(await screen.findByTestId("capture-error")).toHaveTextContent(
      /no longer this result's verdict/i,
    );
  });

  it("does not offer a capture when no result is open", async () => {
    vi.mocked(fetchJob).mockResolvedValue(undefined as never);
    renderViewer();
    await screen.findByText("AXIAL");

    expect(screen.queryByTestId("axial-capture-button")).not.toBeInTheDocument();
    // And says why, rather than leaving an absent button to be interpreted.
    expect(screen.getByTestId("capture-unavailable")).toHaveTextContent(
      /attaches to an inference result/i,
    );
  });

  it("does not offer a capture before the server has stated what one is", async () => {
    // §7.4 ships with the feature: without the note there is no capture
    // button, so a reader is never invited to store a picture of imaging data
    // before being told what it is.
    vi.mocked(fetchSliceCaptures).mockRejectedValue(new Error("offline"));
    renderViewer("test-case-123", "?job=job-1");
    await screen.findByText("AXIAL");

    expect(await screen.findByTestId("capture-unavailable")).toHaveTextContent(
      /never stored without the statement that goes with it/i,
    );
    expect(screen.queryByTestId("axial-capture-button")).not.toBeInTheDocument();
  });

  it("states §7.4 beside the capture button, from the server's own words", async () => {
    await openViewerWithResult();

    expect(screen.getByTestId("capture-note")).toHaveTextContent(
      /a picture of the data at one display setting, not the data/i,
    );
    expect(screen.getByTestId("capture-note")).toHaveTextContent(
      /Measure on the volume in the viewer, never on this image/i,
    );
  });

  it("offers no capture on a pane with nothing drawn in it", async () => {
    const user = userEvent.setup();
    vi.mocked(fetchCase).mockResolvedValue({
      ...mockCase,
      modalities_present: ["flair", "t1", "t1ce"],
    });
    await openViewerWithResult();
    await user.click(screen.getByRole("button", { name: /4 sequences/i }));

    const grid = screen.getByTestId("sequence-grid");
    // T2 is not uploaded, so its pane is an explicit empty one — and an empty
    // pane has no picture to capture.
    expect(getWithin(grid).getByTestId("axial-empty-pane")).toBeInTheDocument();
    expect(
      getWithin(grid).queryByRole("button", { name: /capture this T2 slice/i }),
    ).not.toBeInTheDocument();
  });
});

const REFERENCE_DISCLAIMER =
  "This is a reference sequence, shown for viewing only. It is not part of the " +
  "four-modality input contract: no model received it, no measurement is derived " +
  "from it, and the input-similarity check does not cover it. Parametric maps such " +
  "as ADC and rCBV depend on acquisition and post-processing parameters that this " +
  "application does not read and cannot verify. Interpret it in your own reading " +
  "environment.";

function referenceView(patch: Partial<NonNullable<ReferenceVolumeView["volume"]>> = {}): ReferenceVolumeView {
  return {
    present: true,
    disclaimer: REFERENCE_DISCLAIMER,
    volume: {
      reference_id: "ref-adc",
      reference_type: "adc",
      reference_label: "ADC",
      original_filename: "adc-map.nii.gz",
      size_bytes: 128,
      content_sha256: "abc",
      shape: [8, 8, 8],
      spacing: [1, 1, 1],
      geometry_compatible: true,
      geometry_detail:
        "The reference volume header matches the study MRI on shape, spacing, and affine. This comparison is not a registration.",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
      ...patch,
    },
  };
}

describe("ViewerPage — reference sequence", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchCase).mockResolvedValue(mockCase);
    vi.mocked(loadNiftiFromUrl).mockResolvedValue(mockVolume);
    vi.mocked(loadReferenceNifti).mockResolvedValue(mockVolume);
    vi.mocked(fetchReferenceVolume).mockResolvedValue(referenceView());
  });

  it("keeps the four sequences until the reader chooses a reference pane", async () => {
    const user = userEvent.setup();
    renderViewer();
    await screen.findByText("AXIAL");
    await user.click(screen.getByRole("button", { name: /4 sequences/i }));

    const grid = screen.getByTestId("sequence-grid");
    const labels = Array.from(grid.querySelectorAll(".viewer-plane-label")).map(
      (node) => node.textContent,
    );
    expect(labels).toEqual(["T1", "T1ce", "T2", "FLAIR"]);
    expect(screen.queryByTestId("reference-disclaimer")).not.toBeInTheDocument();
    expect(loadReferenceNifti).not.toHaveBeenCalled();
    expect(screen.getByTestId("image-controls")).toHaveAttribute("data-modality", "flair");
  });

  it("shows the reference volume in a chosen slot and returns to the four sequences", async () => {
    const user = userEvent.setup();
    renderViewer();
    await screen.findByRole("button", { name: "Show in place of T2" });
    await user.click(screen.getByRole("button", { name: "Show in place of T2" }));

    const grid = screen.getByTestId("sequence-grid");
    const pane = getWithin(grid).getByTestId("reference-pane");
    expect(pane).toHaveAttribute("data-role", "reference");
    expect(pane).toHaveAttribute("data-reference-type", "adc");
    expect(pane).toHaveAttribute("data-editable", "false");
    expect(pane).toHaveAttribute("data-contour", "off");
    expect(pane).toHaveTextContent("Reference · ADC");
    expect(getWithin(grid).getByTestId("reference-pane-slot")).toHaveTextContent("In place of T2");
    expect(getWithin(grid).getByTestId("reference-disclaimer")).toHaveTextContent(
      REFERENCE_SEQUENCE_DISCLAIMER,
    );
    expect(REFERENCE_SEQUENCE_DISCLAIMER).toBe(REFERENCE_DISCLAIMER);
    const labels = Array.from(grid.querySelectorAll(".viewer-plane-label")).map(
      (node) => node.textContent,
    );
    expect(labels).toEqual(["T1", "T1ce", "Reference · ADC", "FLAIR"]);
    expect(getWithin(grid).queryByRole("button", { name: /capture this reference/i })).not.toBeInTheDocument();
    expect(screen.queryByTestId("measurement-controls")).not.toBeInTheDocument();
    expect(screen.getByTestId("measurement-unavailable")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "This map, 5–95%" }));
    expect(pane).toHaveAttribute("data-window", "5-95");
    const flair = getWithin(grid).getByText("FLAIR").closest(".viewer-plane-card");
    expect(flair).toHaveAttribute("data-window", "1-99");
    expect(screen.getByTestId("image-controls")).toHaveAttribute("data-modality", "flair");

    await user.click(screen.getByRole("button", { name: "Return to four sequences" }));
    const restored = Array.from(
      screen.getByTestId("sequence-grid").querySelectorAll(".viewer-plane-label"),
    ).map((node) => node.textContent);
    expect(restored).toEqual(["T1", "T1ce", "T2", "FLAIR"]);
    expect(screen.queryByTestId("reference-disclaimer")).not.toBeInTheDocument();
    expect(screen.queryByTestId("reference-pane")).not.toBeInTheDocument();
  });

  it("states incompatible geometry and does not load the volume into the grid", async () => {
    const user = userEvent.setup();
    vi.mocked(fetchReferenceVolume).mockResolvedValue(
      referenceView({
        geometry_compatible: false,
        geometry_detail:
          "Reference spacing does not match T1. It is withheld rather than resampled. This application does not register, resample, or interpolate reference volumes.",
      }),
    );
    renderViewer();
    await screen.findByRole("button", { name: "Show in place of T1" });
    await user.click(screen.getByRole("button", { name: "Show in place of T1" }));

    expect(loadReferenceNifti).not.toHaveBeenCalled();
    const pane = screen.getByTestId("reference-pane");
    expect(pane).toHaveTextContent(/withheld rather than resampled/i);
    expect(pane).toHaveTextContent("Reference · ADC");
    expect(screen.getByTestId("reference-disclaimer")).toHaveTextContent(REFERENCE_DISCLAIMER);
    expect(screen.queryByTestId("reference-window-presets")).not.toBeInTheDocument();
  });

  it("shows a retrieval error without replacing the four sequences", async () => {
    const user = userEvent.setup();
    vi.mocked(fetchReferenceVolume).mockRejectedValue(
      new ApiError("Reference volume not found for this study.", 404, "REFERENCE_VOLUME_NOT_FOUND"),
    );
    renderViewer();
    expect(await screen.findByTestId("reference-error")).toHaveTextContent(
      "Reference volume not found for this study.",
    );
    await user.click(screen.getByRole("button", { name: /4 sequences/i }));
    const labels = Array.from(
      screen.getByTestId("sequence-grid").querySelectorAll(".viewer-plane-label"),
    ).map((node) => node.textContent);
    expect(labels).toEqual(["T1", "T1ce", "T2", "FLAIR"]);
    expect(screen.queryByTestId("reference-disclaimer")).not.toBeInTheDocument();
  });
});
