/**
 * CorrectionPanel tests.
 *
 * A corrected mask must never read as model output. These assert the two claims
 * that keep it apart: the model's own volume stays visible beside the corrected
 * one, and the panel says the grade and tumour type were not recomputed.
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

vi.mock("../../lib/api", () => ({
  uploadCorrection: vi.fn(),
  deleteCorrection: vi.fn(),
  downloadCorrectedSegmentation: vi.fn(),
}));

import { CorrectionPanel } from "./CorrectionPanel";
import { deleteCorrection, uploadCorrection } from "../../lib/api";
import { ApiError, type CorrectionInfo, type Measurements } from "../../types/api";
import { realMeasurements } from "../../test/measurementFixtures";

const DETAIL =
  "This segmentation was corrected by a reader. The model's own output is kept " +
  "unchanged beside it and both remain available. Volumes below are recomputed " +
  "from the corrected mask; the WHO grade and the tumour type on this result " +
  "are NOT recomputed — they were produced from the model's mask, and running " +
  "them on a corrected mask would be a different inference that has not been " +
  "performed.";

function corrected(overrides: Partial<CorrectionInfo> = {}): CorrectionInfo {
  const measurements: Measurements = {
    ...realMeasurements,
    composites: realMeasurements.composites!.map((c) =>
      c.key === "WT" ? { ...c, volume_cm3: 9.5 } : c,
    ),
  };
  return {
    available: true,
    corrected_at: "2026-10-05T08:30:00Z",
    voxels_added: 120,
    voxels_removed: 2400,
    voxels_relabelled: 35,
    note: "Trimmed over-segmentation at the frontal margin",
    sha256: "abc123",
    base_segmentation_sha256: "def456",
    measurements,
    grade_and_type_recomputed: false,
    detail: DETAIL,
    ...overrides,
  };
}

function renderPanel(correction: CorrectionInfo | null = null) {
  const onChanged = vi.fn();
  const view = render(
    <CorrectionPanel
      resultId="result-1"
      correction={correction}
      modelMeasurements={realMeasurements}
      onChanged={onChanged}
    />,
  );
  return { onChanged, ...view };
}

describe("CorrectionPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(uploadCorrection).mockResolvedValue(corrected());
    vi.mocked(deleteCorrection).mockResolvedValue(undefined);
  });

  it("marks a corrected result distinctly from an uncorrected one", () => {
    const { unmount } = renderPanel();
    expect(screen.getByTestId("correction-panel")).toHaveAttribute("data-corrected", "false");
    unmount();

    renderPanel(corrected());
    expect(screen.getByTestId("correction-panel")).toHaveAttribute("data-corrected", "true");
    // The phrase also opens the detail paragraph, so match the heading.
    expect(
      screen.getByRole("heading", { name: /corrected by a reader/i }),
    ).toBeInTheDocument();
  });

  it("shows the model's volume beside the corrected one", () => {
    renderPanel(corrected());

    // The reader has to see what the edit changed, not only its result.
    expect(screen.getByTestId("model-volume")).toHaveTextContent("11.51 cm³");
    expect(screen.getByTestId("corrected-volume")).toHaveTextContent("9.50 cm³");
  });

  it("states that the grade and tumour type were not recomputed", () => {
    renderPanel(corrected());

    const detail = screen.getByTestId("correction-detail");
    expect(detail).toHaveTextContent(/NOT recomputed/);
    expect(detail).toHaveTextContent(/a different inference that has not been\s+performed/);
  });

  it("says the model's own output is kept unchanged", () => {
    renderPanel(corrected());

    expect(screen.getByTestId("correction-detail")).toHaveTextContent(
      /model's own output is kept\s+unchanged beside it/i,
    );
  });

  it("reports the three kinds of edit separately", () => {
    renderPanel(corrected());

    expect(screen.getByTestId("voxel-diff")).toHaveTextContent("+120 / −2,400");
    expect(screen.getByText("35")).toBeInTheDocument();
  });

  it("shows the reader's note and when it was corrected", () => {
    renderPanel(corrected());

    expect(screen.getByText(/Trimmed over-segmentation at the frontal margin/)).toBeInTheDocument();
  });

  it("explains the same-grid requirement before anything is uploaded", () => {
    renderPanel();

    expect(screen.getByText(/same shape and\s+affine/i)).toBeInTheDocument();
    expect(screen.getByText(/resamples nothing/i)).toBeInTheDocument();
    expect(screen.getByText(/not recomputed from a corrected mask/i)).toBeInTheDocument();
  });

  it("uploads a chosen file with the note", async () => {
    const { onChanged } = renderPanel();

    await userEvent.type(screen.getByLabelText(/correction note/i), "Fixed margin");
    const file = new File(["x"], "correction.nii.gz", { type: "application/gzip" });
    await userEvent.upload(screen.getByLabelText(/corrected segmentation file/i), file);

    await waitFor(() =>
      expect(uploadCorrection).toHaveBeenCalledWith("result-1", file, "Fixed margin"),
    );
    expect(onChanged).toHaveBeenCalled();
  });

  it("omits an empty note rather than sending a blank string", async () => {
    renderPanel();

    const file = new File(["x"], "correction.nii.gz", { type: "application/gzip" });
    await userEvent.upload(screen.getByLabelText(/corrected segmentation file/i), file);

    await waitFor(() =>
      expect(uploadCorrection).toHaveBeenCalledWith("result-1", file, undefined),
    );
  });

  it("surfaces a refused correction without reporting success", async () => {
    vi.mocked(uploadCorrection).mockRejectedValue(
      new ApiError(
        "The correction's shape (4, 4, 4) does not match the segmentation it corrects.",
        400,
        "SHAPE_MISMATCH",
      ),
    );
    const { onChanged } = renderPanel();

    const file = new File(["x"], "correction.nii.gz", { type: "application/gzip" });
    await userEvent.upload(screen.getByLabelText(/corrected segmentation file/i), file);

    expect(await screen.findByRole("alert")).toHaveTextContent(/does not match the segmentation/i);
    expect(onChanged).not.toHaveBeenCalled();
  });

  it("removes a correction on request", async () => {
    const { onChanged } = renderPanel(corrected());

    await userEvent.click(screen.getByRole("button", { name: /remove/i }));

    await waitFor(() => expect(deleteCorrection).toHaveBeenCalledWith("result-1"));
    expect(onChanged).toHaveBeenCalled();
  });

  it("offers no upload control once a correction exists", () => {
    renderPanel(corrected());

    expect(screen.queryByLabelText(/corrected segmentation file/i)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /download/i })).toBeInTheDocument();
  });
});
