/**
 * ComparePage tests.
 *
 * In two linked panes, "not co-registered" stops being a footnote about a number
 * and becomes a statement about what the reader is looking at. These assert that
 * the caveat is present above the images, that the linking control says what it
 * links, and that index linking is never offered across mismatched grids.
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";

vi.mock("../lib/api", () => ({
  fetchSubjectTimeline: vi.fn(),
}));
vi.mock("../lib/nifti", () => ({
  loadNiftiFromUrl: vi.fn(),
  loadResultSegmentation: vi.fn(),
}));
// The canvas work inside PlaneView is not what this page is responsible for.
vi.mock("../components/viewer/PlaneView", () => ({
  PlaneView: ({
    plane,
    sliceIndex,
    totalSlices,
    onSliceChange,
  }: {
    plane: string;
    sliceIndex: number;
    totalSlices: number;
    onSliceChange?: (plane: string, index: number) => void;
  }) => (
    <div data-testid={`plane-${plane}`} data-slice={sliceIndex} data-total={totalSlices}>
      <button type="button" onClick={() => onSliceChange?.(plane, 100)}>
        step {plane}
      </button>
    </div>
  ),
}));

import { ComparePage } from "./ComparePage";
import { fetchSubjectTimeline } from "../lib/api";
import { loadNiftiFromUrl, loadResultSegmentation } from "../lib/nifti";
import { entry, subject } from "../test/timelineFixtures";
import type { NiftiVolume } from "../types/viewer";

function volume(
  shape: [number, number, number] = [240, 240, 155],
  spacing: [number, number, number] = [1, 1, 1],
): NiftiVolume {
  return {
    data: new Float32Array(1),
    shape,
    // Radiological RAS-style affine so the layout resolves axial to axis 2.
    affine: new Float64Array([-1, 0, 0, 120, 0, -1, 0, 120, 0, 0, 1, -77, 0, 0, 0, 1]),
    spacing,
  };
}

function renderCompare(search = "?prior=case-baseline&current=case-followup") {
  return render(
    <MemoryRouter initialEntries={[`/app/subjects/subject-1/compare${search}`]}>
      <Routes>
        <Route path="/app/subjects/:subjectId/compare" element={<ComparePage />} />
      </Routes>
    </MemoryRouter>,
  );
}

const TIMELINE = () => ({
  subject: subject(),
  entries: [
    entry({ case_id: "case-baseline", study_date: "2026-01-10", result_id: "result-1" }),
    entry({
      case_id: "case-followup",
      study_date: "2026-02-09",
      timepoint_label: "1 month",
      result_id: "result-2",
      volumes: { whole_tumor_cm3: 26, tumor_core_cm3: 11, enhancing_cm3: 5 },
    }),
  ],
  fully_dated: true,
  registration_note: "note",
  response_assessment_note: "note",
});

describe("ComparePage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchSubjectTimeline).mockResolvedValue(TIMELINE() as never);
    vi.mocked(loadNiftiFromUrl).mockResolvedValue(volume());
    vi.mocked(loadResultSegmentation).mockResolvedValue(volume());
  });

  it("puts the not-co-registered caveat above the images", async () => {
    renderCompare();

    const banner = await screen.findByTestId("registration-banner");
    expect(banner).toHaveTextContent(/these studies are not co-registered/i);

    const panes = await screen.findAllByTestId("plane-axial");
    expect(
      banner.compareDocumentPosition(panes[0]!) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it("says linking is by slice index when the grids match", async () => {
    renderCompare();

    expect(await screen.findByTestId("link-note")).toHaveTextContent(
      /linked by slice index on an identical grid/i,
    );
    expect(screen.getByTestId("link-toggle")).toHaveTextContent(/linked by slice index/i);
    expect(screen.queryByTestId("geometry-issues")).not.toBeInTheDocument();
  });

  it("never offers index linking across mismatched grids", async () => {
    vi.mocked(loadNiftiFromUrl)
      .mockResolvedValueOnce(volume([240, 240, 155]))
      .mockResolvedValueOnce(volume([256, 256, 60]));
    renderCompare();

    // Slice 77 of 155 and slice 77 of 60 are nowhere near each other.
    expect(await screen.findByTestId("link-note")).toHaveTextContent(/relative depth/i);
    expect(screen.getByTestId("link-toggle")).toHaveTextContent(/linked by relative depth/i);
    expect(screen.getByTestId("geometry-issues")).toHaveTextContent(/different dimensions/i);
  });

  it("renders both studies with their dates and volumes", async () => {
    renderCompare();

    const current = within(await screen.findByTestId("compare-side-current"));
    expect(current.getByText(/Current · 1 month/)).toBeInTheDocument();
    expect(current.getByText(/Feb 9, 2026 · whole tumour 26\.00 cm³/)).toBeInTheDocument();

    const prior = within(screen.getByTestId("compare-side-prior"));
    expect(prior.getByText(/Jan 10, 2026/)).toBeInTheDocument();
  });

  it("moves both panes together while linking is on", async () => {
    renderCompare();

    const panes = await screen.findAllByTestId("plane-axial");
    expect(panes[0]).toHaveAttribute("data-slice", "77");

    await userEvent.click(screen.getAllByRole("button", { name: /step axial/i })[1]!);

    await waitFor(() => {
      const updated = screen.getAllByTestId("plane-axial");
      // Identical grids, so the same index on both.
      expect(updated[0]).toHaveAttribute("data-slice", "100");
      expect(updated[1]).toHaveAttribute("data-slice", "100");
    });
  });

  it("moves only the scrolled pane once linking is switched off", async () => {
    renderCompare();

    await screen.findByTestId("link-toggle");
    await userEvent.click(screen.getByTestId("link-toggle"));
    await userEvent.click(screen.getAllByRole("button", { name: /step axial/i })[1]!);

    await waitFor(() => {
      const updated = screen.getAllByTestId("plane-axial");
      expect(updated[1]).toHaveAttribute("data-slice", "100");
      expect(updated[0]).toHaveAttribute("data-slice", "77");
    });
  });

  it("scales the linked index when the grids differ", async () => {
    vi.mocked(loadNiftiFromUrl)
      .mockResolvedValueOnce(volume([240, 240, 61]))
      .mockResolvedValueOnce(volume([240, 240, 155]));
    renderCompare();

    await screen.findByTestId("link-note");
    await userEvent.click(screen.getAllByRole("button", { name: /step axial/i })[1]!);

    await waitFor(() => {
      const updated = screen.getAllByTestId("plane-axial");
      expect(updated[1]).toHaveAttribute("data-slice", "100");
      // 100 of 155 is about 39 of 61.
      expect(updated[0]).toHaveAttribute("data-slice", "39");
    });
  });

  it("switches the sequence on both sides at once", async () => {
    renderCompare();

    await screen.findByTestId("link-toggle");
    await userEvent.click(screen.getByRole("button", { name: "FLAIR" }));

    await waitFor(() =>
      expect(vi.mocked(loadNiftiFromUrl).mock.calls.map((call) => call[1])).toContain("flair"),
    );
  });

  it("changes the plane on both sides at once", async () => {
    renderCompare();

    await screen.findByTestId("link-toggle");
    await userEvent.click(screen.getByRole("button", { name: /coronal/i }));

    expect(await screen.findAllByTestId("plane-coronal")).toHaveLength(2);
  });

  it("shows a study without a segmentation rather than failing", async () => {
    vi.mocked(loadResultSegmentation).mockRejectedValue(new Error("no segmentation"));
    renderCompare();

    // A missing segmentation is not an error for a comparison of the MRI.
    expect(await screen.findAllByTestId("plane-axial")).toHaveLength(2);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("reports a volume that could not be loaded on its own side", async () => {
    vi.mocked(loadNiftiFromUrl)
      .mockResolvedValueOnce(volume())
      .mockRejectedValueOnce(new Error("gone"));
    renderCompare();

    const current = within(await screen.findByTestId("compare-side-current"));
    expect(current.getByRole("alert")).toHaveTextContent(/could not load the T1CE volume/i);
    // The other side still renders.
    expect(within(screen.getByTestId("compare-side-prior")).getByTestId("plane-axial"))
      .toBeInTheDocument();
  });

  it("refuses a study that does not belong to the subject", async () => {
    renderCompare("?prior=case-baseline&current=case-elsewhere");

    expect(await screen.findByRole("alert")).toHaveTextContent(
      /does not belong to this subject/i,
    );
  });

  it("asks for a selection when no studies are given", async () => {
    renderCompare("");

    expect(await screen.findByText(/no studies selected/i)).toBeInTheDocument();
  });

  it("flags a study the similarity check found less similar", async () => {
    const timeline = TIMELINE();
    timeline.entries[1]!.input_similarity_status = "below_reference";
    vi.mocked(fetchSubjectTimeline).mockResolvedValue(timeline as never);
    renderCompare();

    expect(await screen.findByTestId("similarity-current")).toHaveTextContent(
      /less similar to reference data/i,
    );
    expect(screen.queryByTestId("similarity-prior")).not.toBeInTheDocument();
  });

  it("states that no resampling or registration is applied", async () => {
    renderCompare();

    expect(
      await screen.findByText(/no resampling, reorientation or\s+registration is applied/i),
    ).toBeInTheDocument();
  });
});
