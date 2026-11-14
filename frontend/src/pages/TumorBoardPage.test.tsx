/**
 * Tumor board packet page.
 *
 * The preview tells the reader what is present and what is missing before a
 * PDF is requested. De-identification is described as on, and the page does
 * not offer a way to turn it off.
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";

vi.mock("../lib/api", () => ({
  fetchTumorBoardPreview: vi.fn(),
  requestTumorBoardPacket: vi.fn(),
}));

import { TumorBoardPage } from "./TumorBoardPage";
import { fetchTumorBoardPreview, requestTumorBoardPacket } from "../lib/api";
import { ApiError, type TumorBoardPreview } from "../types/api";

const CASE_ID = "case-1";

function preview(overrides: Partial<TumorBoardPreview> = {}): TumorBoardPreview {
  return {
    case_id: CASE_ID,
    subject_id: "subject-1",
    deidentification: {
      profile_id: "packet-v1",
      version: "1",
      enabled: true,
      can_disable: false,
      statement:
        "De-identification profile packet-v1 version 1 is applied to this packet and cannot be turned off. This is de-identification, not anonymisation.",
      omissions: ["Subject label omitted."],
      residual_limitations: ["Dates are a residual identifier."],
    },
    sections: [
      {
        id: "cover",
        title: "Cover and case identification",
        status: "included",
        detail: "De-identification profile packet-v1 version 1.",
      },
      {
        id: "imaging",
        title: "MRI imaging overview",
        status: "included",
        detail: "1 stored capture(s).",
      },
      {
        id: "volumes",
        title: "Longitudinal tumor volume table",
        status: "partial",
        detail: "1 of 2 timepoints have stored measurements.",
      },
      {
        id: "treatment",
        title: "Treatment chronology",
        status: "unavailable",
        detail: "No treatment chronology has been recorded.",
      },
    ],
    captures: [
      {
        capture_id: "capture-1",
        result_id: "result-1",
        case_id: CASE_ID,
        modality: "t1ce",
        plane: "axial",
        slice_index: 4,
        provenance_verdict: "synthetic",
      },
    ],
    disclaimer: "Prepared for discussion from a research prototype.",
    capture_omission: null,
    ...overrides,
  };
}

function renderPage() {
  return render(
    <MemoryRouter initialEntries={[`/app/cases/${CASE_ID}/tumor-board`]}>
      <Routes>
        <Route path="/app/cases/:caseId/tumor-board" element={<TumorBoardPage />} />
      </Routes>
    </MemoryRouter>,
  );
}

describe("TumorBoardPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("shows the section preview, missing information, and the de-identification notice", async () => {
    vi.mocked(fetchTumorBoardPreview).mockResolvedValue(preview());
    renderPage();

    expect(await screen.findByRole("heading", { name: "Tumor board packet" })).toBeInTheDocument();
    expect(screen.getByTestId("deidentification-notice")).toHaveTextContent(/cannot be turned off/i);
    expect(screen.getByTestId("deidentification-notice")).toHaveTextContent(/not anonymisation/i);
    expect(screen.getByTestId("section-volumes")).toHaveTextContent("Partial");
    expect(screen.getByTestId("section-volumes")).toHaveTextContent(/1 of 2 timepoints/i);
    expect(screen.getByTestId("section-treatment")).toHaveTextContent("Unavailable");
    expect(screen.getByTestId("section-treatment")).toHaveTextContent(
      /no treatment chronology has been recorded/i,
    );
    expect(screen.getByTestId("generate-tumor-board-packet")).toBeEnabled();
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
    expect(screen.queryByRole("switch")).not.toBeInTheDocument();
    expect(screen.getByTestId("ingest-deidentification-notice")).toHaveTextContent(
      "No ingest profile recorded",
    );
    expect(screen.getByTestId("ingest-deidentification-notice")).not.toHaveTextContent(
      "removed the identifiers listed in",
    );
  });

  it("shows the applied ingest profile and the §7.13 disclaimer", async () => {
    const disclaimer =
      "De-identification profile ingest-nifti-v1 version 1 removed the identifiers listed in /app/deidentification/ingest-nifti-v1. This is de-identification, not anonymisation: residual identifiability from image content — facial structure in particular — and from dates and rare findings is not eliminated. Do not treat the output as anonymous data.";
    vi.mocked(fetchTumorBoardPreview).mockResolvedValue(
      preview({
        ingest_deidentification: {
          recorded: true,
          profile_id: "ingest-nifti-v1",
          profile_version: "1",
          status: "applied",
          applied_at: "2026-11-13T12:00:00+00:00",
          passed: true,
          categories_removed: ["descrip", "aux_file"],
          categories_retained: ["voxel_data"],
          unsupported_fields: [],
          files: [],
          disclaimer,
          statement: "De-identification applied.",
          packet_note:
            "Ingest de-identification and packet presentation are separate.",
          residual_limitations: [],
        },
      }),
    );
    renderPage();
    const notice = await screen.findByTestId("ingest-deidentification-notice");
    expect(notice).toHaveTextContent("De-identification applied");
    expect(notice).toHaveTextContent("Profile: ingest-nifti-v1");
    expect(notice).toHaveTextContent("Profile version: 1");
    expect(notice).toHaveTextContent(disclaimer);
    expect(screen.getByRole("link", { name: "/app/deidentification/ingest-nifti-v1" })).toHaveAttribute(
      "href",
      "/app/deidentification/ingest-nifti-v1",
    );
  });

  it("generates the packet once and offers the download", async () => {
    vi.mocked(fetchTumorBoardPreview).mockResolvedValue(preview());
    let resolvePdf: (value: { blob: Blob; filename: string }) => void = () => {};
    vi.mocked(requestTumorBoardPacket).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolvePdf = resolve;
        }),
    );
    URL.createObjectURL = vi.fn(() => "blob:tumor-board");
    URL.revokeObjectURL = vi.fn();
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});

    renderPage();
    await screen.findByTestId("generate-tumor-board-packet");
    await userEvent.click(screen.getByTestId("generate-tumor-board-packet"));

    expect(screen.getByTestId("tumor-board-generating")).toBeInTheDocument();
    expect(screen.getByTestId("generate-tumor-board-packet")).toBeDisabled();
    await userEvent.click(screen.getByTestId("generate-tumor-board-packet"));
    expect(requestTumorBoardPacket).toHaveBeenCalledTimes(1);
    expect(requestTumorBoardPacket).toHaveBeenCalledWith(CASE_ID, ["capture-1"]);

    resolvePdf({
      blob: new Blob(["%PDF-1.4"], { type: "application/pdf" }),
      filename: "tumor_board_case-1.pdf",
    });

    expect(await screen.findByTestId("tumor-board-download")).toHaveAttribute(
      "href",
      "blob:tumor-board",
    );
    expect(click).toHaveBeenCalled();
    click.mockRestore();
  });

  it("shows an API failure and lets the reader try again", async () => {
    vi.mocked(fetchTumorBoardPreview).mockResolvedValue(preview());
    vi.mocked(requestTumorBoardPacket).mockRejectedValue(
      new ApiError("The tumor board packet could not be assembled.", 500, "PACKET_PDF_FAILED"),
    );
    renderPage();
    await screen.findByTestId("generate-tumor-board-packet");
    await userEvent.click(screen.getByTestId("generate-tumor-board-packet"));

    expect(await screen.findByRole("alert")).toHaveTextContent(/could not be assembled/i);
    await waitFor(() => expect(screen.getByTestId("generate-tumor-board-packet")).toBeEnabled());
  });

  it("shows a preview error without a generate action", async () => {
    vi.mocked(fetchTumorBoardPreview).mockRejectedValue(
      new ApiError("No case exists for the given identifier.", 404, "CASE_NOT_FOUND"),
    );
    renderPage();
    expect(await screen.findByRole("alert")).toHaveTextContent(/no case exists/i);
    expect(screen.queryByTestId("generate-tumor-board-packet")).not.toBeInTheDocument();
  });
});
