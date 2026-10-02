/**
 * CasesPage tests.
 *
 * The listing itself is simple; the destructive path is not, so most of these
 * cover deletion: it must ask first, name what it is about to destroy, do
 * nothing on cancel, and surface a refusal from the backend rather than
 * pretending the case is gone.
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";

vi.mock("../lib/api", () => ({
  fetchCases: vi.fn(),
  deleteCase: vi.fn(),
  fetchSubjects: vi.fn(),
  updateCaseTimepoint: vi.fn(),
}));

import { CasesPage } from "./CasesPage";
import { deleteCase, fetchCases, fetchSubjects, updateCaseTimepoint } from "../lib/api";
import { ApiError, type CaseListResponse, type CaseSummary } from "../types/api";

function summary(overrides: Partial<CaseSummary> = {}): CaseSummary {
  return {
    case_id: "11111111-2222-3333-4444-555555555555",
    status: "READY",
    created_at: "2026-10-01T09:30:00Z",
    updated_at: "2026-10-01T09:35:00Z",
    subject_id: null,
    subject_label: null,
    study_date: null,
    timepoint_label: null,
    modalities_present: ["flair", "t1", "t1ce", "t2"],
    has_ground_truth: false,
    total_bytes: 12_582_912,
    job_count: 1,
    latest_job_id: "job-abc",
    latest_job_status: "COMPLETED",
    latest_job_progress: 100,
    latest_result_id: "result-xyz",
    error_code: null,
    ...overrides,
  };
}

function listing(rows: CaseSummary[], overrides: Partial<CaseListResponse> = {}): CaseListResponse {
  return { cases: rows, total: rows.length, limit: 25, offset: 0, ...overrides };
}

function renderPage() {
  return render(
    <MemoryRouter>
      <CasesPage />
    </MemoryRouter>,
  );
}

describe("CasesPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchSubjects).mockResolvedValue({ subjects: [], total: 0 });
  });

  it("lists the account's cases with their sequences and size", async () => {
    vi.mocked(fetchCases).mockResolvedValue(listing([summary()]));
    renderPage();

    const row = await screen.findByTestId(
      "case-row-11111111-2222-3333-4444-555555555555",
    );
    expect(within(row).getByText("11111111…")).toBeInTheDocument();
    expect(within(row).getByText("t1ce")).toBeInTheDocument();
    expect(within(row).getByText("12.0 MB")).toBeInTheDocument();
    expect(within(row).getByText("Completed")).toBeInTheDocument();
  });

  it("marks an uploaded ground truth as such rather than as a sequence", async () => {
    vi.mocked(fetchCases).mockResolvedValue(
      listing([summary({ modalities_present: ["flair", "seg", "t1", "t1ce", "t2"] })]),
    );
    renderPage();

    const row = await screen.findByTestId(
      "case-row-11111111-2222-3333-4444-555555555555",
    );
    expect(within(row).getByText("ground truth")).toBeInTheDocument();
    expect(within(row).queryByText("seg")).not.toBeInTheDocument();
  });

  it("says an analysis has not started when the case has no job", async () => {
    vi.mocked(fetchCases).mockResolvedValue(
      listing([
        summary({
          job_count: 0,
          latest_job_id: null,
          latest_job_status: null,
          latest_job_progress: null,
          latest_result_id: null,
        }),
      ]),
    );
    renderPage();

    expect(await screen.findByText("Not started")).toBeInTheDocument();
    // No job means no result to link to.
    expect(screen.queryByRole("link", { name: /result/i })).not.toBeInTheDocument();
  });

  it("shows progress while an analysis is still running", async () => {
    vi.mocked(fetchCases).mockResolvedValue(
      listing([summary({ latest_job_status: "RUNNING", latest_job_progress: 42 })]),
    );
    renderPage();

    expect(await screen.findByText(/RUNNING · 42%/)).toBeInTheDocument();
  });

  it("invites a first upload when the account has no cases", async () => {
    vi.mocked(fetchCases).mockResolvedValue(listing([]));
    renderPage();

    expect(await screen.findByText(/no cases yet/i)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /upload a case/i })).toBeInTheDocument();
  });

  it("reports a listing failure instead of showing an empty worklist", async () => {
    vi.mocked(fetchCases).mockRejectedValue(new ApiError("Backend is down.", 500, "SERVER_ERROR"));
    renderPage();

    expect(await screen.findByRole("alert")).toHaveTextContent("Backend is down.");
    // An error is not "no cases".
    expect(screen.queryByText(/no cases yet/i)).not.toBeInTheDocument();
  });

  it("asks before deleting and names what will be destroyed", async () => {
    vi.mocked(fetchCases).mockResolvedValue(listing([summary({ job_count: 3 })]));
    renderPage();

    await userEvent.click(await screen.findByRole("button", { name: /delete case/i }));

    const dialog = screen.getByTestId("delete-case-dialog");
    expect(within(dialog).getByText(/its 3 analyses/)).toBeInTheDocument();
    expect(within(dialog).getByText(/cannot be undone/i)).toBeInTheDocument();
    expect(within(dialog).getByText("11111111-2222-3333-4444-555555555555")).toBeInTheDocument();
    // Nothing is deleted by opening the dialog.
    expect(deleteCase).not.toHaveBeenCalled();
  });

  it("singularises a single analysis", async () => {
    vi.mocked(fetchCases).mockResolvedValue(listing([summary({ job_count: 1 })]));
    renderPage();

    await userEvent.click(await screen.findByRole("button", { name: /delete case/i }));

    expect(screen.getByText(/its 1 analysis\b/)).toBeInTheDocument();
  });

  it("deletes nothing when the dialog is cancelled", async () => {
    vi.mocked(fetchCases).mockResolvedValue(listing([summary()]));
    renderPage();

    await userEvent.click(await screen.findByRole("button", { name: /delete case/i }));
    await userEvent.click(screen.getByRole("button", { name: /^cancel$/i }));

    expect(deleteCase).not.toHaveBeenCalled();
    expect(screen.queryByTestId("delete-case-dialog")).not.toBeInTheDocument();
  });

  it("deletes on confirmation and reloads the listing", async () => {
    vi.mocked(fetchCases)
      .mockResolvedValueOnce(listing([summary()]))
      .mockResolvedValueOnce(listing([]));
    vi.mocked(deleteCase).mockResolvedValue(undefined);
    renderPage();

    await userEvent.click(await screen.findByRole("button", { name: /delete case/i }));
    await userEvent.click(screen.getByRole("button", { name: /delete permanently/i }));

    await waitFor(() =>
      expect(deleteCase).toHaveBeenCalledWith("11111111-2222-3333-4444-555555555555"),
    );
    expect(await screen.findByText(/no cases yet/i)).toBeInTheDocument();
  });

  it("surfaces a refusal and keeps the case listed", async () => {
    vi.mocked(fetchCases).mockResolvedValue(listing([summary()]));
    vi.mocked(deleteCase).mockRejectedValue(
      new ApiError(
        "This case has an analysis in progress. Wait for it to finish, then delete the case.",
        409,
        "CASE_HAS_ACTIVE_JOB",
      ),
    );
    renderPage();

    await userEvent.click(await screen.findByRole("button", { name: /delete case/i }));
    await userEvent.click(screen.getByRole("button", { name: /delete permanently/i }));

    expect(await screen.findByText(/analysis in progress/i)).toBeInTheDocument();
    // The row must still be there: the delete did not happen.
    expect(
      screen.getByTestId("case-row-11111111-2222-3333-4444-555555555555"),
    ).toBeInTheDocument();
  });

  it("pages only when there is more than one page", async () => {
    vi.mocked(fetchCases).mockResolvedValue(listing([summary()], { total: 1 }));
    renderPage();

    await screen.findByTestId("case-row-11111111-2222-3333-4444-555555555555");
    expect(screen.queryByRole("navigation", { name: /pagination/i })).not.toBeInTheDocument();
  });

  it("requests the next page when paging forward", async () => {
    vi.mocked(fetchCases).mockResolvedValue(listing([summary()], { total: 60 }));
    renderPage();

    await userEvent.click(await screen.findByRole("button", { name: /next/i }));

    await waitFor(() => expect(fetchCases).toHaveBeenLastCalledWith(25, 25));
    expect(screen.getByText(/page 2 of 3/i)).toBeInTheDocument();
  });
});
