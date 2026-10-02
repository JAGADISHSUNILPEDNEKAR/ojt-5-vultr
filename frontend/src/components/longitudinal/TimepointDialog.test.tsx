/**
 * TimepointDialog tests.
 *
 * The subtle requirement is clearing: an absent `subject_id` means "unchanged"
 * to the backend, so removing a case from its subject has to send `detach`
 * explicitly. Getting that wrong would silently leave the case attached.
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

vi.mock("../../lib/api", () => ({
  updateCaseTimepoint: vi.fn(),
}));

import { TimepointDialog } from "./TimepointDialog";
import { updateCaseTimepoint } from "../../lib/api";
import { ApiError, type CaseSummary, type SubjectResponse } from "../../types/api";

function row(overrides: Partial<CaseSummary> = {}): CaseSummary {
  return {
    case_id: "case-1",
    status: "READY",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    subject_id: null,
    subject_label: null,
    study_date: null,
    timepoint_label: null,
    modalities_present: ["flair", "t1", "t1ce", "t2"],
    has_ground_truth: false,
    total_bytes: 1024,
    job_count: 0,
    latest_job_id: null,
    latest_job_status: null,
    latest_job_progress: null,
    latest_result_id: null,
    error_code: null,
    ...overrides,
  };
}

const SUBJECTS: SubjectResponse[] = [
  {
    subject_id: "subject-1",
    label: "SUBJ-001",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    case_count: 1,
    dated_case_count: 1,
  },
];

function renderDialog(overrides: Partial<CaseSummary> = {}, subjects = SUBJECTS) {
  const onSaved = vi.fn();
  const onCancel = vi.fn();
  render(
    <TimepointDialog
      row={row(overrides)}
      subjects={subjects}
      onSaved={onSaved}
      onCancel={onCancel}
    />,
  );
  return { onSaved, onCancel };
}

describe("TimepointDialog", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(updateCaseTimepoint).mockResolvedValue({} as never);
  });

  it("explains that the date is what makes a comparison possible", () => {
    renderDialog();

    expect(screen.getByText(/required before this study can be compared/i)).toBeInTheDocument();
    expect(screen.getByText(/upload order, which is not time order/i)).toBeInTheDocument();
  });

  it("saves a subject, date and label together", async () => {
    const { onSaved } = renderDialog();

    await userEvent.selectOptions(screen.getByLabelText("Subject"), "subject-1");
    await userEvent.type(screen.getByLabelText(/acquisition date/i), "2026-03-14");
    await userEvent.type(screen.getByLabelText(/timepoint label/i), "baseline");
    await userEvent.click(screen.getByRole("button", { name: /^save$/i }));

    await waitFor(() =>
      expect(updateCaseTimepoint).toHaveBeenCalledWith("case-1", {
        subject_id: "subject-1",
        study_date: "2026-03-14",
        timepoint_label: "baseline",
      }),
    );
    expect(onSaved).toHaveBeenCalled();
  });

  it("sends detach explicitly when an assigned subject is cleared", async () => {
    renderDialog({ subject_id: "subject-1", subject_label: "SUBJ-001", study_date: "2026-03-14" });

    await userEvent.selectOptions(screen.getByLabelText("Subject"), "");
    await userEvent.click(screen.getByRole("button", { name: /^save$/i }));

    // An absent subject_id means "unchanged" to the backend, so clearing has to
    // be said out loud or the case stays attached.
    await waitFor(() =>
      expect(updateCaseTimepoint).toHaveBeenCalledWith("case-1", {
        detach: true,
        study_date: "2026-03-14",
      }),
    );
  });

  it("does not send detach when the case had no subject to begin with", async () => {
    renderDialog();

    await userEvent.type(screen.getByLabelText(/acquisition date/i), "2026-04-01");
    await userEvent.click(screen.getByRole("button", { name: /^save$/i }));

    await waitFor(() =>
      expect(updateCaseTimepoint).toHaveBeenCalledWith("case-1", {
        study_date: "2026-04-01",
      }),
    );
  });

  it("pre-fills the case's existing placement", () => {
    renderDialog({
      subject_id: "subject-1",
      subject_label: "SUBJ-001",
      study_date: "2026-05-05",
      timepoint_label: "3 month",
    });

    expect(screen.getByLabelText("Subject")).toHaveValue("subject-1");
    expect(screen.getByLabelText(/acquisition date/i)).toHaveValue("2026-05-05");
    expect(screen.getByLabelText(/timepoint label/i)).toHaveValue("3 month");
  });

  it("points to the subjects page when there are no subjects yet", () => {
    renderDialog({}, []);

    expect(screen.getByText(/create one on the Subjects page first/i)).toBeInTheDocument();
  });

  it("surfaces a save failure and does not report success", async () => {
    vi.mocked(updateCaseTimepoint).mockRejectedValue(
      new ApiError("No subject exists for the given identifier.", 404, "SUBJECT_NOT_FOUND"),
    );
    const { onSaved } = renderDialog();

    await userEvent.click(screen.getByRole("button", { name: /^save$/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/no subject exists/i);
    expect(onSaved).not.toHaveBeenCalled();
  });
});
