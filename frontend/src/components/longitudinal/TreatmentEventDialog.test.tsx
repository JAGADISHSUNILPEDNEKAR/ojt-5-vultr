/**
 * TreatmentEventDialog tests.
 *
 * The radiotherapy branch is the one with consequences: its end date is the only
 * field in this form that changes what a response assessment may assert, so the
 * note explaining that must appear for radiotherapy and not for anything else.
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

vi.mock("../../lib/api", () => ({
  addTreatmentEvent: vi.fn(),
  updateTreatmentEvent: vi.fn(),
}));

import { TreatmentEventDialog } from "./TreatmentEventDialog";
import { addTreatmentEvent, updateTreatmentEvent } from "../../lib/api";
import { ApiError, type TreatmentEventResponse } from "../../types/api";

function existing(overrides: Partial<TreatmentEventResponse> = {}): TreatmentEventResponse {
  return {
    event_id: "event-1",
    subject_id: "subject-1",
    event_type: "surgery",
    start_date: "2026-01-05",
    end_date: null,
    label: "Gross total resection",
    created_at: "2026-01-05T00:00:00Z",
    updated_at: "2026-01-05T00:00:00Z",
    ...overrides,
  };
}

function renderDialog(event: TreatmentEventResponse | null = null) {
  const onSaved = vi.fn();
  const onCancel = vi.fn();
  render(
    <TreatmentEventDialog
      subjectId="subject-1"
      event={event}
      onSaved={onSaved}
      onCancel={onCancel}
    />,
  );
  return { onSaved, onCancel };
}

describe("TreatmentEventDialog", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(addTreatmentEvent).mockResolvedValue({} as never);
    vi.mocked(updateTreatmentEvent).mockResolvedValue({} as never);
  });

  it("explains what a radiotherapy end date changes", () => {
    renderDialog();

    // Radiotherapy is the default type, so the note is visible immediately.
    expect(screen.getByTestId("radiotherapy-window-note")).toHaveTextContent(
      /will not call progression from\s+imaging alone/i,
    );
    expect(screen.getByTestId("radiotherapy-window-note")).toHaveTextContent(
      /several courses are supported/i,
    );
  });

  it("hides that note for an event type it does not apply to", async () => {
    renderDialog();

    await userEvent.selectOptions(screen.getByLabelText("Type"), "surgery");

    expect(screen.queryByTestId("radiotherapy-window-note")).not.toBeInTheDocument();
  });

  it("adds a new event", async () => {
    const { onSaved } = renderDialog();

    await userEvent.type(screen.getByLabelText(/start date/i), "2026-02-01");
    await userEvent.type(screen.getByLabelText(/end date/i), "2026-03-15");
    await userEvent.type(screen.getByLabelText(/label/i), "60 Gy / 30 fx");
    await userEvent.click(screen.getByRole("button", { name: /add event/i }));

    await waitFor(() =>
      expect(addTreatmentEvent).toHaveBeenCalledWith("subject-1", {
        event_type: "radiotherapy",
        start_date: "2026-02-01",
        end_date: "2026-03-15",
        label: "60 Gy / 30 fx",
      }),
    );
    expect(onSaved).toHaveBeenCalled();
  });

  it("updates an existing event instead of adding one", async () => {
    renderDialog(existing());

    await userEvent.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() =>
      expect(updateTreatmentEvent).toHaveBeenCalledWith("event-1", {
        event_type: "surgery",
        start_date: "2026-01-05",
        end_date: null,
        label: "Gross total resection",
      }),
    );
    expect(addTreatmentEvent).not.toHaveBeenCalled();
  });

  it("pre-fills an existing event", () => {
    renderDialog(existing({ event_type: "systemic_therapy", end_date: "2026-02-01" }));

    expect(screen.getByLabelText("Type")).toHaveValue("systemic_therapy");
    expect(screen.getByLabelText(/start date/i)).toHaveValue("2026-01-05");
    expect(screen.getByLabelText(/end date/i)).toHaveValue("2026-02-01");
    expect(screen.getByLabelText(/label/i)).toHaveValue("Gross total resection");
  });

  it("sends null rather than an empty string for an omitted end date", async () => {
    renderDialog();

    await userEvent.type(screen.getByLabelText(/start date/i), "2026-02-01");
    await userEvent.click(screen.getByRole("button", { name: /add event/i }));

    await waitFor(() =>
      expect(addTreatmentEvent).toHaveBeenCalledWith(
        "subject-1",
        expect.objectContaining({ end_date: null, label: null }),
      ),
    );
  });

  it("refuses an end date before the start date without calling the API", async () => {
    renderDialog();

    await userEvent.type(screen.getByLabelText(/start date/i), "2026-03-01");
    await userEvent.type(screen.getByLabelText(/end date/i), "2026-02-01");
    await userEvent.click(screen.getByRole("button", { name: /add event/i }));

    expect(screen.getByRole("alert")).toHaveTextContent(/cannot be before the start date/i);
    expect(addTreatmentEvent).not.toHaveBeenCalled();
  });

  it("requires a start date", async () => {
    renderDialog();

    await userEvent.click(screen.getByRole("button", { name: /add event/i }));

    expect(screen.getByRole("alert")).toHaveTextContent(/enter a start date/i);
    expect(addTreatmentEvent).not.toHaveBeenCalled();
  });

  it("says that dose and regimen are not modelled", () => {
    renderDialog();

    expect(screen.getByText(/nothing is computed from them/i)).toBeInTheDocument();
  });

  it("surfaces a save failure without reporting success", async () => {
    vi.mocked(addTreatmentEvent).mockRejectedValue(
      new ApiError("No subject exists for the given identifier.", 404, "SUBJECT_NOT_FOUND"),
    );
    const { onSaved } = renderDialog();

    await userEvent.type(screen.getByLabelText(/start date/i), "2026-02-01");
    await userEvent.click(screen.getByRole("button", { name: /add event/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/no subject exists/i);
    expect(onSaved).not.toHaveBeenCalled();
  });
});
