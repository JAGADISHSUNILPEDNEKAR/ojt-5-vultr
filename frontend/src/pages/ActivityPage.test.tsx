/**
 * ActivityPage tests.
 *
 * The page must not imply more than the log provides: the backend's scope note —
 * owner-scoped, no tamper detection, not a compliance audit trail — is rendered
 * verbatim rather than paraphrased into something softer. And field names must
 * appear without values, so the feed never becomes a second copy of clinical
 * data.
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";

vi.mock("../lib/api", () => ({
  fetchActivity: vi.fn(),
}));

import { ActivityPage } from "./ActivityPage";
import { fetchActivity } from "../lib/api";
import { ApiError, type ActivityEventResponse } from "../types/api";

const SCOPE_NOTE =
  "Your own recorded activity, newest first. This is a history, not a compliance " +
  "audit trail: it is scoped to your account, so the only person who can read " +
  "these events is the person they record; they are stored in the same database " +
  "the operator controls; and there is no tamper detection.";

function event(overrides: Partial<ActivityEventResponse> = {}): ActivityEventResponse {
  return {
    event_id: "event-1",
    sequence: 12,
    occurred_at: "2026-10-04T09:30:00Z",
    action: "pathology.recorded",
    entity_type: "subject",
    entity_id: "11111111-2222-3333-4444-555555555555",
    changed_fields: ["idh_status", "who_grade"],
    detail: null,
    ...overrides,
  };
}

function listing(events: ActivityEventResponse[], total = events.length) {
  return { events, total, limit: 50, offset: 0, scope_note: SCOPE_NOTE };
}

function renderPage() {
  return render(
    <MemoryRouter>
      <ActivityPage />
    </MemoryRouter>,
  );
}

describe("ActivityPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders the backend's scope note verbatim", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(listing([event()]));
    renderPage();

    // Softening this into "audit log" would claim a property it lacks.
    expect(await screen.findByTestId("scope-note")).toHaveTextContent(SCOPE_NOTE);
    expect(screen.getByTestId("scope-note")).toHaveTextContent(
      /not a compliance audit trail/i,
    );
  });

  it("does not call itself an audit trail anywhere on the page", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(listing([event()]));
    renderPage();

    await screen.findByTestId("scope-note");
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Activity");
    // The only mention is the backend's own disclaimer.
    expect(screen.getAllByText(/audit trail/i)).toHaveLength(1);
  });

  it("shows field names without their values", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(listing([event()]));
    renderPage();

    const fields = await screen.findByTestId("fields-event-1");
    expect(fields).toHaveTextContent("idh_status, who_grade");
    // The feed answers who changed a field, not what to.
    expect(fields).not.toHaveTextContent(/mutant|wildtype/i);
  });

  it("gives each action a human label rather than a dotted identifier", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(
      listing([
        event({ event_id: "a", action: "pathology.recorded" }),
        event({ event_id: "b", action: "export.measurements_csv", changed_fields: [] }),
        event({ event_id: "c", action: "case.deleted", changed_fields: [] }),
      ]),
    );
    renderPage();

    expect(await screen.findByText("Pathology recorded")).toBeInTheDocument();
    expect(screen.getByText("Measurements exported (CSV)")).toBeInTheDocument();
    expect(screen.getByText("Case deleted")).toBeInTheDocument();
    expect(screen.queryByText("pathology.recorded")).not.toBeInTheDocument();
  });

  it("falls back to the raw action for one this build does not know", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(
      listing([event({ action: "something.new", changed_fields: [] })]),
    );
    renderPage();

    expect(await screen.findByText("something.new")).toBeInTheDocument();
  });

  it("shows the monotonic sequence of each event", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(listing([event({ sequence: 97 })]));
    renderPage();

    expect(await screen.findByText("#97")).toBeInTheDocument();
  });

  it("renders a deletion and an export distinctly from an ordinary write", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(
      listing([
        event({ event_id: "del", action: "case.deleted", changed_fields: [] }),
        event({ event_id: "exp", action: "export.segmentation", changed_fields: [] }),
      ]),
    );
    renderPage();

    expect(await screen.findByTestId("activity-del")).toHaveAttribute(
      "data-action",
      "case.deleted",
    );
    expect(screen.getByTestId("activity-exp")).toHaveAttribute(
      "data-action",
      "export.segmentation",
    );
  });

  it("shows a detail string when one was recorded", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(
      listing([event({ detail: "3 analyses removed", changed_fields: [] })]),
    );
    renderPage();

    expect(await screen.findByText(/3 analyses removed/)).toBeInTheDocument();
  });

  it("omits the fields line when nothing was recorded for it", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(listing([event({ changed_fields: [] })]));
    renderPage();

    await screen.findByTestId("activity-event-1");
    expect(screen.queryByTestId("fields-event-1")).not.toBeInTheDocument();
  });

  it("invites a first action when nothing is recorded", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(listing([]));
    renderPage();

    expect(await screen.findByText(/nothing recorded yet/i)).toBeInTheDocument();
  });

  it("reports a failure rather than showing an empty feed", async () => {
    vi.mocked(fetchActivity).mockRejectedValue(
      new ApiError("Backend is down.", 500, "SERVER_ERROR"),
    );
    renderPage();

    expect(await screen.findByRole("alert")).toHaveTextContent("Backend is down.");
    expect(screen.queryByText(/nothing recorded yet/i)).not.toBeInTheDocument();
  });

  it("pages only when there is more than one page", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(listing([event()], 1));
    renderPage();

    await screen.findByTestId("activity-event-1");
    expect(screen.queryByRole("navigation", { name: /pagination/i })).not.toBeInTheDocument();
  });

  it("requests the next page when paging forward", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(listing([event()], 120));
    renderPage();

    await userEvent.click(await screen.findByRole("button", { name: /next/i }));

    await waitFor(() => expect(fetchActivity).toHaveBeenLastCalledWith(50, 50));
  });
});
