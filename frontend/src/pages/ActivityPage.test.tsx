/**
 * Audit trail page tests.
 *
 * The §7.12 disclaimer arrives as `scope_note` and is rendered verbatim. A chain
 * is called verified only when the verification object says so. Field names
 * appear without values, so the feed never becomes a second copy of clinical data.
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";

vi.mock("../lib/api", () => ({
  fetchActivity: vi.fn(),
}));

import { ActivityPage } from "./ActivityPage";
import { fetchActivity } from "../lib/api";
import { ApiError, type ActivityEventResponse, type AuditVerificationResponse } from "../types/api";
import { AUDIT_TRAIL_DISCLAIMER } from "../lib/audit";

const SCOPE_NOTE = AUDIT_TRAIL_DISCLAIMER;

function verified(overrides: Partial<AuditVerificationResponse> = {}): AuditVerificationResponse {
  return {
    valid: true,
    scope: "full_chain",
    algorithm: "sha256",
    checked_through_sequence: 12,
    chain_head_sequence: 12,
    chain_head_matches: true,
    first_invalid_sequence: null,
    reason: null,
    event_count: 12,
    ...overrides,
  };
}

function event(overrides: Partial<ActivityEventResponse> = {}): ActivityEventResponse {
  return {
    event_id: "event-1",
    sequence: 12,
    occurred_at: "2026-10-04T09:30:00Z",
    action: "pathology.recorded",
    entity_type: "subject",
    entity_id: "11111111-2222-3333-4444-555555555555",
    actor_role: "researcher",
    outcome: "recorded",
    request_id: null,
    changed_fields: ["idh_status", "who_grade"],
    detail: null,
    ...overrides,
  };
}

function listing(
  events: ActivityEventResponse[],
  total = events.length,
  verification: AuditVerificationResponse = verified(),
) {
  return { events, total, limit: 50, offset: 0, scope_note: SCOPE_NOTE, verification };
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

    expect(await screen.findByTestId("scope-note")).toHaveTextContent(SCOPE_NOTE);
    expect(screen.getByTestId("scope-note")).toHaveTextContent(/has not been assessed/i);
    expect(screen.getByTestId("scope-note")).not.toHaveTextContent(/compliant/i);
  });

  it("is titled Audit Trail and shows the role recorded on the event", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(listing([event()]));
    renderPage();

    expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent("Audit Trail");
    expect(screen.getByTestId("activity-event-1")).toHaveTextContent("Researcher");
    expect(screen.getByTestId("verification-status")).toHaveTextContent(
      "Chain verified through sequence 12 (full chain).",
    );
  });

  it("warns when verification fails and does not call the chain valid", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(
      listing(
        [event()],
        1,
        verified({
          valid: false,
          checked_through_sequence: 4,
          first_invalid_sequence: 5,
          reason: "payload_hash_mismatch",
          chain_head_matches: false,
        }),
      ),
    );
    renderPage();

    const warning = await screen.findByTestId("integrity-warning");
    expect(warning).toHaveTextContent(/integrity check failed/i);
    expect(warning).toHaveTextContent("5");
    expect(warning).toHaveTextContent("payload_hash_mismatch");
    expect(screen.queryByTestId("verification-status")).not.toBeInTheDocument();
    expect(screen.queryByText(/chain verified/i)).not.toBeInTheDocument();
  });

  it("marks a read distinctly from a write", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(
      listing([event({ action: "case.viewed", changed_fields: [], actor_role: "auditor" })]),
    );
    renderPage();

    const row = await screen.findByTestId("activity-event-1");
    expect(row).toHaveAttribute("data-kind", "read");
    expect(row).toHaveTextContent("Auditor");
    expect(row).toHaveTextContent("Read");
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

  it("names a retention deletion and the sweep actor", async () => {
    vi.mocked(fetchActivity).mockResolvedValue(
      listing([
        event({
          action: "retention.case_deleted",
          entity_type: "case",
          actor_role: "retention_sweep",
          detail: "jobs=0",
          changed_fields: [],
        }),
      ]),
    );
    renderPage();

    expect(await screen.findByText("Case deleted by retention")).toBeInTheDocument();
    expect(screen.getByText(/Retention sweep/)).toBeInTheDocument();
    expect(screen.queryByText(/\.nii/)).not.toBeInTheDocument();
  });
});
