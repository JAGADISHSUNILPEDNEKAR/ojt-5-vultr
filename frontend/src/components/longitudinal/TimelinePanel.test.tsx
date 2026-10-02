/**
 * TimelinePanel tests.
 *
 * The panel's job is to show change without implying more than was measured, so
 * these cover the direction of a change, the refusal to state one for an undated
 * study, and the two standing caveats being rendered from the backend's wording
 * rather than a local paraphrase.
 */

import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";

import { TimelinePanel } from "./TimelinePanel";
import {
  REGISTRATION_NOTE,
  RESPONSE_NOTE,
  emptyTimeline,
  growingTimeline,
  partiallyDatedTimeline,
} from "../../test/timelineFixtures";

function renderPanel(timeline = growingTimeline(), subjectId?: string) {
  return render(
    <MemoryRouter>
      <TimelinePanel timeline={timeline} subjectId={subjectId} />
    </MemoryRouter>,
  );
}

describe("TimelinePanel", () => {
  it("lists the studies in the order the backend returned them", () => {
    renderPanel();

    const rows = screen.getAllByTestId(/^timeline-row-/);
    expect(rows.map((row) => row.getAttribute("data-testid"))).toEqual([
      "timeline-row-case-baseline",
      "timeline-row-case-followup",
    ]);
  });

  it("shows each study's nested-region volumes", () => {
    renderPanel();

    const row = within(screen.getByTestId("timeline-row-case-baseline"));
    expect(row.getByText("20.50")).toBeInTheDocument();
    expect(row.getByText("8.25")).toBeInTheDocument();
    expect(row.getByText("3.10")).toBeInTheDocument();
  });

  it("shows growth with a sign, a percentage and an upward direction", () => {
    renderPanel();

    const row = within(screen.getByTestId("timeline-row-case-followup"));
    expect(row.getByText("+5.50 cm³")).toBeInTheDocument();
    expect(row.getByText("(+26.8%)")).toBeInTheDocument();
  });

  it("shows shrinkage with a negative sign", () => {
    const timeline = growingTimeline();
    timeline.entries[1]!.change_from_previous = {
      ...timeline.entries[1]!.change_from_previous!,
      whole_tumor_cm3: -3.25,
      whole_tumor_percent: -15.9,
      whole_tumor_cm3_per_30_days: -3.25,
    };
    renderPanel(timeline);

    const row = within(screen.getByTestId("timeline-row-case-followup"));
    expect(row.getByText("-3.25 cm³")).toBeInTheDocument();
    expect(row.getByText("(-15.9%)")).toBeInTheDocument();
  });

  it("reports the interval and the rate per 30 days", () => {
    renderPanel();

    const row = within(screen.getByTestId("timeline-row-case-followup"));
    expect(row.getByText("30 d")).toBeInTheDocument();
    expect(row.getByText("+5.50 cm³ / 30 d")).toBeInTheDocument();
  });

  it("gives the backend's reason instead of a change for the first study", () => {
    renderPanel();

    expect(screen.getByTestId("no-change-case-baseline")).toHaveTextContent(
      /earliest study in the series/i,
    );
  });

  it("states no change for an undated study and says why", () => {
    renderPanel(partiallyDatedTimeline());

    const reason = screen.getByTestId("no-change-case-undated");
    expect(reason).toHaveTextContent(/no acquisition date/i);
    expect(reason).toHaveTextContent(/upload order, which is not time order/i);
    // Its volumes are still shown — only the comparison is withheld.
    const row = within(screen.getByTestId("timeline-row-case-undated"));
    expect(row.getByText("14.00")).toBeInTheDocument();
  });

  it("marks an undated study as placed by upload order", () => {
    renderPanel(partiallyDatedTimeline());

    expect(screen.getByTestId("undated-badge-case-undated")).toHaveTextContent(
      /placed by upload order/i,
    );
    expect(screen.getByTestId("partial-dates-warning")).toHaveTextContent(
      /not every study has an acquisition date/i,
    );
  });

  it("does not warn about dates when every study has one", () => {
    renderPanel();

    expect(screen.queryByTestId("partial-dates-warning")).not.toBeInTheDocument();
    expect(screen.queryByTestId(/^undated-badge-/)).not.toBeInTheDocument();
  });

  it("carries the backend's registration and response caveats verbatim", () => {
    renderPanel();

    // A local paraphrase could drift from what the backend actually claims.
    expect(screen.getByTestId("registration-note")).toHaveTextContent(REGISTRATION_NOTE);
    expect(screen.getByTestId("response-note")).toHaveTextContent(RESPONSE_NOTE);
  });

  it("says the regions are nested and not additive", () => {
    renderPanel();

    expect(screen.getByText(/not additive/i)).toBeInTheDocument();
  });

  it("flags a study the input-similarity check found less similar", () => {
    renderPanel(partiallyDatedTimeline());

    // A reader comparing two timepoints needs to know which one to doubt.
    expect(screen.getByTestId("similarity-flag-case-undated")).toHaveTextContent(
      /less similar/i,
    );
    expect(screen.queryByTestId("similarity-flag-case-baseline")).not.toBeInTheDocument();
  });

  it("invites a first assignment when the subject has no studies", () => {
    renderPanel(emptyTimeline());

    expect(screen.getByText(/no studies yet/i)).toBeInTheDocument();
    expect(screen.getByText(/two studies with acquisition dates/i)).toBeInTheDocument();
  });

  it("renders a date without slipping a day across time zones", () => {
    renderPanel();

    // A date-only string parsed as UTC and shown locally can land on the 9th.
    expect(screen.getByText(/Jan 10, 2026/)).toBeInTheDocument();
  });

  it("offers a comparison against the previous dated study", () => {
    renderPanel(growingTimeline(), "subject-1");

    const link = screen.getByTestId("compare-link-case-followup");
    expect(link).toHaveAttribute(
      "href",
      "/app/subjects/subject-1/compare?prior=case-baseline&current=case-followup",
    );
    // The earliest study has nothing before it to compare against.
    expect(screen.queryByTestId("compare-link-case-baseline")).not.toBeInTheDocument();
  });

  it("offers no comparison for an undated study", () => {
    renderPanel(partiallyDatedTimeline(), "subject-1");

    // An undated study has no position in the series, so it is neither a
    // comparison target nor a baseline for one.
    expect(screen.queryByTestId("compare-link-case-undated")).not.toBeInTheDocument();
  });

  it("offers no comparison without a subject id", () => {
    renderPanel();

    expect(screen.queryByTestId(/^compare-link-/)).not.toBeInTheDocument();
  });

  it("links each study to its result", () => {
    renderPanel();

    const row = within(screen.getByTestId("timeline-row-case-baseline"));
    expect(row.getByRole("link", { name: /case-bas/i })).toHaveAttribute(
      "href",
      "/app/cases/case-baseline/jobs/job-1",
    );
  });
});
