/**
 * TreatmentTimeline tests.
 *
 * The value of this component is the adjacency — treatment and imaging on one
 * chronology — so the ordering across both kinds of row is what gets asserted,
 * along with marking the radiotherapy course that changes an assessment.
 */

import { describe, expect, it, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { TreatmentTimeline } from "./TreatmentTimeline";
import { entry } from "../../test/timelineFixtures";
import type { TreatmentEventResponse } from "../../types/api";

function event(overrides: Partial<TreatmentEventResponse> = {}): TreatmentEventResponse {
  return {
    event_id: "event-rt",
    subject_id: "subject-1",
    event_type: "radiotherapy",
    start_date: "2026-01-20",
    end_date: "2026-03-01",
    label: "60 Gy / 30 fx",
    created_at: "2026-01-20T00:00:00Z",
    updated_at: "2026-01-20T00:00:00Z",
    ...overrides,
  };
}

describe("TreatmentTimeline", () => {
  it("merges treatment and imaging into one chronology", () => {
    render(
      <TreatmentTimeline
        events={[
          event({ event_id: "event-surgery", event_type: "surgery", start_date: "2026-01-05", end_date: null }),
          event(),
        ]}
        imaging={[entry({ case_id: "case-mri", study_date: "2026-02-10" })]}
        radiotherapyEndDates={[]}
      />,
    );

    const rows = within(screen.getByTestId("treatment-chronology")).getAllByRole("listitem");
    // Surgery 5 Jan, radiotherapy starting 20 Jan, MRI 10 Feb.
    expect(rows.map((row) => row.getAttribute("data-testid"))).toEqual([
      "treatment-row-event-surgery",
      "treatment-row-event-rt",
      "imaging-row-case-mri",
    ]);
  });

  it("shows a course's date range and its label", () => {
    render(
      <TreatmentTimeline events={[event()]} imaging={[]} radiotherapyEndDates={[]} />,
    );

    const row = within(screen.getByTestId("treatment-row-event-rt"));
    expect(row.getByText(/60 Gy \/ 30 fx/)).toBeInTheDocument();
    expect(row.getByText(/Jan 20, 2026 to Mar 1, 2026/)).toBeInTheDocument();
  });

  it("marks the radiotherapy course that opens the RANO window", () => {
    render(
      <TreatmentTimeline
        events={[event()]}
        imaging={[]}
        radiotherapyEndDates={["2026-03-01"]}
      />,
    );

    expect(screen.getByTestId("window-source-event-rt")).toHaveTextContent(
      /will not call progression from\s+imaging alone/i,
    );
  });

  it("does not mark a course that is not supplying the window", () => {
    render(
      <TreatmentTimeline
        events={[event()]}
        imaging={[]}
        radiotherapyEndDates={["2026-11-20"]}
      />,
    );

    expect(screen.queryByTestId("window-source-event-rt")).not.toBeInTheDocument();
  });

  it("does not mark a non-radiotherapy event even on a matching date", () => {
    render(
      <TreatmentTimeline
        events={[event({ event_id: "event-surgery", event_type: "surgery" })]}
        imaging={[]}
        radiotherapyEndDates={["2026-03-01"]}
      />,
    );

    expect(screen.queryByTestId("window-source-event-surgery")).not.toBeInTheDocument();
  });

  it("uses a course's start date as the window source when it has no end", () => {
    render(
      <TreatmentTimeline
        events={[event({ end_date: null, start_date: "2026-03-05" })]}
        imaging={[]}
        radiotherapyEndDates={["2026-03-05"]}
      />,
    );

    expect(screen.getByTestId("window-source-event-rt")).toBeInTheDocument();
  });

  it("shows each study's whole tumour volume on its imaging row", () => {
    render(
      <TreatmentTimeline
        events={[]}
        imaging={[entry({ case_id: "case-mri" })]}
        radiotherapyEndDates={[]}
      />,
    );

    expect(screen.getByTestId("imaging-row-case-mri")).toHaveTextContent(
      /whole tumour 20\.50 cm³/,
    );
  });

  it("says when a study was not analysed rather than printing a zero", () => {
    render(
      <TreatmentTimeline
        events={[]}
        imaging={[entry({ case_id: "case-mri", volumes: null })]}
        radiotherapyEndDates={[]}
      />,
    );

    expect(screen.getByTestId("imaging-row-case-mri")).toHaveTextContent(/not analysed/);
  });

  it("leaves an undated study off the chronology", () => {
    render(
      <TreatmentTimeline
        events={[event()]}
        imaging={[entry({ case_id: "case-undated", study_date: null })]}
        radiotherapyEndDates={[]}
      />,
    );

    // It has no place in time; the volume timeline already explains that.
    expect(screen.queryByTestId("imaging-row-case-undated")).not.toBeInTheDocument();
  });

  it("invites a first event when there is nothing to show", () => {
    render(<TreatmentTimeline events={[]} imaging={[]} radiotherapyEndDates={[]} />);

    expect(screen.getByText(/no treatment events or dated studies yet/i)).toBeInTheDocument();
  });

  it("says that dose and regimen are not computed from", () => {
    render(
      <TreatmentTimeline events={[event()]} imaging={[]} radiotherapyEndDates={[]} />,
    );

    expect(screen.getByText(/nothing is computed from them/i)).toBeInTheDocument();
  });

  it("offers edit and delete per event", async () => {
    const onEdit = vi.fn();
    const onDelete = vi.fn();
    render(
      <TreatmentTimeline
        events={[event()]}
        imaging={[]}
        radiotherapyEndDates={[]}
        onEdit={onEdit}
        onDelete={onDelete}
      />,
    );

    const row = within(screen.getByTestId("treatment-row-event-rt"));
    await userEvent.click(row.getByRole("button", { name: /^edit$/i }));
    await userEvent.click(row.getByRole("button", { name: /delete radiotherapy/i }));

    expect(onEdit).toHaveBeenCalledWith(expect.objectContaining({ event_id: "event-rt" }));
    expect(onDelete).toHaveBeenCalledWith(expect.objectContaining({ event_id: "event-rt" }));
  });

  it("shows no controls when editing is not offered", () => {
    render(
      <TreatmentTimeline events={[event()]} imaging={[]} radiotherapyEndDates={[]} />,
    );

    expect(screen.queryByRole("button", { name: /^edit$/i })).not.toBeInTheDocument();
  });
});
