/**
 * ResectionPanel tests.
 *
 * The panel deliberately does not answer "was it a gross total resection?" —
 * published thresholds disagree, so a category would manufacture agreement the
 * literature does not have. These assert that it stays unanswered, that the
 * residual volume is given the prominence the survival literature gives it, and
 * that the post-operative scan's timing is shown beside the number rather than
 * buried.
 */

import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";

import { ResectionPanel } from "./ResectionPanel";
import type {
  ResectionAssessmentResponse,
  SubjectResectionResponse,
} from "../../types/api";
import { subject } from "../../test/timelineFixtures";

const NOTE =
  "Extent of resection is computed from the dated studies either side of each " +
  "recorded surgery. Surgeries come from this subject's treatment events, so a " +
  "surgery that has not been recorded cannot be assessed. No gross-total or " +
  "subtotal category is assigned, because published thresholds disagree.";

function assessment(
  overrides: Partial<ResectionAssessmentResponse> = {},
): ResectionAssessmentResponse {
  return {
    surgery_event_id: "event-1",
    surgery_date: "2026-03-10",
    surgery_label: "Craniotomy",
    pre_op_case_id: "case-pre",
    pre_op_date: "2026-03-08",
    post_op_case_id: "case-post",
    post_op_date: "2026-03-11",
    days_before_surgery: 2,
    days_after_surgery: 1,
    timing: "within_window",
    regions: [
      { key: "ET", pre_op_cm3: 20, residual_cm3: 1.5, removed_cm3: 18.5, percent_removed: 92.5 },
      { key: "TC", pre_op_cm3: 30, residual_cm3: 4, removed_cm3: 26, percent_removed: 86.67 },
      { key: "WT", pre_op_cm3: 60, residual_cm3: 22, removed_cm3: 38, percent_removed: 63.33 },
    ],
    reasons: [
      "The post-operative study is 1 day after the surgery, inside the 72-hour window.",
      "No gross-total / subtotal category is assigned. Published thresholds disagree.",
    ],
    ...overrides,
  };
}

function series(
  assessments: ResectionAssessmentResponse[] = [assessment()],
): SubjectResectionResponse {
  return {
    subject: subject(),
    assessments,
    surgery_count: assessments.length,
    note: NOTE,
  };
}

describe("ResectionPanel", () => {
  it("shows the residual volume and the percentage for each region", () => {
    render(<ResectionPanel resection={series()} />);

    const enhancing = within(screen.getByTestId("resection-region-ET"));
    expect(enhancing.getByText("20.00 cm³")).toBeInTheDocument();
    expect(enhancing.getByText("1.50 cm³")).toBeInTheDocument();
    expect(enhancing.getByText("92.5%")).toBeInTheDocument();
  });

  it("marks enhancing tumour as the conventional region", () => {
    render(<ResectionPanel resection={series()} />);

    // Extent of resection is conventionally measured on enhancing tumour.
    expect(
      within(screen.getByTestId("resection-region-ET")).getByText("(conventional)"),
    ).toBeInTheDocument();
    expect(
      within(screen.getByTestId("resection-region-WT")).queryByText("(conventional)"),
    ).not.toBeInTheDocument();
  });

  it("assigns no gross-total or subtotal category", () => {
    render(<ResectionPanel resection={series()} />);

    // 92.5% would be called a gross total resection under some published
    // thresholds and not under others. The words appear only inside the
    // disclaimer explaining why no category is given — never as a verdict.
    for (const label of ["Gross total resection", "GTR", "Subtotal resection", "STR"]) {
      expect(screen.queryByText(label, { exact: true })).not.toBeInTheDocument();
    }
    expect(
      screen.getByText(/No gross-total \/ subtotal category is assigned/i),
    ).toBeInTheDocument();
  });

  it("shows a scan inside the window as confirmed rather than cautionary", () => {
    render(<ResectionPanel resection={series()} />);

    const chip = screen.getByTestId("timing-event-1");
    expect(chip).toHaveTextContent(/inside the 72-hour window/i);
    expect(screen.getByTestId("resection-event-1")).toHaveAttribute(
      "data-timing",
      "within_window",
    );
  });

  it("flags a day-3 scan as spanning 48 to 96 hours", () => {
    render(
      <ResectionPanel
        resection={series([assessment({ timing: "borderline", days_after_surgery: 3 })])}
      />,
    );

    // Dates carry no times, so rounding either way would be a guess.
    expect(screen.getByTestId("timing-event-1")).toHaveTextContent(/between 48 and 96 hours/i);
  });

  it("flags a late scan as outside the window", () => {
    render(
      <ResectionPanel
        resection={series([assessment({ timing: "outside_window", days_after_surgery: 41 })])}
      />,
    );

    expect(screen.getByTestId("timing-event-1")).toHaveTextContent(/outside the 72-hour window/i);
  });

  it("shows the two studies it compared and their offsets", () => {
    render(<ResectionPanel resection={series()} />);

    expect(screen.getByText(/Mar 8, 2026 \(−2d\) → Mar 11, 2026 \(\+1d\)/)).toBeInTheDocument();
  });

  it("shows an em dash rather than a percentage when there was nothing to resect", () => {
    render(
      <ResectionPanel
        resection={series([
          assessment({
            regions: [
              { key: "ET", pre_op_cm3: 0, residual_cm3: 0, removed_cm3: 0, percent_removed: null },
            ],
          }),
        ])}
      />,
    );

    // A percentage of nothing is undefined, not 100%.
    expect(within(screen.getByTestId("resection-region-ET")).getByText("—")).toBeInTheDocument();
  });

  it("renders a surgery that could not be measured, with the reason", () => {
    render(
      <ResectionPanel
        resection={series([
          assessment({
            regions: [],
            pre_op_case_id: null,
            reasons: ["Extent of resection cannot be measured because there is no dated study before the surgery."],
          }),
        ])}
      />,
    );

    // The surgery is part of the record even when it cannot be measured.
    expect(screen.getByTestId("resection-event-1")).toBeInTheDocument();
    expect(screen.getByText(/no dated study before the surgery/i)).toBeInTheDocument();
    expect(screen.queryByTestId("timing-event-1")).not.toBeInTheDocument();
  });

  it("renders every reason the backend gave", () => {
    render(<ResectionPanel resection={series()} />);

    // Scoped to the card: the panel-level note repeats some of this wording.
    const card = within(screen.getByTestId("resection-event-1"));
    expect(card.getByText(/inside the 72-hour window\./i)).toBeInTheDocument();
    expect(card.getByText(/Published thresholds disagree/i)).toBeInTheDocument();
  });

  it("renders one card per surgery", () => {
    render(
      <ResectionPanel
        resection={series([
          assessment(),
          assessment({ surgery_event_id: "event-2", surgery_date: "2026-09-01", surgery_label: "Re-resection" }),
        ])}
      />,
    );

    expect(screen.getAllByTestId(/^resection-event-/)).toHaveLength(2);
    expect(screen.getByText(/Re-resection/)).toBeInTheDocument();
  });

  it("explains that nothing is assessed without a recorded surgery", () => {
    render(<ResectionPanel resection={{ ...series([]), surgery_count: 0 }} />);

    expect(screen.getByTestId("resection-note")).toHaveTextContent(/treatment events/i);
    expect(screen.queryByTestId(/^resection-event-/)).not.toBeInTheDocument();
  });
});
