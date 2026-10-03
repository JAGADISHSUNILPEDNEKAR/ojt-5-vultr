/**
 * PathologyPanel tests.
 *
 * A reader who sees "pathology: grade 3, model: grade 4" would reasonably assume
 * the application had corrected itself. It has not, and these assert that the
 * panel says so in every state — alongside the premise check, which is the thing
 * a recorded pathology makes possible and imaging alone cannot.
 */

import { describe, expect, it, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { PathologyPanel } from "./PathologyPanel";
import {
  NEVER_ALTERS_NOTE,
  pathologyAbsent,
  pathologyDisagreeing,
  pathologyRecord,
  pathologyRefuted,
} from "../../test/timelineFixtures";

describe("PathologyPanel", () => {
  it("says the premise is unchecked when nothing is recorded", () => {
    render(<PathologyPanel pathology={pathologyAbsent()} />);

    expect(screen.getByText(/no pathology recorded/i)).toBeInTheDocument();
    expect(screen.getByText(/premise.*is therefore unchecked/i)).toBeInTheDocument();
    expect(screen.queryByTestId("cohort-premise")).not.toBeInTheDocument();
  });

  it("reports a holding cohort premise", () => {
    render(<PathologyPanel pathology={pathologyDisagreeing()} />);

    const premise = screen.getByTestId("cohort-premise");
    expect(premise).toHaveAttribute("data-state", "holds");
    expect(premise).toHaveTextContent(/cohort premise holds/i);
    // Not an alert: it is reassurance that happens to be earned.
    expect(premise).toHaveAttribute("role", "status");
  });

  it("raises a refuted premise as an alert", () => {
    render(<PathologyPanel pathology={pathologyRefuted()} />);

    const premise = screen.getByTestId("cohort-premise");
    expect(premise).toHaveAttribute("data-state", "refuted");
    expect(premise).toHaveAttribute("role", "alert");
    expect(premise).toHaveTextContent(/does not hold here/i);
    // The derived malignancy statement rests on the same premise.
    expect(premise).toHaveTextContent(/benign\/malignant statement rests on the same premise/i);
  });

  it("shows the grade comparison with both sides", () => {
    render(<PathologyPanel pathology={pathologyDisagreeing()} />);

    const block = screen.getByTestId("grade-reconciliation");
    expect(block).toHaveAttribute("data-agreement", "disagrees");
    expect(block).toHaveTextContent("pathology 3 · model 4");
    expect(block).toHaveTextContent(/higher grade than the pathologist/i);
  });

  it("states that the model's output is left unchanged", () => {
    render(<PathologyPanel pathology={pathologyDisagreeing()} />);

    // The whole point: a comparison, not a correction.
    expect(screen.getByTestId("grade-reconciliation")).toHaveTextContent(/left unchanged/i);
    expect(screen.getByTestId("pathology-notes")).toHaveTextContent(NEVER_ALTERS_NOTE);
  });

  it("names the study whose grade was compared", () => {
    render(<PathologyPanel pathology={pathologyDisagreeing()} />);

    expect(screen.getByTestId("compared-study")).toHaveTextContent(/Feb 9, 2026/);
    expect(screen.getByTestId("compared-study")).toHaveTextContent(
      /most recent dated study with a completed grade/i,
    );
  });

  it("reports a grade the model cannot express rather than calling it a disagreement", () => {
    render(<PathologyPanel pathology={pathologyRefuted()} />);

    expect(screen.getByTestId("grade-reconciliation")).toHaveAttribute(
      "data-agreement",
      "out_of_model_range",
    );
    expect(screen.getByTestId("grade-reconciliation")).toHaveTextContent(
      /outside the range it can express/i,
    );
  });

  it("flags an incomplete integrated diagnosis with what is missing", () => {
    render(
      <PathologyPanel
        pathology={pathologyDisagreeing({
          missing_for_integrated_diagnosis: ["IDH1/2 mutation status"],
        })}
      />,
    );

    const block = screen.getByTestId("incomplete-diagnosis");
    expect(block).toHaveTextContent(/not a complete WHO CNS 2021 integrated diagnosis/i);
    expect(block).toHaveTextContent("IDH1/2 mutation status");
  });

  it("does not flag a complete diagnosis", () => {
    render(<PathologyPanel pathology={pathologyDisagreeing()} />);

    expect(screen.queryByTestId("incomplete-diagnosis")).not.toBeInTheDocument();
  });

  it("renders the recorded markers with their values", () => {
    render(<PathologyPanel pathology={pathologyDisagreeing()} />);

    expect(within(screen.getByTestId("marker-idh_status")).getByText("Mutant")).toBeInTheDocument();
    expect(
      within(screen.getByTestId("marker-mgmt_promoter")).getByText("Methylated"),
    ).toBeInTheDocument();
    expect(within(screen.getByTestId("marker-atrx_status")).getByText("Loss")).toBeInTheDocument();
  });

  it("distinguishes a marker that was not tested from one not recorded", () => {
    render(<PathologyPanel pathology={pathologyDisagreeing()} />);

    // A marker nobody looked at is not a marker that came back negative.
    expect(
      within(screen.getByTestId("marker-egfr_amplification")).getByText("Not tested"),
    ).toBeInTheDocument();
    expect(
      within(screen.getByTestId("marker-h3k27m")).getByText("Not recorded"),
    ).toBeInTheDocument();
  });

  it("shows the diagnosis, family, grade, report date and Ki-67", () => {
    render(<PathologyPanel pathology={pathologyDisagreeing()} />);

    expect(screen.getByText("Astrocytoma, IDH-mutant, CNS WHO grade 3")).toBeInTheDocument();
    expect(screen.getByText("Adult diffuse glioma")).toBeInTheDocument();
    expect(screen.getByText("Feb 20, 2026")).toBeInTheDocument();
    expect(screen.getByText("12.5%")).toBeInTheDocument();
  });

  it("says a tumour was not graded rather than showing a blank", () => {
    render(
      <PathologyPanel
        pathology={pathologyDisagreeing({
          pathology: pathologyRecord({ who_grade: null }),
        })}
      />,
    );

    expect(screen.getByText("Not graded")).toBeInTheDocument();
  });

  it("offers recording when nothing exists and editing when it does", async () => {
    const onEdit = vi.fn();
    const { unmount } = render(
      <PathologyPanel pathology={pathologyAbsent()} onEdit={onEdit} />,
    );
    await userEvent.click(screen.getByRole("button", { name: /record pathology/i }));
    expect(onEdit).toHaveBeenCalled();
    unmount();

    render(<PathologyPanel pathology={pathologyDisagreeing()} onEdit={onEdit} />);
    expect(screen.getByRole("button", { name: /edit pathology/i })).toBeInTheDocument();
  });

  it("offers removal only when a record exists", () => {
    const onDelete = vi.fn();
    const { unmount } = render(
      <PathologyPanel pathology={pathologyAbsent()} onDelete={onDelete} />,
    );
    expect(screen.queryByRole("button", { name: /remove/i })).not.toBeInTheDocument();
    unmount();

    render(<PathologyPanel pathology={pathologyDisagreeing()} onDelete={onDelete} />);
    expect(screen.getByRole("button", { name: /remove/i })).toBeInTheDocument();
  });
});
