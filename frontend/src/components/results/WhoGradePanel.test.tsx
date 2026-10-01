import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";

import { WhoGradePanel, normalizeWhoGrade } from "./WhoGradePanel";
import {
  GRADE_DISCLAIMER,
  grade23,
  grade4,
  unavailableGrade,
} from "../../test/whoGradeFixtures";
import type { WhoGradeInfo } from "../../types/api";

/**
 * The medical-safety rules of the WHO grade panel, as tests.
 *
 * These are not styling assertions. Each one corresponds to a way the panel
 * could mislead a reader about what the model actually said: a grade that
 * no model produced, a binary answer rendered as if it distinguished grade 2
 * from grade 3, an uncalibrated probability labelled as confidence, or a
 * limitation quietly dropped from a confident-looking result.
 */

function renderPanel(whoGrade?: WhoGradeInfo | null) {
  render(<WhoGradePanel whoGrade={whoGrade} />);
  return screen.getByTestId("who-grade-panel");
}

describe("WhoGradePanel — a completed grade", () => {
  it("renders the grade group and the model probability", () => {
    const panel = renderPanel(grade4());
    expect(within(panel).getByTestId("who-grade-label")).toHaveTextContent(
      "WHO CNS Grade 4",
    );
    expect(within(panel).getByTestId("who-grade-probability")).toHaveTextContent("91.0");
    expect(panel.dataset.whoGradeStatus).toBe("completed");
    expect(panel.dataset.whoGradeGroup).toBe("4");
  });

  it("renders a grade 2–3 study as ONE group, never as grade 2 or grade 3", () => {
    const panel = renderPanel(grade23());
    expect(within(panel).getByTestId("who-grade-label")).toHaveTextContent(
      "WHO CNS Grade 2–3",
    );
    // The model was trained on grade 2 and grade 3 as a single class. If the
    // UI ever split them it would be claiming a distinction the model cannot
    // make, which is the single most likely way this panel could mislead.
    const text = panel.textContent ?? "";
    expect(text).not.toMatch(/Grade 2\b(?!–)/);
    expect(text).not.toMatch(/Grade 3\b/);
    expect(text).not.toContain("Grade 1");
  });

  it("labels the number a model probability, never a confidence or an accuracy", () => {
    const panel = renderPanel(grade4());
    expect(within(panel).getByText("Model probability")).toBeInTheDocument();
    const text = (panel.textContent ?? "").toLowerCase();
    expect(text).not.toContain("clinical confidence");
    expect(text).not.toContain("% accurate");
    expect(text).not.toContain("chance the patient");
    expect(text).toContain("uncalibrated");
  });

  it("never claims a diagnosis", () => {
    const panel = renderPanel(grade4());
    const text = (panel.textContent ?? "").toLowerCase();
    expect(text).toContain("not a clinical diagnosis");
    expect(text).toContain("model-predicted");
    expect(text).not.toContain("the patient has");
    expect(text).not.toContain("diagnosed");
  });

  it("shows both grade-group probabilities as a distribution", () => {
    const panel = renderPanel(grade4());
    const list = within(panel).getByTestId("who-grade-probabilities");
    expect(within(list).getByText("WHO CNS Grade 4")).toBeInTheDocument();
    expect(within(list).getByText("WHO CNS Grade 2–3")).toBeInTheDocument();
    expect(within(list).getByText("91.0%")).toBeInTheDocument();
    expect(within(list).getByText("9.0%")).toBeInTheDocument();
  });

  it("shows the limitations alongside a confident grade, not only a doubtful one", () => {
    const panel = renderPanel(grade4({ probability_grade_4: 0.99, probability_grade_2_3: 0.01 }));
    const limitations = within(panel).getByTestId("who-grade-limitations");
    expect(limitations).toHaveTextContent(/0\.474 specificity/);
    expect(limitations).toHaveTextContent(/cannot distinguish grade 2 from grade 3/);
    expect(limitations).toHaveTextContent(/Single-centre/);
  });

  it("names the model, the ROI and the mask source", () => {
    const panel = renderPanel(grade4());
    expect(within(panel).getByText("3-model ResNet-18 ensemble")).toBeInTheDocument();
    expect(within(panel).getByText("1.75× tumour bounding box")).toBeInTheDocument();
    expect(within(panel).getByText("128 × 128")).toBeInTheDocument();
    expect(panel.textContent).toContain("segmentation this job's 3D U-Net produced");
  });

  it("marks the held-out test figures as dataset-level, not this study", () => {
    const panel = renderPanel(grade4());
    expect(panel.textContent).toContain("0.724");
    expect(panel.textContent).toContain("0.474");
    expect(
      within(panel).getAllByText(/dataset-level, not this study/).length,
    ).toBeGreaterThanOrEqual(2);
  });

  it("explains why the tumour-type panel above says WHO grade is not implemented", () => {
    const panel = renderPanel(grade4());
    expect(panel.textContent).toContain(
      "Predicted by a separate model from the tumour-type classifier above",
    );
    expect(panel.textContent).toContain("not derived from the tumour type");
  });

  it("shows no accuracy badge", () => {
    const panel = renderPanel(grade4());
    expect(panel.textContent).not.toMatch(/\d+% Accurate/i);
    expect(panel.textContent).not.toContain("99% Accurate");
  });

  it("renders the threshold as fixed, never as tuned", () => {
    const panel = renderPanel(grade4());
    expect(panel.textContent).toContain("Decision threshold 0.5");
    expect(panel.textContent).toContain("never tuned");
  });

  it("renders warnings when fewer slices than the cap were available", () => {
    const panel = renderPanel(
      grade4({ warnings: ["7 axial slice(s) met the locked selection rule."] }),
    );
    expect(panel.textContent).toContain("7 axial slice(s) met the locked selection rule.");
  });
});

describe("WhoGradePanel — nothing to show", () => {
  it.each([
    ["not_available", "WHO grade not available"],
    ["not_applicable", "No tumour region to grade"],
    ["failed", "WHO grade unavailable"],
  ] as const)("renders %s as an explanation and no grade", (status, heading) => {
    const panel = renderPanel(unavailableGrade(status));
    expect(within(panel).getByTestId("who-grade-unavailable")).toHaveTextContent(heading);
    expect(within(panel).queryByTestId("who-grade-label")).not.toBeInTheDocument();
    expect(within(panel).queryByTestId("who-grade-probability")).not.toBeInTheDocument();
    expect(panel.textContent).not.toMatch(/\d+\.\d%/);
    expect(panel.textContent).toContain("unaffected");
  });

  it("renders an absent grade block without crashing", () => {
    const panel = renderPanel(undefined);
    expect(within(panel).getByTestId("who-grade-unavailable")).toBeInTheDocument();
    expect(panel.dataset.whoGradeStatus).toBe("not_available");
  });

  it("renders the backend's own message when it sent one", () => {
    const panel = renderPanel(
      unavailableGrade("failed", "The WHO CNS grade could not be computed for this study."),
    );
    expect(panel.textContent).toContain(
      "The WHO CNS grade could not be computed for this study.",
    );
  });

  it("shows the disclaimer even when there is no grade", () => {
    const panel = renderPanel(unavailableGrade());
    expect(panel.textContent).toContain(GRADE_DISCLAIMER);
  });
});

describe("normalizeWhoGrade — a grade renders only when the backend sent one", () => {
  it("demotes completed-without-a-group to failed", () => {
    const normalized = normalizeWhoGrade({
      ...grade4(),
      grade_group: null,
    } as WhoGradeInfo);
    expect(normalized.status).toBe("failed");
    expect(normalized.grade_group).toBeNull();
    expect(normalized.probability_grade_4).toBeNull();
  });

  it("demotes completed-without-a-probability to failed", () => {
    const normalized = normalizeWhoGrade({
      ...grade4(),
      probability_grade_4: null,
    } as WhoGradeInfo);
    expect(normalized.status).toBe("failed");
    expect(normalized.probability_grade_4).toBeNull();
  });

  it("rejects a NaN probability rather than rendering NaN%", () => {
    const normalized = normalizeWhoGrade({
      ...grade4(),
      probability_grade_4: Number.NaN,
    } as WhoGradeInfo);
    expect(normalized.status).toBe("failed");
  });

  it("rejects a grade group the model cannot produce", () => {
    const normalized = normalizeWhoGrade({
      ...grade4(),
      grade_group: "2",
    } as unknown as WhoGradeInfo);
    expect(normalized.status).toBe("failed");
    expect(normalized.grade_group).toBeNull();
  });

  it("falls back to not_available for an unrecognised status", () => {
    const normalized = normalizeWhoGrade({
      ...grade4(),
      status: "processing",
    } as unknown as WhoGradeInfo);
    expect(normalized.status).toBe("not_available");
    expect(normalized.grade_group).toBeNull();
  });

  it("derives the complementary probability when the backend omitted it", () => {
    const normalized = normalizeWhoGrade(
      grade4({ probability_grade_2_3: null as unknown as number }),
    );
    expect(normalized.probability_grade_2_3).toBeCloseTo(0.09, 6);
  });
});

describe("WhoGradePanel — the report variant", () => {
  it("renders the same grade in the report layout", () => {
    render(<WhoGradePanel whoGrade={grade4()} variant="report" />);
    const panel = screen.getByTestId("who-grade-panel");
    expect(within(panel).getByTestId("who-grade-label")).toHaveTextContent(
      "WHO CNS Grade 4",
    );
    expect(panel.textContent).toContain("not a clinical diagnosis");
  });
});
