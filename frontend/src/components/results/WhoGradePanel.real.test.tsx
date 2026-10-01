import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";

import { WhoGradePanel } from "./WhoGradePanel";
import { REAL_WHO_GRADE_PAYLOAD } from "../../test/whoGradeRealPayload";

/**
 * The frontend rendering the backend's ACTUAL output.
 *
 * Every other frontend test in this feature renders a hand-written fixture.
 * A fixture is written against the schema, so it agrees with the schema by
 * construction and cannot catch the failure that matters most here: the
 * backend sending a shape the panel does not read. This one renders the
 * verbatim payload captured from a real end-to-end run — real NIfTI upload,
 * real 3D U-Net segmentation, the three frozen checkpoints — and asserts the
 * panel shows the grade that run produced.
 *
 * If the API response shape changes, this test fails even when every other
 * test still passes.
 */
describe("WhoGradePanel — the real API payload", () => {
  it("renders the grade group and probability the production API returned", () => {
    render(<WhoGradePanel whoGrade={REAL_WHO_GRADE_PAYLOAD} />);
    const panel = screen.getByTestId("who-grade-panel");

    expect(panel.dataset.whoGradeStatus).toBe("completed");
    expect(panel.dataset.whoGradeGroup).toBe("4");
    expect(within(panel).getByTestId("who-grade-label")).toHaveTextContent(
      "WHO CNS Grade 4",
    );
    expect(within(panel).getByTestId("who-grade-probability")).toHaveTextContent("99.9");
    expect(within(panel).queryByTestId("who-grade-unavailable")).not.toBeInTheDocument();
  });

  it("renders the locked model parameters that run actually used", () => {
    render(<WhoGradePanel whoGrade={REAL_WHO_GRADE_PAYLOAD} />);
    const panel = screen.getByTestId("who-grade-panel");

    expect(within(panel).getByText("3-model ResNet-18 ensemble")).toBeInTheDocument();
    expect(within(panel).getByText("1.75× tumour bounding box")).toBeInTheDocument();
    expect(within(panel).getByText("128 × 128")).toBeInTheDocument();
    expect(within(panel).getByText("20")).toBeInTheDocument();
    expect(panel.textContent).toContain("Decision threshold 0.5");
    expect(panel.textContent).toContain("segmentation this job's 3D U-Net produced");
    expect(within(panel).getByText("UCSF-PDGM-v5")).toBeInTheDocument();
  });

  it("still carries the limitations and the disclaimer on a 99.9% prediction", () => {
    render(<WhoGradePanel whoGrade={REAL_WHO_GRADE_PAYLOAD} />);
    const panel = screen.getByTestId("who-grade-panel");

    // The highest-confidence output is exactly where a reader is least
    // likely to look for the caveats, so this is where they must be.
    expect(within(panel).getByTestId("who-grade-limitations")).toHaveTextContent(
      /0\.474 specificity/,
    );
    expect(panel.textContent).toContain("not a clinical diagnosis");
    expect(panel.textContent).toContain("uncalibrated");
    expect(panel.textContent).not.toMatch(/\d+% Accurate/i);
  });

  it("exposes no checkpoint path and no full digest from the real payload", () => {
    render(<WhoGradePanel whoGrade={REAL_WHO_GRADE_PAYLOAD} />);
    const rendered = screen.getByTestId("who-grade-panel").textContent ?? "";
    expect(rendered).not.toContain(".pth");
    expect(rendered).not.toContain("/Volumes/");
    expect(
      rendered.match(/[0-9a-f]{64}/),
      "a full SHA-256 reached the browser",
    ).toBeNull();
  });
  it("renders the malignancy the production API derives for that grade", () => {
    render(<WhoGradePanel whoGrade={REAL_WHO_GRADE_PAYLOAD} />);
    const panel = screen.getByTestId("who-grade-panel");
    const block = within(panel).getByTestId("who-grade-malignancy");

    expect(block).toHaveAttribute("data-malignancy-call", "malignant");
    expect(block.textContent).toContain("Derived, not predicted");
    // No number reaches this block even on a 0.9989 grade-4 probability.
    expect(block.textContent).not.toMatch(/\d+(\.\d+)?\s*%/);
  });
});
