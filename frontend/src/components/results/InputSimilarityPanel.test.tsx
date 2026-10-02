/**
 * InputSimilarityPanel tests.
 *
 * The panel's whole value is that it does not overclaim in either direction, so
 * that is what these cover: a below-range study reads as a caution rather than
 * a verdict, an in-range study is not presented as a clean bill of health, and
 * an absent assessment is never styled or worded as a pass.
 */

import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";

import { InputSimilarityPanel } from "./InputSimilarityPanel";
import {
  belowReference,
  similarityNotAvailable,
  withinReference,
} from "../../test/similarityFixtures";

describe("InputSimilarityPanel", () => {
  it("raises a below-range study as an alert a reader cannot miss", () => {
    render(<InputSimilarityPanel similarity={belowReference()} />);

    const panel = screen.getByTestId("input-similarity-panel");
    expect(panel).toHaveAttribute("data-similarity-status", "below_reference");
    expect(panel).toHaveAttribute("role", "alert");
    expect(screen.getByText(/less similar to the model's reference data/i)).toBeInTheDocument();
  });

  it("names the degradation domain and refuses to call it a verdict", () => {
    render(<InputSimilarityPanel similarity={belowReference()} />);

    // Named in the detail text and again as the label on its measured range.
    expect(screen.getAllByText(/BraTS-SSA/).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText(/not a validated\s+detector/i)).toBeInTheDocument();
    expect(screen.getByText(/not a verdict about this study/i)).toBeInTheDocument();
  });

  it("shows the measured value beside the reference and degradation ranges", () => {
    render(<InputSimilarityPanel similarity={belowReference()} />);

    expect(screen.getByTestId("similarity-measured")).toHaveTextContent("0.226");
    expect(screen.getByTestId("similarity-reference")).toHaveTextContent("0.288–0.356");
    expect(screen.getByTestId("similarity-comparison")).toHaveTextContent("0.197–0.268");
  });

  it("states the size of the reference set rather than implying a large one", () => {
    render(<InputSimilarityPanel similarity={belowReference()} />);

    expect(screen.getByText(/n=7/)).toBeInTheDocument();
  });

  it("does not present an in-range study as a clean bill of health", () => {
    render(<InputSimilarityPanel similarity={withinReference()} />);

    const panel = screen.getByTestId("input-similarity-panel");
    expect(panel).toHaveAttribute("data-similarity-status", "within_reference");
    // Not an alert: it is information, not a caution.
    expect(panel).toHaveAttribute("role", "status");
    expect(screen.getByText(/not a clean bill of health/i)).toBeInTheDocument();
  });

  it("renders an explicit not_available without implying a pass", () => {
    render(<InputSimilarityPanel similarity={similarityNotAvailable()} />);

    const panel = screen.getByTestId("input-similarity-panel");
    expect(panel).toHaveAttribute("data-similarity-status", "not_available");
    expect(screen.getByText(/was not assessed/i)).toBeInTheDocument();
    expect(screen.queryByText(/within the model's reference range/i)).not.toBeInTheDocument();
    // Nothing to compare, so no numbers are invented.
    expect(screen.queryByTestId("similarity-measured")).not.toBeInTheDocument();
  });

  it("treats an absent block exactly as not_available", () => {
    render(<InputSimilarityPanel similarity={null} />);

    const panel = screen.getByTestId("input-similarity-panel");
    expect(panel).toHaveAttribute("data-similarity-status", "not_available");
    expect(screen.getByText(/nothing is claimed/i)).toBeInTheDocument();
  });

  it("treats an undefined block the same way, for results stored before the check", () => {
    render(<InputSimilarityPanel similarity={undefined} />);

    expect(screen.getByTestId("input-similarity-panel")).toHaveAttribute(
      "data-similarity-status",
      "not_available",
    );
  });

  it("lists the per-sequence values and what the statistic does not measure", () => {
    render(<InputSimilarityPanel similarity={belowReference()} />);

    expect(screen.getByText(/per-sequence values/i)).toBeInTheDocument();
    expect(screen.getByText("T1ce")).toBeInTheDocument();
    expect(screen.getByText("FLAIR")).toBeInTheDocument();
    expect(screen.getByText(/not a measure of image quality/i)).toBeInTheDocument();
    expect(screen.getByText(/cannot tell you whether the\s+segmentation is right/i)).toBeInTheDocument();
  });

  it("explains that intensity rescaling cannot move the statistic", () => {
    render(<InputSimilarityPanel similarity={withinReference()} />);

    expect(screen.getByText(/unchanged\s+by any rescaling of intensity/i)).toBeInTheDocument();
  });

  it("handles an unrecognised status as not_available rather than crashing", () => {
    render(
      <InputSimilarityPanel
        similarity={belowReference({
          // A future backend status this build does not know about.
          status: "something_new" as never,
        })}
      />,
    );

    expect(screen.getByText(/was not assessed/i)).toBeInTheDocument();
  });
});
