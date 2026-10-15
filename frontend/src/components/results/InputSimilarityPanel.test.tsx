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

import { InputSimilarityPanel, SlotPlausibilityPanel } from "./InputSimilarityPanel";
import {
  SLOT_BLIND_SPOT,
  SLOT_PLAUSIBILITY_NOTE,
  belowReference,
  similarityNotAvailable,
  slotsImplausible,
  slotsNotAvailable,
  slotsPlausible,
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

/**
 * SlotPlausibilityPanel — target.md item 2.
 *
 * The failure: a reader uploads T1ce into the T2 slot, the segmentation comes
 * back confident and completely invalid, and nothing says so. These cover the
 * three things the panel must never do — announce a finding, offer a
 * correction, or let a passing result read as a confirmation.
 */
describe("SlotPlausibilityPanel", () => {
  it("raises an implausible assignment as an alert a reader cannot miss", () => {
    render(<SlotPlausibilityPanel slots={slotsImplausible()} />);

    const panel = screen.getByTestId("slot-plausibility-panel");
    expect(panel).toHaveAttribute("data-slot-status", "implausible");
    expect(panel).toHaveAttribute("role", "alert");
  });

  it("asks the reader a question instead of stating a finding", () => {
    render(<SlotPlausibilityPanel slots={slotsImplausible()} />);

    expect(
      screen.getByRole("heading", { name: /are these volumes in the slots you declared/i }),
    ).toBeInTheDocument();
  });

  it("renders the server's warning verbatim, including that nothing was reassigned", () => {
    render(<SlotPlausibilityPanel slots={slotsImplausible()} />);

    const note = screen.getByTestId("slot-plausibility-note");
    expect(note).toHaveTextContent(SLOT_PLAUSIBILITY_NOTE);
    expect(note).toHaveTextContent(/nothing has been reassigned/i);
    expect(note).toHaveTextContent(/please confirm each file is in the correct slot/i);
  });

  it("never offers a corrected slot assignment", () => {
    // The banned half of this feature (§6.5): automatic modality
    // classification. A warning may say the declaration looks wrong; it may
    // not say what the right one would be. Note the panel DOES say "nothing
    // has been reassigned" — the thing it must not do is name a replacement.
    const panel = render(<SlotPlausibilityPanel slots={slotsImplausible()} />).container;
    const text = panel.textContent ?? "";

    for (const correction of [
      /is actually (a |an )?(t1|t1ce|t2|flair)/i,
      /appears to be (a |an )?(t1|t1ce|t2|flair)/i,
      /should be in the .{0,12}slot/i,
      /we have reassigned/i,
      /suggested (slot|assignment)/i,
    ]) {
      expect(text).not.toMatch(correction);
    }
  });

  it("lists what was expected and contradicted, not a verdict", () => {
    render(<SlotPlausibilityPanel slots={slotsImplausible()} />);
    const failed = screen.getByTestId("slot-plausibility-failed");

    expect(failed).toHaveTextContent(/expected:/i);
    expect(failed).toHaveTextContent(/CSF is brightest on T2/i);
    // Only the relations that actually inverted.
    expect(failed).not.toHaveTextContent(/for the same reason/i);
  });

  it("does not style a plausible assignment as reassurance", () => {
    render(<SlotPlausibilityPanel slots={slotsPlausible()} />);
    const panel = screen.getByTestId("slot-plausibility-panel");

    expect(panel).toHaveAttribute("data-slot-status", "plausible");
    expect(panel).toHaveAttribute("role", "status");
    expect(panel.className).not.toMatch(/caution|emerald|green/);
    expect(screen.queryByTestId("slot-plausibility-note")).not.toBeInTheDocument();
  });

  it("ships the blind spot with a passing result, not only a failing one", () => {
    // "Plausible" without this would be the reassurance the check must never
    // give: a T1/T1ce swap was caught in 1 of 15 studies.
    render(<SlotPlausibilityPanel slots={slotsPlausible()} />);

    expect(screen.getByTestId("slot-plausibility-blind-spot")).toHaveTextContent(
      SLOT_BLIND_SPOT,
    );
    expect(screen.getByTestId("slot-plausibility-blind-spot")).toHaveTextContent(
      /caught in 1 of 15/i,
    );
  });

  it("quotes every detection figure with its denominator", () => {
    render(<SlotPlausibilityPanel slots={slotsPlausible()} />);
    const detection = screen.getByTestId("slot-plausibility-detection");

    expect(detection).toHaveTextContent("T1ce / T2 15/15");
    expect(detection).toHaveTextContent("T1 / T1ce 1/15");
  });

  it("distinguishes a check that could not run from one that found nothing", () => {
    render(<SlotPlausibilityPanel slots={slotsNotAvailable()} />);
    const panel = screen.getByTestId("slot-plausibility-panel");

    expect(panel).toHaveAttribute("data-slot-status", "not_available");
    expect(
      screen.getByRole("heading", { name: /was not checked/i }),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("slot-plausibility-note")).not.toBeInTheDocument();
  });

  it("treats an absent block as unchecked, never as a pass", () => {
    render(<SlotPlausibilityPanel slots={null} />);
    const panel = screen.getByTestId("slot-plausibility-panel");

    expect(panel).toHaveAttribute("data-slot-status", "not_available");
    expect(screen.getByTestId("slot-plausibility-detail")).toHaveTextContent(
      /nothing is claimed/i,
    );
  });
});
