/**
 * ClassificationPanel tests.
 *
 * These are medical-safety assertions more than rendering assertions. The
 * defect they exist to catch is a screen that shows a confident tumour label
 * when no model produced one — or that shows a grade the dataset cannot
 * support. So each non-completed state is checked for the ABSENCE of every
 * class name and of any percentage, not merely for the presence of a notice.
 */

import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";

import { ClassificationPanel } from "./ClassificationPanel";
import {
  assertedCall,
  completedClassification,
  withheldCall,
  failedClassification,
  notApplicableClassification,
  unavailableClassification,
} from "../../test/classificationFixtures";

const NON_COMPLETED = [
  ["not_available", unavailableClassification],
  ["failed", failedClassification],
  ["not_applicable", notApplicableClassification],
] as const;

describe("ClassificationPanel — completed", () => {
  it("renders the predicted label and its confidence when the call is asserted", () => {
    render(
      <ClassificationPanel
        classification={completedClassification({ call: assertedCall() })}
      />,
    );

    expect(screen.getByTestId("classification-label")).toHaveTextContent("Glioma");
    expect(screen.getByTestId("classification-confidence")).toHaveTextContent("81.2");
    // "Model prediction" also appears inside the disclaimer sentence, so
    // assert on the heading element rather than on the phrase.
    expect(screen.getByText("Model prediction")).toBeInTheDocument();
    expect(screen.getByText("Model confidence")).toBeInTheDocument();
  });

  it("renders the full probability distribution, not just the winner", () => {
    render(<ClassificationPanel classification={completedClassification()} />);

    const list = screen.getByTestId("classification-probabilities");
    for (const label of ["Meningioma", "Glioma", "Pituitary tumour"]) {
      expect(within(list).getByText(label)).toBeInTheDocument();
    }
    expect(within(list).getByText("81.2%")).toBeInTheDocument();
    expect(within(list).getByText("10.0%")).toBeInTheDocument();
    expect(within(list).getByText("8.8%")).toBeInTheDocument();
  });

  it("never presents the confidence as certainty", () => {
    render(
      <ClassificationPanel
        classification={completedClassification({ call: assertedCall() })}
      />,
    );
    const text = screen.getByTestId("classification-panel").textContent ?? "";

    expect(text).toMatch(/not a diagnosis/i);
    expect(text).toMatch(/model.s confidence, not a probability that the finding is correct/i);
    expect(text).not.toMatch(/definitely/i);
    expect(text).not.toMatch(/you have/i);
    expect(text).not.toMatch(/100% /);
  });

  it("labels the checkpoint's test metric as dataset-level, not this case's", () => {
    render(<ClassificationPanel classification={completedClassification()} />);

    expect(screen.getByText(/dataset-level, not this case/i)).toBeInTheDocument();
    expect(screen.getByText("0.941")).toBeInTheDocument();
  });

  it("shows which modality was read and where the ROI came from", () => {
    render(<ClassificationPanel classification={completedClassification()} />);
    const text = screen.getByTestId("classification-panel").textContent ?? "";

    expect(text).toContain("T1CE");
    expect(text).toMatch(/segmentation produced by this job/i);
  });

  it("surfaces model warnings such as the acquisition-domain gap", () => {
    const classification = completedClassification({
      call: assertedCall(),
      warnings: ["The classifier was trained on non-skull-stripped clinical T1ce slices."],
    });
    render(<ClassificationPanel classification={classification} />);

    expect(screen.getByText(/non-skull-stripped clinical T1ce/i)).toBeInTheDocument();
  });

  it("renders a confidence of exactly 100% without claiming certainty", () => {
    const classification = completedClassification({
      call: assertedCall(),
      prediction: {
        ...completedClassification().prediction!,
        confidence: 1,
        probabilities: [
          { class_key: "meningioma", label: "Meningioma", probability: 0 },
          { class_key: "glioma", label: "Glioma", probability: 1 },
          { class_key: "pituitary", label: "Pituitary tumour", probability: 0 },
        ],
      },
    });
    render(<ClassificationPanel classification={classification} />);

    expect(screen.getByTestId("classification-confidence")).toHaveTextContent("100.0");
    // Even at p=1 the framing stays "model confidence", never a verdict.
    expect(screen.getByText("Model confidence")).toBeInTheDocument();
    expect(screen.getByTestId("classification-panel").textContent).toMatch(/not a diagnosis/i);
  });
});

describe("ClassificationPanel — unavailable states", () => {
  it.each(NON_COMPLETED)("renders %s without any prediction", (status, build) => {
    render(<ClassificationPanel classification={build()} />);

    expect(screen.getByTestId("classification-panel")).toHaveAttribute(
      "data-classification-status",
      status,
    );
    expect(screen.getByTestId("classification-unavailable")).toBeInTheDocument();
    expect(screen.queryByTestId("classification-label")).not.toBeInTheDocument();
    expect(screen.queryByTestId("classification-confidence")).not.toBeInTheDocument();
    expect(screen.queryByTestId("classification-probabilities")).not.toBeInTheDocument();
  });

  it.each(NON_COMPLETED)("shows no tumour type name at all for %s", (_status, build) => {
    render(<ClassificationPanel classification={build()} />);
    const text = screen.getByTestId("classification-unavailable").textContent ?? "";

    for (const name of ["Glioma", "Meningioma", "Pituitary"]) {
      expect(text).not.toContain(name);
    }
    expect(text).not.toMatch(/\d+(\.\d+)?%/);
  });

  it.each(NON_COMPLETED)("reassures that segmentation is unaffected for %s", (_s, build) => {
    render(<ClassificationPanel classification={build()} />);

    expect(
      screen.getByText(/segmentation, tumour measurements and the 3d visualisation are unaffected/i),
    ).toBeInTheDocument();
  });

  it("uses the backend's own message when one is supplied", () => {
    render(<ClassificationPanel classification={failedClassification()} />);
    expect(screen.getByText(/could not be completed for this case/i)).toBeInTheDocument();
  });

  it("falls back to a safe explanation when the backend sends no message", () => {
    render(<ClassificationPanel classification={failedClassification({ message: null })} />);
    expect(screen.getByTestId("classification-unavailable").textContent).toBeTruthy();
    expect(screen.getByText(/classification unavailable/i)).toBeInTheDocument();
  });

  it("treats a completed status with no prediction as unrenderable rather than blank", () => {
    render(
      <ClassificationPanel
        classification={completedClassification({ prediction: null, message: "incomplete" })}
      />,
    );
    expect(screen.getByTestId("classification-unavailable")).toBeInTheDocument();
    expect(screen.queryByTestId("classification-label")).not.toBeInTheDocument();
  });

  it("announces a failure to assistive tech as an alert, not a status", () => {
    render(<ClassificationPanel classification={failedClassification()} />);
    expect(screen.getByRole("alert")).toBeInTheDocument();
  });

  it("announces a benign absence as a status, not an alert", () => {
    render(<ClassificationPanel classification={unavailableClassification()} />);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByRole("status")).toBeInTheDocument();
  });
});

describe("ClassificationPanel — tasks the dataset cannot support", () => {
  it.each([...NON_COMPLETED, ["completed", completedClassification] as const])(
    "states WHO grade and benign/malignant as not implemented for %s",
    (_status, build) => {
      render(<ClassificationPanel classification={build()} />);
      const section = screen.getByTestId("classification-unsupported");

      expect(within(section).getByText("WHO grade")).toBeInTheDocument();
      expect(within(section).getByText("Benign / malignant")).toBeInTheDocument();
      // Exact match hits only the two badges; the reason strings below them
      // begin "NOT IMPLEMENTED — …" and are asserted separately.
      expect(within(section).getAllByText("Not implemented")).toHaveLength(2);
    },
  );

  it("never renders a grade number or a cancer stage anywhere", () => {
    render(<ClassificationPanel classification={completedClassification()} />);
    const text = screen.getByTestId("classification-panel").textContent ?? "";

    for (const forbidden of ["Grade 1", "Grade 2", "Grade 3", "Grade 4", "Grade 5", "Stage"]) {
      expect(text).not.toContain(forbidden);
    }
  });

  it("explains WHY the grade is absent rather than leaving it blank", () => {
    render(<ClassificationPanel classification={completedClassification()} />);
    const section = screen.getByTestId("classification-unsupported");

    expect(within(section).getByText(/carries no WHO grade annotation/i)).toBeInTheDocument();
    expect(
      within(section).getByText(/carries no benign\/malignant\s+annotation/i),
    ).toBeInTheDocument();
  });
});

describe("ClassificationPanel — resilience against missing or undefined data", () => {
  it("renders safely without crashing when classification is undefined", () => {
    render(<ClassificationPanel classification={undefined} />);

    expect(screen.getByTestId("classification-panel")).toBeInTheDocument();
    expect(screen.getByTestId("classification-unavailable")).toBeInTheDocument();
    expect(screen.getByText("Classification not available")).toBeInTheDocument();
  });

  it("renders safely without crashing when classification is null", () => {
    render(<ClassificationPanel classification={null} />);

    expect(screen.getByTestId("classification-panel")).toBeInTheDocument();
    expect(screen.getByTestId("classification-unavailable")).toBeInTheDocument();
    expect(screen.getByText("Classification not available")).toBeInTheDocument();
  });

  it("handles missing who_grade and benign_malignant tasks safely", () => {
    // @ts-expect-error testing defensive fallback against incomplete API record
    render(<ClassificationPanel classification={{ status: "not_available" }} />);

    expect(screen.getByTestId("classification-panel")).toBeInTheDocument();
    expect(screen.getByTestId("classification-unsupported")).toBeInTheDocument();
    expect(within(screen.getByTestId("classification-unsupported")).getByText("WHO grade")).toBeInTheDocument();
  });
});

/**
 * The defect these exist to catch.
 *
 * WHO CNS 2021 grades meningioma 1-3, so "Meningioma" in this panel beside
 * "WHO CNS Grade 4" in the panel below asserts a pair that cannot exist. The
 * classifier is out of domain on every study this application accepts and was
 * right on six of ten BraTS cases of known glioma, so the headline is the half
 * to drop. A reader who takes only the big type must not be able to read a
 * tumour type off this panel.
 */
describe("ClassificationPanel — withheld tumour type", () => {
  const meningiomaOnBrats = () =>
    completedClassification({
      prediction: {
        class_key: "meningioma",
        label: "Meningioma",
        confidence: 0.979,
        description: "Extra-axial tumour arising from the meninges.",
        probabilities: [
          { class_key: "meningioma", label: "Meningioma", probability: 0.979 },
          { class_key: "glioma", label: "Glioma", probability: 0.011 },
          { class_key: "pituitary", label: "Pituitary tumour", probability: 0.01 },
        ],
      },
    });

  it("states 'Not predicted' in the headline slot instead of the class name", () => {
    render(<ClassificationPanel classification={meningiomaOnBrats()} />);

    expect(screen.getByTestId("classification-label")).toHaveTextContent("Not predicted");
    expect(screen.getByTestId("classification-label")).not.toHaveTextContent("Meningioma");
  });

  it("states no confidence, because no type was asserted", () => {
    render(<ClassificationPanel classification={meningiomaOnBrats()} />);

    expect(screen.queryByTestId("classification-confidence")).not.toBeInTheDocument();
    // The softmax value must not appear anywhere outside the distribution.
    const headline = screen.getByTestId("classification-withheld");
    expect(headline.textContent ?? "").not.toMatch(/97\.9/);
  });

  it("still shows the full distribution, framed as the model's output", () => {
    render(<ClassificationPanel classification={meningiomaOnBrats()} />);

    const list = screen.getByTestId("classification-probabilities");
    for (const label of ["Meningioma", "Glioma", "Pituitary tumour"]) {
      expect(within(list).getByText(label)).toBeInTheDocument();
    }
    expect(within(list).getByText("97.9%")).toBeInTheDocument();
    expect(screen.getByText(/what the model returned, not a finding/i)).toBeInTheDocument();
  });

  it("quantifies the domain gap rather than asserting a bare 'unreliable'", () => {
    render(<ClassificationPanel classification={meningiomaOnBrats()} />);

    const cost = screen.getByTestId("classification-measured-cost");
    expect(cost).toHaveTextContent("10 studies");
    expect(cost).toHaveTextContent("correct type on 6");
    expect(cost).toHaveTextContent("BraTS-Africa: 0 of 3");
    expect(cost).toHaveTextContent("0.958");
  });

  it("does not emphasise the argmax, which would re-assert it through styling", () => {
    render(<ClassificationPanel classification={meningiomaOnBrats()} />);

    const list = screen.getByTestId("classification-probabilities");
    expect(within(list).getByText("Meningioma").className).not.toMatch(/font-semibold/);
    expect(list.querySelector(".bg-accent-700")).toBeNull();
  });

  it("withholds when the server sends no call block at all", () => {
    // A frontend deployed ahead of its backend must fail safe. Asserting a
    // type here would restore exactly the pair this change removes.
    const legacy = completedClassification({ call: undefined });
    render(<ClassificationPanel classification={legacy} />);

    expect(screen.getByTestId("classification-label")).toHaveTextContent("Not predicted");
    expect(screen.queryByTestId("classification-confidence")).not.toBeInTheDocument();
  });

  it("withholds when the server sends an unrecognised call status", () => {
    const bogus = completedClassification({
      call: withheldCall({ status: "probably-fine" as never }),
    });
    render(<ClassificationPanel classification={bogus} />);

    expect(screen.getByTestId("classification-label")).toHaveTextContent("Not predicted");
  });

  it("names no tumour type anywhere a skimming reader would take one", () => {
    render(<ClassificationPanel classification={meningiomaOnBrats()} />);

    // The class names appear only inside the probability list.
    const panel = screen.getByTestId("classification-panel");
    const list = screen.getByTestId("classification-probabilities");
    const outside = Array.from(panel.querySelectorAll("*"))
      .filter((node) => !list.contains(node) && node.children.length === 0)
      .map((node) => node.textContent ?? "")
      .join(" ");

    expect(outside).not.toMatch(/\bMeningioma\b/);
  });
});
