import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";

import { WhoGradePanel, normalizeWhoGrade } from "./WhoGradePanel";
import {
  CALIBRATION_SUPPORT_NOTE,
  EMPTY_BIN,
  GRADE_DISCLAIMER,
  THIN_BIN,
  contradictedPremise,
  decisiveReliability,
  derivedMalignancy,
  grade23,
  grade4,
  gradeProvenance,
  unavailableGrade,
  withheldMalignancy,
  unresolvedGrade4,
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
    //
    // The assertion is scoped to the surfaces that make a CLAIM — the
    // predicted label and the probability list — rather than to the panel's
    // whole text. It used to scan everything, which worked until the panel
    // started explaining *why* the two are grouped: the Phase 25 separation
    // finding necessarily names grade 2 and grade 3 in order to report that
    // the model cannot tell them apart (AUC 0.489). Banning those words
    // everywhere would ban the evidence for the very rule this test protects.
    // What must never happen is a grade 2 or grade 3 rendered as an outcome,
    // and that is what is checked here.
    const label = within(panel).getByTestId("who-grade-label").textContent ?? "";
    const probabilities =
      within(panel).getByTestId("who-grade-probabilities").textContent ?? "";

    for (const claim of [label, probabilities]) {
      expect(claim).not.toMatch(/Grade 2\b(?!–)/);
      expect(claim).not.toMatch(/Grade 3\b/);
    }
    // Exactly two rows: the group, and its complement. Never three.
    expect(
      within(panel).getAllByRole("progressbar").map((bar) =>
        bar.getAttribute("aria-label"),
      ),
    ).toEqual([
      "WHO CNS Grade 4 probability",
      "WHO CNS Grade 2–3 probability",
    ]);

    // Grade 1 is outside the cohort entirely and may not appear anywhere.
    expect(panel.textContent ?? "").not.toContain("Grade 1");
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

/**
 * Benign / malignant.
 *
 * The block says "Malignant" on a patient's result, so these tests are mostly
 * negative: no percentage anywhere near it, no "benign" ever, the premise
 * visible on the page rather than buried, and silence whenever the grade it
 * derives from is missing.
 */
describe("WhoGradePanel — benign / malignant", () => {
  it("shows the derived malignancy for a graded study", () => {
    const panel = renderPanel(grade4());
    const block = within(panel).getByTestId("who-grade-malignancy");

    expect(within(block).getByTestId("who-grade-malignancy-call")).toHaveTextContent(
      "Malignant",
    );
    expect(block).toHaveAttribute("data-malignancy-call", "malignant");
  });

  it("labels it as derived rather than predicted, in the block itself", () => {
    const block = within(renderPanel(grade4())).getByTestId("who-grade-malignancy");

    expect(block.textContent).toContain("Derived, not predicted");
    expect(block).toHaveAttribute("data-malignancy-is-prediction", "false");
  });

  it("renders no probability, percentage or confidence anywhere in the block", () => {
    const block = within(renderPanel(grade4())).getByTestId("who-grade-malignancy");

    expect(block.textContent).not.toMatch(/\d+(\.\d+)?\s*%/);
    expect(block.textContent).not.toMatch(/confidence/i);
    expect(block.querySelector("[role='progressbar']")).toBeNull();
  });

  it("shows the glioma premise on the page, not only in a limitations list", () => {
    const block = within(renderPanel(grade4())).getByTestId("who-grade-malignancy");

    expect(block.textContent).toContain(
      "conditional on the tumour being a diffuse glioma",
    );
    expect(block.textContent).toContain("cannot establish that");
  });

  it("names the WHO edition the definition comes from", () => {
    const block = within(renderPanel(grade4())).getByTestId("who-grade-malignancy");

    expect(block.textContent).toContain("WHO CNS 2021");
    expect(block.textContent).toContain("10.1093/neuonc/noab106");
  });

  it("says malignant for the grade 2-3 group too, since all three grades are", () => {
    const panel = renderPanel(grade23());

    expect(
      within(panel).getByTestId("who-grade-malignancy-call"),
    ).toHaveTextContent("Malignant");
  });

  it("never renders the word benign as a result", () => {
    const block = within(renderPanel(grade4())).getByTestId("who-grade-malignancy");
    const call = within(block).getByTestId("who-grade-malignancy-call");

    expect(call.textContent).not.toMatch(/benign/i);
  });

  it("renders nothing when the study was never graded", () => {
    const panel = renderPanel(unavailableGrade());

    expect(within(panel).queryByTestId("who-grade-malignancy")).toBeNull();
  });

  it("renders nothing when the backend sent no malignancy block at all", () => {
    const panel = renderPanel(grade4({ malignancy: null }));

    expect(within(panel).queryByTestId("who-grade-malignancy")).toBeNull();
  });

  it("drops a block that arrives claiming to be a prediction", () => {
    const normalized = normalizeWhoGrade(
      grade4({
        malignancy: derivedMalignancy("4", {
          is_prediction: true as unknown as false,
        }),
      }),
    );

    expect(normalized.malignancy).toBeNull();
  });

  it("drops a block whose call is anything other than malignant", () => {
    const normalized = normalizeWhoGrade(
      grade4({
        malignancy: derivedMalignancy("4", {
          call: "benign" as unknown as "malignant",
        }),
      }),
    );

    expect(normalized.malignancy).toBeNull();
  });

  it("keeps a not_derivable block but renders no call for it", () => {
    const normalized = normalizeWhoGrade(unavailableGrade());

    expect(normalized.malignancy?.status).toBe("not_derivable");
    expect(normalized.malignancy?.call).toBeNull();
  });
});

/**
 * Why grade 2 and grade 3 are reported as one group.
 *
 * The panel used to assert the grouping. It now shows the measurement behind
 * it, and these tests hold the measurement to the standard the finding itself
 * demands: the AUC never renders without its interval, the exploratory label
 * is visible, and the block states that 0.5 is chance — without which 0.489
 * reads as a weak result rather than a null one.
 */
describe("WhoGradePanel — why grade 2-3 is one group", () => {
  it("shows the measured separation finding for a graded study", () => {
    const panel = renderPanel(grade4());
    const block = within(panel).getByTestId("who-grade-separation");

    expect(block).toHaveAttribute("data-separation-verdict", "no_separation");
    expect(block.textContent).toContain("could not separate grade 2 from grade 3");
  });

  it("never renders the AUC without its confidence interval", () => {
    const block = within(renderPanel(grade4())).getByTestId("who-grade-separation");
    const measurement = within(block).getByTestId("who-grade-separation-measurement");

    expect(measurement.textContent).toContain("0.489");
    expect(measurement.textContent).toContain("95% CI 0.363");
    expect(measurement.textContent).toContain("0.629");
  });

  it("says what 0.5 means, so a null result does not read as a weak one", () => {
    const block = within(renderPanel(grade4())).getByTestId("who-grade-separation");

    expect(block.textContent).toContain("0.5 is chance");
    expect(block.textContent).toContain("interval contains it");
  });

  it("labels the finding exploratory and names the cohort it was measured on", () => {
    const block = within(renderPanel(grade4())).getByTestId("who-grade-separation");

    expect(block.textContent).toContain("Exploratory");
    expect(block.textContent).toContain("80 lower-grade patients");
    expect(block.textContent).toContain("45 grade 2, 35 grade 3");
  });

  it("states that the frozen test split was not opened for it", () => {
    const block = within(renderPanel(grade4())).getByTestId("who-grade-separation");

    expect(block.textContent).toContain("frozen test split was not opened");
  });

  it("renders the finding for the grade 2-3 group too, where it matters most", () => {
    const panel = renderPanel(grade23());

    expect(within(panel).getByTestId("who-grade-separation")).toBeInTheDocument();
  });

  it("still renders no grade 2 or grade 3 as a predicted label", () => {
    const panel = renderPanel(grade23());
    const label = within(panel).getByTestId("who-grade-label");

    expect(label.textContent).toBe("WHO CNS Grade 2–3");
    expect(
      within(panel).getByTestId("who-grade-probabilities").textContent,
    ).not.toMatch(/Grade 3\b(?!–)/);
  });

  it("renders nothing when the backend sent no separation finding", () => {
    const panel = renderPanel(
      grade4({ provenance: { ...gradeProvenance(), grade_2_3_separation: null } }),
    );

    expect(within(panel).queryByTestId("who-grade-separation")).toBeNull();
  });

  it("omits the measurement row but keeps the block when the numbers are absent", () => {
    const panel = renderPanel(
      grade4({
        provenance: {
          ...gradeProvenance(),
          grade_2_3_separation: { verdict: "no_separation", summary: "Not measured." },
        },
      }),
    );
    const block = within(panel).getByTestId("who-grade-separation");

    expect(within(block).queryByTestId("who-grade-separation-measurement")).toBeNull();
    expect(block.textContent).toContain("Not measured.");
  });
});

describe("WhoGradePanel — the separation block reads its verdict", () => {
  it("does not claim the interval contains chance when the verdict says otherwise", () => {
    const panel = renderPanel(
      grade4({
        provenance: {
          ...gradeProvenance(),
          grade_2_3_separation: {
            verdict: "weak_separation",
            auc_2_vs_3: 0.66,
            ci_95: [0.55, 0.77],
            n_patients: 80,
            evaluation: "out-of-fold on the development cohort",
          },
        },
      }),
    );
    const block = within(panel).getByTestId("who-grade-separation");

    expect(block.textContent).not.toContain("interval contains it");
    expect(block.textContent).toContain("the grade group remains binary");
    expect(block.textContent).toContain("0.660");
  });

  it("renders no trailing stray text when the evaluation note is absent", () => {
    const panel = renderPanel(
      grade4({
        provenance: {
          ...gradeProvenance(),
          grade_2_3_separation: { verdict: "no_separation", summary: "No signal." },
        },
      }),
    );
    const block = within(panel).getByTestId("who-grade-separation");

    expect(block.textContent).not.toContain("undefined");
    expect(block.textContent).not.toContain("0.5 is chance");
  });
});

/**
 * A grade from outside the model's cohort.
 *
 * The grade model has no tumour-type gate, so on a meningioma it still emits
 * a grade group — and the malignancy derivation used to print "Malignant" on
 * a tumour that is roughly four in five likely benign. These tests hold the
 * two halves of the fix: the malignancy claim disappears, and the grade is
 * cautioned without being altered.
 */
describe("WhoGradePanel — a grade outside the diffuse-glioma cohort", () => {
  const meningiomaGrade = () =>
    grade4({
      cohort_premise: contradictedPremise("meningioma"),
      malignancy: withheldMalignancy("meningioma"),
    });

  it("cautions above the grade when the tumour type contradicts the cohort", () => {
    const panel = renderPanel(meningiomaGrade());
    const caution = within(panel).getByTestId("who-grade-cohort-caution");

    expect(caution).toHaveAttribute("data-premise-status", "contradicted");
    expect(caution.textContent).toContain("Outside this model's cohort");
    expect(caution.textContent).toContain("not a diffuse glioma");
  });

  it("leaves the grade, the group and the probability completely untouched", () => {
    const panel = renderPanel(meningiomaGrade());

    expect(panel.dataset.whoGradeGroup).toBe("4");
    expect(within(panel).getByTestId("who-grade-label")).toHaveTextContent(
      "WHO CNS Grade 4",
    );
    expect(within(panel).getByTestId("who-grade-probability")).toHaveTextContent("91.0");
  });

  it("states no malignancy at all, rather than a quieter one", () => {
    const panel = renderPanel(meningiomaGrade());
    const block = within(panel).getByTestId("who-grade-malignancy");

    expect(block).toHaveAttribute("data-malignancy-status", "withheld");
    expect(block).toHaveAttribute("data-malignancy-call", "");
    expect(within(block).queryByTestId("who-grade-malignancy-call")).toBeNull();
    expect(block.textContent).toContain("Not stated");
  });

  it("never renders the word Malignant anywhere when the premise is contradicted", () => {
    const panel = renderPanel(meningiomaGrade());

    expect(panel.textContent ?? "").not.toMatch(/\bMalignant\b/);
  });

  it("says the absence is not a finding of benignity", () => {
    const block = within(renderPanel(meningiomaGrade())).getByTestId(
      "who-grade-malignancy",
    );

    expect(block.textContent).toContain("not a finding that the tumour is benign");
    expect(block.textContent).toContain("absence of a claim");
  });

  it("does the same for a pituitary prediction", () => {
    const panel = renderPanel(
      grade4({
        cohort_premise: contradictedPremise("pituitary"),
        malignancy: withheldMalignancy("pituitary"),
      }),
    );

    expect(within(panel).getByTestId("who-grade-cohort-caution")).toHaveAttribute(
      "data-premise-type",
      "pituitary",
    );
    expect(panel.textContent ?? "").not.toMatch(/\bMalignant\b/);
  });

  it("shows no caution and the usual malignancy when the type is glioma", () => {
    const panel = renderPanel(grade4());

    expect(within(panel).queryByTestId("who-grade-cohort-caution")).toBeNull();
    expect(within(panel).getByTestId("who-grade-malignancy-call")).toHaveTextContent(
      "Malignant",
    );
  });

  it("behaves exactly as before when no premise was sent at all", () => {
    const panel = renderPanel(grade4({ cohort_premise: null }));

    expect(within(panel).queryByTestId("who-grade-cohort-caution")).toBeNull();
    expect(within(panel).getByTestId("who-grade-malignancy-call")).toHaveTextContent(
      "Malignant",
    );
  });
});

describe("WhoGradePanel — the cohort message is not duplicated", () => {
  it("renders the cohort message once, in its own block and not again as a warning", () => {
    const premise = contradictedPremise("meningioma");
    const panel = renderPanel(
      grade4({
        cohort_premise: premise,
        malignancy: withheldMalignancy("meningioma"),
        // The backend carries it in both places on purpose: an API client
        // reading only `warnings` must still receive it.
        warnings: [premise.message as string],
      }),
    );

    const occurrences = (panel.textContent ?? "").split(
      "should not be read as a WHO CNS 2021 grade",
    ).length - 1;
    expect(occurrences).toBe(1);
    expect(within(panel).getByTestId("who-grade-cohort-caution")).toBeInTheDocument();
  });

  it("still renders unrelated warnings alongside the cohort block", () => {
    const premise = contradictedPremise("meningioma");
    const panel = renderPanel(
      grade4({
        cohort_premise: premise,
        malignancy: withheldMalignancy("meningioma"),
        warnings: [premise.message as string, "Only 4 axial slices met the rule."],
      }),
    );

    expect(panel.textContent).toContain("Only 4 axial slices met the rule.");
  });
});

/**
 * The defect: `BraTS-SSA-00040` returned mean 0.5176 from seeds
 * 0.4106 / 0.7762 / 0.3660 — two of three members predict grade 2-3 — and the
 * panel rendered "WHO CNS Grade 4" in the same 3xl type it uses for 0.9989.
 * A reader taking the headline could not tell a coin flip from a near-certainty.
 */
describe("WhoGradePanel — a split ensemble", () => {
  it("marks the grade unresolved instead of printing it bare", () => {
    render(<WhoGradePanel whoGrade={unresolvedGrade4()} />);

    expect(screen.getByTestId("who-grade-unresolved-chip")).toHaveTextContent(
      /unresolved/i,
    );
    expect(screen.getByTestId("who-grade-unresolved")).toHaveTextContent(
      /2 of 3 predict grade 2-3/i,
    );
  });

  it("still reports the locked output unchanged", () => {
    // The mean is the pre-registered primary model. Qualifying it must never
    // silently become overturning it.
    render(<WhoGradePanel whoGrade={unresolvedGrade4()} />);

    expect(screen.getByTestId("who-grade-label")).toHaveTextContent("WHO CNS Grade 4");
    expect(screen.getByText("51.8")).toBeInTheDocument();
  });

  it("shows each seed, so the split is visible and not just asserted", () => {
    render(<WhoGradePanel whoGrade={unresolvedGrade4()} />);
    const block = screen.getByTestId("who-grade-unresolved");

    expect(block).toHaveTextContent("41.1%");
    expect(block).toHaveTextContent("77.6%");
    expect(block).toHaveTextContent("36.6%");
  });

  it("says plainly when the probability lands in an unmeasured bin", () => {
    render(<WhoGradePanel whoGrade={unresolvedGrade4()} />);

    expect(screen.getByTestId("who-grade-support-statement")).toHaveTextContent(
      /no evaluation patients in this probability band/i,
    );
    expect(screen.getByTestId("who-grade-reliability")).toHaveTextContent(
      /has not been measured/i,
    );
  });

  it("does not mark a unanimous ensemble unresolved", () => {
    render(<WhoGradePanel whoGrade={grade4()} />);

    expect(screen.queryByTestId("who-grade-unresolved")).not.toBeInTheDocument();
    expect(screen.queryByTestId("who-grade-unresolved-chip")).not.toBeInTheDocument();
  });
});

describe("WhoGradePanel — how far the probability goes", () => {
  it("reports the observed rate for this probability's bin", () => {
    render(<WhoGradePanel whoGrade={grade4()} />);

    expect(screen.getByTestId("who-grade-support-statement")).toHaveTextContent(
      /47 of 49 evaluation patients in the 90-100% band were grade 4 \(96%\)/i,
    );
  });

  it("states the grade-4 bias on every completed grade", () => {
    render(<WhoGradePanel whoGrade={grade4()} />);

    const op = screen.getByTestId("who-grade-operating-point");
    expect(op).toHaveTextContent(/87 of 98/);
    expect(op).toHaveTextContent(/fewer than half of the grade 2\/3 patients/i);
    expect(op).toHaveTextContent(/majority answer/i);
  });

  it("labels the calibration figures as indicative, not a measured error rate", () => {
    render(<WhoGradePanel whoGrade={grade4()} />);

    expect(screen.getByTestId("who-grade-reliability")).toHaveTextContent(
      /not a measured error rate for this study/i,
    );
  });

  it("renders nothing extra when the server sent no reliability block", () => {
    render(<WhoGradePanel whoGrade={grade4({ reliability: null })} />);

    expect(screen.queryByTestId("who-grade-reliability")).not.toBeInTheDocument();
    expect(screen.getByTestId("who-grade-label")).toHaveTextContent("WHO CNS Grade 4");
  });
});

/**
 * target.md item 1 — the evidential support for this probability.
 *
 * The honest inverse of the banned confidence badge (§6.2): instead of
 * dressing the number up, report how much evaluation data stands behind a
 * number of that size. The failure these pin is specific and measured — p(4)
 * in the 0.5–0.6 band has ZERO evaluation patients, and the 0.5 threshold
 * renders such a case in the same type as p = 0.99.
 */
describe("WhoGradePanel — evaluation support for the probability", () => {
  it("shows the count of evaluation patients behind this band", () => {
    render(<WhoGradePanel whoGrade={grade4()} />);

    expect(screen.getByTestId("who-grade-support-count")).toHaveTextContent(
      "49 of 75 patients",
    );
  });

  it("draws an empty bar and a zero count for a band with no patients", () => {
    render(<WhoGradePanel whoGrade={unresolvedGrade4()} />);
    const support = screen.getByTestId("who-grade-calibration-support");

    expect(support.dataset.support).toBe("none");
    expect(support.dataset.supportBar).toBe("0");
    expect(screen.getByTestId("who-grade-support-count")).toHaveTextContent(
      "0 of 75 patients",
    );
  });

  it("never renders an empty band as a percentage of anything", () => {
    render(<WhoGradePanel whoGrade={unresolvedGrade4()} />);
    const statement = screen.getByTestId("who-grade-support-statement");

    expect(statement).toHaveTextContent(
      /no evaluation patients in this probability band/i,
    );
    // The band's own bounds are percentages of probability. A RATE is what
    // must not appear: zero patients support no "x% were grade 4".
    expect(statement.textContent).not.toMatch(/grade 4/i);
    expect(statement.textContent).not.toMatch(/\d+% (were|of them)/i);
  });

  it("says in words that a thinly populated band is thin", () => {
    render(
      <WhoGradePanel
        whoGrade={grade4({
          probability_grade_4: 0.757,
          reliability: decisiveReliability({ calibration_bin: THIN_BIN }),
        })}
      />,
    );
    const support = screen.getByTestId("who-grade-calibration-support");

    expect(support.dataset.support).toBe("thin");
    expect(screen.getByTestId("who-grade-support-statement")).toHaveTextContent(
      /3 of 6 evaluation patients.*not an accuracy for this band/i,
    );
  });

  it("renders the server's note, not its own wording, in the same view", () => {
    render(<WhoGradePanel whoGrade={grade4()} />);

    expect(screen.getByTestId("who-grade-calibration-note")).toHaveTextContent(
      CALIBRATION_SUPPORT_NOTE,
    );
  });

  it("raises an unevaluated band above the grade, even when the ensemble agrees", () => {
    // The dangerous case the status flag alone misses: three seeds unanimous
    // at p = 0.55, so nothing is "unresolved", in a band the model was never
    // evaluated in. §7.1: that is not a borderline case, it is a case this
    // model was not evaluated on.
    render(
      <WhoGradePanel
        whoGrade={grade4({
          probability_grade_4: 0.55,
          probability_grade_2_3: 0.45,
          reliability: decisiveReliability({
            probability: 0.55,
            calibration_bin: EMPTY_BIN,
          }),
        })}
      />,
    );

    expect(screen.queryByTestId("who-grade-unresolved")).not.toBeInTheDocument();
    expect(screen.getByTestId("who-grade-unverified-band")).toHaveTextContent(
      /never evaluated at this probability/i,
    );
    expect(screen.getByTestId("who-grade-unverified-band")).toHaveTextContent(
      /no evaluation patients in this probability band/i,
    );
  });

  it("does not raise the caution for a band that does have patients", () => {
    render(<WhoGradePanel whoGrade={grade4()} />);

    expect(
      screen.queryByTestId("who-grade-unverified-band"),
    ).not.toBeInTheDocument();
  });

  it("leaves the locked output untouched beside every caution", () => {
    render(
      <WhoGradePanel
        whoGrade={grade4({
          probability_grade_4: 0.55,
          reliability: decisiveReliability({ calibration_bin: EMPTY_BIN }),
        })}
      />,
    );

    expect(screen.getByTestId("who-grade-label")).toHaveTextContent("WHO CNS Grade 4");
    expect(screen.getByTestId("who-grade-probability")).toHaveTextContent("55.0");
  });

  it("never labels the support readout a confidence", () => {
    const panel = renderPanel(grade4());

    expect(
      within(panel).getByTestId("who-grade-reliability").textContent,
    ).not.toMatch(/confiden/i);
  });

  it("renders no support block when the server sent no bin", () => {
    render(
      <WhoGradePanel
        whoGrade={grade4({ reliability: decisiveReliability({ calibration_bin: null }) })}
      />,
    );

    expect(
      screen.queryByTestId("who-grade-calibration-support"),
    ).not.toBeInTheDocument();
    expect(screen.getByTestId("who-grade-operating-point")).toBeInTheDocument();
  });
});
