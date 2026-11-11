/**
 * RanoPanel tests.
 *
 * The case that matters most is the withheld one. When the backend returns
 * `category: "not_evaluable"` with a `provisional_category` of "PD", the chip
 * must read as *suspected and unconfirmed* — never as a bare "Progression", and
 * never as nothing. Both failure directions are asserted.
 */

import { describe, expect, it, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { RanoPanel } from "./RanoPanel";
import { ranoDisclaimer } from "../../lib/ranoDisclaimer";
import { T2_FLAIR_CAVEAT } from "../../lib/structuredFindings";
import {
  CALCULATOR_NOTE,
  CRITERIA_VERSION,
  ranoAssessment,
  ranoSeries,
  withheldProgressionSeries,
} from "../../test/timelineFixtures";
import { RANO_2_VERSION, RANO_LGG_VERSION } from "../../types/api";

describe("RanoPanel", () => {
  it("names the criteria version it applied", () => {
    render(<RanoPanel rano={ranoSeries()} />);

    expect(screen.getByTestId("criteria-version")).toHaveTextContent(CRITERIA_VERSION);
  });

  it("shows the section 7.9 disclaimer without paraphrasing it", () => {
    render(<RanoPanel rano={ranoSeries()} />);

    expect(screen.getByTestId("rano-disclaimer")).toHaveTextContent(
      ranoDisclaimer(CRITERIA_VERSION),
    );
    expect(screen.getByTestId("rano-disclaimer")).toHaveTextContent(
      /not a model prediction and not a response assessment/,
    );
    expect(screen.getByTestId("rano-disclaimer")).toHaveTextContent(/never recategorised/);
  });

  it("states that it is a calculator over entered criteria", () => {
    render(<RanoPanel rano={ranoSeries()} />);

    expect(screen.getByTestId("calculator-note")).toHaveTextContent(CALCULATOR_NOTE);
  });

  it("shows an asserted category as itself", () => {
    render(<RanoPanel rano={ranoSeries()} />);

    const chip = screen.getByTestId("rano-chip-case-followup");
    expect(chip).toHaveAttribute("data-category", "PR");
    expect(chip).toHaveTextContent("Partial response");
  });

  it("marks an unconfirmed response as unconfirmed rather than settled", () => {
    render(<RanoPanel rano={ranoSeries()} />);

    // A response must hold for four weeks; nothing later exists yet.
    expect(screen.getByTestId("rano-chip-case-followup")).toHaveTextContent("(unconfirmed)");
  });

  it("renders a withheld progression as suspected and not confirmed", () => {
    render(<RanoPanel rano={withheldProgressionSeries()} />);

    const chip = screen.getByTestId("rano-chip-case-followup");
    expect(chip).toHaveAttribute("data-category", "not_evaluable");
    expect(chip).toHaveAttribute("data-provisional", "PD");
    expect(chip).toHaveTextContent(/progression suspected — not confirmed/i);
  });

  it("never renders a withheld progression as a bare asserted category", () => {
    render(<RanoPanel rano={withheldProgressionSeries()} />);

    const chip = screen.getByTestId("rano-chip-case-followup");
    // The two failure directions: asserting it, or hiding it entirely.
    expect(chip.textContent).not.toBe("Progression");
    expect(chip).toHaveTextContent(/suspected/i);
  });

  it("says when a study is inside the post-radiotherapy window", () => {
    render(<RanoPanel rano={withheldProgressionSeries()} />);

    expect(screen.getByTestId("post-rt-case-followup")).toHaveTextContent(
      /within 12 weeks of the end of radiotherapy/i,
    );
  });

  it("labels a retrospective pseudoprogression", () => {
    const series = withheldProgressionSeries();
    series.assessments[1]!.pseudoprogression = true;
    series.assessments[1]!.confirmed = false;
    render(<RanoPanel rano={series} />);

    expect(screen.getByTestId("pseudoprogression-case-followup")).toHaveTextContent(
      /retrospectively pseudoprogression/i,
    );
  });

  it("marks a response that did not hold as not sustained", () => {
    const series = ranoSeries();
    series.assessments[1]!.confirmed = false;
    render(<RanoPanel rano={series} />);

    expect(screen.getByTestId("rano-chip-case-followup")).toHaveTextContent("(not sustained)");
  });

  it("shows both comparison bases, because they differ by category", () => {
    render(<RanoPanel rano={ranoSeries()} />);

    const entry = within(screen.getByTestId("rano-entry-case-followup"));
    // Progression is measured from the nadir, a partial response from baseline.
    expect(entry.getByText("vs baseline")).toBeInTheDocument();
    expect(entry.getByText("vs nadir")).toBeInTheDocument();
    // Both read -60% here because the baseline IS the nadir in this series;
    // that they are shown separately is the point.
    expect(entry.getAllByText("-60.0%")).toHaveLength(2);
  });

  it("marks the baseline study", () => {
    render(<RanoPanel rano={ranoSeries()} />);

    expect(
      within(screen.getByTestId("rano-entry-case-baseline")).getByText("Baseline"),
    ).toBeInTheDocument();
  });

  it("renders every reason the backend gave", () => {
    const series = ranoSeries();
    series.assessments[1]!.reasons = ["First reason given.", "Second reason given."];
    render(<RanoPanel rano={series} />);

    const entry = within(screen.getByTestId("rano-entry-case-followup"));
    expect(entry.getByText("First reason given.")).toBeInTheDocument();
    expect(entry.getByText("Second reason given.")).toBeInTheDocument();
  });

  it("explains why undated studies were excluded", () => {
    render(
      <RanoPanel
        rano={ranoSeries({ excluded_undated_case_ids: ["case-undated"] })}
      />,
    );

    expect(screen.getByTestId("rano-exclusions")).toHaveTextContent(
      /excluded for having no acquisition date/i,
    );
  });

  it("offers to enter criteria for a dated study that has none", async () => {
    const onEdit = vi.fn();
    render(
      <RanoPanel
        rano={ranoSeries({ missing_assessment_case_ids: ["case-bare1234"] })}
        onEdit={onEdit}
      />,
    );

    await userEvent.click(screen.getByTestId("enter-criteria-case-bare1234"));

    expect(onEdit).toHaveBeenCalledWith("case-bare1234");
  });

  it("opens the editor for an assessed study", async () => {
    const onEdit = vi.fn();
    render(<RanoPanel rano={ranoSeries()} onEdit={onEdit} />);

    const entry = within(screen.getByTestId("rano-entry-case-followup"));
    await userEvent.click(entry.getByRole("button", { name: /edit criteria/i }));

    expect(onEdit).toHaveBeenCalledWith("case-followup");
  });

  it("invites entry when nothing has been assessed", () => {
    render(<RanoPanel rano={ranoSeries({ assessments: [] })} />);

    expect(screen.getByText(/nothing to assess yet/i)).toBeInTheDocument();
    // The phrase also appears in the calculator note, so scope to the prompt.
    expect(
      screen.getByText(/needs at least one dated study with entered\s+criteria/i),
    ).toBeInTheDocument();
  });

  it("shows no edit controls when editing is not offered", () => {
    render(<RanoPanel rano={ranoSeries()} />);

    expect(screen.queryByRole("button", { name: /edit criteria/i })).not.toBeInTheDocument();
  });

  it("surfaces an automated-extent disclaimer from the backend's reasons", () => {
    const series = ranoSeries();
    series.assessments[1]!.measurement_source = "automated_extent";
    series.assessments[1]!.reasons = [
      "The measurement for this study is this application's automated mask extent, " +
        "not a reader-drawn RANO measurement.",
    ];
    render(<RanoPanel rano={series} />);

    expect(screen.getByText(/not a reader-drawn RANO measurement/i)).toBeInTheDocument();
  });

  it("shows both criteria versions when they disagree and does not pick one", async () => {
    const followup2010 = ranoAssessment({
      case_id: "case-followup",
      study_date: "2026-06-01",
      timepoint_label: "follow-up",
      category: "PR",
      is_baseline: false,
      spd_mm2: 600,
      percent_change_from_baseline: -70,
      percent_change_from_nadir: -40,
      reasons: ["Partial response under RANO 2010."],
    });
    const followup2 = ranoAssessment({
      case_id: "case-followup",
      study_date: "2026-06-01",
      timepoint_label: "follow-up",
      category: "SD",
      is_baseline: false,
      criteria_version: RANO_2_VERSION,
      spd_mm2: 600,
      percent_change_from_baseline: -40,
      percent_change_from_nadir: -40,
      reasons: ["Stable disease under RANO 2.0."],
    });
    const onEdit = vi.fn();
    render(
      <RanoPanel
        onEdit={onEdit}
        rano={ranoSeries({
          criteria_sets: [
            {
              criteria_version: CRITERIA_VERSION,
              assessments: [followup2010],
              excluded_undated_case_ids: [],
              missing_assessment_case_ids: [],
              calculator_note: CALCULATOR_NOTE,
              limitations: [],
            },
            {
              criteria_version: RANO_2_VERSION,
              assessments: [followup2],
              excluded_undated_case_ids: [],
              missing_assessment_case_ids: [],
              calculator_note: "RANO 2.0 subset.",
              limitations: ["Volumetric thresholds are not applied."],
            },
          ],
        })}
      />,
    );

    const entry = within(screen.getByTestId("rano-entry-case-followup"));
    expect(screen.getByTestId("rano-disagreement-case-followup")).toHaveTextContent(
      /both are shown/i,
    );
    expect(entry.getByTestId("rano-chip-case-followup-rano-2010-high-grade-glioma")).toHaveTextContent(
      "Partial response",
    );
    expect(entry.getByTestId("rano-chip-case-followup-rano-2-0-2023")).toHaveTextContent(
      "Stable disease",
    );
    expect(screen.queryByText(/preferred/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/winner/i)).not.toBeInTheDocument();
    expect(screen.getByTestId("ne-caveat-case-followup")).toHaveTextContent(T2_FLAIR_CAVEAT);
    expect(screen.getByTestId("rano-2-limitations")).toHaveTextContent(
      /volumetric thresholds are not applied/i,
    );
    expect(screen.getByTestId("rano-disclaimer")).toHaveTextContent(
      ranoDisclaimer(`${CRITERIA_VERSION} and ${RANO_2_VERSION}`),
    );

    await userEvent.click(
      entry.getByRole("button", { name: /edit RANO 2.0 \(2023\) criteria/i }),
    );
    expect(onEdit).toHaveBeenCalledWith("case-followup", RANO_2_VERSION);
  });

  it("says when one criteria version has not been entered", () => {
    render(
      <RanoPanel
        rano={ranoSeries({
          criteria_sets: [
            {
              criteria_version: CRITERIA_VERSION,
              assessments: [
                ranoAssessment({
                  case_id: "case-followup",
                  study_date: "2026-06-01",
                  category: "SD",
                  is_baseline: false,
                }),
              ],
              excluded_undated_case_ids: [],
              missing_assessment_case_ids: [],
              calculator_note: CALCULATOR_NOTE,
              limitations: [],
            },
            {
              criteria_version: RANO_2_VERSION,
              assessments: [],
              excluded_undated_case_ids: [],
              missing_assessment_case_ids: ["case-followup"],
              calculator_note: "RANO 2.0 subset.",
              limitations: [],
            },
          ],
        })}
      />,
    );

    expect(screen.getByTestId("rano-chip-case-followup-rano-2010-high-grade-glioma")).toHaveAttribute(
      "data-category",
      "SD",
    );
    expect(screen.getByTestId("rano-missing-rano-2-0-2023-case-followup")).toHaveTextContent(
      /no RANO 2.0 \(2023\) assessment has been entered/i,
    );
    expect(screen.queryByTestId("rano-disagreement-case-followup")).not.toBeInTheDocument();
  });

  it("shows RANO-LGG beside the other criteria sets without choosing one", () => {
    render(
      <RanoPanel
        rano={ranoSeries({
          criteria_sets: [
            {
              criteria_version: CRITERIA_VERSION,
              assessments: [
                ranoAssessment({
                  case_id: "case-followup",
                  study_date: "2026-06-01",
                  category: "SD",
                  is_baseline: false,
                  spd_mm2: 900,
                }),
              ],
              excluded_undated_case_ids: [],
              missing_assessment_case_ids: [],
              calculator_note: CALCULATOR_NOTE,
              limitations: [],
            },
            {
              criteria_version: RANO_2_VERSION,
              assessments: [],
              excluded_undated_case_ids: [],
              missing_assessment_case_ids: ["case-followup"],
              calculator_note: "RANO 2.0 subset.",
              limitations: ["Volumetric thresholds are not applied."],
            },
            {
              criteria_version: RANO_LGG_VERSION,
              assessments: [
                ranoAssessment({
                  case_id: "case-followup",
                  study_date: "2026-06-01",
                  category: "MR",
                  is_baseline: false,
                  criteria_version: RANO_LGG_VERSION,
                  spd_mm2: 700,
                  measurement_basis: "reader_entered_t2_flair_product",
                  reasons: ["Minor response from the reader-entered T2/FLAIR product."],
                }),
              ],
              excluded_undated_case_ids: [],
              missing_assessment_case_ids: [],
              calculator_note: "RANO-LGG subset.",
              limitations: ["A physiologic corticosteroid replacement dose is not distinguished."],
            },
          ],
        })}
      />,
    );

    expect(screen.getByTestId("rano-disagreement-case-followup")).toHaveTextContent(/both are shown/i);
    expect(screen.getByTestId("rano-chip-case-followup-rano-lgg-2011")).toHaveTextContent(
      "Minor response",
    );
    expect(screen.getByTestId("rano-missing-rano-2-0-2023-case-followup")).toBeInTheDocument();
    expect(screen.getByTestId("lgg-product-case-followup")).toHaveTextContent("700 mm²");
    expect(screen.getByTestId("lgg-caveat-case-followup")).toHaveTextContent(T2_FLAIR_CAVEAT);
    expect(screen.getByTestId("lgg-caveat-case-followup")).toHaveTextContent(
      /not the automated NE measurement/i,
    );
    expect(screen.getByTestId("rano-lgg-intro")).toHaveTextContent(/WHO grade does not/i);
    expect(screen.getByTestId("limitations-rano-lgg-2011")).toHaveTextContent(
      /physiologic corticosteroid/i,
    );
    expect(screen.getByTestId("rano-2-limitations")).toHaveTextContent(/volumetric thresholds/i);
    expect(screen.getByTestId("rano-disclaimer")).toHaveTextContent(
      ranoDisclaimer(
        `${CRITERIA_VERSION}, ${RANO_2_VERSION}, and ${RANO_LGG_VERSION}`,
      ),
    );
    expect(screen.queryByText(/recommended criteria/i)).not.toBeInTheDocument();
  });
});
