/**
 * Demographic and clinical context, as displayed.
 *
 * A blank field is "Not recorded". An entered zero stays zero. The §7.10
 * sentence is shown in full, including when nothing has been saved.
 */

import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ClinicalContextPanel } from "./ClinicalContextPanel";
import type { ClinicalContextResponse, ClinicalContextView } from "../../types/api";

const DISCLAIMER =
  "Entered by a user and displayed for reference. The grade and tumour-type models are image-only: they take no demographic or clinical covariates and did not see any of these values. Nothing on this result is adjusted for them.";

function record(overrides: Partial<ClinicalContextResponse> = {}): ClinicalContextResponse {
  return {
    clinical_context_id: "ctx-1",
    subject_id: "subject-1",
    age_years: null,
    sex: null,
    kps: null,
    presenting_symptoms: null,
    baseline_steroid_dose_mg: null,
    created_at: "2026-03-01T00:00:00Z",
    updated_at: "2026-03-01T00:00:00Z",
    ...overrides,
  };
}

function view(context: ClinicalContextResponse | null, hasRecord = context != null): ClinicalContextView {
  return {
    has_record: hasRecord,
    context,
    disclaimer: DISCLAIMER,
    age_unit: "years",
    steroid_dose_unit: "mg/day dexamethasone-equivalent",
  };
}

describe("ClinicalContextPanel", () => {
  it("shows the exact §7.10 disclaimer when no record exists", () => {
    render(<ClinicalContextPanel view={view(null, false)} />);

    expect(screen.getByRole("heading", { name: "Demographic and Clinical Context" })).toBeInTheDocument();
    expect(screen.getByTestId("clinical-context-panel")).toHaveAttribute("data-state", "absent");
    expect(screen.getByTestId("clinical-context-disclaimer").textContent).toBe(DISCLAIMER);
    expect(screen.getByTestId("clinical-context-empty")).toHaveTextContent(/no context record has been saved/i);
    expect(screen.getByTestId("clinical-context-age")).toHaveTextContent("Not recorded");
    expect(screen.getByTestId("clinical-context-steroid")).toHaveAttribute("data-missing", "true");
    expect(screen.getByTestId("clinical-context-steroid-unit")).toHaveTextContent(
      "mg/day dexamethasone-equivalent",
    );
    expect(screen.getByTestId("clinical-context-source")).toHaveTextContent(/not a model finding/i);
  });

  it("renders a partial record without turning blanks into zero", () => {
    render(
      <ClinicalContextPanel
        view={view(record({ age_years: 71, presenting_symptoms: "seizure,  then headache" }))}
      />,
    );

    expect(screen.getByTestId("clinical-context-panel")).toHaveAttribute("data-state", "partial");
    expect(screen.getByTestId("clinical-context-age")).toHaveTextContent("71");
    expect(screen.getByTestId("clinical-context-sex")).toHaveTextContent("Not recorded");
    expect(screen.getByTestId("clinical-context-kps")).toHaveTextContent("Not recorded");
    expect(screen.getByTestId("clinical-context-symptoms").textContent).toBe("seizure,  then headache");
    expect(screen.getByTestId("clinical-context-steroid")).toHaveAttribute("data-missing", "true");
    expect(screen.getByTestId("clinical-context-steroid").textContent).not.toMatch(/^0/);
    expect(screen.getByTestId("clinical-context-disclaimer").textContent).toBe(DISCLAIMER);
  });

  it("renders a complete record, including an explicit unknown sex and a zero dose", () => {
    render(
      <ClinicalContextPanel
        view={view(
          record({
            age_years: 64,
            sex: "unknown",
            kps: 80,
            presenting_symptoms: "morning headache",
            baseline_steroid_dose_mg: 0,
          }),
        )}
      />,
    );

    expect(screen.getByTestId("clinical-context-panel")).toHaveAttribute("data-state", "complete");
    expect(screen.getByTestId("clinical-context-sex")).toHaveTextContent("Unknown");
    expect(screen.getByTestId("clinical-context-sex")).toHaveAttribute("data-value", "unknown");
    expect(screen.getByTestId("clinical-context-kps")).toHaveTextContent("80");
    expect(screen.getByTestId("clinical-context-steroid")).toHaveAttribute("data-missing", "false");
    expect(screen.getByTestId("clinical-context-steroid")).toHaveTextContent("0");
    expect(screen.getByTestId("clinical-context-panel").textContent).not.toMatch(
      /adjusted grade|age-adjusted|clinical risk/i,
    );
  });

  it("keeps a saved blank record distinct from no record, and shows loading and failure", async () => {
    const { rerender } = render(<ClinicalContextPanel view={view(record(), true)} savedNotice />);
    expect(screen.getByTestId("clinical-context-panel")).toHaveAttribute("data-state", "blank");
    expect(screen.queryByTestId("clinical-context-empty")).not.toBeInTheDocument();
    expect(screen.getByTestId("clinical-context-saved")).toHaveTextContent(/were not changed/i);
    expect(screen.getByTestId("clinical-context-steroid")).toHaveAttribute("data-missing", "true");

    rerender(<ClinicalContextPanel view={null} loading />);
    expect(screen.getByTestId("clinical-context-loading")).toBeInTheDocument();
    expect(screen.getByTestId("clinical-context-disclaimer").textContent).toBe(DISCLAIMER);

    const onRetry = vi.fn();
    rerender(<ClinicalContextPanel view={null} error="Could not load the record." onRetry={onRetry} />);
    expect(screen.getByRole("alert")).toHaveTextContent("Could not load the record.");
    expect(screen.getByTestId("clinical-context-disclaimer").textContent).toBe(DISCLAIMER);
    await userEvent.click(screen.getByRole("button", { name: /try again/i }));
    expect(onRetry).toHaveBeenCalledOnce();
  });

  it("says when the study is not linked to a subject", () => {
    render(<ClinicalContextPanel view={null} unlinked />);
    expect(screen.getByTestId("clinical-context-unlinked")).toHaveTextContent(/not linked to a subject/i);
    expect(screen.getByTestId("clinical-context-disclaimer").textContent).toBe(DISCLAIMER);
    expect(screen.queryByRole("button", { name: /record context/i })).not.toBeInTheDocument();
  });
});
