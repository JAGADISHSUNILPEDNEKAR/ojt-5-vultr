/**
 * The context record beside a result.
 *
 * The component reads the case and the context record. It does not call predict.
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

vi.mock("../../lib/api", () => ({
  fetchCase: vi.fn(),
  fetchClinicalContext: vi.fn(),
  saveClinicalContext: vi.fn(),
  deleteClinicalContext: vi.fn(),
}));

import { ClinicalContextBesideResult } from "./ClinicalContextBesideResult";
import { fetchCase, fetchClinicalContext, saveClinicalContext } from "../../lib/api";
import { ApiError } from "../../types/api";

const DISCLAIMER =
  "Entered by a user and displayed for reference. The grade and tumour-type models are image-only: they take no demographic or clinical covariates and did not see any of these values. Nothing on this result is adjusted for them.";

describe("ClinicalContextBesideResult", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("works when the study has no subject and still shows the disclaimer", async () => {
    vi.mocked(fetchCase).mockResolvedValue({ subject_id: null } as never);
    render(<ClinicalContextBesideResult caseId="case-1" />);

    expect(await screen.findByTestId("clinical-context-unlinked")).toBeInTheDocument();
    expect(screen.getByTestId("clinical-context-disclaimer").textContent).toBe(DISCLAIMER);
    expect(fetchClinicalContext).not.toHaveBeenCalled();
  });

  it("shows a missing record without blocking, and reloads the saved values", async () => {
    vi.mocked(fetchCase).mockResolvedValue({ subject_id: "subject-1" } as never);
    vi.mocked(fetchClinicalContext).mockResolvedValue({
      has_record: false,
      context: null,
      disclaimer: DISCLAIMER,
      age_unit: "years",
      steroid_dose_unit: "mg/day dexamethasone-equivalent",
    });
    render(<ClinicalContextBesideResult caseId="case-1" />);

    expect(await screen.findByTestId("clinical-context-empty")).toBeInTheDocument();
    expect(screen.getByTestId("clinical-context-age")).toHaveTextContent("Not recorded");

    vi.mocked(saveClinicalContext).mockResolvedValue({
      has_record: true,
      context: {
        clinical_context_id: "ctx-1",
        subject_id: "subject-1",
        age_years: 70,
        sex: null,
        kps: null,
        presenting_symptoms: null,
        baseline_steroid_dose_mg: null,
        created_at: "2026-03-01T00:00:00Z",
        updated_at: "2026-03-02T00:00:00Z",
      },
      disclaimer: DISCLAIMER,
      age_unit: "years",
      steroid_dose_unit: "mg/day dexamethasone-equivalent",
    });
    vi.mocked(fetchClinicalContext).mockResolvedValue({
      has_record: true,
      context: {
        clinical_context_id: "ctx-1",
        subject_id: "subject-1",
        age_years: 70,
        sex: null,
        kps: null,
        presenting_symptoms: null,
        baseline_steroid_dose_mg: null,
        created_at: "2026-03-01T00:00:00Z",
        updated_at: "2026-03-02T00:00:00Z",
      },
      disclaimer: DISCLAIMER,
      age_unit: "years",
      steroid_dose_unit: "mg/day dexamethasone-equivalent",
    });

    await userEvent.click(screen.getByRole("button", { name: /record context/i }));
    await userEvent.type(screen.getByTestId("clinical-context-age-input"), "70");
    await userEvent.click(screen.getByRole("button", { name: /save context/i }));

    expect(await screen.findByTestId("clinical-context-saved")).toBeInTheDocument();
    expect(screen.getByTestId("clinical-context-age")).toHaveTextContent("70");
    expect(screen.getByTestId("clinical-context-kps")).toHaveTextContent("Not recorded");
    expect(saveClinicalContext).toHaveBeenCalledWith(
      "subject-1",
      expect.objectContaining({ age_years: 70, baseline_steroid_dose_mg: null }),
    );
  });

  it("shows a load failure and still shows the disclaimer", async () => {
    vi.mocked(fetchCase).mockRejectedValue(new ApiError("No case.", 404, "CASE_NOT_FOUND"));
    render(<ClinicalContextBesideResult caseId="case-1" />);
    expect(await screen.findByRole("alert")).toHaveTextContent("No case.");
    expect(screen.getByTestId("clinical-context-disclaimer").textContent).toBe(DISCLAIMER);
  });
});
