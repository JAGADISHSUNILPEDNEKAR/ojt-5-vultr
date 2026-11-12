/**
 * Editing demographic and clinical context.
 *
 * The form distinguishes a blank steroid dose from an entered zero, and it
 * sends only the context endpoint.
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

vi.mock("../../lib/api", () => ({
  saveClinicalContext: vi.fn(),
}));

import { ClinicalContextDialog } from "./ClinicalContextDialog";
import { saveClinicalContext } from "../../lib/api";
import { ApiError, type ClinicalContextResponse } from "../../types/api";

const DISCLAIMER =
  "Entered by a user and displayed for reference. The grade and tumour-type models are image-only: they take no demographic or clinical covariates and did not see any of these values. Nothing on this result is adjusted for them.";

function existing(overrides: Partial<ClinicalContextResponse> = {}): ClinicalContextResponse {
  return {
    clinical_context_id: "ctx-1",
    subject_id: "subject-1",
    age_years: 64,
    sex: "female",
    kps: 80,
    presenting_symptoms: "morning headache",
    baseline_steroid_dose_mg: 4,
    created_at: "2026-03-01T00:00:00Z",
    updated_at: "2026-03-01T00:00:00Z",
    ...overrides,
  };
}

function renderDialog(record: ClinicalContextResponse | null = null) {
  const onSaved = vi.fn();
  const onCancel = vi.fn();
  render(
    <ClinicalContextDialog
      subjectId="subject-1"
      existing={record}
      onCancel={onCancel}
      onSaved={onSaved}
    />,
  );
  return { onSaved, onCancel };
}

describe("ClinicalContextDialog", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(saveClinicalContext).mockResolvedValue({} as never);
  });

  it("saves a complete record and shows the exact disclaimer", async () => {
    const { onSaved } = renderDialog();
    expect(screen.getByTestId("clinical-context-dialog-disclaimer").textContent).toBe(DISCLAIMER);
    expect(screen.getByTestId("clinical-context-edit-state")).toHaveTextContent("No unsaved changes");

    await userEvent.type(screen.getByTestId("clinical-context-age-input"), "64");
    await userEvent.selectOptions(screen.getByTestId("clinical-context-sex-input"), "female");
    await userEvent.type(screen.getByTestId("clinical-context-kps-input"), "80");
    await userEvent.type(screen.getByTestId("clinical-context-symptoms-input"), "seizure,  then headache");
    await userEvent.type(screen.getByTestId("clinical-context-steroid-input"), "4");
    expect(screen.getByTestId("clinical-context-edit-state")).toHaveTextContent("Unsaved changes");

    await userEvent.click(screen.getByRole("button", { name: /save context/i }));

    expect(saveClinicalContext).toHaveBeenCalledWith("subject-1", {
      age_years: 64,
      sex: "female",
      kps: 80,
      presenting_symptoms: "seizure,  then headache",
      baseline_steroid_dose_mg: 4,
    });
    expect(onSaved).toHaveBeenCalledOnce();
  });

  it("sends null for a blank steroid dose and zero only when zero was typed", async () => {
    const { onSaved } = renderDialog();
    await userEvent.click(screen.getByRole("button", { name: /save context/i }));
    expect(saveClinicalContext).toHaveBeenCalledWith(
      "subject-1",
      expect.objectContaining({ baseline_steroid_dose_mg: null, age_years: null, sex: null }),
    );

    vi.mocked(saveClinicalContext).mockClear();
    await userEvent.type(screen.getByTestId("clinical-context-steroid-input"), "0");
    await userEvent.click(screen.getByRole("button", { name: /save context/i }));
    expect(saveClinicalContext).toHaveBeenLastCalledWith(
      "subject-1",
      expect.objectContaining({ baseline_steroid_dose_mg: 0 }),
    );
    expect(onSaved).toHaveBeenCalled();
  });

  it("stores unknown sex as unknown and keeps the other saved fields in the form", async () => {
    renderDialog(existing());
    expect(screen.getByTestId("clinical-context-age-input")).toHaveValue("64");
    expect(screen.getByTestId("clinical-context-steroid-input")).toHaveValue("4");
    await userEvent.selectOptions(screen.getByTestId("clinical-context-sex-input"), "unknown");
    expect(screen.getByTestId("clinical-context-edit-state")).toHaveTextContent("Unsaved changes");
    await userEvent.click(screen.getByRole("button", { name: /save context/i }));
    expect(saveClinicalContext).toHaveBeenCalledWith(
      "subject-1",
      expect.objectContaining({
        age_years: 64,
        sex: "unknown",
        kps: 80,
        presenting_symptoms: "morning headache",
        baseline_steroid_dose_mg: 4,
      }),
    );
  });

  it("rejects an invalid KPS and a negative dose without calling the API", async () => {
    renderDialog();
    await userEvent.type(screen.getByTestId("clinical-context-kps-input"), "15");
    await userEvent.click(screen.getByRole("button", { name: /save context/i }));
    expect(screen.getByRole("alert")).toHaveTextContent(/steps of 10|0, 10, 20/i);
    expect(saveClinicalContext).not.toHaveBeenCalled();

    await userEvent.clear(screen.getByTestId("clinical-context-kps-input"));
    await userEvent.type(screen.getByTestId("clinical-context-steroid-input"), "-1");
    await userEvent.click(screen.getByRole("button", { name: /save context/i }));
    expect(screen.getByRole("alert")).toHaveTextContent(/not saved as zero|zero or greater/i);
    expect(saveClinicalContext).not.toHaveBeenCalled();
  });

  it("shows a save failure and does not report success", async () => {
    vi.mocked(saveClinicalContext).mockRejectedValue(
      new ApiError("Request validation failed.", 422, "validation_error"),
    );
    const { onSaved } = renderDialog();
    await userEvent.type(screen.getByTestId("clinical-context-age-input"), "200");
    await userEvent.click(screen.getByRole("button", { name: /save context/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/not clamped|0 to 130/i);
    expect(saveClinicalContext).not.toHaveBeenCalled();
    expect(onSaved).not.toHaveBeenCalled();
  });

  it("shows the server error when the save is rejected", async () => {
    vi.mocked(saveClinicalContext).mockRejectedValue(
      new ApiError("Request validation failed.", 422, "validation_error"),
    );
    const { onSaved } = renderDialog();
    await userEvent.type(screen.getByTestId("clinical-context-age-input"), "40");
    await userEvent.click(screen.getByRole("button", { name: /save context/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Request validation failed.");
    expect(onSaved).not.toHaveBeenCalled();
  });
});
