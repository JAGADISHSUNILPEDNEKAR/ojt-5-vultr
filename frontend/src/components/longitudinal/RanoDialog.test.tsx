/**
 * RanoDialog tests.
 *
 * The measurement's provenance is the thing that must not be lost: taking the
 * automated extent has to set `measurement_source`, and typing over it has to
 * set it back, or the computed assessment would claim to be a RANO assessment
 * when it is not.
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

vi.mock("../../lib/api", () => ({
  fetchCaseRano: vi.fn(),
  saveCaseRano: vi.fn(),
}));

import { RanoDialog } from "./RanoDialog";
import { fetchCaseRano, saveCaseRano } from "../../lib/api";
import { ranoDisclaimer } from "../../lib/ranoDisclaimer";
import { ApiError, RANO_2010_VERSION, RANO_2_VERSION, RANO_LGG_VERSION } from "../../types/api";

function renderDialog(automatedProductMm2: number | null = null) {
  const onSaved = vi.fn();
  const onCancel = vi.fn();
  render(
    <RanoDialog
      caseId="case-1"
      automatedProductMm2={automatedProductMm2}
      onSaved={onSaved}
      onCancel={onCancel}
    />,
  );
  return { onSaved, onCancel };
}

async function chooseVersion(version: string = RANO_2010_VERSION) {
  await userEvent.selectOptions(await screen.findByLabelText(/criteria version/i), version);
  await waitFor(() => expect(fetchCaseRano).toHaveBeenCalled());
}

describe("RanoDialog", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchCaseRano).mockResolvedValue(null);
    vi.mocked(saveCaseRano).mockResolvedValue({} as never);
  });

  it("asks for the reader's own measurement", async () => {
    renderDialog();

    expect(await screen.findByLabelText(/sum of products/i)).toBeInTheDocument();
    expect(screen.getByText(/on a slice they chose/i)).toBeInTheDocument();
    expect(screen.getByText(/at least 10 mm in both/i)).toBeInTheDocument();
  });

  it("does not preselect a criteria version", async () => {
    renderDialog();

    const select = await screen.findByLabelText(/criteria version/i);
    expect(select).toHaveValue("");
    expect(screen.getByText(/WHO grade does not choose it/i)).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /iRANO/i })).not.toBeInTheDocument();
  });

  it("saves the entered criteria as reader-entered", async () => {
    const { onSaved } = renderDialog();
    await chooseVersion();

    await userEvent.type(screen.getByLabelText(/sum of products/i), "1200");
    await userEvent.type(screen.getByLabelText(/corticosteroid dose/i), "4");
    await userEvent.selectOptions(screen.getByLabelText(/clinical status/i), "worse");
    await userEvent.click(screen.getByRole("button", { name: /save criteria/i }));

    await waitFor(() =>
      expect(saveCaseRano).toHaveBeenCalledWith("case-1", {
        spd_mm2: 1200,
        measurement_source: "reader_entered",
        measurable_disease: true,
        new_lesion: false,
        non_enhancing_progression: false,
        steroid_dose_mg: 4,
        clinical_status: "worse",
        criteria_version: RANO_2010_VERSION,
        clinical_setting: null,
        antiangiogenic_assessment: false,
      }),
    );
    expect(onSaved).toHaveBeenCalled();
  });

  it("records the findings checkboxes", async () => {
    renderDialog();
    await chooseVersion();

    await userEvent.click(await screen.findByLabelText(/a new lesion is present/i));
    await userEvent.click(screen.getByLabelText(/non-enhancing/i));
    await userEvent.click(screen.getByLabelText(/measurable enhancing disease/i));
    await userEvent.click(screen.getByRole("button", { name: /save criteria/i }));

    await waitFor(() =>
      expect(saveCaseRano).toHaveBeenCalledWith(
        "case-1",
        expect.objectContaining({
          new_lesion: true,
          non_enhancing_progression: true,
          measurable_disease: false,
        }),
      ),
    );
  });

  it("marks the measurement as automated when the extent is taken", async () => {
    renderDialog(552);
    await chooseVersion();

    await userEvent.click(await screen.findByTestId("use-automated-extent"));

    // The warning must appear the moment the provenance changes.
    expect(screen.getByTestId("automated-source-warning")).toHaveTextContent(
      /not a reader-drawn RANO measurement/i,
    );
    expect(screen.getByLabelText(/sum of products/i)).toHaveValue(552);

    await userEvent.click(screen.getByRole("button", { name: /save criteria/i }));
    await waitFor(() =>
      expect(saveCaseRano).toHaveBeenCalledWith(
        "case-1",
        expect.objectContaining({ spd_mm2: 552, measurement_source: "automated_extent" }),
      ),
    );
  });

  it("returns the measurement to reader-entered when it is typed over", async () => {
    renderDialog(552);
    await chooseVersion();

    await userEvent.click(screen.getByTestId("use-automated-extent"));
    expect(screen.getByTestId("automated-source-warning")).toBeInTheDocument();

    await userEvent.type(screen.getByLabelText(/sum of products/i), "8");

    // Editing it makes it the reader's number again.
    expect(screen.queryByTestId("automated-source-warning")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /save criteria/i }));
    await waitFor(() =>
      expect(saveCaseRano).toHaveBeenCalledWith(
        "case-1",
        expect.objectContaining({ measurement_source: "reader_entered" }),
      ),
    );
  });

  it("offers no automated option when no extent exists", async () => {
    renderDialog(null);

    await screen.findByLabelText(/sum of products/i);
    expect(screen.queryByTestId("use-automated-extent")).not.toBeInTheDocument();
  });

  it("sends nulls rather than zeroes for blank numbers", async () => {
    renderDialog();
    await chooseVersion();
    await userEvent.click(screen.getByRole("button", { name: /save criteria/i }));

    // A blank measurement is "not measured", not "zero".
    await waitFor(() =>
      expect(saveCaseRano).toHaveBeenCalledWith(
        "case-1",
        expect.objectContaining({ spd_mm2: null, steroid_dose_mg: null }),
      ),
    );
  });

  it("pre-fills existing criteria", async () => {
    vi.mocked(fetchCaseRano).mockResolvedValue({
      case_id: "case-1",
      spd_mm2: 900,
      measurement_source: "reader_entered",
      measurable_disease: true,
      new_lesion: true,
      non_enhancing_progression: false,
      steroid_dose_mg: 2,
      clinical_status: "improved",
      updated_at: "2026-01-01T00:00:00Z",
      criteria_version: RANO_2010_VERSION,
      clinical_setting: null,
      antiangiogenic_assessment: false,
    });
    renderDialog();
    await chooseVersion();

    expect(screen.getByLabelText(/sum of products/i)).toHaveValue(900);
    expect(screen.getByLabelText(/corticosteroid dose/i)).toHaveValue(2);
    expect(screen.getByLabelText(/clinical status/i)).toHaveValue("improved");
    expect(screen.getByLabelText(/a new lesion is present/i)).toBeChecked();
  });

  it("explains what the corticosteroid dose gates", async () => {
    renderDialog();

    await screen.findByLabelText(/corticosteroid dose/i);
    expect(screen.getByText(/stable or increasing\s+dose/i)).toBeInTheDocument();
    expect(screen.getByText(/off\s+corticosteroids/i)).toBeInTheDocument();
  });

  it("surfaces a save failure without reporting success", async () => {
    vi.mocked(saveCaseRano).mockRejectedValue(
      new ApiError("No case exists for the given identifier.", 404, "CASE_NOT_FOUND"),
    );
    const { onSaved } = renderDialog();
    await chooseVersion();

    await userEvent.click(screen.getByRole("button", { name: /save criteria/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/no case exists/i);
    expect(onSaved).not.toHaveBeenCalled();
  });

  it("does not carry typed values across a criteria-version change", async () => {
    renderDialog();
    await chooseVersion(RANO_2010_VERSION);
    await userEvent.type(screen.getByLabelText(/sum of products/i), "1200");

    vi.mocked(fetchCaseRano).mockResolvedValue(null);
    await userEvent.selectOptions(screen.getByLabelText(/criteria version/i), RANO_2_VERSION);

    await waitFor(() =>
      expect(screen.getByLabelText(/sum of products/i)).toHaveValue(null),
    );
    expect(screen.getByTestId("ne-caveat")).toHaveTextContent(/not specific to tumour/i);
    expect(saveCaseRano).not.toHaveBeenCalled();
  });

  it("does not save RANO 2.0 until the reader selects a setting", async () => {
    renderDialog();
    await chooseVersion(RANO_2_VERSION);

    expect(screen.getByRole("button", { name: /save criteria/i })).toBeDisabled();
    await userEvent.click(screen.getByLabelText(/pretreatment baseline/i));
    expect(screen.getByRole("button", { name: /save criteria/i })).toBeEnabled();
  });

  it("starts empty and saves RANO-LGG only after the reader selects it", async () => {
    const { onSaved } = renderDialog(880);
    const select = await screen.findByLabelText(/criteria version/i);
    expect(select).toHaveValue("");
    expect(screen.queryByTestId("rano-lgg-measurement")).not.toBeInTheDocument();

    await chooseVersion(RANO_LGG_VERSION);

    expect(screen.getByTestId("rano-dialog-disclaimer")).toHaveTextContent(
      ranoDisclaimer(RANO_LGG_VERSION),
    );
    expect(screen.getByTestId("lgg-measurement-note")).toHaveTextContent(
      /not the automated NE measurement/i,
    );
    expect(screen.getByTestId("lgg-measurement-note")).toHaveTextContent(
      /WHO grade did not select/i,
    );
    expect(screen.queryByTestId("use-automated-extent")).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/sum of products/i)).not.toBeInTheDocument();

    await userEvent.type(
      screen.getByLabelText(/reader-entered T2\/FLAIR product/i),
      "640",
    );
    await userEvent.selectOptions(screen.getByLabelText(/residual enhancement/i), "no");
    await userEvent.click(screen.getByRole("button", { name: /save criteria/i }));

    await waitFor(() =>
      expect(saveCaseRano).toHaveBeenCalledWith(
        "case-1",
        expect.objectContaining({
          criteria_version: RANO_LGG_VERSION,
          spd_mm2: null,
          t2_flair_spd_mm2: 640,
          measurement_source: "reader_entered",
          residual_enhancement: false,
          steroid_dose_mg: null,
        }),
      ),
    );
    expect(onSaved).toHaveBeenCalled();
  });

  it("does not carry an unsaved RANO-LGG product into RANO 2010", async () => {
    renderDialog();
    await chooseVersion(RANO_LGG_VERSION);
    await userEvent.type(
      screen.getByLabelText(/reader-entered T2\/FLAIR product/i),
      "640",
    );

    vi.mocked(fetchCaseRano).mockResolvedValue(null);
    await userEvent.selectOptions(screen.getByLabelText(/criteria version/i), RANO_2010_VERSION);

    await waitFor(() =>
      expect(screen.getByLabelText(/sum of products/i)).toHaveValue(null),
    );
    expect(screen.queryByTestId("rano-lgg-measurement")).not.toBeInTheDocument();
    expect(saveCaseRano).not.toHaveBeenCalled();
  });
});
