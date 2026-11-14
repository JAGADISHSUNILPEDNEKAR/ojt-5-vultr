import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { ViewerDisclaimer } from "../viewer/ViewerDisclaimer";
import { NO_RESULT } from "../../lib/provenance";
import { DISCLAIMER_PREFIX, DISCLAIMER_REST, DISPLAY_CALIBRATION_NOTE } from "../../lib/dicomCopy";
import type { DicomStudyView } from "../../lib/api";
import { DicomStudyPanel } from "./DicomStudyPanel";

const refused: DicomStudyView = {
  study_row_id: "study-1",
  case_id: "case-1",
  transport: "upload",
  status: "refused",
  inference_eligible: false,
  error_code: "missing_required_training_contract_parameter",
  error_detail: "SRI24 registration was not run.",
  reader_intervention_possible: false,
  retry_possible: false,
  disclaimer: `${DISCLAIMER_PREFIX}provenance is incomplete. ${DISCLAIMER_REST}`,
  display_calibration_note: DISPLAY_CALIBRATION_NOTE,
  profile: "clinical-dicom-v1",
  profile_version: 1,
  deidentification_profile: "ingest-dicom-v1",
  stages: [
    { name: "resample_1mm", status: "passed" },
    { name: "sri24_registration", status: "unavailable" },
    { name: "input_similarity", status: "not_run" },
  ],
  series: [],
  similarity: { status: "not_run", treated_as_pass: false, source: null },
  job_id: "job-1",
  runs: [],
};

describe("DicomStudyPanel", () => {
  it("does not call a refused study Ready", () => {
    render(<DicomStudyPanel study={refused} />);
    expect(screen.getByTestId("dicom-study-status")).toHaveTextContent("Refused");
    expect(screen.getByTestId("dicom-eligibility")).toHaveTextContent("Not eligible for inference");
    expect(screen.queryByText(/^Ready$/)).toBeNull();
    expect(screen.getByTestId("dicom-disclaimer")).toHaveTextContent(DISCLAIMER_PREFIX.trim());
    expect(screen.getByTestId("dicom-disclaimer")).toHaveTextContent(
      "Preprocessing changes the images the models see.",
    );
    expect(screen.getByTestId("dicom-disclaimer")).toHaveTextContent("incomplete");
    const similarity = screen.getByTestId("stage-input_similarity");
    expect(similarity).toHaveAttribute("data-outcome", "blocked");
    expect(similarity).toHaveAttribute("data-stage-status", "not_run");
    expect(screen.getByTestId("dicom-similarity")).toHaveAttribute("data-outcome", "blocked");
    expect(screen.getByTestId("display-calibration-note")).toHaveTextContent(
      "Grayscale Standard Display Function",
    );
  });
});

describe("ViewerDisclaimer", () => {
  it("states the uncalibrated-display limitation", () => {
    render(<ViewerDisclaimer provenance={NO_RESULT} />);
    expect(screen.getByTestId("display-calibration-note")).toHaveTextContent(DISPLAY_CALIBRATION_NOTE);
  });
});
