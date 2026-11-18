import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";

import { DISCLAIMER_PREFIX, DISCLAIMER_REST, DISPLAY_CALIBRATION_NOTE } from "../../lib/dicomCopy";
import type { DicomStudyView } from "../../lib/api";
import { DicomStudyPanel } from "./DicomStudyPanel";

const LABEL = "Research Demonstration — Not Clinically Validated";

const base: DicomStudyView = {
  study_row_id: "study-2",
  case_id: "case-2",
  transport: "upload",
  status: "preprocessed",
  inference_eligible: true,
  error_code: null,
  error_detail: null,
  reader_intervention_possible: false,
  retry_possible: false,
  disclaimer: `${DISCLAIMER_PREFIX}clinical-dicom-v2. ${DISCLAIMER_REST}`,
  display_calibration_note: DISPLAY_CALIBRATION_NOTE,
  profile: "clinical-dicom-v1",
  profile_version: 1,
  deidentification_profile: "ingest-dicom-v1",
  stages: [{ name: "contract_validation", status: "passed" }],
  series: [],
  similarity: { status: "within_reference", treated_as_pass: false, source: "preprocessed_model_inputs" },
  job_id: "job-pre",
  runs: [],
  handoff: {
    ok: true,
    mode: "research_demo",
    label: LABEL,
    note: "Accuracy on converted studies has not been externally validated.",
    channel_order: ["t1", "t1ce", "t2", "flair"],
    inputs_sha256: {},
    inference_source: "pytorch",
    model_version: "v1",
    display_space: "SRI24 model-input grid (240x240x155, 1 mm, LPS)",
    recorded_at: "2026-11-18T00:00:00Z",
    problems: [],
  },
  prediction: { job_id: "job-seg", status: "RUNNING", error_code: null },
};

function renderPanel(study: DicomStudyView) {
  return render(
    <MemoryRouter>
      <DicomStudyPanel study={study} />
    </MemoryRouter>,
  );
}

describe("DICOM research-demo handoff", () => {
  it("labels the run and does not offer a result before segmentation completes", () => {
    renderPanel(base);
    expect(screen.getByTestId("dicom-handoff")).toHaveTextContent(LABEL);
    expect(screen.getByTestId("dicom-prediction-status")).toHaveTextContent("Segmentation running");
    expect(screen.queryByTestId("dicom-open-result")).toBeNull();
    expect(screen.queryByText(/^Ready$/)).toBeNull();
  });

  it("links to the shared results page only when the PREDICT job completed", () => {
    renderPanel({ ...base, prediction: { job_id: "job-seg", status: "COMPLETED", error_code: null } });
    expect(screen.getByTestId("dicom-open-result")).toHaveAttribute("href", "/app/cases/case-2/jobs/job-seg");
  });

  it("shows a failed segmentation with its reason and no link", () => {
    renderPanel({ ...base, prediction: { job_id: "job-seg", status: "FAILED", error_code: "INFERENCE_FAILED" } });
    expect(screen.getByTestId("dicom-prediction-status")).toHaveTextContent("Segmentation failed");
    expect(screen.getByText("INFERENCE_FAILED")).toBeInTheDocument();
    expect(screen.queryByTestId("dicom-open-result")).toBeNull();
  });

  it("shows a refused handoff with its problems and no prediction", () => {
    renderPanel({
      ...base,
      status: "refused",
      inference_eligible: false,
      error_code: "dicom_inference_handoff_failed",
      handoff: { ...base.handoff!, ok: false, problems: ["model_input_sha256_mismatch:flair"] },
      prediction: null,
    });
    expect(screen.getByTestId("dicom-handoff")).toHaveAttribute("data-handoff-ok", "no");
    expect(screen.getByTestId("dicom-handoff-problems")).toHaveTextContent("model_input_sha256_mismatch:flair");
    expect(screen.getByTestId("dicom-eligibility")).toHaveTextContent("Not eligible for inference");
    expect(screen.queryByTestId("dicom-prediction")).toBeNull();
  });
});
