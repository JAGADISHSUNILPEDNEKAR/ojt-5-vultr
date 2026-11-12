import { describe, expect, it, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";

vi.mock("../lib/api", () => ({
  fetchJob: vi.fn(),
  fetchReport: vi.fn(),
  fetchSliceCaptures: vi.fn(),
  fetchSliceCaptureImage: vi.fn(),
  requestReportPdf: vi.fn(),
  fetchCase: vi.fn(async () => ({ subject_id: null, case_id: "case-123" })),
  fetchClinicalContext: vi.fn(),
  saveClinicalContext: vi.fn(),
  deleteClinicalContext: vi.fn(),
}));

import { ReportPage } from "./ReportPage";
import {
  fetchJob,
  fetchReport,
  fetchSliceCaptureImage,
  fetchSliceCaptures,
  requestReportPdf,
} from "../lib/api";
import { ApiError, type JobStatusResponse, type ReportResponse } from "../types/api";
import { REGION_CONFIG } from "../types/viewer";
import { syntheticProvenance } from "../test/provenanceFixtures";
import { unavailableClassification } from "../test/classificationFixtures";
import { belowReference } from "../test/similarityFixtures";
import { CAPTURE_NOTE, capture, captureList } from "../test/captureFixtures";

const CASE_ID = "case-123";
const JOB_ID = "job-456";
const RESULT_ID = "result-789";

function mockJob(): JobStatusResponse {
  return {
    job_id: JOB_ID,
    case_id: CASE_ID,
    job_type: "PREDICT",
    status: "COMPLETED",
    progress: 100,
    inference_source: "mock",
    model_version: null,
    result_id: RESULT_ID,
    error_code: null,
    error_message: null,
    created_at: "2026-01-01T00:00:00Z",
    started_at: "2026-01-01T00:00:01Z",
    completed_at: "2026-01-01T00:00:02Z",
  };
}

function mockReport(): ReportResponse {
  return {
    result_id: RESULT_ID,
    job_id: JOB_ID,
    case_id: CASE_ID,
    status: "COMPLETED",
    measurements: {
      synthetic: true,
      description: "Geometric measurements of the synthetic segmentation mask.",
      voxel_spacing_mm: [1, 1, 1],
      voxel_volume_mm3: 1.0,
      foreground_voxels: 1037,
      foreground_volume_mm3: 1037.0,
      foreground_volume_cm3: 1.037,
      regions: [
        {
          region: "NCR",
          label: 1,
          voxel_count: 202,
          volume_mm3: 202.0,
          volume_cm3: 0.202,
          present: true,
          bounding_box: null,
          centroid_voxel_mm_offset: null,
          centroid_scanner_mm: null,
          extent: null,
        },
      ],
      composites: [
        {
          key: "WT",
          region: "WT (Whole Tumor)",
          labels: [1, 2, 4],
          voxel_count: 1037,
          volume_mm3: 1037.0,
          volume_cm3: 1.037,
          present: true,
          bounding_box: null,
          centroid_voxel_mm_offset: null,
          centroid_scanner_mm: null,
          extent: {
            max_3d_mm: 24.6,
            major_axis_mm: 21.1,
            minor_axis_mm: 15.3,
            bidimensional_product_mm2: 322.8,
            reference_slice_index: 72,
            reference_slice_axis: 2,
          },
        },
        {
          key: "TC",
          region: "TC (Tumor Core)",
          labels: [1, 4],
          voxel_count: 202,
          volume_mm3: 202.0,
          volume_cm3: 0.202,
          present: true,
          bounding_box: null,
          centroid_voxel_mm_offset: null,
          centroid_scanner_mm: null,
          extent: {
            max_3d_mm: 11.2,
            major_axis_mm: 9.8,
            minor_axis_mm: 7.1,
            bidimensional_product_mm2: 69.6,
            reference_slice_index: 72,
            reference_slice_axis: 2,
          },
        },
        {
          key: "ET",
          region: "ET (Enhancing Tumor)",
          labels: [4],
          voxel_count: 0,
          volume_mm3: 0.0,
          volume_cm3: 0.0,
          present: false,
          bounding_box: null,
          centroid_voxel_mm_offset: null,
          centroid_scanner_mm: null,
          extent: null,
        },
      ],
      derived: {
        enhancing_tumor_present: false,
        necrotic_fraction_of_core: 1.0,
        edema_to_core_ratio: 0.0,
      },
    },
    evaluation: {
        available: true,
        ground_truth_available: true,
        per_class: [
            { class_name: "NCR", label: 1, dice: { value: 0.95, both_empty: false }, hd95: { value_mm: 1.5, defined: true, reason: null } }
        ],
        mean_dice: { value: 0.95, both_empty: false },
        mean_hd95: { value_mm: 1.5, defined: true, reason: null },
        per_composite: [
            { key: "WT", class_name: "WT (Whole Tumor)", labels: [1, 2, 4], dice: { value: 0.93, both_empty: false }, hd95: { value_mm: 1.2, defined: true, reason: null } },
            { key: "TC", class_name: "TC (Tumor Core)", labels: [1, 4], dice: { value: 0.91, both_empty: false }, hd95: { value_mm: 1.8, defined: true, reason: null } },
            { key: "ET", class_name: "ET (Enhancing Tumor)", labels: [4], dice: { value: 1.0, both_empty: true }, hd95: { value_mm: 0.0, defined: true, reason: "both_empty" } },
        ],
        mean_composite_dice: { value: 0.92, both_empty: false },
        mean_composite_hd95: { value_mm: 1.0, defined: true, reason: null },
    },
    classification: unavailableClassification(),
    input_similarity: belowReference(),
    provenance: syntheticProvenance(CASE_ID, JOB_ID, {
        model_version: "v1.0",
        checkpoint_id: "ckpt-1",
        description: "Test report",
    }),
    created_at: "2026-01-01T00:00:02Z",
  };
}

function renderReport() {
  return render(
    <MemoryRouter initialEntries={[`/cases/${CASE_ID}/jobs/${JOB_ID}/report`]}>
      <Routes>
        <Route path="/cases/:caseId/jobs/:jobId/report" element={<ReportPage />} />
      </Routes>
    </MemoryRouter>
  );
}

function storedCaptures() {
  return captureList([
    capture({
      capture_id: "cap-axial",
      result_id: RESULT_ID,
      case_id: CASE_ID,
      modality: "t1ce",
      plane: "axial",
      slice_index: 40,
    }),
    capture({
      capture_id: "cap-coronal",
      result_id: RESULT_ID,
      case_id: CASE_ID,
      modality: "flair",
      plane: "coronal",
      slice_index: 12,
      provenance_verdict: "synthetic",
    }),
  ]);
}

describe("ReportPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchSliceCaptures).mockResolvedValue(captureList([]));
    vi.mocked(fetchSliceCaptureImage).mockResolvedValue(new Blob(["png"]));
  });

  it("renders the report data successfully", async () => {
    vi.mocked(fetchJob).mockResolvedValue(mockJob());
    vi.mocked(fetchReport).mockResolvedValue(mockReport());
    
    renderReport();

    // Verify header
    expect(await screen.findByText("Segmentation Report")).toBeInTheDocument();
    
    // Verify provenance
    expect(screen.getByText("mock")).toBeInTheDocument();
    expect(screen.getByText("v1.0")).toBeInTheDocument();
    expect(screen.getByText("Synthetic")).toBeInTheDocument();
    expect(screen.getByText("ckpt-1")).toBeInTheDocument();

    // Verify measurements
    expect(screen.getByRole("heading", { name: /quantitative measurements/i })).toBeInTheDocument();
    // With no enhancing region, the tumour core equals NCR, so both volumes
    // appear twice on the page. Each assertion names the table it means.
    const perLabel = within(screen.getByTestId("per-label-measurements"));
    expect(perLabel.getByText("0.20")).toBeInTheDocument(); // NCR cm3
    expect(perLabel.getByText("1.04")).toBeInTheDocument(); // Foreground cm3

    // Verify evaluation
    expect(screen.getByRole("heading", { name: /evaluation metrics/i })).toBeInTheDocument();
    expect(screen.getAllByText("0.9500")).toHaveLength(2);
    expect(screen.getAllByText("1.50")).toHaveLength(2);
  });

  it("handles missing job result", async () => {
    vi.mocked(fetchJob).mockResolvedValue({ ...mockJob(), result_id: null });
    renderReport();

    expect(await screen.findByText("Error loading report")).toBeInTheDocument();
    expect(screen.getByText("No result available for this job yet.")).toBeInTheDocument();
  });

  it("handles api errors", async () => {
    vi.mocked(fetchJob).mockRejectedValue(new ApiError("Not found", 404, "JOB_NOT_FOUND"));
    renderReport();

    expect(await screen.findByText("Error loading report")).toBeInTheDocument();
    expect(screen.getByText("Not found")).toBeInTheDocument();
  });

  it("renders report without crashing when report.classification is undefined (e.g. legacy report)", async () => {
    vi.mocked(fetchJob).mockResolvedValue(mockJob());
    const legacyReport = mockReport();
    delete legacyReport.classification;
    vi.mocked(fetchReport).mockResolvedValue(legacyReport);
    renderReport();

    expect(await screen.findByText("Segmentation Report")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /6\. AI Analysis/i })).toBeInTheDocument();
    expect(screen.getByTestId("classification-unavailable")).toBeInTheDocument();
  });
});

describe("ReportPage — nested regions", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchSliceCaptures).mockResolvedValue(captureList([]));
    vi.mocked(fetchSliceCaptureImage).mockResolvedValue(new Blob(["png"]));
  });

  it("includes the tumour burden table in the quantitative section", async () => {
    vi.mocked(fetchJob).mockResolvedValue(mockJob());
    vi.mocked(fetchReport).mockResolvedValue(mockReport());
    renderReport();

    const panel = await screen.findByTestId("tumor-burden-panel");
    expect(within(panel).getByText("Whole tumor")).toBeInTheDocument();
    expect(within(panel).getByText("Tumor core")).toBeInTheDocument();
    expect(within(panel).getByText("1.04")).toBeInTheDocument();
  });

  it("marks an unsegmented enhancing region as absent, not as zero", async () => {
    vi.mocked(fetchJob).mockResolvedValue(mockJob());
    vi.mocked(fetchReport).mockResolvedValue(mockReport());
    renderReport();

    const row = within(await screen.findByTestId("burden-row-ET"));
    expect(row.getByText("Not present")).toBeInTheDocument();
    expect(screen.getByTestId("derived-et-present")).toHaveTextContent("Not segmented");
  });

  it("reports both evaluation means and says they are not interchangeable", async () => {
    vi.mocked(fetchJob).mockResolvedValue(mockJob());
    vi.mocked(fetchReport).mockResolvedValue(mockReport());
    renderReport();

    expect(await screen.findByText("Mean (BraTS convention)")).toBeInTheDocument();
    expect(screen.getByText("Mean (per-label)")).toBeInTheDocument();
    expect(screen.getByText(/not\s+interchangeable/i)).toBeInTheDocument();
  });

  it("says nothing about label conventions for a canonical ground truth", async () => {
    vi.mocked(fetchJob).mockResolvedValue(mockJob());
    vi.mocked(fetchReport).mockResolvedValue(mockReport());
    renderReport();

    await screen.findByRole("heading", { name: /evaluation metrics/i });
    expect(screen.queryByTestId("ground-truth-label-convention")).not.toBeInTheDocument();
  });

  it("states when the ground truth was read in the BraTS 2023 numbering", async () => {
    const report = mockReport();
    report.evaluation.ground_truth_label_convention = "brats2023";
    vi.mocked(fetchJob).mockResolvedValue(mockJob());
    vi.mocked(fetchReport).mockResolvedValue(report);
    renderReport();

    const note = await screen.findByTestId("ground-truth-label-convention");
    expect(note).toHaveTextContent(/BraTS 2023 label convention/i);
    expect(note).toHaveTextContent(/BraTS-Africa/i);
    expect(note).toHaveTextContent(/reported below as label 4/i);
  });

  it("states when the ground truth was read in the BraTS 2024 numbering", async () => {
    const report = mockReport();
    report.evaluation.ground_truth_label_convention = "brats2024";
    report.evaluation.ground_truth_resection_cavity_voxels = 4290;
    vi.mocked(fetchJob).mockResolvedValue(mockJob());
    vi.mocked(fetchReport).mockResolvedValue(report);
    renderReport();

    const note = await screen.findByTestId("ground-truth-label-convention");
    expect(note).toHaveTextContent(/BraTS 2024 post-treatment label convention/i);
    expect(note).toHaveTextContent(/resection cavity/i);
    expect(note).toHaveTextContent(/4,290 ground-truth voxels/);
  });

  it("limits the extent numbers in the disclaimer section", async () => {
    vi.mocked(fetchJob).mockResolvedValue(mockJob());
    vi.mocked(fetchReport).mockResolvedValue(mockReport());
    renderReport();

    await screen.findByTestId("tumor-burden-panel");
    // The bold lead-in is its own element; the limitation is the list item.
    const item = screen.getByText(/Extents are automated/i).closest("li");
    expect(item).not.toBeNull();
    expect(item).toHaveTextContent(/not a RANO measurement/i);
    expect(item).toHaveTextContent(/no response category/i);
    expect(item).toHaveTextContent(/between voxel centres/i);
  });
});

describe("ReportPage — input similarity", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchSliceCaptures).mockResolvedValue(captureList([]));
    vi.mocked(fetchSliceCaptureImage).mockResolvedValue(new Blob(["png"]));
  });

  it("carries the similarity section before the AI analysis it qualifies", async () => {
    vi.mocked(fetchJob).mockResolvedValue(mockJob());
    vi.mocked(fetchReport).mockResolvedValue(mockReport());
    renderReport();

    const panel = await screen.findByTestId("input-similarity-panel");
    expect(panel).toHaveAttribute("data-similarity-status", "below_reference");

    const aiHeading = screen.getByRole("heading", { name: /^6\. AI Analysis/i });
    expect(panel.compareDocumentPosition(aiHeading) & Node.DOCUMENT_POSITION_FOLLOWING)
      .toBeTruthy();
  });

  it("limits the similarity check in the disclaimer section", async () => {
    vi.mocked(fetchJob).mockResolvedValue(mockJob());
    vi.mocked(fetchReport).mockResolvedValue(mockReport());
    renderReport();

    await screen.findByTestId("input-similarity-panel");
    const item = screen.getByText(/Input similarity is indicative/i).closest("li");
    expect(item).not.toBeNull();
    expect(item).toHaveTextContent(/not a validated out-of-distribution detector/i);
    expect(item).toHaveTextContent(/no measured detection rate/i);
  });
});

describe("ReportPage — server PDF", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchJob).mockResolvedValue(mockJob());
    vi.mocked(fetchReport).mockResolvedValue(mockReport());
    vi.mocked(fetchSliceCaptures).mockResolvedValue(storedCaptures());
    vi.mocked(fetchSliceCaptureImage).mockResolvedValue(new Blob(["png"], { type: "image/png" }));
    // jsdom does not implement the blob URL methods the page uses for the PNG
    // and the finished PDF.
    URL.createObjectURL = vi.fn(() => "blob:report-pdf");
    URL.revokeObjectURL = vi.fn();
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
  });

  it("keeps the existing report sections and lists the stored captures", async () => {
    renderReport();

    expect(await screen.findByRole("heading", { name: "1. Case Information" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "2. Imaging Information" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "3. Segmentation Findings" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /4 & 5\. Tumor Regions/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "5b. Input Similarity" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /6\. AI Analysis/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "WHO CNS grade" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /7\. Model Information/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /8\. Evaluation Metrics/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /9\. Limitations/i })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /print report/i })).not.toBeInTheDocument();

    const listed = await screen.findByTestId("report-capture-cap-axial");
    expect(listed).toHaveTextContent("T1CE");
    expect(listed).toHaveTextContent("axial");
    expect(listed).toHaveTextContent("slice 40");
    expect(screen.getByTestId("report-capture-cap-coronal")).toHaveTextContent("slice 12");
    expect(screen.getByText(CAPTURE_NOTE)).toBeInTheDocument();
  });

  it("sends the listed capture ids and shows progress, then the download", async () => {
    let resolvePdf: (value: { blob: Blob; filename: string }) => void = () => {};
    vi.mocked(requestReportPdf).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolvePdf = resolve;
        }),
    );
    renderReport();
    const button = await screen.findByTestId("generate-report-pdf");
    await screen.findByTestId("report-capture-cap-axial");

    fireEvent.click(button);

    expect(button).toBeDisabled();
    expect(screen.getByTestId("report-pdf-progress")).toHaveTextContent(/assembling/i);
    expect(requestReportPdf).toHaveBeenCalledTimes(1);
    expect(requestReportPdf).toHaveBeenCalledWith(RESULT_ID, ["cap-axial", "cap-coronal"]);

    fireEvent.click(button);
    expect(requestReportPdf).toHaveBeenCalledTimes(1);

    resolvePdf({ blob: new Blob(["%PDF-1.4"], { type: "application/pdf" }), filename: "report_result-789.pdf" });

    expect(await screen.findByTestId("report-pdf-ready")).toHaveTextContent("PDF ready.");
    expect(button).toBeEnabled();
    expect(HTMLAnchorElement.prototype.click).toHaveBeenCalled();

    const open = vi.spyOn(window, "open").mockImplementation(() => null);
    fireEvent.click(screen.getByRole("button", { name: "Open PDF" }));
    expect(open).toHaveBeenCalledWith("blob:report-pdf", "_blank", "noopener,noreferrer");
    open.mockRestore();
  });

  it("shows a server error and allows another attempt", async () => {
    vi.mocked(requestReportPdf).mockRejectedValueOnce(
      new ApiError("A capture in this report is not this result's.", 409, "CAPTURE_VIEW_STALE"),
    );
    renderReport();
    const button = await screen.findByTestId("generate-report-pdf");
    await screen.findByTestId("report-capture-cap-axial");

    fireEvent.click(button);

    expect(await screen.findByTestId("report-pdf-error")).toHaveTextContent(
      "A capture in this report is not this result's.",
    );
    expect(button).toBeEnabled();
    expect(screen.queryByTestId("report-pdf-ready")).not.toBeInTheDocument();
  });

  it("does not call the server when no capture is stored", async () => {
    vi.mocked(fetchSliceCaptures).mockResolvedValue(captureList([]));
    renderReport();
    const button = await screen.findByTestId("generate-report-pdf");
    await screen.findByTestId("report-captures-empty");

    fireEvent.click(button);

    expect(await screen.findByTestId("report-pdf-error")).toHaveTextContent(/capture at least one mri view/i);
    expect(requestReportPdf).not.toHaveBeenCalled();
    expect(button).toBeEnabled();
  });
});
