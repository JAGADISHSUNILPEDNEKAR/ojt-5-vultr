import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";

vi.mock("../lib/api", () => ({
  fetchJob: vi.fn(),
  fetchReport: vi.fn(),
}));

import { ReportPage } from "./ReportPage";
import { fetchJob, fetchReport } from "../lib/api";
import { ApiError, type JobStatusResponse, type ReportResponse } from "../types/api";
import { REGION_CONFIG } from "../types/viewer";
import { syntheticProvenance } from "../test/provenanceFixtures";
import { unavailableClassification } from "../test/classificationFixtures";
import { belowReference } from "../test/similarityFixtures";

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

describe("ReportPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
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
