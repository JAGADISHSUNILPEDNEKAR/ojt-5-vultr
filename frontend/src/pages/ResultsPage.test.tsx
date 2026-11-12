/**
 * ResultsPage tests.
 *
 * Covers the job polling contract, the mock-result disclaimer, measurement
 * rendering, and the regression that coloured every region identically
 * because it matched on the display string rather than the BraTS label.
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";

vi.mock("../lib/api", () => ({
  fetchJob: vi.fn(),
  fetchResult: vi.fn(),
  predictCase: vi.fn(),
  downloadMeasurementsCsv: vi.fn(),
  downloadSegmentation: vi.fn(),
  fetchCase: vi.fn(async () => ({ subject_id: null, case_id: "case-123" })),
  fetchClinicalContext: vi.fn(),
  saveClinicalContext: vi.fn(),
  deleteClinicalContext: vi.fn(),
}));

import { ResultsPage } from "./ResultsPage";
import { realProvenance, syntheticProvenance } from "../test/provenanceFixtures";
import {
  assertedCall,
  completedClassification,
  failedClassification,
  unavailableClassification,
} from "../test/classificationFixtures";
import { grade23, grade4, unavailableGrade } from "../test/whoGradeFixtures";
import { belowReference, withinReference } from "../test/similarityFixtures";
import {
  downloadMeasurementsCsv,
  downloadSegmentation,
  fetchCase,
  fetchClinicalContext,
  fetchJob,
  fetchResult,
} from "../lib/api";
import { ApiError, type JobStatusResponse, type ResultResponse } from "../types/api";
import { REGION_CONFIG } from "../types/viewer";

const CASE_ID = "case-123";
const JOB_ID = "job-456";

function job(overrides: Partial<JobStatusResponse> = {}): JobStatusResponse {
  return {
    job_id: JOB_ID,
    case_id: CASE_ID,
    job_type: "PREDICT",
    status: "COMPLETED",
    progress: 100,
    inference_source: "mock",
    model_version: null,
    result_id: "result-789",
    error_code: null,
    error_message: null,
    created_at: "2026-01-01T00:00:00Z",
    started_at: "2026-01-01T00:00:01Z",
    completed_at: "2026-01-01T00:00:02Z",
    ...overrides,
  };
}

/**
 * Region keys match the backend's real response shape, which is
 * "NCR (Necrotic Core)" rather than a bare "NCR".
 */
function result(): ResultResponse {
  return {
    result_id: "result-789",
    job_id: JOB_ID,
    case_id: CASE_ID,
    status: "COMPLETED",
    inference_source: "mock",
    model_version: null,
    segmentation: { available: true },
    measurements: {
      synthetic: true,
      description: "Geometric measurements of the synthetic segmentation mask.",
      foreground_voxels: 1037,
      foreground_volume_mm3: 2074,
      foreground_volume_cm3: 2.074,
      regions: [
        {
          region: "NCR (Necrotic Core)",
          label: 1,
          voxel_count: 202,
          volume_mm3: 404,
          volume_cm3: 0.404,
          present: true,
          bounding_box: null,
          centroid_voxel_mm_offset: null,
          centroid_scanner_mm: null,
          extent: null,
        },
        {
          region: "ED (Peritumoral Edema)",
          label: 2,
          voxel_count: 804,
          volume_mm3: 1608,
          volume_cm3: 1.608,
          present: true,
          bounding_box: null,
          centroid_voxel_mm_offset: null,
          centroid_scanner_mm: null,
          extent: null,
        },
        {
          region: "ET (Enhancing Tumor)",
          label: 4,
          voxel_count: 31,
          volume_mm3: 62,
          volume_cm3: 0.062,
          present: true,
          bounding_box: null,
          centroid_voxel_mm_offset: null,
          centroid_scanner_mm: null,
          extent: null,
        },
      ],
      // Nested regions over the same label map: WT = 202+804+31, TC = 202+31,
      // ET = 31 voxels at 2 mm³ each.
      composites: [
        {
          key: "WT",
          region: "WT (Whole Tumor)",
          labels: [1, 2, 4],
          voxel_count: 1037,
          volume_mm3: 2074,
          volume_cm3: 2.074,
          present: true,
          bounding_box: null,
          centroid_voxel_mm_offset: null,
          centroid_scanner_mm: null,
          extent: {
            max_3d_mm: 31.4,
            major_axis_mm: 28.2,
            minor_axis_mm: 19.6,
            bidimensional_product_mm2: 552.7,
            reference_slice_index: 77,
            reference_slice_axis: 2,
          },
        },
        {
          key: "TC",
          region: "TC (Tumor Core)",
          labels: [1, 4],
          voxel_count: 233,
          volume_mm3: 466,
          volume_cm3: 0.466,
          present: true,
          bounding_box: null,
          centroid_voxel_mm_offset: null,
          centroid_scanner_mm: null,
          extent: {
            max_3d_mm: 14.1,
            major_axis_mm: 12.0,
            minor_axis_mm: 9.4,
            bidimensional_product_mm2: 112.8,
            reference_slice_index: 77,
            reference_slice_axis: 2,
          },
        },
        {
          key: "ET",
          region: "ET (Enhancing Tumor)",
          labels: [4],
          voxel_count: 31,
          volume_mm3: 62,
          volume_cm3: 0.062,
          present: true,
          bounding_box: null,
          centroid_voxel_mm_offset: null,
          centroid_scanner_mm: null,
          extent: {
            max_3d_mm: 6.9,
            major_axis_mm: 5.7,
            minor_axis_mm: 4.2,
            bidimensional_product_mm2: 23.9,
            reference_slice_index: 78,
            reference_slice_axis: 2,
          },
        },
      ],
      derived: {
        enhancing_tumor_present: true,
        necrotic_fraction_of_core: 202 / 233,
        edema_to_core_ratio: 804 / 233,
      },
      voxel_spacing_mm: [1.0, 1.0, 2.0],
      voxel_volume_mm3: 2.0,
    },
    evaluation: {
        available: true,
        ground_truth_available: true,
        mean_dice: { value: 0.85, both_empty: false },
        mean_hd95: { value_mm: 2.1, defined: true, reason: null },
        per_class: [],
        per_composite: [
          {
            key: "WT",
            class_name: "WT (Whole Tumor)",
            labels: [1, 2, 4],
            dice: { value: 0.9123, both_empty: false },
            hd95: { value_mm: 1.4, defined: true, reason: null },
          },
          {
            key: "TC",
            class_name: "TC (Tumor Core)",
            labels: [1, 4],
            dice: { value: 0.8777, both_empty: false },
            hd95: { value_mm: 2.0, defined: true, reason: null },
          },
          {
            key: "ET",
            class_name: "ET (Enhancing Tumor)",
            labels: [4],
            dice: { value: 0.7412, both_empty: false },
            hd95: { value_mm: 3.6, defined: true, reason: null },
          },
        ],
        mean_composite_dice: { value: 0.8437, both_empty: false },
        mean_composite_hd95: { value_mm: 2.3333, defined: true, reason: null },
    },
    classification: unavailableClassification(),
    input_similarity: withinReference(),
    provenance: syntheticProvenance(CASE_ID, JOB_ID),
    created_at: "2026-01-01T00:00:02Z",
  };
}

function renderResults() {
  return render(
    <MemoryRouter initialEntries={[`/cases/${CASE_ID}/jobs/${JOB_ID}`]}>
      <Routes>
        <Route path="/cases/:caseId/jobs/:jobId" element={<ResultsPage />} />
      </Routes>
    </MemoryRouter>,
  );
}

describe("ResultsPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchCase).mockResolvedValue({ subject_id: null, case_id: CASE_ID } as never);
  });

  it("offers the measurements CSV and the segmentation NIfTI as downloads", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue(result());
    vi.mocked(downloadMeasurementsCsv).mockResolvedValue(undefined);
    vi.mocked(downloadSegmentation).mockResolvedValue(undefined);
    renderResults();

    await screen.findByTestId("export-row");
    await userEvent.click(screen.getByRole("button", { name: /measurements \(csv\)/i }));
    await waitFor(() => expect(downloadMeasurementsCsv).toHaveBeenCalledWith("result-789"));

    await userEvent.click(screen.getByRole("button", { name: /segmentation \(nifti\)/i }));
    await waitFor(() => expect(downloadSegmentation).toHaveBeenCalledWith("result-789"));
  });

  it("reports a failed download instead of appearing to succeed", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue(result());
    vi.mocked(downloadMeasurementsCsv).mockRejectedValue(
      new ApiError("The result could not be read.", 404, "RESULT_NOT_FOUND"),
    );
    renderResults();

    await screen.findByTestId("export-row");
    await userEvent.click(screen.getByRole("button", { name: /measurements \(csv\)/i }));

    const row = await screen.findByTestId("export-row");
    expect(await within(row).findByRole("alert")).toHaveTextContent(
      "The result could not be read.",
    );
  });

  it("puts input similarity above every prediction it qualifies", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue(result());
    renderResults();

    const panel = await screen.findByTestId("input-similarity-panel");
    const burden = screen.getByTestId("tumor-burden-panel");
    // A reader must pass the caveat before reaching the numbers it qualifies.
    expect(panel.compareDocumentPosition(burden) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("surfaces a below-reference study as an alert on the results page", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue({
      ...result(),
      input_similarity: belowReference(),
    });
    renderResults();

    const panel = await screen.findByTestId("input-similarity-panel");
    expect(panel).toHaveAttribute("data-similarity-status", "below_reference");
    expect(panel).toHaveAttribute("role", "alert");
  });

  it("reports similarity as unassessed when the backend sent no block", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    const { input_similarity: _omitted, ...withoutSimilarity } = result();
    vi.mocked(fetchResult).mockResolvedValue(withoutSimilarity as typeof _omitted extends never ? never : ResultResponse);
    renderResults();

    expect(await screen.findByTestId("input-similarity-panel")).toHaveAttribute(
      "data-similarity-status",
      "not_available",
    );
  });

  it("renders the nested-region burden above the per-label breakdown", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue(result());
    renderResults();

    const panel = await screen.findByTestId("tumor-burden-panel");
    expect(within(panel).getByTestId("burden-row-WT")).toBeInTheDocument();
    expect(within(panel).getByTestId("burden-row-TC")).toBeInTheDocument();
    expect(within(panel).getByTestId("burden-row-ET")).toBeInTheDocument();
    expect(screen.getByText(/per-label breakdown/i)).toBeInTheDocument();
  });

  it("reports the BraTS-convention mean separately from the per-label mean", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue(result());
    renderResults();

    // The two means are computed over different region sets; the page must not
    // let one stand in for the other.
    expect(await screen.findByTestId("mean-composite-dice")).toHaveTextContent("0.8437");
    expect(screen.getByText(/0\.8500 Dice/)).toBeInTheDocument();
    expect(screen.getByText(/not interchangeable/i)).toBeInTheDocument();
  });

  it("states when the ground truth arrived in the BraTS 2023 numbering", async () => {
    const payload = result();
    payload.evaluation.ground_truth_label_convention = "brats2023";
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue(payload);
    renderResults();

    // A BraTS-Africa ground truth labels ET 3 and is scored as label 4. The
    // reader has to be able to see that, or the table cannot be checked
    // against the file they uploaded.
    const note = await screen.findByTestId("ground-truth-label-convention");
    expect(note).toHaveTextContent(/BraTS 2023 label convention/i);
    expect(note).toHaveTextContent(/reported below as label 4/i);
  });

  it("states when the ground truth arrived in the BraTS 2024 numbering", async () => {
    const payload = result();
    payload.evaluation.ground_truth_label_convention = "brats2024";
    payload.evaluation.ground_truth_resection_cavity_voxels = 4290;
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue(payload);
    renderResults();

    // The post-treatment release puts a resection cavity at 4 — the number
    // 2021 uses for enhancing tumour. A reader checking this table against
    // their file must see which of the two was scored, and that the cavity
    // was not.
    const note = await screen.findByTestId("ground-truth-label-convention");
    expect(note).toHaveTextContent(/BraTS 2024 post-treatment label convention/i);
    expect(note).toHaveTextContent(/resection cavity/i);
    expect(note).toHaveTextContent(/4,290 ground-truth voxels/);
  });

  it("says nothing about label conventions for a canonical ground truth", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue(result());
    renderResults();

    await screen.findByTestId("mean-composite-dice");
    expect(screen.queryByTestId("ground-truth-label-convention")).not.toBeInTheDocument();
  });

  it("renders a Dice and HD95 row per nested region", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue(result());
    renderResults();

    const core = await screen.findByTestId("composite-metric-TC");
    expect(within(core).getByText("TC (Tumor Core)")).toBeInTheDocument();
    expect(within(core).getByText("0.8777")).toBeInTheDocument();
    expect(within(core).getByText("2.00")).toBeInTheDocument();
  });

  it("labels an explicitly synthetic result as a synthetic demo", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue(result());
    renderResults();
    expect(await screen.findByText(/synthetic demo result/i)).toBeInTheDocument();
    expect(screen.getByText(/not a\s+trained model/i)).toBeInTheDocument();
    expect(screen.queryByText(/trained 3d u-net result/i)).not.toBeInTheDocument();
  });

  it("labels a verified trained-model result as real, never as synthetic", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job({ inference_source: "pytorch" }));
    vi.mocked(fetchResult).mockResolvedValue({
      ...result(),
      inference_source: "pytorch",
      measurements: { ...result().measurements, synthetic: false },
      provenance: realProvenance(CASE_ID, JOB_ID),
    });
    renderResults();
    expect(await screen.findByText(/trained 3d u-net result/i)).toBeInTheDocument();
    expect(screen.getByText("unet3d-ep19-daebd45d19f8")).toBeInTheDocument();
    expect(screen.queryByText(/synthetic/i)).not.toBeInTheDocument();
  });

  it("warns instead of presenting a result with missing provenance as real", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job({ inference_source: "pytorch" }));
    vi.mocked(fetchResult).mockResolvedValue({ ...result(), provenance: null });
    renderResults();
    expect(await screen.findByText(/provenance could not be verified/i)).toBeInTheDocument();
    expect(screen.queryByText(/trained 3d u-net result/i)).not.toBeInTheDocument();
  });

  it("renders total and per-region volumes once the job completes", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue(result());
    renderResults();

    const total = await screen.findByTestId("total-foreground-volume");
    expect(within(total).getByText("2.07")).toBeInTheDocument();
    expect(screen.getByText("0.40", { exact: false })).toBeInTheDocument();
    expect(screen.getByText("1.61", { exact: false })).toBeInTheDocument();
    // The same volume is the whole-tumour region, reported as such.
    expect(within(screen.getByTestId("burden-row-WT")).getByText("2.07")).toBeInTheDocument();
  });

  it("colours each region by its BraTS label, not by the display string", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue(result());
    const { container } = renderResults();

    await screen.findByTestId("total-foreground-volume");

    const swatches = Array.from(
      container.querySelectorAll<HTMLElement>("li span[style*='background-color']"),
    ).map((el) => el.style.backgroundColor);

    expect(swatches).toHaveLength(3);
    // Distinct colours, drawn from the shared viewer configuration.
    expect(new Set(swatches).size).toBe(3);
    for (const label of [1, 2, 4]) {
      expect(screen.getByText(REGION_CONFIG[label]!.fullName)).toBeInTheDocument();
    }
  });

  it("keeps polling while the job is still running", async () => {
    vi.mocked(fetchJob)
      .mockResolvedValueOnce(job({ status: "RUNNING", progress: 30, result_id: null }))
      .mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue(result());
    renderResults();

    expect(await screen.findByText("RUNNING")).toBeInTheDocument();
    await waitFor(() => expect(vi.mocked(fetchJob).mock.calls.length).toBeGreaterThan(1), {
      timeout: 3000,
    });
    expect(await screen.findByText("COMPLETED")).toBeInTheDocument();
  });

  it("surfaces a failed job's error without fetching a result", async () => {
    vi.mocked(fetchJob).mockResolvedValue(
      job({
        status: "FAILED",
        progress: 40,
        result_id: null,
        error_code: "INFERENCE_FAILED",
        error_message: "Mock inference failed. This is not a clinical result.",
      }),
    );
    renderResults();

    expect(await screen.findByText(/INFERENCE_FAILED/)).toBeInTheDocument();
    expect(fetchResult).not.toHaveBeenCalled();
  });

  it("shows a readable message when the API is unreachable", async () => {
    vi.mocked(fetchJob).mockRejectedValue(new ApiError("Job not found.", 404, "JOB_NOT_FOUND"));
    renderResults();
    expect(await screen.findByText("Job not found.")).toBeInTheDocument();
  });

  // ── AI analysis section ───────────────────────────────────────────────────
  //
  // Wiring tests: ClassificationPanel is unit-tested on its own, so these
  // check that the results page actually renders it with the API's data and
  // that nothing about the classifier disturbs the measurements beside it.

  it("renders the tumour-type prediction from the result when it is asserted", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue({
      ...result(),
      classification: completedClassification({ call: assertedCall() }),
    });
    renderResults();

    expect(await screen.findByTestId("classification-label")).toHaveTextContent("Glioma");
    expect(screen.getByTestId("classification-confidence")).toHaveTextContent("81.2");
  });

  it("withholds the tumour type on the BraTS input this app actually takes", async () => {
    // The default fixture carries the withheld call the backend really sends.
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue({
      ...result(),
      classification: completedClassification(),
    });
    renderResults();

    expect(await screen.findByTestId("classification-label")).toHaveTextContent(
      "Not predicted",
    );
    expect(screen.queryByTestId("classification-confidence")).not.toBeInTheDocument();
  });

  it("shows no prediction at all when no classifier ran", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue(result());
    renderResults();

    await screen.findByTestId("classification-unavailable");
    expect(screen.queryByTestId("classification-label")).not.toBeInTheDocument();
    expect(screen.queryByTestId("classification-confidence")).not.toBeInTheDocument();
  });

  it("still shows volume measurements when classification failed", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue({
      ...result(),
      classification: failedClassification(),
    });
    renderResults();

    expect(await screen.findByTestId("classification-unavailable")).toBeInTheDocument();
    // The whole point of the error boundary: this must survive.
    expect(screen.getByText(/total foreground volume/i)).toBeInTheDocument();
    expect(within(screen.getByTestId("total-foreground-volume")).getByText("2.07")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /open medical image viewer/i })).toBeInTheDocument();
  });

  it("never renders a WHO grade or a cancer stage", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue({
      ...result(),
      classification: completedClassification(),
    });
    renderResults();

    const panel = await screen.findByTestId("classification-panel");
    for (const forbidden of ["Grade 1", "Grade 2", "Grade 3", "Grade 4", "Grade 5", "Stage"]) {
      expect(panel.textContent).not.toContain(forbidden);
    }
    expect(within(panel).getAllByText("Not implemented")).toHaveLength(2);
  });

  it("renders page without crashing when result.classification is undefined (e.g. legacy result)", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    const legacyResult = result();
    delete legacyResult.classification;
    vi.mocked(fetchResult).mockResolvedValue(legacyResult);
    renderResults();

    expect(await screen.findByText("Inference result")).toBeInTheDocument();
    expect(screen.getByText("Execution status")).toBeInTheDocument();
    expect(screen.getByText(/total foreground volume/i)).toBeInTheDocument();
    expect(screen.getByTestId("classification-unavailable")).toBeInTheDocument();
    expect(screen.getByText("Classification not available")).toBeInTheDocument();
  });
});

/**
 * The WHO CNS grade on the results page.
 *
 * A separate block from the tumour-type assertions above, because the grade
 * is a separate model: the page must be able to show one without the other,
 * in either direction, and neither may take the measurements or the viewer
 * down with it.
 */
describe("ResultsPage — WHO CNS grade", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchCase).mockResolvedValue({ subject_id: null, case_id: CASE_ID } as never);
  });

  it("renders the grade alongside the tumour type", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue({
      ...result(),
      classification: completedClassification({ call: assertedCall() }),
      who_grade: grade4(),
    });
    renderResults();

    const panel = await screen.findByTestId("who-grade-panel");
    expect(within(panel).getByTestId("who-grade-label")).toHaveTextContent(
      "WHO CNS Grade 4",
    );
    // ...and the tumour type is still its own, separate answer.
    const classification = screen.getByTestId("classification-panel");
    expect(within(classification).getByTestId("classification-label")).toHaveTextContent(
      "Glioma",
    );
  });

  it("never prints a tumour type beside grade 4 that cannot carry one", async () => {
    // The defect in full: WHO CNS 2021 grades meningioma 1-3, so these two
    // headlines together asserted something that does not exist. With the
    // real (withheld) call the page cannot render the pair.
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue({
      ...result(),
      classification: completedClassification({
        prediction: {
          class_key: "meningioma",
          label: "Meningioma",
          confidence: 0.979,
          description: "Extra-axial tumour arising from the meninges.",
          probabilities: [
            { class_key: "meningioma", label: "Meningioma", probability: 0.979 },
            { class_key: "glioma", label: "Glioma", probability: 0.011 },
            { class_key: "pituitary", label: "Pituitary tumour", probability: 0.01 },
          ],
        },
      }),
      who_grade: grade4(),
    });
    renderResults();

    const panel = await screen.findByTestId("who-grade-panel");
    expect(within(panel).getByTestId("who-grade-label")).toHaveTextContent(
      "WHO CNS Grade 4",
    );
    expect(screen.getByTestId("classification-label")).toHaveTextContent(
      "Not predicted",
    );
    // And the grade states its cohort whether or not any type was predicted.
    expect(within(panel).getByTestId("who-grade-cohort-scope")).toHaveTextContent(
      /adult diffuse glioma only/i,
    );
  });

  it("renders a grade 2–3 study without splitting the group", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue({ ...result(), who_grade: grade23() });
    renderResults();

    const panel = await screen.findByTestId("who-grade-panel");
    expect(panel.dataset.whoGradeGroup).toBe("2-3");
    expect(panel.textContent).not.toMatch(/Grade 3\b/);
  });

  it("shows no grade when the server has no grade model", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue({
      ...result(),
      who_grade: unavailableGrade(),
    });
    renderResults();

    expect(await screen.findByTestId("who-grade-unavailable")).toBeInTheDocument();
    expect(screen.queryByTestId("who-grade-label")).not.toBeInTheDocument();
    // Everything else still renders.
    expect(screen.getByText(/total foreground volume/i)).toBeInTheDocument();
    expect(screen.getByTestId("classification-panel")).toBeInTheDocument();
  });

  it("renders a legacy result with no who_grade field at all", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    const legacy = result();
    delete legacy.who_grade;
    vi.mocked(fetchResult).mockResolvedValue(legacy);
    renderResults();

    expect(await screen.findByTestId("who-grade-unavailable")).toBeInTheDocument();
    expect(screen.getByText(/total foreground volume/i)).toBeInTheDocument();
  });

  it("keeps the measurements when the grade failed", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue({
      ...result(),
      who_grade: unavailableGrade("failed", "The WHO CNS grade could not be computed."),
    });
    renderResults();

    expect(await screen.findByTestId("who-grade-unavailable")).toBeInTheDocument();
    expect(within(screen.getByTestId("total-foreground-volume")).getByText("2.07")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /open medical image viewer/i }),
    ).toBeInTheDocument();
  });

  it("keeps the tumour-type panel free of any grade claim", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue({
      ...result(),
      classification: completedClassification(),
      who_grade: grade4(),
    });
    renderResults();

    // The original medical-safety rule for the tumour-type panel is
    // unchanged by the grade feature: that panel still names no grade.
    const panel = await screen.findByTestId("classification-panel");
    for (const forbidden of ["Grade 1", "Grade 2", "Grade 3", "Grade 4", "Grade 5", "Stage"]) {
      expect(panel.textContent).not.toContain(forbidden);
    }
    expect(within(panel).getAllByText("Not implemented")).toHaveLength(2);
  });

  it("shows the saved clinical context beside the grade and tumour type", async () => {
    vi.mocked(fetchJob).mockResolvedValue(job());
    vi.mocked(fetchResult).mockResolvedValue({
      ...result(),
      classification: completedClassification(),
      who_grade: grade4(),
    });
    vi.mocked(fetchCase).mockResolvedValue({ subject_id: "subject-1", case_id: CASE_ID } as never);
    vi.mocked(fetchClinicalContext).mockResolvedValue({
      has_record: true,
      disclaimer:
        "Entered by a user and displayed for reference. The grade and tumour-type models are image-only: they take no demographic or clinical covariates and did not see any of these values. Nothing on this result is adjusted for them.",
      age_unit: "years",
      steroid_dose_unit: "mg/day dexamethasone-equivalent",
      context: {
        clinical_context_id: "ctx-1",
        subject_id: "subject-1",
        age_years: 64,
        sex: "female",
        kps: 80,
        presenting_symptoms: "morning headache",
        baseline_steroid_dose_mg: 0,
        created_at: "2026-03-01T00:00:00Z",
        updated_at: "2026-03-02T00:00:00Z",
      },
    });
    renderResults();

    const grade = await screen.findByTestId("who-grade-panel");
    const context = await screen.findByTestId("clinical-context-beside-result");
    expect(grade.compareDocumentPosition(context) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.getByTestId("classification-panel")).toBeInTheDocument();
    expect(screen.getByTestId("clinical-context-disclaimer").textContent).toBe(
      "Entered by a user and displayed for reference. The grade and tumour-type models are image-only: they take no demographic or clinical covariates and did not see any of these values. Nothing on this result is adjusted for them.",
    );
    expect(screen.getByTestId("clinical-context-age")).toHaveTextContent("64");
    expect(screen.getByTestId("clinical-context-steroid")).toHaveTextContent("0");
    expect(screen.getByTestId("clinical-context-steroid")).not.toHaveTextContent("Not recorded");
    expect(screen.getByTestId("clinical-context-source")).toHaveTextContent(/not a model finding/i);
    expect(context.textContent).not.toMatch(/adjusted grade|age-adjusted|clinical risk/i);
  });
});
