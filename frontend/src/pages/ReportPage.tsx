import { ArrowLeft, CheckCircle2, Download, FileText, Loader2, AlertTriangle } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";

import { fetchReport, fetchSliceCaptureImage, fetchSliceCaptures, requestReportPdf } from "../lib/api";
import { ApiError, type ReportResponse, type SliceCaptureResponse } from "../types/api";
import { REGION_CONFIG } from "../types/viewer";
import { GroundTruthConventionNote } from "../components/results/GroundTruthConventionNote";
import { ClassificationPanel } from "../components/results/ClassificationPanel";
import { WhoGradePanel } from "../components/results/WhoGradePanel";
import { TumorBurdenPanel } from "../components/results/TumorBurdenPanel";
import {
  InputSimilarityPanel,
  SlotPlausibilityPanel,
} from "../components/results/InputSimilarityPanel";
import { ErrorBoundary } from "../components/common/ErrorBoundary";
import { ClinicalContextBesideResult } from "../components/results/ClinicalContextBesideResult";

type PdfStatus = "idle" | "generating" | "ready" | "error";

function downloadUrl(url: string, filename: string) {
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
}

export function ReportPage() {
  const { caseId, jobId } = useParams<{ caseId: string; jobId: string }>();
  const [report, setReport] = useState<ReportResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [captures, setCaptures] = useState<SliceCaptureResponse[]>([]);
  const [captureNote, setCaptureNote] = useState<string | null>(null);
  const [captureUrls, setCaptureUrls] = useState<Record<string, string>>({});
  const [pdfStatus, setPdfStatus] = useState<PdfStatus>("idle");
  const [pdfError, setPdfError] = useState<string | null>(null);
  const [pdfUrl, setPdfUrl] = useState<string | null>(null);
  const [pdfFilename, setPdfFilename] = useState<string | null>(null);
  const generatingRef = useRef(false);

  useEffect(() => {
    if (!jobId) return;
    
    async function load() {
      try {
        // Find result ID from job
        const { fetchJob } = await import("../lib/api");
        const jobData = await fetchJob(jobId!);
        
        if (jobData.result_id) {
            const data = await fetchReport(jobData.result_id);
            setReport(data);
        } else {
            setError("No result available for this job yet.");
        }
      } catch (err) {
        setError(err instanceof ApiError ? err.message : "Failed to load report.");
      }
    }
    
    load();
  }, [jobId]);

  useEffect(() => {
    if (!report) return;
    let cancelled = false;
    fetchSliceCaptures(report.result_id)
      .then((body) => {
        if (cancelled) return;
        setCaptures(body.captures);
        setCaptureNote(body.capture_note);
      })
      .catch(() => {
        if (cancelled) return;
        setCaptures([]);
        setCaptureNote(null);
      });
    return () => {
      cancelled = true;
    };
  }, [report]);

  useEffect(() => {
    if (!report || captures.length === 0) {
      setCaptureUrls({});
      return;
    }
    let cancelled = false;
    const created: string[] = [];
    (async () => {
      const next: Record<string, string> = {};
      for (const capture of captures) {
        try {
          const blob = await fetchSliceCaptureImage(report.result_id, capture.capture_id);
          if (cancelled) return;
          const url = URL.createObjectURL(blob);
          created.push(url);
          next[capture.capture_id] = url;
        } catch {
          // The view reference is still shown. The PNG is what the PDF embeds.
        }
      }
      if (cancelled) {
        for (const url of created) URL.revokeObjectURL(url);
        return;
      }
      setCaptureUrls(next);
    })();
    return () => {
      cancelled = true;
      for (const url of created) URL.revokeObjectURL(url);
    };
  }, [report, captures]);

  useEffect(() => {
    return () => {
      if (pdfUrl) URL.revokeObjectURL(pdfUrl);
    };
  }, [pdfUrl]);

  async function generatePdf() {
    if (generatingRef.current || !report) return;
    generatingRef.current = true;
    setPdfStatus("generating");
    setPdfError(null);
    try {
      if (captures.length === 0) {
        setPdfStatus("error");
        setPdfError(
          "Capture at least one MRI view in the viewer before generating a PDF. This report is assembled from those images; the server does not render slices itself.",
        );
        return;
      }
      const { blob, filename } = await requestReportPdf(
        report.result_id,
        captures.map((capture) => capture.capture_id),
      );
      const url = URL.createObjectURL(blob);
      setPdfUrl((current) => {
        if (current) URL.revokeObjectURL(current);
        return url;
      });
      setPdfFilename(filename);
      setPdfStatus("ready");
      downloadUrl(url, filename);
    } catch (err) {
      setPdfStatus("error");
      setPdfError(err instanceof ApiError ? err.message : "The PDF could not be generated.");
    } finally {
      generatingRef.current = false;
    }
  }

  if (error) {
    return (
      <div className="mx-auto max-w-4xl px-4 py-16 text-center">
        <h1 className="font-display text-2xl text-red-700">Error loading report</h1>
        <p className="mt-2 text-ink-500">{error}</p>
        <Link to={`/app/cases/${caseId}/jobs/${jobId}`} className="mt-6 inline-flex text-accent-700 hover:underline">
          Return to results
        </Link>
      </div>
    );
  }

  if (!report) {
    return (
      <div className="flex flex-col items-center justify-center space-y-3 p-12">
        <Loader2 className="h-7 w-7 animate-spin text-accent-700" />
        <p className="text-sm text-ink-500">Generating report…</p>
      </div>
    );
  }

  const hasTumor = (report.measurements?.foreground_voxels ?? 0) > 0;
  // Only an explicit, verified synthetic result is "synthetic"; only a
  // verified trained-model result is "real". Anything else is unverified.
  const provenanceStatus = report.provenance?.status;
  const isSynthetic = provenanceStatus === "synthetic" && report.provenance?.synthetic === true;
  const isVerifiedReal = provenanceStatus === "verified_real" && report.provenance?.synthetic === false;

  return (
    <div className="mx-auto max-w-4xl px-4 pb-20 print:p-0 print:max-w-none">
      <div className="flex items-center justify-between pt-6 print:hidden">
        <Link
          to={`/app/cases/${caseId}/jobs/${jobId}`}
          className="inline-flex items-center gap-2 text-sm font-medium text-ink-500 hover:text-ink-900 transition-colors"
        >
          <ArrowLeft className="h-4 w-4" />
          Back to results
        </Link>
        <div className="flex flex-col items-end gap-2">
          <button
            type="button"
            data-testid="generate-report-pdf"
            onClick={() => void generatePdf()}
            disabled={pdfStatus === "generating"}
            aria-busy={pdfStatus === "generating"}
            className="inline-flex items-center gap-2 rounded bg-ink-900 px-3 py-1.5 text-sm font-medium text-white shadow hover:bg-ink-800 transition-colors disabled:cursor-not-allowed disabled:opacity-60"
          >
            {pdfStatus === "generating" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Download className="h-4 w-4" />
            )}
            {pdfStatus === "generating" ? "Assembling PDF…" : "Generate PDF"}
          </button>
          {pdfStatus === "generating" && (
            <p className="text-xs text-ink-500" data-testid="report-pdf-progress">
              Assembling the report from the captured views…
            </p>
          )}
          {pdfStatus === "ready" && pdfUrl && pdfFilename && (
            <div className="flex items-center gap-3 text-xs" data-testid="report-pdf-ready">
              <span className="text-emerald-700">PDF ready.</span>
              <button
                type="button"
                className="font-medium text-accent-700 hover:underline"
                onClick={() => downloadUrl(pdfUrl, pdfFilename)}
              >
                Download PDF
              </button>
              <button
                type="button"
                className="font-medium text-accent-700 hover:underline"
                onClick={() => window.open(pdfUrl, "_blank", "noopener,noreferrer")}
              >
                Open PDF
              </button>
            </div>
          )}
          {pdfStatus === "error" && pdfError && (
            <p className="max-w-sm text-right text-xs text-red-700" role="alert" data-testid="report-pdf-error">
              {pdfError}
            </p>
          )}
        </div>
      </div>

      <div className="mt-8 rounded-xl border border-slate-200 bg-white p-8 shadow-sm print:border-none print:shadow-none print:p-0">
        <header className="mb-8 flex items-start justify-between border-b border-slate-100 pb-6">
          <div>
            <h1 className="flex items-center gap-2 font-display text-3xl text-ink-950">
              <FileText className="h-8 w-8 text-accent-700" />
              Segmentation Report
            </h1>
            <p className="mt-2 text-sm text-ink-500">Multimodal MRI research</p>
          </div>
          <div className="text-right">
             <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-1 text-sm font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
               <CheckCircle2 className="h-4 w-4" />
               Completed
             </span>
          </div>
        </header>

        <section aria-labelledby="case-info-heading" className="mb-10 space-y-4">
          <h2 id="case-info-heading" className="text-lg font-semibold text-ink-900 border-b border-slate-100 pb-2">1. Case Information</h2>
          <dl className="grid grid-cols-2 gap-4 text-sm sm:grid-cols-3">
             <div>
                <dt className="text-ink-500 font-medium">Case ID</dt>
                <dd className="mt-1 font-mono text-ink-900">{report.case_id}</dd>
             </div>
             <div>
                <dt className="text-ink-500 font-medium">Job ID</dt>
                <dd className="mt-1 font-mono text-ink-900">{report.job_id}</dd>
             </div>
             <div>
                <dt className="text-ink-500 font-medium">Report Date</dt>
                <dd className="mt-1 font-medium text-ink-900">{new Date(report.created_at).toLocaleString()}</dd>
             </div>
          </dl>
        </section>

        <section aria-labelledby="imaging-info-heading" className="mb-10 space-y-4">
          <h2 id="imaging-info-heading" className="text-lg font-semibold text-ink-900 border-b border-slate-100 pb-2">2. Imaging Information</h2>
          <dl className="grid grid-cols-2 gap-4 text-sm sm:grid-cols-2">
             <div>
                <dt className="text-ink-500 font-medium">Modalities Analyzed</dt>
                <dd className="mt-1 font-medium text-ink-900">T1, T1ce, T2, FLAIR</dd>
             </div>
             <div>
                <dt className="text-ink-500 font-medium">Analysis Mode</dt>
                <dd className="mt-1 font-medium text-ink-900">{isSynthetic ? "Synthetic (Non-clinical)" : isVerifiedReal ? "Trained PyTorch model" : "Unverified provenance"}</dd>
             </div>
             <div>
                <dt className="text-ink-500 font-medium">Voxel Spacing (mm)</dt>
                <dd className="mt-1 font-medium text-ink-900">
                  {report.measurements.voxel_spacing_mm ? report.measurements.voxel_spacing_mm.map(v => v.toFixed(2)).join(" × ") : "Unknown"}
                </dd>
             </div>
          </dl>
          <div data-testid="report-captures" className="space-y-3">
            <h3 className="text-sm font-medium text-ink-500">Captured MRI views</h3>
            {captureNote && <p className="text-sm text-ink-600">{captureNote}</p>}
            {captures.length === 0 ? (
              <p className="text-sm text-ink-500" data-testid="report-captures-empty">
                No captured slices yet. Capture a view in the viewer to include it in the PDF.
              </p>
            ) : (
              <ul className="space-y-4">
                {captures.map((capture) => (
                  <li
                    key={capture.capture_id}
                    data-testid={`report-capture-${capture.capture_id}`}
                    className="space-y-1"
                  >
                    <p className="text-sm font-medium text-ink-900">
                      {capture.modality.toUpperCase()} · {capture.plane} · slice {capture.slice_index}
                    </p>
                    <p className="text-xs text-ink-500">
                      Window {capture.window_p_low}-{capture.window_p_high}% · overlay{" "}
                      {capture.overlay_visible ? "on" : "off"} · {capture.provenance_verdict}
                    </p>
                    {captureUrls[capture.capture_id] && (
                      <img
                        src={captureUrls[capture.capture_id]}
                        alt={`${capture.modality} ${capture.plane} slice ${capture.slice_index}`}
                        className="max-h-64 w-auto rounded border border-slate-200"
                      />
                    )}
                  </li>
                ))}
              </ul>
            )}
          </div>
        </section>

        <section aria-labelledby="findings-heading" className="mb-10 space-y-4">
          <h2 id="findings-heading" className="text-lg font-semibold text-ink-900 border-b border-slate-100 pb-2">3. Segmentation Findings</h2>
          <div className="text-sm text-ink-900 space-y-2">
            <p>
              This is a factual summary of the regions detected by the inference service.
              It does not constitute a medical diagnosis.
            </p>
            <p>
              Segmentation regions {hasTumor ? "were" : "were not"} detected in this case.
            </p>
            {hasTumor && (
              <ul className="list-disc pl-5 mt-2 space-y-1">
                {report.measurements.regions?.filter(r => r.present).map(r => (
                   <li key={r.label}>
                     The region corresponding to {REGION_CONFIG[r.label]?.name ?? r.region} contains voxels.
                   </li>
                ))}
              </ul>
            )}
            {report.evaluation?.available && (
              <p className="mt-2 text-ink-600 italic">
                Ground truth segmentation is available for this case, enabling quantitative evaluation.
              </p>
            )}
          </div>
        </section>

        <section aria-labelledby="tumor-regions-heading" className="mb-10 space-y-6">
           <h2 id="tumor-regions-heading" className="text-lg font-semibold text-ink-900 border-b border-slate-100 pb-2">4 & 5. Tumor Regions & Quantitative Measurements</h2>
           <ErrorBoundary
             fallbackTitle="Tumour burden could not be displayed."
             fallbackMessage="An unexpected error occurred while rendering the nested-region measurements. The per-label table below is unaffected."
           >
             <TumorBurdenPanel
               composites={report.measurements?.composites}
               nonEnhancing={report.measurements?.non_enhancing}
               derived={report.measurements?.derived}
               provenance={{
                 modelVersion: report.provenance.model_version,
                 checkpointId: report.provenance.checkpoint_id,
               }}
               variant="report"
             />
           </ErrorBoundary>
           <h3 className="text-sm font-medium text-ink-500">Per-label breakdown</h3>
           <div
             data-testid="per-label-measurements"
             className="overflow-hidden rounded-lg border border-slate-200"
           >
               <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
                   <thead className="bg-slate-50 text-ink-500">
                       <tr>
                           <th scope="col" className="px-6 py-3 font-semibold uppercase">Region</th>
                           <th scope="col" className="px-6 py-3 font-semibold uppercase">Voxels</th>
                           <th scope="col" className="px-6 py-3 font-semibold uppercase">Volume (mm³)</th>
                           <th scope="col" className="px-6 py-3 font-semibold uppercase">Volume (cm³)</th>
                       </tr>
                   </thead>
                   <tbody className="divide-y divide-slate-200 bg-white font-mono text-ink-900">
                      {report.measurements?.regions && report.measurements.regions.map(region => {
                          const config = REGION_CONFIG[region.label];
                          return (
                              <tr key={region.label}>
                                  <td className="px-6 py-4 font-sans font-medium">
                                      <div className="flex items-center gap-2">
                                          <div className="h-3 w-3 rounded-full flex-shrink-0" style={{ backgroundColor: config?.color ?? "#94a3b8" }} />
                                          {config?.name ?? region.region}
                                      </div>
                                  </td>
                                  <td className="px-6 py-4">{(region.voxel_count ?? 0).toLocaleString()}</td>
                                  <td className="px-6 py-4">{region.volume_mm3 != null ? region.volume_mm3.toFixed(1) : "0.0"}</td>
                                  <td className="px-6 py-4 font-semibold text-accent-700">{region.volume_cm3 != null ? region.volume_cm3.toFixed(2) : "0.00"}</td>
                              </tr>
                          );
                      })}
                      <tr className="bg-slate-50/50">
                          <td className="px-6 py-4 font-sans font-bold">Total Foreground</td>
                          <td className="px-6 py-4 font-bold">{(report.measurements?.foreground_voxels ?? 0).toLocaleString()}</td>
                          <td className="px-6 py-4 font-bold">{report.measurements?.foreground_volume_mm3 != null ? report.measurements.foreground_volume_mm3.toFixed(1) : "0.0"}</td>
                          <td className="px-6 py-4 font-bold text-accent-700">{report.measurements?.foreground_volume_cm3 != null ? report.measurements.foreground_volume_cm3.toFixed(2) : "0.00"}</td>
                      </tr>
                   </tbody>
               </table>
           </div>
        </section>

        <section aria-labelledby="input-similarity-heading" className="mb-10 space-y-4">
          <h2 id="input-similarity-heading" className="text-lg font-semibold text-ink-900 border-b border-slate-100 pb-2">5b. Input Similarity</h2>
          <ErrorBoundary
            fallbackTitle="Input similarity could not be displayed."
            fallbackMessage="An unexpected error occurred while rendering the input-similarity panel. Treat this result's similarity to the model's reference data as unassessed."
          >
            <InputSimilarityPanel similarity={report.input_similarity} variant="report" />
          </ErrorBoundary>
          <ErrorBoundary
            fallbackTitle="The slot-plausibility check could not be displayed."
            fallbackMessage="An unexpected error occurred while rendering the slot-plausibility panel. Treat the slot assignment for this study as unchecked."
          >
            <SlotPlausibilityPanel slots={report.slot_plausibility} variant="report" />
          </ErrorBoundary>
        </section>

        <section aria-labelledby="ai-analysis-heading" className="mb-10 space-y-4">
          <h2 id="ai-analysis-heading" className="text-lg font-semibold text-ink-900 border-b border-slate-100 pb-2">6. AI Analysis (Tumour Type)</h2>
          <ErrorBoundary
            fallbackTitle="Tumour classification could not be displayed."
            fallbackMessage="An unexpected error occurred while rendering the classification panel."
          >
            <ClassificationPanel classification={report.classification} variant="report" />
          </ErrorBoundary>
        </section>

        <section aria-labelledby="who-grade-heading" className="mb-10">
          <ErrorBoundary
            fallbackTitle="WHO CNS grade could not be displayed."
            fallbackMessage="An unexpected error occurred while rendering the WHO grade panel."
          >
            <WhoGradePanel whoGrade={report.who_grade} variant="report" />
          </ErrorBoundary>
          {caseId && (
            <ErrorBoundary
              fallbackTitle="Demographic and clinical context could not be displayed."
              fallbackMessage="The grade and tumour type above are unchanged. This record is not an input to either model."
            >
              <ClinicalContextBesideResult caseId={caseId} />
            </ErrorBoundary>
          )}
        </section>

        <section aria-labelledby="model-info-heading" className="mb-10 space-y-4">
          <h2 id="model-info-heading" className="text-lg font-semibold text-ink-900 border-b border-slate-100 pb-2">7. Model Information (Provenance)</h2>
          <div className="grid grid-cols-2 gap-4 rounded-lg bg-slate-50 p-4 sm:grid-cols-4">
             <div>
                <dt className="text-xs font-semibold uppercase text-ink-500">Source</dt>
                <dd className="mt-1 font-medium text-ink-900">{report.provenance.inference_source}</dd>
             </div>
             <div>
                <dt className="text-xs font-semibold uppercase text-ink-500">Model</dt>
                <dd className="mt-1 font-medium text-ink-900">{report.provenance.model_version ?? "N/A"}</dd>
             </div>
             <div>
                <dt className="text-xs font-semibold uppercase text-ink-500">Mode</dt>
                <dd className="mt-1 font-medium text-ink-900">{isSynthetic ? "Synthetic" : isVerifiedReal ? "Model output (not clinically validated)" : "Unverified"}</dd>
             </div>
             <div>
                <dt className="text-xs font-semibold uppercase text-ink-500">Checkpoint ID</dt>
                <dd className="mt-1 font-medium text-ink-900 truncate" title={report.provenance.checkpoint_id ?? ""}>
                    {report.provenance.checkpoint_id ?? "N/A"}
                </dd>
             </div>
          </div>
          {report.provenance.description && (
             <p className="text-sm text-ink-600 italic">"{report.provenance.description}"</p>
          )}
        </section>

        {report.evaluation?.available && report.evaluation.per_class ? (
           <section aria-labelledby="evaluation-heading" className="mb-10 space-y-4">
              <h2 id="evaluation-heading" className="text-lg font-semibold text-ink-900 border-b border-slate-100 pb-2">8. Evaluation Metrics</h2>
              <GroundTruthConventionNote
                evaluation={report.evaluation}
                className="text-sm text-ink-700"
              />
              {report.evaluation.per_composite && (
                <div className="overflow-hidden rounded-lg border border-slate-200">
                   <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
                       <thead className="bg-slate-50 text-ink-500">
                           <tr>
                               <th scope="col" className="px-6 py-3 font-semibold uppercase">Nested region</th>
                               <th scope="col" className="px-6 py-3 font-semibold uppercase">Dice Score</th>
                               <th scope="col" className="px-6 py-3 font-semibold uppercase">95% Hausdorff (mm)</th>
                           </tr>
                       </thead>
                       <tbody className="divide-y divide-slate-200 bg-white font-mono text-ink-900">
                          {report.evaluation.per_composite.map(cls => (
                              <tr key={cls.key}>
                                  <td className="px-6 py-4 font-sans font-medium">{cls.class_name}</td>
                                  <td className="px-6 py-4">{cls.dice ? cls.dice.value.toFixed(4) : "N/A"}</td>
                                  <td className="px-6 py-4">{cls.hd95?.defined && cls.hd95.value_mm != null ? cls.hd95.value_mm.toFixed(2) : "N/A"}</td>
                              </tr>
                          ))}
                          <tr className="bg-slate-50/50">
                              <td className="px-6 py-4 font-sans font-bold">Mean (BraTS convention)</td>
                              <td className="px-6 py-4 font-bold text-accent-700">{report.evaluation.mean_composite_dice ? report.evaluation.mean_composite_dice.value.toFixed(4) : "N/A"}</td>
                              <td className="px-6 py-4 font-bold text-accent-700">{report.evaluation.mean_composite_hd95 ? report.evaluation.mean_composite_hd95.value_mm?.toFixed(2) : "N/A"}</td>
                          </tr>
                       </tbody>
                   </table>
                </div>
              )}
              <div className="overflow-hidden rounded-lg border border-slate-200">
                 <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
                     <thead className="bg-slate-50 text-ink-500">
                         <tr>
                             <th scope="col" className="px-6 py-3 font-semibold uppercase">Per-label class</th>
                             <th scope="col" className="px-6 py-3 font-semibold uppercase">Dice Score</th>
                             <th scope="col" className="px-6 py-3 font-semibold uppercase">95% Hausdorff (mm)</th>
                         </tr>
                     </thead>
                     <tbody className="divide-y divide-slate-200 bg-white font-mono text-ink-900">
                        {report.evaluation.per_class.map(cls => (
                            <tr key={cls.label}>
                                <td className="px-6 py-4 font-sans font-medium">{cls.class_name}</td>
                                <td className="px-6 py-4">{cls.dice ? cls.dice.value.toFixed(4) : "N/A"}</td>
                                <td className="px-6 py-4">{cls.hd95?.defined && cls.hd95.value_mm != null ? cls.hd95.value_mm.toFixed(2) : "N/A"}</td>
                            </tr>
                        ))}
                        <tr className="bg-slate-50/50">
                            <td className="px-6 py-4 font-sans font-bold">Mean (per-label)</td>
                            <td className="px-6 py-4 font-bold text-accent-700">{report.evaluation.mean_dice ? report.evaluation.mean_dice.value.toFixed(4) : "N/A"}</td>
                            <td className="px-6 py-4 font-bold text-accent-700">{report.evaluation.mean_hd95 ? report.evaluation.mean_hd95.value_mm?.toFixed(2) : "N/A"}</td>
                        </tr>
                     </tbody>
                 </table>
              </div>
              <p className="text-xs text-ink-500">
                The two means are computed over different region sets — nested
                WT/TC/ET against the disjoint per-label classes — and are not
                interchangeable.
              </p>
           </section>
        ) : (
           <section aria-labelledby="evaluation-heading" className="mb-10 space-y-4">
              <h2 id="evaluation-heading" className="text-lg font-semibold text-ink-900 border-b border-slate-100 pb-2">8. Evaluation Metrics</h2>
              <p className="text-sm text-ink-600">Evaluation metrics are not available because no ground truth segmentation was provided for this case.</p>
           </section>
        )}

        <section aria-labelledby="limitations-heading" className="mb-10 space-y-4 border border-caution-800/20 bg-caution-50/50 p-6 rounded-lg print:border-none print:p-0">
          <div className="flex items-center gap-2 mb-2">
            <AlertTriangle className="h-5 w-5 text-amber-600" aria-hidden />
            <h2 id="limitations-heading" className="text-lg font-semibold text-caution-800">9. Limitations & Disclaimers</h2>
          </div>
          <ul className="list-disc pl-5 text-sm text-caution-800 space-y-2">
            <li><strong>Research Prototype:</strong> This software is a research prototype and is <strong>not a medical device</strong>.</li>
            <li><strong>Not Clinically Validated:</strong> The outputs are not clinically validated and must not be used for diagnosis, treatment, or clinical decision-making. No clinical diagnosis is produced.</li>
            <li><strong>Model Dependence:</strong> Segmentation performance depends heavily on the training data distribution and the specific trained model loaded.</li>
            <li><strong>Input similarity is indicative:</strong> the similarity check in section 5b compares the shape of this study&apos;s intensity distribution against a small set of reference studies. It is not a validated out-of-distribution detector, it has no measured detection rate, and a result inside the reference range is not a statement that the segmentation or any prediction is correct.</li>
            <li><strong>Extents are automated, not caliper measurements:</strong> maximal 3D extent and the major/minor pair are computed from the segmentation mask between voxel centres, so each reads up to one voxel width shorter than an edge-to-edge measurement. The bidimensional product is <strong>not a RANO measurement</strong> — RANO requires a reader-chosen slice and reader-drawn perpendiculars — and no response category (CR/PR/SD/PD) is computed anywhere in this report.</li>
            <li><strong>Metrics Availability:</strong> Quantitative evaluation metrics (such as Dice score) require the presence of a ground truth segmentation and are unavailable otherwise.</li>
            <li><strong>Performance Variables:</strong> Inference performance (speed) depends significantly on the underlying hardware (CPU vs. GPU) and the specific patch size configured.</li>
            <li><strong>Tumour type only:</strong> the classifier predicts tumour type (meningioma / glioma / pituitary). It does <strong>not</strong> predict WHO grade or benign/malignant status, because its training dataset carries no such labels. The WHO CNS grade in this report comes from a separate model trained on a different dataset.</li>
            <li><strong>Benign/malignant is derived, not predicted:</strong> no model in this system predicts malignancy, because neither training dataset carries that label. Where a malignancy is stated, it is the WHO CNS 2021 definition applied to the predicted grade group — all diffuse gliomas of grade 2 and above are malignant — and it holds only if the tumour is a diffuse glioma, which this system cannot establish. It carries no probability and no accuracy figure. No cancer stage is produced anywhere in this report.</li>
            <li><strong>Classifier domain:</strong> the tumour-type model was trained on non-skull-stripped clinical T1ce slices at 0.49 mm in-plane resolution, while this case is skull-stripped BraTS-format data at 1.0 mm. Cropping to the tumour ROI removes the skull from both, but the acquisition domains still differ.</li>
            {isSynthetic && (
              <li><strong>Synthetic Mode:</strong> The current result was produced by a synthetic geometric fixture. It is not a clinical prediction and should only be used to verify software pipeline connectivity.</li>
            )}
            {!isSynthetic && !isVerifiedReal && (
              <li><strong>Unverified provenance:</strong> This result&apos;s origin could not be verified ({report.provenance.issues.join(" ") || "no provenance recorded"}). Do not treat it as a model prediction.</li>
            )}
          </ul>
        </section>

      </div>
    </div>
  );
}
