import {
  AlertTriangle,
  CheckCircle2,
  ChevronRight,
  Eye,
  FileX,
  FileText,
  Loader2,
  RotateCcw,
  ShieldAlert,
  TestTube2,
  Download,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";

import {
  downloadMeasurementsCsv,
  downloadSegmentation,
  fetchJob,
  fetchResult,
  predictCase,
} from "../lib/api";
import { ApiError, type JobStatusResponse, type ResultResponse } from "../types/api";
import { REGION_CONFIG } from "../types/viewer";
import { assessResultProvenance, type ProvenanceAssessment } from "../lib/provenance";
import { GroundTruthConventionNote } from "../components/results/GroundTruthConventionNote";
import { ClassificationPanel } from "../components/results/ClassificationPanel";
import { WhoGradePanel } from "../components/results/WhoGradePanel";
import { TumorBurdenPanel } from "../components/results/TumorBurdenPanel";
import {
  InputSimilarityPanel,
  SlotPlausibilityPanel,
} from "../components/results/InputSimilarityPanel";
import { CorrectionPanel } from "../components/results/CorrectionPanel";
import { ErrorBoundary } from "../components/common/ErrorBoundary";
import { ClinicalContextBesideResult } from "../components/results/ClinicalContextBesideResult";

/** Milliseconds between job-status polls while a job is QUEUED or RUNNING. */
const POLL_INTERVAL_MS = 1000;

/** Milliseconds to wait before retrying after a transient network / server error. */
const RETRY_INTERVAL_MS = 2000;

/** Maximum consecutive transient network errors before declaring connectivity failure. */
const MAX_CONSECUTIVE_RETRIES = 5;

/** Terminal job states: polling stops once one of these is reached. */
const TERMINAL_STATUSES = new Set(["COMPLETED", "FAILED"]);

function statusTone(status: string): string {
  if (status === "COMPLETED") return "text-emerald-700";
  if (status === "FAILED") return "text-red-700";
  return "text-accent-700";
}

function StatusIcon({ status }: { status: string }) {
  if (status === "FAILED") {
    return <AlertTriangle className="h-5 w-5 text-red-600" aria-hidden />;
  }
  if (status === "COMPLETED") {
    return <CheckCircle2 className="h-5 w-5 text-emerald-600" aria-hidden />;
  }
  return <Loader2 className="h-5 w-5 animate-spin text-accent-700" aria-hidden />;
}

export function ResultsPage() {
  const { caseId, jobId } = useParams<{ caseId: string; jobId: string }>();
  const navigate = useNavigate();
  const [job, setJob] = useState<JobStatusResponse | null>(null);
  const [result, setResult] = useState<ResultResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pollKey, setPollKey] = useState(0);
  const [isRerunning, setIsRerunning] = useState(false);
  const [rerunError, setRerunError] = useState<string | null>(null);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    if (caseId && jobId) {
      try {
        sessionStorage.setItem(`last_job_${caseId}`, jobId);
      } catch {
        // Storage might be disabled in private browsing or restricted environments
      }
    }
  }, [caseId, jobId]);

  useEffect(() => {
    if (!jobId) return;
    let cancelled = false;
    let consecutiveErrors = 0;

    async function poll() {
      try {
        const data = await fetchJob(jobId!);
        if (cancelled) return;
        consecutiveErrors = 0;
        setError(null);
        setJob(data);

        if (data.status === "COMPLETED" && data.result_id) {
          const resultData = await fetchResult(data.result_id);
          if (!cancelled) setResult(resultData);
          return;
        }
        if (TERMINAL_STATUSES.has(data.status)) return;

        timerRef.current = setTimeout(poll, POLL_INTERVAL_MS);
      } catch (err) {
        if (cancelled) return;
        // A client error (for example, an expired job URL) cannot recover by
        // polling again. Reserve the retry loop for genuinely transient
        // connectivity/server failures.
        if (err instanceof ApiError && err.status >= 400 && err.status < 500 && err.status !== 429) {
          setError(err.message);
          return;
        }
        consecutiveErrors++;
        if (consecutiveErrors <= MAX_CONSECUTIVE_RETRIES) {
          // Tolerate transient 502 / network interruption by retrying with backoff
          timerRef.current = setTimeout(poll, RETRY_INTERVAL_MS);
        } else {
          setError(
            err instanceof ApiError
              ? err.message
              : "Could not reach the analysis service. Check that the backend is running, then reload or retry.",
          );
        }
      }
    }

    poll();
    return () => {
      cancelled = true;
      if (timerRef.current !== null) clearTimeout(timerRef.current);
    };
  }, [jobId, pollKey]);

  async function handleRerun() {
    if (!caseId || isRerunning) return;
    setIsRerunning(true);
    setRerunError(null);
    try {
      const resp = await predictCase(caseId);
      navigate(`/app/cases/${caseId}/jobs/${resp.job_id}`);
    } catch (err) {
      setRerunError(
        err instanceof ApiError
          ? err.message
          : "Failed to restart analysis. Please try again.",
      );
    } finally {
      setIsRerunning(false);
    }
  }

  if (!jobId) {
    return (
      <div className="mx-auto max-w-4xl px-4 py-16 text-center">
        <h1 className="font-display text-2xl text-ink-950">No job selected</h1>
        <p className="mt-2 text-sm text-ink-500">
          Start from an upload to run an analysis and see its results here.
        </p>
        <Link
          to="/app/upload"
          className="mt-6 inline-flex items-center gap-2 rounded-lg bg-accent-700 px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-accent-600"
        >
          Go to upload
        </Link>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-4xl space-y-8 px-4 pb-20">
      <header className="space-y-2 pt-6">
        <nav
          aria-label="Breadcrumb"
          className="flex items-center gap-2 text-sm text-ink-500"
        >
          <span>Jobs</span>
          <ChevronRight className="h-4 w-4" aria-hidden />
          <span className="truncate font-mono text-xs">{jobId}</span>
        </nav>
        <h1 className="font-display text-3xl text-ink-950">Inference result</h1>
      </header>

      <ResultProvenanceBanner
        assessment={result && caseId && jobId ? assessResultProvenance(result, { caseId, jobId }) : null}
      />

      {result?.research_demo ? (
        <div
          role="note"
          data-testid="research-demo-banner"
          className="rounded-lg border border-amber-400/60 bg-caution-50 p-4"
        >
          <p className="text-sm font-semibold uppercase tracking-[0.08em] text-ink-950">
            {result.research_demo.label}
          </p>
          <p className="mt-1 text-sm leading-relaxed text-ink-800">{result.research_demo.note}</p>
          <p className="mt-1 text-xs text-ink-600">
            Source: DICOM ({result.research_demo.profile ?? "unknown profile"})
            {result.research_demo.display_space ? ` · shown on ${result.research_demo.display_space}` : ""}
          </p>
        </div>
      ) : null}

      {error ? (
        <div
          role="alert"
          className="flex flex-col items-center justify-center space-y-4 rounded-lg border border-red-200 bg-red-50 p-8 text-center"
        >
          <FileX className="h-10 w-10 text-red-600" aria-hidden />
          <div>
            <h2 className="font-semibold text-red-800">Could not reach the analysis service</h2>
            <p className="mt-1 text-sm text-red-700">{error}</p>
          </div>
          <button
            type="button"
            id="retry-connection-btn"
            onClick={() => {
              setError(null);
              setPollKey((k) => k + 1);
            }}
            className="inline-flex items-center gap-2 rounded-lg bg-accent-700 px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-accent-600"
          >
            <RotateCcw className="h-4 w-4" aria-hidden />
            Retry connection
          </button>
        </div>
      ) : !job ? (
        <div className="flex flex-col items-center justify-center space-y-3 rounded-lg border border-slate-200 bg-white p-12">
          <Loader2 className="h-7 w-7 animate-spin text-accent-700" aria-hidden />
          <p className="text-sm text-ink-500">Loading job status…</p>
        </div>
      ) : (
        <>
          <section
            aria-label="Execution status"
            className="space-y-6 rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
          >
            <div className="flex items-center justify-between">
              <h2 className="text-lg font-semibold text-ink-950">Execution status</h2>
              <div className="flex items-center gap-2">
                <StatusIcon status={job.status} />
                <span
                  className={`text-sm font-semibold ${statusTone(job.status)}`}
                  role="status"
                  aria-live="polite"
                >
                  {job.status}
                </span>
              </div>
            </div>

            <div className="space-y-2">
              <div className="flex justify-between font-mono text-xs text-ink-500">
                <span>Progress</span>
                <span className="tabular-nums">{job.progress}%</span>
              </div>
              <div
                className="h-2 overflow-hidden rounded-full bg-slate-200"
                role="progressbar"
                aria-valuenow={job.progress}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-label="Inference progress"
              >
                <div
                  className={`h-full rounded-full transition-all duration-500 ease-out ${
                    job.status === "FAILED" ? "bg-red-600" : "bg-accent-700"
                  }`}
                  style={{ width: `${job.progress}%` }}
                />
              </div>
            </div>

            <dl className="grid gap-x-6 gap-y-2 border-t border-slate-100 pt-4 text-sm sm:grid-cols-2">
              <div className="flex justify-between gap-4">
                <dt className="text-ink-500">Inference source</dt>
                <dd className="font-medium text-ink-700">{job.inference_source}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-ink-500">Model version</dt>
                <dd className="font-medium text-ink-700">
                  {job.model_version ?? "Not registered"}
                </dd>
              </div>
              {result?.provenance && (
                <>
                  <div className="flex justify-between gap-4">
                    <dt className="text-ink-500">Checkpoint ID</dt>
                    <dd className="font-medium text-ink-700">
                      {result.provenance.checkpoint_id ?? "N/A"}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-4">
                    <dt className="text-ink-500">Timestamp</dt>
                    <dd className="font-medium text-ink-700">
                      {result.provenance.inference_timestamp ? new Date(result.provenance.inference_timestamp).toLocaleString() : "N/A"}
                    </dd>
                  </div>
                </>
              )}
            </dl>

            {job.status === "FAILED" && (
              <div role="alert" className="space-y-4 rounded-lg border border-red-200 bg-red-50 p-5">
                <div>
                  <h3 className="text-base font-semibold text-red-900">Analysis failed</h3>
                  {job.error_code && (
                    <p className="mt-0.5 text-xs font-mono font-medium text-red-700">
                      Error: {job.error_code}
                    </p>
                  )}
                  <p className="mt-1 text-sm text-red-700">
                    {job.error_message || "The analysis job encountered an error while processing."}
                  </p>
                </div>
                {rerunError && (
                  <p className="text-xs font-medium text-red-700">
                    {rerunError}
                  </p>
                )}
                {caseId && (
                  <div>
                    <button
                      type="button"
                      id="rerun-analysis-btn"
                      disabled={isRerunning}
                      onClick={handleRerun}
                      className="inline-flex items-center gap-2 rounded-lg bg-red-700 px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-red-800 disabled:cursor-not-allowed disabled:opacity-60"
                    >
                      {isRerunning ? (
                        <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
                      ) : (
                        <RotateCcw className="h-4 w-4" aria-hidden />
                      )}
                      <span>{isRerunning ? "Starting analysis…" : "Rerun analysis"}</span>
                    </button>
                  </div>
                )}
              </div>
            )}
          </section>

          {/* How much this study resembles the model's reference data sits
              ABOVE every prediction, because it qualifies all of them. A
              reader must pass it before reaching a grade, not find it as a
              footnote afterwards. */}
          {result && (
            <ErrorBoundary
              fallbackTitle="Input similarity could not be displayed."
              fallbackMessage="An unexpected error occurred while rendering the input-similarity panel. Treat this result's similarity to the model's reference data as unassessed."
            >
              <InputSimilarityPanel similarity={result.input_similarity} />
            </ErrorBoundary>
          )}

          {/* Above everything derived from the segmentation, and first among
              the two input checks: a sequence in the wrong slot does not
              degrade the result, it invalidates it. */}
          {result && (
            <ErrorBoundary
              fallbackTitle="The slot-plausibility check could not be displayed."
              fallbackMessage="An unexpected error occurred while rendering the slot-plausibility panel. Treat the slot assignment for this study as unchecked."
            >
              <SlotPlausibilityPanel slots={result.slot_plausibility} />
            </ErrorBoundary>
          )}

          {/* AI analysis sits above the measurements it is derived alongside,
              but is rendered independently of them: a failed classification
              leaves everything below fully usable. */}
          {result && (
            <ErrorBoundary
              fallbackTitle="Tumour classification could not be displayed."
              fallbackMessage="An unexpected error occurred while rendering the classification panel. Volume measurements and the viewer are unaffected."
            >
              <ClassificationPanel classification={result.classification} />
            </ErrorBoundary>
          )}

          {/* The WHO grade is a THIRD independent prediction and sits in its
              own boundary for the same reason: a grade that cannot render
              must not take the tumour type, the measurements or the viewer
              down with it. */}
          {result && (
            <ErrorBoundary
              fallbackTitle="WHO CNS grade could not be displayed."
              fallbackMessage="An unexpected error occurred while rendering the WHO grade panel. Tumour classification, volume measurements and the viewer are unaffected."
            >
              <WhoGradePanel whoGrade={result.who_grade} />
            </ErrorBoundary>
          )}

          {result && caseId && (
            <ErrorBoundary
              fallbackTitle="Demographic and clinical context could not be displayed."
              fallbackMessage="The grade and tumour type above are unchanged. This record is not an input to either model."
            >
              <ClinicalContextBesideResult caseId={caseId} />
            </ErrorBoundary>
          )}

          {result && (
            <section aria-label="Volume measurements" className="space-y-6">
              <div className="flex items-center gap-3">
                <h2 className="font-display text-2xl text-ink-950">
                  Volume measurements
                </h2>
                {result.measurements?.synthetic ? (
                  <span className="rounded-full border border-amber-400/40 bg-caution-50 px-3 py-1 text-xs font-semibold uppercase tracking-wider text-caution-800">
                    Synthetic
                  </span>
                ) : (
                  <span className="rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-semibold uppercase tracking-wider text-ink-500">
                    Model output
                  </span>
                )}
              </div>

              <ErrorBoundary
                fallbackTitle="Segmentation correction could not be displayed."
                fallbackMessage="An unexpected error occurred while rendering the correction panel. The model's own segmentation and measurements are unaffected."
              >
                <CorrectionPanel
                  resultId={result.result_id}
                  correction={result.correction}
                  modelMeasurements={result.measurements}
                  onChanged={() => setPollKey((k) => k + 1)}
                />
              </ErrorBoundary>

              <ErrorBoundary
                fallbackTitle="Tumour burden could not be displayed."
                fallbackMessage="An unexpected error occurred while rendering the nested-region measurements. The per-label breakdown below is unaffected."
              >
                <TumorBurdenPanel
                  composites={result.measurements?.composites}
                  nonEnhancing={result.measurements?.non_enhancing}
                  derived={result.measurements?.derived}
                  provenance={
                    result.provenance
                      ? {
                          modelVersion: result.provenance.model_version,
                          checkpointId: result.provenance.checkpoint_id,
                        }
                      : null
                  }
                />
              </ErrorBoundary>

              <div className="grid gap-6 md:grid-cols-2">
                <div
                  data-testid="total-foreground-volume"
                  className="flex flex-col justify-center rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
                >
                  <p className="text-sm font-medium text-ink-500">
                    Total foreground volume
                  </p>
                  <p className="mt-2 flex items-baseline gap-2">
                    <span className="font-display text-4xl tabular-nums text-ink-950">
                      {result.measurements?.foreground_volume_cm3 != null
                        ? result.measurements.foreground_volume_cm3.toFixed(2)
                        : "0.00"}
                    </span>
                    <span className="font-medium text-ink-500">cm³</span>
                  </p>
                  <p className="mt-1 text-xs tabular-nums text-ink-500">
                    {(result.measurements?.foreground_voxels ?? 0).toLocaleString()} voxels ·{" "}
                    {(result.measurements?.foreground_volume_mm3 ?? 0).toFixed(0)} mm³
                  </p>
                </div>

                <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
                  <h3 className="text-sm font-medium text-ink-500">
                    Per-label breakdown
                  </h3>
                  <ul className="space-y-3">
                    {result.measurements?.regions && result.measurements.regions.map((region) => {
                      const config = REGION_CONFIG[region.label];
                      const name = region.region;
                      return (
                        <li
                          key={name}
                          className="flex items-center justify-between gap-4"
                        >
                          <span className="flex items-center gap-3">
                            <span
                              className="inline-block h-3 w-3 flex-shrink-0 rounded-full"
                              style={{ backgroundColor: config?.color ?? "#64748b" }}
                              aria-hidden
                            />
                            <span className="font-medium text-ink-700">
                              {config?.name ?? name}
                            </span>
                            <span className="text-xs text-ink-500">
                              {config?.fullName ?? name}
                            </span>
                          </span>
                          <span className="whitespace-nowrap tabular-nums text-ink-700">
                            {region.volume_cm3 != null ? region.volume_cm3.toFixed(2) : "0.00"}{" "}
                            <span className="text-xs text-ink-500">cm³</span>
                          </span>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              </div>

              {result.evaluation?.available && (
                <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
                  <h3 className="text-sm font-medium text-ink-500">
                    Evaluation Metrics (Ground Truth Available)
                  </h3>
                  <GroundTruthConventionNote
                    evaluation={result.evaluation}
                    className="text-xs text-ink-500"
                  />
                  <div className="grid gap-4 sm:grid-cols-2">
                    <div className="flex flex-col rounded-md border border-slate-100 bg-slate-50 p-4">
                       <p className="text-xs font-semibold text-ink-500 uppercase">Mean Dice — WT/TC/ET</p>
                       <p className="mt-1 text-2xl font-mono text-ink-900" data-testid="mean-composite-dice">
                          {result.evaluation.mean_composite_dice?.value != null ? result.evaluation.mean_composite_dice.value.toFixed(4) : "N/A"}
                       </p>
                       <p className="mt-1 text-xs text-ink-500">BraTS convention</p>
                    </div>
                    <div className="flex flex-col rounded-md border border-slate-100 bg-slate-50 p-4">
                       <p className="text-xs font-semibold text-ink-500 uppercase">Mean HD95 — WT/TC/ET (mm)</p>
                       <p className="mt-1 text-2xl font-mono text-ink-900">
                          {result.evaluation.mean_composite_hd95?.value_mm != null ? result.evaluation.mean_composite_hd95.value_mm.toFixed(2) : "N/A"}
                       </p>
                       <p className="mt-1 text-xs text-ink-500">BraTS convention</p>
                    </div>
                  </div>

                  {result.evaluation.per_composite && (
                    <div className="border-t border-slate-100 pt-4">
                      <table className="w-full text-left text-sm text-ink-700">
                        <thead>
                          <tr className="text-ink-500">
                            <th className="pb-2 font-medium">Nested region</th>
                            <th className="pb-2 font-medium">Dice</th>
                            <th className="pb-2 font-medium">HD95 (mm)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono">
                          {result.evaluation.per_composite.map((c) => (
                            <tr key={c.key} data-testid={`composite-metric-${c.key}`}>
                              <td className="py-2 font-sans font-medium text-ink-900">{c.class_name}</td>
                              <td className="py-2">{c.dice?.value != null ? c.dice.value.toFixed(4) : "N/A"}</td>
                              <td className="py-2">{c.hd95?.defined && c.hd95.value_mm != null ? c.hd95.value_mm.toFixed(2) : "N/A"}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                  {result.evaluation.per_class && (
                     <div className="mt-4 border-t border-slate-100 pt-4">
                        <p className="pb-2 text-xs text-ink-500">
                          Per-label classes. Their mean is{" "}
                          {result.evaluation.mean_dice?.value != null
                            ? result.evaluation.mean_dice.value.toFixed(4)
                            : "N/A"}{" "}
                          Dice — computed over a different region set than the
                          WT/TC/ET mean above, and not interchangeable with it.
                        </p>
                        <table className="w-full text-left text-sm text-ink-700">
                          <thead>
                             <tr className="text-ink-500">
                               <th className="pb-2 font-medium">Class</th>
                               <th className="pb-2 font-medium">Dice</th>
                               <th className="pb-2 font-medium">HD95 (mm)</th>
                             </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100 font-mono">
                             {result.evaluation.per_class.map((c) => (
                               <tr key={c.label}>
                                 <td className="py-2 font-sans font-medium text-ink-900">{c.class_name}</td>
                                 <td className="py-2">{c.dice?.value != null ? c.dice.value.toFixed(4) : "N/A"}</td>
                                 <td className="py-2">{c.hd95?.defined && c.hd95.value_mm != null ? c.hd95.value_mm.toFixed(2) : "N/A"}</td>
                               </tr>
                             ))}
                          </tbody>
                        </table>
                     </div>
                  )}
                </div>
              )}

              <ExportRow resultId={result.result_id} />

              <div className="grid gap-3 sm:grid-cols-2">
                <button
                  type="button"
                  onClick={() => navigate(`/app/cases/${caseId}/viewer?job=${encodeURIComponent(jobId)}`)}
                  className="flex w-full items-center justify-center gap-2 rounded-lg border border-accent-700 bg-accent-700 p-4 font-semibold text-white transition-colors hover:bg-accent-600"
                >
                  <Eye className="h-5 w-5" aria-hidden />
                  Open medical image viewer
                </button>
                <button
                  type="button"
                  onClick={() => navigate(`/app/cases/${caseId}/jobs/${jobId}/report`)}
                  className="flex w-full items-center justify-center gap-2 rounded-lg border border-slate-200 bg-white p-4 font-semibold text-ink-700 transition-colors hover:bg-slate-50"
                >
                  <FileText className="h-5 w-5" aria-hidden />
                  View full report
                </button>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}

/**
 * Downloads for the numbers and the mask.
 *
 * Both go through the API client rather than a plain anchor, so the session
 * cookie and the 401-refresh apply; an anchor straight to the API path would
 * silently fail on an expired session.
 */
function ExportRow({ resultId }: { resultId: string }) {
  const [busy, setBusy] = useState<"csv" | "nifti" | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function run(kind: "csv" | "nifti") {
    setBusy(kind);
    setError(null);
    try {
      if (kind === "csv") {
        await downloadMeasurementsCsv(resultId);
      } else {
        await downloadSegmentation(resultId);
      }
    } catch (err) {
      setError(
        err instanceof ApiError ? err.message : "The download could not be started.",
      );
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="space-y-2 rounded-lg border border-slate-200 bg-white p-4" data-testid="export-row">
      <h3 className="text-sm font-medium text-ink-500">Export</h3>
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => void run("csv")}
          disabled={busy !== null}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 text-sm font-semibold text-ink-700 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {busy === "csv" ? (
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
          ) : (
            <Download className="h-4 w-4" aria-hidden />
          )}
          Measurements (CSV)
        </button>
        <button
          type="button"
          onClick={() => void run("nifti")}
          disabled={busy !== null}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 text-sm font-semibold text-ink-700 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {busy === "nifti" ? (
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
          ) : (
            <Download className="h-4 w-4" aria-hidden />
          )}
          Segmentation (NIfTI)
        </button>
      </div>
      {error && (
        <p role="alert" className="text-xs font-medium text-red-700">
          {error}
        </p>
      )}
      <p className="text-xs text-ink-500">
        The CSV holds one row per region with the case, result and model
        identifiers on every row, so rows from several cases concatenate into one
        sheet. The NIfTI is this job&apos;s own segmentation, named after the
        result it came from.
      </p>
    </div>
  );
}

/**
 * States what this result is, from its verified provenance. Before the result
 * exists (job queued/running) only the general research disclaimer is shown.
 */
function ResultProvenanceBanner({ assessment }: { assessment: ProvenanceAssessment | null }) {
  if (!assessment) {
    return (
      <p className="rounded-lg border border-slate-200 bg-white p-4 text-sm text-ink-600" role="status">
        Research / decision-support prototype. Results are not a diagnosis and are
        not clinically validated.
      </p>
    );
  }
  if (assessment.kind === "real") {
    return (
      <div className="rounded-lg border border-accent-700/30 bg-accent-700/5 p-4" role="status" data-provenance="real">
        <h2 className="text-sm font-semibold text-ink-900">Trained 3D U-Net result</h2>
        <p className="text-sm leading-relaxed text-ink-700">
          Segmentation produced by the trained model (version{" "}
          <span className="font-mono">{assessment.modelVersion}</span>) from this case&apos;s
          four MRI modalities. Research prototype output — not a diagnosis and not
          clinically validated.
        </p>
      </div>
    );
  }
  if (assessment.kind === "synthetic") {
    return (
      <div className="flex items-start gap-3 rounded-lg border border-amber-400/40 bg-caution-50 p-4" role="status" data-provenance="synthetic">
        <TestTube2 className="mt-0.5 h-5 w-5 flex-shrink-0 text-amber-700" aria-hidden />
        <div className="space-y-1">
          <h2 className="text-sm font-semibold text-caution-800">Synthetic demo result</h2>
          <p className="text-sm leading-relaxed text-caution-800">
            Mock inference was explicitly enabled on this server. The segmentation
            and measurements below come from a generated geometric shape, not a
            trained model, and must not be used for diagnosis or treatment.
          </p>
        </div>
      </div>
    );
  }
  return (
    <div className="flex items-start gap-3 rounded-lg border border-red-300 bg-red-50 p-4" role="alert" data-provenance="invalid">
      <ShieldAlert className="mt-0.5 h-5 w-5 flex-shrink-0 text-red-600" aria-hidden />
      <div className="space-y-1">
        <h2 className="text-sm font-semibold text-red-900">Result provenance could not be verified</h2>
        <p className="text-sm text-red-800">
          Do not treat the output below as a model prediction.
        </p>
        <ul className="list-disc pl-5 text-sm text-red-800">
          {assessment.issues.map((issue) => (
            <li key={issue}>{issue}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}
