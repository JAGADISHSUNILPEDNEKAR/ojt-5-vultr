/**
 * Tumor board packet: one de-identified document for a case discussion.
 *
 * The preview is the server's account of what will be included. Generating
 * sends capture ids only. De-identification stays on; this page has no control
 * that turns it off.
 */

import { ArrowLeft, Download, FileText, Loader2, AlertTriangle } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";

import { IngestDeidentificationNotice } from "../components/deidentification/IngestDeidentificationNotice";
import { fetchTumorBoardPreview, requestTumorBoardPacket } from "../lib/api";
import { ApiError, type TumorBoardPreview, type TumorBoardSectionPreview } from "../types/api";

type PdfStatus = "idle" | "generating" | "ready" | "error";

function downloadUrl(url: string, filename: string) {
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
}

function statusLabel(status: TumorBoardSectionPreview["status"]): string {
  if (status === "included") return "Included";
  if (status === "partial") return "Partial";
  return "Unavailable";
}

export function TumorBoardPage() {
  const { caseId } = useParams<{ caseId: string }>();
  const [preview, setPreview] = useState<TumorBoardPreview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pdfStatus, setPdfStatus] = useState<PdfStatus>("idle");
  const [pdfError, setPdfError] = useState<string | null>(null);
  const [pdfUrl, setPdfUrl] = useState<string | null>(null);
  const [pdfFilename, setPdfFilename] = useState<string | null>(null);
  const generatingRef = useRef(false);

  useEffect(() => {
    if (!caseId) return;
    let cancelled = false;
    setPreview(null);
    setError(null);
    void fetchTumorBoardPreview(caseId)
      .then((body) => {
        if (!cancelled) setPreview(body);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setError(err instanceof ApiError ? err.message : "The packet preview could not be loaded.");
      });
    return () => {
      cancelled = true;
    };
  }, [caseId]);

  useEffect(() => {
    return () => {
      if (pdfUrl) URL.revokeObjectURL(pdfUrl);
    };
  }, [pdfUrl]);

  async function generatePacket() {
    if (generatingRef.current || !preview || !caseId) return;
    generatingRef.current = true;
    setPdfStatus("generating");
    setPdfError(null);
    try {
      const { blob, filename } = await requestTumorBoardPacket(
        caseId,
        preview.captures.map((capture) => capture.capture_id),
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
      setPdfError(err instanceof ApiError ? err.message : "The packet could not be generated.");
    } finally {
      generatingRef.current = false;
    }
  }

  if (!caseId) {
    return null;
  }

  if (error) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-16 text-center">
        <h1 className="font-display text-2xl text-red-700">Packet preview unavailable</h1>
        <p className="mt-2 text-ink-500" role="alert">
          {error}
        </p>
        <Link to="/app/cases" className="mt-6 inline-flex text-accent-700 hover:underline">
          Return to cases
        </Link>
      </div>
    );
  }

  if (!preview) {
    return (
      <div className="flex flex-col items-center justify-center space-y-3 p-12">
        <Loader2 className="h-7 w-7 animate-spin text-accent-700" />
        <p className="text-sm text-ink-500">Loading packet preview…</p>
      </div>
    );
  }

  const backTo = preview.subject_id
    ? `/app/subjects/${preview.subject_id}`
    : "/app/cases";

  return (
    <div className="mx-auto max-w-3xl space-y-6 px-4 py-10">
      <Link
        to={backTo}
        className="inline-flex items-center gap-2 text-sm font-medium text-ink-500 transition-colors hover:text-ink-900"
      >
        <ArrowLeft className="h-4 w-4" aria-hidden />
        {preview.subject_id ? "Back to subject" : "Back to cases"}
      </Link>

      <header className="space-y-2">
        <p className="text-xs font-semibold uppercase tracking-[0.14em] text-accent-700">
          Research prototype
        </p>
        <h1 className="font-display text-3xl text-ink-950">Tumor board packet</h1>
        <p className="text-sm text-ink-600">
          One document for discussion. It combines stored measurements, entered
          records and calculated response categories. It does not add a diagnosis.
        </p>
      </header>

      <section
        aria-label="De-identification"
        data-testid="deidentification-notice"
        className="rounded-lg border border-slate-300 bg-slate-50 p-4 text-sm leading-relaxed text-ink-800"
      >
        <p className="font-semibold text-ink-950">De-identification is on</p>
        <p className="mt-1">{preview.deidentification.statement}</p>
        <p className="mt-2 text-xs text-ink-600">
          Profile {preview.deidentification.profile_id} version {preview.deidentification.version}.
          This cannot be turned off. This is packet presentation, not ingest de-identification.
        </p>
      </section>

      <IngestDeidentificationNotice record={preview.ingest_deidentification} />

      <section aria-label="Packet sections" className="space-y-3">
        <h2 className="font-display text-xl text-ink-950">What will be included</h2>
        <ul className="divide-y divide-slate-200 rounded-lg border border-slate-200 bg-white">
          {preview.sections.map((section) => (
            <li key={section.id} className="px-4 py-3" data-testid={`section-${section.id}`}>
              <div className="flex items-baseline justify-between gap-3">
                <p className="text-sm font-semibold text-ink-900">{section.title}</p>
                <span
                  className={
                    section.status === "unavailable"
                      ? "text-xs font-semibold text-amber-800"
                      : section.status === "partial"
                        ? "text-xs font-semibold text-amber-800"
                        : "text-xs font-semibold text-emerald-800"
                  }
                >
                  {statusLabel(section.status)}
                </span>
              </div>
              <p className="mt-1 text-sm text-ink-600">{section.detail}</p>
            </li>
          ))}
        </ul>
        {preview.capture_omission && (
          <p className="text-sm text-ink-600">{preview.capture_omission}</p>
        )}
      </section>

      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          data-testid="generate-tumor-board-packet"
          onClick={() => void generatePacket()}
          disabled={pdfStatus === "generating"}
          aria-busy={pdfStatus === "generating"}
          className="inline-flex items-center gap-2 rounded bg-ink-900 px-3 py-1.5 text-sm font-medium text-white shadow hover:bg-ink-800 transition-colors disabled:cursor-not-allowed disabled:opacity-60"
        >
          {pdfStatus === "generating" ? (
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
          ) : (
            <FileText className="h-4 w-4" aria-hidden />
          )}
          {pdfStatus === "generating" ? "Generating packet…" : "Generate packet"}
        </button>
        {pdfStatus === "ready" && pdfUrl && pdfFilename && (
          <a
            href={pdfUrl}
            download={pdfFilename}
            data-testid="tumor-board-download"
            className="inline-flex items-center gap-2 text-sm font-medium text-accent-700 hover:underline"
          >
            <Download className="h-4 w-4" aria-hidden />
            Download {pdfFilename}
          </a>
        )}
      </div>

      {pdfStatus === "generating" && (
        <p className="text-sm text-ink-500" data-testid="tumor-board-generating">
          Assembling the packet from stored records.
        </p>
      )}

      {pdfStatus === "error" && pdfError && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-lg border border-amber-400/40 bg-caution-50 p-4"
        >
          <AlertTriangle className="mt-0.5 h-5 w-5 flex-shrink-0 text-amber-700" aria-hidden />
          <p className="text-sm text-caution-800">{pdfError}</p>
        </div>
      )}
    </div>
  );
}
