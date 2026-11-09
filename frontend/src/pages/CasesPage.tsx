/**
 * Worklist: the account's own cases, newest first.
 *
 * Before this existed the only way back to earlier work was the last ten jobs
 * on the home page, so a case uploaded yesterday was effectively lost. Each row
 * carries enough to decide what to open — status, what was uploaded, where the
 * most recent analysis got to — and links straight to the result when there is
 * one, because the backend folds the latest job into the row.
 *
 * Deletion is irreversible and removes files from disk, so it asks first, names
 * what will go, and requires a second explicit click.
 */

import {
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Eye,
  FileText,
  Loader2,
  CalendarClock,
  Trash2,
  Upload,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { deleteCase, fetchCases, fetchSubjects } from "../lib/api";
import { ApiError, type CaseSummary, type SubjectResponse } from "../types/api";
import { TimepointDialog } from "../components/longitudinal/TimepointDialog";

const PAGE_SIZE = 25;

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "—";
  const mb = bytes / (1024 * 1024);
  if (mb < 1) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${mb.toFixed(1)} MB`;
}

function formatTimestamp(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return iso;
  return parsed.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function AnalysisCell({ row }: { row: CaseSummary }) {
  if (row.latest_job_status === null) {
    return <span className="text-ink-500">Not started</span>;
  }
  if (row.latest_job_status === "COMPLETED") {
    return (
      <span className="inline-flex items-center gap-1.5 font-medium text-emerald-700">
        <CheckCircle2 className="h-4 w-4" aria-hidden />
        Completed
      </span>
    );
  }
  if (row.latest_job_status === "FAILED") {
    return (
      <span className="inline-flex items-center gap-1.5 font-medium text-red-700">
        <AlertTriangle className="h-4 w-4" aria-hidden />
        Failed
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 font-medium text-accent-700">
      <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
      {row.latest_job_status}
      {row.latest_job_progress != null ? ` · ${row.latest_job_progress}%` : ""}
    </span>
  );
}

export function CasesPage() {
  const [rows, setRows] = useState<CaseSummary[] | null>(null);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [pendingDelete, setPendingDelete] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [pendingTimepoint, setPendingTimepoint] = useState<string | null>(null);
  // Loaded once for the assignment dialog's subject picker; a failure here must
  // not break the listing, so the dialog simply offers no subjects.
  const [subjects, setSubjects] = useState<SubjectResponse[]>([]);

  const load = useCallback(async (nextOffset: number) => {
    try {
      const body = await fetchCases(PAGE_SIZE, nextOffset);
      setRows(body.cases);
      setTotal(body.total);
      setError(null);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.message
          : "Could not load your cases. Check that the backend is running, then reload.",
      );
    }
  }, []);

  useEffect(() => {
    void load(offset);
  }, [load, offset]);

  useEffect(() => {
    fetchSubjects()
      .then((body) => setSubjects(body.subjects))
      .catch(() => setSubjects([]));
  }, []);

  async function handleDelete(caseId: string) {
    setDeleting(caseId);
    setDeleteError(null);
    try {
      await deleteCase(caseId);
      setPendingDelete(null);
      // A deletion can empty the last page, so reload from a valid offset.
      const nextOffset = rows && rows.length === 1 && offset > 0 ? offset - PAGE_SIZE : offset;
      setOffset(nextOffset);
      await load(nextOffset);
    } catch (err) {
      setDeleteError(
        err instanceof ApiError ? err.message : "Could not delete this case. Please try again.",
      );
    } finally {
      setDeleting(null);
    }
  }

  const page = Math.floor(offset / PAGE_SIZE) + 1;
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="mx-auto max-w-6xl space-y-6 px-4 py-10">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-3xl text-ink-950">Your cases</h1>
          <p className="mt-1 text-sm text-ink-500">
            Only cases uploaded by your account are listed.
            {total > 0 ? ` ${total} in total.` : ""}
          </p>
        </div>
        <Link
          to="/app/upload"
          className="inline-flex items-center gap-2 rounded-lg bg-accent-700 px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-accent-600"
        >
          <Upload className="h-4 w-4" aria-hidden />
          Upload a case
        </Link>
      </header>

      {error && (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
          {error}
        </div>
      )}

      {deleteError && (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
          {deleteError}
        </div>
      )}

      {rows === null && !error ? (
        <div className="flex flex-col items-center justify-center space-y-3 rounded-lg border border-slate-200 bg-white p-12">
          <Loader2 className="h-6 w-6 animate-spin text-accent-700" aria-hidden />
          <p className="text-sm text-ink-500">Loading your cases…</p>
        </div>
      ) : rows !== null && rows.length === 0 ? (
        <div className="rounded-lg border border-slate-200 bg-white p-12 text-center">
          <h2 className="font-display text-xl text-ink-950">No cases yet</h2>
          <p className="mx-auto mt-2 max-w-md text-sm text-ink-500">
            Upload a four-modality BraTS case to run an analysis. It will appear
            here afterwards.
          </p>
        </div>
      ) : (
        rows !== null && (
          <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
            <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
              <caption className="sr-only">
                Your uploaded cases, newest first, with the status of each
                case&apos;s most recent analysis.
              </caption>
              <thead className="bg-slate-50 text-xs uppercase tracking-wider text-ink-500">
                <tr>
                  <th scope="col" className="px-4 py-3 font-semibold">Case</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Subject</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Uploaded</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Sequences</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Size</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Analysis</th>
                  <th scope="col" className="px-4 py-3 font-semibold">
                    <span className="sr-only">Actions</span>
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {rows.map((row) => (
                  <tr key={row.case_id} data-testid={`case-row-${row.case_id}`}>
                    <th scope="row" className="px-4 py-3 text-left font-normal">
                      <span className="font-mono text-xs text-ink-700" title={row.case_id}>
                        {row.case_id.slice(0, 8)}…
                      </span>
                      <span className="mt-0.5 block text-xs text-ink-500">{row.status}</span>
                    </th>
                    <td className="px-4 py-3 text-xs">
                      {row.subject_label ? (
                        <>
                          <span className="block font-medium text-ink-900">
                            {row.subject_label}
                          </span>
                          <span className="mt-0.5 block text-ink-500">
                            {row.study_date ?? (
                              <span className="text-caution-800">No date</span>
                            )}
                            {row.timepoint_label ? ` · ${row.timepoint_label}` : ""}
                          </span>
                        </>
                      ) : (
                        <span className="text-ink-500">Not assigned</span>
                      )}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-xs text-ink-700">
                      {formatTimestamp(row.created_at)}
                    </td>
                    <td className="px-4 py-3">
                      <span className="flex flex-wrap gap-1">
                        {row.modalities_present.map((modality) => (
                          <span
                            key={modality}
                            className={
                              modality === "seg"
                                ? "rounded bg-emerald-50 px-1.5 py-0.5 text-xs font-medium text-emerald-700"
                                : "rounded bg-accent-700/10 px-1.5 py-0.5 text-xs font-medium text-accent-700"
                            }
                          >
                            {modality === "seg" ? "ground truth" : modality}
                          </span>
                        ))}
                        {row.modalities_present.length === 0 && (
                          <span className="text-xs text-ink-500">None</span>
                        )}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 tabular-nums text-xs text-ink-700">
                      {formatBytes(row.total_bytes)}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-xs">
                      <AnalysisCell row={row} />
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex items-center justify-end gap-1.5">
                        <Link
                          to={`/app/cases/${row.case_id}/tumor-board`}
                          className="inline-flex items-center gap-1 rounded border border-slate-200 px-2 py-1 text-xs font-medium text-ink-700 transition-colors hover:bg-slate-50"
                        >
                          Tumor board
                        </Link>
                        {row.latest_job_id && (
                          <Link
                            to={`/app/cases/${row.case_id}/jobs/${row.latest_job_id}`}
                            className="inline-flex items-center gap-1 rounded border border-slate-200 px-2 py-1 text-xs font-medium text-ink-700 transition-colors hover:bg-slate-50"
                          >
                            <FileText className="h-3.5 w-3.5" aria-hidden />
                            Result
                          </Link>
                        )}
                        <Link
                          to={`/app/cases/${row.case_id}/viewer${
                            row.latest_job_id
                              ? `?job=${encodeURIComponent(row.latest_job_id)}`
                              : ""
                          }`}
                          className="inline-flex items-center gap-1 rounded border border-slate-200 px-2 py-1 text-xs font-medium text-ink-700 transition-colors hover:bg-slate-50"
                        >
                          <Eye className="h-3.5 w-3.5" aria-hidden />
                          Viewer
                        </Link>
                        <button
                          type="button"
                          onClick={() => setPendingTimepoint(row.case_id)}
                          className="inline-flex items-center gap-1 rounded border border-slate-200 px-2 py-1 text-xs font-medium text-ink-700 transition-colors hover:bg-slate-50"
                          aria-label={`Set subject and timepoint for case ${row.case_id}`}
                        >
                          <CalendarClock className="h-3.5 w-3.5" aria-hidden />
                          Timepoint
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setDeleteError(null);
                            setPendingDelete(row.case_id);
                          }}
                          className="inline-flex items-center gap-1 rounded border border-slate-200 px-2 py-1 text-xs font-medium text-red-700 transition-colors hover:bg-red-50"
                          aria-label={`Delete case ${row.case_id}`}
                        >
                          <Trash2 className="h-3.5 w-3.5" aria-hidden />
                          Delete
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )
      )}

      {pages > 1 && (
        <nav className="flex items-center justify-between" aria-label="Pagination">
          <button
            type="button"
            disabled={offset === 0}
            onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-3 py-1.5 text-sm font-medium text-ink-700 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <ChevronLeft className="h-4 w-4" aria-hidden />
            Previous
          </button>
          <span className="text-sm text-ink-500">
            Page {page} of {pages}
          </span>
          <button
            type="button"
            disabled={offset + PAGE_SIZE >= total}
            onClick={() => setOffset(offset + PAGE_SIZE)}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-3 py-1.5 text-sm font-medium text-ink-700 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Next
            <ChevronRight className="h-4 w-4" aria-hidden />
          </button>
        </nav>
      )}

      {pendingTimepoint && rows && (
        <TimepointDialog
          row={rows.find((row) => row.case_id === pendingTimepoint)!}
          subjects={subjects}
          onCancel={() => setPendingTimepoint(null)}
          onSaved={() => {
            setPendingTimepoint(null);
            void load(offset);
          }}
        />
      )}

      {pendingDelete && (
        <DeleteDialog
          caseId={pendingDelete}
          row={rows?.find((row) => row.case_id === pendingDelete) ?? null}
          busy={deleting === pendingDelete}
          onCancel={() => setPendingDelete(null)}
          onConfirm={() => void handleDelete(pendingDelete)}
        />
      )}
    </div>
  );
}

/**
 * Names exactly what is about to be destroyed before destroying it. Deletion
 * removes the uploaded volumes from disk along with every analysis of them, and
 * there is no undo, so the count is spelled out rather than implied.
 */
function DeleteDialog({
  caseId,
  row,
  busy,
  onCancel,
  onConfirm,
}: {
  caseId: string;
  row: CaseSummary | null;
  busy: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  const analyses = row?.job_count ?? 0;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-ink-950/40 p-4">
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="delete-case-title"
        data-testid="delete-case-dialog"
        className="w-full max-w-md space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow-xl"
      >
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-5 w-5 flex-shrink-0 text-red-600" aria-hidden />
          <div className="space-y-1">
            <h2 id="delete-case-title" className="text-base font-semibold text-ink-950">
              Delete this case?
            </h2>
            <p className="text-sm text-ink-700">
              This permanently removes the uploaded MRI volumes from the server,
              along with{" "}
              {analyses === 1 ? "its 1 analysis" : `its ${analyses} analyses`} and
              every segmentation and report produced from{" "}
              {analyses === 1 ? "it" : "them"}. It cannot be undone.
            </p>
            <p className="font-mono text-xs text-ink-500">{caseId}</p>
          </div>
        </div>
        <div className="flex justify-end gap-2">
          <button
            type="button"
            onClick={onCancel}
            disabled={busy}
            className="rounded-lg border border-slate-200 px-4 py-2 text-sm font-semibold text-ink-700 transition-colors hover:bg-slate-50 disabled:opacity-60"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={onConfirm}
            disabled={busy}
            className="inline-flex items-center gap-2 rounded-lg bg-red-700 px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-red-800 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {busy && <Loader2 className="h-4 w-4 animate-spin" aria-hidden />}
            {busy ? "Deleting…" : "Delete permanently"}
          </button>
        </div>
      </div>
    </div>
  );
}
