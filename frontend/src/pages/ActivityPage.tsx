/**
 * Audit trail for this account.
 *
 * The heading is "Audit Trail" because reads and writes are recorded and
 * hash-chained. The page still says exactly what that does not mean: the
 * §7.12 sentence from the API `scope_note` is rendered verbatim. Verification
 * status comes from the server's recompute. A chain is described as valid
 * only when that object says `valid`.
 *
 * Field names appear without their values. The feed answers "who changed the
 * IDH status", not "to what".
 */

import { Download, Eye, FileClock, Info, Loader2, ShieldAlert, Trash2 } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { roleLabel } from "../lib/audit";
import { fetchActivity } from "../lib/api";
import {
  ApiError,
  type ActivityEventResponse,
  type AuditVerificationResponse,
} from "../types/api";

const PAGE_SIZE = 50;

/** Human wording per action, so the feed is not a list of dotted identifiers. */
const ACTION_LABEL: Record<string, string> = {
  "case.created": "Case created",
  "case.deleted": "Case deleted",
  "case.timepoint_assigned": "Subject and timepoint set",
  "case.analysis_started": "Analysis started",
  "case.listed": "Case list opened",
  "case.viewed": "Case opened",
  "case.volume_viewed": "MRI volume viewed",
  "subject.created": "Subject created",
  "subject.updated": "Subject updated",
  "subject.deleted": "Subject deleted",
  "subject.listed": "Subject list opened",
  "subject.viewed": "Subject opened",
  "subject.timeline_viewed": "Timeline opened",
  "pathology.recorded": "Pathology recorded",
  "pathology.deleted": "Pathology removed",
  "pathology.viewed": "Pathology viewed",
  "clinical_context.recorded": "Clinical context recorded",
  "clinical_context.deleted": "Clinical context removed",
  "clinical_context.viewed": "Clinical context viewed",
  "rano.recorded": "RANO criteria recorded",
  "rano.viewed": "RANO criteria viewed",
  "rano.series_viewed": "RANO series viewed",
  "treatment.added": "Treatment event added",
  "treatment.updated": "Treatment event updated",
  "treatment.deleted": "Treatment event deleted",
  "treatment.viewed": "Treatment events viewed",
  "resection.viewed": "Resection status viewed",
  "measurement.viewed": "Measurements viewed",
  "key_image.viewed": "Key images viewed",
  "reference_volume.viewed": "Reference volume viewed",
  "reference_volume.file_viewed": "Reference volume file viewed",
  "tumor_board.viewed": "Tumor board packet viewed",
  "result.viewed": "Result opened",
  "result.measurements_viewed": "Result measurements viewed",
  "result.classification_viewed": "Classification viewed",
  "result.who_grade_viewed": "WHO grade estimate viewed",
  "report.viewed": "Report viewed",
  "segmentation.viewed": "Segmentation viewed",
  "segmentation.corrected_viewed": "Corrected segmentation viewed",
  "capture.listed": "Captured images listed",
  "capture.viewed": "Captured image viewed",
  "capture.created": "Slice image captured",
  "capture.deleted": "Captured image removed",
  "export.measurements_csv": "Measurements exported (CSV)",
  "export.segmentation": "Segmentation downloaded",
  "export.segmentation_corrected": "Corrected segmentation downloaded",
  "export.capture": "Captured image downloaded",
  "export.report_pdf": "Report PDF exported",
  "export.tumor_board_packet": "Tumor board packet exported",
  "retention.sweep_started": "Retention sweep started",
  "retention.case_deleted": "Case deleted by retention",
  "retention.skipped_active_job": "Retention skipped an in-progress analysis",
  "retention.skipped_ineligible": "Retention skipped a case with no usable timestamp",
  "retention.files_orphaned": "Retention file cleanup failed",
  "retention.case_failed": "Retention could not delete a case",
  "retention.sweep_completed": "Retention sweep completed",
  "retention.sweep_failed": "Retention sweep failed",
};

const ENTITY_LABEL: Record<string, string> = {
  case: "case",
  subject: "subject",
  result: "result",
  treatment_event: "treatment event",
  retention: "retention",
};

type ActionKind = "read" | "write" | "delete" | "export";

function actionKind(action: string): ActionKind {
  if (action.startsWith("export.")) return "export";
  if (action.endsWith(".deleted") || action.endsWith(".removed")) return "delete";
  if (
    action.endsWith(".viewed") ||
    action.endsWith(".listed") ||
    action === "case.opened"
  ) {
    return "read";
  }
  return "write";
}

const KIND_LABEL: Record<ActionKind, string> = {
  read: "Read",
  write: "Write",
  delete: "Delete",
  export: "Export",
};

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

function EventRow({ event }: { event: ActivityEventResponse }) {
  const kind = actionKind(event.action);
  const Icon = kind === "delete" ? Trash2 : kind === "export" ? Download : kind === "read" ? Eye : FileClock;

  return (
    <li
      data-testid={`activity-${event.event_id}`}
      data-action={event.action}
      data-kind={kind}
      className="flex items-start gap-3 border-b border-slate-100 px-4 py-3 last:border-b-0"
    >
      <Icon
        className={`mt-0.5 h-4 w-4 flex-shrink-0 ${
          kind === "delete"
            ? "text-red-600"
            : kind === "export"
              ? "text-amber-700"
              : kind === "read"
                ? "text-sky-700"
                : "text-ink-500"
        }`}
        aria-hidden
      />
      <div className="min-w-0 flex-1 space-y-0.5">
        <p className="text-sm font-medium text-ink-900">
          {ACTION_LABEL[event.action] ?? event.action}
          <span className="ml-2 text-xs font-normal uppercase tracking-wide text-ink-500">{KIND_LABEL[kind]}</span>
        </p>
        <p className="text-xs text-ink-500">
          {roleLabel(event.actor_role)} · {formatTimestamp(event.occurred_at)} ·{" "}
          {ENTITY_LABEL[event.entity_type] ?? event.entity_type}{" "}
          <span className="font-mono">{event.entity_id.slice(0, 8)}…</span>
          {event.detail ? ` · ${event.detail}` : ""}
        </p>
        {event.changed_fields.length > 0 && (
          <p className="text-xs text-ink-600" data-testid={`fields-${event.event_id}`}>
            Fields changed:{" "}
            <span className="font-mono">{event.changed_fields.join(", ")}</span>
          </p>
        )}
      </div>
      <span className="flex-shrink-0 font-mono text-xs text-ink-500/70" title="Sequence">
        #{event.sequence}
      </span>
    </li>
  );
}

function VerificationStatus({ verification }: { verification: AuditVerificationResponse }) {
  if (verification.valid) {
    return (
      <p data-testid="verification-status" className="text-sm text-ink-700">
        Chain verified through sequence {verification.checked_through_sequence} ({verification.scope.replaceAll("_", " ")}).
      </p>
    );
  }
  return (
    <div
      role="alert"
      data-testid="integrity-warning"
      className="flex items-start gap-3 rounded-lg border border-amber-300 bg-amber-50 p-4"
    >
      <ShieldAlert className="mt-0.5 h-5 w-5 flex-shrink-0 text-amber-800" aria-hidden />
      <p className="text-sm text-amber-950">
        Integrity check failed
        {verification.first_invalid_sequence != null
          ? ` at sequence ${verification.first_invalid_sequence}`
          : ""}
        {verification.reason ? `: ${verification.reason}` : ""}. Last verified sequence{" "}
        {verification.checked_through_sequence}. Scope {verification.scope.replaceAll("_", " ")}.
      </p>
    </div>
  );
}

export function ActivityPage() {
  const [events, setEvents] = useState<ActivityEventResponse[] | null>(null);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [scopeNote, setScopeNote] = useState<string | null>(null);
  const [verification, setVerification] = useState<AuditVerificationResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async (nextOffset: number) => {
    try {
      const body = await fetchActivity(PAGE_SIZE, nextOffset);
      setEvents(body.events);
      setTotal(body.total);
      setScopeNote(body.scope_note);
      setVerification(body.verification ?? null);
      setError(null);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.message
          : "Could not load the audit trail. Check that the backend is running, then reload.",
      );
    }
  }, []);

  useEffect(() => {
    void load(offset);
  }, [load, offset]);

  return (
    <div className="mx-auto max-w-4xl space-y-5 px-4 py-10">
      <header>
        <h1 className="font-display text-3xl text-ink-950">Audit Trail</h1>
        <p className="mt-1 text-sm text-ink-500">
          Reads and changes recorded for this account, newest first.
          {total > 0 ? ` ${total} recorded.` : ""}
        </p>
      </header>

      {scopeNote && (
        <div
          role="status"
          data-testid="scope-note"
          className="flex items-start gap-3 rounded-lg border border-slate-300 bg-slate-50 p-4"
        >
          <Info className="mt-0.5 h-5 w-5 flex-shrink-0 text-ink-500" aria-hidden />
          <p className="text-sm leading-relaxed text-ink-700">{scopeNote}</p>
        </div>
      )}

      {verification ? <VerificationStatus verification={verification} /> : null}

      {error && (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
          {error}
        </div>
      )}

      {events === null && !error ? (
        <div className="flex items-center justify-center gap-3 rounded-lg border border-slate-200 bg-white p-12">
          <Loader2 className="h-5 w-5 animate-spin text-accent-700" aria-hidden />
          <p className="text-sm text-ink-500">Loading audit trail…</p>
        </div>
      ) : events !== null && events.length === 0 ? (
        <div className="rounded-lg border border-slate-200 bg-white p-12 text-center">
          <FileClock className="mx-auto h-8 w-8 text-ink-500/50" aria-hidden />
          <h2 className="mt-3 font-display text-lg text-ink-950">Nothing recorded yet</h2>
          <p className="mx-auto mt-2 max-w-md text-sm text-ink-500">
            Opening a case, recording pathology, or exporting a result will appear here.
          </p>
        </div>
      ) : (
        events !== null && (
          <ul className="overflow-hidden rounded-lg border border-slate-200 bg-white">
            {events.map((event) => (
              <EventRow key={event.event_id} event={event} />
            ))}
          </ul>
        )
      )}

      {total > PAGE_SIZE && (
        <nav className="flex items-center justify-between" aria-label="Pagination">
          <button
            type="button"
            disabled={offset === 0}
            onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
            className="rounded-lg border border-slate-200 px-3 py-1.5 text-sm font-medium text-ink-700 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Previous
          </button>
          <span className="text-sm text-ink-500">
            {offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}
          </span>
          <button
            type="button"
            disabled={offset + PAGE_SIZE >= total}
            onClick={() => setOffset(offset + PAGE_SIZE)}
            className="rounded-lg border border-slate-200 px-3 py-1.5 text-sm font-medium text-ink-700 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Next
          </button>
        </nav>
      )}
    </div>
  );
}
