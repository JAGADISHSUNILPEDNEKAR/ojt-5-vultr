/**
 * Treatment and imaging on one chronology.
 *
 * Shown merged, not side by side, because the reading that matters is the
 * adjacency: "radiotherapy ended 31 March — MRI 1 May, inside the window". Two
 * separate lists leave the reader to do that alignment in their head, which is
 * exactly where pseudoprogression gets misread as progression.
 *
 * Treatment rows carry a free-text label by design. Dose, fractionation and
 * regimen are not modelled — nothing computes on them. The one value that *is*
 * computed on is the end of a radiotherapy course, and that is marked.
 */

import { Activity, CalendarDays, Pill, Scan, Scissors, Trash2 } from "lucide-react";

import type {
  TimelineEntry,
  TreatmentEventResponse,
  TreatmentEventType,
} from "../../types/api";

interface TreatmentTimelineProps {
  events: TreatmentEventResponse[];
  /** Imaging studies, so the two can be read against each other. */
  imaging: TimelineEntry[];
  /** Course ends the RANO window is taken from, for marking those rows. */
  radiotherapyEndDates: string[];
  onEdit?: (event: TreatmentEventResponse) => void;
  onDelete?: (event: TreatmentEventResponse) => void;
}

const EVENT_META: Record<
  TreatmentEventType,
  { label: string; icon: typeof Scissors; tone: string }
> = {
  surgery: { label: "Surgery", icon: Scissors, tone: "text-violet-700" },
  radiotherapy: { label: "Radiotherapy", icon: Activity, tone: "text-amber-700" },
  systemic_therapy: { label: "Systemic therapy", icon: Pill, tone: "text-sky-700" },
  other: { label: "Other", icon: CalendarDays, tone: "text-ink-600" },
};

function formatDate(iso: string): string {
  const [year, month, day] = iso.split("-").map(Number);
  if (!year || !month || !day) return iso;
  return new Date(Date.UTC(year, month - 1, day)).toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
}

type Row =
  | { kind: "treatment"; date: string; event: TreatmentEventResponse }
  | { kind: "imaging"; date: string; entry: TimelineEntry };

function buildRows(
  events: TreatmentEventResponse[],
  imaging: TimelineEntry[],
): Row[] {
  const rows: Row[] = [
    ...events.map((event) => ({
      kind: "treatment" as const,
      date: event.start_date,
      event,
    })),
    // An undated study has no place on a chronology, and the volume timeline
    // already says so; it is left out here rather than guessed at.
    ...imaging
      .filter((entry) => entry.study_date !== null)
      .map((entry) => ({
        kind: "imaging" as const,
        date: entry.study_date!,
        entry,
      })),
  ];
  return rows.sort((a, b) => a.date.localeCompare(b.date));
}

function TreatmentRow({
  event,
  isWindowSource,
  onEdit,
  onDelete,
}: {
  event: TreatmentEventResponse;
  isWindowSource: boolean;
  onEdit?: (event: TreatmentEventResponse) => void;
  onDelete?: (event: TreatmentEventResponse) => void;
}) {
  const meta = EVENT_META[event.event_type] ?? EVENT_META.other;
  const Icon = meta.icon;

  return (
    <li
      data-testid={`treatment-row-${event.event_id}`}
      className="flex items-start gap-3 rounded-lg border border-slate-200 bg-white p-3"
    >
      <Icon className={`mt-0.5 h-4 w-4 flex-shrink-0 ${meta.tone}`} aria-hidden />
      <div className="min-w-0 flex-1 space-y-0.5">
        <p className="text-sm font-medium text-ink-900">
          {meta.label}
          {event.label ? <span className="font-normal text-ink-700"> — {event.label}</span> : null}
        </p>
        <p className="text-xs text-ink-500">
          {formatDate(event.start_date)}
          {event.end_date ? ` to ${formatDate(event.end_date)}` : ""}
        </p>
        {isWindowSource && (
          <p
            data-testid={`window-source-${event.event_id}`}
            className="text-xs font-medium text-caution-800"
          >
            Opens the 12-week window in which RANO will not call progression from
            imaging alone.
          </p>
        )}
      </div>
      <div className="flex flex-shrink-0 items-center gap-1">
        {onEdit && (
          <button
            type="button"
            onClick={() => onEdit(event)}
            className="rounded border border-slate-200 px-2 py-1 text-xs font-semibold text-ink-700 transition-colors hover:bg-slate-50"
          >
            Edit
          </button>
        )}
        {onDelete && (
          <button
            type="button"
            onClick={() => onDelete(event)}
            aria-label={`Delete ${meta.label} on ${event.start_date}`}
            className="rounded border border-slate-200 px-2 py-1 text-xs font-semibold text-red-700 transition-colors hover:bg-red-50"
          >
            <Trash2 className="h-3.5 w-3.5" aria-hidden />
          </button>
        )}
      </div>
    </li>
  );
}

function ImagingRow({ entry }: { entry: TimelineEntry }) {
  const volume = entry.volumes?.whole_tumor_cm3;
  return (
    <li
      data-testid={`imaging-row-${entry.case_id}`}
      className="flex items-start gap-3 rounded-lg border border-accent-700/20 bg-accent-700/5 p-3"
    >
      <Scan className="mt-0.5 h-4 w-4 flex-shrink-0 text-accent-700" aria-hidden />
      <div className="min-w-0 flex-1 space-y-0.5">
        <p className="text-sm font-medium text-ink-900">
          MRI
          {entry.timepoint_label ? (
            <span className="font-normal text-ink-700"> — {entry.timepoint_label}</span>
          ) : null}
        </p>
        <p className="text-xs text-ink-500">
          {formatDate(entry.study_date!)}
          {volume != null ? ` · whole tumour ${volume.toFixed(2)} cm³` : " · not analysed"}
        </p>
      </div>
    </li>
  );
}

export function TreatmentTimeline({
  events,
  imaging,
  radiotherapyEndDates,
  onEdit,
  onDelete,
}: TreatmentTimelineProps) {
  const rows = buildRows(events, imaging);
  const windowDates = new Set(radiotherapyEndDates);

  if (rows.length === 0) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-8 text-center">
        <CalendarDays className="mx-auto h-7 w-7 text-ink-500/50" aria-hidden />
        <p className="mt-3 text-sm text-ink-500">
          No treatment events or dated studies yet. Recording the end of
          radiotherapy changes what a response assessment is allowed to assert.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <ol className="space-y-2" data-testid="treatment-chronology">
        {rows.map((row) =>
          row.kind === "treatment" ? (
            <TreatmentRow
              key={`event-${row.event.event_id}`}
              event={row.event}
              isWindowSource={
                row.event.event_type === "radiotherapy" &&
                windowDates.has(row.event.end_date ?? row.event.start_date)
              }
              onEdit={onEdit}
              onDelete={onDelete}
            />
          ) : (
            <ImagingRow key={`imaging-${row.entry.case_id}`} entry={row.entry} />
          ),
        )}
      </ol>
      <p className="text-xs leading-relaxed text-ink-500">
        Treatment and imaging are shown on one chronology so they can be read
        against each other. Dose, fractionation and regimen are free text and
        nothing is computed from them; the end of a radiotherapy course is the one
        date that changes an assessment.
      </p>
    </div>
  );
}
