/**
 * A subject's studies in time order, with volume change between them.
 *
 * Deliberately a table and not a line chart. A series here is two or three
 * sparse acquisitions; a line drawn between them implies the volume took a path
 * it was never measured on, and reading a slope off two points is exactly the
 * mistake this panel exists to avoid. The numbers and their intervals are stated
 * instead.
 *
 * Three things the panel must never let a reader assume, all stated on screen
 * rather than left to a doc:
 *
 *  - Volumes are compared; the images are **not co-registered**.
 *  - A change is shown only between two dated studies. An undated study shows
 *    its volumes and the reason no change is stated beside them.
 *  - No response category is computed. The backend owns both caveats' wording.
 */

import { ArrowDown, ArrowRight, ArrowUp, Columns2, Info, TriangleAlert } from "lucide-react";
import { Link } from "react-router-dom";

import type { SubjectTimelineResponse, TimelineEntry, TimepointChange } from "../../types/api";

interface TimelinePanelProps {
  timeline: SubjectTimelineResponse;
  /** Subject id, so a row can link to a side-by-side comparison. */
  subjectId?: string;
}

function formatDate(iso: string | null): string {
  if (!iso) return "No date";
  // A date-only string parsed as UTC then shown in local time can slip a day,
  // so the parts are read directly.
  const [year, month, day] = iso.split("-").map(Number);
  if (!year || !month || !day) return iso;
  return new Date(Date.UTC(year, month - 1, day)).toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
}

function formatVolume(value: number | null | undefined): string {
  return value == null ? "—" : value.toFixed(2);
}

/** Direction is carried by an icon and a sign, never by colour alone. */
function ChangeCell({ change }: { change: TimepointChange }) {
  const delta = change.whole_tumor_cm3;
  if (delta == null) {
    return <span className="text-ink-500">—</span>;
  }

  const grew = delta > 0;
  const shrank = delta < 0;
  const Icon = grew ? ArrowUp : shrank ? ArrowDown : ArrowRight;
  const tone = grew ? "text-red-700" : shrank ? "text-emerald-700" : "text-ink-700";

  return (
    <span className={`inline-flex items-center gap-1.5 font-medium tabular-nums ${tone}`}>
      <Icon className="h-3.5 w-3.5" aria-hidden />
      <span>
        {delta > 0 ? "+" : ""}
        {delta.toFixed(2)} cm³
      </span>
      {change.whole_tumor_percent != null && (
        <span className="text-xs font-normal">
          ({change.whole_tumor_percent > 0 ? "+" : ""}
          {change.whole_tumor_percent.toFixed(1)}%)
        </span>
      )}
    </span>
  );
}

function IntervalCell({ change }: { change: TimepointChange }) {
  if (change.days_since_previous == null) return <span className="text-ink-500">—</span>;
  return (
    <span className="tabular-nums text-ink-700">
      {change.days_since_previous} d
      {change.whole_tumor_cm3_per_30_days != null && (
        <span className="block text-xs text-ink-500">
          {change.whole_tumor_cm3_per_30_days > 0 ? "+" : ""}
          {change.whole_tumor_cm3_per_30_days.toFixed(2)} cm³ / 30 d
        </span>
      )}
    </span>
  );
}

function Row({
  entry,
  compareHref,
}: {
  entry: TimelineEntry;
  /** Link to compare this study against the previous dated one, when there is one. */
  compareHref?: string;
}) {
  return (
    <tr data-testid={`timeline-row-${entry.case_id}`}>
      <th scope="row" className="px-4 py-3 text-left font-normal align-top">
        <span className="block text-sm font-medium text-ink-900">
          {formatDate(entry.study_date)}
        </span>
        {entry.timepoint_label && (
          <span className="mt-0.5 block text-xs text-ink-700">{entry.timepoint_label}</span>
        )}
        {entry.ordering_basis === "upload_time" && (
          <span
            className="mt-1 inline-flex items-center gap-1 rounded bg-caution-50 px-1.5 py-0.5 text-xs font-medium text-caution-800"
            data-testid={`undated-badge-${entry.case_id}`}
          >
            <TriangleAlert className="h-3 w-3" aria-hidden />
            Placed by upload order
          </span>
        )}
        <Link
          to={
            entry.job_id
              ? `/app/cases/${entry.case_id}/jobs/${entry.job_id}`
              : `/app/cases/${entry.case_id}/viewer`
          }
          className="mt-1 block font-mono text-xs text-accent-700 hover:underline"
        >
          {entry.case_id.slice(0, 8)}…
        </Link>
        {compareHref && (
          <Link
            to={compareHref}
            data-testid={`compare-link-${entry.case_id}`}
            className="mt-1 inline-flex items-center gap-1 text-xs font-semibold text-accent-700 hover:underline"
          >
            <Columns2 className="h-3 w-3" aria-hidden />
            Compare with previous
          </Link>
        )}
      </th>
      <td className="px-4 py-3 align-top tabular-nums text-sm text-ink-700">
        {formatVolume(entry.volumes?.whole_tumor_cm3)}
      </td>
      <td className="px-4 py-3 align-top tabular-nums text-sm text-ink-700">
        {formatVolume(entry.volumes?.tumor_core_cm3)}
      </td>
      <td className="px-4 py-3 align-top tabular-nums text-sm text-ink-700">
        {formatVolume(entry.volumes?.enhancing_cm3)}
      </td>
      <td className="px-4 py-3 align-top text-sm">
        {entry.change_from_previous ? (
          <ChangeCell change={entry.change_from_previous} />
        ) : (
          <span
            className="block max-w-xs text-xs leading-relaxed text-ink-500"
            data-testid={`no-change-${entry.case_id}`}
          >
            {entry.change_unavailable_reason ?? "—"}
          </span>
        )}
      </td>
      <td className="px-4 py-3 align-top text-sm">
        {entry.change_from_previous ? (
          <IntervalCell change={entry.change_from_previous} />
        ) : (
          <span className="text-ink-500">—</span>
        )}
      </td>
      <td className="px-4 py-3 align-top text-xs">
        {entry.input_similarity_status === "below_reference" ? (
          <span
            className="inline-flex items-center gap-1 rounded bg-caution-50 px-1.5 py-0.5 font-medium text-caution-800"
            data-testid={`similarity-flag-${entry.case_id}`}
          >
            <TriangleAlert className="h-3 w-3" aria-hidden />
            Less similar
          </span>
        ) : entry.analysis_status !== "COMPLETED" ? (
          <span className="text-ink-500">{entry.analysis_status}</span>
        ) : (
          <span className="text-ink-500">—</span>
        )}
      </td>
    </tr>
  );
}

export function TimelinePanel({ timeline, subjectId }: TimelinePanelProps) {
  const { entries, subject } = timeline;

  /**
   * The dated study immediately before this one, which is what a comparison is
   * against. An undated study has no position in the series, so it neither gets
   * a comparison nor serves as one.
   */
  const previousDated = (index: number): TimelineEntry | undefined => {
    for (let candidate = index - 1; candidate >= 0; candidate -= 1) {
      const entry = entries[candidate];
      if (entry && entry.study_date !== null) return entry;
    }
    return undefined;
  };

  if (entries.length === 0) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-10 text-center">
        <h2 className="font-display text-lg text-ink-950">No studies yet</h2>
        <p className="mx-auto mt-2 max-w-md text-sm text-ink-500">
          Assign a case to {subject.label} from your case list to build a series.
          Two studies with acquisition dates are needed before any change can be
          stated.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {!timeline.fully_dated && (
        <div
          role="status"
          data-testid="partial-dates-warning"
          className="flex items-start gap-3 rounded-lg border border-amber-400/40 bg-caution-50 p-4"
        >
          <TriangleAlert className="mt-0.5 h-5 w-5 flex-shrink-0 text-amber-700" aria-hidden />
          <div className="space-y-1">
            <h3 className="text-sm font-semibold text-caution-800">
              Not every study has an acquisition date
            </h3>
            <p className="text-sm leading-relaxed text-caution-800">
              Undated studies are placed by upload order, which is not time order,
              and no change is stated for them. Add the acquisition date to each
              study to put the series in genuine time order.
            </p>
          </div>
        </div>
      )}

      <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
        <table className="min-w-full divide-y divide-slate-200 text-left">
          <caption className="sr-only">
            {subject.label}: studies in time order with whole tumour, tumour core
            and enhancing volumes, and the change in whole tumour volume from the
            previous dated study.
          </caption>
          <thead className="bg-slate-50 text-xs uppercase tracking-wider text-ink-500">
            <tr>
              <th scope="col" className="px-4 py-3 font-semibold">Study</th>
              <th scope="col" className="px-4 py-3 font-semibold">WT cm³</th>
              <th scope="col" className="px-4 py-3 font-semibold">TC cm³</th>
              <th scope="col" className="px-4 py-3 font-semibold">ET cm³</th>
              <th scope="col" className="px-4 py-3 font-semibold">Change in WT</th>
              <th scope="col" className="px-4 py-3 font-semibold">Interval</th>
              <th scope="col" className="px-4 py-3 font-semibold">Notes</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {entries.map((entry, index) => {
              const prior = entry.study_date !== null ? previousDated(index) : undefined;
              return (
                <Row
                  key={entry.case_id}
                  entry={entry}
                  compareHref={
                    subjectId && prior
                      ? `/app/subjects/${subjectId}/compare?prior=${encodeURIComponent(prior.case_id)}&current=${encodeURIComponent(entry.case_id)}`
                      : undefined
                  }
                />
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="space-y-2 rounded-lg border border-slate-200 bg-white p-4 text-xs leading-relaxed text-ink-600">
        <p className="flex items-start gap-2">
          <Info className="mt-0.5 h-4 w-4 flex-shrink-0 text-ink-500" aria-hidden />
          <span data-testid="registration-note">{timeline.registration_note}</span>
        </p>
        <p className="flex items-start gap-2">
          <Info className="mt-0.5 h-4 w-4 flex-shrink-0 text-ink-500" aria-hidden />
          <span data-testid="response-note">{timeline.response_assessment_note}</span>
        </p>
        <p className="pl-6">
          Volumes come from independently segmented masks, so a change includes
          whatever the segmentation did differently on each study. The regions are
          nested — WT contains TC contains ET — so their volumes are not additive.
        </p>
      </div>
    </div>
  );
}
