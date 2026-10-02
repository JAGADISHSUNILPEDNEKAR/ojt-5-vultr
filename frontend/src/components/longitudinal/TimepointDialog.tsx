/**
 * Assign a case to a subject and place it in time.
 *
 * The acquisition date is the field that matters: without it a study cannot be
 * compared against anything, because upload order is not time order. The form
 * says that where the date is entered rather than letting a user discover it
 * from an empty change column later.
 */

import { Loader2 } from "lucide-react";
import { useState } from "react";

import { updateCaseTimepoint } from "../../lib/api";
import { ApiError, type CaseSummary, type SubjectResponse } from "../../types/api";

interface TimepointDialogProps {
  row: CaseSummary;
  subjects: SubjectResponse[];
  onCancel: () => void;
  onSaved: () => void;
}

export function TimepointDialog({ row, subjects, onCancel, onSaved }: TimepointDialogProps) {
  const [subjectId, setSubjectId] = useState(row.subject_id ?? "");
  const [studyDate, setStudyDate] = useState(row.study_date ?? "");
  const [timepointLabel, setTimepointLabel] = useState(row.timepoint_label ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSave(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const detaching = subjectId === "" && row.subject_id !== null;
      await updateCaseTimepoint(row.case_id, {
        // An absent subject_id means "unchanged", so clearing one is explicit.
        ...(detaching ? { detach: true } : {}),
        ...(subjectId !== "" ? { subject_id: subjectId } : {}),
        ...(studyDate !== "" ? { study_date: studyDate } : {}),
        ...(timepointLabel !== "" ? { timepoint_label: timepointLabel } : {}),
      });
      onSaved();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not save the timepoint.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-ink-950/40 p-4">
      <form
        onSubmit={handleSave}
        role="dialog"
        aria-modal="true"
        aria-labelledby="timepoint-title"
        data-testid="timepoint-dialog"
        className="w-full max-w-md space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow-xl"
      >
        <div>
          <h2 id="timepoint-title" className="text-base font-semibold text-ink-950">
            Subject and timepoint
          </h2>
          <p className="mt-1 font-mono text-xs text-ink-500">{row.case_id}</p>
        </div>

        <div className="space-y-1">
          <label htmlFor="timepoint-subject" className="block text-sm font-medium text-ink-900">
            Subject
          </label>
          <select
            id="timepoint-subject"
            value={subjectId}
            onChange={(event) => setSubjectId(event.target.value)}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
          >
            <option value="">Not assigned</option>
            {subjects.map((subject) => (
              <option key={subject.subject_id} value={subject.subject_id}>
                {subject.label}
              </option>
            ))}
          </select>
          {subjects.length === 0 && (
            <p className="text-xs text-ink-500">
              No subjects yet — create one on the Subjects page first.
            </p>
          )}
        </div>

        <div className="space-y-1">
          <label htmlFor="timepoint-date" className="block text-sm font-medium text-ink-900">
            Acquisition date
          </label>
          <input
            id="timepoint-date"
            type="date"
            value={studyDate}
            onChange={(event) => setStudyDate(event.target.value)}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
          />
          <p className="text-xs leading-relaxed text-ink-500">
            Required before this study can be compared with another. Without it
            the study is placed by upload order, which is not time order, and no
            change is stated for it.
          </p>
        </div>

        <div className="space-y-1">
          <label htmlFor="timepoint-label" className="block text-sm font-medium text-ink-900">
            Timepoint label <span className="font-normal text-ink-500">(optional)</span>
          </label>
          <input
            id="timepoint-label"
            type="text"
            value={timepointLabel}
            maxLength={64}
            onChange={(event) => setTimepointLabel(event.target.value)}
            placeholder="baseline, post-op, 3 month"
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 placeholder:text-ink-500/60 focus:border-accent-700 focus:outline-none"
          />
        </div>

        {error && (
          <p role="alert" className="text-xs font-medium text-red-700">
            {error}
          </p>
        )}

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
            type="submit"
            disabled={busy}
            className="inline-flex items-center gap-2 rounded-lg bg-accent-700 px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-accent-600 disabled:opacity-60"
          >
            {busy && <Loader2 className="h-4 w-4 animate-spin" aria-hidden />}
            Save
          </button>
        </div>
      </form>
    </div>
  );
}
