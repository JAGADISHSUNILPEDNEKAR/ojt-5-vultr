/**
 * Add or edit one treatment event.
 *
 * The radiotherapy end date is the only field here that changes what a response
 * assessment may assert, so the form says so where it is entered rather than
 * leaving the reader to discover it from a withheld category later.
 */

import { Loader2 } from "lucide-react";
import { useState } from "react";

import { addTreatmentEvent, updateTreatmentEvent } from "../../lib/api";
import { ApiError, type TreatmentEventResponse, type TreatmentEventType } from "../../types/api";

interface TreatmentEventDialogProps {
  subjectId: string;
  /** The event being edited, or null to add a new one. */
  event: TreatmentEventResponse | null;
  onCancel: () => void;
  onSaved: () => void;
}

const TYPE_OPTIONS: { value: TreatmentEventType; label: string }[] = [
  { value: "surgery", label: "Surgery" },
  { value: "radiotherapy", label: "Radiotherapy" },
  { value: "systemic_therapy", label: "Systemic therapy" },
  { value: "other", label: "Other" },
];

export function TreatmentEventDialog({
  subjectId,
  event,
  onCancel,
  onSaved,
}: TreatmentEventDialogProps) {
  const [eventType, setEventType] = useState<TreatmentEventType>(
    event?.event_type ?? "radiotherapy",
  );
  const [startDate, setStartDate] = useState(event?.start_date ?? "");
  const [endDate, setEndDate] = useState(event?.end_date ?? "");
  const [label, setLabel] = useState(event?.label ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSave(formEvent: React.FormEvent) {
    formEvent.preventDefault();
    if (startDate === "") {
      setError("Enter a start date.");
      return;
    }
    if (endDate !== "" && endDate < startDate) {
      setError("The end date cannot be before the start date.");
      return;
    }
    setBusy(true);
    setError(null);
    const payload = {
      event_type: eventType,
      start_date: startDate,
      end_date: endDate === "" ? null : endDate,
      label: label.trim() === "" ? null : label.trim(),
    };
    try {
      if (event) {
        await updateTreatmentEvent(event.event_id, payload);
      } else {
        await addTreatmentEvent(subjectId, payload);
      }
      onSaved();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not save this event.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center overflow-y-auto bg-ink-950/40 p-4">
      <form
        onSubmit={handleSave}
        role="dialog"
        aria-modal="true"
        aria-labelledby="treatment-dialog-title"
        data-testid="treatment-event-dialog"
        className="my-8 w-full max-w-md space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow-xl"
      >
        <h2 id="treatment-dialog-title" className="text-base font-semibold text-ink-950">
          {event ? "Edit treatment event" : "Add treatment event"}
        </h2>

        <div className="space-y-1">
          <label htmlFor="event-type" className="block text-sm font-medium text-ink-900">
            Type
          </label>
          <select
            id="event-type"
            value={eventType}
            onChange={(changed) => setEventType(changed.target.value as TreatmentEventType)}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
          >
            {TYPE_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          <div className="space-y-1">
            <label htmlFor="event-start" className="block text-sm font-medium text-ink-900">
              Start date
            </label>
            <input
              id="event-start"
              type="date"
              value={startDate}
              onChange={(changed) => setStartDate(changed.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
            />
          </div>
          <div className="space-y-1">
            <label htmlFor="event-end" className="block text-sm font-medium text-ink-900">
              End date <span className="font-normal text-ink-500">(optional)</span>
            </label>
            <input
              id="event-end"
              type="date"
              value={endDate}
              onChange={(changed) => setEndDate(changed.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
            />
          </div>
        </div>

        {eventType === "radiotherapy" && (
          <p
            data-testid="radiotherapy-window-note"
            className="rounded border border-amber-400/40 bg-caution-50 p-2.5 text-xs leading-relaxed text-caution-800"
          >
            The end of a radiotherapy course opens the 12-week window in which RANO
            will not call progression from imaging alone, so this date changes what
            a response assessment may assert. With no end date, the start date is
            used. Several courses are supported, and each study is judged against
            the course that preceded it.
          </p>
        )}

        <div className="space-y-1">
          <label htmlFor="event-label" className="block text-sm font-medium text-ink-900">
            Label <span className="font-normal text-ink-500">(optional)</span>
          </label>
          <input
            id="event-label"
            type="text"
            value={label}
            maxLength={120}
            onChange={(changed) => setLabel(changed.target.value)}
            placeholder="60 Gy / 30 fx, TMZ adjuvant cycle 3, gross total resection"
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 placeholder:text-ink-500/60 focus:border-accent-700 focus:outline-none"
          />
          <p className="text-xs leading-relaxed text-ink-500">
            Free text. Dose, fractionation and regimen are not modelled and nothing
            is computed from them.
          </p>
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
            {event ? "Save changes" : "Add event"}
          </button>
        </div>
      </form>
    </div>
  );
}
