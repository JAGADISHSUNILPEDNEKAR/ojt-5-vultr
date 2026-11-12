/**
 * Demographic and clinical context a user recorded for a subject.
 *
 * Shown beside the model output and on the subject page. The values are not
 * model findings. The disclaimer is target.md §7.10 and is not paraphrased.
 */

import { ClipboardList } from "lucide-react";

import {
  AGE_UNIT,
  CLINICAL_CONTEXT_DISCLAIMER,
  CLINICAL_CONTEXT_SOURCE,
  STEROID_DOSE_UNIT,
} from "../../lib/clinicalContext";
import type { ClinicalContextResponse, ClinicalContextView, RecordedSex } from "../../types/api";

interface ClinicalContextPanelProps {
  view: ClinicalContextView | null;
  loading?: boolean;
  error?: string | null;
  /** The study is not linked to a subject, so there is no record to load. */
  unlinked?: boolean;
  savedNotice?: boolean;
  onEdit?: () => void;
  onDelete?: () => void;
  onRetry?: () => void;
}

function recordedState(record: ClinicalContextResponse): "blank" | "partial" | "complete" {
  const values = [
    record.age_years,
    record.sex,
    record.kps,
    record.presenting_symptoms,
    record.baseline_steroid_dose_mg,
  ];
  const filled = values.filter((value) => value != null).length;
  if (filled === 0) return "blank";
  if (filled === values.length) return "complete";
  return "partial";
}

function sexLabel(sex: RecordedSex | null): string {
  if (sex == null) return "Not recorded";
  if (sex === "female") return "Female";
  if (sex === "male") return "Male";
  if (sex === "other") return "Other";
  return "Unknown";
}

function numberOrMissing(value: number | null, suffix = ""): string {
  if (value == null) return "Not recorded";
  return suffix ? `${value} ${suffix}` : String(value);
}

export function ClinicalContextPanel({
  view,
  loading = false,
  error = null,
  unlinked = false,
  savedNotice = false,
  onEdit,
  onDelete,
  onRetry,
}: ClinicalContextPanelProps) {
  const record = view?.context ?? null;
  const state = unlinked
    ? "unlinked"
    : view?.has_record && record
      ? recordedState(record)
      : "absent";
  const showFields = !unlinked && !loading && !error;

  return (
    <section
      aria-label="Demographic and Clinical Context"
      data-testid="clinical-context-panel"
      data-state={state}
      className="space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 font-display text-xl text-ink-950">
          <ClipboardList className="h-5 w-5 text-ink-500" aria-hidden />
          Demographic and Clinical Context
        </h2>
        <div className="flex items-center gap-2">
          {onEdit && !unlinked && !loading && (
            <button
              type="button"
              onClick={onEdit}
              className="rounded border border-slate-200 px-3 py-1.5 text-xs font-semibold text-ink-700 transition-colors hover:bg-slate-50"
            >
              {view?.has_record ? "Edit context" : "Record context"}
            </button>
          )}
          {onDelete && view?.has_record && (
            <button
              type="button"
              onClick={onDelete}
              className="rounded border border-slate-200 px-3 py-1.5 text-xs font-semibold text-red-700 transition-colors hover:bg-red-50"
            >
              Remove
            </button>
          )}
        </div>
      </div>

      <p className="text-sm text-ink-700" data-testid="clinical-context-source">
        {CLINICAL_CONTEXT_SOURCE}
      </p>
      <p
        className="text-xs leading-relaxed text-ink-600"
        data-testid="clinical-context-disclaimer"
      >
        {CLINICAL_CONTEXT_DISCLAIMER}
      </p>

      {loading && (
        <p data-testid="clinical-context-loading" className="text-sm text-ink-500">
          Loading the saved record.
        </p>
      )}

      {error && (
        <div role="alert" data-testid="clinical-context-error" className="space-y-2">
          <p className="text-sm text-red-700">{error}</p>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="rounded border border-slate-200 px-3 py-1.5 text-xs font-semibold text-ink-700"
            >
              Try again
            </button>
          )}
        </div>
      )}

      {unlinked && (
        <p data-testid="clinical-context-unlinked" className="text-sm text-ink-600">
          This study is not linked to a subject. Demographic and clinical context is
          recorded on the subject. Nothing here was inferred.
        </p>
      )}

      {showFields && !view?.has_record && (
        <p data-testid="clinical-context-empty" className="text-sm text-ink-600">
          No context record has been saved. Each field below is not recorded.
        </p>
      )}

      {savedNotice && view?.has_record && (
        <p data-testid="clinical-context-saved" className="text-sm text-emerald-800">
          Saved. The grade and tumour type on this result were not changed.
        </p>
      )}

      {showFields && (
        <dl className="grid gap-3 rounded-lg border border-slate-200 bg-white p-4 sm:grid-cols-2">
          <div>
            <dt className="text-xs font-semibold uppercase tracking-wide text-ink-500">
              Age ({AGE_UNIT})
            </dt>
            <dd
              data-testid="clinical-context-age"
              data-missing={record?.age_years == null ? "true" : "false"}
              className="mt-1 text-sm text-ink-900"
            >
              {numberOrMissing(record?.age_years ?? null)}
            </dd>
          </div>
          <div>
            <dt className="text-xs font-semibold uppercase tracking-wide text-ink-500">Sex</dt>
            <dd
              data-testid="clinical-context-sex"
              data-missing={record?.sex == null ? "true" : "false"}
              data-value={record?.sex ?? ""}
              className="mt-1 text-sm text-ink-900"
            >
              {sexLabel(record?.sex ?? null)}
            </dd>
          </div>
          <div>
            <dt className="text-xs font-semibold uppercase tracking-wide text-ink-500">
              KPS (0–100, steps of 10)
            </dt>
            <dd
              data-testid="clinical-context-kps"
              data-missing={record?.kps == null ? "true" : "false"}
              className="mt-1 text-sm text-ink-900"
            >
              {numberOrMissing(record?.kps ?? null)}
            </dd>
          </div>
          <div>
            <dt className="text-xs font-semibold uppercase tracking-wide text-ink-500">
              Baseline steroid dose
            </dt>
            <dd
              data-testid="clinical-context-steroid"
              data-missing={record?.baseline_steroid_dose_mg == null ? "true" : "false"}
              className="mt-1 text-sm text-ink-900"
            >
              {record?.baseline_steroid_dose_mg == null
                ? "Not recorded"
                : String(record.baseline_steroid_dose_mg)}
              <span className="mt-0.5 block text-xs text-ink-500" data-testid="clinical-context-steroid-unit">
                {STEROID_DOSE_UNIT}
              </span>
            </dd>
          </div>
          <div className="sm:col-span-2">
            <dt className="text-xs font-semibold uppercase tracking-wide text-ink-500">
              Presenting symptoms
            </dt>
            <dd
              data-testid="clinical-context-symptoms"
              data-missing={record?.presenting_symptoms == null ? "true" : "false"}
              className="mt-1 whitespace-pre-wrap text-sm text-ink-900"
            >
              {record?.presenting_symptoms == null ? "Not recorded" : record.presenting_symptoms}
            </dd>
          </div>
        </dl>
      )}
    </section>
  );
}
