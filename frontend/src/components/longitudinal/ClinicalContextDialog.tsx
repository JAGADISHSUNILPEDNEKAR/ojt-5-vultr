/**
 * Enter or update demographic and clinical context.
 *
 * Saving calls only the context endpoint. It does not start inference and it
 * does not send these fields to a model.
 */

import { Loader2 } from "lucide-react";
import { useState, type FormEvent } from "react";

import { saveClinicalContext } from "../../lib/api";
import {
  AGE_YEARS_MAX,
  CLINICAL_CONTEXT_DISCLAIMER,
  KPS_VALUES,
  STEROID_DOSE_UNIT,
  SYMPTOMS_MAX_LENGTH,
} from "../../lib/clinicalContext";
import {
  ApiError,
  type ClinicalContextInput,
  type ClinicalContextResponse,
  type RecordedSex,
} from "../../types/api";

interface ClinicalContextDialogProps {
  subjectId: string;
  existing: ClinicalContextResponse | null;
  onCancel: () => void;
  onSaved: () => void;
}

interface FormState {
  age: string;
  sex: "" | RecordedSex;
  kps: string;
  symptoms: string;
  steroid: string;
}

const SEX_OPTIONS: { value: "" | RecordedSex; label: string }[] = [
  { value: "", label: "Not recorded" },
  { value: "female", label: "Female" },
  { value: "male", label: "Male" },
  { value: "other", label: "Other" },
  { value: "unknown", label: "Unknown" },
];

function formFrom(existing: ClinicalContextResponse | null): FormState {
  return {
    age: existing?.age_years == null ? "" : String(existing.age_years),
    sex: existing?.sex ?? "",
    kps: existing?.kps == null ? "" : String(existing.kps),
    symptoms: existing?.presenting_symptoms ?? "",
    steroid:
      existing?.baseline_steroid_dose_mg == null
        ? ""
        : String(existing.baseline_steroid_dose_mg),
  };
}

function sameForm(left: FormState, right: FormState): boolean {
  return (
    left.age === right.age &&
    left.sex === right.sex &&
    left.kps === right.kps &&
    left.symptoms === right.symptoms &&
    left.steroid === right.steroid
  );
}

function parseAge(raw: string): number | null {
  const trimmed = raw.trim();
  if (trimmed === "") return null;
  if (!/^\d+$/.test(trimmed)) {
    throw new Error(`Age must be a whole number of years from 0 to ${AGE_YEARS_MAX}, or left blank.`);
  }
  const value = Number(trimmed);
  if (value > AGE_YEARS_MAX) {
    throw new Error(`Age must be from 0 to ${AGE_YEARS_MAX} years. It is not clamped.`);
  }
  return value;
}

function parseKps(raw: string): number | null {
  const trimmed = raw.trim();
  if (trimmed === "") return null;
  if (!/^\d+$/.test(trimmed) || !KPS_VALUES.includes(Number(trimmed) as (typeof KPS_VALUES)[number])) {
    throw new Error("KPS must be 0, 10, 20, 30, 40, 50, 60, 70, 80, 90, or 100, or left blank.");
  }
  return Number(trimmed);
}

function parseSteroid(raw: string): number | null {
  const trimmed = raw.trim();
  if (trimmed === "") return null;
  if (!/^\d+(\.\d+)?$/.test(trimmed)) {
    throw new Error(
      `Baseline steroid dose must be zero or greater, in ${STEROID_DOSE_UNIT}, or left blank. A blank dose is not saved as zero.`,
    );
  }
  return Number(trimmed);
}

function parseSymptoms(raw: string): string | null {
  if (raw.trim() === "") return null;
  if (raw.length > SYMPTOMS_MAX_LENGTH) {
    throw new Error(`Presenting symptoms must be at most ${SYMPTOMS_MAX_LENGTH} characters.`);
  }
  return raw;
}

function toInput(form: FormState): ClinicalContextInput {
  return {
    age_years: parseAge(form.age),
    sex: form.sex === "" ? null : form.sex,
    kps: parseKps(form.kps),
    presenting_symptoms: parseSymptoms(form.symptoms),
    baseline_steroid_dose_mg: parseSteroid(form.steroid),
  };
}

export function ClinicalContextDialog({
  subjectId,
  existing,
  onCancel,
  onSaved,
}: ClinicalContextDialogProps) {
  const [initial] = useState(() => formFrom(existing));
  const [form, setForm] = useState<FormState>(initial);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const unsaved = !sameForm(form, initial);

  function update<K extends keyof FormState>(key: K, value: FormState[K]) {
    setForm((previous) => ({ ...previous, [key]: value }));
  }

  async function handleSave(event: FormEvent) {
    event.preventDefault();
    setError(null);
    let input: ClinicalContextInput;
    try {
      input = toInput(form);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Check the entered values.");
      return;
    }
    setBusy(true);
    try {
      await saveClinicalContext(subjectId, input);
      onSaved();
    } catch (err) {
      setError(
        err instanceof ApiError ? err.message : "Could not save the demographic and clinical context.",
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-ink-950/40 p-4">
      <form
        onSubmit={handleSave}
        role="dialog"
        aria-modal="true"
        aria-labelledby="clinical-context-dialog-title"
        data-testid="clinical-context-dialog"
        className="my-8 w-full max-w-2xl space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow-xl"
      >
        <div>
          <h2 id="clinical-context-dialog-title" className="text-base font-semibold text-ink-950">
            Demographic and Clinical Context
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-ink-500">
            Entered by a user. Saving does not run either model and does not change a
            grade or tumour type already on a result.
          </p>
        </div>

        <p
          className="text-xs leading-relaxed text-ink-600"
          data-testid="clinical-context-dialog-disclaimer"
        >
          {CLINICAL_CONTEXT_DISCLAIMER}
        </p>

        <p data-testid="clinical-context-edit-state" className="text-xs font-medium text-ink-700">
          {unsaved ? "Unsaved changes" : "No unsaved changes"}
        </p>

        <div className="grid gap-4 sm:grid-cols-2">
          <div className="space-y-1">
            <label htmlFor="clinical-context-age" className="block text-sm font-medium text-ink-900">
              Age (years)
            </label>
            <input
              id="clinical-context-age"
              data-testid="clinical-context-age-input"
              inputMode="numeric"
              autoComplete="off"
              value={form.age}
              onChange={(changed) => update("age", changed.target.value)}
              placeholder="Not recorded"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 placeholder:text-ink-500/60 focus:border-accent-700 focus:outline-none"
            />
          </div>
          <div className="space-y-1">
            <label htmlFor="clinical-context-sex" className="block text-sm font-medium text-ink-900">
              Sex
            </label>
            <select
              id="clinical-context-sex"
              data-testid="clinical-context-sex-input"
              value={form.sex}
              onChange={(changed) => update("sex", changed.target.value as FormState["sex"])}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
            >
              {SEX_OPTIONS.map((option) => (
                <option key={option.label} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </div>
          <div className="space-y-1">
            <label htmlFor="clinical-context-kps" className="block text-sm font-medium text-ink-900">
              KPS (0–100, steps of 10)
            </label>
            <input
              id="clinical-context-kps"
              data-testid="clinical-context-kps-input"
              inputMode="numeric"
              autoComplete="off"
              value={form.kps}
              onChange={(changed) => update("kps", changed.target.value)}
              placeholder="Not recorded"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 placeholder:text-ink-500/60 focus:border-accent-700 focus:outline-none"
            />
          </div>
          <div className="space-y-1">
            <label htmlFor="clinical-context-steroid" className="block text-sm font-medium text-ink-900">
              Baseline steroid dose ({STEROID_DOSE_UNIT})
            </label>
            <input
              id="clinical-context-steroid"
              data-testid="clinical-context-steroid-input"
              inputMode="decimal"
              autoComplete="off"
              value={form.steroid}
              onChange={(changed) => update("steroid", changed.target.value)}
              placeholder="Not recorded"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 placeholder:text-ink-500/60 focus:border-accent-700 focus:outline-none"
            />
            <p className="text-xs leading-relaxed text-ink-500">
              Leave this blank when the dose was not recorded. Enter 0 only when the
              dose was zero. A blank is not saved as zero.
            </p>
          </div>
        </div>

        <div className="space-y-1">
          <label htmlFor="clinical-context-symptoms" className="block text-sm font-medium text-ink-900">
            Presenting symptoms
          </label>
          <textarea
            id="clinical-context-symptoms"
            data-testid="clinical-context-symptoms-input"
            rows={3}
            maxLength={SYMPTOMS_MAX_LENGTH}
            value={form.symptoms}
            onChange={(changed) => update("symptoms", changed.target.value)}
            placeholder="Not recorded"
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 placeholder:text-ink-500/60 focus:border-accent-700 focus:outline-none"
          />
        </div>

        {error && (
          <p role="alert" data-testid="clinical-context-validation" className="text-xs font-medium text-red-700">
            {error}
          </p>
        )}

        <div className="flex justify-end gap-2">
          <button
            type="button"
            onClick={onCancel}
            className="rounded-lg border border-slate-200 px-4 py-2 text-sm font-semibold text-ink-700 hover:bg-slate-50"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={busy}
            className="inline-flex items-center gap-2 rounded-lg bg-accent-700 px-4 py-2 text-sm font-semibold text-white hover:bg-accent-600 disabled:opacity-60"
          >
            {busy && <Loader2 className="h-4 w-4 animate-spin" aria-hidden />}
            {busy ? "Saving…" : "Save context"}
          </button>
        </div>
      </form>
    </div>
  );
}
