/**
 * Record the confirmed pathology and molecular profile.
 *
 * Every field is entered by a reader; no model in this application produces a
 * molecular marker. Two choices in this form matter:
 *
 *  - **"Not tested" and "Not recorded" are separate options** on every marker. A
 *    marker nobody looked at is not a marker that came back negative, and
 *    collapsing them would make an untested gene read as a wildtype result.
 *  - **The diagnosis field is short and says not to paste a report.** A pathology
 *    report is highly identifying and this application has no PHI handling.
 */

import { Loader2 } from "lucide-react";
import { useState } from "react";

import { savePathology } from "../../lib/api";
import {
  ApiError,
  type PathologyInput,
  type PathologyResponse,
  type TumourFamily,
} from "../../types/api";

interface PathologyDialogProps {
  subjectId: string;
  existing: PathologyResponse | null;
  onCancel: () => void;
  onSaved: () => void;
}

const FAMILIES: { value: TumourFamily; label: string }[] = [
  { value: "unknown", label: "Not recorded" },
  { value: "adult_diffuse_glioma", label: "Adult diffuse glioma" },
  { value: "other_glioma", label: "Other glioma" },
  { value: "meningioma", label: "Meningioma" },
  { value: "pituitary", label: "Pituitary tumour" },
  { value: "metastasis", label: "Metastasis" },
  { value: "other", label: "Other" },
];

/** Every marker offers "not tested" and "not recorded" as distinct answers. */
const MARKER_FIELDS: {
  key: keyof PathologyInput;
  label: string;
  options: { value: string; label: string }[];
}[] = [
  {
    key: "idh_status",
    label: "IDH1/2",
    options: [
      { value: "unknown", label: "Not recorded" },
      { value: "not_tested", label: "Not tested" },
      { value: "mutant", label: "Mutant" },
      { value: "wildtype", label: "Wildtype" },
    ],
  },
  {
    key: "codeletion_1p19q",
    label: "1p/19q codeletion",
    options: [
      { value: "unknown", label: "Not recorded" },
      { value: "not_tested", label: "Not tested" },
      { value: "present", label: "Present" },
      { value: "absent", label: "Absent" },
    ],
  },
  {
    key: "mgmt_promoter",
    label: "MGMT promoter",
    options: [
      { value: "unknown", label: "Not recorded" },
      { value: "not_tested", label: "Not tested" },
      { value: "methylated", label: "Methylated" },
      { value: "unmethylated", label: "Unmethylated" },
    ],
  },
  {
    key: "atrx_status",
    label: "ATRX",
    options: [
      { value: "unknown", label: "Not recorded" },
      { value: "not_tested", label: "Not tested" },
      { value: "retained", label: "Retained" },
      { value: "loss", label: "Loss" },
    ],
  },
  {
    key: "tert_promoter",
    label: "TERT promoter",
    options: [
      { value: "unknown", label: "Not recorded" },
      { value: "not_tested", label: "Not tested" },
      { value: "mutant", label: "Mutant" },
      { value: "wildtype", label: "Wildtype" },
    ],
  },
  {
    key: "egfr_amplification",
    label: "EGFR amplification",
    options: [
      { value: "unknown", label: "Not recorded" },
      { value: "not_tested", label: "Not tested" },
      { value: "present", label: "Present" },
      { value: "absent", label: "Absent" },
    ],
  },
  {
    key: "cdkn2a_b_deletion",
    label: "CDKN2A/B deletion",
    options: [
      { value: "unknown", label: "Not recorded" },
      { value: "not_tested", label: "Not tested" },
      { value: "present", label: "Present" },
      { value: "absent", label: "Absent" },
    ],
  },
  {
    key: "h3k27m",
    label: "H3 K27M",
    options: [
      { value: "unknown", label: "Not recorded" },
      { value: "not_tested", label: "Not tested" },
      { value: "mutant", label: "Mutant" },
      { value: "wildtype", label: "Wildtype" },
    ],
  },
];

function emptyInput(): PathologyInput {
  return {
    diagnosis: null,
    tumour_family: "unknown",
    who_grade: null,
    idh_status: "unknown",
    codeletion_1p19q: "unknown",
    mgmt_promoter: "unknown",
    atrx_status: "unknown",
    tert_promoter: "unknown",
    egfr_amplification: "unknown",
    cdkn2a_b_deletion: "unknown",
    h3k27m: "unknown",
    ki67_percent: null,
    report_date: null,
  };
}

export function PathologyDialog({
  subjectId,
  existing,
  onCancel,
  onSaved,
}: PathologyDialogProps) {
  const [form, setForm] = useState<PathologyInput>(() => {
    if (!existing) return emptyInput();
    const { subject_id: _subjectId, updated_at: _updatedAt, ...input } = existing;
    return input;
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function update<K extends keyof PathologyInput>(key: K, value: PathologyInput[K]) {
    setForm((previous) => ({ ...previous, [key]: value }));
  }

  async function handleSave(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await savePathology(subjectId, form);
      onSaved();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not save the pathology.");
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
        aria-labelledby="pathology-dialog-title"
        data-testid="pathology-dialog"
        className="my-8 w-full max-w-2xl space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow-xl"
      >
        <div>
          <h2 id="pathology-dialog-title" className="text-base font-semibold text-ink-950">
            Pathology and molecular profile
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-ink-500">
            Entered by a reader — no model here produces a molecular marker.
            Recording the tumour family is what makes the grade model&apos;s cohort
            premise checkable, and nothing recorded here alters a model output.
          </p>
        </div>

        <div className="space-y-1">
          <label htmlFor="pathology-diagnosis" className="block text-sm font-medium text-ink-900">
            Diagnosis line
          </label>
          <input
            id="pathology-diagnosis"
            type="text"
            maxLength={160}
            value={form.diagnosis ?? ""}
            onChange={(changed) => update("diagnosis", changed.target.value || null)}
            placeholder="Astrocytoma, IDH-mutant, CNS WHO grade 3"
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 placeholder:text-ink-500/60 focus:border-accent-700 focus:outline-none"
          />
          <p className="text-xs leading-relaxed text-ink-500">
            A diagnosis line only.{" "}
            <strong className="font-semibold text-ink-700">
              Do not paste the pathology report and do not enter identifiers
            </strong>{" "}
            — this is a research prototype with no PHI handling and no de-identification.
          </p>
        </div>

        <div className="grid gap-3 sm:grid-cols-3">
          <div className="space-y-1">
            <label htmlFor="pathology-family" className="block text-sm font-medium text-ink-900">
              Tumour family
            </label>
            <select
              id="pathology-family"
              value={form.tumour_family}
              onChange={(changed) =>
                update("tumour_family", changed.target.value as TumourFamily)
              }
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
            >
              {FAMILIES.map((family) => (
                <option key={family.value} value={family.value}>
                  {family.label}
                </option>
              ))}
            </select>
          </div>
          <div className="space-y-1">
            <label htmlFor="pathology-grade" className="block text-sm font-medium text-ink-900">
              WHO grade
            </label>
            <select
              id="pathology-grade"
              value={form.who_grade ?? ""}
              onChange={(changed) =>
                update("who_grade", changed.target.value === "" ? null : Number(changed.target.value))
              }
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
            >
              <option value="">Not graded</option>
              {[1, 2, 3, 4].map((grade) => (
                <option key={grade} value={grade}>
                  {grade}
                </option>
              ))}
            </select>
          </div>
          <div className="space-y-1">
            <label htmlFor="pathology-report-date" className="block text-sm font-medium text-ink-900">
              Report date
            </label>
            <input
              id="pathology-report-date"
              type="date"
              value={form.report_date ?? ""}
              onChange={(changed) => update("report_date", changed.target.value || null)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
            />
          </div>
        </div>

        <fieldset className="space-y-3">
          <legend className="text-sm font-medium text-ink-900">Molecular markers</legend>
          <p className="text-xs leading-relaxed text-ink-500">
            &ldquo;Not tested&rdquo; and &ldquo;Not recorded&rdquo; are different
            answers. A marker nobody looked at is not a marker that came back
            negative.
          </p>
          <div className="grid gap-3 sm:grid-cols-2">
            {MARKER_FIELDS.map(({ key, label, options }) => (
              <div key={key} className="space-y-1">
                <label
                  htmlFor={`pathology-${key}`}
                  className="block text-xs font-medium text-ink-700"
                >
                  {label}
                </label>
                <select
                  id={`pathology-${key}`}
                  value={String(form[key] ?? "unknown")}
                  onChange={(changed) =>
                    update(key, changed.target.value as PathologyInput[typeof key])
                  }
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
                >
                  {options.map((option) => (
                    <option key={option.value} value={option.value}>
                      {option.label}
                    </option>
                  ))}
                </select>
              </div>
            ))}
            <div className="space-y-1">
              <label htmlFor="pathology-ki67" className="block text-xs font-medium text-ink-700">
                Ki-67 (%)
              </label>
              <input
                id="pathology-ki67"
                type="number"
                min={0}
                max={100}
                step="any"
                value={form.ki67_percent ?? ""}
                onChange={(changed) =>
                  update(
                    "ki67_percent",
                    changed.target.value === "" ? null : Number(changed.target.value),
                  )
                }
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
              />
            </div>
          </div>
        </fieldset>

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
            Save pathology
          </button>
        </div>
      </form>
    </div>
  );
}
