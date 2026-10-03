/**
 * The recorded pathology, and what it lets this application say.
 *
 * Two statements here are worth more than the marker list, and both are
 * presented as the backend computed them:
 *
 *  - **Whether the grade model's cohort premise holds.** The grade ensemble has
 *    no tumour-type gate, so until now every grade it reported rested on an
 *    unchecked premise. A recorded tumour family checks it — and can refute it.
 *  - **Whether the model's grade group matched the pathologist's grade.**
 *    Compared against the *group*, because the model cannot separate grade 2
 *    from grade 3.
 *
 * Nothing here corrects a model. The panel says so, on every state, because a
 * reader seeing "pathology: grade 3, model: grade 4" would otherwise reasonably
 * assume the application had updated itself.
 */

import { CircleCheck, CircleHelp, Info, Microscope, TriangleAlert } from "lucide-react";

import type {
  PathologyReconciliationResponse,
  PathologyResponse,
} from "../../types/api";

interface PathologyPanelProps {
  pathology: PathologyReconciliationResponse;
  onEdit?: () => void;
  onDelete?: () => void;
}

const FAMILY_LABEL: Record<string, string> = {
  adult_diffuse_glioma: "Adult diffuse glioma",
  other_glioma: "Other glioma",
  meningioma: "Meningioma",
  pituitary: "Pituitary tumour",
  metastasis: "Metastasis",
  other: "Other",
  unknown: "Not recorded",
};

/** Markers in the order a report reads them, with their display labels. */
const MARKERS: { key: keyof PathologyResponse; label: string }[] = [
  { key: "idh_status", label: "IDH1/2" },
  { key: "codeletion_1p19q", label: "1p/19q codeletion" },
  { key: "mgmt_promoter", label: "MGMT promoter" },
  { key: "atrx_status", label: "ATRX" },
  { key: "tert_promoter", label: "TERT promoter" },
  { key: "egfr_amplification", label: "EGFR amplification" },
  { key: "cdkn2a_b_deletion", label: "CDKN2A/B deletion" },
  { key: "h3k27m", label: "H3 K27M" },
];

const VALUE_LABEL: Record<string, string> = {
  mutant: "Mutant",
  wildtype: "Wildtype",
  present: "Present",
  absent: "Absent",
  methylated: "Methylated",
  unmethylated: "Unmethylated",
  retained: "Retained",
  loss: "Loss",
  not_tested: "Not tested",
  unknown: "Not recorded",
};

function formatDate(iso: string | null): string {
  if (!iso) return "—";
  const [year, month, day] = iso.split("-").map(Number);
  if (!year || !month || !day) return iso;
  return new Date(Date.UTC(year, month - 1, day)).toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
}

function PremiseBlock({
  premise,
}: {
  premise: NonNullable<PathologyReconciliationResponse["cohort_premise"]>;
}) {
  const refuted = premise.state === "refuted";
  const holds = premise.state === "holds";
  const Icon = refuted ? TriangleAlert : holds ? CircleCheck : CircleHelp;

  return (
    <div
      data-testid="cohort-premise"
      data-state={premise.state}
      role={refuted ? "alert" : "status"}
      className={`flex items-start gap-3 rounded-lg border p-4 ${
        refuted
          ? "border-amber-400/50 bg-caution-50"
          : holds
            ? "border-emerald-600/25 bg-emerald-50/60"
            : "border-slate-200 bg-white"
      }`}
    >
      <Icon
        className={`mt-0.5 h-5 w-5 flex-shrink-0 ${
          refuted ? "text-amber-700" : holds ? "text-emerald-700" : "text-ink-500"
        }`}
        aria-hidden
      />
      <div className="space-y-1">
        <h3
          className={`text-sm font-semibold ${
            refuted ? "text-caution-800" : holds ? "text-emerald-800" : "text-ink-900"
          }`}
        >
          {refuted
            ? "The grade model's cohort premise does not hold here"
            : holds
              ? "The grade model's cohort premise holds"
              : "The grade model's cohort premise is unchecked"}
        </h3>
        <p
          className={`text-sm leading-relaxed ${
            refuted ? "text-caution-800" : "text-ink-700"
          }`}
        >
          {premise.detail}
        </p>
      </div>
    </div>
  );
}

function GradeBlock({
  grade,
  comparedCaseId,
  comparedStudyDate,
}: {
  grade: NonNullable<PathologyReconciliationResponse["grade"]>;
  comparedCaseId: string | null;
  comparedStudyDate: string | null;
}) {
  const disagrees = grade.agreement === "disagrees";

  return (
    <div
      data-testid="grade-reconciliation"
      data-agreement={grade.agreement}
      className={`space-y-2 rounded-lg border p-4 ${
        disagrees ? "border-amber-400/50 bg-caution-50" : "border-slate-200 bg-white"
      }`}
    >
      <div className="flex flex-wrap items-center gap-2">
        <h3
          className={`text-sm font-semibold ${
            disagrees ? "text-caution-800" : "text-ink-900"
          }`}
        >
          Pathology against the model
        </h3>
        <span className="rounded border border-slate-200 bg-white px-2 py-0.5 font-mono text-xs text-ink-700">
          pathology {grade.pathology_grade ?? "—"} · model{" "}
          {grade.model_grade_group ?? "—"}
        </span>
      </div>
      <p
        className={`text-sm leading-relaxed ${disagrees ? "text-caution-800" : "text-ink-700"}`}
      >
        {grade.detail}
      </p>
      {comparedCaseId && (
        <p className="text-xs text-ink-500" data-testid="compared-study">
          Compared against the study of {formatDate(comparedStudyDate)} (
          <span className="font-mono">{comparedCaseId.slice(0, 8)}…</span>), the most
          recent dated study with a completed grade.
        </p>
      )}
    </div>
  );
}

export function PathologyPanel({ pathology, onEdit, onDelete }: PathologyPanelProps) {
  const record = pathology.pathology;

  return (
    <section aria-label="Pathology and molecular profile" className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 font-display text-xl text-ink-950">
          <Microscope className="h-5 w-5 text-ink-500" aria-hidden />
          Pathology
        </h2>
        <div className="flex items-center gap-2">
          {onEdit && (
            <button
              type="button"
              onClick={onEdit}
              className="rounded border border-slate-200 px-3 py-1.5 text-xs font-semibold text-ink-700 transition-colors hover:bg-slate-50"
            >
              {record ? "Edit pathology" : "Record pathology"}
            </button>
          )}
          {onDelete && record && (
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

      {!pathology.has_pathology ? (
        <div className="rounded-lg border border-slate-200 bg-white p-8 text-center">
          <CircleHelp className="mx-auto h-7 w-7 text-ink-500/50" aria-hidden />
          <h3 className="mt-3 font-display text-lg text-ink-950">
            No pathology recorded
          </h3>
          <p className="mx-auto mt-2 max-w-lg text-sm text-ink-500">
            {pathology.notes[0]}
          </p>
        </div>
      ) : (
        <>
          {pathology.cohort_premise && <PremiseBlock premise={pathology.cohort_premise} />}

          {pathology.grade && (
            <GradeBlock
              grade={pathology.grade}
              comparedCaseId={pathology.compared_case_id}
              comparedStudyDate={pathology.compared_study_date}
            />
          )}

          {pathology.missing_for_integrated_diagnosis.length > 0 && (
            <div
              role="status"
              data-testid="incomplete-diagnosis"
              className="rounded-lg border border-slate-300 bg-slate-50 p-4"
            >
              <h3 className="text-sm font-semibold text-ink-900">
                Not a complete WHO CNS 2021 integrated diagnosis
              </h3>
              <ul className="mt-1 list-disc pl-5 text-sm text-ink-700">
                {pathology.missing_for_integrated_diagnosis.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          )}

          {record && (
            <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-4">
              <dl className="grid gap-x-6 gap-y-3 text-sm sm:grid-cols-2">
                <div>
                  <dt className="text-xs text-ink-500">Diagnosis</dt>
                  <dd className="mt-0.5 text-ink-900">{record.diagnosis ?? "—"}</dd>
                </div>
                <div>
                  <dt className="text-xs text-ink-500">Tumour family</dt>
                  <dd className="mt-0.5 text-ink-900">
                    {FAMILY_LABEL[record.tumour_family] ?? record.tumour_family}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-ink-500">WHO grade (pathology)</dt>
                  <dd className="mt-0.5 tabular-nums text-ink-900">
                    {record.who_grade ?? "Not graded"}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-ink-500">Report date</dt>
                  <dd className="mt-0.5 text-ink-900">{formatDate(record.report_date)}</dd>
                </div>
                {record.ki67_percent != null && (
                  <div>
                    <dt className="text-xs text-ink-500">Ki-67</dt>
                    <dd className="mt-0.5 tabular-nums text-ink-900">
                      {record.ki67_percent}%
                    </dd>
                  </div>
                )}
              </dl>

              <div className="border-t border-slate-100 pt-3">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-500">
                  Molecular markers
                </h3>
                <ul className="mt-2 grid gap-x-6 gap-y-1.5 text-sm sm:grid-cols-2">
                  {MARKERS.map(({ key, label }) => {
                    const value = String(record[key] ?? "unknown");
                    const recorded = value !== "unknown" && value !== "not_tested";
                    return (
                      <li
                        key={key}
                        data-testid={`marker-${key}`}
                        className="flex items-baseline justify-between gap-3"
                      >
                        <span className="text-ink-500">{label}</span>
                        <span
                          className={
                            recorded ? "font-medium text-ink-900" : "text-ink-500"
                          }
                        >
                          {VALUE_LABEL[value] ?? value}
                        </span>
                      </li>
                    );
                  })}
                </ul>
              </div>
            </div>
          )}

          <ul className="space-y-1.5" data-testid="pathology-notes">
            {pathology.notes.map((note) => (
              <li key={note} className="flex items-start gap-2 text-xs leading-relaxed text-ink-600">
                <Info className="mt-0.5 h-3.5 w-3.5 flex-shrink-0 text-ink-500" aria-hidden />
                <span>{note}</span>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}
