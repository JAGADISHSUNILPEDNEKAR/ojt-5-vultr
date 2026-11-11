/**
 * RANO response assessment for a subject's series.
 *
 * The panel renders a calculator's output, and its hardest job is making the
 * withheld case read correctly. When confirmation is outstanding the backend
 * returns `category: "not_evaluable"` with a `provisional_category`, and this
 * must show as *"progression suspected, not confirmed"* — never as a bare "PD"
 * chip, and never as nothing at all. That is the same shape the tumour-type
 * panel uses when it withholds a headline.
 *
 * Every reason string comes from the backend, which owns the criteria. This
 * component chooses presentation only; it never decides a category, never
 * reorders the criteria, and never paraphrases a caveat.
 */

import { CircleHelp, Info, TriangleAlert } from "lucide-react";

import type {
  RanoCategory,
  RanoCriteriaSet,
  RanoTimepointAssessment,
  SubjectRanoResponse,
} from "../../types/api";
import { RANO_2_VERSION, RANO_LGG_VERSION } from "../../types/api";
import { displayedCriteriaVersions, ranoDisclaimer } from "../../lib/ranoDisclaimer";
import { T2_FLAIR_CAVEAT } from "../../lib/structuredFindings";

interface RanoPanelProps {
  rano: SubjectRanoResponse;
  /** Opens the criteria editor for one study. The version is set when both are shown. */
  onEdit?: (caseId: string, criteriaVersion?: string) => void;
}

const CATEGORY_LABEL: Record<RanoCategory, string> = {
  CR: "Complete response",
  PR: "Partial response",
  MR: "Minor response",
  SD: "Stable disease",
  PD: "Progression",
  not_evaluable: "Not evaluable",
};

const CATEGORY_CHIP: Record<RanoCategory, string> = {
  CR: "border-emerald-600/30 bg-emerald-50 text-emerald-800",
  PR: "border-emerald-600/20 bg-emerald-50/70 text-emerald-700",
  MR: "border-sky-600/30 bg-sky-50 text-sky-800",
  SD: "border-slate-300 bg-slate-50 text-ink-700",
  PD: "border-red-300 bg-red-50 text-red-800",
  not_evaluable: "border-slate-300 bg-white text-ink-500",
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

/**
 * The category chip. A withheld category is shown as its provisional value
 * plus the word "suspected", so the chip can never be read as an assertion.
 */
function CategoryChip({
  assessment,
  testId,
}: {
  assessment: RanoTimepointAssessment;
  testId?: string;
}) {
  const id = testId ?? `rano-chip-${assessment.case_id}`;
  const withheld =
    assessment.category === "not_evaluable" && assessment.provisional_category !== null;

  if (withheld) {
    const provisional = assessment.provisional_category!;
    return (
      <span
        data-testid={id}
        data-category="not_evaluable"
        data-provisional={provisional}
        className="inline-flex items-center gap-1.5 rounded-full border border-amber-400/50 bg-caution-50 px-2.5 py-1 text-xs font-semibold text-caution-800"
      >
        <TriangleAlert className="h-3.5 w-3.5" aria-hidden />
        {CATEGORY_LABEL[provisional]} suspected — not confirmed
      </span>
    );
  }

  return (
    <span
      data-testid={id}
      data-category={assessment.category}
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-semibold ${
        CATEGORY_CHIP[assessment.category]
      }`}
    >
      {CATEGORY_LABEL[assessment.category]}
      {assessment.confirmation_required && assessment.confirmed === null && " (unconfirmed)"}
      {assessment.confirmed === false && !assessment.pseudoprogression && " (not sustained)"}
    </span>
  );
}

function AssessmentCard({
  assessment,
  onEdit,
}: {
  assessment: RanoTimepointAssessment;
  onEdit?: (caseId: string, criteriaVersion?: string) => void;
}) {
  return (
    <li
      data-testid={`rano-entry-${assessment.case_id}`}
      className="space-y-3 rounded-lg border border-slate-200 bg-white p-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm font-medium text-ink-900">
              {formatDate(assessment.study_date)}
            </span>
            {assessment.timepoint_label && (
              <span className="text-xs text-ink-500">{assessment.timepoint_label}</span>
            )}
            {assessment.is_baseline && (
              <span className="rounded bg-slate-100 px-1.5 py-0.5 text-xs font-medium text-ink-700">
                Baseline
              </span>
            )}
          </div>
          <CategoryChip assessment={assessment} />
        </div>
        {onEdit && (
          <button
            type="button"
            onClick={() => onEdit(assessment.case_id)}
            className="rounded border border-slate-200 px-2.5 py-1 text-xs font-semibold text-ink-700 transition-colors hover:bg-slate-50"
          >
            Edit criteria
          </button>
        )}
      </div>

      {assessment.pseudoprogression && (
        <p
          data-testid={`pseudoprogression-${assessment.case_id}`}
          className="rounded border border-amber-400/40 bg-caution-50 p-2.5 text-xs font-medium text-caution-800"
        >
          Retrospectively pseudoprogression: a later study did not confirm
          progression.
        </p>
      )}

      <dl className="grid gap-x-6 gap-y-2 text-xs sm:grid-cols-4">
        <div>
          <dt className="text-ink-500">Measurement</dt>
          <dd className="mt-0.5 font-mono tabular-nums text-ink-900">
            {assessment.spd_mm2 == null ? "—" : `${assessment.spd_mm2.toFixed(0)} mm²`}
          </dd>
        </div>
        <div>
          <dt className="text-ink-500">vs baseline</dt>
          <dd className="mt-0.5 font-mono tabular-nums text-ink-900">
            {assessment.percent_change_from_baseline == null
              ? "—"
              : `${assessment.percent_change_from_baseline > 0 ? "+" : ""}${assessment.percent_change_from_baseline.toFixed(1)}%`}
          </dd>
        </div>
        <div>
          <dt className="text-ink-500">vs nadir</dt>
          <dd className="mt-0.5 font-mono tabular-nums text-ink-900">
            {assessment.percent_change_from_nadir == null
              ? "—"
              : `${assessment.percent_change_from_nadir > 0 ? "+" : ""}${assessment.percent_change_from_nadir.toFixed(1)}%`}
          </dd>
        </div>
        <div>
          <dt className="text-ink-500">Nadir</dt>
          <dd className="mt-0.5 font-mono tabular-nums text-ink-900">
            {assessment.nadir_spd_mm2 == null
              ? "—"
              : `${assessment.nadir_spd_mm2.toFixed(0)} mm²`}
          </dd>
        </div>
      </dl>

      {assessment.within_post_radiotherapy_window && (
        <p
          data-testid={`post-rt-${assessment.case_id}`}
          className="text-xs font-medium text-caution-800"
        >
          Within 12 weeks of the end of radiotherapy.
        </p>
      )}

      <ul className="space-y-1.5 border-t border-slate-100 pt-3">
        {assessment.reasons.map((reason) => (
          <li key={reason} className="flex items-start gap-2 text-xs leading-relaxed text-ink-600">
            <Info className="mt-0.5 h-3.5 w-3.5 flex-shrink-0 text-ink-500" aria-hidden />
            <span>{reason}</span>
          </li>
        ))}
      </ul>
    </li>
  );
}

export function RanoPanel({ rano, onEdit }: RanoPanelProps) {
  const sets = criteriaSets(rano);
  const versionLabel = displayedCriteriaVersions(sets.map((set) => set.criteria_version));

  return (
    <section aria-label="RANO response assessment" className="space-y-4">
      <div className="space-y-2 rounded-lg border border-slate-200 bg-white p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-display text-xl text-ink-950">Response assessment</h2>
          <span
            data-testid="criteria-version"
            className="rounded border border-slate-200 px-2 py-0.5 font-mono text-xs text-ink-600"
          >
            {sets.length > 1 ? versionLabel : rano.criteria_version}
          </span>
        </div>
        <p className="text-xs leading-relaxed text-ink-600" data-testid="rano-disclaimer">
          {ranoDisclaimer(versionLabel)}
        </p>
        <p className="text-xs leading-relaxed text-ink-600" data-testid="calculator-note">
          {rano.calculator_note}
        </p>
      </div>

      {sets.length > 1 ? (
        <MultiCriteriaSets rano={rano} sets={sets} onEdit={onEdit} />
      ) : (
        <SingleCriteriaSet rano={rano} onEdit={onEdit} />
      )}
    </section>
  );
}

function criteriaSets(rano: SubjectRanoResponse): RanoCriteriaSet[] {
  if (rano.criteria_sets && rano.criteria_sets.length > 0) return rano.criteria_sets;
  return [
    {
      criteria_version: rano.criteria_version,
      assessments: rano.assessments,
      excluded_undated_case_ids: rano.excluded_undated_case_ids,
      missing_assessment_case_ids: rano.missing_assessment_case_ids,
      calculator_note: rano.calculator_note,
      limitations: [],
    },
  ];
}

function SingleCriteriaSet({
  rano,
  onEdit,
}: {
  rano: SubjectRanoResponse;
  onEdit?: (caseId: string, criteriaVersion?: string) => void;
}) {
  const hasExclusions =
    rano.excluded_undated_case_ids.length > 0 || rano.missing_assessment_case_ids.length > 0;

  return (
    <>
      {hasExclusions && (
        <div
          role="status"
          data-testid="rano-exclusions"
          className="space-y-1 rounded-lg border border-slate-300 bg-slate-50 p-4 text-xs leading-relaxed text-ink-700"
        >
          {rano.excluded_undated_case_ids.length > 0 && (
            <p>
              <strong className="font-semibold">
                {rano.excluded_undated_case_ids.length}
              </strong>{" "}
              {rano.excluded_undated_case_ids.length === 1 ? "study is" : "studies are"}{" "}
              excluded for having no acquisition date. A response category describes a
              change over time, so a study with no date has no place in the series.
            </p>
          )}
          {rano.missing_assessment_case_ids.length > 0 && (
            <div className="space-y-2">
              <p>
                <strong className="font-semibold">
                  {rano.missing_assessment_case_ids.length}
                </strong>{" "}
                dated{" "}
                {rano.missing_assessment_case_ids.length === 1 ? "study has" : "studies have"}{" "}
                no entered criteria yet, so {rano.missing_assessment_case_ids.length === 1 ? "it is" : "they are"}{" "}
                not assessed.
              </p>
              {onEdit && (
                <ul className="flex flex-wrap gap-2">
                  {rano.missing_assessment_case_ids.map((caseId) => (
                    <li key={caseId}>
                      <button
                        type="button"
                        data-testid={`enter-criteria-${caseId}`}
                        onClick={() => onEdit(caseId)}
                        className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2 py-1 font-mono text-xs font-semibold text-accent-700 transition-colors hover:bg-slate-50"
                      >
                        Enter criteria for {caseId.slice(0, 8)}…
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>
      )}

      {rano.assessments.length === 0 ? (
        <div className="rounded-lg border border-slate-200 bg-white p-10 text-center">
          <CircleHelp className="mx-auto h-8 w-8 text-ink-500/50" aria-hidden />
          <h3 className="mt-3 font-display text-lg text-ink-950">Nothing to assess yet</h3>
          <p className="mx-auto mt-2 max-w-md text-sm text-ink-500">
            A response assessment needs at least one dated study with entered
            criteria. Enter the sum of products of perpendicular diameters a reader
            measured, along with the corticosteroid dose and clinical status.
          </p>
        </div>
      ) : (
        <ul className="space-y-3">
          {rano.assessments.map((assessment) => (
            <AssessmentCard
              key={assessment.case_id}
              assessment={assessment}
              onEdit={onEdit}
            />
          ))}
        </ul>
      )}
    </>
  );
}

function responseHeadline(assessment: RanoTimepointAssessment): string {
  if (assessment.category === "not_evaluable" && assessment.provisional_category) {
    return `provisional:${assessment.provisional_category}`;
  }
  return assessment.category;
}

function versionSlug(version: string): string {
  return version
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
}

function MultiCriteriaSets({
  rano,
  sets,
  onEdit,
}: {
  rano: SubjectRanoResponse;
  sets: RanoCriteriaSet[];
  onEdit?: (caseId: string, criteriaVersion?: string) => void;
}) {
  const byCase = new Map<
    string,
    { date: string; label: string | null; byVersion: Map<string, RanoTimepointAssessment> }
  >();
  for (const set of sets) {
    for (const assessment of set.assessments) {
      const existing = byCase.get(assessment.case_id);
      const entry = existing ?? {
        date: assessment.study_date,
        label: assessment.timepoint_label,
        byVersion: new Map<string, RanoTimepointAssessment>(),
      };
      entry.byVersion.set(set.criteria_version, assessment);
      byCase.set(assessment.case_id, entry);
    }
  }
  const ordered = [...byCase.entries()].sort((left, right) =>
    left[1].date.localeCompare(right[1].date),
  );
  const missingAll =
    sets[0]?.missing_assessment_case_ids.filter((caseId) =>
      sets.every((set) => set.missing_assessment_case_ids.includes(caseId)),
    ) ?? [];

  return (
    <>
      <p className="text-xs leading-relaxed text-ink-600">
        Each criteria set is calculated on its own. A difference between them is
        shown as both results.
      </p>
      {sets.some((set) => set.criteria_version === RANO_LGG_VERSION) && (
        <p data-testid="rano-lgg-intro" className="text-xs leading-relaxed text-ink-600">
          RANO-LGG (2011) is the low-grade glioma criteria set. The reader selects
          it. The model&apos;s WHO grade does not. Its T2/FLAIR product is entered
          by the reader. {T2_FLAIR_CAVEAT} The automated NE measurement is not that
          product and is not used.
        </p>
      )}
      {sets
        .filter((set) => set.limitations.length > 0)
        .map((set) => (
          <div
            key={set.criteria_version}
            data-testid={
              set.criteria_version === RANO_2_VERSION
                ? "rano-2-limitations"
                : `limitations-${versionSlug(set.criteria_version)}`
            }
            className="space-y-1 rounded-lg border border-slate-200 bg-white p-4 text-xs leading-relaxed text-ink-600"
          >
            <p className="font-semibold text-ink-800">
              Limits of {set.criteria_version} in this calculator
            </p>
            <ul className="list-disc space-y-1 pl-4">
              {set.limitations.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
          </div>
        ))}
      {rano.excluded_undated_case_ids.length > 0 && (
        <div
          role="status"
          data-testid="rano-exclusions"
          className="rounded-lg border border-slate-300 bg-slate-50 p-4 text-xs leading-relaxed text-ink-700"
        >
          <p>
            <strong className="font-semibold">{rano.excluded_undated_case_ids.length}</strong>{" "}
            {rano.excluded_undated_case_ids.length === 1 ? "study is" : "studies are"} excluded
            for having no acquisition date. A response category describes a change over time,
            so a study with no date has no place in the series.
          </p>
        </div>
      )}
      {missingAll.length > 0 && onEdit && (
        <div data-testid="rano-missing-all" className="flex flex-wrap gap-2">
          {missingAll.map((caseId) => (
            <button
              key={caseId}
              type="button"
              data-testid={`enter-criteria-${caseId}`}
              onClick={() => onEdit(caseId)}
              className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2 py-1 font-mono text-xs font-semibold text-accent-700"
            >
              Enter criteria for {caseId.slice(0, 8)}…
            </button>
          ))}
        </div>
      )}
      {ordered.length === 0 ? (
        <div className="rounded-lg border border-slate-200 bg-white p-10 text-center">
          <CircleHelp className="mx-auto h-8 w-8 text-ink-500/50" aria-hidden />
          <h3 className="mt-3 font-display text-lg text-ink-950">Nothing to assess yet</h3>
          <p className="mx-auto mt-2 max-w-md text-sm text-ink-500">
            A response assessment needs at least one dated study with entered criteria.
            Choose the criteria version when you enter them. The model grade does not
            choose it.
          </p>
        </div>
      ) : (
        <ul className="space-y-3">
          {ordered.map(([caseId, entry]) => {
            const headlines = sets
              .map((set) => entry.byVersion.get(set.criteria_version))
              .filter((assessment): assessment is RanoTimepointAssessment => assessment != null)
              .map(responseHeadline);
            const disagree = new Set(headlines).size > 1;
            return (
              <li
                key={caseId}
                data-testid={`rano-entry-${caseId}`}
                className="space-y-3 rounded-lg border border-slate-200 bg-white p-4"
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-sm font-medium text-ink-900">{formatDate(entry.date)}</span>
                  {entry.label && <span className="text-xs text-ink-500">{entry.label}</span>}
                </div>
                {disagree && (
                  <p
                    data-testid={`rano-disagreement-${caseId}`}
                    className="rounded border border-amber-400/50 bg-caution-50 p-2.5 text-xs font-medium text-caution-800"
                  >
                    These criteria versions disagree for this timepoint. Both are shown.
                    The choice between them is clinical and is yours.
                  </p>
                )}
                <div className="space-y-3">
                  {sets.map((set) => {
                    const assessment = entry.byVersion.get(set.criteria_version);
                    const slug = versionSlug(set.criteria_version);
                    if (!assessment) {
                      return (
                        <p
                          key={set.criteria_version}
                          data-testid={`rano-missing-${slug}-${caseId}`}
                          className="text-xs text-ink-600"
                        >
                          No {set.criteria_version} assessment has been entered for this study.
                        </p>
                      );
                    }
                    return (
                      <VersionResult
                        key={set.criteria_version}
                        assessment={assessment}
                        slug={slug}
                        onEdit={onEdit}
                      />
                    );
                  })}
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </>
  );
}

function VersionResult({
  assessment,
  slug,
  onEdit,
}: {
  assessment: RanoTimepointAssessment;
  slug: string;
  onEdit?: (caseId: string, criteriaVersion?: string) => void;
}) {
  const isRano2 = assessment.criteria_version === RANO_2_VERSION;
  const isLgg = assessment.criteria_version === RANO_LGG_VERSION;
  return (
    <div
      data-testid={`rano-version-${slug}-${assessment.case_id}`}
      className="space-y-2 rounded border border-slate-100 p-3"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="space-y-1">
          <span className="font-mono text-xs text-ink-600">{assessment.criteria_version}</span>
          <div className="flex flex-wrap items-center gap-2">
            {assessment.is_baseline && (
              <span className="rounded bg-slate-100 px-1.5 py-0.5 text-xs font-medium text-ink-700">
                Baseline
              </span>
            )}
            {assessment.pre_baseline && (
              <span className="rounded bg-slate-100 px-1.5 py-0.5 text-xs font-medium text-ink-700">
                Not the response baseline
              </span>
            )}
          </div>
          <CategoryChip assessment={assessment} testId={`rano-chip-${assessment.case_id}-${slug}`} />
        </div>
        {onEdit && (
          <button
            type="button"
            onClick={() => onEdit(assessment.case_id, assessment.criteria_version)}
            className="rounded border border-slate-200 px-2.5 py-1 text-xs font-semibold text-ink-700 transition-colors hover:bg-slate-50"
          >
            Edit {assessment.criteria_version} criteria
          </button>
        )}
      </div>
      {assessment.pseudoprogression && (
        <p
          data-testid={`pseudoprogression-${assessment.case_id}-${slug}`}
          className="rounded border border-amber-400/40 bg-caution-50 p-2.5 text-xs font-medium text-caution-800"
        >
          Retrospectively pseudoprogression: a later study did not confirm progression.
        </p>
      )}
      <dl className="grid gap-x-6 gap-y-2 text-xs sm:grid-cols-4">
        <div>
          <dt className="text-ink-500">
            {isLgg ? "Reader-entered T2/FLAIR product" : "Measurement"}
          </dt>
          <dd
            className="mt-0.5 font-mono tabular-nums text-ink-900"
            data-testid={isLgg ? `lgg-product-${assessment.case_id}` : undefined}
          >
            {assessment.spd_mm2 == null ? "—" : `${assessment.spd_mm2.toFixed(0)} mm²`}
          </dd>
        </div>
        <div>
          <dt className="text-ink-500">vs baseline</dt>
          <dd className="mt-0.5 font-mono tabular-nums text-ink-900">
            {formatPercent(assessment.percent_change_from_baseline)}
          </dd>
        </div>
        <div>
          <dt className="text-ink-500">vs nadir</dt>
          <dd className="mt-0.5 font-mono tabular-nums text-ink-900">
            {formatPercent(assessment.percent_change_from_nadir)}
          </dd>
        </div>
        <div>
          <dt className="text-ink-500">Nadir</dt>
          <dd className="mt-0.5 font-mono tabular-nums text-ink-900">
            {assessment.nadir_spd_mm2 == null ? "—" : `${assessment.nadir_spd_mm2.toFixed(0)} mm²`}
          </dd>
        </div>
      </dl>
      {assessment.within_post_radiotherapy_window && (
        <p
          data-testid={`post-rt-${assessment.case_id}-${slug}`}
          className="text-xs font-medium text-caution-800"
        >
          Within 12 weeks of the end of radiotherapy.
        </p>
      )}
      {isRano2 && (
        <p data-testid={`ne-caveat-${assessment.case_id}`} className="text-xs leading-relaxed text-ink-600">
          {T2_FLAIR_CAVEAT} The stored NE measurement is not used to call this category.
        </p>
      )}
      {isLgg && (
        <p data-testid={`lgg-caveat-${assessment.case_id}`} className="text-xs leading-relaxed text-ink-600">
          RANO-LGG assesses low-grade glioma on a reader-entered T2/FLAIR product.
          {T2_FLAIR_CAVEAT} This number is not the automated NE measurement, and
          that measurement was not used. The model&apos;s WHO grade did not select
          this criteria set.
        </p>
      )}
      <ul className="space-y-1.5 border-t border-slate-100 pt-3">
        {assessment.reasons.map((reason) => (
          <li key={reason} className="flex items-start gap-2 text-xs leading-relaxed text-ink-600">
            <Info className="mt-0.5 h-3.5 w-3.5 flex-shrink-0 text-ink-500" aria-hidden />
            <span>{reason}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function formatPercent(value: number | null): string {
  if (value == null) return "—";
  return `${value > 0 ? "+" : ""}${value.toFixed(1)}%`;
}
