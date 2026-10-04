/**
 * Extent of resection across each recorded surgery.
 *
 * The panel's hardest job is **not** answering the question a reader most wants
 * answered. "Was it a gross total resection?" has no single answer: published
 * thresholds disagree — volumetric series have used <0.175 cm³ residual, 95 %,
 * 98 % and "no measurable residual" — so printing a category would manufacture
 * agreement the literature does not have. The percentage and the residual volume
 * are shown instead, residual volume being what the survival literature
 * associates with outcome, and the reason says why no category appears.
 *
 * Timing is given equal weight to the number, because it decides whether the
 * number means anything: beyond about 72 hours, post-surgical enhancement is
 * segmented along with residual tumour. Dates are stored without times, so day 3
 * is shown as borderline rather than rounded.
 */

import { CircleCheck, Info, Scissors, TriangleAlert } from "lucide-react";

import type {
  RegionResectionResponse,
  ResectionAssessmentResponse,
  ResectionTiming,
  SubjectResectionResponse,
} from "../../types/api";

interface ResectionPanelProps {
  resection: SubjectResectionResponse;
}

const REGION_LABEL: Record<RegionResectionResponse["key"], string> = {
  ET: "Enhancing tumour",
  TC: "Tumour core",
  WT: "Whole tumour",
};

const TIMING: Record<ResectionTiming, { label: string; tone: string; alert: boolean }> = {
  within_window: {
    label: "Inside the 72-hour window",
    tone: "border-emerald-600/25 bg-emerald-50/60 text-emerald-800",
    alert: false,
  },
  borderline: {
    label: "Day 3 — between 48 and 96 hours",
    tone: "border-amber-400/50 bg-caution-50 text-caution-800",
    alert: true,
  },
  outside_window: {
    label: "Outside the 72-hour window",
    tone: "border-amber-400/50 bg-caution-50 text-caution-800",
    alert: true,
  },
  unknown: {
    label: "Timing not established",
    tone: "border-slate-300 bg-slate-50 text-ink-700",
    alert: false,
  },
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

function AssessmentCard({ assessment }: { assessment: ResectionAssessmentResponse }) {
  const timing = TIMING[assessment.timing] ?? TIMING.unknown;
  const measured = assessment.regions.length > 0;

  return (
    <li
      data-testid={`resection-${assessment.surgery_event_id}`}
      data-timing={assessment.timing}
      className="space-y-3 rounded-lg border border-slate-200 bg-white p-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="space-y-0.5">
          <h3 className="flex items-center gap-2 text-sm font-medium text-ink-900">
            <Scissors className="h-4 w-4 text-violet-700" aria-hidden />
            Surgery {formatDate(assessment.surgery_date)}
            {assessment.surgery_label && (
              <span className="font-normal text-ink-700">— {assessment.surgery_label}</span>
            )}
          </h3>
          {measured && (
            <p className="text-xs text-ink-500">
              {formatDate(assessment.pre_op_date)} (−{assessment.days_before_surgery}d) →{" "}
              {formatDate(assessment.post_op_date)} (+{assessment.days_after_surgery}d)
            </p>
          )}
        </div>
        {measured && (
          <span
            data-testid={`timing-${assessment.surgery_event_id}`}
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-semibold ${timing.tone}`}
          >
            {timing.alert ? (
              <TriangleAlert className="h-3.5 w-3.5" aria-hidden />
            ) : (
              <CircleCheck className="h-3.5 w-3.5" aria-hidden />
            )}
            {timing.label}
          </span>
        )}
      </div>

      {measured && (
        <div className="overflow-x-auto">
          <table className="min-w-full text-left text-sm">
            <thead>
              <tr className="text-xs uppercase tracking-wider text-ink-500">
                <th scope="col" className="pb-2 pr-4 font-medium">Region</th>
                <th scope="col" className="pb-2 pr-4 font-medium">Before</th>
                <th scope="col" className="pb-2 pr-4 font-medium">Residual</th>
                <th scope="col" className="pb-2 font-medium">Removed</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {assessment.regions.map((region) => (
                <tr key={region.key} data-testid={`resection-region-${region.key}`}>
                  <th scope="row" className="py-2 pr-4 text-left font-medium text-ink-900">
                    {REGION_LABEL[region.key]}
                    {region.key === "ET" && (
                      <span className="ml-1.5 text-xs font-normal text-ink-500">
                        (conventional)
                      </span>
                    )}
                  </th>
                  <td className="py-2 pr-4 tabular-nums text-ink-700">
                    {region.pre_op_cm3.toFixed(2)} cm³
                  </td>
                  <td className="py-2 pr-4 tabular-nums font-medium text-ink-900">
                    {region.residual_cm3.toFixed(2)} cm³
                  </td>
                  <td className="py-2 tabular-nums text-ink-700">
                    {region.percent_removed == null
                      ? "—"
                      : `${region.percent_removed.toFixed(1)}%`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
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

export function ResectionPanel({ resection }: ResectionPanelProps) {
  return (
    <section aria-label="Extent of resection" className="space-y-4">
      <h2 className="font-display text-xl text-ink-950">Extent of resection</h2>

      {resection.surgery_count === 0 ? (
        <div className="rounded-lg border border-slate-200 bg-white p-8 text-center">
          <Scissors className="mx-auto h-7 w-7 text-ink-500/50" aria-hidden />
          <p className="mx-auto mt-3 max-w-lg text-sm text-ink-500" data-testid="resection-note">
            {resection.note}
          </p>
        </div>
      ) : (
        <>
          <ul className="space-y-3">
            {resection.assessments.map((assessment) => (
              <AssessmentCard key={assessment.surgery_event_id} assessment={assessment} />
            ))}
          </ul>
          <p className="text-xs leading-relaxed text-ink-500" data-testid="resection-note">
            {resection.note}
          </p>
        </>
      )}
    </section>
  );
}
