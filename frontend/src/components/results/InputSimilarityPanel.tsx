/**
 * Input similarity: does this study look like the data the model was evaluated on?
 *
 * This sits ABOVE the predictions on purpose. It qualifies every one of them,
 * so a reader has to pass it before reaching a grade or a tumour type rather
 * than finding it as a footnote afterwards.
 *
 * What the panel may and may not say:
 *
 *  - `below_reference` is a caution, not a verdict. It reports that the study's
 *    intensity distribution is narrower than every reference study, and that
 *    this is the direction the model's measured degradation domain sits in.
 *  - `within_reference` is explicitly NOT a clean bill of health. The reference
 *    set is small and the check compares distribution shape only.
 *  - `not_available` means no comparison was made. It is never rendered as a
 *    pass, and never styled as reassurance.
 *
 * The numbers and the wording both come from the backend, which owns the
 * reference range and its limits (docs/input_domain_check.md). This component
 * chooses presentation only — it never computes a status or softens a detail.
 */

import { AlertTriangle, CircleHelp, Info } from "lucide-react";

import type {
  InputSimilarityInfo,
  InputSimilarityStatus,
  SlotPlausibilityInfo,
  SlotPlausibilityStatus,
} from "../../types/api";

interface InputSimilarityPanelProps {
  similarity: InputSimilarityInfo | null | undefined;
  variant?: "results" | "report";
}

const MODALITY_LABEL: Record<string, string> = {
  t1: "T1",
  t1ce: "T1ce",
  t2: "T2",
  flair: "FLAIR",
};

interface Presentation {
  heading: string;
  container: string;
  iconColor: string;
  icon: typeof AlertTriangle;
  tone: string;
  role: "alert" | "status";
}

const PRESENTATION: Record<InputSimilarityStatus, Presentation> = {
  below_reference: {
    heading: "This study is less similar to the model's reference data",
    container: "border-amber-400/40 bg-caution-50",
    iconColor: "text-amber-700",
    icon: AlertTriangle,
    tone: "text-caution-800",
    role: "alert",
  },
  above_reference: {
    heading: "This study sits outside the reference range",
    container: "border-slate-300 bg-slate-50",
    iconColor: "text-ink-500",
    icon: CircleHelp,
    tone: "text-ink-700",
    role: "status",
  },
  within_reference: {
    heading: "This study is within the model's reference range",
    container: "border-slate-200 bg-white",
    iconColor: "text-ink-500",
    icon: Info,
    tone: "text-ink-700",
    role: "status",
  },
  not_available: {
    heading: "Input similarity was not assessed",
    container: "border-slate-200 bg-white",
    iconColor: "text-ink-500",
    icon: CircleHelp,
    tone: "text-ink-700",
    role: "status",
  },
};

export function InputSimilarityPanel({
  similarity,
  variant = "results",
}: InputSimilarityPanelProps) {
  // An absent block is the same statement as an explicit `not_available`: no
  // comparison was made. It must not read as a pass.
  const status: InputSimilarityStatus = similarity?.status ?? "not_available";
  const presentation = PRESENTATION[status] ?? PRESENTATION.not_available;
  const Icon = presentation.icon;

  const detail =
    similarity?.detail ??
    "No input-similarity comparison is recorded for this result, so nothing is " +
      "claimed about how well this study matches the data the model was evaluated on.";

  const measured = similarity?.mean_bulk_fraction;
  const range = similarity?.reference_range;
  const comparison = similarity?.comparison_range;

  return (
    <section
      aria-label="Input similarity"
      data-testid="input-similarity-panel"
      data-similarity-status={status}
      role={presentation.role}
      className={`space-y-3 rounded-lg border p-4 ${presentation.container} ${
        variant === "report" ? "print:border-slate-300" : ""
      }`}
    >
      <div className="flex items-start gap-3">
        <Icon className={`mt-0.5 h-5 w-5 flex-shrink-0 ${presentation.iconColor}`} aria-hidden />
        <div className="space-y-1">
          <h3 className={`text-sm font-semibold ${presentation.tone}`}>
            {presentation.heading}
          </h3>
          <p className={`text-sm leading-relaxed ${presentation.tone}`}>{detail}</p>
        </div>
      </div>

      {measured != null && (
        <dl className="grid gap-x-6 gap-y-2 border-t border-black/5 pt-3 text-xs sm:grid-cols-3">
          <div className="space-y-0.5">
            <dt className="text-ink-500">This study</dt>
            <dd className="font-mono tabular-nums text-ink-900" data-testid="similarity-measured">
              {measured.toFixed(3)}
            </dd>
          </div>
          {range && range.length === 2 && (
            <div className="space-y-0.5">
              <dt className="text-ink-500">
                Reference range
                {similarity?.reference_n != null ? ` (n=${similarity.reference_n})` : ""}
              </dt>
              <dd className="font-mono tabular-nums text-ink-900" data-testid="similarity-reference">
                {range[0]!.toFixed(3)}–{range[1]!.toFixed(3)}
              </dd>
            </div>
          )}
          {comparison && comparison.length === 2 && (
            <div className="space-y-0.5">
              <dt className="text-ink-500">
                {similarity?.comparison_domain ?? "Comparison"} (degradation domain)
              </dt>
              <dd
                className="font-mono tabular-nums text-ink-900"
                data-testid="similarity-comparison"
              >
                {comparison[0]!.toFixed(3)}–{comparison[1]!.toFixed(3)}
              </dd>
            </div>
          )}
        </dl>
      )}

      {similarity && Object.keys(similarity.per_modality_bulk_fraction ?? {}).length > 0 && (
        <details className="text-xs text-ink-600">
          <summary className="cursor-pointer font-medium">
            Per-sequence values and what this measures
          </summary>
          <div className="mt-2 space-y-2">
            <ul className="flex flex-wrap gap-x-4 gap-y-1 font-mono tabular-nums">
              {Object.entries(similarity.per_modality_bulk_fraction).map(([modality, value]) => (
                <li key={modality}>
                  <span className="font-sans text-ink-500">
                    {MODALITY_LABEL[modality] ?? modality}
                  </span>{" "}
                  {value.toFixed(3)}
                </li>
              ))}
            </ul>
            <p className="leading-relaxed">
              The statistic is the share of each sequence&apos;s brain intensity
              spread that sits in its middle half —{" "}
              <span className="font-mono">IQR / (p95 − p5)</span>. It is unchanged
              by any rescaling of intensity, so a scanner&apos;s gain cannot move
              it, and it falls when tissue contrast falls. It compares
              distribution shape only: it does not inspect anatomy, it is not a
              measure of image quality, and it cannot tell you whether the
              segmentation is right.
            </p>
          </div>
        </details>
      )}
    </section>
  );
}

/**
 * Slot plausibility: are these four volumes in the slots the reader declared?
 *
 * The failure this exists for is the application's most severe silent one — a
 * reader puts T1ce in the T2 slot, the segmentation comes back confident and
 * completely invalid, and nothing anywhere says so. It sits above the
 * predictions with the similarity panel, because it qualifies all of them.
 *
 * Three presentation rules, each one a correctness rule rather than a style
 * choice:
 *
 *  1. `implausible` asks a question, it does not announce a finding. The
 *     wording is the server's (`validation/input_domain.py`), rendered rather
 *     than restated, and it says plainly that nothing was changed and nothing
 *     was reassigned.
 *  2. `plausible` is NOT styled as reassurance and never renders alone. The
 *     blind spot ships with it: a T1/T1ce swap was caught in 1 of 15 studies,
 *     so a passing result is the absence of a contradiction and no more.
 *  3. `not_available` is rendered as its own state. A check that could not run
 *     must be distinguishable from one that ran and found nothing.
 *
 * It never offers a corrected assignment. Slot identity is the reader's
 * declaration and stays so — this component has no field to display one.
 */
export function SlotPlausibilityPanel({
  slots,
  variant = "results",
}: {
  slots: SlotPlausibilityInfo | null | undefined;
  variant?: "results" | "report";
}) {
  // An absent block is the same statement as an explicit `not_available`.
  const status: SlotPlausibilityStatus = slots?.status ?? "not_available";
  const implausible = status === "implausible";

  const failed = (slots?.relations ?? []).filter((relation) =>
    (slots?.failed_relations ?? []).includes(relation.id),
  );

  const detail =
    slots?.detail ??
    "No slot-plausibility check is recorded for this result, so nothing is " +
      "claimed about whether the four volumes are in the slots they were " +
      "declared in.";

  const heading = implausible
    ? "Are these volumes in the slots you declared?"
    : status === "plausible"
      ? "No slot contradiction found"
      : "The slot assignment was not checked";

  return (
    <section
      aria-label="Modality slot plausibility"
      data-testid="slot-plausibility-panel"
      data-slot-status={status}
      role={implausible ? "alert" : "status"}
      className={`space-y-3 rounded-lg border p-4 ${
        implausible
          ? "border-amber-400/40 bg-caution-50"
          : "border-slate-200 bg-white"
      } ${variant === "report" ? "print:border-slate-300" : ""}`}
    >
      <div className="flex items-start gap-3">
        {implausible ? (
          <AlertTriangle
            className="mt-0.5 h-5 w-5 flex-shrink-0 text-amber-700"
            aria-hidden
          />
        ) : (
          <CircleHelp className="mt-0.5 h-5 w-5 flex-shrink-0 text-ink-500" aria-hidden />
        )}
        <div className="space-y-1">
          <h3
            className={`text-sm font-semibold ${
              implausible ? "text-caution-800" : "text-ink-700"
            }`}
          >
            {heading}
          </h3>
          {/*
            The server's wording for the warning itself, rendered verbatim so
            the client and the backend cannot drift on a medical caution.
          */}
          {implausible && slots?.note && (
            <p
              className="text-sm leading-relaxed text-caution-800"
              data-testid="slot-plausibility-note"
            >
              {slots.note}
            </p>
          )}
          <p
            className={`text-sm leading-relaxed ${
              implausible ? "text-caution-800" : "text-ink-700"
            }`}
            data-testid="slot-plausibility-detail"
          >
            {detail}
          </p>
        </div>
      </div>

      {failed.length > 0 && (
        <ul
          className="space-y-1.5 border-t border-black/5 pt-3 text-xs leading-relaxed text-caution-800"
          data-testid="slot-plausibility-failed"
        >
          {failed.map((relation) => (
            <li key={relation.id}>
              <span className="font-medium">Expected:</span> {relation.asserts}
            </li>
          ))}
        </ul>
      )}

      {/*
        Shipped with a passing result as much as a failing one. "Plausible"
        that did not say what it cannot see would be the reassurance this
        check must never give.
      */}
      {(slots?.blind_spot || slots?.evidence) && (
        <details className="text-xs text-ink-600">
          <summary className="cursor-pointer font-medium">
            What this check can and cannot see
          </summary>
          <div className="mt-2 space-y-2">
            {slots?.blind_spot && (
              <p className="leading-relaxed" data-testid="slot-plausibility-blind-spot">
                {slots.blind_spot}
              </p>
            )}
            {slots?.swap_detection && slots.swap_detection.length > 0 && (
              <ul
                className="flex flex-wrap gap-x-4 gap-y-1 font-mono tabular-nums"
                data-testid="slot-plausibility-detection"
              >
                {slots.swap_detection.map((entry) => (
                  <li key={entry.swap.join("-")}>
                    <span className="font-sans text-ink-500">
                      {entry.swap
                        .map((modality) => MODALITY_LABEL[modality] ?? modality)
                        .join(" / ")}
                    </span>{" "}
                    {entry.caught}/{entry.of}
                  </li>
                ))}
              </ul>
            )}
            {slots?.evidence && <p className="leading-relaxed">{slots.evidence}</p>}
          </div>
        </details>
      )}
    </section>
  );
}
