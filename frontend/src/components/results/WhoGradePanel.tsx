import { AlertTriangle, Activity, Info, MinusCircle, ShieldAlert } from "lucide-react";

import type {
  WhoGradeInfo,
  WhoGradeMalignancy,
  WhoGradeProvenance,
  WhoGradeStatus,
} from "../../types/api";

const DEFAULT_DISCLAIMER =
  "Research decision-support output — not a clinical diagnosis. This is a " +
  "model-predicted WHO CNS grade group from a single-centre research model " +
  "that has not been clinically validated, and it must be reviewed by a " +
  "qualified medical professional.";

const NOT_AVAILABLE_MESSAGE =
  "No WHO CNS grade model is registered on this server, so no grade was predicted.";

/**
 * Why the panel says this even on a successful grade: the tumour-type panel
 * above reports "WHO grade — Not implemented", which is true of THAT model
 * (its training dataset carries no grade labels). Without this line the two
 * statements read as a contradiction.
 */
const SEPARATE_MODEL_NOTE =
  "Predicted by a separate model from the tumour-type classifier above, which " +
  "has no grade labels in its training data. This grade is not derived from " +
  "the tumour type, the tumour volume, or the segmentation labels.";

/**
 * Accept a malignancy block only in the exact shape the backend promises.
 *
 * The defensiveness is the point. This block says "malignant" on a patient's
 * result, so anything the server did not clearly state is dropped rather than
 * guessed at: a `call` that is not literally `"malignant"`, an `is_prediction`
 * that is not literally `false`, or a `status` outside the two known values
 * all collapse to `null`, and the panel then renders nothing instead of a
 * half-understood statement.
 */
function normalizeMalignancy(
  raw?: WhoGradeMalignancy | null,
): WhoGradeMalignancy | null {
  const known = ["derived", "not_derivable", "withheld"];
  if (!raw || !known.includes(raw.status)) {
    return null;
  }
  // A derived block that lost its call, or that arrives claiming to be a
  // prediction, is not the thing this component knows how to render.
  if (raw.status === "derived" && (raw.call !== "malignant" || raw.is_prediction !== false)) {
    return null;
  }
  return {
    status: raw.status,
    call: raw.status === "derived" ? "malignant" : null,
    is_prediction: false,
    derived_from: raw.derived_from ?? null,
    contradicted_by: raw.contradicted_by ?? null,
    basis: raw.basis ?? null,
    derivation: raw.derivation ?? null,
    reason: raw.reason ?? null,
    limitations: Array.isArray(raw.limitations) ? raw.limitations : [],
  };
}

export function normalizeWhoGrade(raw?: WhoGradeInfo | null): WhoGradeInfo {
  const empty: WhoGradeInfo = {
    status: "not_available",
    classification: null,
    grade_group: null,
    description: null,
    probability_grade_4: null,
    probability_grade_2_3: null,
    threshold: null,
    malignancy: null,
    reliability: null,
    cohort_premise: null,
    provenance: null,
    per_slice: null,
    message: NOT_AVAILABLE_MESSAGE,
    disclaimer: DEFAULT_DISCLAIMER,
    limitations: [],
    warnings: [],
  };
  if (!raw) return empty;

  const validStatuses: WhoGradeStatus[] = [
    "completed",
    "not_available",
    "failed",
    "not_applicable",
  ];
  const status = validStatuses.includes(raw.status) ? raw.status : "not_available";

  // A grade renders only when the backend said "completed" AND actually sent
  // a group and a probability. Anything short of that is an unavailable
  // state, never a partially rendered prediction.
  const hasGrade =
    status === "completed" &&
    (raw.grade_group === "4" || raw.grade_group === "2-3") &&
    typeof raw.probability_grade_4 === "number" &&
    Number.isFinite(raw.probability_grade_4);

  if (!hasGrade) {
    return {
      ...empty,
      status: status === "completed" ? "failed" : status,
      message:
        raw.message ??
        (status === "completed"
          ? "The WHO-grade record for this result is incomplete."
          : empty.message),
      malignancy: normalizeMalignancy(raw.malignancy),
      reliability: raw.reliability ?? null,
    cohort_premise: raw.cohort_premise ?? null,
      disclaimer: raw.disclaimer || DEFAULT_DISCLAIMER,
      limitations: Array.isArray(raw.limitations) ? raw.limitations : [],
      warnings: Array.isArray(raw.warnings) ? raw.warnings : [],
    };
  }

  const probability4 = raw.probability_grade_4 as number;
  return {
    status: "completed",
    classification: raw.classification ?? null,
    grade_group: raw.grade_group,
    description: raw.description ?? null,
    probability_grade_4: probability4,
    probability_grade_2_3:
      typeof raw.probability_grade_2_3 === "number" &&
      Number.isFinite(raw.probability_grade_2_3)
        ? raw.probability_grade_2_3
        : 1 - probability4,
    threshold: typeof raw.threshold === "number" ? raw.threshold : null,
    malignancy: normalizeMalignancy(raw.malignancy),
    reliability: raw.reliability ?? null,
    cohort_premise: raw.cohort_premise ?? null,
    provenance: raw.provenance ?? null,
    per_slice: raw.per_slice ?? null,
    message: raw.message ?? null,
    disclaimer: raw.disclaimer || DEFAULT_DISCLAIMER,
    limitations: Array.isArray(raw.limitations) ? raw.limitations : [],
    warnings: Array.isArray(raw.warnings) ? raw.warnings : [],
  };
}

/**
 * The WHO CNS grade-group block.
 *
 * Five rules this component enforces, because they are medical-safety and
 * research-integrity rules rather than styling choices:
 *
 * 1. A grade renders ONLY when `status === "completed"` and the backend sent
 *    both a group and a probability. There is no placeholder, no "—%", and
 *    no default grade; every other state renders an explanation instead.
 * 2. The outcome is a GROUP. "Grade 2–3" is rendered as one answer and is
 *    never split into "Grade 2" and "Grade 3": the model was trained on the
 *    two as a single class and cannot tell them apart.
 * 3. The number is labelled "Model probability", never "confidence",
 *    "accuracy", or "chance the patient has cancer". It is uncalibrated
 *    (Brier 0.0783, ECE 0.0621) and the panel says so.
 * 4. The model's limitations — in particular 0.474 specificity on the
 *    grade 2–3 group — render alongside every successful grade, not only
 *    the ones a reader might doubt.
 * 5. No accuracy badge. The held-out test figures are dataset-level and are
 *    labelled as describing the 98-patient cohort, not this study.
 */
export function WhoGradePanel({
  whoGrade,
  variant = "card",
}: {
  whoGrade?: WhoGradeInfo | null;
  variant?: "card" | "report";
}) {
  const normalized = normalizeWhoGrade(whoGrade);
  const { status } = normalized;
  const isReport = variant === "report";

  return (
    <section
      aria-label="WHO CNS grade"
      data-testid="who-grade-panel"
      data-who-grade-status={status}
      data-who-grade-group={normalized.grade_group ?? ""}
      className={
        isReport
          ? "mb-10 space-y-4"
          : "space-y-5 rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
      }
    >
      <div className={isReport ? "border-b border-slate-100 pb-2" : ""}>
        <h2
          className={
            isReport
              ? "flex items-center gap-2 text-lg font-semibold text-ink-900"
              : "flex items-center gap-2 font-display text-2xl text-ink-950"
          }
        >
          <Activity className="h-5 w-5 text-accent-700" aria-hidden />
          WHO CNS grade
        </h2>
        <p className="mt-1 text-sm leading-relaxed text-ink-500">
          Model-predicted WHO CNS 2021 grade group. The model is binary: it
          separates grade 4 from grade 2–3 taken together, and does not
          distinguish grade 2 from grade 3.
        </p>
        {/*
          Stated unconditionally, and that is the point. This used to be a
          caution rendered only when the tumour-type classifier predicted a
          non-glioma — which made the limit of the in-domain model contingent
          on the out-of-domain one, and left it unsaid in exactly the case it
          matters most: a genuine non-glioma the classifier failed to flag.
          A cohort limit is a property of the model, so it is printed whenever
          the model is.
        */}
        <p
          className="mt-2 text-sm leading-relaxed text-ink-500"
          data-testid="who-grade-cohort-scope"
        >
          The grade model was developed and evaluated on{" "}
          <span className="font-medium text-ink-700">adult diffuse glioma only</span>, and it
          has no tumour-type gate — it grades whatever was segmented. A grade
          here means where this study falls <em>if</em> it is an adult diffuse
          glioma. It is not a finding that the tumour is one, and WHO CNS 2021
          grade 4 does not apply to every tumour type: meningioma, for
          instance, is graded 1–3.
        </p>
      </div>

      {status === "completed" ? (
        <CompletedGrade grade={normalized} />
      ) : (
        <UnavailableState grade={normalized} />
      )}

      <p className="rounded-lg border border-slate-200 bg-paper-50 p-4 text-sm leading-relaxed text-ink-700">
        {normalized.disclaimer}
      </p>
    </section>
  );
}

function CompletedGrade({ grade }: { grade: WhoGradeInfo }) {
  const provenance = grade.provenance;
  const probability4 = grade.probability_grade_4 ?? 0;
  const probability23 = grade.probability_grade_2_3 ?? 1 - probability4;
  const isGrade4 = grade.grade_group === "4";
  const label = grade.classification ?? (isGrade4 ? "Grade 4" : "Grade 2–3");
  // The cohort message is carried in `warnings` too, so an API client that
  // reads only that field still receives it. On screen it already has its own
  // block above the grade, so it is dropped here rather than printed twice.
  const premiseMessage = grade.cohort_premise?.message ?? null;
  const warnings = (Array.isArray(grade.warnings) ? grade.warnings : []).filter(
    (warning) => warning !== premiseMessage,
  );
  const limitations = Array.isArray(grade.limitations) ? grade.limitations : [];
  const isUnresolved = grade.reliability?.status === "unresolved";
  // A band with no evaluation patients is raised above the grade on its own
  // trigger: a unanimous ensemble at p = 0.55 is "decisive" and still a
  // probability this model was never evaluated at.
  const calibrationBin = grade.reliability?.calibration_bin ?? null;
  const unverifiedBin = calibrationBin?.support === "none" ? calibrationBin : null;

  return (
    <div className="space-y-5">
      {grade.cohort_premise?.status === "contradicted" && (
        <CohortCaution premise={grade.cohort_premise} />
      )}

      {isUnresolved && <UnresolvedCall reliability={grade.reliability!} />}

      {unverifiedBin && <UnverifiedBand bin={unverifiedBin} />}

      <div className="grid gap-4 sm:grid-cols-2">
        <div
          className={
            isUnresolved
              ? "rounded-lg border border-slate-300 bg-slate-50 p-5"
              : "rounded-lg border border-accent-700/30 bg-accent-700/5 p-5"
          }
        >
          <p className="text-sm font-medium text-ink-500">
            Model-predicted grade group
          </p>
          <p
            className={
              isUnresolved
                ? "mt-1 font-display text-3xl text-ink-700"
                : "mt-1 font-display text-3xl text-ink-950"
            }
            data-testid="who-grade-label"
          >
            {label}
            {isUnresolved && (
              <span
                className="ml-2 align-middle rounded border border-amber-500/50 bg-caution-50 px-2 py-0.5 font-sans text-xs font-semibold uppercase tracking-wide text-caution-800"
                data-testid="who-grade-unresolved-chip"
              >
                Unresolved
              </span>
            )}
          </p>
          {grade.description && (
            <p className="mt-2 text-sm leading-relaxed text-ink-700">
              {grade.description}
            </p>
          )}
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <p className="text-sm font-medium text-ink-500">Model probability</p>
          <p className="mt-1 flex items-baseline gap-1">
            <span
              className="font-display text-3xl tabular-nums text-ink-950"
              data-testid="who-grade-probability"
            >
              {(probability4 * 100).toFixed(1)}
            </span>
            <span className="font-medium text-ink-500">% grade 4</span>
          </p>
          <p className="mt-2 text-xs leading-relaxed text-ink-500">
            Mean of the three models&apos; probabilities, each averaged over{" "}
            {provenance?.valid_slices ?? "the"} analysed
            {provenance?.valid_slices === 1 ? " slice" : " slices"}. Uncalibrated:
            this is the model&apos;s output, not a clinically calibrated
            probability for this patient.
          </p>
        </div>
      </div>

      <div className="space-y-3">
        <h3 className="text-sm font-medium text-ink-500">Grade-group probabilities</h3>
        <ul className="space-y-2" data-testid="who-grade-probabilities">
          {[
            { key: "4", label: "WHO CNS Grade 4", value: probability4 },
            { key: "2-3", label: "WHO CNS Grade 2–3", value: probability23 },
          ].map((entry) => {
            const percent = Math.max(0, Math.min(1, entry.value)) * 100;
            const isPredicted = entry.key === grade.grade_group;
            return (
              <li key={entry.key} className="space-y-1">
                <div className="flex items-baseline justify-between gap-4 text-sm">
                  <span className={isPredicted ? "font-semibold text-ink-900" : "text-ink-700"}>
                    {entry.label}
                  </span>
                  <span className="tabular-nums text-ink-700">{percent.toFixed(1)}%</span>
                </div>
                <div
                  className="h-1.5 overflow-hidden rounded-full bg-slate-200"
                  role="progressbar"
                  aria-valuenow={Math.round(percent)}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-label={`${entry.label} probability`}
                >
                  <div
                    className={`h-full rounded-full ${isPredicted ? "bg-accent-700" : "bg-slate-400"}`}
                    style={{ width: `${percent}%` }}
                  />
                </div>
              </li>
            );
          })}
        </ul>
        {grade.threshold != null && (
          <p className="text-xs leading-relaxed text-ink-500">
            Decision threshold {grade.threshold}, fixed before the model was
            evaluated and never tuned.
          </p>
        )}
      </div>

      {grade.reliability && <GradeReliability reliability={grade.reliability} />}

      {provenance?.grade_2_3_separation && (
        <SeparationFinding separation={provenance.grade_2_3_separation} />
      )}

      {(grade.malignancy?.status === "derived" ||
        grade.malignancy?.status === "withheld") && (
        <MalignancyBlock malignancy={grade.malignancy} />
      )}

      <p className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs leading-relaxed text-ink-600">
        {SEPARATE_MODEL_NOTE}
      </p>

      {provenance && <WhoGradeProvenanceList provenance={provenance} />}

      {limitations.length > 0 && <Limitations limitations={limitations} />}

      {warnings.length > 0 && (
        <div className="flex items-start gap-3 rounded-lg border border-amber-400/40 bg-caution-50 p-4">
          <Info className="mt-0.5 h-4 w-4 flex-shrink-0 text-amber-700" aria-hidden />
          <ul className="space-y-1.5 text-sm leading-relaxed text-caution-800">
            {warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

/**
 * The grade is from outside the cohort the model was built on.
 *
 * The grade model has no tumour-type gate — it grades whatever it is given.
 * Its cohort is adult diffuse glioma, so when the tumour-type classifier says
 * meningioma or pituitary, the grade on screen is a number produced outside
 * the population the model was developed and evaluated on.
 *
 * This renders ABOVE the grade rather than in the limitations list, because a
 * reader who takes only the headline is exactly the reader who needs it. It
 * does not alter the grade, the group or the probability: the model's output
 * is shown unchanged, and this says how to read it.
 */
/**
 * Shown when the ensemble members disagree about the side of the threshold.
 *
 * This is the defect that prompted it: `BraTS-SSA-00040` returned mean 0.5176
 * from seeds 0.4106 / 0.7762 / 0.3660 — TWO of the three models predict grade
 * 2-3 — and the panel printed "WHO CNS Grade 4" in the same 3xl type it uses
 * for p = 0.9989. The mean is the locked, pre-registered output and is not
 * second-guessed here; what changes is that the reader can see the call rests
 * on one threshold crossing.
 */
function UnresolvedCall({
  reliability,
}: {
  reliability: NonNullable<WhoGradeInfo["reliability"]>;
}) {
  const seeds = reliability.seed_agreement?.per_seed ?? [];
  const threshold = reliability.threshold ?? 0.5;
  return (
    <div
      className="flex items-start gap-3 rounded-lg border border-amber-400/40 bg-caution-50 p-4"
      data-testid="who-grade-unresolved"
    >
      <AlertTriangle className="mt-0.5 h-4 w-4 flex-shrink-0 text-amber-700" aria-hidden />
      <div className="space-y-2">
        <p className="text-sm font-semibold text-caution-800">
          The ensemble is split on this study
        </p>
        <p className="text-sm leading-relaxed text-caution-800">{reliability.message}</p>
        {seeds.length > 0 && (
          <ul className="flex flex-wrap gap-x-4 gap-y-1 text-sm text-caution-800">
            {seeds.map((entry, index) => (
              <li key={entry.seed ?? index} className="tabular-nums">
                <span className="text-ink-500">seed {entry.seed ?? index + 1}:</span>{" "}
                <span
                  className={
                    entry.probability_grade_4 >= threshold ? "font-semibold" : ""
                  }
                >
                  {(entry.probability_grade_4 * 100).toFixed(1)}%
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

/**
 * What a probability of this size has been worth historically, and what this
 * model does across a whole cohort.
 *
 * Both are DATASET-level and neither is a statement about this study. They are
 * here because the 0.5 threshold renders p = 0.52 and p = 0.99 as the same
 * string, and because a reader has no way to know that grade 4 is this
 * model's majority answer.
 */
function GradeReliability({
  reliability,
}: {
  reliability: NonNullable<WhoGradeInfo["reliability"]>;
}) {
  const bin = reliability.calibration_bin;
  const op = reliability.operating_point;
  if (!bin && !op) return null;
  return (
    <div
      className="space-y-3 rounded-lg border border-slate-200 bg-paper-50 p-4"
      data-testid="who-grade-reliability"
    >
      <h3 className="text-sm font-medium text-ink-700">
        How far this probability goes
      </h3>

      {bin && (
        <CalibrationSupport bin={bin} total={reliability.calibration_patients} />
      )}

      {op?.summary && (
        <p className="text-sm leading-relaxed text-ink-700" data-testid="who-grade-operating-point">
          {op.summary}
        </p>
      )}

      {reliability.calibration_source && (
        <p className="text-xs leading-relaxed text-ink-500">
          {reliability.calibration_source}
        </p>
      )}

      {/*
        §7.1, in the same view as the readout and not in a footer. The copy is
        the server's (`inference/grade/reliability.py`), rendered rather than
        restated here for the same reason `CORRECTION_NOTE` is: two copies of
        a medical caution drift, and the drift is invisible.
      */}
      {reliability.calibration_note && (
        <p
          className="border-t border-slate-200 pt-3 text-xs leading-relaxed text-ink-600"
          data-testid="who-grade-calibration-note"
        >
          {reliability.calibration_note}
        </p>
      )}
    </div>
  );
}

/**
 * How much evaluation data stands behind a probability of this size.
 *
 * The bar is the point. A probability of 0.52 and one of 0.99 render as the
 * same string at a 0.5 threshold, and the thing that separates them is not
 * the number — it is that the model was evaluated on 49 patients in one band
 * and on none at all in the other. The bar makes an empty band visibly empty.
 *
 * The sentence underneath is the server's, never composed here: an empty bin
 * phrased client-side is an empty bin at risk of being phrased as "0%".
 */
function CalibrationSupport({
  bin,
  total,
}: {
  bin: NonNullable<NonNullable<WhoGradeInfo["reliability"]>["calibration_bin"]>;
  total?: number | null;
}) {
  const lower = Math.round(bin.lower * 100);
  const upper = Math.round(bin.upper * 100);
  const width = Math.max(0, Math.min(1, bin.support_bar ?? 0)) * 100;
  const cohort = typeof total === "number" && total > 0 ? total : null;
  const empty = bin.support === "none";
  // The fill carries the tier, so a band of six patients does not look like a
  // band of forty-nine at a glance. An empty band has no fill at all: there is
  // nothing to draw.
  const fill = bin.support === "measured" ? "bg-accent-700" : "bg-amber-500";

  return (
    <div
      className="space-y-2"
      data-testid="who-grade-calibration-support"
      data-support={bin.support}
      data-support-bar={bin.support_bar}
    >
      <div className="flex items-baseline justify-between gap-4 text-sm">
        <span className="text-ink-700">
          Evaluation support, {lower}–{upper}% band
        </span>
        <span className="tabular-nums text-ink-700" data-testid="who-grade-support-count">
          {bin.n}
          {cohort ? ` of ${cohort}` : ""} patient{bin.n === 1 ? "" : "s"}
        </span>
      </div>
      {/*
        A graphic, not a progressbar: it reports how much evidence exists, not
        how far something has got, and the two probability bars above are the
        panel's only progressbars — a test enumerates them to prove the grade
        is reported as one group. The count and the sentence beside it carry
        the same information in text, so nothing here is bar-only.
      */}
      <div
        className="h-1.5 overflow-hidden rounded-full bg-slate-200"
        role="img"
        aria-label={
          `Evaluation support: ${bin.n}` +
          (cohort ? ` of ${cohort}` : "") +
          ` patients in the ${lower} to ${upper} percent probability band`
        }
      >
        <div
          className={`h-full rounded-full ${empty ? "" : fill}`}
          style={{ width: `${width}%` }}
        />
      </div>
      <p
        className={
          empty
            ? "text-sm font-medium leading-relaxed text-caution-800"
            : "text-sm leading-relaxed text-ink-700"
        }
        data-testid="who-grade-support-statement"
      >
        {bin.support_statement}
      </p>
    </div>
  );
}

/**
 * Shown above the grade when no evaluation patient ever received a
 * probability like this one.
 *
 * It renders on its own trigger, independent of seed agreement, and that is
 * the case it exists for: an ensemble can be unanimous at p = 0.55 and the
 * panel would then have called it decisive, in a band the model was never
 * evaluated in. §7.1's closing sentence is exactly this — such a case is not
 * a borderline case, it is a case this model was not evaluated on — and a
 * reader who takes only the headline is the reader who needs it.
 *
 * Thin bands are not raised here on purpose. Every band below 0.8 is thin, so
 * a caution for all of them would fire on most studies and stop being read;
 * they are stated plainly in the readout instead.
 */
function UnverifiedBand({
  bin,
}: {
  bin: NonNullable<NonNullable<WhoGradeInfo["reliability"]>["calibration_bin"]>;
}) {
  return (
    <div
      className="flex items-start gap-3 rounded-lg border border-amber-400/40 bg-caution-50 p-4"
      data-testid="who-grade-unverified-band"
    >
      <ShieldAlert className="mt-0.5 h-4 w-4 flex-shrink-0 text-amber-700" aria-hidden />
      <div className="space-y-1">
        <p className="text-sm font-semibold text-caution-800">
          This model was never evaluated at this probability
        </p>
        <p className="text-sm leading-relaxed text-caution-800">
          {bin.support_statement}
        </p>
      </div>
    </div>
  );
}

function CohortCaution({
  premise,
}: {
  premise: NonNullable<WhoGradeInfo["cohort_premise"]>;
}) {
  return (
    <div
      className="flex items-start gap-3 rounded-lg border border-amber-400/40 bg-caution-50 p-4"
      data-testid="who-grade-cohort-caution"
      data-premise-status={premise.status}
      data-premise-type={premise.tumour_type ?? ""}
    >
      <AlertTriangle
        className="mt-0.5 h-4 w-4 flex-shrink-0 text-amber-700"
        aria-hidden
      />
      <div className="space-y-1">
        <p className="text-sm font-semibold text-caution-800">
          Outside this model&apos;s cohort
        </p>
        <p className="text-sm leading-relaxed text-caution-800">{premise.message}</p>
      </div>
    </div>
  );
}

/**
 * Why grade 2 and grade 3 are reported as one group.
 *
 * The panel used to assert this ("the model was trained on the two as a single
 * class"). That was true and unevidenced, and it invited the obvious question:
 * is the grouping a limit of the model, or only of the small test split it was
 * scored on? Phase 25 answered it out-of-fold on 80 lower-grade development
 * patients — ten times the test split's 19 — and the answer is that the model
 * cannot make the distinction at all.
 *
 * Three rules here:
 *
 * 1. **The number and its interval render together.** An AUC of 0.489 means
 *    nothing without [0.363, 0.629] beside it; it is the interval containing
 *    0.5 that makes this a null result rather than a weak one.
 * 2. **It is labelled exploratory**, because it is — the measurement never
 *    touched the frozen test split and was never eligible to be a released
 *    claim.
 * 3. **It is framed as a model limitation**, not as a feature. This block
 *    exists to tell a reader what the grade group does NOT contain.
 */
function SeparationFinding({
  separation,
}: {
  separation: NonNullable<WhoGradeProvenance["grade_2_3_separation"]>;
}) {
  const auc = separation.auc_2_vs_3;
  const interval = separation.ci_95;
  const ciLow = interval?.[0];
  const ciHigh = interval?.[1];
  const hasMeasurement =
    typeof auc === "number" &&
    Number.isFinite(auc) &&
    typeof ciLow === "number" &&
    typeof ciHigh === "number";

  return (
    <div
      className="space-y-2 rounded-lg border border-slate-200 bg-paper-50 p-4"
      data-testid="who-grade-separation"
      data-separation-verdict={separation.verdict ?? ""}
    >
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="text-sm font-medium text-ink-500">
          Why grade 2 and grade 3 are one group
        </h3>
        <span className="rounded border border-slate-300 bg-white px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-ink-600">
          Exploratory
        </span>
      </div>

      {separation.summary && (
        <p className="text-sm leading-relaxed text-ink-700">{separation.summary}</p>
      )}

      {hasMeasurement && (
        <dl
          className="grid gap-x-6 gap-y-1 text-sm sm:grid-cols-2"
          data-testid="who-grade-separation-measurement"
        >
          <div className="flex justify-between gap-4 sm:block">
            <dt className="text-ink-500">Grade 2 vs grade 3, ROC-AUC</dt>
            <dd className="tabular-nums text-ink-900">
              {auc.toFixed(3)}{" "}
              <span className="text-ink-500">
                (95% CI {ciLow.toFixed(3)}–{ciHigh.toFixed(3)})
              </span>
            </dd>
          </div>
          <div className="flex justify-between gap-4 sm:block">
            <dt className="text-ink-500">Measured on</dt>
            <dd className="tabular-nums text-ink-900">
              {separation.n_patients ?? "—"} lower-grade patients
              {typeof separation.n_grade_2 === "number" &&
              typeof separation.n_grade_3 === "number"
                ? ` (${separation.n_grade_2} grade 2, ${separation.n_grade_3} grade 3)`
                : ""}
            </dd>
          </div>
        </dl>
      )}

      {/*
        Read from the verdict rather than hardcoded. The current measurement is
        a null result, but a component that states "the interval contains
        chance" unconditionally would keep saying so after a future run that
        found something — the one way this block could become a lie.
      */}
      <p className="text-xs leading-relaxed text-ink-500">
        {hasMeasurement && "0.5 is chance. "}
        {separation.verdict === "no_separation"
          ? "The interval contains it, so the distinction is not recoverable from this input."
          : "This finding is exploratory and does not change what the model reports: the grade group remains binary."}
        {separation.evaluation ? ` ${separation.evaluation}.` : ""}
      </p>
    </div>
  );
}

/**
 * Benign / malignant, rendered as a derivation rather than a result.
 *
 * Four rules, all of them integrity rules rather than styling:
 *
 * 1. **No number.** There is no percentage, bar, or confidence anywhere in
 *    this block, because the statement is a definition applied to the grade
 *    group and not a model output. The API carries no number to render even
 *    if someone wanted one.
 * 2. **"Derived" is in the heading badge**, not in a tooltip. A reader who
 *    looks only at the large text should still see that this was not
 *    predicted.
 * 3. **The premise is shown, not hidden.** The statement holds only if the
 *    tumour is a diffuse glioma, which this system cannot establish, so that
 *    condition renders in the block itself rather than in a limitations list
 *    further down the page.
 * 4. **It sits below the grade**, visually quieter than it, because it is a
 *    consequence of the grade and carries no information the grade did not
 *    already carry.
 */
function MalignancyBlock({ malignancy }: { malignancy: WhoGradeMalignancy }) {
  const premise = malignancy.limitations[0] ?? null;

  // Withheld is not a quieter "malignant" and not a finding of benignity: it
  // is the absence of a claim, because the tumour-type prediction contradicts
  // the premise the WHO definition rests on. It renders as its own state with
  // no call, so there is no word on screen a reader could mistake for a result.
  if (malignancy.status === "withheld") {
    return (
      <div
        className="space-y-2 rounded-lg border border-slate-200 bg-paper-50 p-4"
        data-testid="who-grade-malignancy"
        data-malignancy-call=""
        data-malignancy-status="withheld"
        data-malignancy-is-prediction="false"
      >
        <div className="flex flex-wrap items-center gap-2">
          <h3 className="text-sm font-medium text-ink-500">Benign / malignant</h3>
          <span className="rounded border border-slate-300 bg-white px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-ink-600">
            Not stated
          </span>
        </div>
        <p className="flex items-start gap-2 text-sm leading-relaxed text-ink-700">
          <ShieldAlert
            className="mt-0.5 h-4 w-4 flex-shrink-0 text-ink-400"
            aria-hidden
          />
          <span>{malignancy.reason}</span>
        </p>
      </div>
    );
  }

  return (
    <div
      className="space-y-2 rounded-lg border border-slate-200 bg-paper-50 p-4"
      data-testid="who-grade-malignancy"
      data-malignancy-call={malignancy.call ?? ""}
      data-malignancy-is-prediction="false"
    >
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="text-sm font-medium text-ink-500">Benign / malignant</h3>
        <span className="rounded border border-slate-300 bg-white px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-ink-600">
          Derived, not predicted
        </span>
      </div>

      <p className="font-display text-xl text-ink-950" data-testid="who-grade-malignancy-call">
        Malignant
      </p>

      {malignancy.derivation && (
        <p className="text-sm leading-relaxed text-ink-700">{malignancy.derivation}</p>
      )}

      {premise && (
        <p className="flex items-start gap-2 text-xs leading-relaxed text-ink-600">
          <ShieldAlert className="mt-0.5 h-3.5 w-3.5 flex-shrink-0 text-ink-400" aria-hidden />
          <span>{premise}</span>
        </p>
      )}

      {malignancy.basis && (
        <p className="text-xs leading-relaxed text-ink-500">Basis: {malignancy.basis}</p>
      )}
    </div>
  );
}

function Limitations({ limitations }: { limitations: string[] }) {
  return (
    <div
      className="space-y-2 rounded-lg border border-amber-400/40 bg-caution-50 p-4"
      data-testid="who-grade-limitations"
    >
      <h3 className="flex items-center gap-2 text-sm font-semibold text-caution-800">
        <AlertTriangle className="h-4 w-4 flex-shrink-0 text-amber-700" aria-hidden />
        Known limitations of this model
      </h3>
      <ul className="list-disc space-y-1.5 pl-5 text-sm leading-relaxed text-caution-800">
        {limitations.map((limitation) => (
          <li key={limitation}>{limitation}</li>
        ))}
      </ul>
    </div>
  );
}

function WhoGradeProvenanceList({
  provenance,
}: {
  provenance: NonNullable<WhoGradeInfo["provenance"]>;
}) {
  const metrics = provenance.held_out_test_metrics ?? null;
  const balancedAccuracy =
    metrics && typeof metrics.balanced_accuracy === "number"
      ? metrics.balanced_accuracy
      : null;
  const specificity =
    metrics && typeof metrics.specificity_grade_2_3 === "number"
      ? metrics.specificity_grade_2_3
      : null;

  return (
    <dl className="grid gap-x-6 gap-y-2 border-t border-slate-100 pt-4 text-sm sm:grid-cols-2">
      <Row label="Grade model version" value={provenance.model_version} />
      <Row
        label="Model"
        value={
          provenance.ensemble_size
            ? `${provenance.ensemble_size}-model ResNet-18 ensemble`
            : null
        }
      />
      <Row
        label="ROI context"
        value={
          provenance.roi_context_factor
            ? `${provenance.roi_context_factor}× tumour bounding box`
            : null
        }
      />
      <Row
        label="ROI size"
        value={provenance.roi_size ? `${provenance.roi_size} × ${provenance.roi_size}` : null}
      />
      <Row label="Slices analysed" value={provenance.valid_slices?.toString()} />
      <Row
        label="Input channels"
        value={provenance.input_channels?.join(", ").toUpperCase()}
      />
      <Row label="Tumour mask from" value={provenance.mask_source} />
      <Row label="Training dataset" value={provenance.dataset_version} />
      {balancedAccuracy != null && (
        <div className="flex justify-between gap-4 sm:col-span-2">
          <dt className="text-ink-500">Held-out test balanced accuracy</dt>
          <dd className="text-right font-medium text-ink-700">
            {balancedAccuracy.toFixed(3)}
            <span className="ml-2 font-normal text-ink-500">
              (dataset-level, not this study)
            </span>
          </dd>
        </div>
      )}
      {specificity != null && (
        <div className="flex justify-between gap-4 sm:col-span-2">
          <dt className="text-ink-500">
            Held-out test specificity on grade 2–3
          </dt>
          <dd className="text-right font-medium text-ink-700">
            {specificity.toFixed(3)}
            <span className="ml-2 font-normal text-ink-500">
              (dataset-level, not this study)
            </span>
          </dd>
        </div>
      )}
    </dl>
  );
}

function Row({ label, value }: { label: string; value: string | null | undefined }) {
  if (!value) return null;
  return (
    <div className="flex justify-between gap-4">
      <dt className="flex-shrink-0 text-ink-500">{label}</dt>
      <dd className="truncate text-right font-medium text-ink-700" title={value}>
        {value}
      </dd>
    </div>
  );
}

/**
 * Every non-completed state. Deliberately one component: whatever the reason,
 * the visual answer is the same — there is no grade here.
 */
function UnavailableState({ grade }: { grade: WhoGradeInfo }) {
  const { status, message } = grade;

  interface PresentationConfig {
    icon: typeof MinusCircle;
    heading: string;
    tone: string;
    iconTone: string;
    fallback: string;
    role: "status" | "alert";
  }

  const defaultPresentation: PresentationConfig = {
    icon: MinusCircle,
    heading: "WHO grade not available",
    tone: "border-slate-200 bg-slate-50 text-ink-700",
    iconTone: "text-ink-500",
    fallback: NOT_AVAILABLE_MESSAGE,
    role: "status",
  };

  const presentationMap: Record<WhoGradeStatus, PresentationConfig> = {
    not_available: defaultPresentation,
    not_applicable: {
      icon: MinusCircle,
      heading: "No tumour region to grade",
      tone: "border-slate-200 bg-slate-50 text-ink-700",
      iconTone: "text-ink-500",
      fallback:
        "The segmentation for this study holds no tumour region large enough for the grade model's slice-selection rule, so no grade was produced.",
      role: "status",
    },
    failed: {
      icon: AlertTriangle,
      heading: "WHO grade unavailable",
      tone: "border-amber-400/40 bg-caution-50 text-caution-800",
      iconTone: "text-amber-700",
      fallback:
        "The WHO CNS grade could not be computed for this study. The segmentation, tumour-type classification and measurements are unaffected.",
      role: "alert",
    },
    completed: {
      icon: ShieldAlert,
      heading: "WHO grade could not be read",
      tone: "border-red-300 bg-red-50 text-red-800",
      iconTone: "text-red-600",
      fallback: "The WHO-grade record for this result is incomplete.",
      role: "alert",
    },
  };

  const presentation: PresentationConfig = presentationMap[status] ?? defaultPresentation;
  const Icon = presentation.icon;
  return (
    <div
      className={`flex items-start gap-3 rounded-lg border p-4 ${presentation.tone}`}
      role={presentation.role}
      data-testid="who-grade-unavailable"
    >
      <Icon className={`mt-0.5 h-5 w-5 flex-shrink-0 ${presentation.iconTone}`} aria-hidden />
      <div className="space-y-1">
        <h3 className="text-sm font-semibold">{presentation.heading}</h3>
        <p className="text-sm leading-relaxed">{message || presentation.fallback}</p>
        <p className="text-sm leading-relaxed">
          Segmentation, tumour-type classification, measurements and the 3D
          visualisation are unaffected.
        </p>
      </div>
    </div>
  );
}
