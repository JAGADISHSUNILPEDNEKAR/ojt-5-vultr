import { AlertTriangle, Brain, Info, MinusCircle, ShieldAlert } from "lucide-react";

import type { ClassificationInfo } from "../../types/api";

/**
 * The "AI analysis" block: tumour type, confidence, and the tasks this
 * feature deliberately does not implement.
 *
 * Three rules this component enforces, because they are medical-safety rules
 * rather than styling choices:
 *
 * 1. A prediction renders ONLY when `status === "completed"` AND a prediction
 *    object is present. There is no placeholder, no "—%", and no default
 *    label; every other state renders an explicit explanation instead.
 * 2. WHO grade and benign/malignant are rendered as "Not implemented" with
 *    the backend's own reason, never as an empty field. An empty field reads
 *    as "unknown grade"; the truth is "this dataset has no grade labels".
 * 3. Confidence is always shown next to the full probability distribution and
 *    labelled "model confidence", never as certainty, and the wording never
 *    says diagnosis, stage, or cancer.
 */
export function ClassificationPanel({
  classification,
  variant = "card",
}: {
  classification: ClassificationInfo;
  variant?: "card" | "report";
}) {
  const { status, prediction } = classification;
  const isReport = variant === "report";

  return (
    <section
      aria-label="AI analysis"
      data-testid="classification-panel"
      data-classification-status={status}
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
          <Brain className="h-5 w-5 text-accent-700" aria-hidden />
          AI analysis — tumour type
        </h2>
      </div>

      {status === "completed" && prediction ? (
        <CompletedPrediction classification={classification} />
      ) : (
        <UnavailableState classification={classification} />
      )}

      <UnsupportedTasks classification={classification} />

      <p className="rounded-lg border border-slate-200 bg-paper-50 p-4 text-sm leading-relaxed text-ink-700">
        {classification.disclaimer}
      </p>
    </section>
  );
}

function CompletedPrediction({ classification }: { classification: ClassificationInfo }) {
  const prediction = classification.prediction!;
  const provenance = classification.provenance;
  const confidencePercent = Math.round(prediction.confidence * 1000) / 10;

  return (
    <div className="space-y-5">
      <div className="grid gap-4 sm:grid-cols-2">
        <div className="rounded-lg border border-accent-700/30 bg-accent-700/5 p-5">
          <p className="text-sm font-medium text-ink-500">Model prediction</p>
          <p
            className="mt-1 font-display text-3xl text-ink-950"
            data-testid="classification-label"
          >
            {prediction.label}
          </p>
          <p className="mt-2 text-sm leading-relaxed text-ink-700">{prediction.description}</p>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <p className="text-sm font-medium text-ink-500">Model confidence</p>
          <p className="mt-1 flex items-baseline gap-1">
            <span
              className="font-display text-3xl tabular-nums text-ink-950"
              data-testid="classification-confidence"
            >
              {confidencePercent.toFixed(1)}
            </span>
            <span className="font-medium text-ink-500">%</span>
          </p>
          <p className="mt-2 text-xs leading-relaxed text-ink-500">
            Mean probability across {provenance?.slices_used ?? "the"} analysed
            {provenance?.slices_used === 1 ? " slice" : " slices"}. This is the model&apos;s
            confidence, not a probability that the finding is correct.
          </p>
        </div>
      </div>

      <div className="space-y-3">
        <h3 className="text-sm font-medium text-ink-500">All class probabilities</h3>
        <ul className="space-y-2" data-testid="classification-probabilities">
          {prediction.probabilities.map((entry) => {
            const percent = entry.probability * 100;
            const isPredicted = entry.class_key === prediction.class_key;
            return (
              <li key={entry.class_key} className="space-y-1">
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
      </div>

      {provenance && <ClassificationProvenanceList provenance={provenance} />}

      {classification.warnings.length > 0 && (
        <div className="flex items-start gap-3 rounded-lg border border-amber-400/40 bg-caution-50 p-4">
          <Info className="mt-0.5 h-4 w-4 flex-shrink-0 text-amber-700" aria-hidden />
          <ul className="space-y-1.5 text-sm leading-relaxed text-caution-800">
            {classification.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

function ClassificationProvenanceList({
  provenance,
}: {
  provenance: NonNullable<ClassificationInfo["provenance"]>;
}) {
  const testF1 = provenance.held_out_test_macro_f1;
  return (
    <dl className="grid gap-x-6 gap-y-2 border-t border-slate-100 pt-4 text-sm sm:grid-cols-2">
      <Row label="Classifier version" value={provenance.model_version} />
      <Row label="Checkpoint ID" value={provenance.checkpoint_id} />
      <Row label="Modality read" value={provenance.source_modality?.toUpperCase()} />
      <Row label="Slices analysed" value={provenance.slices_used?.toString()} />
      <Row label="Tumour ROI from" value={provenance.roi_source} />
      <Row label="Training dataset" value={provenance.dataset_version} />
      {testF1 != null && (
        <div className="flex justify-between gap-4 sm:col-span-2">
          <dt className="text-ink-500">Checkpoint held-out test macro F1</dt>
          <dd className="text-right font-medium text-ink-700">
            {testF1.toFixed(3)}
            <span className="ml-2 font-normal text-ink-500">
              (dataset-level, not this case)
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
 * the visual answer is the same — there is no prediction here.
 */
function UnavailableState({ classification }: { classification: ClassificationInfo }) {
  const { status, message } = classification;

  const presentation = {
    not_available: {
      icon: MinusCircle,
      heading: "Classification not available",
      tone: "border-slate-200 bg-slate-50 text-ink-700",
      iconTone: "text-ink-500",
      fallback:
        "No tumour-type classifier is registered on this server, so no classification was produced.",
      role: "status" as const,
    },
    not_applicable: {
      icon: MinusCircle,
      heading: "No tumour region to classify",
      tone: "border-slate-200 bg-slate-50 text-ink-700",
      iconTone: "text-ink-500",
      fallback:
        "The segmentation for this case contains no tumour region, so there is nothing to classify.",
      role: "status" as const,
    },
    failed: {
      icon: AlertTriangle,
      heading: "Classification unavailable",
      tone: "border-amber-400/40 bg-caution-50 text-caution-800",
      iconTone: "text-amber-700",
      fallback:
        "Tumour-type classification could not be completed for this case. The segmentation, measurements and visualisation are unaffected.",
      role: "alert" as const,
    },
    completed: {
      icon: ShieldAlert,
      heading: "Classification could not be read",
      tone: "border-red-300 bg-red-50 text-red-800",
      iconTone: "text-red-600",
      fallback: "The classification record for this result is incomplete.",
      role: "alert" as const,
    },
  }[status];

  const Icon = presentation.icon;
  return (
    <div
      className={`flex items-start gap-3 rounded-lg border p-4 ${presentation.tone}`}
      role={presentation.role}
      data-testid="classification-unavailable"
    >
      <Icon className={`mt-0.5 h-5 w-5 flex-shrink-0 ${presentation.iconTone}`} aria-hidden />
      <div className="space-y-1">
        <h3 className="text-sm font-semibold">{presentation.heading}</h3>
        <p className="text-sm leading-relaxed">{message || presentation.fallback}</p>
        <p className="text-sm leading-relaxed">
          Segmentation, tumour measurements and the 3D visualisation are unaffected.
        </p>
      </div>
    </div>
  );
}

/**
 * Tasks the selected training dataset cannot support. Rendered on EVERY
 * result, including successful ones, so that a missing grade is never read as
 * an unknown grade.
 */
function UnsupportedTasks({ classification }: { classification: ClassificationInfo }) {
  const tasks = [
    { key: "who_grade", title: "WHO grade", task: classification.who_grade },
    { key: "benign_malignant", title: "Benign / malignant", task: classification.benign_malignant },
  ];
  return (
    <div className="space-y-2 border-t border-slate-100 pt-4" data-testid="classification-unsupported">
      {tasks.map(({ key, title, task }) => (
        <div key={key} className="flex flex-wrap items-baseline gap-x-3 gap-y-1 text-sm">
          <span className="font-medium text-ink-700">{title}</span>
          <span className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 text-xs font-semibold uppercase tracking-wider text-ink-500">
            Not implemented
          </span>
          <p className="w-full text-xs leading-relaxed text-ink-500">{task.reason}</p>
        </div>
      ))}
    </div>
  );
}
