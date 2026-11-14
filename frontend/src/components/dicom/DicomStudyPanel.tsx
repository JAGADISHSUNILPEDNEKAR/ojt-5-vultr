import { DISPLAY_CALIBRATION_NOTE } from "../../lib/dicomCopy";
import type { DicomStudyView } from "../../lib/api";

const STAGE_LABELS: Record<string, string> = {
  instance_validation: "Instance validation",
  series_integrity: "Series integrity",
  modality_identification: "Modality assignment",
  volume_assembly: "Volume assembly",
  orientation_lps: "Orientation (LPS)",
  resample_1mm: "1 mm resampling",
  common_grid: "Common grid",
  sri24_registration: "SRI24 registration",
  skull_stripping: "Skull stripping",
  contract_validation: "Training contract",
  input_similarity: "Input similarity",
};

const STATUS_LABELS: Record<string, string> = {
  queued: "Retrieved",
  preprocessing: "Running",
  awaiting_review: "Waiting for modality assignment",
  refused: "Refused",
  failed: "Failed",
  completed: "Preprocessing recorded",
};

function outcome(status: string): "recorded" | "blocked" | "pending" {
  if (status === "passed") return "recorded";
  if (status === "running" || status === "queued") return "pending";
  return "blocked";
}

export function DicomStudyPanel({ study }: { study: DicomStudyView }) {
  const similarity = study.similarity?.status ?? "not_run";
  const eligible = study.inference_eligible === true;
  return (
    <section className="space-y-6" data-testid="dicom-study-panel">
      <header className="space-y-2">
        <p className="text-xs font-semibold uppercase tracking-[0.14em] text-accent-700">
          Research prototype
        </p>
        <h2 className="font-display text-2xl text-ink-950" data-testid="dicom-study-status">
          {STATUS_LABELS[study.status] ?? study.status}
        </h2>
        <p data-testid="dicom-eligibility" data-eligible={eligible ? "yes" : "no"}>
          {eligible ? "Eligible for inference" : "Not eligible for inference"}
        </p>
        {study.error_code ? (
          <p className="text-sm text-ink-800">
            Reason: <span className="font-mono">{study.error_code}</span>
          </p>
        ) : null}
        {study.error_detail ? <p className="text-sm text-ink-700">{study.error_detail}</p> : null}
      </header>

      <p className="text-sm leading-relaxed text-ink-800" data-testid="dicom-disclaimer">
        {study.disclaimer}
      </p>
      <p className="text-xs leading-relaxed text-ink-600" data-testid="display-calibration-note">
        {study.display_calibration_note || DISPLAY_CALIBRATION_NOTE}
      </p>

      <div>
        <h3 className="text-sm font-semibold text-ink-950">Stages</h3>
        <ul className="mt-2 divide-y divide-ink-900/10 rounded-lg border border-ink-900/10">
          {study.stages.map((stage) => (
            <li
              key={stage.name}
              className="flex items-baseline justify-between gap-4 px-3 py-2 text-sm"
              data-testid={`stage-${stage.name}`}
              data-outcome={outcome(stage.status)}
              data-stage-status={stage.status}
            >
              <span>{STAGE_LABELS[stage.name] ?? stage.name}</span>
              <span className="font-mono text-xs text-ink-700">{stage.status}</span>
            </li>
          ))}
        </ul>
      </div>

      <div>
        <h3 className="text-sm font-semibold text-ink-950">Input similarity</h3>
        <p
          className="mt-1 font-mono text-sm text-ink-800"
          data-testid="dicom-similarity"
          data-outcome={outcome(similarity)}
          data-stage-status={similarity}
        >
          {similarity}
          {study.similarity?.treated_as_pass ? " treated as pass" : ""}
        </p>
      </div>

      {study.series.length > 0 ? (
        <div>
          <h3 className="text-sm font-semibold text-ink-950">Series</h3>
          <ul className="mt-2 space-y-3">
            {study.series.map((series) => (
              <li key={series.series_instance_uid} className="rounded-lg border border-ink-900/10 p-3 text-sm">
                <p className="font-medium text-ink-950">
                  {series.series_description || "Undescribed series"}
                </p>
                <p className="text-ink-700">
                  Decision {series.decision}
                  {series.suggested_modality ? ` · suggested ${series.suggested_modality}` : ""}
                  {series.assigned_modality ? ` · assigned ${series.assigned_modality}` : ""}
                  {series.excluded_reason ? ` · excluded (${series.excluded_reason})` : ""}
                </p>
                <p className="text-xs text-ink-600">
                  TE {series.echo_time ?? "absent"} · TR {series.repetition_time ?? "absent"} · TI{" "}
                  {series.inversion_time ?? "absent"}
                  {series.contrast_agent ? ` · contrast ${series.contrast_agent}` : ""}
                </p>
                {series.evidence.length > 0 ? (
                  <p className="text-xs text-ink-600">{series.evidence.join("; ")}</p>
                ) : null}
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </section>
  );
}
