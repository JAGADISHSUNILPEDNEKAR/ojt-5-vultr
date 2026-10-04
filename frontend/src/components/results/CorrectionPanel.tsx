/**
 * A reader's correction to this result's segmentation.
 *
 * The panel exists so a corrected mask can never be read as model output. Two
 * things it must always make visible:
 *
 *  - **The model's own mask is still there, unchanged.** A correction sits beside
 *    it, and both volumes are shown so the reader sees exactly what the edit
 *    changed rather than only its result.
 *  - **The grade and tumour type were not recomputed.** They came from the
 *    model's mask. Re-running them on a corrected mask would be a different
 *    inference that has not been performed, and a reader looking at a corrected
 *    result would otherwise assume the predictions had followed.
 *
 * The wording comes from the backend, which owns the claim.
 */

import { AlertTriangle, Download, Loader2, PenLine, Trash2, Upload } from "lucide-react";
import { useRef, useState } from "react";

import { deleteCorrection, downloadCorrectedSegmentation, uploadCorrection } from "../../lib/api";
import { ApiError, type CorrectionInfo, type Measurements } from "../../types/api";

interface CorrectionPanelProps {
  resultId: string;
  correction: CorrectionInfo | null | undefined;
  /** The model's own measurements, for the side-by-side comparison. */
  modelMeasurements: Measurements | null;
  onChanged: () => void;
}

function wholeTumour(measurements: Measurements | null | undefined): number | null {
  const composite = measurements?.composites?.find((c) => c.key === "WT");
  return composite ? composite.volume_cm3 : (measurements?.foreground_volume_cm3 ?? null);
}

function formatTimestamp(iso: string): string {
  const parsed = new Date(iso);
  return Number.isNaN(parsed.getTime()) ? iso : parsed.toLocaleString();
}

export function CorrectionPanel({
  resultId,
  correction,
  modelMeasurements,
  onChanged,
}: CorrectionPanelProps) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState<"upload" | "delete" | "download" | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function handleUpload(file: File) {
    setBusy("upload");
    setError(null);
    try {
      await uploadCorrection(resultId, file, note.trim() || undefined);
      setNote("");
      onChanged();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The correction could not be stored.");
    } finally {
      setBusy(null);
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  async function handleDelete() {
    setBusy("delete");
    setError(null);
    try {
      await deleteCorrection(resultId);
      onChanged();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The correction could not be removed.");
    } finally {
      setBusy(null);
    }
  }

  const modelVolume = wholeTumour(modelMeasurements);
  const correctedVolume = wholeTumour(correction?.measurements);

  return (
    <section
      aria-label="Segmentation correction"
      data-testid="correction-panel"
      data-corrected={correction ? "true" : "false"}
      className={`space-y-4 rounded-lg border p-5 ${
        correction ? "border-violet-500/40 bg-violet-50/40" : "border-slate-200 bg-white"
      }`}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-ink-900">
            <PenLine className="h-4 w-4 text-violet-700" aria-hidden />
            {correction ? "Corrected by a reader" : "Reader correction"}
          </h3>
          {correction && (
            <p className="text-xs text-ink-500">
              {formatTimestamp(correction.corrected_at)}
              {correction.note ? ` · ${correction.note}` : ""}
            </p>
          )}
        </div>
        {correction && (
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={busy !== null}
              onClick={() => {
                setBusy("download");
                void downloadCorrectedSegmentation(resultId)
                  .catch((err) =>
                    setError(
                      err instanceof ApiError ? err.message : "The download could not start.",
                    ),
                  )
                  .finally(() => setBusy(null));
              }}
              className="inline-flex items-center gap-1.5 rounded border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-ink-700 transition-colors hover:bg-slate-50 disabled:opacity-60"
            >
              <Download className="h-3.5 w-3.5" aria-hidden />
              Download
            </button>
            <button
              type="button"
              disabled={busy !== null}
              onClick={() => void handleDelete()}
              className="inline-flex items-center gap-1.5 rounded border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-red-700 transition-colors hover:bg-red-50 disabled:opacity-60"
            >
              {busy === "delete" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
              ) : (
                <Trash2 className="h-3.5 w-3.5" aria-hidden />
              )}
              Remove
            </button>
          </div>
        )}
      </div>

      {correction ? (
        <>
          <dl className="grid gap-x-6 gap-y-3 text-sm sm:grid-cols-4">
            <div>
              <dt className="text-xs text-ink-500">Model volume (WT)</dt>
              <dd className="mt-0.5 tabular-nums text-ink-700" data-testid="model-volume">
                {modelVolume == null ? "—" : `${modelVolume.toFixed(2)} cm³`}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-ink-500">Corrected volume (WT)</dt>
              <dd className="mt-0.5 font-medium tabular-nums text-ink-900" data-testid="corrected-volume">
                {correctedVolume == null ? "—" : `${correctedVolume.toFixed(2)} cm³`}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-ink-500">Voxels added / removed</dt>
              <dd className="mt-0.5 tabular-nums text-ink-700" data-testid="voxel-diff">
                +{correction.voxels_added.toLocaleString()} / −
                {correction.voxels_removed.toLocaleString()}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-ink-500">Relabelled</dt>
              <dd className="mt-0.5 tabular-nums text-ink-700">
                {correction.voxels_relabelled.toLocaleString()}
              </dd>
            </div>
          </dl>

          <p
            className="flex items-start gap-2 rounded border border-violet-500/30 bg-white/70 p-3 text-xs leading-relaxed text-ink-700"
            data-testid="correction-detail"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 flex-shrink-0 text-violet-700" aria-hidden />
            <span>{correction.detail}</span>
          </p>
        </>
      ) : (
        <div className="space-y-3">
          <p className="text-xs leading-relaxed text-ink-500">
            Upload a corrected segmentation to record a reader&apos;s own contour.
            It must be on the same grid as the model&apos;s mask — same shape and
            affine — because this application resamples nothing. The model&apos;s
            output is kept unchanged beside it, and the WHO grade and tumour type
            are not recomputed from a corrected mask.
          </p>
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              value={note}
              maxLength={256}
              onChange={(event) => setNote(event.target.value)}
              placeholder="What was corrected (optional)"
              aria-label="Correction note"
              className="min-w-56 flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 placeholder:text-ink-500/60 focus:border-accent-700 focus:outline-none"
            />
            <input
              ref={fileRef}
              type="file"
              accept=".nii,.nii.gz,application/gzip"
              aria-label="Corrected segmentation file"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) void handleUpload(file);
              }}
              className="hidden"
              id="correction-file"
            />
            <label
              htmlFor="correction-file"
              className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-semibold text-ink-700 transition-colors hover:bg-slate-50"
            >
              {busy === "upload" ? (
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
              ) : (
                <Upload className="h-4 w-4" aria-hidden />
              )}
              Upload correction
            </label>
          </div>
        </div>
      )}

      {error && (
        <p role="alert" className="text-xs font-medium text-red-700">
          {error}
        </p>
      )}
    </section>
  );
}
