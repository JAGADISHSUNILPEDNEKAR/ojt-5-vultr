/**
 * Upload and pane selection for one optional reference volume.
 *
 * The type is chosen by the reader. Nothing here reads voxel values to decide
 * whether a file is ADC, rCBV, or an MRS map, and nothing starts inference.
 * The §7.11 disclaimer is rendered beside the pane, not restated in this form.
 */

import { useState, type FormEvent } from "react";

import { ApiError, type ReferenceType, type ReferenceVolumeView } from "../../types/api";
import {
  GRID_SEQUENCES,
  MODALITY_LABEL,
  WINDOW_PRESETS,
  type Modality,
  type SequenceWindow,
} from "../../types/viewer";
import { deleteReferenceVolume, uploadReferenceVolume } from "../../lib/api";
import { REFERENCE_TYPE_LABEL, REFERENCE_TYPES } from "../../lib/referenceSequence";

interface ReferenceSequencePanelProps {
  caseId: string;
  view: ReferenceVolumeView | null;
  error: string | null;
  replacedModality: Modality | null;
  /** Window of the stored reference volume, when one is on screen. */
  displayWindow: SequenceWindow | null;
  windowing: boolean;
  onUploaded: (view: ReferenceVolumeView) => void;
  onRemoved: () => void;
  onError: (message: string | null) => void;
  onShow: (modality: Modality) => void;
  onReturn: () => void;
  onWindowChange: (change: Partial<SequenceWindow>) => void;
}

export function ReferenceSequencePanel({
  caseId,
  view,
  error,
  replacedModality,
  displayWindow,
  windowing,
  onUploaded,
  onRemoved,
  onError,
  onShow,
  onReturn,
  onWindowChange,
}: ReferenceSequencePanelProps) {
  const [referenceType, setReferenceType] = useState<ReferenceType | "">("");
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const volume = view?.volume ?? null;

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    if (!file || referenceType === "") {
      onError("Choose a reference type and a NIfTI file.");
      return;
    }
    setBusy(true);
    onError(null);
    try {
      const next = await uploadReferenceVolume(caseId, file, referenceType);
      setFile(null);
      setReferenceType("");
      onUploaded(next);
    } catch (err) {
      onError(
        err instanceof ApiError
          ? err.message
          : "The reference volume could not be uploaded.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function onDelete() {
    setBusy(true);
    onError(null);
    try {
      await deleteReferenceVolume(caseId);
      onRemoved();
    } catch (err) {
      onError(
        err instanceof ApiError
          ? err.message
          : "The reference volume could not be removed.",
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <section
      className="space-y-3 rounded-lg border border-amber-300 bg-amber-50/60 p-4"
      data-testid="reference-sequence-panel"
      aria-label="Reference sequence"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-amber-900">
          Reference sequence
        </h2>
        <p className="text-xs text-amber-900/80">
          Optional. Not one of T1, T1ce, T2, or FLAIR.
        </p>
      </div>

      {error && (
        <p className="text-sm text-red-700" role="alert" data-testid="reference-error">
          {error}
        </p>
      )}

      {view === null && !error && (
        <p className="text-xs text-ink-500">Loading reference sequence…</p>
      )}

      {volume && (
        <div className="space-y-2 text-sm text-ink-800" data-testid="reference-record">
          <p>
            <span className="font-medium">{volume.reference_label}</span>
            <span className="text-ink-500"> · {volume.original_filename}</span>
          </p>
          <p data-testid="reference-geometry" data-compatible={String(volume.geometry_compatible)}>
            {volume.geometry_detail}
          </p>
          <div className="flex flex-wrap gap-1.5">
            {GRID_SEQUENCES.map((modality) => (
              <button
                key={modality}
                type="button"
                className="rounded border border-amber-400 bg-white px-2 py-1 text-xs font-medium text-amber-950 hover:bg-amber-100"
                aria-pressed={replacedModality === modality}
                onClick={() => onShow(modality)}
              >
                {`Show in place of ${MODALITY_LABEL[modality]}`}
              </button>
            ))}
            {replacedModality && (
              <button
                type="button"
                className="rounded border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-ink-700 hover:bg-slate-50"
                onClick={onReturn}
              >
                Return to four sequences
              </button>
            )}
            <button
              type="button"
              className="rounded border border-red-200 bg-white px-2 py-1 text-xs font-medium text-red-700 hover:bg-red-50"
              disabled={busy}
              onClick={() => void onDelete()}
            >
              Remove reference volume
            </button>
          </div>
          {windowing && displayWindow && (
            <div className="flex flex-wrap items-center gap-1.5" data-testid="reference-window-presets">
              <span className="text-xs text-ink-500">This map only</span>
              {WINDOW_PRESETS.map((preset) => {
                const selected =
                  displayWindow.pLow === preset.pLow && displayWindow.pHigh === preset.pHigh;
                return (
                  <button
                    key={`${preset.pLow}-${preset.pHigh}`}
                    type="button"
                    aria-pressed={selected}
                    data-testid={`reference-preset-${preset.pLow}-${preset.pHigh}`}
                    className={
                      selected
                        ? "rounded bg-amber-800 px-2 py-1 text-xs font-medium text-white"
                        : "rounded border border-amber-400 bg-white px-2 py-1 text-xs font-medium text-amber-950"
                    }
                    onClick={() =>
                      onWindowChange({
                        pLow: preset.pLow,
                        pHigh: preset.pHigh,
                        brightness: 0,
                        contrast: 1,
                      })
                    }
                  >
                    {`This map, ${preset.pLow}–${preset.pHigh}%`}
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}

      <form className="flex flex-wrap items-end gap-2" onSubmit={(event) => void onSubmit(event)}>
        <label className="flex flex-col gap-1 text-xs font-medium text-ink-600">
          Reference type
          <select
            className="rounded border border-slate-300 bg-white px-2 py-1 text-sm text-ink-900"
            value={referenceType}
            data-testid="reference-type"
            onChange={(event) => setReferenceType(event.target.value as ReferenceType | "")}
          >
            <option value="">Select type</option>
            {REFERENCE_TYPES.map((type) => (
              <option key={type} value={type}>
                {REFERENCE_TYPE_LABEL[type]}
              </option>
            ))}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs font-medium text-ink-600">
          Reference file
          <input
            type="file"
            accept=".nii,.nii.gz,application/gzip"
            data-testid="reference-file"
            className="text-sm"
            onChange={(event) => setFile(event.target.files?.[0] ?? null)}
          />
        </label>
        <button
          type="submit"
          disabled={busy}
          className="rounded bg-amber-800 px-3 py-1.5 text-xs font-medium text-white disabled:opacity-60"
        >
          {volume ? "Replace reference volume" : "Upload reference volume"}
        </button>
      </form>
    </section>
  );
}
