/**
 * Controls for editing a correction copy on the current slice.
 *
 * The disclaimer is the §7.8 sentence. It sits in this panel, which is where
 * editing is entered and where the tools are used.
 */

import { Eraser, Loader2, Paintbrush, Redo2, Undo2 } from "lucide-react";
import { useState } from "react";

import {
  CONTOUR_EDITING_DISCLAIMER,
  HISTORY_TRUNCATED_MESSAGE,
  type BrushUnit,
  type MaskTool,
} from "../../lib/maskEdit";
import type { ContourMode } from "../../hooks/useContourEditing";
import { BRATS_LABELS, REGION_CONFIG } from "../../types/viewer";

const PAINT_LABELS = [BRATS_LABELS.ED, BRATS_LABELS.ET, BRATS_LABELS.NCR] as const;

interface ContourEditorProps {
  mode: ContourMode;
  canEdit: boolean;
  unavailableReason: string | null;
  correctionLoading: boolean;
  hasSaved: boolean;
  startedFromSaved: boolean;
  tool: MaskTool;
  label: number;
  radius: number;
  unit: BrushUnit;
  dirty: boolean;
  saving: boolean;
  saveError: string | null;
  loadError: string | null;
  savedDetail: string | null;
  baseSha: string | null;
  gradeRecomputed: boolean | null;
  canUndo: boolean;
  canRedo: boolean;
  historyTruncated: boolean;
  canCopyPrevious: boolean;
  canCopyNext: boolean;
  onEnter: () => void;
  onExit: () => void;
  onShowModel: () => void;
  onShowSaved: () => void;
  onTool: (tool: MaskTool) => void;
  onLabel: (label: number) => void;
  onRadius: (radius: number) => void;
  onUndo: () => void;
  onRedo: () => void;
  onSave: (note: string) => void;
  onCopyPrevious: () => void;
  onCopyNext: () => void;
  onResetToModel: () => void;
}

function statusLine(mode: ContourMode, startedFromSaved: boolean): string {
  if (mode === "editing") {
    return startedFromSaved
      ? "Editing a working copy of the saved correction. The model segmentation is not being modified."
      : "Editing a working copy of the model segmentation. The model segmentation is not being modified.";
  }
  if (mode === "saved") {
    return "Showing the saved correction. The model segmentation is unchanged and is not on screen.";
  }
  return "Showing the model segmentation.";
}

export function ContourEditor({
  mode,
  canEdit,
  unavailableReason,
  correctionLoading,
  hasSaved,
  startedFromSaved,
  tool,
  label,
  radius,
  unit,
  dirty,
  saving,
  saveError,
  loadError,
  savedDetail,
  baseSha,
  gradeRecomputed,
  canUndo,
  canRedo,
  historyTruncated,
  canCopyPrevious,
  canCopyNext,
  onEnter,
  onExit,
  onShowModel,
  onShowSaved,
  onTool,
  onLabel,
  onRadius,
  onUndo,
  onRedo,
  onSave,
  onCopyPrevious,
  onCopyNext,
  onResetToModel,
}: ContourEditorProps) {
  const editing = mode === "editing";
  const unitLabel = unit === "mm" ? "mm" : "voxels";
  const [note, setNote] = useState("");

  function requestExit() {
    if (dirty && !window.confirm(
      "Discard unsaved contour edits? The working copy will be dropped. The model segmentation stays as it was, and a saved correction stays as it was last stored.",
    )) {
      return;
    }
    onExit();
  }

  function requestReset() {
    if (!window.confirm(
      "Replace the working copy with the model mask? Undo history will be cleared. A saved correction is not deleted until you save.",
    )) {
      return;
    }
    onResetToModel();
  }

  return (
    <section
      aria-label="Contour editing"
      data-testid="contour-editor"
      data-mode={mode}
      data-dirty={dirty ? "true" : "false"}
      className="space-y-3 rounded-lg border border-slate-200 bg-white p-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-ink-500">
            Contour editing
          </h2>
          <p className="text-sm text-ink-800" data-testid="contour-status">
            {statusLine(mode, startedFromSaved)}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {mode !== "editing" && hasSaved && (
            <>
              <button
                type="button"
                onClick={onShowModel}
                aria-pressed={mode === "model"}
                className="rounded border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-ink-700 hover:bg-slate-50"
              >
                Show model segmentation
              </button>
              <button
                type="button"
                onClick={onShowSaved}
                aria-pressed={mode === "saved"}
                className="rounded border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-ink-700 hover:bg-slate-50"
              >
                Show saved correction
              </button>
            </>
          )}
          {editing ? (
            <button
              type="button"
              onClick={requestExit}
              className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-semibold text-ink-800 hover:bg-slate-50"
            >
              Exit contour editing
            </button>
          ) : (
            <button
              type="button"
              onClick={onEnter}
              disabled={!canEdit || correctionLoading}
              className="rounded border border-accent-700 bg-accent-700 px-2.5 py-1 text-xs font-semibold text-white hover:bg-accent-600 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {correctionLoading ? "Loading saved correction…" : "Edit contours"}
            </button>
          )}
        </div>
      </div>

      <p
        className="text-xs leading-relaxed text-ink-600"
        data-testid="contour-disclaimer"
      >
        {CONTOUR_EDITING_DISCLAIMER.split("not recomputed")[0]}
        <strong>not</strong>
        {" recomputed"}
        {CONTOUR_EDITING_DISCLAIMER.split("not recomputed")[1]}
      </p>

      {unavailableReason && !editing && (
        <p className="text-xs text-amber-800" role="status" data-testid="contour-unavailable">
          {unavailableReason}
        </p>
      )}
      {loadError && (
        <p className="text-xs text-red-700" role="alert">
          {loadError}
        </p>
      )}

      {editing && (
        <div className="flex flex-wrap items-end gap-3">
          <div className="flex rounded border border-slate-200 p-0.5" role="group" aria-label="Contour tool">
            <button
              type="button"
              aria-pressed={tool === "brush"}
              onClick={() => onTool("brush")}
              className={`inline-flex items-center gap-1 rounded px-2 py-1 text-xs font-semibold ${
                tool === "brush" ? "bg-ink-900 text-white" : "text-ink-700 hover:bg-slate-50"
              }`}
            >
              <Paintbrush className="h-3.5 w-3.5" aria-hidden />
              Brush
            </button>
            <button
              type="button"
              aria-pressed={tool === "eraser"}
              onClick={() => onTool("eraser")}
              data-testid="contour-eraser"
              className={`inline-flex items-center gap-1 rounded px-2 py-1 text-xs font-semibold ${
                tool === "eraser" ? "bg-ink-900 text-white" : "text-ink-700 hover:bg-slate-50"
              }`}
            >
              <Eraser className="h-3.5 w-3.5" aria-hidden />
              Eraser
            </button>
          </div>

          <label className="flex flex-col gap-1 text-xs text-ink-500">
            Segmentation label
            <select
              aria-label="Segmentation label"
              value={label}
              onChange={(event) => onLabel(Number(event.target.value))}
              className="rounded border border-slate-300 bg-white px-2 py-1 text-sm text-ink-900"
            >
              {PAINT_LABELS.map((value) => (
                <option key={value} value={value}>
                  {REGION_CONFIG[value]!.name}
                </option>
              ))}
            </select>
          </label>

          <label className="flex min-w-40 flex-col gap-1 text-xs text-ink-500">
            {`Brush radius (${unitLabel})`}
            <input
              type="range"
              min={0.5}
              max={40}
              step={0.5}
              value={radius}
              aria-label={`Brush radius (${unitLabel})`}
              onChange={(event) => onRadius(Number(event.target.value))}
            />
            <span className="tabular-nums text-ink-800" data-testid="brush-radius-readout">
              {radius} {unitLabel}
            </span>
          </label>

          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={onUndo}
              disabled={!canUndo || saving}
              className="inline-flex items-center gap-1 rounded border border-slate-200 px-2 py-1 text-xs font-semibold text-ink-700 disabled:opacity-40"
            >
              <Undo2 className="h-3.5 w-3.5" aria-hidden />
              Undo
            </button>
            <button
              type="button"
              onClick={onRedo}
              disabled={!canRedo || saving}
              className="inline-flex items-center gap-1 rounded border border-slate-200 px-2 py-1 text-xs font-semibold text-ink-700 disabled:opacity-40"
            >
              <Redo2 className="h-3.5 w-3.5" aria-hidden />
              Redo
            </button>
          </div>

          <button
            type="button"
            onClick={onCopyPrevious}
            disabled={!canCopyPrevious || saving}
            className="rounded border border-slate-200 px-2 py-1 text-xs font-semibold text-ink-700 disabled:opacity-40"
          >
            Copy slice to previous
          </button>
          <button
            type="button"
            onClick={onCopyNext}
            disabled={!canCopyNext || saving}
            className="rounded border border-slate-200 px-2 py-1 text-xs font-semibold text-ink-700 disabled:opacity-40"
          >
            Copy slice to next
          </button>
          <button
            type="button"
            onClick={requestReset}
            disabled={saving}
            className="rounded border border-slate-200 px-2 py-1 text-xs font-semibold text-ink-700 disabled:opacity-40"
          >
            Reset to model mask
          </button>
        </div>
      )}

      {editing && (
        <p className="text-xs text-ink-500">
          {tool === "brush"
            ? "Brush paints the selected label on this slice and replaces whatever label is already there. Other slices are not changed."
            : "Eraser clears the selected label on this slice and sets those voxels to background. Other labels on the slice stay."}
          {" "}
          Drag paints. Shift+drag still pans. Scroll still changes slice. Measurements are paused.
        </p>
      )}

      {editing && historyTruncated && (
        <p className="text-xs text-amber-800" role="status" data-testid="contour-history-limit">
          {HISTORY_TRUNCATED_MESSAGE}
        </p>
      )}

      {editing && (
        <div className="flex flex-wrap items-center gap-2">
          <label className="sr-only" htmlFor="contour-note">Correction note</label>
          <input
            id="contour-note"
            value={note}
            maxLength={256}
            onChange={(event) => setNote(event.target.value)}
            placeholder="Note for this correction (optional)"
            aria-label="Correction note"
            className="min-w-56 flex-1 rounded border border-slate-300 px-2 py-1 text-sm text-ink-900"
          />
          <button
            type="button"
            onClick={() => onSave(note)}
            disabled={!dirty || saving}
            className="inline-flex items-center gap-1.5 rounded border border-accent-700 bg-accent-700 px-2.5 py-1 text-xs font-semibold text-white disabled:opacity-50"
          >
            {saving && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />}
            {saving ? "Saving correction…" : "Save correction"}
          </button>
          {dirty && !saving && (
            <span className="text-xs font-semibold text-amber-800" data-testid="contour-dirty">
              Unsaved changes
            </span>
          )}
          {!dirty && !saving && !saveError && gradeRecomputed === false && (
            <span className="text-xs text-ink-500" data-testid="contour-saved">
              Correction saved. Grade and tumour type were not recomputed.
            </span>
          )}
        </div>
      )}

      {saveError && (
        <p className="text-xs text-red-700" role="alert" data-testid="contour-save-error">
          {saveError}
        </p>
      )}

      {(baseSha || savedDetail) && (editing || mode === "saved") && (
        <p className="break-all font-mono text-[11px] leading-relaxed text-ink-500" data-testid="contour-provenance">
          {baseSha ? `Base model mask SHA-256 ${baseSha}. ` : ""}
          {savedDetail ?? ""}
        </p>
      )}
    </section>
  );
}
