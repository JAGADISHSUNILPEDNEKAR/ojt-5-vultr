/**
 * The display window for the sequence on screen.
 *
 * Three things make this panel honest, and each is a constraint rather than a
 * style choice:
 *
 * 1. **The window belongs to the sequence, not to the viewer.** A reader who
 *    windows FLAIR for oedema and then switches to T1ce should not find T1ce
 *    wearing FLAIR's settings. Each sequence keeps its own, and switching back
 *    returns to what was set.
 * 2. **Presets are percentile pairs, named by sequence** — "FLAIR, 2–98%".
 *    They are never named after tissue. "Brain / subdural / stroke / bone" are
 *    CT windows built on Hounsfield units; MRI has no absolute intensity scale,
 *    and these volumes are per-case normalised on top of that, so borrowing the
 *    name would imply a calibration that does not exist.
 * 3. **The disclaimer ships here**, in the same view as the controls, not in a
 *    footer — and it is rendered from the shared constant rather than restated.
 */

import {
  MODALITY_LABEL,
  WINDOW_DISCLAIMER,
  WINDOW_PRESETS,
  defaultSequenceWindow,
  windowPresetLabel,
  type Modality,
  type SequenceWindow,
} from "../../types/viewer";

interface ImageControlsProps {
  /** The sequence these controls apply to. Named in every preset label. */
  modality: Modality;
  displayWindow: SequenceWindow;
  /** Patch of the window to apply to this sequence. */
  onWindowChange: (change: Partial<SequenceWindow>) => void;
}

/** Display window controls for one sequence; they never change NIfTI voxel data. */
export function ImageControls({
  modality,
  displayWindow,
  onWindowChange,
}: ImageControlsProps) {
  const label = MODALITY_LABEL[modality];
  const fallback = defaultSequenceWindow();
  const isDefault =
    displayWindow.pLow === fallback.pLow &&
    displayWindow.pHigh === fallback.pHigh &&
    displayWindow.brightness === fallback.brightness &&
    displayWindow.contrast === fallback.contrast;

  return (
    <div className="space-y-3" data-testid="image-controls" data-modality={modality}>
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-500">
          {label} window
        </h3>
        {!isDefault && (
          <button
            type="button"
            onClick={() => onWindowChange(defaultSequenceWindow())}
            className="text-xs font-medium text-accent-700 underline-offset-2 hover:underline"
            data-testid="window-reset"
          >
            Reset {label}
          </button>
        )}
      </div>

      <div className="space-y-1.5">
        <p className="text-xs text-ink-500">Percentile range of this volume</p>
        <div className="flex flex-wrap gap-1.5" data-testid="window-presets">
          {WINDOW_PRESETS.map((preset) => {
            const selected =
              displayWindow.pLow === preset.pLow && displayWindow.pHigh === preset.pHigh;
            return (
              <button
                key={`${preset.pLow}-${preset.pHigh}`}
                type="button"
                onClick={() => onWindowChange({ pLow: preset.pLow, pHigh: preset.pHigh })}
                aria-pressed={selected}
                className={`rounded border px-2 py-1 text-xs font-medium tabular-nums transition ${
                  selected
                    ? "border-accent-700 bg-accent-700/10 text-accent-700"
                    : "border-slate-300 text-ink-700 hover:border-slate-400"
                }`}
              >
                {windowPresetLabel(modality, preset)}
              </button>
            );
          })}
        </div>
      </div>

      <div className="flex items-center gap-3">
        <label
          htmlFor="image-brightness"
          className="w-20 text-right text-sm font-medium text-ink-700"
        >
          Brightness
        </label>
        <input
          id="image-brightness"
          type="range"
          min={-100}
          max={100}
          value={Math.round(displayWindow.brightness * 100)}
          onChange={(event) =>
            onWindowChange({ brightness: Number(event.target.value) / 100 })
          }
          className="viewer-range-slider"
          aria-label={`${label} brightness`}
        />
        <span className="w-12 text-right font-mono text-xs tabular-nums text-ink-500">
          {Math.round(displayWindow.brightness * 100)}
        </span>
      </div>
      <div className="flex items-center gap-3">
        <label
          htmlFor="image-contrast"
          className="w-20 text-right text-sm font-medium text-ink-700"
        >
          Contrast
        </label>
        <input
          id="image-contrast"
          type="range"
          min={50}
          max={200}
          value={Math.round(displayWindow.contrast * 100)}
          onChange={(event) =>
            onWindowChange({ contrast: Number(event.target.value) / 100 })
          }
          className="viewer-range-slider"
          aria-label={`${label} contrast`}
        />
        <span className="w-12 text-right font-mono text-xs tabular-nums text-ink-500">
          {Math.round(displayWindow.contrast * 100)}%
        </span>
      </div>

      <p
        className="border-t border-slate-200 pt-2 text-xs leading-relaxed text-ink-500"
        data-testid="window-disclaimer"
      >
        {WINDOW_DISCLAIMER}
      </p>
    </div>
  );
}
