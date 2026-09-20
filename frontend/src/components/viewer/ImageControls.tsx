interface ImageControlsProps {
  brightness: number;
  contrast: number;
  onBrightnessChange: (value: number) => void;
  onContrastChange: (value: number) => void;
}

/** Minimal display window controls; they never change NIfTI voxel data. */
export function ImageControls({
  brightness,
  contrast,
  onBrightnessChange,
  onContrastChange,
}: ImageControlsProps) {
  return (
    <div className="space-y-3">
      <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-500">
        Image
      </h3>
      <div className="flex items-center gap-3">
        <label htmlFor="image-brightness" className="w-20 text-right text-sm font-medium text-ink-700">
          Brightness
        </label>
        <input
          id="image-brightness"
          type="range"
          min={-100}
          max={100}
          value={Math.round(brightness * 100)}
          onChange={(event) => onBrightnessChange(Number(event.target.value) / 100)}
          className="viewer-range-slider"
          aria-label="MRI brightness"
        />
        <span className="w-12 text-right font-mono text-xs tabular-nums text-ink-500">
          {Math.round(brightness * 100)}
        </span>
      </div>
      <div className="flex items-center gap-3">
        <label htmlFor="image-contrast" className="w-20 text-right text-sm font-medium text-ink-700">
          Contrast
        </label>
        <input
          id="image-contrast"
          type="range"
          min={50}
          max={200}
          value={Math.round(contrast * 100)}
          onChange={(event) => onContrastChange(Number(event.target.value) / 100)}
          className="viewer-range-slider"
          aria-label="MRI contrast"
        />
        <span className="w-12 text-right font-mono text-xs tabular-nums text-ink-500">
          {Math.round(contrast * 100)}%
        </span>
      </div>
    </div>
  );
}
