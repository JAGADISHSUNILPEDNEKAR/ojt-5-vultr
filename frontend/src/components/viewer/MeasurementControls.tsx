/**
 * Choosing a measurement tool.
 *
 * The note is part of the control rather than a footnote elsewhere: a reader who
 * measures something reasonably expects it to be kept, and these are not. Saying
 * so at the point of use is the only place it reliably lands.
 */

import { Ruler, Square, X } from "lucide-react";

import type { MeasurementTool } from "./MeasurementOverlay";

interface MeasurementControlsProps {
  tool: MeasurementTool;
  onToolChange: (tool: MeasurementTool) => void;
  onClear: () => void;
  hasMeasurement: boolean;
}

const TOOLS: { value: MeasurementTool; label: string; icon: typeof Ruler }[] = [
  { value: "distance", label: "Distance", icon: Ruler },
  { value: "region", label: "Region", icon: Square },
];

export function MeasurementControls({
  tool,
  onToolChange,
  onClear,
  hasMeasurement,
}: MeasurementControlsProps) {
  return (
    <div className="space-y-2" data-testid="measurement-controls">
      <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-500">
        Measure
      </h3>
      <div className="flex flex-wrap items-center gap-2">
        {TOOLS.map(({ value, label, icon: Icon }) => {
          const active = tool === value;
          return (
            <button
              key={value}
              type="button"
              aria-pressed={active}
              onClick={() => onToolChange(active ? "none" : value)}
              className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                active
                  ? "border-amber-500 bg-amber-50 text-amber-800"
                  : "border-slate-200 text-ink-700 hover:bg-slate-50"
              }`}
            >
              <Icon className="h-3.5 w-3.5" aria-hidden />
              {label}
            </button>
          );
        })}
        {hasMeasurement && (
          <button
            type="button"
            onClick={onClear}
            className="inline-flex items-center gap-1.5 rounded border border-slate-200 px-2.5 py-1.5 text-xs font-semibold text-ink-700 transition-colors hover:bg-slate-50"
          >
            <X className="h-3.5 w-3.5" aria-hidden />
            Clear
          </button>
        )}
      </div>
      {tool !== "none" && (
        <p className="text-xs leading-relaxed text-ink-500" data-testid="measurement-note">
          Click two points on one plane. Distances are in-plane only — within the
          displayed slice, not through the slab.{" "}
          <strong className="font-semibold text-ink-700">
            Measurements are not saved with the result
          </strong>{" "}
          and are cleared when you change tool.
        </p>
      )}
    </div>
  );
}
