/**
 * The caliper line or region rectangle a reader has drawn, over one plane.
 *
 * Drawn as an SVG above the canvas rather than into it, so a measurement never
 * becomes part of the rendered slice and cannot be mistaken for image content or
 * exported with it.
 *
 * The readout states its units. An in-plane distance in millimetres is a real
 * physical quantity; the intensity statistics beside it are **not** — MRI signal
 * carries no standard unit, unlike CT Hounsfield numbers, so a mean of 412 means
 * nothing on its own and nothing at all compared with another study. The label
 * says "arbitrary units" rather than leaving a bare number to be read as one.
 */

import type { DistanceMeasurement, RegionStatistics } from "../../lib/measurement";
import type { DisplayPoint } from "../../lib/measurement";

export type MeasurementTool = "none" | "distance" | "region";

export interface MeasurementState {
  tool: MeasurementTool;
  first: DisplayPoint | null;
  second: DisplayPoint | null;
}

interface MeasurementOverlayProps {
  state: MeasurementState;
  distance: DistanceMeasurement | null;
  region: RegionStatistics | null;
}

function percent(fraction: number): string {
  return `${(Math.min(1, Math.max(0, fraction)) * 100).toFixed(3)}%`;
}

export function MeasurementOverlay({ state, distance, region }: MeasurementOverlayProps) {
  const { tool, first, second } = state;
  if (tool === "none" || !first) return null;

  const complete = second !== null;

  return (
    <>
      <svg
        className="pointer-events-none absolute inset-0 z-10 h-full w-full"
        data-testid="measurement-overlay"
        aria-hidden
      >
        {tool === "distance" && complete && (
          <line
            x1={percent(first.xFraction)}
            y1={percent(first.yFraction)}
            x2={percent(second.xFraction)}
            y2={percent(second.yFraction)}
            stroke="#fbbf24"
            strokeWidth={2}
            strokeDasharray="6 3"
          />
        )}
        {tool === "region" && complete && (
          <rect
            x={percent(Math.min(first.xFraction, second.xFraction))}
            y={percent(Math.min(first.yFraction, second.yFraction))}
            width={percent(Math.abs(second.xFraction - first.xFraction))}
            height={percent(Math.abs(second.yFraction - first.yFraction))}
            fill="rgba(251, 191, 36, 0.12)"
            stroke="#fbbf24"
            strokeWidth={2}
          />
        )}
        {[first, second].map((point, index) =>
          point ? (
            <circle
              key={index}
              cx={percent(point.xFraction)}
              cy={percent(point.yFraction)}
              r={4}
              fill="#fbbf24"
              stroke="#1e293b"
              strokeWidth={1}
            />
          ) : null,
        )}
      </svg>

      <div
        className="pointer-events-none absolute bottom-2 left-2 right-2 z-20 rounded bg-ink-950/85 px-2.5 py-1.5 text-xs text-white"
        data-testid="measurement-readout"
      >
        {!complete ? (
          <span>
            {tool === "distance"
              ? "Click a second point to measure."
              : "Click the opposite corner to measure a region."}
          </span>
        ) : tool === "distance" && distance ? (
          <span>
            <strong className="font-semibold tabular-nums">
              {distance.millimetres.toFixed(1)} mm
            </strong>{" "}
            in-plane ({distance.columnMm.toFixed(1)} × {distance.rowMm.toFixed(1)} mm).
            <span className="ml-1 text-white/70">
              Within this slice only — a lesion running obliquely through the slab
              is longer than this.
            </span>
          </span>
        ) : tool === "region" && region ? (
          <span>
            <strong className="font-semibold tabular-nums">
              {region.areaMm2.toFixed(0)} mm²
            </strong>{" "}
            · {region.voxelCount.toLocaleString()} voxels · mean{" "}
            <span className="tabular-nums">{region.mean.toFixed(1)}</span> ±{" "}
            <span className="tabular-nums">{region.standardDeviation.toFixed(1)}</span>{" "}
            (range {region.min.toFixed(0)}–{region.max.toFixed(0)})
            <span className="ml-1 text-white/70">
              arbitrary units — MRI signal has no standard scale and is not
              comparable between studies.
            </span>
          </span>
        ) : null}
      </div>
    </>
  );
}
