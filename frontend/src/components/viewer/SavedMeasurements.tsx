/**
 * Measurements a reader has saved on this case.
 *
 * Each row names the sequence and the slice it was measured on, because neither
 * is optional context: the same rectangle over T1 and over FLAIR are different
 * measurements, and a distance belongs to one slice.
 *
 * The units note comes from the backend and is rendered verbatim — intensity
 * statistics are in arbitrary units and a bare mean would read as a unit it does
 * not have.
 */

import { Loader2, Ruler, Square, Trash2 } from "lucide-react";

import type { ReaderMeasurementResponse } from "../../types/api";

interface SavedMeasurementsProps {
  measurements: ReaderMeasurementResponse[];
  unitsNote: string | null;
  busyId: string | null;
  onDelete: (measurementId: string) => void;
}

const MODALITY_LABEL: Record<string, string> = {
  t1: "T1",
  t1ce: "T1ce",
  t2: "T2",
  flair: "FLAIR",
};

export function SavedMeasurements({
  measurements,
  unitsNote,
  busyId,
  onDelete,
}: SavedMeasurementsProps) {
  if (measurements.length === 0) {
    return (
      <p className="text-xs text-ink-500" data-testid="no-measurements">
        No measurements saved on this case yet.
      </p>
    );
  }

  return (
    <div className="space-y-2">
      <ul className="space-y-1.5" data-testid="saved-measurements">
        {measurements.map((measurement) => {
          const Icon = measurement.tool === "distance" ? Ruler : Square;
          return (
            <li
              key={measurement.measurement_id}
              data-testid={`measurement-${measurement.measurement_id}`}
              className="flex items-start gap-2 rounded border border-slate-200 bg-white px-2.5 py-2"
            >
              <Icon className="mt-0.5 h-3.5 w-3.5 flex-shrink-0 text-amber-700" aria-hidden />
              <div className="min-w-0 flex-1">
                <p className="text-xs font-medium text-ink-900">
                  {measurement.tool === "distance" && measurement.millimetres != null
                    ? `${measurement.millimetres.toFixed(1)} mm`
                    : measurement.area_mm2 != null
                      ? `${measurement.area_mm2.toFixed(0)} mm²`
                      : "—"}
                  {measurement.label ? (
                    <span className="font-normal text-ink-700"> · {measurement.label}</span>
                  ) : null}
                </p>
                <p className="text-xs text-ink-500">
                  {MODALITY_LABEL[measurement.modality] ?? measurement.modality} ·{" "}
                  {measurement.plane} slice {measurement.slice_index + 1}
                  {measurement.tool === "region" && measurement.mean_intensity != null
                    ? ` · mean ${measurement.mean_intensity.toFixed(1)} ± ${(measurement.sd_intensity ?? 0).toFixed(1)} a.u.`
                    : ""}
                </p>
              </div>
              <button
                type="button"
                aria-label={`Delete measurement ${measurement.measurement_id}`}
                disabled={busyId !== null}
                onClick={() => onDelete(measurement.measurement_id)}
                className="rounded border border-slate-200 p-1 text-red-700 transition-colors hover:bg-red-50 disabled:opacity-60"
              >
                {busyId === measurement.measurement_id ? (
                  <Loader2 className="h-3 w-3 animate-spin" aria-hidden />
                ) : (
                  <Trash2 className="h-3 w-3" aria-hidden />
                )}
              </button>
            </li>
          );
        })}
      </ul>
      {unitsNote && (
        <p className="text-xs leading-relaxed text-ink-500" data-testid="units-note">
          {unitsNote}
        </p>
      )}
    </div>
  );
}
