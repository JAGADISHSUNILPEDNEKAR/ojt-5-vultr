/**
 * Reference-sequence viewing (target.md item 15).
 *
 * An optional ADC, rCBV, or single-volume MRS map. It is not a modality.
 * The grid can show it in place of one primary pane, chosen by the reader,
 * and can return to the four-modality layout. Nothing here measures the map
 * or resamples it.
 */

import type { ReferenceType, ReferenceVolumeInfo } from "../types/api";
import {
  GRID_SEQUENCES,
  defaultSequenceWindow,
  type Modality,
  type SequenceWindow,
  type ViewerLayout,
} from "../types/viewer";

/** target.md §7.11, verbatim. */
export const REFERENCE_SEQUENCE_DISCLAIMER =
  "This is a reference sequence, shown for viewing only. It is not part of the " +
  "four-modality input contract: no model received it, no measurement is derived " +
  "from it, and the input-similarity check does not cover it. Parametric maps such " +
  "as ADC and rCBV depend on acquisition and post-processing parameters that this " +
  "application does not read and cannot verify. Interpret it in your own reading " +
  "environment.";

export const REFERENCE_TYPES: readonly ReferenceType[] = ["adc", "rcbv", "mrs_map"];

export const REFERENCE_TYPE_LABEL: Record<ReferenceType, string> = {
  adc: "ADC",
  rcbv: "rCBV",
  mrs_map: "MRS map",
};

/** Not a calibrated physical unit. ADC and rCBV do not share a display scale. */
export const REFERENCE_INTENSITY_UNIT = "source-dependent";

export const REFERENCE_INTENSITY_TITLE =
  "Stored voxel value in source-dependent units. Not a calibrated ADC, rCBV, or MRS measurement.";

export function referenceWindowFor(
  windows: Readonly<Record<string, SequenceWindow>>,
  referenceId: string,
): SequenceWindow {
  return windows[referenceId] ?? defaultSequenceWindow();
}

/**
 * Which grid slot is showing the reference volume.
 *
 * The four primary slots stay in place unless the reader has chosen one and
 * a reference volume exists. A choice with no volume does not blank a slot.
 */
export function sequencePaneKind(
  modality: Modality,
  replaced: Modality | null,
  hasReference: boolean,
): "modality" | "reference" {
  if (hasReference && replaced === modality) return "reference";
  return "modality";
}

export function sequencePaneKinds(
  replaced: Modality | null,
  hasReference: boolean,
): Array<"modality" | "reference"> {
  return GRID_SEQUENCES.map((modality) => sequencePaneKind(modality, replaced, hasReference));
}

/** Brush and eraser never apply to a reference pane. */
export function gridPaneContour<T>(reference: boolean, paint: T | null): T | null {
  if (reference) return null;
  return paint;
}

/**
 * Measurements stay on the three-plane layout, and they stay off while a
 * reference volume is the thing on screen.
 */
export function gridMeasurementAvailable(
  layout: ViewerLayout,
  showingReference: boolean,
): boolean {
  if (showingReference) return false;
  return layout === "planes";
}

/**
 * Why a reference volume is not drawn, or null when it may be drawn.
 *
 * An incompatible header, a failed load, or a client-side grid mismatch all
 * withhold the pixels. The mismatch text is appended with the withhold
 * sentence. This function does not transform the volume.
 */
export function referenceDisplayBlock(input: {
  geometryCompatible: boolean;
  geometryDetail: string;
  loadError: string | null;
  issue: string | null;
}): string | null {
  if (!input.geometryCompatible) return input.geometryDetail;
  if (input.loadError) return input.loadError;
  if (input.issue) {
    return (
      `${input.issue} It is withheld rather than resampled, so nothing here ` +
      "is compared across different grids."
    );
  }
  return null;
}

export function referencePaneLabel(volume: Pick<ReferenceVolumeInfo, "reference_label">): string {
  return `Reference · ${volume.reference_label}`;
}
