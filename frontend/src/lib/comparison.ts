/**
 * Deciding how two studies may be compared slice for slice.
 *
 * Nothing in this application co-registers one study to another, so the honest
 * answer is never "these are the same anatomical plane". What this module does is
 * narrower and checkable: given two volumes' grids, it says which kind of slice
 * linking is defensible, and what that linking actually means.
 *
 *  - Identical grid (same shape, same spacing) → link by **slice index**. The
 *    same index is the same grid position, which is the strongest statement
 *    available without registration. It is still not a guarantee of the same
 *    anatomy: two scans of the same head are not aligned by having the same
 *    dimensions.
 *  - Different grid → link by **relative depth**. Index linking would be
 *    actively misleading here — slice 77 of 155 and slice 77 of 60 are nowhere
 *    near each other — so the position is scaled instead, which is rough but
 *    monotonic.
 *  - Unusable volume → **no linking**.
 *
 * Every mode carries a note that the UI shows next to the control, because a
 * reader scrolling two linked panes will otherwise assume anatomical
 * correspondence that was never established.
 */

import type { NiftiVolume } from "../types/viewer";

export type SliceLinkMode = "index" | "fraction" | "none";

export interface ComparisonGeometry {
  /** True only when both grids match, so index linking is meaningful. */
  identicalGrid: boolean;
  linkMode: SliceLinkMode;
  /** What differs between the two grids, for display. */
  issues: string[];
  /** What linking means in this mode. Always shown beside the control. */
  note: string;
}

/** Spacing is float data from two headers; compare with a tolerance. */
const SPACING_TOLERANCE_MM = 1e-3;

const NOT_REGISTERED =
  "The two studies are not co-registered: nothing in this application aligns " +
  "one to the other.";

function sameShape(a: NiftiVolume, b: NiftiVolume): boolean {
  return a.shape.every((value, index) => value === b.shape[index]);
}

function sameSpacing(a: NiftiVolume, b: NiftiVolume): boolean {
  return a.spacing.every(
    (value, index) => Math.abs(value - (b.spacing[index] ?? NaN)) <= SPACING_TOLERANCE_MM,
  );
}

function formatTriple(values: readonly number[]): string {
  return values.map((value) => Number(value.toFixed(3))).join(" × ");
}

export function compareGeometry(
  prior: NiftiVolume | null,
  current: NiftiVolume | null,
): ComparisonGeometry {
  if (!prior || !current) {
    return {
      identicalGrid: false,
      linkMode: "none",
      issues: [],
      note: "Both studies must be loaded before their slices can be linked.",
    };
  }

  const issues: string[] = [];
  if (!sameShape(prior, current)) {
    issues.push(
      `Different dimensions: ${formatTriple(prior.shape)} against ${formatTriple(current.shape)} voxels.`,
    );
  }
  if (!sameSpacing(prior, current)) {
    issues.push(
      `Different voxel spacing: ${formatTriple(prior.spacing)} mm against ${formatTriple(current.spacing)} mm.`,
    );
  }

  if (issues.length === 0) {
    return {
      identicalGrid: true,
      linkMode: "index",
      issues,
      note:
        `Linked by slice index on an identical grid. ${NOT_REGISTERED} The same ` +
        "index is the same grid position, which is not the same as the same " +
        "anatomical plane.",
    };
  }

  return {
    identicalGrid: false,
    linkMode: "fraction",
    issues,
    note:
      `Linked by relative depth, because the two grids differ. ${NOT_REGISTERED} ` +
      "Matching slice indices would be meaningless across different dimensions, " +
      "so the position is scaled — a rough correspondence, not an anatomical one.",
  };
}

/**
 * The slice in the other volume that corresponds to `index`, under `mode`.
 *
 * `index` and the result are 0-based. Both totals must be positive. The result
 * is always inside the target volume: clamping is preferred over returning an
 * index that would read outside it.
 */
export function mapSliceIndex(
  index: number,
  sourceTotal: number,
  targetTotal: number,
  mode: SliceLinkMode,
): number {
  if (targetTotal <= 0) return 0;
  const clampTarget = (value: number) =>
    Math.min(targetTotal - 1, Math.max(0, Math.round(value)));

  if (mode === "none") return clampTarget(index);
  if (mode === "index") return clampTarget(index);

  // Relative depth. A single-slice source has no fraction to take, so it maps
  // to the middle of the target rather than to its first slice.
  if (sourceTotal <= 1) return clampTarget((targetTotal - 1) / 2);
  const fraction = Math.min(1, Math.max(0, index / (sourceTotal - 1)));
  return clampTarget(fraction * (targetTotal - 1));
}
