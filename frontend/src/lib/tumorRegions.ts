/**
 * Tumor regions shown by the 3D viewer, defined purely as sets of the
 * segmentation's own BraTS labels (1 = NCR, 2 = ED, 4 = ET). Two equivalent
 * views of the same label map are offered:
 *
 *   "brats"  — the nested BraTS evaluation regions
 *              WT = {1,2,4} ⊇ TC = {1,4} ⊇ ET = {4}
 *   "labels" — the disjoint labels as stored: ED = {2}, NCR = {1}, ET = {4}
 *
 * Regions are listed outermost first. No region adds, removes or relabels a
 * voxel; each 3D surface encloses exactly the voxels its label set selects.
 */

import { BRATS_LABELS, REGION_CONFIG } from "../types/viewer";

export type RegionScheme = "brats" | "labels";

export interface TumorRegionDef {
  id: "wt" | "tc" | "et" | "ed" | "ncr";
  short: string;
  name: string;
  labels: readonly number[];
  color: string;
}

const { NCR, ED, ET } = BRATS_LABELS;

export const REGION_SCHEMES: Record<
  RegionScheme,
  { label: string; description: string; regions: readonly [TumorRegionDef, TumorRegionDef, TumorRegionDef] }
> = {
  brats: {
    label: "WT · TC · ET",
    description: "BraTS evaluation regions: WT = NCR+ED+ET, TC = NCR+ET, ET.",
    regions: [
      { id: "wt", short: "WT", name: "Whole tumor", labels: [NCR, ED, ET], color: REGION_CONFIG[ED]!.color },
      { id: "tc", short: "TC", name: "Tumor core", labels: [NCR, ET], color: REGION_CONFIG[NCR]!.color },
      { id: "et", short: "ET", name: "Enhancing tumor", labels: [ET], color: REGION_CONFIG[ET]!.color },
    ],
  },
  labels: {
    label: "ED · NCR · ET",
    description: "Segmentation labels as stored: ED (2), NCR (1), ET (4).",
    regions: [
      { id: "ed", short: "ED", name: "Edema", labels: [ED], color: REGION_CONFIG[ED]!.color },
      { id: "ncr", short: "NCR", name: "Necrotic core", labels: [NCR], color: REGION_CONFIG[NCR]!.color },
      { id: "et", short: "ET", name: "Enhancing tumor", labels: [ET], color: REGION_CONFIG[ET]!.color },
    ],
  },
};

/** Bit mask of a label set (bit n set ⇔ label n included), for shaders. */
export function labelMask(labels: readonly number[]): number {
  return labels.reduce((mask, label) => mask | (1 << label), 0);
}
