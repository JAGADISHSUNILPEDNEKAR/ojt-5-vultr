/**
 * Which BraTS numbering an uploaded ground truth used.
 *
 * BraTS 2021 labels enhancing tumour 4. BraTS 2023 — the release BraTS-Africa
 * (BraTS-SSA) ships in — labels it 3, with NCR 1 and ED 2 unchanged. BraTS 2024
 * post-treatment keeps enhancing tumour at 3 and puts a *resection cavity* at 4,
 * so the same number means tumour in one release and a surgical void in another.
 * The backend accepts all three and scores them on the canonical labels, so
 * every number this app displays is label 4 for ET whatever was uploaded.
 *
 * That makes the numbering invisible in the metrics, which is exactly why it
 * is stated: a reader comparing a Dice table against the file they uploaded
 * must be able to see that label 3 was read as enhancing tumour, rather than
 * wonder whether it was dropped.
 */

import type { LabelConvention } from "../types/api";

export const GROUND_TRUTH_2023_NOTE =
  "The uploaded ground truth uses the BraTS 2023 label convention (3 = enhancing " +
  "tumour), as BraTS-Africa does. It was read onto the canonical labels for " +
  "scoring, so enhancing tumour is reported below as label 4.";

export const GROUND_TRUTH_2024_NOTE =
  "The uploaded ground truth uses the BraTS 2024 post-treatment label convention " +
  "(3 = enhancing tumour, 4 = resection cavity). Enhancing tumour was read from " +
  "label 3 and is reported below as label 4. The resection cavity is not tumour " +
  "and this model has no class for it, so those voxels were scored as background " +
  "and anything predicted inside the cavity counts against the scores below.";

/**
 * The sentence to show above a Dice table, or `null` when there is nothing to
 * explain — a 2021 ground truth is already canonical and was read verbatim.
 *
 * The cavity voxel count is appended rather than folded into the sentence:
 * it is a measurement of the uploaded file, and a reader who wants to know how
 * much of the scored volume was excluded should not have to recompute it.
 */
export function groundTruthConventionNote(
  convention: LabelConvention | null | undefined,
  resectionCavityVoxels?: number | null,
): string | null {
  if (convention === "brats2023") return GROUND_TRUTH_2023_NOTE;
  if (convention !== "brats2024") return null;
  if (resectionCavityVoxels == null) return GROUND_TRUTH_2024_NOTE;
  return `${GROUND_TRUTH_2024_NOTE} ${resectionCavityVoxels.toLocaleString()} ground-truth voxels were labelled resection cavity.`;
}
