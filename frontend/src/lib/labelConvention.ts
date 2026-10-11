/**
 * Which BraTS numbering an uploaded ground truth used.
 *
 * BraTS 2021 labels enhancing tumour 4. BraTS 2023 — the release BraTS-Africa
 * (BraTS-SSA) ships in — labels it 3, with NCR 1 and ED 2 unchanged. The
 * backend accepts either and scores both on the canonical labels, so every
 * number this app displays is label 4 for ET whatever was uploaded.
 *
 * That makes the numbering invisible in the metrics, which is exactly why it
 * is stated: a reader comparing a Dice table against the file they uploaded
 * must be able to see that label 3 was read as enhancing tumour, rather than
 * wonder whether it was dropped.
 */

export const GROUND_TRUTH_2023_NOTE =
  "The uploaded ground truth uses the BraTS 2023 label convention (3 = enhancing " +
  "tumour), as BraTS-Africa does. It was read onto the canonical labels for " +
  "scoring, so enhancing tumour is reported below as label 4.";
