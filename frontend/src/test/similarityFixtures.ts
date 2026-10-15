/**
 * Input-similarity fixtures.
 *
 * The numbers are the committed reference and comparison ranges from
 * docs/input_domain_reference.json, and the `below_reference` value is the mean
 * bulk fraction measured on BraTS-SSA-00040 — a real study from the model's
 * measured degradation domain, not an invented one.
 */

import type { InputSimilarityInfo, SlotPlausibilityInfo } from "../types/api";

const REFERENCE_RANGE = [0.288299, 0.356487];
const COMPARISON_RANGE = [0.197032, 0.268357];

export function belowReference(
  overrides: Partial<InputSimilarityInfo> = {},
): InputSimilarityInfo {
  return {
    status: "below_reference",
    mean_bulk_fraction: 0.225931,
    per_modality_bulk_fraction: {
      t1: 0.252722,
      t1ce: 0.190606,
      t2: 0.230494,
      flair: 0.229902,
    },
    reference_range: REFERENCE_RANGE,
    reference_n: 7,
    comparison_domain: "BraTS-SSA",
    comparison_range: COMPARISON_RANGE,
    detail:
      "This study's intensity distribution is narrower than every one of the 7 " +
      "reference studies (BraTS 2021). Lower tissue contrast is the direction in " +
      "which this model's measured degradation domain (BraTS-SSA) sits, and all 5 " +
      "of those studies fell below this range too. Treat the segmentation and " +
      "every prediction derived from it as less reliable on this study. This is " +
      "an indicative similarity check from a small reference set, not a validated " +
      "detector, and it is not a verdict about this study.",
    ...overrides,
  };
}

export function withinReference(
  overrides: Partial<InputSimilarityInfo> = {},
): InputSimilarityInfo {
  return {
    status: "within_reference",
    mean_bulk_fraction: 0.298853,
    per_modality_bulk_fraction: {
      t1: 0.352012,
      t1ce: 0.277316,
      t2: 0.308045,
      flair: 0.258139,
    },
    reference_range: REFERENCE_RANGE,
    reference_n: 7,
    comparison_domain: "BraTS-SSA",
    comparison_range: COMPARISON_RANGE,
    detail:
      "This study's intensity distribution sits inside the range of the 7 " +
      "reference studies. That is not a clean bill of health: the check compares " +
      "distribution shape only, the reference set is small, and it has not been " +
      "shown to catch every shifted study.",
    ...overrides,
  };
}

export function similarityNotAvailable(
  overrides: Partial<InputSimilarityInfo> = {},
): InputSimilarityInfo {
  return {
    status: "not_available",
    mean_bulk_fraction: null,
    per_modality_bulk_fraction: {},
    reference_range: null,
    reference_n: null,
    comparison_domain: null,
    comparison_range: null,
    detail:
      "No input-similarity comparison was recorded for this result. It was " +
      "produced before the check existed, or the check could not run, so nothing " +
      "is claimed about how well this study matches the data the model was " +
      "evaluated on.",
    ...overrides,
  };
}

// ── Slot plausibility ───────────────────────────────────────────────────────
//
// The backend's verbatim copy, from `app/validation/input_domain.py`. The
// backend asserts its own wording independently; a fixture that drifted could
// otherwise keep the safety assertions here passing against a lie.

export const SLOT_PLAUSIBILITY_NOTE =
  "The intensity relationships in these four volumes do not match what this " +
  "slot assignment usually looks like. Nothing has been changed and nothing " +
  "has been reassigned — the slots are as you declared them. Please confirm " +
  "each file is in the correct slot before relying on this segmentation. A " +
  "swapped sequence produces a confident and completely invalid result.";

export const SLOT_BLIND_SPOT =
  "This check cannot see a T1/T1ce swap: the two differ only where contrast " +
  "enhances, and in testing a swap between them was caught in 1 of 15 " +
  "studies. A T1ce/FLAIR swap was caught in 5 of 15. Nothing here confirms " +
  "that the slots are right — it reports only that no relationship it " +
  "measures was contradicted.";

export const SLOT_RELATIONS = [
  {
    id: "t2_bright_tail",
    asserts:
      "The T2 slot has the most prominent bright tail of the T1, T2 and " +
      "FLAIR slots, because CSF is brightest on T2.",
  },
  {
    id: "flair_suppresses_csf",
    asserts:
      "The brightest voxels of the T2 slot are darker in the FLAIR slot " +
      "than FLAIR's own brightest voxels are in T2, because FLAIR " +
      "suppresses CSF and T2 does not.",
  },
  {
    id: "t1_pair_coheres",
    asserts:
      "The T1 and T1ce slots agree with each other more closely than the " +
      "T1 slot agrees with the T2 slot, because T1 and T1ce are the same " +
      "weighting with and without contrast.",
  },
  {
    id: "t1ce_pair_coheres",
    asserts:
      "The T1 and T1ce slots agree with each other more closely than the " +
      "T1ce slot agrees with the T2 slot, for the same reason.",
  },
  {
    id: "csf_dark_on_t1",
    asserts:
      "The brightest voxels of the T2 slot are darker in the T1 slot than " +
      "the brightest voxels of the FLAIR slot are, because CSF is bright " +
      "on T2 and dark on T1.",
  },
];

export const SLOT_SWAP_DETECTION = [
  { swap: ["t1ce", "t2"], caught: 15, of: 15 },
  { swap: ["t2", "flair"], caught: 15, of: 15 },
  { swap: ["t1", "t2"], caught: 15, of: 15 },
  { swap: ["t1", "flair"], caught: 10, of: 15 },
  { swap: ["t1ce", "flair"], caught: 5, of: 15 },
  { swap: ["t1", "t1ce"], caught: 1, of: 15 },
];

const SLOT_EVIDENCE =
  "Measured on the 15 studies available locally (7 BraTS 2021, 6 BraTS-SSA, " +
  "2 BraTS 2024 post-treatment), each evaluated in its correct slot " +
  "assignment and in all 23 wrong permutations. No correct assignment was " +
  "flagged and 61 of 90 single-pair swaps were caught. Fifteen studies are " +
  "too few to claim a detection rate for a new case; this states what the " +
  "check did on the studies it was built against.";

/** T1ce in the T2 slot: the failure the check exists for. */
export function slotsImplausible(
  overrides: Partial<SlotPlausibilityInfo> = {},
): SlotPlausibilityInfo {
  return {
    status: "implausible",
    margins: {
      t2_bright_tail: -1.42,
      flair_suppresses_csf: -0.21,
      t1_pair_coheres: -0.63,
      t1ce_pair_coheres: 0.34,
      csf_dark_on_t1: -0.18,
    },
    failed_relations: [
      "t2_bright_tail",
      "flair_suppresses_csf",
      "t1_pair_coheres",
      "csf_dark_on_t1",
    ],
    relations: SLOT_RELATIONS,
    swap_detection: SLOT_SWAP_DETECTION,
    evidence: SLOT_EVIDENCE,
    blind_spot: SLOT_BLIND_SPOT,
    detail:
      "4 of 5 intensity relationships did not hold for the declared slot " +
      "assignment. Expected, and contradicted: " +
      SLOT_RELATIONS[0]!.asserts,
    note: SLOT_PLAUSIBILITY_NOTE,
    ...overrides,
  };
}

export function slotsPlausible(
  overrides: Partial<SlotPlausibilityInfo> = {},
): SlotPlausibilityInfo {
  return {
    status: "plausible",
    margins: {
      t2_bright_tail: 1.812,
      flair_suppresses_csf: 0.427,
      t1_pair_coheres: 1.093,
      t1ce_pair_coheres: 1.199,
      csf_dark_on_t1: 0.551,
    },
    failed_relations: [],
    relations: SLOT_RELATIONS,
    swap_detection: SLOT_SWAP_DETECTION,
    evidence: SLOT_EVIDENCE,
    blind_spot: SLOT_BLIND_SPOT,
    detail:
      "Every intensity relationship this check measures holds for the " +
      "declared slot assignment.",
    note: null,
    ...overrides,
  };
}

export function slotsNotAvailable(
  overrides: Partial<SlotPlausibilityInfo> = {},
): SlotPlausibilityInfo {
  return {
    status: "not_available",
    margins: {},
    failed_relations: [],
    relations: [],
    swap_detection: [],
    evidence: null,
    blind_spot: null,
    detail:
      "No slot-plausibility check was recorded for this result. It was " +
      "produced before the check existed, or the check could not run, so " +
      "nothing is claimed about whether the four volumes are in the slots " +
      "they were declared in.",
    ...overrides,
  };
}
