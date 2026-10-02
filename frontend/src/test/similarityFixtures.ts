/**
 * Input-similarity fixtures.
 *
 * The numbers are the committed reference and comparison ranges from
 * docs/input_domain_reference.json, and the `below_reference` value is the mean
 * bulk fraction measured on BraTS-SSA-00040 — a real study from the model's
 * measured degradation domain, not an invented one.
 */

import type { InputSimilarityInfo } from "../types/api";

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
