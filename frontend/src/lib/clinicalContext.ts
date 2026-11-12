/**
 * target.md §7.10, verbatim. Do not paraphrase, shorten, or weaken this sentence.
 * The backend constant in `app/services/clinical_context.py` is the same text.
 */
export const CLINICAL_CONTEXT_DISCLAIMER =
  "Entered by a user and displayed for reference. The grade and tumour-type models are image-only: they take no demographic or clinical covariates and did not see any of these values. Nothing on this result is adjusted for them.";

export const AGE_UNIT = "years";
export const AGE_YEARS_MAX = 130;
export const STEROID_DOSE_UNIT = "mg/day dexamethasone-equivalent";
export const SYMPTOMS_MAX_LENGTH = 500;
export const KPS_VALUES = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100] as const;

export const CLINICAL_CONTEXT_SOURCE =
  "Entered by a user. Not a model finding. Not used to produce the grade or the tumour type.";
