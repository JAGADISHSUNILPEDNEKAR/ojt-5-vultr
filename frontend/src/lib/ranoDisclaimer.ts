import { RANO_2010_VERSION, RANO_2_VERSION } from "../types/api";

/**
 * target.md §7.9, verbatim apart from the {criteria version} slot.
 * Do not paraphrase this sentence.
 */
export const RANO_DISCLAIMER_TEMPLATE =
  "Calculated from criteria you entered, under {criteria version}. This is threshold arithmetic over your inputs, not a model prediction and not a response assessment. Criteria version is recorded with every assessment; assessments stored under an earlier version are never recategorised. Where two criteria versions disagree for this timepoint, both are shown \u2014 the choice between them is clinical and is yours.";

export function ranoDisclaimer(criteriaVersion: string): string {
  return RANO_DISCLAIMER_TEMPLATE.replace("{criteria version}", criteriaVersion);
}

/** Versions named in the §7.9 slot. One version stays one version. */
export function displayedCriteriaVersions(versions: readonly string[]): string {
  const unique = [...new Set(versions.filter((version) => version.length > 0))];
  if (unique.length === 0) {
    return `${RANO_2010_VERSION} and ${RANO_2_VERSION}`;
  }
  if (unique.length === 1) {
    return unique[0] ?? `${RANO_2010_VERSION} and ${RANO_2_VERSION}`;
  }
  if (unique.length === 2) {
    return `${unique[0]} and ${unique[1]}`;
  }
  const rest = unique.slice(0, -1).join(", ");
  return `${rest}, and ${unique[unique.length - 1]}`;
}
