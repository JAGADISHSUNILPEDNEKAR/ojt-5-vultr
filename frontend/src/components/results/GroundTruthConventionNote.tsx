import type { EvaluationInfo } from "../../types/api";
import { groundTruthConventionNote } from "../../lib/labelConvention";

/**
 * States which BraTS numbering the uploaded ground truth was read in, above
 * the Dice table it changes the meaning of. Renders nothing for a canonical
 * 2021 ground truth, which was read verbatim and has nothing to explain.
 *
 * A component rather than a call in each page because the decision — is there
 * anything to say, and what — must come out the same on the results screen and
 * in the report. Only the type scale differs between them.
 */
export function GroundTruthConventionNote({
  evaluation,
  className,
}: {
  evaluation: EvaluationInfo;
  className: string;
}) {
  const note = groundTruthConventionNote(
    evaluation.ground_truth_label_convention,
    evaluation.ground_truth_resection_cavity_voxels,
  );
  if (!note) return null;
  return (
    <p className={className} data-testid="ground-truth-label-convention">
      {note}
    </p>
  );
}
