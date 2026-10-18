"""Training-time sequence dropout (S4, APPROVED) and degradation augmentation (S10, open).

Sequence dropout follows the approved unit (`sequence_dropout_unit`): per
training sample, each of the four sequences dropped independently with
probability p; if all four are drawn, redraw; the dropped channel is set to 0
after normalisation; never at validation or test.

Degradation augmentation is not implemented: S10 is not approved. M3's
swap / contrast-absent probability is UNRESOLVED, and so is how its draws
combine with each other and with dropout. `DegradationAugmentation` holds those
settings as explicit placeholders with no defaults, and refuses to resolve
while any is missing or unapproved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml.eval import protocol

N_SEQUENCES = 4


class UnresolvedDecision(RuntimeError):
    """A component needs a protocol decision that is not approved yet."""


@dataclass(frozen=True)
class SequenceDropout:
    p: float

    @classmethod
    def from_protocol(cls) -> "SequenceDropout":
        open_ = [k for k in ("sequence_dropout_p", "sequence_dropout_unit") if protocol.review_status(k) != "APPROVED"]
        if open_:
            raise UnresolvedDecision(f"sequence dropout needs {open_} approved")
        return cls(float(protocol.param("sequence_dropout_p")))

    def __post_init__(self):
        if not 0.0 <= self.p < 1.0:
            raise ValueError("p must be in [0, 1)")

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """Keep-mask over the four sequences; never drops all four (redraws instead)."""
        while True:
            dropped = rng.random(N_SEQUENCES) < self.p
            if not dropped.all():
                return ~dropped

    @staticmethod
    def apply(patch, keep: np.ndarray):
        """Zero the dropped channels of a normalised (C, D, H, W) patch; returns a copy."""
        if patch.shape[0] != N_SEQUENCES or keep.shape != (N_SEQUENCES,):
            raise ValueError("expected a (4, D, H, W) patch and a 4-entry keep mask")
        out = patch.clone() if hasattr(patch, "clone") else patch.copy()
        out[~keep] = 0
        return out


@dataclass(frozen=True)
class DegradationAugmentation:
    """S10 placeholders. None means undecided; nothing is defaulted."""

    graded_probability: float | None = None  # `degradation_aug_probability` (PROPOSED, provisional 0.5)
    swap_contrast_absent_probability: float | None = None  # `m3_swap_contrast_absent_aug_probability` (UNRESOLVED)
    combination_rule: str | None = None  # independence of the draws, order relative to dropout (unspecified)

    def blockers(self, arm: str) -> list[str]:
        if arm not in ("M2", "M3"):
            return []
        out = []
        if protocol.review_status("degradation_aug_probability") != "APPROVED":
            out.append("degradation_aug_probability is not approved (S10)")
        if self.graded_probability is None:
            out.append("graded degradation probability not set (S10)")
        if arm == "M3":
            if protocol.review_status("m3_swap_contrast_absent_aug_probability") != "APPROVED":
                out.append("m3_swap_contrast_absent_aug_probability is not approved (S10)")
            if self.swap_contrast_absent_probability is None:
                out.append("M3 swap / contrast-absent probability not set (S10)")
            if self.combination_rule is None:
                out.append("how the M3 draws combine with each other and with dropout is not specified (S10)")
        return out

    def require_resolved(self, arm: str) -> None:
        missing = self.blockers(arm)
        if missing:
            raise UnresolvedDecision("degradation augmentation is blocked: " + "; ".join(missing))
