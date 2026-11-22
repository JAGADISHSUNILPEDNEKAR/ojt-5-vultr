"""Training-time sequence dropout (S4, APPROVED) and degradation augmentation (S10, open).

Sequence dropout follows the approved unit (`sequence_dropout_unit`): per
training sample, each of the four sequences dropped independently with
probability p; if all four are drawn, redraw; the dropped channel is set to 0
after normalisation; never at validation or test.

Degradation augmentation is implemented in `ml.train.degradation_sampler`
(proposed; work-plan item L-4), but no training may use it yet:
- S10 is not approved;
- M3's swap / contrast-absent probability is UNRESOLVED;
- the combination rule (REG-10) has no register key;
- how a training-time degradation draws its randomness is undecided.
`DegradationAugmentation` holds those settings as explicit placeholders with no
defaults, and refuses to resolve while any is missing, unapproved, or differs
from the register.
"""

from __future__ import annotations

import re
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


COMBINATION_RULES = ("exclusive", "independent")  # REG-10 proposes C1 = "exclusive"; nothing is defaulted
TRAINING_SEED_RULES = ("sample_stream", "case_condition")  # undecided; see `ml.train.degradation_sampler`
COMBINATION_RULE_KEY = "degradation_combination_rule"  # REG-10: the key is added only once you approve it
TRAINING_SEED_RULE_KEY = "degradation_training_seed_rule"  # proposed new key (L-4 package); not in the register


@dataclass(frozen=True)
class DegradationAugmentation:
    """S10 placeholders. None means undecided; nothing is defaulted."""

    graded_probability: float | None = None  # `degradation_aug_probability` (PROPOSED, provisional 0.5)
    swap_contrast_absent_probability: float | None = None  # `m3_swap_contrast_absent_aug_probability` (UNRESOLVED)
    combination_rule: str | None = None  # `degradation_combination_rule` (REG-10, proposed; no register key yet)
    training_seed_rule: str | None = None  # how a training-time degradation draws its randomness (no register key)

    def __post_init__(self):
        p, q = self.graded_probability, self.swap_contrast_absent_probability
        for name, v, low_open in (("graded_probability", p, True), ("swap_contrast_absent_probability", q, False)):
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))
                                  or not ((0 < v <= 1) if low_open else (0 <= v < 1))):
                raise ValueError(f"{name} must be a number in {'(0, 1]' if low_open else '[0, 1)'} or None (undecided)")
        if self.combination_rule is not None and self.combination_rule not in COMBINATION_RULES:
            raise ValueError(f"combination_rule must be one of {COMBINATION_RULES} or None (undecided)")
        if self.training_seed_rule is not None and self.training_seed_rule not in TRAINING_SEED_RULES:
            raise ValueError(f"training_seed_rule must be one of {TRAINING_SEED_RULES} or None (undecided)")
        if self.combination_rule == "exclusive" and p is not None and q is not None and p + q > 1:
            raise ValueError("under the exclusive rule the graded and structural probabilities cannot exceed 1 together")

    def blockers(self, arm: str) -> list[str]:
        if arm not in ("M2", "M3"):
            return []
        out = []
        if protocol.review_status("degradation_aug_probability") != "APPROVED":
            out.append("degradation_aug_probability is not approved (S10)")
        elif self.graded_probability is not None and not _register_states(protocol.param("degradation_aug_probability"), self.graded_probability):
            out.append("graded degradation probability differs from the register's degradation_aug_probability (S10)")
        if self.graded_probability is None:
            out.append("graded degradation probability not set (S10)")
        if self.training_seed_rule is None:
            out.append("how a training-time degradation draws its randomness is not specified")
        out += _registered_token_blockers(TRAINING_SEED_RULE_KEY, self.training_seed_rule, "a decision on training-time seeding")
        if arm == "M2" and self.swap_contrast_absent_probability is not None:
            out.append("M2 has no swap / contrast-absent augmentation")
        if arm == "M2" and self.combination_rule is not None:
            out.append("M2 has one draw only (graded or none); it takes no combination rule")
        if arm == "M3":
            if protocol.review_status("m3_swap_contrast_absent_aug_probability") != "APPROVED":
                out.append("m3_swap_contrast_absent_aug_probability is not approved (S10)")
            elif (self.swap_contrast_absent_probability is not None
                  and protocol.param("m3_swap_contrast_absent_aug_probability") != self.swap_contrast_absent_probability):
                out.append("M3 swap / contrast-absent probability differs from the register (S10)")
            if self.swap_contrast_absent_probability is None:
                out.append("M3 swap / contrast-absent probability not set (S10)")
            if self.combination_rule is None:
                out.append("how the M3 draws combine with each other and with dropout is not specified (S10)")
            out += _registered_token_blockers(COMBINATION_RULE_KEY, self.combination_rule, "REG-10")
        return out

    def require_resolved(self, arm: str) -> None:
        missing = self.blockers(arm)
        if missing:
            raise UnresolvedDecision("degradation augmentation is blocked: " + "; ".join(missing))

    @classmethod
    def from_protocol(cls, arm: str) -> "DegradationAugmentation":
        """The settings the register states for M2 or M3, once every one of them is approved; nothing is defaulted.

        Raises UnresolvedDecision while any setting is open, unapproved or unreadable (`ml.train.run` refuses then).
        """
        if arm not in ("M2", "M3"):
            raise ValueError("degradation augmentation is for M2 and M3 only")
        try:
            settings = cls(graded_probability=_register_probability(_param_or_none("degradation_aug_probability")),
                           swap_contrast_absent_probability=_param_or_none("m3_swap_contrast_absent_aug_probability") if arm == "M3" else None,
                           combination_rule=_param_or_none(COMBINATION_RULE_KEY) if arm == "M3" else None,
                           training_seed_rule=_param_or_none(TRAINING_SEED_RULE_KEY))
        except ValueError as exc:
            raise UnresolvedDecision(f"the register's degradation settings are not usable: {exc}") from None
        settings.require_resolved(arm)
        return settings


def _registered_token_blockers(key: str, token, source: str) -> list[str]:
    """A setting with no default must be registered, approved and equal to the configured token."""
    if key not in protocol.PARAMS_BY_KEY:
        return [f"{key} is not in the register ({source})"]
    if protocol.review_status(key) != "APPROVED":
        return [f"{key} is not approved ({source})"]
    if token is not None and protocol.param(key) != token:
        return [f"{key} in the register is {protocol.param(key)!r}, not {token!r}"]
    return []


def _param_or_none(key: str):
    """A register value, or None while the key is absent or has no value."""
    try:
        return protocol.param(key)
    except (KeyError, LookupError):
        return None


def _register_probability(text) -> float | None:
    """The one probability the register's prose for S10a names, or None if it names none or several."""
    found = re.findall(r"probability\s+(\d+(?:\.\d+)?(?:/\d+)?)", str(text)) if text is not None else []
    if len(found) != 1:
        return None
    num, _, den = found[0].partition("/")
    return float(num) / (float(den) if den else 1.0)


def _register_states(text, value: float) -> bool:
    """Whether the register's prose for the graded probability names exactly this probability."""
    found = re.findall(r"probability\s+(\d+(?:\.\d+)?(?:/\d+)?)", str(text))
    if len(found) != 1:
        return False
    num, _, den = found[0].partition("/")
    return abs(float(num) / (float(den) if den else 1.0) - float(value)) < 1e-12
