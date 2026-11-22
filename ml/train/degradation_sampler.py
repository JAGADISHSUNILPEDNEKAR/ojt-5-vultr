"""Training-time degradation for M2 and M3 (S10; work-plan item L-4; proposed, not approved).

For each training sample, starting from a case's cached **raw** crop, the sampler:
1. **Draws a plan** under the given combination rule: a graded degradation (S10a: family, level and sequence each
   uniform), a structural condition (S10b, M3 only: one of the three, uniform), or none.
2. **Graded:** pads the raw sequence back to the full grid, applies the same `degrade.apply_condition` that evaluation
   uses, crops back, and z-scores that sequence. Padding is exact, because everything outside the crop is background
   in all four sequences. The result equals `preprocess(apply_condition(raw))`, the test-time path (REG-10's C1), bit
   for bit.
3. **Structural:** acts on the normalised channels, with which it commutes.

Patch sampling, the baseline augmentation and sequence dropout (drawn last) stay in `ml.train.data.PatchDataset`.

**Nothing here decides an open question.** The probabilities, the combination rule and the training-time seeding are
keyword-only arguments with no defaults.
- `PatchDataset` builds a sampler only once `DegradationAugmentation.require_resolved` passes, and that needs:
  - S10 approved;
  - REG-10's key registered and approved;
  - a registered training-seed rule.
- The degradation parameters (S7) are the register's, read by `apply_condition` exactly as in evaluation.

**Combination rules** (REG-10 proposes C1 = "exclusive"):
- **exclusive:** one categorical draw per sample: graded with probability p; structural with q (M3 only); none with
  1 − p − q.
- **independent:** graded with probability p; then, independently, structural with q (M3 only), so both can occur.

**Training-seed rules:**
- **sample_stream:** each graded draw takes a fresh 63-bit seed from the sample's worker-seeded stream
  (`worker_seeding`), so a case gets a new realisation each time.
- **case_condition:** B4's `derive_seed(case_id, condition_id)`, so a case gets the same realisation of a condition
  every time, identical to evaluation's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from ml.augment import degrade
from ml.eval import protocol
from ml.train import recipe
from ml.train.sampler import COMBINATION_RULES, TRAINING_SEED_RULES, DegradationAugmentation

GRADED_FAMILIES = ("noise", "blur", "bias", "ghost")
GRADED_LEVELS = (1, 2, 3)
STRUCTURAL_CONDITIONS = ("swap__t2_flair", "swap__t1_t1ce", "contrast_absent__t1ce")
SEQUENCES = tuple(protocol.SEQUENCES)  # channel order: t1, t1ce, t2, flair (`ml.train.data.MODALITY_ORDER`)
_MAX_SEED = 2**63 - 1


class DegradationContractError(RuntimeError):
    """A degradation changed voxels outside the brain or the crop; the sample is refused, never used."""


@dataclass(frozen=True)
class Plan:
    """What one sample receives: a graded condition, a structural condition, both (independent rule only) or neither."""

    graded: str | None
    structural: str | None
    seed: int | None  # sample_stream: the graded draw's seed; case_condition: None (B4's seed is derived per case)


def graded_condition_id(family: str, sequence: str, level: int) -> str:
    return f"{family}__{sequence}__l{level}"


def _check_probability(name, value, *, allow_none: bool) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be given (no default)")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a number in [0, 1]")
    return float(value)


class DegradationSampler:
    """Draws and applies M2/M3 training-time degradations; every setting is explicit."""

    def __init__(self, *, arm: str, graded_probability: float, structural_probability: float | None,
                 combination_rule: str | None, seed_rule: str):
        if arm not in ("M2", "M3"):
            raise ValueError("degradation augmentation is for M2 and M3 only")
        if arm == "M2" and combination_rule is not None:
            raise ValueError("M2 has one draw only (graded or none): combination_rule must be None")
        if arm == "M3" and combination_rule not in COMBINATION_RULES:
            raise ValueError(f"combination_rule must be one of {COMBINATION_RULES}, given explicitly")
        if seed_rule not in TRAINING_SEED_RULES:
            raise ValueError(f"seed_rule must be one of {TRAINING_SEED_RULES}, given explicitly")
        p = _check_probability("graded_probability", graded_probability, allow_none=False)
        if p == 0:
            raise ValueError("graded_probability must be above 0 for M2 and M3")
        if arm == "M2":
            if structural_probability is not None:
                raise ValueError("M2 has no swap / contrast-absent augmentation: structural_probability must be None")
            q = 0.0
        else:
            q = _check_probability("structural_probability", structural_probability, allow_none=False)
        if arm == "M3" and combination_rule == "exclusive" and p + q > 1:
            raise ValueError("under the exclusive rule p + q cannot exceed 1")
        for cid in [graded_condition_id(f, s, lv) for f in GRADED_FAMILIES for s in SEQUENCES for lv in GRADED_LEVELS] + list(STRUCTURAL_CONDITIONS):
            if cid not in protocol.CONDITIONS_BY_ID:  # the sampler draws only conditions the protocol defines
                raise LookupError(f"condition {cid} is not in the protocol")
        self.arm, self.p, self.q, self.rule, self.seed_rule = arm, p, q, combination_rule, seed_rule

    @classmethod
    def from_augmentation(cls, augmentation: DegradationAugmentation, arm: str) -> "DegradationSampler":
        """The sampler a run configuration describes; refused while any S10 decision is open (`require_resolved`)."""
        augmentation.require_resolved(arm)
        return cls(arm=arm, graded_probability=augmentation.graded_probability,
                   structural_probability=augmentation.swap_contrast_absent_probability,
                   combination_rule=augmentation.combination_rule, seed_rule=augmentation.training_seed_rule)

    def describe(self) -> dict:
        return {"arm": self.arm, "graded_probability": self.p, "structural_probability": self.q if self.arm == "M3" else None,
                "combination_rule": self.rule, "seed_rule": self.seed_rule, "graded_families": list(GRADED_FAMILIES),
                "graded_levels": list(GRADED_LEVELS), "structural_conditions": list(STRUCTURAL_CONDITIONS)}

    # -- drawing -------------------------------------------------------------------------

    def _draw_graded(self, rng: np.random.RandomState) -> tuple[str, int | None]:
        family = GRADED_FAMILIES[rng.randint(len(GRADED_FAMILIES))]
        level = GRADED_LEVELS[rng.randint(len(GRADED_LEVELS))]
        sequence = SEQUENCES[rng.randint(len(SEQUENCES))]
        seed = int(rng.randint(0, _MAX_SEED, dtype=np.int64)) if self.seed_rule == "sample_stream" else None
        return graded_condition_id(family, sequence, level), seed

    def _draw_structural(self, rng: np.random.RandomState) -> str:
        return STRUCTURAL_CONDITIONS[rng.randint(len(STRUCTURAL_CONDITIONS))]

    def draw(self, rng: np.random.RandomState) -> Plan:
        """One plan from the sample's generator (the dataset's worker-seeded `RandomState`)."""
        graded = structural = seed = None
        if self.arm == "M2":
            if rng.random_sample() < self.p:
                graded, seed = self._draw_graded(rng)
        elif self.rule == "exclusive":
            u = rng.random_sample()
            if u < self.p:
                graded, seed = self._draw_graded(rng)
            elif u < self.p + self.q:
                structural = self._draw_structural(rng)
        else:
            if rng.random_sample() < self.p:
                graded, seed = self._draw_graded(rng)
            if rng.random_sample() < self.q:
                structural = self._draw_structural(rng)
        return Plan(graded, structural, seed)

    # -- applying -------------------------------------------------------------------------

    def apply(self, case: Mapping, case_id: str, plan: Plan) -> tuple[np.ndarray, dict]:
        """The normalised, cropped image for this plan, and a record of what was applied.

        `case` holds `raw_crop` (4, D, H, W, raw intensities, float32), `crop_bbox`, `original_shape` and `image`
        (the normalised crop of the same case, `ml.train.data.raw_crop_case`).
        """
        image = np.array(case["image"], dtype=np.float32, copy=True)
        record = {"graded": plan.graded, "structural": plan.structural, "seed": plan.seed, "seed_rule": self.seed_rule,
                  "n_foreground_nudged": 0}
        if plan.graded is not None:
            image, record = self._apply_graded(case, case_id, plan, image, record)
        if plan.structural is not None:
            image = apply_structural(image, plan.structural)
        return image, record

    def _apply_graded(self, case, case_id, plan, image, record):
        raw_crop = np.asarray(case["raw_crop"], dtype=np.float32)
        shape, bbox = tuple(case["original_shape"]), tuple(case["crop_bbox"])
        full = {}
        for i, seq in enumerate(SEQUENCES):
            vol = np.zeros(shape, dtype=np.float32)
            vol[bbox] = raw_crop[i]
            full[seq] = vol
        rng = np.random.default_rng(plan.seed) if self.seed_rule == "sample_stream" else None
        out, deg_record = degrade.apply_condition(full, plan.graded, case_id, rng=rng)
        sequence = protocol.CONDITIONS_BY_ID[plan.graded].sequence
        degraded = out[sequence]
        outside = degraded.copy()
        outside[bbox] = 0
        if outside.any():
            raise DegradationContractError(f"{plan.graded} changed voxels outside the crop; the sample is refused")
        crop = degraded[bbox]
        if not np.array_equal(crop != recipe.PREPROCESSING.background_value,
                              raw_crop[SEQUENCES.index(sequence)] != recipe.PREPROCESSING.background_value):
            raise DegradationContractError(f"{plan.graded} changed the brain mask; the sample is refused")
        from ml.train.data import foreground_zscore_normalize  # local import: data imports this module

        normalised, _, _ = foreground_zscore_normalize(crop, recipe.PREPROCESSING.background_value)
        image[SEQUENCES.index(sequence)] = normalised
        record = {**record, "seed": deg_record["seed"] if self.seed_rule == "case_condition" else plan.seed,
                  "n_foreground_nudged": int(deg_record.get("n_foreground_nudged", 0))}
        return image, record

    def __call__(self, case: Mapping, case_id: str, rng: np.random.RandomState) -> tuple[np.ndarray, dict]:
        return self.apply(case, case_id, self.draw(rng))


def apply_structural(image: np.ndarray, condition_id: str) -> np.ndarray:
    """A structural condition on normalised channels (it commutes with per-channel z-scoring); returns a copy."""
    if condition_id not in STRUCTURAL_CONDITIONS:
        raise ValueError(f"{condition_id} is not a structural training condition")
    cond = protocol.CONDITIONS_BY_ID[condition_id]
    out = np.array(image, copy=True)
    if cond.family == "contrast_absent":
        out[SEQUENCES.index("t1ce")] = out[SEQUENCES.index("t1")]
    else:
        a, b = (SEQUENCES.index(s) for s in cond.sequence.split("<->"))
        out[[a, b]] = out[[b, a]]
    return out
