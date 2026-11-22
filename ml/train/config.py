"""Run configuration: one per training run, hashed, with its protocol dependencies (RRD MR-10, RP-06).

A run is `development` (allowed with any protocol state and labelled so) or
`confirmatory`. A confirmatory configuration is refused while any protocol
parameter the arm depends on is not APPROVED, while the epoch budget is unset,
while its seed is not a planned seed, or while an arm's open decisions (S10)
are unresolved. Nothing open is defaulted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

from ml.eval import protocol
from ml.train import recipe
from ml.train.runtime import config_sha256
from ml.train.sampler import DegradationAugmentation

ARMS = ("M0", "M1", "M2", "M3")
PURPOSES = ("development", "confirmatory")
PLANNED_SEEDS = {"M0": (0, 1, 2), "M1": (0,), "M2": (0,), "M3": (0, 1, 2)}  # `training_seeds` (B5; APPROVED as REG-2, 2026-10-30)

_POLICIES = ("training_recipe", "run_invalidation_criteria", "retry_policy", "compute_logging", "artifact_retention")  # REG-6, REG-5a to 5d (CODE-2 v3)
_COMMON = ("checkpoint_selection", "epoch_budget", "training_seeds", "worker_seeding", "validation_split",
           "holdout_algorithm", "locked_test_list", "test_access_control") + _POLICIES
_DROPOUT = ("sequence_dropout_p", "sequence_dropout_unit")
_DEGRADATION = ("degradation_aug_probability", "degradation_order", "degradation_seed", "noise_model", "noise_sigma_x_brain_sd",
                "blur_slice_downsample_factor", "blur_axis", "blur_method", "bias_field_peak_swing", "bias_field_swing_definition",
                "bias_field_order", "ghosting_axis", "ghosting_period", "ghosting_restore_halfwidth", "ghosting_intensity")
_M3_ONLY = ("m3_includes_swap_and_contrast_absent_aug", "m3_swap_contrast_absent_aug_probability", "absent_definition")
ARM_DEPENDENCIES = {
    "M0": _COMMON,
    "M1": _COMMON + _DROPOUT,
    "M2": _COMMON + _DEGRADATION,
    "M3": _COMMON + _DROPOUT + _DEGRADATION + _M3_ONLY,
}


def recipe_sha256() -> str:
    """REG-6's identity of the training recipe: recipe.as_dict() as canonical JSON, hashed."""
    return hashlib.sha256(json.dumps(recipe.as_dict(), sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _is_approved(p) -> bool:
    return p is not None and p.status in protocol.REVIEW_LABELS and p.review_status == "APPROVED"


def _approved_value_blockers(config) -> list[str]:
    """Checks on approved values (CODE-2 v3): the epoch budget, the training seeds and the recipe."""
    out = []
    budget = protocol.PARAMS_BY_KEY.get("epoch_budget")
    if _is_approved(budget) and budget.value is not None:
        if isinstance(budget.value, bool) or not isinstance(budget.value, int) or budget.value < 1:
            out.append("epoch_budget is approved but is not a positive whole number")
        elif config.epochs is not None and config.epochs != budget.value:
            out.append(f"epochs {config.epochs} is not the approved epoch budget ({budget.value})")
    seeds = protocol.PARAMS_BY_KEY.get("training_seeds")
    if _is_approved(seeds) and seeds.value is not None:
        if not isinstance(seeds.value, (tuple, list)) or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds.value):
            out.append("training_seeds is approved but is not a list of whole numbers")
        elif config.seed not in seeds.value:
            out.append(f"seed {config.seed} is not in the approved training_seeds {tuple(seeds.value)}")
    approved_recipe = protocol.PARAMS_BY_KEY.get("training_recipe")
    if _is_approved(approved_recipe) and approved_recipe.value is not None and recipe_sha256() not in str(approved_recipe.value):
        out.append("the code's training recipe is not the approved training_recipe (REG-6)")
    return out


class ConfirmatoryBlocked(RuntimeError):
    """A confirmatory run was requested while protocol decisions it needs are open."""


@dataclass(frozen=True)
class RunConfig:
    arm: str
    seed: int
    purpose: str
    epochs: int | None = None  # `epoch_budget` (D2, UNRESOLVED): no default
    degradation: DegradationAugmentation = field(default_factory=DegradationAugmentation)

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"unknown arm {self.arm!r}; expected one of {ARMS}")
        if self.purpose not in PURPOSES:
            raise ValueError(f"purpose must be one of {PURPOSES}")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("seed must be an integer")
        if self.epochs is not None and (not isinstance(self.epochs, int) or isinstance(self.epochs, bool) or self.epochs < 1):
            raise ValueError("epochs must be a positive integer or None (undecided)")

    def dependencies(self) -> tuple[str, ...]:
        return ARM_DEPENDENCIES[self.arm]

    def blockers(self) -> list[str]:
        """Everything that stops this configuration from being confirmatory, in words."""
        out = []
        for k in self.dependencies():
            p = protocol.PARAMS_BY_KEY.get(k)
            if p is None:
                out.append(f"{k} is not in the register")
            elif p.status not in protocol.REVIEW_LABELS:
                out.append(f"{k} has an invalid status {p.status!r}")
            elif p.review_status != "APPROVED":
                out.append(f"{k} is {p.review_status}")
            elif p.value is None:
                out.append(f"{k} is approved without a value")
        out += _approved_value_blockers(self)
        if self.epochs is None:
            out.append("epochs not set (epoch_budget, D2)")
        if self.seed not in PLANNED_SEEDS[self.arm]:
            out.append(f"seed {self.seed} is not a planned seed for {self.arm} {PLANNED_SEEDS[self.arm]}")
        return out + self.degradation.blockers(self.arm)

    def require_confirmatory_ready(self) -> None:
        if self.purpose == "confirmatory":
            missing = self.blockers()
            if missing:
                raise ConfirmatoryBlocked(f"{self.arm} seed {self.seed} cannot run as confirmatory: " + "; ".join(missing))

    def as_dict(self) -> dict:
        deps = {}
        for k in self.dependencies():
            p = protocol.PARAMS_BY_KEY[k]
            deps[k] = {"status": p.review_status, "value": p.value}
        return {"arm": self.arm, "seed": self.seed, "purpose": self.purpose, "epochs": self.epochs,
                "degradation": asdict(self.degradation), "recipe": recipe.as_dict(),
                "protocol": {"version": protocol.PROTOCOL_VERSION, "register_sha256": protocol.register_sha256(), "dependencies": deps}}

    def sha256(self) -> str:
        return config_sha256(self.as_dict())
