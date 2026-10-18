"""Run configuration: one per training run, hashed, with its protocol dependencies (RRD MR-10, RP-06).

A run is `development` (allowed with any protocol state and labelled so) or
`confirmatory`. A confirmatory configuration is refused while any protocol
parameter the arm depends on is not APPROVED, while the epoch budget is unset,
while its seed is not a planned seed, or while an arm's open decisions (S10)
are unresolved. Nothing open is defaulted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ml.eval import protocol
from ml.train import recipe
from ml.train.runtime import config_sha256
from ml.train.sampler import DegradationAugmentation

ARMS = ("M0", "M1", "M2", "M3")
PURPOSES = ("development", "confirmatory")
PLANNED_SEEDS = {"M0": (0, 1, 2), "M1": (0,), "M2": (0,), "M3": (0, 1, 2)}  # `training_seeds` (B5, PROPOSED)

_COMMON = ("checkpoint_selection", "epoch_budget", "training_seeds", "worker_seeding", "validation_split",
           "holdout_algorithm", "locked_test_list", "test_access_control")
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
        out = [f"{k} is {protocol.review_status(k)}" for k in self.dependencies() if protocol.review_status(k) != "APPROVED"]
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
