"""Optimiser and learning-rate schedule, ported from the training notebook §15.1–15.2.

The schedule needs the epoch budget explicitly: `epoch_budget` (D2) is
UNRESOLVED, so there is no default.
"""

from __future__ import annotations

import torch
from torch import nn

from ml.train.recipe import OPTIM, OptimRecipe


def build_optimizer(model: nn.Module, recipe: OptimRecipe = OPTIM) -> torch.optim.Optimizer:
    if recipe.optimizer != "adamw":
        raise ValueError(f"the recipe's optimizer is AdamW, got {recipe.optimizer!r}")
    return torch.optim.AdamW(model.parameters(), lr=recipe.learning_rate, weight_decay=recipe.weight_decay)


def polynomial_lr_factor(epoch: int, max_epochs: int, exponent: float) -> float:
    """nnU-Net-style poly decay: factor = (1 - epoch/max_epochs)^exponent, multiplied
    against the optimizer's base LR by LambdaLR. Clamped so the final epoch still
    yields a small positive factor, never exactly 0."""
    clamped_epoch = min(epoch, max_epochs - 1)
    return (1 - clamped_epoch / max_epochs) ** exponent


def build_lr_scheduler(optimizer: torch.optim.Optimizer, *, epochs: int, recipe: OptimRecipe = OPTIM):
    if recipe.lr_schedule != "polynomial":
        raise ValueError(f"the recipe's schedule is polynomial, got {recipe.lr_schedule!r}")
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError("epochs must be a positive integer: the epoch budget (D2) is decided in the run configuration")
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda epoch: polynomial_lr_factor(epoch, epochs, recipe.poly_lr_exponent))
