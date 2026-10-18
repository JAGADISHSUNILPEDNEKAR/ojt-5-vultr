"""The training loss, ported verbatim from the training notebook §13.1.

L = cross-entropy + mean over the foreground classes of the soft Dice loss
(draft §III-A). Background is excluded from the Dice mean.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def soft_dice_loss_foreground_mean(logits: torch.Tensor, targets: torch.Tensor,
                                    num_classes: int, eps: float = 1e-6) -> torch.Tensor:
    """logits: (B,C,D,H,W); targets: (B,D,H,W) internal-ID long tensor.
    Background (class 0) is deliberately excluded from the mean — including it lets the
    loss get credit for the trivially easy background class and dilutes the tumor
    gradient signal (master-prompt Phase 10 warning)."""
    probs = F.softmax(logits, dim=1)
    targets_onehot = F.one_hot(targets, num_classes=num_classes).permute(0, 4, 1, 2, 3).float()
    dice_losses = []
    for c in range(1, num_classes):
        p, t = probs[:, c], targets_onehot[:, c]
        intersection = (p * t).sum(dim=(1, 2, 3))
        denom = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3))
        dice = (2 * intersection + eps) / (denom + eps)
        dice_losses.append(1 - dice.mean())
    return torch.stack(dice_losses).mean()


class CompoundLoss(nn.Module):
    """L = L_CE + mean_{c in foreground}(L_Dice^c) — PRD Document 4 §10.3."""
    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets)
        dice = soft_dice_loss_foreground_mean(logits, targets, self.num_classes)
        return ce + dice, {"ce": ce.item(), "dice": dice.item()}
