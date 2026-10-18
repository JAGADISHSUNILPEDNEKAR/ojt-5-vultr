"""The 3D U-Net, ported verbatim from the training notebook §12.2–12.3.

Only the configuration type changed (`ml.train.recipe.ModelConfig`). The module
tree, and so the `state_dict` keys, is the notebook's: the legacy checkpoint
loads strictly, and `tests/test_train_model.py` checks the forward pass against
the independent transcription in `backend/scripts/notebook_reference.py`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ml.train.recipe import ModelConfig


class ConvBlock3D(nn.Module):
    """Two 3x3x3 convs, each -> InstanceNorm3d -> LeakyReLU (PRD TRD §10.3)."""
    def __init__(self, in_channels: int, out_channels: int, negative_slope: float = 0.01):
        super().__init__()
        self.block = nn.Sequential(
            # bias=False: InstanceNorm3d immediately re-centers each channel per-sample,
            # so a preceding conv bias is a no-op — confirmed empirically (Assumption 3).
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down3D(nn.Module):
    """Strided-conv downsampling by 2x (PRD LLD: strided conv, not max-pool)."""
    def __init__(self, channels: int):
        super().__init__()
        self.down = nn.Conv3d(channels, channels, kernel_size=2, stride=2)

    def forward(self, x):
        return self.down(x)


class Up3D(nn.Module):
    """Upsample 2x (transposed conv or trilinear+conv — both PRD-permitted), concat the
    matching encoder skip, then a ConvBlock3D."""
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int,
                 mode: str = "transposed_conv", negative_slope: float = 0.01):
        super().__init__()
        if mode == "transposed_conv":
            self.up = nn.ConvTranspose3d(in_channels, in_channels, kernel_size=2, stride=2)
        elif mode == "trilinear":
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
                nn.Conv3d(in_channels, in_channels, kernel_size=1),
            )
        else:
            raise ValueError(f"Unknown upsample_mode: {mode}")
        self.conv = ConvBlock3D(in_channels + skip_channels, out_channels, negative_slope)

    def forward(self, x, skip):
        x = self.up(x)
        # Guard against odd-dimension off-by-ones (not expected at CONFIG.patch sizes,
        # which all divide evenly by 2^(num_stages-1), but kept for robustness).
        diff = [skip.shape[i] - x.shape[i] for i in (2, 3, 4)]
        if any(diff):
            x = F.pad(x, [diff[2] // 2, diff[2] - diff[2] // 2,
                          diff[1] // 2, diff[1] - diff[1] // 2,
                          diff[0] // 2, diff[0] - diff[0] // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class UNet3D(nn.Module):
    """Custom 3D U-Net — NOT the official nnU-Net framework (ADR-001). Every dimension
    (stages, channel width, up/down mode) is read from ModelConfig."""
    def __init__(self, config: ModelConfig):
        super().__init__()
        channels = [min(config.base_channels * (2 ** i), config.max_channels) for i in range(config.num_stages)]
        self.channels = channels

        self.encoder_blocks, self.downs = nn.ModuleList(), nn.ModuleList()
        in_ch = config.in_channels
        for i, ch in enumerate(channels):
            self.encoder_blocks.append(ConvBlock3D(in_ch, ch, config.negative_slope))
            if i < len(channels) - 1:
                self.downs.append(Down3D(ch))
            in_ch = ch

        self.decoder_blocks = nn.ModuleList([
            Up3D(channels[i], channels[i - 1], channels[i - 1], config.upsample_mode, config.negative_slope)
            for i in range(len(channels) - 1, 0, -1)
        ])
        self.final_conv = nn.Conv3d(channels[0], config.num_classes, kernel_size=1)

    def forward(self, x):
        skips = []
        for i, enc_block in enumerate(self.encoder_blocks):
            x = enc_block(x)
            if i < len(self.encoder_blocks) - 1:
                skips.append(x)
                x = self.downs[i](x)
        for dec_block, skip in zip(self.decoder_blocks, reversed(skips)):
            x = dec_block(x, skip)
        return self.final_conv(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
