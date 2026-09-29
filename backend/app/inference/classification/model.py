"""ResNet-18 for tumour-type classification, defined in-repo.

Written out here rather than imported from torchvision for the same reason
``brats/model.py`` defines UNet3D in-repo: the served backend should not gain
a dependency purely to reconstruct an architecture it already has weights for.
torchvision stays a TRAINING-only concern, and even there it is not needed —
``training/classification/train.py`` fetches the ImageNet state_dict straight
from download.pytorch.org and loads it through ``load_imagenet_weights``.

Module and parameter names are chosen to match torchvision's ``resnet18``
exactly (``layer3.1.conv2.weight``, ``layer2.0.downsample.1.running_var``, …)
so that state_dict is a drop-in.

Two deviations from stock ResNet-18, both recorded in
``ClassifierModelConfig`` and hashed into the compatibility fingerprint:

    conv1   accepts ``in_channels`` (2) rather than 3
    fc      is Dropout + Linear(512, num_classes) rather than Linear(512, 1000)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from app.inference.classification.config import ClassifierModelConfig


class BasicBlock(nn.Module):
    """Standard ResNet basic block: 3x3 → BN → ReLU → 3x3 → BN → (+skip) → ReLU."""

    expansion = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class TumourTypeResNet18(nn.Module):
    """ResNet-18 trunk with a 2-channel stem and a 3-way head."""

    def __init__(self, config: ClassifierModelConfig) -> None:
        super().__init__()
        self.config = config
        self.in_planes = 64

        self.conv1 = nn.Conv2d(
            config.in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, blocks=2, stride=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, stride=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=config.dropout)
        self.fc = nn.Linear(512, config.num_classes)

        self._initialise_weights()

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        downsample: nn.Module | None = None
        if stride != 1 or self.in_planes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [BasicBlock(self.in_planes, planes, stride, downsample)]
        self.in_planes = planes
        layers.extend(BasicBlock(self.in_planes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def _initialise_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(self.dropout(x))


def build_classifier(config: ClassifierModelConfig) -> TumourTypeResNet18:
    """Construct the network with random weights.

    The production service always calls this and then loads a trained
    state_dict over it. It never downloads ImageNet weights, so inference
    works on a host with no network access.
    """
    if config.architecture != "resnet18":
        raise ValueError(
            f"Only 'resnet18' is supported by this module, got {config.architecture!r}."
        )
    return TumourTypeResNet18(config)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_imagenet_weights(
    model: TumourTypeResNet18,
    state_dict: dict[str, torch.Tensor],
) -> dict[str, int]:
    """Initialise the trunk from a torchvision ImageNet ResNet-18 state_dict.

    TRAINING ONLY — 233 patients is far too few to train a ResNet from
    scratch, so the trunk starts from ImageNet features and is fine-tuned.

    Two layers cannot be copied directly and are handled explicitly:

    ``conv1``  ImageNet's stem takes 3 channels, this one takes 2. Each target
               channel is seeded with the mean of the RGB filters, rescaled by
               3/in_channels so the layer's output magnitude is preserved
               rather than dropping by a third.
    ``fc``     1000 ImageNet classes vs 3 tumour types — left at its random
               initialisation.

    Returns a count of what was copied, so the caller can assert the transfer
    actually happened instead of trusting a silent ``strict=False``.
    """
    target = model.state_dict()
    copied = 0
    skipped: list[str] = []

    for key, value in state_dict.items():
        if key not in target:
            skipped.append(key)
            continue
        if key == "conv1.weight":
            in_channels = model.config.in_channels
            rgb_mean = value.mean(dim=1, keepdim=True)  # (64, 1, 7, 7)
            adapted = rgb_mean.repeat(1, in_channels, 1, 1) * (3.0 / in_channels)
            if adapted.shape != target[key].shape:
                skipped.append(key)
                continue
            target[key] = adapted
            copied += 1
            continue
        if value.shape != target[key].shape:
            skipped.append(key)  # fc.weight / fc.bias land here by design
            continue
        target[key] = value
        copied += 1

    model.load_state_dict(target, strict=True)
    return {"copied": copied, "skipped": len(skipped), "total_source": len(state_dict)}
