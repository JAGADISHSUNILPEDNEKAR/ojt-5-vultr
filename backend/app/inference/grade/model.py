"""ResNet-18 with a 4-channel stem and one logit, defined in-repo.

Written out here rather than imported from torchvision for the same reason
``classification/model.py`` and ``brats/model.py`` are: the served backend
should not gain a dependency purely to reconstruct an architecture it already
has weights for. ``backend/requirements.txt`` carries ``torch`` and not
``torchvision``, and the container installs nothing else, so an import of
``torchvision.models.resnet18`` would work in development and fail in
production.

Module and parameter names match torchvision's ``resnet18`` exactly
(``layer3.1.conv2.weight``, ``layer2.0.downsample.1.running_var``, ...) so the
Stage B ``state_dict`` is a drop-in and ``load_state_dict(strict=True)``
succeeds without a key map. A test asserts the key set against the real
checkpoint contract.

Two deviations from stock ResNet-18, both from the pre-registration:

    conv1   accepts 4 channels [T1c, FLAIR, T2, mask] rather than 3
    fc      is Linear(512, 1) rather than Linear(512, 1000)

The ImageNet stem adaptation (mean-kernel initialisation for the mask channel,
rescaled by 3/4) belongs to TRAINING and is not reproduced here: this module
is always built with random weights and has the frozen Stage B state loaded
over it, so nothing it initialises survives into a prediction.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from app.inference.grade.config import GradeModelConfig


class BasicBlock(nn.Module):
    """Standard ResNet basic block: 3x3 -> BN -> ReLU -> 3x3 -> BN -> (+skip) -> ReLU."""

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


class GradeResNet18(nn.Module):
    """ResNet-18 trunk, 4-channel stem, single-logit head."""

    def __init__(self, config: GradeModelConfig) -> None:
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
        self.fc = nn.Linear(512, config.num_outputs)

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
        return self.fc(x)


def build_grade_resnet18(config: GradeModelConfig) -> GradeResNet18:
    """Construct the network with random weights.

    The service always calls this and then loads a frozen Stage B state_dict
    over it, so inference never downloads ImageNet weights and works on a
    host with no network access.
    """
    if config.architecture != "resnet18":
        raise ValueError(
            f"Only 'resnet18' is supported by this module, got {config.architecture!r}."
        )
    if config.num_outputs != 1:
        raise ValueError(
            "The WHO-grade head is a single logit for P(grade 4); "
            f"got num_outputs={config.num_outputs}."
        )
    return GradeResNet18(config)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
