"""The Phase 23 ResNet-18: four-channel stem, one logit, and its checkpoint.

Architecture and initialisation are fixed by
``docs/grade_resnet18_preregistration.md`` §9. This module implements that and
nothing else — it contains no training loop, no metric and no reference to a
validation score, so the network definition cannot drift towards a number.

Why ResNet-18 at all
--------------------
It is the pre-registered baseline architecture from
``docs/grade_training_plan.md``: about 11.7 M parameters against 298 training
patients, which is already a generous ratio. A deeper or wider network was
never in scope, and adding one after seeing a result would be a different
experiment.

The four-channel problem, and the exact rule used
------------------------------------------------
ImageNet's ``conv1`` is ``(64, 3, 7, 7)``. The input here is four channels,
``[T1c, FLAIR, T2, mask]``. Three ways to reconcile that are common and two of
them are quietly lossy: dropping a modality to fit three channels throws away
evidence, and duplicating one modality into the fourth slot inflates it
without saying so. Neither is used. The rule is::

    W_new[:, 0:3] = W_pretrained           # T1c <- R, FLAIR <- G, T2 <- B
    W_new[:, 3]   = W_pretrained.mean(1)   # mask <- mean of the RGB kernels
    W_new        *= 3 / 4

The mean-kernel initialisation hands the new mask channel the pretrained
filters' spatial structure — the Gabor-like edge and blob detectors ``conv1``
actually learns — rather than noise, which is what a fresh Kaiming draw would
give a channel whose job is to outline a region.

The ``3/4`` rescale exists because ``bn1`` immediately follows, and its
pretrained running mean and variance were estimated under three channels. Left
unscaled, four channels of comparable magnitude would feed ``bn1`` activations
roughly 4/3 too large on the first step. Scaling by ``3/4`` restores the
expected magnitude, so the pretrained normalisation statistics remain usable
for the first few steps rather than having to be relearned.

Both halves of the rule are arbitrary in the sense that another defensible rule
exists. What matters for the experiment is that this one was written down before
training and is applied unchanged; :func:`conv1_adaptation_contract` puts it in
the config artefact and a test pins the arithmetic.
"""

from __future__ import annotations

import pathlib

#: ImageNet channel semantics, recorded so the mapping to MRI is explicit
#: rather than implied by position.
IMAGENET_CHANNEL_ORDER = ("R", "G", "B")

#: The rescale factor of the conv1 adaptation: pretrained channels / new total.
CONV1_RESCALE_NUMERATOR = 3
CONV1_RESCALE_DENOMINATOR = 4

#: Which module prefixes each configuration trains. ``conv1`` is always
#: trainable: its mask kernel is newly initialised and has no pretrained value
#: worth preserving, so freezing it would freeze a guess.
TRAINABLE_SCOPES = {
    "all": None,
    "conv1_bn1_layer4_fc": ("conv1.", "bn1.", "layer4.", "fc."),
}


class ModelError(RuntimeError):
    """The network cannot be built as the pre-registration specifies."""


def adapt_conv1_weight(weight, in_channels: int = 4):
    """Widen a pretrained ``(out, 3, k, k)`` stem to ``in_channels``.

    Returns a new tensor; the input is not modified. ``in_channels == 3`` is a
    no-op copy, which is what makes the rule testable against the identity case.
    """
    import torch

    if weight.ndim != 4 or weight.shape[1] != len(IMAGENET_CHANNEL_ORDER):
        raise ModelError(
            f"expected a pretrained stem with {len(IMAGENET_CHANNEL_ORDER)} input "
            f"channels, got shape {tuple(weight.shape)}"
        )
    if in_channels < len(IMAGENET_CHANNEL_ORDER):
        raise ModelError(
            f"in_channels={in_channels} would discard an MRI modality; the "
            "specification is [T1c, FLAIR, T2, mask]"
        )

    pretrained = weight.detach().clone()
    out = torch.empty(
        (pretrained.shape[0], in_channels, *pretrained.shape[2:]),
        dtype=pretrained.dtype,
        device=pretrained.device,
    )
    out[:, : len(IMAGENET_CHANNEL_ORDER)] = pretrained
    extra = in_channels - len(IMAGENET_CHANNEL_ORDER)
    if extra:
        mean_kernel = pretrained.mean(dim=1, keepdim=True)
        out[:, len(IMAGENET_CHANNEL_ORDER) :] = mean_kernel.repeat(1, extra, 1, 1)
        out *= CONV1_RESCALE_NUMERATOR / in_channels
    return out


def conv1_adaptation_contract(in_channels: int = 4) -> dict:
    """The adaptation rule as data, for ``experiment_config.json``."""
    return {
        "pretrained_stem_shape": [64, 3, 7, 7],
        "adapted_stem_shape": [64, in_channels, 7, 7],
        "channel_mapping": {
            "0_t1c": "ImageNet R",
            "1_flair": "ImageNet G",
            "2_t2": "ImageNet B",
            "3_mask": "mean of the three pretrained RGB kernels",
        },
        "rescale": f"{CONV1_RESCALE_NUMERATOR}/{in_channels}",
        "rescale_reason": (
            "bn1's pretrained running statistics were estimated under three "
            "channels; the rescale keeps the magnitude entering bn1 unchanged"
        ),
        "modality_discarded": None,
        "modality_duplicated": None,
        "note": (
            "T1 is cached as channel 4 of the ROI cache and is not an input; "
            "that is the task specification, not a dropped modality"
        ),
    }


def build_resnet18(
    *,
    in_channels: int = 4,
    pretrained: bool = True,
    trainable_scope: str = "all",
    out_features: int = 1,
):
    """A ResNet-18 with a four-channel stem and a single-logit head.

    ``pretrained=False`` exists for tests and for the case where the ImageNet
    weights cannot be fetched; whichever happened is recorded by
    :func:`describe_model`, so a run cannot silently claim ImageNet
    initialisation it did not get.

    ``out_features`` defaults to 1 — the released binary grade head, which is
    what every caller before Phase 25 wants and gets without passing anything.
    Phase 25's exploratory 3-class experiment
    (``docs/grade_3class_exploratory_preregistration.md`` §4) passes 3. Nothing
    else about the network changes with it, which is the point: a difference in
    outcome between the two is attributable to the task rather than to the
    architecture.
    """
    import torch
    import torchvision

    if trainable_scope not in TRAINABLE_SCOPES:
        raise ModelError(
            f"unknown trainable scope {trainable_scope!r}; expected "
            f"{sorted(TRAINABLE_SCOPES)}"
        )

    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = torchvision.models.resnet18(weights=weights)

    stem = model.conv1
    adapted = adapt_conv1_weight(stem.weight.data, in_channels)
    model.conv1 = torch.nn.Conv2d(
        in_channels,
        stem.out_channels,
        kernel_size=stem.kernel_size,
        stride=stem.stride,
        padding=stem.padding,
        bias=stem.bias is not None,
    )
    with torch.no_grad():
        model.conv1.weight.copy_(adapted)

    if out_features < 1:
        raise ModelError(f"out_features must be >= 1; got {out_features}")
    model.fc = torch.nn.Linear(model.fc.in_features, out_features)

    prefixes = TRAINABLE_SCOPES[trainable_scope]
    if prefixes is not None:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(prefixes))
    return model


def describe_model(model, *, pretrained: bool, trainable_scope: str) -> dict:
    """Parameter counts and provenance, for the config artefact."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "architecture": "torchvision resnet18",
        "initialisation": (
            "ImageNet IMAGENET1K_V1, conv1 adapted to 4 channels"
            if pretrained
            else "random (torchvision default); ImageNet weights NOT used"
        ),
        "imagenet_initialised": bool(pretrained),
        "in_channels": model.conv1.in_channels,
        "input_channel_order": ["t1c", "flair", "t2", "mask"],
        "head": (
            "Linear(512, 1) -> BCEWithLogitsLoss -> sigmoid"
            if model.fc.out_features == 1
            else f"Linear(512, {model.fc.out_features}) -> CrossEntropyLoss -> softmax"
        ),
        "trainable_scope": trainable_scope,
        "parameters_total": int(total),
        "parameters_trainable": int(trainable),
        "parameters_frozen": int(total - trainable),
        "conv1_adaptation": conv1_adaptation_contract(model.conv1.in_channels),
    }


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------


def save_checkpoint(model, path: pathlib.Path, payload: dict) -> dict:
    """Write weights plus the contract needed to rebuild the same network.

    The contract travels with the weights on purpose: a bare ``state_dict``
    would not record that the stem takes four channels in the order
    ``[T1c, FLAIR, T2, mask]``, and a later reader loading it with a different
    order would get plausible-looking nonsense.
    """
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "contract": {
            "architecture": "resnet18",
            "in_channels": model.conv1.in_channels,
            "input_channel_order": ["t1c", "flair", "t2", "mask"],
            # Recorded so :func:`load_checkpoint` rebuilds the head it was
            # written from. A checkpoint predating Phase 25 carries no such key
            # and is read back as the single-logit head it is.
            "out_features": int(model.fc.out_features),
            "output": (
                "single logit for P(WHO CNS 2021 grade 4)"
                if model.fc.out_features == 1
                else (
                    f"{model.fc.out_features} logits -> softmax over WHO CNS "
                    "2021 grades [2, 3, 4]"
                )
            ),
            "mask_semantics": "binary whole tumour, segmentation > 0",
            "not_an_input": [
                "has_enhancing",
                "has_necrosis",
                "per-compartment masks",
                "t1",
            ],
            **payload,
        },
    }
    torch.save(record, path)
    return record["contract"]


def load_checkpoint(path: pathlib.Path, *, map_location="cpu"):
    """Rebuild the network from a checkpoint written by :func:`save_checkpoint`.

    The network is constructed **without** ImageNet weights and the checkpoint's
    own state is loaded over it, so loading never depends on a download and
    never silently mixes pretrained values into a restored model. ``strict=True``
    means a contract mismatch fails here rather than producing predictions.
    """
    import torch

    record = torch.load(path, map_location=map_location, weights_only=False)
    contract = record["contract"]
    if contract.get("input_channel_order") != ["t1c", "flair", "t2", "mask"]:
        raise ModelError(
            f"checkpoint channel order {contract.get('input_channel_order')!r} "
            "is not the specified [t1c, flair, t2, mask]"
        )
    model = build_resnet18(
        in_channels=int(contract["in_channels"]),
        pretrained=False,
        trainable_scope=contract.get("trainable_scope", "all"),
        out_features=int(contract.get("out_features", 1)),
    )
    model.load_state_dict(record["state_dict"], strict=True)
    model.eval()
    return model, contract


def predict_probabilities(model, batches, *, device=None):
    """Sigmoid of the logit for an iterable of ``(N, 4, H, W)`` float32 batches.

    ``eval()`` and ``no_grad()`` are set here rather than left to the caller:
    a forgotten ``eval()`` would let batch-norm update its running statistics
    from validation data, which is a leak that produces a *better* number and
    would be easy to miss.
    """
    import numpy as np
    import torch

    model.eval()
    out: list[np.ndarray] = []
    with torch.no_grad():
        for batch in batches:
            tensor = batch if torch.is_tensor(batch) else torch.from_numpy(batch)
            tensor = tensor.to(dtype=torch.float32)
            if device is not None:
                tensor = tensor.to(device)
            logits = model(tensor).reshape(-1)
            out.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float64)
