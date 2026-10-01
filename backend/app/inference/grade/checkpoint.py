"""Loading one frozen Stage B checkpoint, hash-gated.

Four things are checked, in this order, and any failure stops the load rather
than being worked around:

1. the file exists;
2. its bytes hash to the SHA-256 recorded when the model was frozen and
   reviewed;
3. the contract travelling inside it describes the locked model (ROI 1.75,
   epoch 8, role ``stage_b_final_model``, channel order
   ``[t1c, flair, t2, mask]``, the locked manifest);
4. its ``state_dict`` loads into the reconstructed network with
   ``strict=True``.

Regenerating, retraining or substituting a checkpoint that fails any of these
is never the remedy. The whole point of a frozen model is that the artifact
scored in ``docs/grade_resnet18_roi_v2_final_test_result.md`` is the artifact
that runs here; a file whose bytes differ is a different model, whatever it
is named.

The hash gate also precedes ``torch.load``, so an unexpected file is rejected
before it is deserialised. The load itself uses ``weights_only=True``.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from app.inference.grade.config import (
    EXPECTED_CHECKPOINT_CONTRACT,
    LOCKED_CHECKPOINT_SHA256,
    MODEL_INPUT_CHANNELS,
    GradeModelConfig,
)
from app.inference.grade.model import build_grade_resnet18, count_parameters

logger = logging.getLogger(__name__)

_HASH_CHUNK = 1 << 20


class GradeCheckpointError(RuntimeError):
    """A WHO-grade checkpoint is missing, altered, or not the locked model."""


@dataclass(frozen=True)
class GradeCheckpointInfo:
    """What was actually verified about one checkpoint. Measured, never assumed."""

    seed: int
    sha256: str
    #: 12-char prefix. This is what the API exposes; the full digest stays in
    #: the logs, because a client has no use for it and it is an exact
    #: fingerprint of a file on the server.
    sha256_12: str
    size_bytes: int
    contract: dict[str, Any]
    parameters: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_contract(contract: dict[str, Any], seed: int) -> None:
    expected = dict(EXPECTED_CHECKPOINT_CONTRACT)
    expected["seed"] = int(seed)
    mismatched = {
        key: {"expected": value, "found": contract.get(key)}
        for key, value in expected.items()
        if contract.get(key) != value
    }
    if mismatched:
        raise GradeCheckpointError(
            f"the checkpoint for seed {seed} carries a contract that is not "
            f"the Phase 24 lock: {mismatched}"
        )
    if list(contract.get("input_channel_order") or []) != list(MODEL_INPUT_CHANNELS):
        raise GradeCheckpointError(
            f"checkpoint channel order {contract.get('input_channel_order')!r} "
            f"is not the specified {list(MODEL_INPUT_CHANNELS)}"
        )


def load_grade_checkpoint(
    path: Path,
    seed: int,
    config: GradeModelConfig,
    *,
    device: torch.device,
    expected_sha256: str | None = None,
) -> tuple[torch.nn.Module, GradeCheckpointInfo]:
    """Build the network and load one hash-verified frozen checkpoint into it.

    ``expected_sha256`` overrides the locked digest for this seed. It exists
    for the test suite, which needs a software path over a synthetic
    checkpoint; the factory never passes it, and a test asserts that. In
    production the locked digest is the only accepted value.
    """
    path = Path(path)
    if not path.is_file():
        raise GradeCheckpointError(
            f"the frozen WHO-grade checkpoint for seed {seed} is not present: "
            f"{path}"
        )

    expected = expected_sha256 or LOCKED_CHECKPOINT_SHA256.get(int(seed))
    if not expected:
        raise GradeCheckpointError(
            f"seed {seed} is not one of the three locked WHO-grade seeds "
            f"{sorted(LOCKED_CHECKPOINT_SHA256)}; refusing to load it"
        )

    digest = sha256_file(path)
    if digest != expected:
        raise GradeCheckpointError(
            f"{path.name} hashes to {digest}, not the locked {expected}. This "
            "is not the reviewed model and it will not be loaded. Do not "
            "regenerate, retrain or overwrite it."
        )

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise GradeCheckpointError(
            f"{path.name} does not carry a 'state_dict'; it is not a Stage B "
            "WHO-grade checkpoint."
        )
    contract = payload.get("contract")
    if not isinstance(contract, dict):
        raise GradeCheckpointError(
            f"{path.name} carries no contract, so the channel order and ROI it "
            "was fitted under cannot be confirmed."
        )
    _verify_contract(contract, seed)

    model = build_grade_resnet18(config)
    try:
        model.load_state_dict(payload["state_dict"], strict=True)
    except Exception as exc:  # noqa: BLE001 - reported in full, never silently relaxed
        raise GradeCheckpointError(
            f"{path.name} does not fit the reconstructed 4-channel ResNet-18. "
            f"torch.load_state_dict(strict=True) reported:\n{exc}"
        ) from exc

    model.to(device)
    model.eval()
    # Inference only. Detaching the parameters makes "production never updates
    # the frozen weights" a property of the object rather than of the caller.
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    info = GradeCheckpointInfo(
        seed=int(seed),
        sha256=digest,
        sha256_12=digest[:12],
        size_bytes=path.stat().st_size,
        contract=dict(contract),
        parameters=count_parameters(model),
    )
    logger.info(
        "who_grade_checkpoint_loaded",
        extra={
            "seed": info.seed,
            # The full digest belongs in the operator log: it is the audit
            # record section 27 asks for, and it never leaves the server.
            "checkpoint_sha256": info.sha256,
            "parameters": info.parameters,
            "device": str(device),
        },
    )
    return model, info
