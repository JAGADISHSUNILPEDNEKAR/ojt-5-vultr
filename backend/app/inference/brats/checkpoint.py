"""Checkpoint loading for the trained 3D U-Net.

The notebook writes checkpoints through `save_checkpoint` (Section 15.4) as a
dict payload:

    {
        "model_state_dict":     ...,
        "optimizer_state_dict": ...,
        "scaler_state_dict":    ...,
        "epoch":                int,
        "global_step":          int,
        "best_val_metric":      float | None,
        "compat_fingerprint":   str,
        "torch_rng_state":      ...,
        "numpy_rng_state":      ...,
        "saved_at":             isoformat str,
    }

A later notebook export writes a slimmer payload that carries no fingerprint
but records its configuration explicitly:

    {
        "model_state_dict": ...,
        "model_config":     {<ModelConfig fields>},
        "epoch":            int,
        "proxy_val_dice":   float,
        "inference":        {modality_order, patch_size, sliding_window_overlap,
                             gaussian_sigma_scale, cc_min_voxels, normalization,
                             crop_to_foreground, crop_margin_voxels,
                             orientation, internal_to_raw_labels},
    }

For that format the embedded configuration is compared field-for-field
against the service's own; the checkpoint is reported as
`embedded_config_verified`, never as `fingerprint_verified`, and no
fingerprint is derived for it.

A bare `model.state_dict()` and the common `{"state_dict": ...}` wrapper are
also accepted, because a checkpoint may reasonably be re-exported in either
form. Every other shape is rejected loudly.

Nothing in this module hides an incompatibility: the state dict is always
loaded with `strict=True`, and a compatibility-fingerprint mismatch is an
error by default.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from app.inference.brats.config import (
    LABEL_MAP_INTERNAL_TO_RAW,
    MODALITY_ORDER,
    BratsInferenceConfig,
    checkpoint_compat_fingerprint,
)

logger = logging.getLogger(__name__)


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is missing, unreadable, or incompatible."""


@dataclass(frozen=True)
class CheckpointInfo:
    """Provenance read out of the checkpoint file itself. Never invented."""

    path: Path
    sha256_12: str
    size_bytes: int
    format: str
    epoch: int | None = None
    global_step: int | None = None
    best_val_metric: float | None = None
    val_metric_key: str | None = None
    """Payload key `best_val_metric` was read from ('best_val_metric' or
    'proxy_val_dice'), so the number is never shown without its origin."""
    compat_fingerprint: str | None = None
    saved_at: str | None = None
    fingerprint_verified: bool = False
    embedded_config_verified: bool = False
    """True only when the payload carries both a `model_config` and an
    `inference` block and every field in them matches the service config.
    Independent of `fingerprint_verified`: it is a different check."""
    synthetic_fixture: bool = False
    """True when the file self-identifies as a randomly-initialized test
    fixture (written by scripts/make_synthetic_checkpoint.py), so results
    derived from it can never be presented as trained-model output."""


def file_digest_12(path: Path) -> str:
    """Stable 12-hex-character identifier for a checkpoint file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def _load_payload(path: Path, device: torch.device) -> Any:
    """Read the checkpoint, preferring the safe `weights_only=True` path.

    The notebook's payload carries a NumPy RNG state, which `weights_only=True`
    refuses to unpickle. Falling back is safe here specifically because the
    checkpoint is operator-supplied through MODEL_PATH — it is never a file an
    API client can upload — but the fallback is logged rather than silent.
    """
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception as safe_exc:  # noqa: BLE001 - reason is reported below
        logger.info(
            "checkpoint_weights_only_load_failed_retrying",
            extra={"checkpoint": path.name, "reason": type(safe_exc).__name__},
        )
        try:
            return torch.load(path, map_location=device, weights_only=False)
        except Exception as exc:  # noqa: BLE001 - re-raised as CheckpointError
            raise CheckpointError(
                f"Checkpoint at '{path.name}' could not be deserialized by "
                f"torch.load ({type(exc).__name__}: {exc}). The file is missing, "
                f"truncated, or not a PyTorch checkpoint."
            ) from exc


def _extract_state_dict(payload: Any, path: Path) -> tuple[dict[str, Any], str]:
    """Return (state_dict, detected format label)."""
    if not isinstance(payload, dict):
        raise CheckpointError(
            f"Checkpoint at '{path.name}' deserialized to "
            f"{type(payload).__name__}, not a dict. Expected either a training "
            f"payload containing 'model_state_dict' or a bare state_dict."
        )

    for key in ("model_state_dict", "state_dict"):
        candidate = payload.get(key)
        if isinstance(candidate, dict):
            return candidate, key

    # A bare `model.state_dict()`: every value is a tensor.
    if payload and all(isinstance(v, torch.Tensor) for v in payload.values()):
        return payload, "bare_state_dict"

    raise CheckpointError(
        f"Checkpoint at '{path.name}' is a dict but contains no recognizable "
        f"model weights. Expected a 'model_state_dict' key (the format written "
        f"by the training notebook), a 'state_dict' key, or a bare state_dict. "
        f"Top-level keys present: {sorted(str(k) for k in payload)[:12]}"
    )


# Payload keys that may hold the training-time validation metric, in order of
# preference. Older notebook payloads write `best_val_metric`; the later export
# writes `proxy_val_dice`.
_VAL_METRIC_KEYS: tuple[str, ...] = ("best_val_metric", "proxy_val_dice")


def _expected_inference_block(config: BratsInferenceConfig) -> dict[str, Any]:
    """The service's config expressed in the export's `inference` vocabulary."""
    return {
        "modality_order": list(MODALITY_ORDER),
        "patch_size": list(config.patch.selected_size),
        "sliding_window_overlap": config.patch.sliding_window_overlap,
        "gaussian_sigma_scale": config.patch.gaussian_sigma_scale,
        "cc_min_voxels": config.postprocessing.connected_component_min_voxels,
        "normalization": config.preprocessing.normalize_mode,
        "crop_to_foreground": config.preprocessing.crop_to_foreground,
        "crop_margin_voxels": config.preprocessing.crop_margin_voxels,
        "orientation": list(config.preprocessing.canonical_orientation),
        "internal_to_raw_labels": {
            str(k): v for k, v in LABEL_MAP_INTERNAL_TO_RAW.items()
        },
    }


def _normalize(value: Any) -> Any:
    """Make tuples/lists and int/str dict keys compare structurally."""
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _normalize(v) for k, v in value.items()}
    return value


def _embedded_config_mismatches(
    payload: dict[str, Any], config: BratsInferenceConfig
) -> tuple[list[str], bool]:
    """Compare the payload's `model_config` / `inference` blocks to `config`.

    Returns (mismatch descriptions, whether both blocks were present). A key
    the service does not know how to check is a mismatch, not a pass: an
    unverifiable setting is never assumed to agree.
    """
    mismatches: list[str] = []
    blocks = (
        ("model_config", _normalize(asdict(config.model))),
        ("inference", _normalize(_expected_inference_block(config))),
    )
    present = 0
    for block_name, expected in blocks:
        stored = payload.get(block_name)
        if stored is None:
            continue
        if not isinstance(stored, dict):
            mismatches.append(f"{block_name}: not a dict ({type(stored).__name__})")
            continue
        present += 1
        stored = _normalize(stored)
        for key in sorted(set(expected) | set(stored)):
            if key not in stored:
                mismatches.append(f"{block_name}.{key}: absent from checkpoint")
            elif key not in expected:
                mismatches.append(
                    f"{block_name}.{key}: {stored[key]!r} is not a setting this "
                    f"service can verify"
                )
            elif stored[key] != expected[key]:
                mismatches.append(
                    f"{block_name}.{key}: checkpoint {stored[key]!r} != "
                    f"service {expected[key]!r}"
                )
    return mismatches, present == len(blocks)


def _describe_load_failure(exc: Exception, path: Path) -> str:
    return (
        f"Checkpoint at '{path.name}' does not match the reconstructed UNet3D "
        f"architecture. The weights were NOT loaded — inference with a partially "
        f"initialized network would silently produce meaningless segmentations.\n"
        f"torch.load_state_dict(strict=True) reported:\n{exc}"
    )


def load_brats_checkpoint(
    path: Path,
    model: nn.Module,
    config: BratsInferenceConfig,
    *,
    device: torch.device,
    strict_fingerprint: bool = True,
) -> CheckpointInfo:
    """Load trained weights into `model` in place.

    Raises `CheckpointError` — never returns a partially loaded model — when
    the file is missing or corrupt, when the checkpoint was written under a
    different model/patch/preprocessing configuration, or when the state dict
    does not match the architecture key-for-key and shape-for-shape.
    """
    if not path.is_file():
        raise CheckpointError(
            f"No checkpoint file at '{path}'. Set MODEL_PATH to the trained "
            f"checkpoint exported by the notebook (best_model.pth), or run with "
            f"INFERENCE_BACKEND=mock."
        )

    payload = _load_payload(path, device)
    state_dict, detected_format = _extract_state_dict(payload, path)

    stored_fingerprint = (
        payload.get("compat_fingerprint") if isinstance(payload, dict) else None
    )
    expected_fingerprint = checkpoint_compat_fingerprint(config)
    fingerprint_verified = False

    if isinstance(stored_fingerprint, str):
        if stored_fingerprint == expected_fingerprint:
            fingerprint_verified = True
        elif strict_fingerprint:
            raise CheckpointError(
                f"Checkpoint at '{path.name}' was saved under a different "
                f"model/patch/preprocessing configuration than this service "
                f"reconstructs (checkpoint fingerprint {stored_fingerprint!r}, "
                f"service fingerprint {expected_fingerprint!r}). Refusing to load: "
                f"the weights may fit the layer shapes while the preprocessing "
                f"they were trained against no longer matches. Reconcile "
                f"app/inference/brats/config.py with the notebook's CONFIG, or "
                f"set INFERENCE_STRICT_FINGERPRINT=false if the difference is "
                f"understood and intentional."
            )
        else:
            logger.warning(
                "checkpoint_fingerprint_mismatch_allowed",
                extra={
                    "checkpoint": path.name,
                    "checkpoint_fingerprint": stored_fingerprint,
                    "service_fingerprint": expected_fingerprint,
                },
            )
    else:
        logger.warning(
            "checkpoint_fingerprint_absent",
            extra={"checkpoint": path.name, "format": detected_format},
        )

    embedded_config_verified = False
    if isinstance(payload, dict) and (
        "model_config" in payload or "inference" in payload
    ):
        mismatches, complete = _embedded_config_mismatches(payload, config)
        if mismatches and strict_fingerprint:
            raise CheckpointError(
                f"Checkpoint at '{path.name}' records a model/inference "
                f"configuration that differs from the one this service "
                f"reconstructs. Refusing to load: the weights may fit the layer "
                f"shapes while the configuration they were trained and exported "
                f"under does not match.\n  " + "\n  ".join(mismatches) + "\n"
                f"Reconcile app/inference/brats/config.py with the notebook, or "
                f"set INFERENCE_STRICT_FINGERPRINT=false if the difference is "
                f"understood and intentional."
            )
        if mismatches:
            logger.warning(
                "checkpoint_embedded_config_mismatch_allowed",
                extra={"checkpoint": path.name, "mismatches": mismatches},
            )
        embedded_config_verified = complete and not mismatches

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise CheckpointError(_describe_load_failure(exc, path)) from exc

    def _maybe(key: str) -> Any:
        value = payload.get(key) if isinstance(payload, dict) else None
        return value

    epoch = _maybe("epoch")
    global_step = _maybe("global_step")
    val_metric_key = next(
        (
            key
            for key in _VAL_METRIC_KEYS
            if isinstance(_maybe(key), (int, float))
            and not isinstance(_maybe(key), bool)
        ),
        None,
    )
    best_val_metric = _maybe(val_metric_key) if val_metric_key else None
    saved_at = _maybe("saved_at")

    info = CheckpointInfo(
        path=path,
        sha256_12=file_digest_12(path),
        size_bytes=path.stat().st_size,
        format=detected_format,
        epoch=int(epoch) if isinstance(epoch, (int, float)) else None,
        global_step=int(global_step) if isinstance(global_step, (int, float)) else None,
        best_val_metric=float(best_val_metric)
        if best_val_metric is not None
        else None,
        val_metric_key=val_metric_key,
        compat_fingerprint=stored_fingerprint
        if isinstance(stored_fingerprint, str)
        else None,
        saved_at=str(saved_at) if saved_at is not None else None,
        fingerprint_verified=fingerprint_verified,
        embedded_config_verified=embedded_config_verified,
        synthetic_fixture=bool(payload.get("synthetic_fixture", False))
        if isinstance(payload, dict)
        else False,
    )
    logger.info(
        "checkpoint_loaded",
        extra={
            "checkpoint": path.name,
            "checkpoint_id": info.sha256_12,
            "format": detected_format,
            "epoch": info.epoch,
            "fingerprint_verified": fingerprint_verified,
            "embedded_config_verified": embedded_config_verified,
        },
    )
    return info
