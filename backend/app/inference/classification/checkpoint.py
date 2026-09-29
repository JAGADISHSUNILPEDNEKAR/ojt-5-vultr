"""Checkpoint loading for the tumour-type classifier.

The classifier checkpoint is written by ``training/classification/train.py``
in one format, ``tumour-type-classifier-v1``, which is fully self-describing:

    {
        "format":                "tumour-type-classifier-v1",
        "model_state_dict":      ...,
        "compat_fingerprint":    str,
        "class_keys":            ["meningioma", "glioma", "pituitary"],
        "config":                {"model": ..., "roi": ..., "inference": ...},
        "model_version":         str,
        "dataset_version":       str,
        "dataset_doi":           str,
        "dataset_license":       str,
        "preprocessing_version": str,
        "label_mapping_version": str,
        "epoch":                 int,
        "best_val_macro_f1":     float,
        "val_metrics":           {...},
        "test_metrics":          {...},
        "training_config":       {...},
        "saved_at":              isoformat str,
    }

Unlike the BraTS loader this module accepts no legacy shapes and no bare
state_dict: both ends of this pipeline are in this repository, so a file that
does not carry its own label mapping and fingerprint is a file whose
predictions could be silently mislabelled. That is refused.

Three things are checked before any weight is loaded, and each is fatal:

    class_keys            must equal the service's ordering exactly, or
                          "glioma" in the checkpoint could be read as
                          "meningioma" by the service
    compat_fingerprint    must equal the fingerprint the service derives
                          (may be downgraded to a warning via
                          CLASSIFIER_STRICT_FINGERPRINT=false)
    state_dict            always loaded with strict=True, never relaxed
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from app.inference.classification.config import (
    CLASS_KEYS,
    ClassificationConfig,
    classifier_compat_fingerprint,
)

logger = logging.getLogger(__name__)

CHECKPOINT_FORMAT = "tumour-type-classifier-v1"


class ClassifierCheckpointError(RuntimeError):
    """The classifier checkpoint is missing, unreadable, or incompatible."""


@dataclass(frozen=True)
class ClassifierCheckpointInfo:
    """Provenance read out of the checkpoint file. Never invented."""

    path: Path
    sha256_12: str
    size_bytes: int
    format: str
    class_keys: tuple[str, ...]
    compat_fingerprint: str | None = None
    fingerprint_verified: bool = False
    model_version: str | None = None
    dataset_version: str | None = None
    dataset_doi: str | None = None
    dataset_license: str | None = None
    preprocessing_version: str | None = None
    label_mapping_version: str | None = None
    epoch: int | None = None
    saved_at: str | None = None
    best_val_macro_f1: float | None = None
    val_metrics: dict[str, Any] | None = None
    test_metrics: dict[str, Any] | None = None
    val_metrics_by_patient: dict[str, Any] | None = None
    test_metrics_by_patient: dict[str, Any] | None = None
    training_config: dict[str, Any] | None = None
    synthetic_fixture: bool = False
    """True when the file self-identifies as a randomly-initialised test
    fixture. Such a file is REFUSED unless the caller explicitly opts in, so a
    fixture's meaningless probabilities can never reach the UI looking like a
    prediction. Only the test suite opts in; the factory never does."""


def file_digest_12(path: Path) -> str:
    """Stable 12-hex-character identifier for a checkpoint file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def load_classifier_checkpoint(
    path: Path,
    model: nn.Module,
    config: ClassificationConfig,
    *,
    device: torch.device,
    strict_fingerprint: bool = True,
    allow_synthetic_fixture: bool = False,
) -> ClassifierCheckpointInfo:
    """Load the checkpoint into ``model``. Raises on any incompatibility.

    ``allow_synthetic_fixture`` exists for the test suite alone. A synthetic
    segmentation is a visibly geometric shape; a synthetic "Glioma - 94%" is
    indistinguishable from a real prediction on screen, so a fixture
    checkpoint is refused on the production path rather than flagged.
    """
    path = Path(path)
    if not path.is_file():
        raise ClassifierCheckpointError(
            f"Classifier checkpoint not found at {path}. Train one with "
            f"training/classification/train.py or unset CLASSIFIER_MODEL_PATH."
        )

    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except Exception as exc:  # noqa: BLE001 - surfaced verbatim to the operator
        raise ClassifierCheckpointError(
            f"Classifier checkpoint at {path} could not be read: {exc}"
        ) from exc

    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ClassifierCheckpointError(
            f"Classifier checkpoint at {path} is not a "
            f"{CHECKPOINT_FORMAT!r} payload (no 'model_state_dict' key). A bare "
            f"state_dict is refused: it carries no label mapping, so its "
            f"predictions could be silently mislabelled."
        )

    declared_format = payload.get("format")
    if declared_format != CHECKPOINT_FORMAT:
        raise ClassifierCheckpointError(
            f"Classifier checkpoint declares format {declared_format!r}; this "
            f"service only loads {CHECKPOINT_FORMAT!r}."
        )

    if bool(payload.get("synthetic_fixture")) and not allow_synthetic_fixture:
        raise ClassifierCheckpointError(
            f"The checkpoint at {path} self-identifies as a randomly-initialised "
            f"synthetic fixture. Its outputs are meaningless and would be "
            f"indistinguishable from a real prediction in the UI, so it is "
            f"refused. Point CLASSIFIER_MODEL_PATH at a trained checkpoint or "
            f"unset it."
        )

    class_keys = tuple(payload.get("class_keys") or ())
    if class_keys != CLASS_KEYS:
        raise ClassifierCheckpointError(
            f"Classifier checkpoint class ordering {list(class_keys)} does not "
            f"match the service's {list(CLASS_KEYS)}. Loading it would report "
            f"the wrong tumour type for every prediction."
        )

    expected_fingerprint = classifier_compat_fingerprint(config)
    stored_fingerprint = payload.get("compat_fingerprint")
    fingerprint_verified = stored_fingerprint == expected_fingerprint
    if not fingerprint_verified:
        message = (
            f"Classifier checkpoint fingerprint {stored_fingerprint!r} does not "
            f"match this service's {expected_fingerprint!r}. The network shape, "
            f"the ROI preprocessing geometry, or the label mapping changed since "
            f"the checkpoint was trained."
        )
        if strict_fingerprint:
            raise ClassifierCheckpointError(message)
        logger.warning("classifier_checkpoint_fingerprint_mismatch", extra={"reason": message})

    state_dict = payload["model_state_dict"]
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:  # noqa: BLE001 - never relaxed to strict=False
        raise ClassifierCheckpointError(
            f"Classifier checkpoint weights do not fit the network this service "
            f"builds: {exc}"
        ) from exc

    return ClassifierCheckpointInfo(
        path=path,
        sha256_12=file_digest_12(path),
        size_bytes=path.stat().st_size,
        format=CHECKPOINT_FORMAT,
        class_keys=class_keys,
        compat_fingerprint=stored_fingerprint,
        fingerprint_verified=fingerprint_verified,
        model_version=payload.get("model_version"),
        dataset_version=payload.get("dataset_version"),
        dataset_doi=payload.get("dataset_doi"),
        dataset_license=payload.get("dataset_license"),
        preprocessing_version=payload.get("preprocessing_version"),
        label_mapping_version=payload.get("label_mapping_version"),
        epoch=payload.get("epoch"),
        saved_at=payload.get("saved_at"),
        best_val_macro_f1=payload.get("best_val_macro_f1"),
        val_metrics=payload.get("val_metrics"),
        test_metrics=payload.get("test_metrics"),
        val_metrics_by_patient=payload.get("val_metrics_by_patient"),
        test_metrics_by_patient=payload.get("test_metrics_by_patient"),
        training_config=payload.get("training_config"),
        synthetic_fixture=bool(payload.get("synthetic_fixture")),
    )
