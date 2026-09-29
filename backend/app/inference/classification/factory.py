"""Selection of the classification backend from configuration.

CLASSIFIER_ENABLED=false (default when no checkpoint is set)
    -> UnavailableClassificationService. The server is a segmentation server;
       every result says classification was not run.

CLASSIFIER_MODEL_PATH=<checkpoint>
    -> TumourTypeClassificationService, checkpoint loaded eagerly at startup.

There is deliberately NO mock classifier. A synthetic segmentation is a
recognisable geometric shape that a viewer can see is fake; a synthetic
"Glioma — 94%" is indistinguishable from a real prediction on screen. So the
only two states are "a trained model classified this" and "no classification
was produced".

Never raises: a misconfigured or unloadable classifier yields an
``UnavailableClassificationService`` carrying the reason, so the segmentation
service — which is the product's primary function — always starts.
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.core.config import Settings
from app.inference.classification.unavailable import (
    NOT_REGISTERED_REASON,
    UnavailableClassificationService,
)

logger = logging.getLogger(__name__)


def build_classification_service(settings: Settings):
    """Construct the configured classifier, loading its checkpoint eagerly."""
    if not settings.classifier_enabled:
        logger.info("classifier_disabled", extra={"reason": "CLASSIFIER_ENABLED=false"})
        return UnavailableClassificationService(
            "Tumour-type classification is switched off on this server."
        )

    if not settings.classifier_model_path:
        logger.info("classifier_no_checkpoint", extra={"reason": NOT_REGISTERED_REASON})
        return UnavailableClassificationService(NOT_REGISTERED_REASON)

    try:
        from app.inference.classification.service import TumourTypeClassificationService
    except ImportError as exc:
        detail = f"Tumour-type classification requires PyTorch: {exc}"
        logger.error("classifier_torch_missing", extra={"reason": detail})
        return UnavailableClassificationService(
            "Tumour-type classification is configured but PyTorch is not "
            "installed on this server, so no classifier could be loaded.",
            detail,
        )

    checkpoint_path = Path(settings.classifier_model_path).expanduser()
    if not checkpoint_path.is_absolute():
        repo_dir = Path(__file__).resolve().parents[4]
        backend_dir = Path(__file__).resolve().parents[3]
        for base in (repo_dir, backend_dir, Path.cwd()):
            candidate = (base / checkpoint_path).resolve()
            if candidate.exists():
                checkpoint_path = candidate
                break

    if not checkpoint_path.is_file():
        # Additive feature, missing artefact: report it and carry on. The
        # segmentation server must still come up.
        detail = f"CLASSIFIER_MODEL_PATH does not exist: {checkpoint_path}"
        logger.warning("classifier_checkpoint_missing", extra={"reason": detail})
        return UnavailableClassificationService(
            "The tumour-type classifier checkpoint configured for this server "
            "is not present, so no classification is produced. Segmentation is "
            "unaffected.",
            detail,
        )

    service = TumourTypeClassificationService(
        checkpoint_path,
        device_preference=settings.classifier_device,
        model_version=settings.classifier_model_version,
        strict_fingerprint=settings.classifier_strict_fingerprint,
    )
    try:
        service.load()
    except Exception as exc:  # noqa: BLE001 - logged in full, never swallowed
        # The full diagnostic names the checkpoint path and the exact mismatch.
        # It goes to the logs; the client-facing reason stays path-free.
        detail = f"Classifier checkpoint could not be loaded: {exc}"
        logger.error(
            "classifier_checkpoint_load_failed",
            extra={"reason": detail, "classifier_model_path": str(settings.classifier_model_path)},
        )
        return UnavailableClassificationService(
            "The configured tumour-type classifier could not be loaded, so no "
            "classification is produced on this server. Segmentation is "
            "unaffected. See the backend logs for the checkpoint diagnostic.",
            detail,
        )

    logger.info(
        "classifier_selected",
        extra={
            "checkpoint_id": service.checkpoint_id,
            "model_version": service.model_version,
            "device": str(service.device),
        },
    )
    return service
