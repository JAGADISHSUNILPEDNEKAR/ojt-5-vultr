"""Selection of the WHO-grade backend from configuration.

WHO_GRADE_ENABLED=false
    -> UnavailableWhoGradeService. Every result says no grade was produced.

WHO_GRADE_CHECKPOINT_<SEED> set for all three locked seeds
    -> WhoGradeService, all three checkpoints hash-verified and loaded eagerly
       at startup.

Anything else — one checkpoint missing, a hash that does not match, a file
that is not the locked contract, torch unavailable — also yields
``UnavailableWhoGradeService``, carrying the reason. There is deliberately no
partial ensemble: two of three models is a different model from the one that
was frozen and evaluated, and serving it under the same name would make the
recorded test metrics describe something that is not deployed.

Never raises. A misconfigured grade model must not stop a segmentation server
from starting, so the failure is reported through ``/health`` and
``/model/info`` and on every result, rather than at boot.
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.core.config import Settings
from app.inference.grade.config import GRADE_CONFIG
from app.inference.grade.unavailable import (
    NOT_REGISTERED_REASON,
    UnavailableWhoGradeService,
)

logger = logging.getLogger(__name__)

_LOAD_FAILED_REASON = (
    "The configured WHO CNS grade model could not be loaded, so no grade is "
    "produced on this server. Segmentation and tumour-type classification are "
    "unaffected. See the backend logs for the checkpoint diagnostic."
)


def _resolve(raw: str) -> Path:
    """Resolve a configured checkpoint path against the usual roots."""
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    repo_dir = Path(__file__).resolve().parents[4]
    backend_dir = Path(__file__).resolve().parents[3]
    for base in (repo_dir, backend_dir, Path.cwd()):
        candidate = (base / path).resolve()
        if candidate.exists():
            return candidate
    return (Path.cwd() / path).resolve()


def build_who_grade_service(settings: Settings):
    """Construct the configured WHO-grade ensemble, loading it eagerly."""
    if not settings.who_grade_enabled:
        logger.info("who_grade_disabled", extra={"reason": "WHO_GRADE_ENABLED=false"})
        return UnavailableWhoGradeService(
            "WHO CNS grade prediction is switched off on this server."
        )

    configured = settings.who_grade_checkpoints
    seeds = tuple(GRADE_CONFIG.ensemble.seeds)
    missing_config = [seed for seed in seeds if not configured.get(seed)]
    if missing_config:
        logger.info(
            "who_grade_no_checkpoints",
            extra={"reason": NOT_REGISTERED_REASON, "unset_seeds": missing_config},
        )
        return UnavailableWhoGradeService(NOT_REGISTERED_REASON)

    try:
        from app.inference.grade.service import WhoGradeService
    except ImportError as exc:
        detail = f"WHO-grade prediction requires PyTorch: {exc}"
        logger.error("who_grade_torch_missing", extra={"reason": detail})
        return UnavailableWhoGradeService(
            "WHO CNS grade prediction is configured but PyTorch is not "
            "installed on this server, so no grade model could be loaded.",
            detail,
        )

    checkpoints = {seed: _resolve(configured[seed]) for seed in seeds}
    absent = [seed for seed, path in checkpoints.items() if not path.is_file()]
    if absent:
        detail = "WHO-grade checkpoints are not present: " + ", ".join(
            f"seed {seed} -> {checkpoints[seed]}" for seed in absent
        )
        logger.warning("who_grade_checkpoint_missing", extra={"reason": detail})
        return UnavailableWhoGradeService(
            "The WHO CNS grade checkpoints configured for this server are not "
            "present, so no grade is produced. Segmentation and tumour-type "
            "classification are unaffected.",
            detail,
        )

    # expected_sha256 is deliberately NOT threaded through here: production
    # verifies against the locked digests in config.LOCKED_CHECKPOINT_SHA256
    # and nothing else can relax that.
    service = WhoGradeService(
        checkpoints,
        device_preference=settings.who_grade_device,
    )
    try:
        service.load()
    except Exception as exc:  # noqa: BLE001 - logged in full, never swallowed
        detail = f"WHO-grade checkpoints could not be loaded: {exc}"
        logger.error(
            "who_grade_checkpoint_load_failed",
            extra={
                "reason": detail,
                "checkpoints": {s: str(p) for s, p in checkpoints.items()},
            },
        )
        return UnavailableWhoGradeService(_LOAD_FAILED_REASON, detail)

    logger.info(
        "who_grade_selected",
        extra={
            "model_version": service.model_version,
            "ensemble_size": service.ensemble_size,
            "device": str(service.device),
        },
    )
    return service
