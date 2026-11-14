"""Health and model-provenance endpoints.

Both report the state of the inference backend that actually loaded in this
process. `model_loaded` is true only when a real trained checkpoint was read
from disk and loaded into the network — never because a backend was merely
configured.
"""

from datetime import timedelta

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api.deps import (
    get_classification_service,
    get_inference_service,
    get_who_grade_service,
)
from app.core.config import get_settings
from app.db.models import WorkerHeartbeatRecord
from app.db.session import SessionLocal
from app.inference.base import (
    describe_service,
    inference_source_of,
    model_loaded_of,
    model_version_of,
)
from app.inference.classification.base import (
    classifier_model_loaded,
    describe_classifier,
)
from app.inference.grade.base import describe_who_grade, who_grade_model_loaded
from app.schemas.health import HealthResponse, ModelInfoResponse
from app.services.broker import get_broker
from app.services.leases import GPU_CONCURRENCY_LIMIT, as_utc, utcnow

router = APIRouter(tags=["system"])

_NO_CHECKPOINT_MESSAGE = (
    "No trained checkpoint is registered. Mock inference is available for "
    "pipeline validation. Headline Dice/HD95 metrics are not available."
)
_LOADED_MESSAGE_SUFFIX = (
    "Headline Dice/HD95 metrics are not registered for this checkpoint; the "
    "validation figures reported by the training notebook are not served here."
)


@router.get("/health", response_model=HealthResponse)
def get_health(
    service=Depends(get_inference_service),
    classifier=Depends(get_classification_service),
    who_grade=Depends(get_who_grade_service),
) -> HealthResponse:
    # Neither `classifier_loaded=False` nor `who_grade_loaded=False` degrades
    # `status`: a segmentation server with neither additive model is healthy,
    # and reporting otherwise would make an additive feature look like an
    # outage. A database that cannot be reached does.
    settings = get_settings()
    database, broker, worker = _infrastructure(settings)
    body = HealthResponse(
        status="ok" if database == "ok" else "unavailable",
        model_loaded=model_loaded_of(service),
        inference_source=inference_source_of(service),
        classifier_loaded=classifier_model_loaded(classifier),
        who_grade_loaded=who_grade_model_loaded(who_grade),
        database=database,
        broker=broker,
        worker=worker,
        gpu_concurrency_limit=GPU_CONCURRENCY_LIMIT,
    )
    if database != "ok":
        return JSONResponse(status_code=503, content=body.model_dump())
    return body


def _infrastructure(settings) -> tuple[str, str, str]:
    database = "ok"
    session = SessionLocal()
    try:
        session.execute(text("SELECT 1"))
    except Exception:
        session.close()
        return "error", "error", "unavailable"
    try:
        broker_client = get_broker(settings)
        if broker_client.kind() == "memory":
            broker = "memory"
        else:
            broker = broker_client.health()
        worker = "embedded" if settings.app_role == "all" else "unavailable"
        cutoff = utcnow() - timedelta(seconds=settings.lease_ttl_seconds)
        rows = session.query(WorkerHeartbeatRecord).all()
        fresh = False
        for row in rows:
            seen = as_utc(row.last_seen_at)
            if row.status == "alive" and seen is not None and seen >= cutoff:
                fresh = True
                if row.model_loaded and settings.app_role == "api":
                    pass
        if settings.app_role != "all":
            worker = "available" if fresh else "unavailable"
    except Exception:
        broker = "error"
        worker = "unavailable"
    finally:
        session.close()
    return database, broker, worker


@router.get("/model/info", response_model=ModelInfoResponse)
def get_model_info(
    service=Depends(get_inference_service),
    classifier=Depends(get_classification_service),
    who_grade=Depends(get_who_grade_service),
) -> ModelInfoResponse:
    described = describe_service(service)
    model_loaded = model_loaded_of(service)

    if model_loaded:
        architecture = described.get("architecture")
        message = f"{architecture} {_LOADED_MESSAGE_SUFFIX}".strip()
    else:
        message = str(described.get("message") or _NO_CHECKPOINT_MESSAGE)

    return ModelInfoResponse(
        checkpoint_id=described.get("checkpoint_id"),
        dataset_version=None,
        trained_on_split=None,
        # Never populated from a training-time proxy metric. A headline Dice /
        # HD95 pair belongs to a registered, validated checkpoint record, which
        # this prototype does not maintain.
        headline_metrics=None,
        num_classes=int(described.get("num_classes", 4)),
        input_modalities=list(
            described.get("input_modalities") or ["T1", "T1ce", "T2", "FLAIR"]
        ),
        model_loaded=model_loaded,
        inference_source=inference_source_of(service),
        model_version=model_version_of(service),
        compat_fingerprint=described.get("service_compat_fingerprint"),
        parameter_count=described.get("parameters"),
        backend=described.get("inference_source"),
        patch_size=described.get("patch_size"),
        device=described.get("device"),
        message=message,
        details=described or None,
        classification=describe_classifier(classifier) or None,
        who_grade=describe_who_grade(who_grade) or None,
    )
