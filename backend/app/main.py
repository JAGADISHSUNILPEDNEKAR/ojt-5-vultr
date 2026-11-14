from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.api.v1.router import api_router
from app.auth.dependencies import AuthRateLimits
from app.core.config import get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import RequestIdMiddleware
from app.db.session import configure_database
from app.inference.classification.factory import build_classification_service
from app.inference.factory import build_inference_service
from app.inference.grade.factory import build_who_grade_service
from app.services.job_queue import JobQueue
from app.services.retention import RetentionScheduler
from app.services.voice.session import VoiceSessionService


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan: start/stop the FIFO job queue worker."""
    settings = get_settings()
    upload_root = Path(settings.upload_dir).resolve()

    # Built once per process: the checkpoint is loaded at startup and every
    # job reuses the same in-memory model. A real backend that cannot load
    # yields an UnavailableInferenceService rather than aborting startup, so
    # /health can report the problem instead of the API failing to come up.
    inference_service = build_inference_service(settings)

    # Independent second pipeline. Its checkpoint is loaded here too, but a
    # failure to load yields an UnavailableClassificationService rather than
    # affecting `inference_service` in any way: a server with no classifier is
    # a fully functional segmentation server.
    classification_service = build_classification_service(settings)

    # Independent third pipeline: the frozen Phase 24 WHO CNS grade
    # ensemble. All three checkpoints are hash-verified and loaded here; a
    # missing, altered or partial set yields an UnavailableWhoGradeService,
    # so a server with no grade model is a fully functional segmentation and
    # tumour-type server.
    who_grade_service = build_who_grade_service(settings)

    queue = JobQueue(
        inference_service,
        upload_root,
        classification_service=classification_service,
        who_grade_service=who_grade_service,
    )

    scheduler = RetentionScheduler(settings)
    app.state.job_queue = queue
    app.state.retention_scheduler = scheduler
    app.state.inference_service = inference_service
    app.state.classification_service = classification_service
    app.state.who_grade_service = who_grade_service

    # The worker recovers stale QUEUED/RUNNING rows before the sweep can run.
    # The sweep itself waits out its interval, so startup does not delete cases.
    await queue.start()
    await scheduler.start()
    try:
        yield
    finally:
        await scheduler.stop()
        await queue.stop()


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.results_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.temp_dir).mkdir(parents=True, exist_ok=True)
    _ensure_sqlite_parent(settings.database_url)
    configure_database(settings.database_url)

    logging.getLogger(__name__).info(
        "app_startup_config",
        extra={
            "backend": settings.inference_backend,
            "device": settings.inference_device,
            "classifier_enabled": settings.classifier_enabled,
            "classifier_registered": bool(settings.classifier_model_path),
            "who_grade_enabled": settings.who_grade_enabled,
            "who_grade_registered": settings.who_grade_registered,
        }
    )

    app = FastAPI(
        title="Medical Tumor Segmentation API",
        description=(
            "Research / decision-support prototype. Not a diagnostic device. "
            "Not clinically validated. Inference runs through a configurable "
            "backend: INFERENCE_BACKEND=mock produces a synthetic segmentation, "
            "INFERENCE_BACKEND=pytorch runs the trained 3D U-Net checkpoint."
        ),
        version="0.7.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Credentialed CORS: origins are an explicit allowlist (never "*"), and
    # the preview regex matches only this project's Vercel deployments.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_origin_regex=settings.cors_origin_regex or None,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Accept", "Authorization", "Content-Type", "X-CSRF-Token", "X-Request-ID"],
        # X-Provenance-Verdict is on a served capture: the verdict travels with
        # the bytes, and a cross-origin client cannot read it unless it is here.
        expose_headers=["X-Request-ID", "X-Result-Id", "X-Provenance-Verdict"],
    )
    app.add_middleware(RequestIdMiddleware)

    app.state.voice_sessions = VoiceSessionService(settings)
    app.state.auth_rate_limits = AuthRateLimits(settings)
    if not (settings.auth_secret and settings.auth_secret.get_secret_value()):
        logging.getLogger(__name__).warning(
            "auth_secret_unset",
            extra={"reason": "AUTH_SECRET not set; using a per-process key (development only)"},
        )

    register_exception_handlers(app)
    app.include_router(api_router, prefix="/api/v1")

    @app.get("/", include_in_schema=False)
    async def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    return app


def _ensure_sqlite_parent(database_url: str) -> None:
    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        return
    raw = database_url.removeprefix(prefix)
    if raw.startswith("/") and not raw.startswith("///"):
        path = Path(raw)
    else:
        path = Path(raw)
    if path.parent.as_posix() not in {"", "."}:
        path.parent.mkdir(parents=True, exist_ok=True)


app = create_app()
