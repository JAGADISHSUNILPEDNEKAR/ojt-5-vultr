"""Inference worker process.

Start this explicitly. The API process does not load checkpoints and does
not run this module.

    python -m app.worker

The process takes the single GPU lease before it loads models. A second
worker waits. Shutdown stops reserving new jobs, waits for the in-flight
job, then releases the lease. A kill that skips shutdown leaves the lease
to expire; recovery then requeues or fails the job.
"""

from __future__ import annotations

import asyncio
import logging
import signal

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import configure_database
from app.services.job_queue import JobQueue
from app.inference.dispatch import ConfiguredBackend
from pathlib import Path


logger = logging.getLogger(__name__)


async def _run() -> None:
    settings = get_settings()
    upload_root = Path(settings.upload_dir).resolve()
    upload_root.mkdir(parents=True, exist_ok=True)

    def load_models():
        from app.inference.classification.factory import build_classification_service
        from app.inference.factory import build_inference_service
        from app.inference.grade.factory import build_who_grade_service

        return (
            build_inference_service(settings),
            build_classification_service(settings),
            build_who_grade_service(settings),
        )

    queue = JobQueue(
        ConfiguredBackend(settings),
        upload_root,
        model_loader=load_models,
        execute=True,
    )
    await queue.start()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _request_stop() -> None:
        logger.info("worker_shutdown", extra={"status": "signal"})
        stop.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except NotImplementedError:
            signal.signal(sig, lambda *_args: _request_stop())
    await stop.wait()
    await queue.stop()


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    configure_database(settings.database_url)
    logger.info("worker_process_starting", extra={"role": settings.app_role})
    asyncio.run(_run())


if __name__ == "__main__":
    main()
