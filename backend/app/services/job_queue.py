"""Async FIFO job queue with a single worker.

This is a process-local, in-memory queue suitable for the MVP.
It prevents parallel inference execution (which would OOM on a single GPU)
by processing jobs sequentially through a single worker coroutine.

LIMITATIONS (documented, acceptable for Phase 3):
- The queue is process-local. If Docker later runs two backend replicas,
  jobs are NOT globally coordinated between them.
- Jobs in the asyncio.Queue are lost if the process crashes. The persistent
  JobRecord remains in the database as QUEUED/RUNNING and can be detected
  on restart (recovery is not implemented in Phase 3).
- No retry logic. A failed job stays FAILED and is not re-enqueued.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from app.core.config import get_settings

from app.core.constants import ErrorCode, JobStatus, JobType
from app.db.session import SessionLocal
from app.inference.base import InferenceService, inference_source_of
from app.services.job_service import JobService
from app.services.result_service import ResultService
from app.storage.filesystem import CaseStorage

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


def _failure_message(inference_source: str) -> str:
    """User-facing failure text that names the backend that actually ran."""
    if inference_source == "pytorch":
        return (
            "Inference failed. The trained model could not produce a "
            "segmentation for this case. No result was stored. This is not a "
            "clinical result."
        )
    if inference_source == "mock":
        return (
            "Mock inference failed. The synthetic segmentation could not "
            "be generated. This is not a clinical result."
        )
    return (
        "Inference is not available on this server, so no segmentation was "
        "produced. This is not a clinical result."
    )


class JobQueue:
    """Application-level async FIFO queue with a single inference worker.

    Usage:
        queue = JobQueue(inference_service, upload_root)
        await queue.start()    # in FastAPI lifespan startup
        queue.enqueue(job_id, case_id, job_type, has_ground_truth)
        await queue.stop()     # in FastAPI lifespan shutdown
    """

    def __init__(
        self,
        inference_service: InferenceService,
        upload_root: Path,
    ) -> None:
        self._settings = get_settings()
        self._inference_service = inference_service
        self._upload_root = upload_root
        # Limit queue depth to prevent memory exhaustion from queued jobs
        self._queue: asyncio.Queue[_JobItem] = asyncio.Queue(maxsize=100)
        self._worker_task: asyncio.Task[None] | None = None
        # Guarantee single-GPU safety even if multiple workers are spawned
        self._inference_lock = threading.Lock()

    async def start(self) -> None:
        """Start the single worker coroutine."""
        # Recover any stale jobs from a previous crash
        session = SessionLocal()
        try:
            job_svc = JobService(session)
            recovered = job_svc.recover_stale_jobs()
            if recovered > 0:
                session.commit()
                logger.info("job_queue_recovered_stale_jobs", extra={"count": recovered})
        except Exception:
            session.rollback()
            logger.exception("job_queue_recovery_failed")
        finally:
            session.close()

        self._worker_task = asyncio.create_task(self._worker(), name="job_queue_worker")
        logger.info("job_queue_started")

    async def stop(self) -> None:
        """Signal the worker to stop and wait for it."""
        if self._worker_task is not None:
            # Enqueue a sentinel to unblock the worker
            await self._queue.put(_STOP_SENTINEL)
            try:
                await asyncio.wait_for(self._worker_task, timeout=30.0)
            except asyncio.TimeoutError:
                logger.warning("job_queue_shutdown_timeout")
                self._worker_task.cancel()
            self._worker_task = None
        logger.info("job_queue_stopped")

    def enqueue(
        self,
        job_id: str,
        case_id: str,
        job_type: JobType,
        *,
        has_ground_truth: bool = False,
    ) -> None:
        """Add a job to the FIFO queue. Non-blocking."""
        item = _JobItem(
            job_id=job_id,
            case_id=case_id,
            job_type=job_type,
            has_ground_truth=has_ground_truth,
        )
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull:
            logger.error("job_queue_full", extra={"job_id": job_id})
            raise RuntimeError("Inference queue is full. Try again later.")
        logger.info(
            "job_enqueued",
            extra={
                "job_id": job_id,
                "case_id": case_id,
                "job_type": job_type.value,
                "queue_size": self._queue.qsize(),
            },
        )

    async def _worker(self) -> None:
        """Single worker that processes jobs sequentially."""
        logger.info("job_worker_started")
        while True:
            item = await self._queue.get()
            if item is _STOP_SENTINEL:
                self._queue.task_done()
                break
            try:
                await self._execute_job(item)
            except Exception:
                # Should not happen — _execute_job catches everything.
                # But don't let the worker die.
                logger.exception(
                    "job_worker_unexpected_error",
                    extra={"job_id": item.job_id},
                )
            finally:
                self._queue.task_done()
        logger.info("job_worker_stopped")

    async def _execute_job(self, item: _JobItem) -> None:
        """Execute a single job: transition → infer → persist result."""
        timeout = self._settings.job_timeout_seconds
        try:
            # Run the blocking inference in a thread so we don't block the event loop
            await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(
                    None, self._execute_job_sync, item
                ),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            logger.error("job_timeout", extra={"job_id": item.job_id, "timeout": timeout})
            # Attempt to mark it failed in the DB
            session = SessionLocal()
            try:
                job_svc = JobService(session)
                job_svc.fail_job(item.job_id, ErrorCode.INFERENCE_FAILED, "Job timed out.")
                session.commit()
            except Exception:
                session.rollback()
            finally:
                session.close()

    def _execute_job_sync(self, item: _JobItem) -> None:
        """Synchronous job execution with its own DB session."""
        session = SessionLocal()
        try:
            job_svc = JobService(session)
            result_svc = ResultService(session)
            storage = CaseStorage(self._upload_root)

            # Transition: QUEUED → RUNNING
            try:
                job_svc.transition(
                    item.job_id, JobStatus.QUEUED, JobStatus.RUNNING, progress=10
                )
                session.commit()
            except Exception:
                logger.exception(
                    "job_transition_failed",
                    extra={"job_id": item.job_id, "transition": "QUEUED→RUNNING"},
                )
                session.rollback()
                # Try to fail the job
                try:
                    job_svc.fail_job(
                        item.job_id,
                        ErrorCode.INVALID_JOB_STATE,
                        "Failed to start job execution.",
                    )
                    session.commit()
                except Exception:
                    session.rollback()
                return

            # Execute inference
            try:
                paths = storage.paths_for(item.case_id)
                # Job-scoped output: a re-run of the same case writes into its
                # own directory and can never overwrite an earlier result.
                job_output_dir = storage.job_output_dir(item.case_id, item.job_id)
                job_output_dir.mkdir(parents=True, exist_ok=True)
                job_svc.update_progress(item.job_id, 30)
                session.commit()

                with self._inference_lock:
                    inference_result = self._inference_service.predict(
                        case_dir=paths.input_dir,
                        output_dir=job_output_dir,
                        case_id=item.case_id,
                        has_ground_truth=item.has_ground_truth,
                    )
                gc.collect()

                job_svc.update_progress(item.job_id, 80)
                session.commit()
                
                # Load segmentation for measurements
                import nibabel as nib
                import numpy as np
                from app.services.measurement_service import MeasurementService
                from app.services.metrics_service import MetricsService
                from app.services.provenance import collect_provenance

                seg_path = job_output_dir / inference_result.segmentation_path

                # Record exactly which inputs produced exactly which output.
                inference_result.metadata.update(
                    collect_provenance(
                        case_id=item.case_id,
                        job_id=item.job_id,
                        input_dir=paths.input_dir,
                        segmentation_path=seg_path,
                    )
                )
                (job_output_dir / "result.json").write_text(
                    json.dumps(inference_result.metadata, indent=2, default=str),
                    encoding="utf-8",
                )
                seg_img = nib.load(str(seg_path))
                seg_data = np.asanyarray(seg_img.dataobj)
                spacing = tuple(float(z) for z in seg_img.header.get_zooms()[:3])

                measurement_svc = MeasurementService()
                is_synthetic = inference_result.metadata.get("synthetic", True)
                desc = inference_result.metadata.get("description")
                
                measurements = measurement_svc.compute_measurements(
                    segmentation=seg_data,
                    spacing=spacing,
                    is_synthetic=is_synthetic,
                    description=desc,
                )
                
                evaluation = None
                if item.has_ground_truth:
                    # Try to find the ground truth segmentation
                    gt_path = paths.input_dir / "seg.nii.gz"
                    if not gt_path.is_file():
                        gt_path = paths.input_dir / "seg.nii"
                        
                    if gt_path.is_file():
                        gt_img = nib.load(str(gt_path))
                        gt_data = np.asanyarray(gt_img.dataobj)
                        
                        metrics_svc = MetricsService()
                        evaluation = metrics_svc.compute_evaluation(
                            prediction=seg_data,
                            ground_truth=gt_data,
                            spacing=spacing,
                        )
                        del gt_data

                del seg_data
                gc.collect()

                # Persist result
                result_svc.create_result(
                    job_id=item.job_id,
                    case_id=item.case_id,
                    inference_result=inference_result,
                    segmentation_path=storage.job_relpath(
                        item.case_id, item.job_id, seg_path.name
                    ),
                    measurements=measurements,
                    evaluation=evaluation,
                )

                # Transition: RUNNING → COMPLETED
                job_svc.complete_job(item.job_id)
                session.commit()
                
                # Emit Phase 7 structured observability summary
                logger.info(
                    "job_completed_summary",
                    extra={
                        "job_id": item.job_id,
                        "case_id": item.case_id,
                        "inference_backend": inference_source_of(self._inference_service),
                        "model_version": inference_result.metadata.get("model_version"),
                        "checkpoint_id": inference_result.metadata.get("checkpoint_id"),
                        "device": inference_result.metadata.get("device"),
                        "input_shape": inference_result.metadata.get("input_shape"),
                        "patch_size": inference_result.metadata.get("patch_size"),
                        "num_patches": inference_result.metadata.get("num_patches"),
                        "preprocess_seconds": inference_result.metadata.get("preprocess_seconds"),
                        "inference_seconds": inference_result.metadata.get("inference_seconds"),
                        "total_seconds": inference_result.metadata.get("total_seconds"),
                        "status": "COMPLETED",
                    },
                )

            except Exception:
                session.rollback()
                # Persist failure — safe user-facing message, never a traceback
                # and never a filesystem path.
                safe_message = _failure_message(
                    inference_source_of(self._inference_service)
                )
                logger.exception(
                    "job_inference_failed",
                    extra={
                        "job_id": item.job_id,
                        "case_id": item.case_id,
                        "inference_source": inference_source_of(
                            self._inference_service
                        ),
                    },
                )
                try:
                    job_svc.fail_job(
                        item.job_id,
                        ErrorCode.INFERENCE_FAILED,
                        safe_message,
                    )
                    session.commit()
                except Exception:
                    logger.exception(
                        "job_fail_persist_error",
                        extra={"job_id": item.job_id},
                    )
                    session.rollback()

        finally:
            storage.cleanup_temp_files(item.case_id)
            session.close()


class _JobItem:
    """Internal queue item."""

    __slots__ = ("job_id", "case_id", "job_type", "has_ground_truth")

    def __init__(
        self,
        job_id: str,
        case_id: str,
        job_type: JobType,
        has_ground_truth: bool,
    ) -> None:
        self.job_id = job_id
        self.case_id = case_id
        self.job_type = job_type
        self.has_ground_truth = has_ground_truth


# Sentinel value to signal worker shutdown
_STOP_SENTINEL = _JobItem(
    job_id="__STOP__",
    case_id="__STOP__",
    job_type=JobType.PREDICT,
    has_ground_truth=False,
)
