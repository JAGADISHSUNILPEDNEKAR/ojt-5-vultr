"""Inference worker fed by an external broker.

PostgreSQL (or the test database) is the source of truth for job status.
The broker message is a job id. A single GPU lease, held for the life of
the worker process, is what keeps a second process from loading a second
copy of the checkpoints. The threading lock is only a backstop inside
this process.

With no REDIS_URL the broker is an in-memory stand-in. It is not shared
across processes. Deployment uses Redis Streams, which are at-least-once.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from app.core.config import get_settings

from app.core.constants import ErrorCode, JobStatus, JobType
from app.db.models import JobRecord, ResourceLeaseRecord
from app.db.session import SessionLocal
from app.inference.base import InferenceService, inference_source_of, model_loaded_of
from app.inference.classification.base import ClassificationService
from app.inference.classification.unavailable import (
    NOT_REGISTERED_REASON,
    UnavailableClassificationService,
)
from app.inference.grade.unavailable import (
    NOT_REGISTERED_REASON as GRADE_NOT_REGISTERED_REASON,
    UnavailableWhoGradeService,
)
from app.services.broker import BrokerMessage, get_broker, set_broker_consumer
from app.services.job_service import JobService
from app.services.leases import (
    GPU_RESOURCE,
    commit_allowed,
    record_heartbeat,
    release_gpu,
    renew_gpu,
    try_acquire_gpu,
    utcnow,
)
from app.services.outbox import publish_pending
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


def _classification_payload(status: str, *, message: str) -> dict:
    """A classification block with NO prediction in it.

    Used for every status other than "completed". The "not_implemented"
    entries are stated on every result, not only successful ones, so a client
    can never read the absence of a grade field as a grade of unknown.
    """
    from app.inference.classification.config import TASKS_NOT_IMPLEMENTED

    return {
        "status": status,
        "prediction": None,
        "provenance": None,
        "message": message,
        "who_grade": {
            "status": "not_implemented",
            "reason": TASKS_NOT_IMPLEMENTED["who_grade"],
        },
        "benign_malignant": {
            "status": "not_implemented",
            "reason": TASKS_NOT_IMPLEMENTED["benign_malignant"],
        },
        "warnings": [],
    }


def _try_recovery_lock(session) -> bool:
    """One recovery pass at a time across processes. Released when the caller commits.

    PostgreSQL uses a transaction advisory lock. SQLite updates the
    ``job_recovery`` coordination row, which the writer lock holds until
    commit. A missing seed row does not skip recovery: a single process
    still has to finish the pass.
    """
    from sqlalchemy import text

    bind = session.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        held = session.execute(
            text("SELECT pg_try_advisory_xact_lock(:key)"),
            {"key": 190721},
        ).scalar()
        return bool(held)
    result = session.execute(
        text("UPDATE coordination_locks SET name = name WHERE name = :name"),
        {"name": "job_recovery"},
    )
    if result.rowcount != 1:
        logger.error("job_recovery_lock_missing", extra={"reason": "coordination_locks"})
    return True


def _who_grade_payload(status: str, *, message: str) -> dict:
    """A WHO-grade block with NO grade in it.

    Used for every status other than "completed". There is no grade group, no
    probability and no provenance: a client that reads this cannot render a
    grade, which is the point. The limitations travel with every status so a
    reader of a failed grade still sees what the model would and would not
    have been able to say.
    """
    from app.inference.grade.config import DISCLAIMER, LIMITATIONS

    return {
        "status": status,
        "classification": None,
        "grade_group": None,
        "probability_grade_4": None,
        "probability_grade_2_3": None,
        "provenance": None,
        "message": message,
        "disclaimer": DISCLAIMER,
        "limitations": list(LIMITATIONS),
        "warnings": [],
    }


class _LeaseLost(RuntimeError):
    """This worker's GPU lease or job token was no longer valid."""


class JobQueue:
    """Broker-backed inference worker with one GPU slot.

    ``execute=False`` publishes outbox rows and does not load models.
    That is the API process. The worker process uses ``execute=True`` and
    loads checkpoints only after ``try_acquire_gpu`` succeeds.
    """

    def __init__(
        self,
        inference_service: InferenceService,
        upload_root: Path,
        *,
        classification_service: ClassificationService | None = None,
        who_grade_service=None,
        model_loader: Callable[[], tuple] | None = None,
        execute: bool = True,
    ) -> None:
        self._settings = get_settings()
        self._inference_service = inference_service
        self._classification_service = (
            classification_service or UnavailableClassificationService(NOT_REGISTERED_REASON)
        )
        self._who_grade_service = who_grade_service or UnavailableWhoGradeService(
            GRADE_NOT_REGISTERED_REASON
        )
        self._upload_root = upload_root
        self._model_loader = model_loader
        self._execute = execute
        self._worker_id = os.environ.get("WORKER_ID") or uuid4().hex
        set_broker_consumer(self._worker_id)
        self._broker = get_broker(self._settings)
        # Kept so the depth-limit check still has a maxsize to read.
        # The broker stores job ids, not MRI volumes.
        self._queue = self._broker
        self._worker_task: asyncio.Task[None] | None = None
        self._publisher_task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._inference_lock = threading.Lock()
        self._lease_token: str | None = None
        self._holds_gpu = False
        self._lease_lost = threading.Event()
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._models_ready = model_loader is None

    @property
    def inference_service(self):
        return self._inference_service

    @property
    def classification_service(self):
        return self._classification_service

    @property
    def who_grade_service(self):
        return self._who_grade_service

    async def start(self) -> None:
        """Recover interrupted jobs, then publish. Load models only with the GPU slot."""
        await asyncio.to_thread(self._recover)
        if self._execute:
            acquired = await asyncio.to_thread(self._acquire_gpu)
            if acquired and self._model_loader is not None and not self._models_ready:
                await asyncio.to_thread(self._load_models)
            self._start_heartbeat()
            self._worker_task = asyncio.create_task(self._worker(), name="job_queue_worker")
        self._publisher_task = asyncio.create_task(self._publish_loop(), name="job_outbox_publisher")
        logger.info(
            "job_queue_started",
            extra={"worker_id": self._worker_id, "execute": self._execute, "broker": self._broker.kind()},
        )

    async def stop(self) -> None:
        """Stop taking new work. The in-flight job is given the shutdown timeout."""
        self._stop.set()
        logger.info("worker_shutdown", extra={"worker_id": self._worker_id, "status": "stopping"})
        for task in (self._worker_task, self._publisher_task):
            if task is None:
                continue
            try:
                await asyncio.wait_for(task, timeout=30.0)
            except asyncio.TimeoutError:
                logger.warning("job_queue_shutdown_timeout", extra={"worker_id": self._worker_id})
                task.cancel()
        self._heartbeat_stop.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=2)
            self._heartbeat_thread = None
        if self._holds_gpu and self._lease_token:
            session = SessionLocal()
            try:
                release_gpu(session, worker_id=self._worker_id, token=self._lease_token)
            except Exception:
                session.rollback()
                logger.exception("gpu_lease_release_failed", extra={"worker_id": self._worker_id})
            finally:
                session.close()
            self._holds_gpu = False
        self._worker_task = None
        self._publisher_task = None
        logger.info("job_queue_stopped", extra={"worker_id": self._worker_id})

    def enqueue(
        self,
        job_id: str,
        case_id: str,
        job_type: JobType,
        *,
        has_ground_truth: bool = False,
    ) -> None:
        """Publish a committed outbox row. The arguments besides job_id are not sent.

        A broker failure is logged and left pending. The job stays QUEUED.
        """
        del case_id, job_type, has_ground_truth
        try:
            publish_pending(limit=20)
        except Exception:
            logger.exception("queue_publication_failed", extra={"job_id": job_id})
        logger.info(
            "job_enqueued",
            extra={"job_id": job_id, "broker": self._broker.kind()},
        )

    async def _publish_loop(self) -> None:
        """Publish the outbox, and recover stranded jobs while this process stays up.

        Startup recovery does not help a message that is lost after the process
        has already started. The pass is idempotent and skips a job whose lease
        is still valid.
        """
        last_recovery = time.monotonic()
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(publish_pending, limit=20)
            except Exception:
                logger.exception("queue_publication_failed", extra={"reason": "publisher_loop"})
            now = time.monotonic()
            if now - last_recovery >= 15:
                last_recovery = now
                await asyncio.to_thread(self._recover)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=0.25)
            except asyncio.TimeoutError:
                continue

    async def _worker(self) -> None:
        """One job at a time, and only while this process holds the GPU slot."""
        logger.info("job_worker_started", extra={"worker_id": self._worker_id})
        while not self._stop.is_set():
            if not self._holds_gpu:
                acquired = await asyncio.to_thread(self._acquire_gpu)
                if not acquired:
                    logger.info("gpu_lease_unavailable", extra={"worker_id": self._worker_id})
                    try:
                        await asyncio.wait_for(self._stop.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        pass
                    continue
                if self._model_loader is not None and not self._models_ready:
                    await asyncio.to_thread(self._load_models)
            if self._lease_lost.is_set():
                self._holds_gpu = False
                self._lease_token = None
                continue
            try:
                message = await asyncio.to_thread(self._broker.reserve, 0.5)
            except Exception:
                logger.exception("broker_unavailable", extra={"worker_id": self._worker_id})
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass
                continue
            if message is None:
                continue
            if self._stop.is_set():
                # Not acknowledged: the broker can redeliver it.
                break
            item = _JobItem(
                job_id=message.job_id,
                case_id="",
                job_type=JobType.PREDICT,
                has_ground_truth=False,
            )
            try:
                await self._execute_job(item)
            except Exception:
                logger.exception("job_worker_unexpected_error", extra={"job_id": message.job_id})
            finally:
                self._ack(message)
        logger.info("job_worker_stopped", extra={"worker_id": self._worker_id})

    def _ack(self, message: BrokerMessage) -> None:
        try:
            self._broker.ack(message)
        except Exception:
            logger.exception("queue_ack_failed", extra={"job_id": message.job_id})

    def _recover(self) -> None:
        session = SessionLocal()
        try:
            if not _try_recovery_lock(session):
                logger.info("job_recovery_skipped", extra={"reason": "lock_held", "worker_id": self._worker_id})
                return
            recovered = JobService(session).recover_stale_jobs()
            session.commit()
            if recovered:
                logger.info("job_queue_recovered_stale_jobs", extra={"count": recovered})
        except Exception:
            session.rollback()
            logger.exception("job_queue_recovery_failed")
        finally:
            session.close()

    def _acquire_gpu(self) -> bool:
        token = self._lease_token or uuid4().hex
        session = SessionLocal()
        try:
            acquired = try_acquire_gpu(
                session,
                worker_id=self._worker_id,
                token=token,
                ttl_seconds=self._settings.lease_ttl_seconds,
            )
        except Exception:
            session.rollback()
            logger.exception("gpu_lease_unavailable", extra={"worker_id": self._worker_id})
            return False
        finally:
            session.close()
        if acquired:
            self._lease_token = token
            self._holds_gpu = True
            self._lease_lost.clear()
        return acquired

    def _load_models(self) -> None:
        if self._model_loader is None:
            self._models_ready = True
            return
        inference, classification, grade = self._model_loader()
        self._inference_service = inference
        if classification is not None:
            self._classification_service = classification
        if grade is not None:
            self._who_grade_service = grade
        self._models_ready = True
        logger.info(
            "inference_models_loaded",
            extra={
                "worker_id": self._worker_id,
                "inference_source": inference_source_of(inference),
                "model_loaded": model_loaded_of(inference),
            },
        )

    def _start_heartbeat(self) -> None:
        self._heartbeat_stop.clear()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            name="job_lease_heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()

    def _heartbeat_loop(self) -> None:
        interval = self._settings.lease_heartbeat_seconds
        while not self._heartbeat_stop.wait(interval):
            self._beat()

    def _beat(self) -> None:
        if not self._holds_gpu or not self._lease_token:
            return
        session = SessionLocal()
        try:
            renewed = renew_gpu(
                session,
                worker_id=self._worker_id,
                token=self._lease_token,
                ttl_seconds=self._settings.lease_ttl_seconds,
            )
            if renewed:
                expiry = utcnow() + timedelta(seconds=self._settings.lease_ttl_seconds)
                session.query(JobRecord).filter(
                    JobRecord.worker_id == self._worker_id,
                    JobRecord.status == JobStatus.RUNNING.value,
                    JobRecord.lease_token == self._lease_token,
                ).update({JobRecord.lease_expires_at: expiry}, synchronize_session=False)
            record_heartbeat(
                session,
                worker_id=self._worker_id,
                status="stopping" if self._stop.is_set() else "alive",
                inference_source=inference_source_of(self._inference_service),
                model_loaded=model_loaded_of(self._inference_service),
                app_role=self._settings.app_role,
            )
            if not renewed:
                self._lease_lost.set()
                self._holds_gpu = False
                logger.warning("gpu_lease_expired", extra={"worker_id": self._worker_id})
        except Exception:
            session.rollback()
            logger.exception("worker_heartbeat_failed", extra={"worker_id": self._worker_id})
        finally:
            session.close()

    def _owns(self, session, job_id: str) -> bool:
        if self._lease_lost.is_set() or not self._lease_token:
            return False
        job = session.get(JobRecord, job_id)
        lease = session.get(ResourceLeaseRecord, GPU_RESOURCE)
        if job is None or lease is None:
            return False
        session.flush()
        session.refresh(job)
        session.refresh(lease)
        return commit_allowed(
            session,
            job_worker_id=job.worker_id,
            job_token=job.lease_token,
            job_expires_at=job.lease_expires_at,
            job_status=job.status,
            worker_id=self._worker_id,
            lease_token=self._lease_token,
        )

    def _commit_owned(self, session, job_id: str) -> None:
        if not self._owns(session, job_id):
            session.rollback()
            raise _LeaseLost(job_id)
        session.commit()

    def _set_phase(self, session, job_id: str, phase: str, progress: int | None = None) -> None:
        job = session.get(JobRecord, job_id)
        if job is None:
            raise _LeaseLost(job_id)
        job.execution_phase = phase
        if progress is not None:
            job.progress = progress
        self._commit_owned(session, job_id)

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
            session = SessionLocal()
            try:
                from app.dicom.contract import PREPROCESSING_TIMEOUT
                from app.dicom.service import abort_dicom_job

                if not abort_dicom_job(
                    session,
                    item.job_id,
                    PREPROCESSING_TIMEOUT,
                    "Preprocessing timed out. No inference was started.",
                ):
                    job_svc = JobService(session)
                    job_svc.fail_job(item.job_id, ErrorCode.INFERENCE_FAILED, "Job timed out.")
                session.commit()
            except Exception:
                session.rollback()
            finally:
                session.close()

    def _execute_dicom(self, session, item: _JobItem) -> None:
        """CPU preprocessing on the inference worker.

        The process may already hold the single GPU lease, because that lease
        is how this worker is allowed to reserve jobs. This branch does not
        load a checkpoint and does not call predict. With the research-demo
        handoff on (ED-15) it may queue one ordinary PREDICT job, which this
        same worker later runs through the shared inference path.
        """
        from app.dicom.service import abort_dicom_job, execute_dicom_job

        try:
            execute_dicom_job(session, item.job_id, self._upload_root,
                              inference_service=self._inference_service)
        except Exception:
            logger.exception(
                "dicom_preprocess_failed",
                extra={"job_id": item.job_id, "worker_id": self._worker_id},
            )
            session.rollback()
            abort_dicom_job(
                session,
                item.job_id,
                "preprocessing_resource_failure",
                "Preprocessing failed. No inference was started.",
            )
            session.commit()

    def _execute_job_sync(self, item: _JobItem) -> None:
        """Synchronous job execution with its own DB session."""
        session = SessionLocal()
        try:
            job_svc = JobService(session)
            result_svc = ResultService(session)
            storage = CaseStorage(self._upload_root)

            if not self._lease_token or self._lease_lost.is_set():
                logger.info(
                    "job_claim_skipped",
                    extra={"job_id": item.job_id, "worker_id": self._worker_id, "reason": "no_gpu_lease"},
                )
                return
            try:
                owned = job_svc.claim_for_execution(
                    item.job_id,
                    worker_id=self._worker_id,
                    lease_token=self._lease_token,
                    ttl_seconds=self._settings.lease_ttl_seconds,
                )
                if not owned:
                    session.rollback()
                    logger.info(
                        "job_claim_skipped",
                        extra={"job_id": item.job_id, "worker_id": self._worker_id},
                    )
                    return
                session.commit()
            except Exception:
                logger.exception(
                    "job_transition_failed",
                    extra={"job_id": item.job_id, "transition": "QUEUED→RUNNING"},
                )
                session.rollback()
                return

            job = session.get(JobRecord, item.job_id)
            if job is None:
                return
            item.case_id = job.case_id
            try:
                item.job_type = JobType(job.job_type)
            except ValueError:
                item.job_type = JobType.PREDICT
            from app.db.models import CaseRecord

            case = session.get(CaseRecord, job.case_id)
            if case is None:
                job_svc.fail_job(
                    item.job_id,
                    ErrorCode.JOB_INTERRUPTED,
                    "This analysis was interrupted and the case is no longer available. No result was stored.",
                )
                session.commit()
                return
            item.has_ground_truth = bool(case.has_ground_truth)
            if item.job_type == JobType.DICOM_PREPROCESS:
                self._execute_dicom(session, item)
                return
            from app.dicom.service import case_blocks_inference

            if case_blocks_inference(session, item.case_id):
                job_svc.fail_job(
                    item.job_id,
                    ErrorCode.INVALID_CASE_STATE,
                    "This study was ingested from DICOM and is not eligible for inference.",
                )
                session.commit()
                return
            self._pause_if_requested(item.job_id)

            # Execute inference
            try:
                self._set_phase(session, item.job_id, "inferring", progress=30)
                logger.info(
                    "inference_started",
                    extra={"job_id": item.job_id, "case_id": item.case_id, "worker_id": self._worker_id},
                )
                paths = storage.paths_for(item.case_id)
                # Job-scoped output: a re-run of the same case writes into its
                # own directory and can never overwrite an earlier result.
                job_output_dir = storage.job_output_dir(item.case_id, item.job_id)
                job_output_dir.mkdir(parents=True, exist_ok=True)

                with self._inference_lock:
                    inference_result = self._inference_service.predict(
                        case_dir=paths.input_dir,
                        output_dir=job_output_dir,
                        case_id=item.case_id,
                        has_ground_truth=item.has_ground_truth,
                    )
                gc.collect()

                self._set_phase(session, item.job_id, "outputs_on_disk", progress=80)
                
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
                from app.dicom.service import dicom_result_provenance

                dicom_provenance = dicom_result_provenance(session, item.case_id)
                if dicom_provenance is not None:
                    inference_result.metadata["dicom"] = dicom_provenance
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
                    # Needed for a scanner-space centroid and to resolve which
                    # axis the axial plane slices along.
                    affine=seg_img.affine,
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

                # ── Tumour-type classification ───────────────────────────────
                # Runs AFTER segmentation and strictly inside its own error
                # boundary. Segmentation has already succeeded at this point;
                # nothing below may change that. The classification outcome is
                # attached to the result metadata whatever it is, so the API
                # always reports a status rather than an absent field.
                job_svc.update_progress(item.job_id, 90)
                self._commit_owned(session, item.job_id)
                # ── Input similarity ─────────────────────────────────────────
                # Describes the case's own MRI, so it is independent of whether
                # inference, classification or grading succeeded. Its own error
                # boundary: a check that cannot run must report that it could
                # not, never fail the job and never reassure.
                # Both checks read the same four volumes, so they are loaded
                # once: four 240x240x155 float32 arrays is 140 MB, and this
                # worker shares 8 GB with the models.
                similarity, slots = self._assess_input_volumes(
                    case_dir=paths.input_dir,
                    case_id=item.case_id,
                )
                inference_result.metadata["input_similarity"] = similarity
                inference_result.metadata["slot_plausibility"] = slots

                inference_result.metadata["classification"] = self._classify_case(
                    case_dir=paths.input_dir,
                    segmentation_path=seg_path,
                    case_id=item.case_id,
                    job_id=item.job_id,
                )
                gc.collect()

                # ── WHO CNS grade group ──────────────────────────────────────
                # Runs AFTER segmentation and AFTER tumour-type
                # classification, inside its own error boundary and on the
                # segmentation THIS job produced. It is a third independent
                # pipeline: it reads the same uploaded modalities and the same
                # mask, and it can fail without touching either of the two
                # results already attached above.
                inference_result.metadata["who_grade"] = self._grade_case(
                    case_dir=paths.input_dir,
                    segmentation_path=seg_path,
                    case_id=item.case_id,
                    job_id=item.job_id,
                )
                (job_output_dir / "result.json").write_text(
                    json.dumps(inference_result.metadata, indent=2, default=str),
                    encoding="utf-8",
                )
                gc.collect()

                self._set_phase(session, item.job_id, "persisting")
                if not self._owns(session, item.job_id):
                    raise _LeaseLost(item.job_id)
                # Persist result in the same transaction as completion so a
                # crash cannot leave a result row on a RUNNING job.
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
                        "classification_status": inference_result.metadata.get(
                            "classification", {}
                        ).get("status"),
                        "who_grade_status": inference_result.metadata.get(
                            "who_grade", {}
                        ).get("status"),
                        "who_grade_group": inference_result.metadata.get(
                            "who_grade", {}
                        ).get("grade_group"),
                        "classification_seconds": inference_result.metadata.get(
                            "classification", {}
                        ).get("provenance", {}).get("inference_seconds")
                        if isinstance(
                            inference_result.metadata.get("classification", {}).get("provenance"),
                            dict,
                        )
                        else None,
                        "status": "COMPLETED",
                    },
                )

            except _LeaseLost:
                session.rollback()
                logger.warning(
                    "job_lease_lost",
                    extra={"job_id": item.job_id, "case_id": item.case_id, "worker_id": self._worker_id},
                )
                return
            except Exception:
                session.rollback()
                if not self._owns(session, item.job_id):
                    logger.warning(
                        "job_lease_lost",
                        extra={"job_id": item.job_id, "case_id": item.case_id, "worker_id": self._worker_id},
                    )
                    return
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
            if item.case_id:
                storage.cleanup_temp_files(item.case_id)
            session.close()

    def _pause_if_requested(self, job_id: str) -> None:
        """Test hook. Ignored in production. The process can be killed here."""
        if self._settings.is_production:
            return
        pause = os.environ.get("JOB_PAUSE_FILE")
        if not pause:
            return
        path = Path(pause)
        path.write_text(job_id, encoding="utf-8")
        logger.info("job_pause_waiting", extra={"job_id": job_id, "worker_id": self._worker_id})
        while path.exists():
            time.sleep(0.05)


    def _assess_input_volumes(
        self, *, case_dir: Path, case_id: str
    ) -> tuple[dict, dict]:
        """Both advisory input checks, from one load of the four volumes.

        Returns ``(input_similarity, slot_plausibility)``. NEVER raises.

        Both are indicative and additive. Neither gates the job, neither alters
        the segmentation, the measurements or any prediction, and a failure here
        leaves all of them intact. A check that cannot run reports
        ``not_available`` rather than the reassuring ``within_reference`` /
        ``plausible``, because an absent check is not a passing one.
        """
        # Deferred like the other heavy imports in this module, so a mock-mode
        # host pays for them only when a job actually runs.
        import nibabel as nib
        import numpy as np

        from app.validation import input_domain

        try:
            volumes = {}
            for modality in input_domain.DOMAIN_MODALITIES:
                path = next(
                    (
                        candidate
                        for candidate in (
                            case_dir / f"{modality}.nii.gz",
                            case_dir / f"{modality}.nii",
                        )
                        if candidate.is_file()
                    ),
                    None,
                )
                if path is None:
                    continue
                volumes[modality] = np.asanyarray(nib.load(str(path)).dataobj).astype(
                    np.float32
                )

            assessment = input_domain.assess(volumes)
            slots = input_domain.assess_slots(volumes)
            del volumes
            gc.collect()

            logger.info(
                "input_checks_assessed",
                extra={
                    "case_id": case_id,
                    "similarity_status": assessment.status,
                    "slot_status": slots.status,
                    "slot_failed_relations": slots.failed,
                },
            )
            return assessment.as_dict(), slots.as_dict()
        except Exception:  # noqa: BLE001 - never fail a job over an advisory check
            logger.warning("input_checks_failed", extra={"case_id": case_id})
            return (
                {
                    "status": "not_available",
                    "mean_bulk_fraction": None,
                    "per_modality_bulk_fraction": {},
                    "reference_range": None,
                    "reference_n": None,
                    "comparison_domain": None,
                    "comparison_range": None,
                    "detail": (
                        "The input-similarity check could not be completed for this "
                        "study, so nothing is claimed about how well it matches the "
                        "data the model was evaluated on."
                    ),
                },
                {
                    "status": "not_available",
                    "margins": {},
                    "failed_relations": [],
                    "relations": [],
                    "swap_detection": [],
                    "evidence": None,
                    "blind_spot": None,
                    "detail": (
                        "The slot-plausibility check could not be completed for "
                        "this study, so nothing is claimed about whether the four "
                        "volumes are in the slots they were declared in."
                    ),
                    "note": None,
                },
            )

    def _classify_case(
        self,
        *,
        case_dir: Path,
        segmentation_path: Path,
        case_id: str,
        job_id: str,
    ) -> dict:
        """Run tumour-type classification. NEVER raises.

        Classification is additive: a user must still be able to inspect the
        segmentation, volumes, measurements and 3D visualisation when the
        classifier is missing, misconfigured, or fails on this particular
        case. Every failure mode therefore returns a payload with an explicit
        status and a safe, path-free message instead of propagating.

        The classifier holds the GPU only for the duration of this call and
        releases its device cache immediately afterwards, so the two models
        are never resident on the device at peak simultaneously.
        """
        service = self._classification_service
        if not getattr(service, "available", False):
            reason = getattr(service, "reason", None) or NOT_REGISTERED_REASON
            return _classification_payload("not_available", message=reason)

        try:
            with self._inference_lock:
                payload = service.classify(
                    case_dir=case_dir,
                    segmentation_path=segmentation_path,
                    case_id=case_id,
                )
        except Exception as exc:  # noqa: BLE001 - classification must never fail the job
            from app.inference.classification.service import NoTumourRegionError

            if isinstance(exc, NoTumourRegionError):
                logger.info(
                    "classification_not_applicable",
                    extra={"job_id": job_id, "case_id": case_id, "reason": str(exc)},
                )
                return _classification_payload("not_applicable", message=str(exc))

            logger.exception(
                "classification_failed",
                extra={"job_id": job_id, "case_id": case_id},
            )
            return _classification_payload(
                "failed",
                message=(
                    "Tumour-type classification could not be completed for this "
                    "case. The segmentation, measurements and visualisation "
                    "below are unaffected."
                ),
            )

        if not isinstance(payload, dict) or payload.get("status") != "completed":
            logger.error(
                "classification_malformed_payload",
                extra={"job_id": job_id, "case_id": case_id},
            )
            return _classification_payload(
                "failed",
                message="The classifier returned an unrecognised result for this case.",
            )
        return payload


    def _grade_case(
        self,
        *,
        case_dir: Path,
        segmentation_path: Path,
        case_id: str,
        job_id: str,
    ) -> dict:
        """Run WHO CNS grade inference. NEVER raises.

        Additive, exactly like classification: a user must still be able to
        inspect the segmentation, volumes, measurements, tumour type and 3D
        visualisation when the grade model is missing, misconfigured, or
        fails on this particular study. Every failure mode therefore returns
        a payload with an explicit status and a safe, path-free message
        instead of propagating — and, critically, with NO grade in it. There
        is no code path here that fabricates a grade group or a probability.

        The grade model holds the device only for the duration of this call
        and releases its cache immediately afterwards, so the three pipelines
        are never resident on the device at peak simultaneously.
        """
        service = self._who_grade_service
        if not getattr(service, "available", False):
            reason = getattr(service, "reason", None) or GRADE_NOT_REGISTERED_REASON
            return _who_grade_payload("not_available", message=reason)

        try:
            with self._inference_lock:
                payload = service.predict(
                    case_dir=case_dir,
                    segmentation_path=segmentation_path,
                    case_id=case_id,
                )
        except Exception as exc:  # noqa: BLE001 - the grade must never fail the job
            from app.inference.grade.service import WhoGradeNotApplicableError

            if isinstance(exc, WhoGradeNotApplicableError):
                logger.info(
                    "who_grade_not_applicable",
                    extra={"job_id": job_id, "case_id": case_id, "reason": str(exc)},
                )
                return _who_grade_payload("not_applicable", message=str(exc))

            logger.exception(
                "who_grade_failed",
                extra={"job_id": job_id, "case_id": case_id},
            )
            return _who_grade_payload(
                "failed",
                message=(
                    "The WHO CNS grade could not be computed for this study. "
                    "The segmentation, tumour-type classification, "
                    "measurements and visualisation below are unaffected."
                ),
            )

        if not isinstance(payload, dict) or payload.get("status") != "completed":
            logger.error(
                "who_grade_malformed_payload",
                extra={"job_id": job_id, "case_id": case_id},
            )
            return _who_grade_payload(
                "failed",
                message="The WHO-grade model returned an unrecognised result.",
            )
        return payload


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
