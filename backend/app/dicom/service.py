"""Persist DICOM studies and run preprocessing on the existing job queue.

Source DICOM is stored only after ``ingest-dicom-v1`` rewrites it. The
original bytes are hashed and dropped. Derived volumes are not written
into ``input/``, and this module never marks a case READY.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from sqlalchemy.orm import Session

from app.auth.roles import DICOM_PIPELINE_ACTOR
from app.core.config import Settings
from app.core.constants import CaseStatus, ErrorCode, JobType
from app.core.errors import AppError
from app.db.models import (
    CaseRecord,
    DicomPreprocessingRunRecord,
    DicomStudyRecord,
    JobRecord,
)
from app.dicom.contract import (
    CORRUPT_DICOM,
    DEID_PROFILE_ID,
    DICOM_INFERENCE_HANDOFF_NOT_ENABLED,
    DISPLAY_CALIBRATION_NOTE,
    PARTIAL_TRANSFER,
    PREPROCESSING_RESOURCE_FAILURE,
    PROFILE_ID,
    PROFILE_VERSION,
    RETRIEVAL_FAILED,
    UNSUPPORTED_IDENTIFYING_CONTENT,
    WORKER_INTERRUPTED,
    preprocessing_disclaimer,
)
from app.dicom.deidentify import DeidentificationRefusal, deidentify_bytes
from app.dicom.modality import ReaderOverride
from app.dicom.objects import parse_dicom
from app.dicom.pipeline import inference_eligible, preprocess
from app.services.activity import ActivityService
from app.services.case_service import CaseService
from app.services.job_service import JobService
from app.services.outbox import attach_outbox
from app.storage.filesystem import CaseStorage

logger = logging.getLogger(__name__)

_TERMINAL_RUN = frozenset({"refused", "awaiting_review", "failed", "completed"})
_MAX_INSTANCES = 2000


class DicomIngestService:
    def __init__(
        self,
        session: Session,
        settings: Settings,
        *,
        owner_id: str | None,
        actor_role: str | None,
    ) -> None:
        self.session = session
        self.settings = settings
        self.owner_id = owner_id
        self.actor_role = actor_role
        self.cases = CaseService(session, settings, owner_id=owner_id)
        self.jobs = JobService(session, owner_id=owner_id)
        self.activity = ActivityService(session, owner_id=owner_id, actor_role=actor_role)
        self.storage = CaseStorage(Path(settings.upload_dir))

    def accept_uploads(self, files: list[tuple[str, bytes]]) -> DicomStudyRecord:
        payloads = _expand(files, self.settings.max_upload_size_mb * 1024 * 1024)
        return self._accept(payloads, transport="upload")

    def accept_retrieved(self, payloads: list[bytes], *, partial: bool = False) -> DicomStudyRecord:
        if partial:
            return self._refuse_immediately(
                payloads_for_hash=payloads,
                code=PARTIAL_TRANSFER,
                detail="DICOMweb retrieval did not return every listed instance. Preprocessing did not start.",
            )
        if not payloads:
            return self._refuse_immediately(
                payloads_for_hash=[],
                code=RETRIEVAL_FAILED,
                detail="DICOMweb retrieval returned no instances. Preprocessing did not start.",
            )
        return self._accept(payloads, transport="dicomweb")

    def confirm(
        self,
        study_row_id: str,
        assignments: list[dict],
        *,
        actor: str,
    ) -> DicomStudyRecord:
        study = self._owned_study(study_row_id)
        latest = _latest_run(self.session, study.study_row_id)
        if latest is None or not json.loads(latest.provenance_json).get("reader_intervention_possible"):
            raise AppError(
                ErrorCode.INVALID_CASE_STATE,
                "This study is not waiting for a modality assignment.",
                status_code=409,
                case_id=study.case_id,
            )
        recorded_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        overrides = []
        for item in assignments:
            modality = str(item.get("modality") or "")
            series_uid = str(item.get("series_instance_uid") or "")
            reason = item.get("reason")
            overrides.append(
                {
                    "series_instance_uid": series_uid,
                    "modality": modality,
                    "actor": actor,
                    "recorded_at": recorded_at,
                    "reason": str(reason)[:200] if reason else None,
                }
            )
        study.overrides_json = json.dumps(overrides)
        study.status = "preprocessing"
        case = self.session.get(CaseRecord, study.case_id)
        if case is not None:
            case.status = CaseStatus.PREPROCESSING.value
            case.error_code = None
            case.error_detail = None
        job = self._queue_job(study.case_id)
        study.updated_at = datetime.now(timezone.utc)
        self.activity.record(
            "dicom.modality_confirmed",
            entity_type="case",
            entity_id=study.case_id,
            detail=f"study_row_id={study.study_row_id};job_id={job.job_id}",
        )
        self.session.flush()
        return study

    def get_study(self, study_row_id: str) -> dict:
        study = self._owned_study(study_row_id)
        self.activity.record_read(
            "dicom.study_viewed",
            entity_type="case",
            entity_id=study.case_id,
            detail=f"study_row_id={study.study_row_id}",
        )
        return study_payload(self.session, study)

    def _accept(self, payloads: list[bytes], *, transport: str) -> DicomStudyRecord:
        if len(payloads) > _MAX_INSTANCES:
            return self._refuse_immediately(
                payloads_for_hash=[],
                code=PREPROCESSING_RESOURCE_FAILURE,
                detail="The study has more instances than this service will hold in one run.",
            )
        stored: list[tuple[bytes, str, dict]] = []
        for payload in payloads:
            original = hashlib.sha256(payload).hexdigest()
            try:
                cleaned, manifest = deidentify_bytes(payload)
            except DeidentificationRefusal:
                return self._refuse_immediately(
                    payloads_for_hash=[],
                    code=UNSUPPORTED_IDENTIFYING_CONTENT,
                    detail=(
                        "A DICOM object declared burned-in annotation or could not be "
                        "rewritten. It was not stored. Inference was not started."
                    ),
                )
            except Exception:
                logger.warning("dicom_deidentify_failed", extra={"reason": "unreadable"})
                return self._refuse_immediately(
                    payloads_for_hash=[],
                    code=CORRUPT_DICOM,
                    detail="A file could not be read as DICOM. It was not stored. Inference was not started.",
                )
            stored.append((cleaned, original, manifest.as_dict()))
        case = self.cases.create_case()
        case.status = CaseStatus.PREPROCESSING.value
        root = self.storage.paths_for(case.case_id).root
        source_dir = root / "dicom" / "source"
        source_dir.mkdir(parents=True, exist_ok=True)
        inventory = []
        for index, (cleaned, original, manifest) in enumerate(stored):
            path = source_dir / f"{index:04d}.dcm"
            path.write_bytes(cleaned)
            inventory.append(
                {
                    "stored_name": path.name,
                    "stored_sha256": hashlib.sha256(cleaned).hexdigest(),
                    "original_sha256": original,
                    "deidentification": manifest,
                }
            )
        study = DicomStudyRecord(
            study_row_id=str(uuid4()),
            case_id=case.case_id,
            user_id=self.owner_id,
            transport=transport,
            status="queued",
            deidentification_json=json.dumps(
                {
                    "profile": DEID_PROFILE_ID,
                    "stored_object": "deidentified_working_copy",
                    "original_bytes_retained": False,
                    "instances": inventory,
                }
            ),
            instance_count=len(stored),
        )
        self.session.add(study)
        job = self._queue_job(case.case_id)
        self.activity.record(
            "dicom.study_received",
            entity_type="case",
            entity_id=case.case_id,
            detail=f"study_row_id={study.study_row_id};job_id={job.job_id};transport={transport}",
        )
        self.session.flush()
        logger.info(
            "dicom_study_queued",
            extra={"case_id": case.case_id, "status": study.status, "job_id": job.job_id},
        )
        return study

    def _refuse_immediately(
        self,
        *,
        payloads_for_hash: list[bytes],
        code: str,
        detail: str,
    ) -> DicomStudyRecord:
        case = self.cases.create_case()
        case.status = CaseStatus.REFUSED.value
        case.error_code = code
        case.error_detail = detail
        study = DicomStudyRecord(
            study_row_id=str(uuid4()),
            case_id=case.case_id,
            user_id=self.owner_id,
            transport="upload",
            status="refused",
            error_code=code,
            error_detail=detail,
            instance_count=len(payloads_for_hash),
            deidentification_json=json.dumps(
                {
                    "profile": DEID_PROFILE_ID,
                    "stored_object": None,
                    "original_bytes_retained": False,
                    "instances": [],
                }
            ),
        )
        self.session.add(study)
        self.session.flush()
        provenance = {
            "schema_version": 1,
            "profile": PROFILE_ID,
            "profile_version": PROFILE_VERSION,
            "status": "refused",
            "reason_code": code,
            "detail": detail,
            "reader_intervention_possible": False,
            "retry_possible": False,
            "inference_eligible": False,
            "stages": [
                {
                    "name": "instance_validation",
                    "status": "failed",
                    "reason_code": code,
                    "detail": detail,
                    "parameters": {},
                    "software": None,
                    "transform_sha256": None,
                    "mask_sha256": None,
                }
            ],
            "series": [],
            "similarity": {
                "status": "not_run",
                "treated_as_pass": False,
                "source": None,
                "input_checksums": {},
                "detail": "Input similarity was not run.",
            },
            "pipeline_order": ["instance_validation"],
            "software_versions": {},
            "modality_assignment": {"state": "not_run", "slots": {}, "overrides": []},
            "instances": [],
            "deidentification": {"profile": DEID_PROFILE_ID, "status": "not_stored"},
        }
        provenance["disclaimer"] = preprocessing_disclaimer(
            "provenance is incomplete; the object was refused before preprocessing stages ran; "
            "SRI24 registration was not run; skull stripping was not run; missing steps are not a successful conversion"
        )
        self.session.add(
            DicomPreprocessingRunRecord(
                run_id=str(uuid4()),
                study_row_id=study.study_row_id,
                case_id=case.case_id,
                job_id=None,
                attempt=0,
                profile=PROFILE_ID,
                profile_version=PROFILE_VERSION,
                status="refused",
                inference_eligible=False,
                provenance_json=json.dumps(provenance),
            )
        )
        self.activity.record(
            "dicom.preprocessing_refused",
            entity_type="case",
            entity_id=case.case_id,
            detail=f"study_row_id={study.study_row_id};reason={code}",
        )
        self.session.flush()
        return study

    def _queue_job(self, case_id: str) -> JobRecord:
        job = self.jobs.create_job(
            case_id,
            JobType.DICOM_PREPROCESS,
            inference_source="not_applicable",
            model_version=PROFILE_ID,
            user_id=self.owner_id,
        )
        attach_outbox(self.session, job.job_id)
        return job

    def _owned_study(self, study_row_id: str) -> DicomStudyRecord:
        study = self.session.get(DicomStudyRecord, study_row_id)
        if study is None or (self.owner_id is not None and study.user_id != self.owner_id):
            raise AppError(
                ErrorCode.DICOM_STUDY_NOT_FOUND,
                "No DICOM study exists for the given identifier.",
                status_code=404,
            )
        return study


def execute_dicom_job(session: Session, job_id: str, upload_root: Path) -> None:
    """Run one DICOM_PREPROCESS job. Does not call the segmentation model."""
    job = session.get(JobRecord, job_id)
    if job is None or job.job_type != JobType.DICOM_PREPROCESS.value:
        return
    if job.status == "COMPLETED":
        return
    existing = (
        session.query(DicomPreprocessingRunRecord)
        .filter(
            DicomPreprocessingRunRecord.job_id == job.job_id,
            DicomPreprocessingRunRecord.attempt == int(job.attempt or 0),
        )
        .all()
    )
    if any(run.status in _TERMINAL_RUN for run in existing):
        _apply_run_to_case(session, job, next(run for run in existing if run.status in _TERMINAL_RUN))
        if job.status == "RUNNING":
            JobService(session).complete_job(job.job_id)
        session.commit()
        return
    study = (
        session.query(DicomStudyRecord)
        .filter(DicomStudyRecord.case_id == job.case_id)
        .one_or_none()
    )
    if study is None:
        JobService(session).fail_job(
            job.job_id,
            ErrorCode.JOB_INTERRUPTED,
            "This DICOM job was interrupted and the study is no longer available.",
        )
        session.commit()
        return
    study.status = "preprocessing"
    case = session.get(CaseRecord, job.case_id)
    if case is not None:
        case.status = CaseStatus.PREPROCESSING.value
    job.execution_phase = "dicom_preprocess"
    source_dir = CaseStorage(upload_root).paths_for(job.case_id).root / "dicom" / "source"
    payloads = [path.read_bytes() for path in sorted(source_dir.glob("*.dcm"))]
    instances = [parse_dicom(payload) for payload in payloads]
    overrides = _overrides(study.overrides_json)
    deidentification = json.loads(study.deidentification_json) if study.deidentification_json else None
    engine, toolchain_state = _configured_engine()
    work_dir = None
    if engine is not None:
        # One fresh folder per attempt: a retried or recovered job never reuses a partial one.
        work_dir = (
            CaseStorage(upload_root).paths_for(job.case_id).root
            / "dicom" / "preprocessed" / f"attempt_{int(job.attempt or 0)}_{uuid4().hex[:8]}"
        )
    document = preprocess(
        instances,
        overrides=overrides,
        transport=study.transport,
        deidentification=deidentification,
        engine=engine,
        work_dir=work_dir,
    )
    document["toolchain"] = toolchain_state
    contract_passed = inference_eligible(document)
    document["contract_passed"] = contract_passed
    # This build never hands a converted study to the segmentation model (ED-7).
    # A study that met the contract is recorded as preprocessed and refused for
    # inference with its own reason; every other study keeps its pipeline reason.
    document["inference_eligible"] = False
    if contract_passed:
        document["reason_code"] = DICOM_INFERENCE_HANDOFF_NOT_ENABLED
        document["detail"] = (
            "The study was brought to the training input contract and its model inputs were recorded. "
            "Handing converted studies to segmentation is not enabled in this build; external validation "
            "is pending (Item 20)."
        )
    _assert_input_unused(upload_root, job.case_id)
    run = DicomPreprocessingRunRecord(
        run_id=str(uuid4()),
        study_row_id=study.study_row_id,
        case_id=job.case_id,
        job_id=job.job_id,
        attempt=int(job.attempt or 0),
        profile=document.get("profile") or PROFILE_ID,
        profile_version=int(document.get("profile_version") or PROFILE_VERSION),
        status=document["status"],
        inference_eligible=False,
        provenance_json=json.dumps(document),
    )
    session.add(run)
    _apply_document(session, study, case, document)
    JobService(session).complete_job(job.job_id)
    action = (
        "dicom.preprocessing_awaiting_review"
        if document["status"] == "awaiting_review"
        else "dicom.preprocessing_contract_passed"
        if contract_passed
        else "dicom.preprocessing_refused"
    )
    ActivityService(session, owner_id=job.user_id, actor_role=DICOM_PIPELINE_ACTOR).record(
        action,
        entity_type="case",
        entity_id=job.case_id,
        detail=f"study_row_id={study.study_row_id};reason={document.get('reason_code')}",
    )
    session.commit()
    logger.info(
        "dicom_preprocess_finished",
        extra={
            "job_id": job.job_id,
            "case_id": job.case_id,
            "status": document["status"],
            "reason": document.get("reason_code"),
        },
    )


def _configured_engine():
    """The verified clinical-dicom-v2 engine, or None (then the pipeline is clinical-dicom-v1).

    Returns ``(engine, state)``. ``state`` is recorded on the provenance
    document: whether a toolchain was configured, whether every pin verified,
    and the reasons when not. It holds no paths.
    """
    from app.core.config import get_settings
    from app.dicom.preprocess_engine import PreprocessingEngine, Toolchain

    toolchain = Toolchain.from_settings(get_settings())
    if toolchain is None:
        return None, {"configured": False, "verified": False, "problems": []}
    problems = toolchain.problems()
    if problems:
        logger.warning("dicom_toolchain_unverified", extra={"problems": problems})
        return None, {"configured": True, "verified": False, "problems": problems}
    return PreprocessingEngine(toolchain), {"configured": True, "verified": True, "problems": [],
                                            "device": toolchain.device, "threads": toolchain.threads,
                                            "timeout_s": toolchain.timeout_s}


def case_blocks_inference(session: Session, case_id: str) -> bool:
    """A DICOM study is blocked unless its latest run is inference-eligible.

    Only the most recent attempt counts: an earlier eligible run never outlives
    a later failure, and two runs sharing the latest attempt number are
    contradictory, so the study stays blocked. The stored flag is not trusted on
    its own: the run's stored provenance must also pass the contract
    (``app.dicom.eligibility``, Item 20G). NIfTI cases have no DICOM row and are
    unchanged.
    """
    study = (
        session.query(DicomStudyRecord)
        .filter(DicomStudyRecord.case_id == case_id)
        .one_or_none()
    )
    if study is None:
        return False
    runs = (
        session.query(DicomPreprocessingRunRecord)
        .filter(DicomPreprocessingRunRecord.study_row_id == study.study_row_id)
        .all()
    )
    if not runs:
        return True
    latest_attempt = max(int(run.attempt or 0) for run in runs)
    latest = [run for run in runs if int(run.attempt or 0) == latest_attempt]
    if len(latest) != 1:
        return True
    run = latest[0]
    if not run.inference_eligible:
        return True
    try:
        document = json.loads(run.provenance_json)
    except (TypeError, ValueError):
        return True
    return not inference_eligible(document)


def dicom_recovery_decision(session: Session, job: JobRecord) -> str:
    """How to treat an interrupted DICOM job.

    ``complete`` — a refusal or a reader hold is already stored.
    ``fail`` — a terminal pipeline failure is already stored.
    ``requeue`` — no decision was stored, or a running row was closed as interrupted.
    """
    runs = (
        session.query(DicomPreprocessingRunRecord)
        .filter(DicomPreprocessingRunRecord.job_id == job.job_id)
        .all()
    )
    if any(run.status in {"refused", "awaiting_review", "completed"} for run in runs):
        return "complete"
    interrupted = False
    for run in runs:
        if run.status != "running":
            continue
        run.status = "failed"
        run.inference_eligible = False
        try:
            document = json.loads(run.provenance_json)
        except (TypeError, ValueError):
            document = {}
        document["status"] = "failed"
        document["reason_code"] = WORKER_INTERRUPTED
        document["inference_eligible"] = False
        run.provenance_json = json.dumps(document)
        interrupted = True
    if interrupted or not runs:
        return "requeue"
    return "fail"


def abort_dicom_job(session: Session, job_id: str, code: str, message: str) -> bool:
    """Fail a DICOM job that timed out or crashed. Returns whether it was one."""
    job = session.get(JobRecord, job_id)
    if job is None or job.job_type != JobType.DICOM_PREPROCESS.value:
        return False
    if job.status in {"COMPLETED", "FAILED"}:
        return True
    JobService(session).fail_job(job_id, code, message)
    study = (
        session.query(DicomStudyRecord)
        .filter(DicomStudyRecord.case_id == job.case_id)
        .one_or_none()
    )
    if study is not None and study.status in {"queued", "preprocessing"}:
        study.status = "failed"
        study.error_code = code
        study.error_detail = message
    case = session.get(CaseRecord, job.case_id)
    if case is not None and case.status == CaseStatus.PREPROCESSING.value:
        case.status = CaseStatus.FAILED.value
        case.error_code = code
        case.error_detail = message
    return True


def study_payload(session: Session, study: DicomStudyRecord) -> dict:
    runs = (
        session.query(DicomPreprocessingRunRecord)
        .filter(DicomPreprocessingRunRecord.study_row_id == study.study_row_id)
        .order_by(DicomPreprocessingRunRecord.created_at.asc())
        .all()
    )
    latest = runs[-1] if runs else None
    document = json.loads(latest.provenance_json) if latest is not None else None
    job = (
        session.query(JobRecord)
        .filter(JobRecord.case_id == study.case_id, JobRecord.job_type == JobType.DICOM_PREPROCESS.value)
        .order_by(JobRecord.created_at.desc())
        .first()
    )
    if document is None:
        disclaimer = preprocessing_disclaimer(
            "provenance has not been recorded yet; no preprocessing stage has completed; "
            "SRI24 registration was not run; skull stripping was not run; missing steps are not a successful conversion"
        )
        stages: list[dict] = []
        series: list[dict] = []
        similarity = {"status": "not_run", "treated_as_pass": False, "source": None}
        reader = False
        retry = False
        reason = study.error_code
        detail = study.error_detail
        eligible = False
    else:
        disclaimer = document.get("disclaimer") or preprocessing_disclaimer(
            "provenance is incomplete"
        )
        stages = document.get("stages") or []
        series = document.get("series") or []
        similarity = document.get("similarity") or {"status": "not_run", "treated_as_pass": False}
        reader = bool(document.get("reader_intervention_possible"))
        retry = bool(document.get("retry_possible"))
        reason = document.get("reason_code")
        detail = document.get("detail")
        eligible = False
    return {
        "study_row_id": study.study_row_id,
        "case_id": study.case_id,
        "transport": study.transport,
        "status": study.status,
        "inference_eligible": eligible,
        "error_code": reason,
        "error_detail": detail,
        "reader_intervention_possible": reader,
        "retry_possible": retry,
        "disclaimer": disclaimer,
        "display_calibration_note": DISPLAY_CALIBRATION_NOTE,
        "profile": PROFILE_ID,
        "profile_version": PROFILE_VERSION,
        "deidentification_profile": DEID_PROFILE_ID,
        "stages": stages,
        "series": series,
        "similarity": similarity,
        "job_id": job.job_id if job is not None else None,
        "runs": [
            {
                "run_id": run.run_id,
                "status": run.status,
                "attempt": run.attempt,
                "inference_eligible": run.inference_eligible,
                "created_at": run.created_at.isoformat() if run.created_at else None,
            }
            for run in runs
        ],
    }


def _apply_document(session: Session, study: DicomStudyRecord, case: CaseRecord | None, document: dict) -> None:
    del session
    study.status = document["status"]
    study.error_code = document.get("reason_code")
    study.error_detail = document.get("detail")
    study.study_instance_uid = document.get("study_instance_uid")
    study.updated_at = datetime.now(timezone.utc)
    if case is None:
        return
    status = document["status"]
    if status == "awaiting_review":
        case.status = CaseStatus.AWAITING_REVIEW.value
    elif status == "failed":
        case.status = CaseStatus.FAILED.value
    else:
        case.status = CaseStatus.REFUSED.value
    case.error_code = document.get("reason_code")
    case.error_detail = document.get("detail")
    if case.status == CaseStatus.READY.value:
        case.status = CaseStatus.REFUSED.value


def _apply_run_to_case(session: Session, job: JobRecord, run: DicomPreprocessingRunRecord) -> None:
    study = (
        session.query(DicomStudyRecord)
        .filter(DicomStudyRecord.case_id == job.case_id)
        .one_or_none()
    )
    case = session.get(CaseRecord, job.case_id)
    try:
        document = json.loads(run.provenance_json)
    except (TypeError, ValueError):
        document = {"status": run.status, "reason_code": None, "detail": None}
    if study is not None:
        _apply_document(session, study, case, document)


def _overrides(payload: str | None) -> list[ReaderOverride]:
    if not payload:
        return []
    try:
        raw = json.loads(payload)
    except ValueError:
        return []
    overrides = []
    for item in raw:
        overrides.append(
            ReaderOverride(
                series_instance_uid=str(item.get("series_instance_uid") or ""),
                modality=str(item.get("modality") or ""),
                actor=str(item.get("actor") or ""),
                recorded_at=str(item.get("recorded_at") or ""),
                reason=item.get("reason"),
            )
        )
    return overrides


def _latest_run(session: Session, study_row_id: str) -> DicomPreprocessingRunRecord | None:
    return (
        session.query(DicomPreprocessingRunRecord)
        .filter(DicomPreprocessingRunRecord.study_row_id == study_row_id)
        .order_by(DicomPreprocessingRunRecord.created_at.desc())
        .first()
    )


def _assert_input_unused(upload_root: Path, case_id: str) -> None:
    input_dir = CaseStorage(upload_root).paths_for(case_id).input_dir
    if any(input_dir.glob("*.nii")) or any(input_dir.glob("*.nii.gz")):
        raise RuntimeError("DICOM preprocessing must not write model inputs")


def _expand(files: list[tuple[str, bytes]], max_bytes: int) -> list[bytes]:
    payloads: list[bytes] = []
    total = 0
    for name, payload in files:
        if _looks_like_zip(name, payload):
            nested = _unzip(payload, max_bytes)
            for item in nested:
                total += len(item)
                if total > max_bytes:
                    raise AppError(
                        ErrorCode.CASE_TOO_LARGE,
                        "The DICOM upload exceeds the configured size limit.",
                        status_code=413,
                    )
            payloads.extend(nested)
            continue
        total += len(payload)
        if total > max_bytes:
            raise AppError(
                ErrorCode.CASE_TOO_LARGE,
                "The DICOM upload exceeds the configured size limit.",
                status_code=413,
            )
        payloads.append(payload)
    if not payloads:
        raise AppError(
            CORRUPT_DICOM,
            "No DICOM objects were included in the upload.",
            status_code=422,
        )
    return payloads


def _looks_like_zip(name: str, payload: bytes) -> bool:
    return name.lower().endswith(".zip") or payload[:2] == b"PK"


def _unzip(payload: bytes, max_bytes: int) -> list[bytes]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise AppError(
            CORRUPT_DICOM,
            "The archive could not be read. No files were stored.",
            status_code=422,
        ) from exc
    extracted: list[bytes] = []
    total = 0
    for info in archive.infolist():
        if info.is_dir():
            continue
        parts = Path(info.filename).parts
        if not parts or ".." in parts or parts[0].startswith("/"):
            raise AppError(
                CORRUPT_DICOM,
                "The archive was not stored.",
                status_code=422,
            )
        if info.file_size > max_bytes:
            raise AppError(
                ErrorCode.CASE_TOO_LARGE,
                "The DICOM upload exceeds the configured size limit.",
                status_code=413,
            )
        total += info.file_size
        if total > max_bytes:
            raise AppError(
                ErrorCode.CASE_TOO_LARGE,
                "The DICOM upload exceeds the configured size limit.",
                status_code=413,
            )
        extracted.append(archive.read(info))
    return extracted
