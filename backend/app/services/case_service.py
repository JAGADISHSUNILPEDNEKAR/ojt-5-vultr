from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.constants import (
    ALL_MODALITIES,
    ALLOWED_NIFTI_EXTENSIONS,
    REQUIRED_MODALITIES,
    CaseStatus,
    ErrorCode,
    JobStatus,
)
from app.core.errors import AppError
from app.db.models import CaseFileRecord, CaseRecord, JobRecord
from app.schemas.cases import (
    CaseResponse,
    CaseSummary,
    CaseValidationReport,
    ModalityFileInfo,
    SpatialChecks,
)
from app.services.activity import ActivityService
from app.services.case_guard import case_files_guard
from app.services.ingest_deidentify import (
    PROFILE_LABEL,
    IngestRejected,
    apply_stored_nifti,
    merge_file_provenance,
    view_from_stored,
)
from app.storage.filesystem import CaseStorage
from app.validation.nifti import (
    VolumeInfo,
    assert_spatially_compatible,
    duplicate_content_warnings,
    inspect_nifti,
    orientation_from_affine,
)

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 1024 * 1024
_MUTABLE_STATUSES = {CaseStatus.CREATED, CaseStatus.UPLOADING}
_ACTIVE_JOB_STATUSES = (JobStatus.QUEUED.value, JobStatus.RUNNING.value)


@dataclass(frozen=True)
class CaseDeletionOutcome:
    """What `delete_case` did. Filesystem failure does not restore the rows."""

    case_id: str
    jobs_deleted: int
    files_removed: bool
    files_orphaned: bool

# Validation proves the four volumes are co-registered, finite and non-empty.
# It cannot prove which MRI contrast each one is; that comes from the slot.
MODALITY_IDENTITY_NOTE = (
    "Modality identity (T1, T1ce, T2, FLAIR) is taken from the upload slot. "
    "The service verifies geometry and content integrity but does not "
    "determine MRI contrast from the image data."
)


def nifti_extension(filename: str) -> str:
    name = _client_basename(filename).lower()
    if name.endswith(".nii.gz"):
        return ".nii.gz"
    if name.endswith(".nii"):
        return ".nii"
    raise AppError(
        ErrorCode.INVALID_EXTENSION,
        "Only NIfTI files with extension .nii or .nii.gz are accepted.",
        status_code=422,
    )


def _client_basename(filename: str) -> str:
    return filename.replace("\\", "/").split("/")[-1]


class CaseService:
    def __init__(self, session: Session, settings: Settings, *, owner_id: str | None = None) -> None:
        """`owner_id` scopes every lookup to one account's cases. API requests
        always set it (app.api.deps); None is reserved for trusted internal
        callers such as maintenance scripts."""
        self.session = session
        self.settings = settings
        self.owner_id = owner_id
        self.storage = CaseStorage(Path(settings.upload_dir))
        self.max_case_bytes = settings.max_upload_size_mb * 1024 * 1024
        self.activity = ActivityService(session, owner_id=owner_id)

    def create_case(self) -> CaseRecord:
        now = datetime.now(timezone.utc)
        case = CaseRecord(
            case_id=str(uuid4()),
            user_id=self.owner_id,
            status=CaseStatus.CREATED.value,
            created_at=now,
            updated_at=now,
        )
        self.session.add(case)
        self.session.flush()
        self.storage.prepare_case(case.case_id)
        self._write_metadata(case)
        logger.info(
            "case_created",
            extra={"case_id": case.case_id, "validation_result": CaseStatus.CREATED.value},
        )
        self.activity.record("case.created", entity_type="case", entity_id=case.case_id)
        return case

    def list_cases(self, *, limit: int = 25, offset: int = 0) -> list[CaseRecord]:
        """The owner's cases, newest first.

        Scoped exactly like `get_case`: an unscoped service (maintenance
        scripts) sees everything, an API-scoped one sees only its owner's rows.
        """
        query = self.session.query(CaseRecord)
        if self.owner_id is not None:
            query = query.filter(CaseRecord.user_id == self.owner_id)
        return (
            query.order_by(CaseRecord.created_at.desc(), CaseRecord.case_id.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )

    def count_cases(self) -> int:
        """How many cases the owner has, for paging the worklist."""
        query = self.session.query(CaseRecord)
        if self.owner_id is not None:
            query = query.filter(CaseRecord.user_id == self.owner_id)
        return query.count()

    def delete_case(self, case_id: str, *, record_activity: bool = True) -> CaseDeletionOutcome:
        """Delete a case, its jobs, its results and every file on disk.

        Irreversible, and owner-scoped through `get_case`, so one account can
        never delete another's case — and cannot learn that it exists either.
        `record_activity=False` is only for the retention sweep, which records
        its own system-actor events. The HTTP route keeps the default and still
        records `case.deleted` for the signed-in account.

        An active job holds the case's input directory open, and deleting it
        underneath the worker would turn a user's delete into a confusing job
        failure. So a case with a QUEUED or RUNNING job is refused with 409
        rather than half-deleted; the caller waits for the job to finish.
        The check and the row deletion commit share `case_files_guard` with
        job submission, so a job cannot become queued after the check and
        before the rows are gone.

        The stored path is validated before any row is deleted. The database
        rows are then committed, and only then is the directory removed. If
        the filesystem removal fails, the case is already invisible to every
        endpoint and the leftover directory is unreachable — the opposite
        order could leave a case listed with no files behind it. A filesystem
        error does not restore the rows.
        """
        with case_files_guard(self.session):
            # Drop cached jobs so a QUEUED row committed by another session
            # before we took the guard is visible.
            self.session.expire_all()
            case = self.get_case(case_id)
            active = (
                self.session.query(JobRecord.job_id)
                .filter(
                    JobRecord.case_id == case.case_id,
                    JobRecord.status.in_(_ACTIVE_JOB_STATUSES),
                )
                .first()
            )
            if active is not None:
                raise AppError(
                    ErrorCode.CASE_HAS_ACTIVE_JOB,
                    "This case has an analysis in progress. Wait for it to finish, "
                    "then delete the case.",
                    status_code=409,
                    case_id=case_id,
                )

            # Refuse an unsafe path before the rows are committed. A missing
            # directory is not unsafe: the caller's intent is that it be gone.
            self.storage.validated_case_root(case_id)

            job_count = (
                self.session.query(JobRecord)
                .filter(JobRecord.case_id == case.case_id)
                .count()
            )
            # Cascades to case_files, jobs and results (see app/db/models.py).
            self.session.delete(case)
            self.session.flush()
            # Commit before any filesystem work so an OSError cannot roll the
            # rows back through `get_session`. The guard stays held until this
            # commit returns, which is what keeps job submission out of the gap.
            self.session.commit()

        # A filesystem error must not undo the row deletion. The leftover
        # bytes are an operator problem with a log line to find them by.
        try:
            removed = self.storage.delete_case(case_id)
            orphaned = False
        except OSError:
            logger.exception("case_files_orphaned", extra={"case_id": case_id})
            removed = False
            orphaned = True

        logger.info(
            "case_deleted",
            extra={
                "case_id": case_id,
                "jobs_deleted": job_count,
                "files_removed": removed,
            },
        )
        if record_activity:
            # Recorded after the rows are gone and deliberately not linked to
            # them by a foreign key: who deleted a case has to outlive the case.
            self.activity.record(
                "case.deleted",
                entity_type="case",
                entity_id=case_id,
                detail=f"{job_count} analyses removed",
            )
        return CaseDeletionOutcome(
            case_id=case_id,
            jobs_deleted=job_count,
            files_removed=removed,
            files_orphaned=orphaned,
        )

    def get_artifact_file(self, case_id: str, artifact: str) -> Path:
        """Return the stored NIfTI path for an allowlisted viewer artifact."""
        self.get_case(case_id)
        return self.storage.resolve_artifact(case_id, artifact)

    def get_case(self, case_id: str) -> CaseRecord:
        case = self.session.get(CaseRecord, case_id)
        # Another account's case is indistinguishable from a missing one, so
        # identifiers cannot be probed for existence.
        if case is None or (self.owner_id is not None and case.user_id != self.owner_id):
            raise AppError(
                ErrorCode.CASE_NOT_FOUND,
                "No case exists for the given identifier.",
                status_code=404,
                case_id=case_id,
            )
        return case

    async def add_file(self, case_id: str, modality: str, upload: UploadFile) -> CaseRecord:
        modality = modality.lower()
        if modality not in ALL_MODALITIES:
            raise AppError(
                ErrorCode.INVALID_MODALITY,
                f"Unknown modality '{modality}'. Expected one of {', '.join(ALL_MODALITIES)}.",
                status_code=400,
                case_id=case_id,
            )

        case = self.get_case(case_id)
        if CaseStatus(case.status) not in _MUTABLE_STATUSES:
            raise AppError(
                ErrorCode.CASE_NOT_MUTABLE,
                f"Case is {case.status} and cannot accept additional files.",
                status_code=400,
                case_id=case_id,
            )

        if any(existing.modality == modality for existing in case.files):
            raise AppError(
                ErrorCode.DUPLICATE_MODALITY,
                f"Modality '{modality.upper()}' was already uploaded for this case.",
                status_code=400,
                case_id=case_id,
            )

        # The client name is used only to choose .nii or .nii.gz. It is not
        # stored, logged, or returned. Path components cannot leave the case
        # directory: the storage name is the modality.
        client_name = _client_basename(upload.filename or "upload.nii.gz")
        try:
            extension = nifti_extension(client_name)
        except AppError as exc:
            exc.case_id = case_id
            raise

        remaining = self.max_case_bytes - case.total_bytes
        if remaining <= 0:
            raise AppError(
                ErrorCode.CASE_TOO_LARGE,
                f"Case exceeds the configured limit of {self.settings.max_upload_size_mb} MB.",
                status_code=413,
                case_id=case_id,
            )

        stored_name = f"{modality}{extension}"
        destination = self.storage.destination_for(case_id, stored_name)
        destination.parent.mkdir(parents=True, exist_ok=True)

        started = time.perf_counter()
        await _stream_to_disk(upload, destination, remaining, case_id)
        try:
            outcome = apply_stored_nifti(destination)
            info = inspect_nifti(destination, is_segmentation=(modality == "seg"), case_id=case_id)
        except AppError as exc:
            destination.unlink(missing_ok=True)
            exc.case_id = case_id
            if isinstance(exc, IngestRejected):
                logger.info(
                    "ingest_deidentification_rejected",
                    extra={
                        "case_id": case_id,
                        "modality": modality,
                        "validation_result": exc.reason,
                    },
                )
                self.activity.record(
                    "case.ingest_rejected",
                    entity_type="case",
                    entity_id=case_id,
                    changed_fields=["ingest_deidentification"],
                    detail=f"{PROFILE_LABEL}; metadata requires review; {exc.reason}",
                )
            raise
        size_bytes = destination.stat().st_size
        if size_bytes > remaining:
            destination.unlink(missing_ok=True)
            raise AppError(
                ErrorCode.CASE_TOO_LARGE,
                "Upload exceeds the remaining case size limit.",
                status_code=413,
                case_id=case_id,
            )

        duration_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "modality_uploaded",
            extra={
                "case_id": case_id,
                "modality": modality,
                "duration_ms": duration_ms,
                "validation_result": "accepted",
            },
        )
        logger.info(
            "ingest_deidentification_applied",
            extra={
                "case_id": case_id,
                "modality": modality,
                "validation_result": "applied",
            },
        )

        record = CaseFileRecord(
            case_id=case_id,
            modality=modality,
            stored_relpath=self.storage.relative_to_root(destination),
            original_filename=stored_name,
            size_bytes=size_bytes,
            shape_json=json.dumps(list(info.shape)),
            affine_json=json.dumps(info.affine),
            spacing_json=json.dumps(list(info.spacing)),
            warnings_json=json.dumps(info.warnings),
            content_sha256=info.content_sha256,
        )
        self.session.add(record)
        case.files.append(record)
        case.status = CaseStatus.UPLOADING.value
        case.total_bytes += size_bytes
        if modality == "seg":
            case.has_ground_truth = True
        case.ingest_deidentification_json = merge_file_provenance(
            case.ingest_deidentification_json,
            modality,
            outcome,
            datetime.now(timezone.utc),
        )
        self.session.flush()
        self._write_metadata(case)
        self.activity.record(
            "case.ingest_deidentified",
            entity_type="case",
            entity_id=case_id,
            changed_fields=["ingest_deidentification"],
            detail=f"{PROFILE_LABEL}; slot {modality}",
        )
        return case

    def attach_prepared_volume(self, case_id: str, modality: str, source: Path) -> CaseRecord:
        """Copy a server-produced model input into ``input/<modality>.nii.gz`` (DICOM handoff, ED-15).

        Used only for volumes this server wrote itself (clinical-dicom-v2 model
        inputs): there is no client file name and no upload stream. The volume is
        inspected with the same validator as an uploaded NIfTI and recorded as a
        normal case file, so ``complete_case`` and inference see exactly what a
        NIfTI upload would give them. The case must be in an uploadable state.
        """
        modality = modality.lower()
        if modality not in REQUIRED_MODALITIES:
            raise AppError(ErrorCode.INVALID_MODALITY, f"Unknown modality '{modality}'.",
                           status_code=400, case_id=case_id)
        case = self.get_case(case_id)
        if CaseStatus(case.status) not in _MUTABLE_STATUSES:
            raise AppError(ErrorCode.CASE_NOT_MUTABLE,
                           f"Case is {case.status} and cannot accept additional files.",
                           status_code=400, case_id=case_id)
        if any(existing.modality == modality for existing in case.files):
            raise AppError(ErrorCode.DUPLICATE_MODALITY,
                           f"Modality '{modality.upper()}' was already attached for this case.",
                           status_code=400, case_id=case_id)
        stored_name = f"{modality}.nii.gz"
        destination = self.storage.destination_for(case_id, stored_name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(stored_name + ".tmp")
        partial.write_bytes(Path(source).read_bytes())
        partial.replace(destination)
        try:
            info = inspect_nifti(destination, is_segmentation=False, case_id=case_id)
        except AppError:
            destination.unlink(missing_ok=True)
            raise
        size_bytes = destination.stat().st_size
        record = CaseFileRecord(
            case_id=case_id,
            modality=modality,
            stored_relpath=self.storage.relative_to_root(destination),
            original_filename=stored_name,
            size_bytes=size_bytes,
            shape_json=json.dumps(list(info.shape)),
            affine_json=json.dumps(info.affine),
            spacing_json=json.dumps(list(info.spacing)),
            warnings_json=json.dumps(info.warnings),
            content_sha256=info.content_sha256,
        )
        self.session.add(record)
        case.files.append(record)
        case.status = CaseStatus.UPLOADING.value
        case.total_bytes += size_bytes
        self.session.flush()
        self._write_metadata(case)
        return case

    def complete_case(self, case_id: str) -> CaseRecord:
        case = self.get_case(case_id)
        if CaseStatus(case.status) not in {CaseStatus.CREATED, CaseStatus.UPLOADING}:
            if CaseStatus(case.status) == CaseStatus.READY:
                return case
            raise AppError(
                ErrorCode.CASE_NOT_MUTABLE,
                f"Case is {case.status} and cannot be validated.",
                status_code=400,
                case_id=case_id,
            )

        present = {file.modality for file in case.files}
        missing = [name for name in REQUIRED_MODALITIES if name not in present]
        if missing:
            named = ", ".join(item.upper() for item in missing)
            raise AppError(
                ErrorCode.MISSING_MODALITY,
                f"Required modality '{missing[0].upper()}' is missing."
                if len(missing) == 1
                else f"Required modalities are missing: {named}.",
                status_code=400,
                case_id=case_id,
            )

        case.status = CaseStatus.VALIDATING.value
        self.session.flush()
        started = time.perf_counter()

        try:
            volumes: dict[str, VolumeInfo] = {}
            for file in case.files:
                if file.shape_json and file.affine_json and file.spacing_json:
                    affine = json.loads(file.affine_json)
                    shape = tuple(json.loads(file.shape_json))
                    spacing = tuple(json.loads(file.spacing_json))
                    warnings = json.loads(file.warnings_json) if file.warnings_json else []
                    info = VolumeInfo(
                        shape=shape,
                        affine=affine,
                        spacing=spacing,
                        orientation=orientation_from_affine(affine),
                        warnings=warnings,
                        content_sha256=getattr(file, "content_sha256", None),
                    )
                else:
                    path = Path(self.settings.upload_dir).resolve() / file.stored_relpath
                    info = inspect_nifti(path, is_segmentation=(file.modality == "seg"), case_id=case_id)
                volumes[file.modality] = info
            missing_volumes = [name for name in REQUIRED_MODALITIES if name not in volumes]
            if missing_volumes:
                raise AppError(
                    ErrorCode.MISSING_MODALITY,
                    f"Required modality '{missing_volumes[0].upper()}' could not be validated.",
                    status_code=400,
                    case_id=case_id,
                )
            notes = assert_spatially_compatible(volumes, case_id=case_id)
            notes.append(MODALITY_IDENTITY_NOTE)
            report = self._build_report(
                case, volumes, notes, ready=True,
                extra_warnings=duplicate_content_warnings(volumes),
            )
            case.validation_json = report.model_dump_json()
            case.status = CaseStatus.READY.value
            case.error_code = None
            case.error_detail = None
            result = "READY"
        except AppError as exc:
            case.status = CaseStatus.FAILED.value
            case.error_code = exc.error
            case.error_detail = exc.detail
            report = self._build_report(case, {}, [], ready=False)
            case.validation_json = report.model_dump_json()
            self.session.flush()
            self._write_metadata(case)
            logger.info(
                "case_validation_failed",
                extra={
                    "case_id": case_id,
                    "validation_result": exc.error,
                    "duration_ms": int((time.perf_counter() - started) * 1000),
                },
            )
            raise

        self.session.flush()
        self._write_metadata(case)
        logger.info(
            "case_validated",
            extra={
                "case_id": case_id,
                "validation_result": result,
                "duration_ms": int((time.perf_counter() - started) * 1000),
            },
        )
        return case

    def to_summary(self, case: CaseRecord) -> CaseSummary:
        """One worklist row, with the case's most recent job folded in.

        `case.jobs` is already loaded by the relationship, so this adds no query
        per row.
        """
        latest = max(case.jobs, key=lambda job: job.created_at, default=None)
        result = latest.result if latest is not None else None

        return CaseSummary(
            case_id=case.case_id,
            status=case.status,
            created_at=case.created_at,
            updated_at=case.updated_at,
            subject_id=case.subject_id,
            subject_label=case.subject.label if case.subject is not None else None,
            study_date=case.study_date,
            timepoint_label=case.timepoint_label,
            modalities_present=sorted({f.modality for f in case.files}),
            has_ground_truth=case.has_ground_truth,
            total_bytes=case.total_bytes,
            job_count=len(case.jobs),
            latest_job_id=latest.job_id if latest is not None else None,
            latest_job_status=latest.status if latest is not None else None,
            latest_job_progress=latest.progress if latest is not None else None,
            latest_result_id=result.result_id if result is not None else None,
            error_code=case.error_code,
        )

    def to_response(self, case: CaseRecord, *, message: str | None = None) -> CaseResponse:
        files = [
            ModalityFileInfo(
                modality=item.modality,
                original_filename=Path(item.stored_relpath).name,
                size_bytes=item.size_bytes,
                shape=json.loads(item.shape_json) if item.shape_json else None,
                spacing=json.loads(item.spacing_json) if item.spacing_json else None,
                warnings=json.loads(item.warnings_json) if item.warnings_json else [],
            )
            for item in sorted(case.files, key=lambda row: row.modality)
        ]
        present = [item.modality for item in files]
        validation = (
            CaseValidationReport.model_validate_json(case.validation_json)
            if case.validation_json
            else self._build_report(case, {}, [], ready=case.status == CaseStatus.READY.value)
        )
        payload = CaseResponse(
            case_id=case.case_id,
            status=case.status,
            created_at=case.created_at or datetime.now(timezone.utc),
            subject_id=case.subject_id,
            subject_label=case.subject.label if case.subject is not None else None,
            study_date=case.study_date,
            timepoint_label=case.timepoint_label,
            modalities_present=present,
            has_ground_truth=case.has_ground_truth,
            total_bytes=case.total_bytes,
            files=files,
            validation=validation,
            error=case.error_code,
            detail=case.error_detail,
            inference="not_started",
            ingest_deidentification=view_from_stored(case.ingest_deidentification_json),
        )
        return payload

    def _build_report(
        self,
        case: CaseRecord,
        volumes: dict[str, VolumeInfo],
        notes: list[str],
        *,
        ready: bool,
        extra_warnings: list[str] | None = None,
    ) -> CaseValidationReport:
        present = {file.modality for file in case.files}
        warnings: list[str] = []
        for info in volumes.values():
            warnings.extend(info.warnings)
        warnings.extend(extra_warnings or [])
        spatial_ok = ready and not case.error_code
        return CaseValidationReport(
            modalities={name: name in present for name in ALL_MODALITIES},
            spatial=SpatialChecks(
                shape_consistent=spatial_ok if volumes else None,
                affine_consistent=spatial_ok if volumes else None,
                spacing_consistent=spatial_ok if volumes else None,
                notes=notes,
            ),
            warnings=warnings,
            ready_for_prediction=ready and all(name in present for name in REQUIRED_MODALITIES),
            ready_for_evaluation=ready and "seg" in present,
        )

    def _write_metadata(self, case: CaseRecord) -> None:
        response = self.to_response(case)
        self.storage.write_metadata(case.case_id, response.model_dump(mode="json"))


async def _stream_to_disk(
    upload: UploadFile, destination: Path, max_bytes: int, case_id: str
) -> int:
    written = 0
    try:
        with destination.open("wb") as handle:
            while True:
                chunk = await upload.read(_CHUNK_SIZE)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise AppError(
                        ErrorCode.CASE_TOO_LARGE,
                        "Upload exceeds the remaining case size limit.",
                        status_code=413,
                        case_id=case_id,
                    )
                handle.write(chunk)
    except AppError:
        destination.unlink(missing_ok=True)
        raise
    except OSError:
        destination.unlink(missing_ok=True)
        raise AppError(
            ErrorCode.STORAGE_ERROR,
            "The file could not be stored.",
            status_code=500,
            case_id=case_id,
        ) from None
    if written == 0:
        destination.unlink(missing_ok=True)
        raise AppError(
            ErrorCode.INVALID_NIFTI,
            "Uploaded file is empty.",
            status_code=422,
            case_id=case_id,
        )
    return written
