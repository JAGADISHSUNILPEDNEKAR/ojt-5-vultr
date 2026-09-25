from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from uuid import uuid4

from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import get_settings

from app.core.constants import ErrorCode
from app.core.errors import AppError
from app.db.models import JobRecord, ResultRecord
from app.inference.base import InferenceResult
from app.services.provenance import assess_provenance, sha256_file
from app.storage.filesystem import CaseStorage
from app.schemas.results import (
    EvaluationInfo,
    MeasurementsInfo,
    ProvenanceInfo,
    ResultResponse,
    SegmentationInfo,
)

logger = logging.getLogger(__name__)


class ResultService:
    """Result persistence and retrieval."""

    def __init__(self, session: Session, *, owner_id: str | None = None) -> None:
        """`owner_id` scopes lookups to results of that account's jobs."""
        self.session = session
        self.owner_id = owner_id

    def create_result(
        self,
        job_id: str,
        case_id: str,
        inference_result: InferenceResult,
        measurements: MeasurementsInfo,
        evaluation: EvaluationInfo | None = None,
        *,
        segmentation_path: str | None = None,
    ) -> ResultRecord:
        """Persist a result from a completed inference job.

        `segmentation_path` is the artifact path relative to the case root
        (`jobs/<job_id>/segmentation.nii.gz`). It defaults to the service's
        own relative name only for direct callers that manage storage.
        """
        now = datetime.now(timezone.utc)
        
        metadata = inference_result.metadata.copy()
        if evaluation:
            metadata["evaluation"] = evaluation.model_dump(mode="json")
            
        result = ResultRecord(
            result_id=str(uuid4()),
            job_id=job_id,
            case_id=case_id,
            segmentation_path=segmentation_path or inference_result.segmentation_path,
            measurements_json=measurements.model_dump_json(),
            metadata_json=json.dumps(metadata, default=str),
            created_at=now,
        )
        self.session.add(result)
        self.session.flush()
        logger.info(
            "result_created",
            extra={
                "job_id": job_id,
                "case_id": case_id,
                "result_id": result.result_id,
            },
        )
        return result

    def get_result(self, result_id: str) -> ResultRecord:
        """Look up a result by UUID. Raises RESULT_NOT_FOUND on miss."""
        result = self.session.get(ResultRecord, result_id)
        if result is None or not self._owned(result):
            raise AppError(
                ErrorCode.RESULT_NOT_FOUND,
                "No result exists for the given identifier.",
                status_code=404,
            )
        return result

    def to_response(self, result: ResultRecord) -> ResultResponse:
        """Convert a ResultRecord to an API response.

        Does not expose raw filesystem paths.
        """
        measurements_data = (
            json.loads(result.measurements_json)
            if result.measurements_json
            else {}
        )
        metadata_data = (
            json.loads(result.metadata_json)
            if result.metadata_json
            else {}
        )

        has_segmentation = self._segmentation_exists(result)
        
        try:
            measurements = MeasurementsInfo.model_validate(measurements_data)
        except Exception:
            # Fallback for old records or malformed data
            measurements = MeasurementsInfo(
                synthetic=True,
                description="Failed to parse measurements data",
                foreground_voxels=measurements_data.get("foreground_voxels", 0),
                foreground_volume_mm3=measurements_data.get("foreground_volume_mm3", 0.0),
                foreground_volume_cm3=measurements_data.get("foreground_volume_cm3", 0.0),
            )
            
        eval_data = metadata_data.get("evaluation")
        if eval_data:
            try:
                evaluation = EvaluationInfo.model_validate(eval_data)
            except Exception:
                evaluation = EvaluationInfo(available=False)
        else:
            evaluation = EvaluationInfo(available=False)

        # Never default missing provenance to a plausible value: an absent
        # inference_source is "unknown", an absent synthetic flag is None, and
        # the assessment below marks such a result invalid.
        status, issues = assess_provenance(
            metadata_data,
            record_case_id=result.case_id,
            record_job_id=result.job_id,
            segmentation_available=has_segmentation,
        )
        raw_source = metadata_data.get("inference_source")
        raw_synthetic = metadata_data.get("synthetic")
        raw_inputs = metadata_data.get("input_sha256")
        provenance = ProvenanceInfo(
            inference_source=raw_source if isinstance(raw_source, str) and raw_source else "unknown",
            model_version=metadata_data.get("model_version"),
            checkpoint_id=metadata_data.get("checkpoint_id"),
            synthetic=raw_synthetic if isinstance(raw_synthetic, bool) else None,
            inference_timestamp=metadata_data.get("inference_timestamp"),
            description=metadata_data.get("description"),
            status=status,
            issues=issues,
            case_id=metadata_data.get("case_id"),
            job_id=metadata_data.get("job_id"),
            input_sha256=raw_inputs if isinstance(raw_inputs, dict) else None,
            segmentation_sha256=metadata_data.get("segmentation_sha256"),
        )

        return ResultResponse(
            result_id=result.result_id,
            job_id=result.job_id,
            case_id=result.case_id,
            status="COMPLETED",
            inference_source=provenance.inference_source,
            model_version=provenance.model_version,
            segmentation=SegmentationInfo(available=has_segmentation),
            measurements=measurements,
            evaluation=evaluation,
            provenance=provenance,
            created_at=result.created_at,
        )

    # ── Artifacts ────────────────────────────────────────────────────────────

    def _storage(self) -> CaseStorage:
        return CaseStorage(Path(get_settings().upload_dir))

    def _segmentation_exists(self, result: ResultRecord) -> bool:
        if not result.segmentation_path:
            return False
        try:
            self._storage().resolve_result_segmentation(result.case_id, result.segmentation_path)
        except AppError:
            return False
        return True

    def get_segmentation_file(self, result_id: str) -> Path:
        """The segmentation produced by THIS result, integrity-checked.

        When the result recorded a SHA-256 for its segmentation, the file on
        disk must still match it; a mismatch means the artifact is not the one
        this job produced and it is refused rather than served.
        """
        result = self.get_result(result_id)
        path = self._storage().resolve_result_segmentation(result.case_id, result.segmentation_path)
        metadata = json.loads(result.metadata_json) if result.metadata_json else {}
        expected = metadata.get("segmentation_sha256")
        if expected and sha256_file(path) != expected:
            logger.error(
                "result_segmentation_integrity_mismatch",
                extra={"result_id": result_id, "case_id": result.case_id},
            )
            raise AppError(
                ErrorCode.ARTIFACT_INTEGRITY_ERROR,
                "The stored segmentation no longer matches the file this job produced.",
                status_code=409,
                case_id=result.case_id,
            )
        return path

    def _owned(self, result: ResultRecord) -> bool:
        if self.owner_id is None:
            return True
        job = result.job
        return job is not None and job.user_id == self.owner_id

    def latest_result_for_case(self, case_id: str) -> ResultRecord | None:
        query = self.session.query(ResultRecord).filter(ResultRecord.case_id == case_id)
        if self.owner_id is not None:
            query = query.join(JobRecord, JobRecord.job_id == ResultRecord.job_id).filter(
                JobRecord.user_id == self.owner_id
            )
        return query.order_by(ResultRecord.created_at.desc()).first()
