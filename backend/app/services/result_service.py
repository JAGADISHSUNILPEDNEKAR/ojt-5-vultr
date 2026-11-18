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
from app.inference.classification.domain import BRATS_INPUT_DOMAIN, tumour_type_call
from app.inference.grade.malignancy import malignancy_for_group, premise_for_type
from app.inference.grade.reliability import reliability_for
from app.services.correction_service import CORRECTION_FILENAME, CORRECTION_NOTE, CorrectionService
from app.services.provenance import assess_provenance, sha256_file
from app.storage.filesystem import CaseStorage
from app.schemas.classification import (
    ClassificationInfo,
    TumourTypeCall,
    UnsupportedTask,
)
from app.schemas.grade import (
    WhoGradeCohortPremise,
    WhoGradeInfo,
    WhoGradeMalignancy,
    WhoGradeReliability,
)
from app.schemas.results import (
    CorrectionInfo,
    EvaluationInfo,
    InputSimilarityInfo,
    MeasurementsInfo,
    ProvenanceInfo,
    ResultResponse,
    SegmentationInfo,
    SlotPlausibilityInfo,
)

logger = logging.getLogger(__name__)

_CLASSIFICATION_ABSENT_MESSAGE = (
    "No tumour-type classification was recorded for this result. It was "
    "produced on a server with no classifier registered, or before the "
    "classification feature existed."
)

_WHO_GRADE_ABSENT_MESSAGE = (
    "No WHO CNS grade was recorded for this result. It was produced on a "
    "server with no grade model registered, or before the WHO-grade feature "
    "existed."
)


def _unsupported_tasks() -> tuple[UnsupportedTask, UnsupportedTask]:
    """The two tasks the selected dataset cannot support, stated verbatim."""
    from app.inference.classification.config import TASKS_NOT_IMPLEMENTED

    return (
        UnsupportedTask(reason=TASKS_NOT_IMPLEMENTED["who_grade"]),
        UnsupportedTask(reason=TASKS_NOT_IMPLEMENTED["benign_malignant"]),
    )


_SIMILARITY_ABSENT_DETAIL = (
    "No input-similarity comparison was recorded for this result. It was "
    "produced before the check existed, or the check could not run, so nothing "
    "is claimed about how well this study matches the data the model was "
    "evaluated on."
)


def build_input_similarity_info(raw: object) -> InputSimilarityInfo:
    """Parse the stored input-similarity block into its API shape.

    Defensive for the same reason `build_classification_info` is: this reads a
    JSON blob that an earlier version of the application may have written, or
    not written at all. An unreadable record becomes an explicit
    ``not_available`` — never a reassuring ``within_reference``, which would be
    a claim the record does not support.
    """
    if not isinstance(raw, dict):
        return InputSimilarityInfo(status="not_available", detail=_SIMILARITY_ABSENT_DETAIL)

    try:
        info = InputSimilarityInfo.model_validate(raw)
    except Exception:  # noqa: BLE001 - a malformed record never reassures
        logger.warning("input_similarity_record_unparsable")
        return InputSimilarityInfo(
            status="not_available",
            detail=(
                "The stored input-similarity record could not be read, so no "
                "comparison is reported for this study."
            ),
        )
    return info


_SLOT_ABSENT_DETAIL = (
    "No slot-plausibility check was recorded for this result. It was produced "
    "before the check existed, or the check could not run, so nothing is "
    "claimed about whether the four volumes are in the slots they were "
    "declared in."
)


def build_slot_plausibility_info(raw: object) -> SlotPlausibilityInfo:
    """Parse the stored slot-plausibility block into its API shape.

    An unreadable or absent record becomes ``not_available``, never the
    reassuring ``plausible``. The asymmetry is the point: this check's whole
    value is that it speaks up, so a record that cannot be read must not be
    presented as one that had nothing to say.
    """
    if not isinstance(raw, dict):
        return SlotPlausibilityInfo(status="not_available", detail=_SLOT_ABSENT_DETAIL)

    try:
        return SlotPlausibilityInfo.model_validate(raw)
    except Exception:  # noqa: BLE001 - a malformed record never reassures
        logger.warning("slot_plausibility_record_unparsable")
        return SlotPlausibilityInfo(
            status="not_available",
            detail=(
                "The stored slot-plausibility record could not be read, so "
                "nothing is reported about the slot assignment for this study."
            ),
        )


def build_classification_info(
    raw: object,
    *,
    input_domain: str = BRATS_INPUT_DOMAIN,
) -> ClassificationInfo:
    """Parse the stored classification block into its API shape.

    Defensive by design, because this reads a JSON blob written by an earlier
    version of the application:

    * a missing block becomes an explicit ``not_available``, never an empty
      prediction,
    * a block that claims ``completed`` but carries no parsable prediction is
      demoted to ``failed`` rather than rendered as a confident answer,
    * ``who_grade`` and ``benign_malignant`` are re-stated from the current
      config regardless of what the stored blob says, so a stale record can
      never resurrect a task this dataset does not support.
    """
    who_grade, benign_malignant = _unsupported_tasks()

    if not isinstance(raw, dict):
        return ClassificationInfo(
            status="not_available",
            who_grade=who_grade,
            benign_malignant=benign_malignant,
            message=_CLASSIFICATION_ABSENT_MESSAGE,
        )

    status = raw.get("status")
    if status not in {"completed", "not_available", "failed", "not_applicable"}:
        return ClassificationInfo(
            status="failed",
            who_grade=who_grade,
            benign_malignant=benign_malignant,
            message="The stored classification record is not in a recognised form.",
        )

    payload = {
        "status": status,
        "who_grade": who_grade,
        "benign_malignant": benign_malignant,
        "message": raw.get("message") if isinstance(raw.get("message"), str) else None,
        "warnings": [w for w in (raw.get("warnings") or []) if isinstance(w, str)],
        "prediction": raw.get("prediction") if status == "completed" else None,
        "provenance": raw.get("provenance") if isinstance(raw.get("provenance"), dict) else None,
    }
    try:
        info = ClassificationInfo.model_validate(payload)
    except Exception:  # noqa: BLE001 - a malformed record is never rendered as a prediction
        logger.warning("classification_record_unparsable")
        return ClassificationInfo(
            status="failed",
            who_grade=who_grade,
            benign_malignant=benign_malignant,
            message="The stored classification record could not be read.",
        )

    if info.status == "completed" and info.prediction is None:
        return ClassificationInfo(
            status="failed",
            who_grade=who_grade,
            benign_malignant=benign_malignant,
            message="The stored classification is marked complete but carries no prediction.",
        )

    # Decided on READ, not read from the blob, for the same reason the
    # malignancy statement is: it is a function of the upload contract and of
    # the checkpoint's training domain, neither of which is a property of this
    # case. Deciding it here means every result already stored gains it
    # without re-running inference, and means a stored blob cannot carry an
    # asserted tumour type that the current domain rules would withhold.
    if info.status == "completed":
        info.call = TumourTypeCall.model_validate(
            tumour_type_call(raw.get("prediction"), input_domain=input_domain)
        )
    return info


def build_who_grade_info(
    raw: object,
    classification: object = None,
    *,
    input_domain: str = BRATS_INPUT_DOMAIN,
) -> WhoGradeInfo:
    """Parse the stored WHO-grade block into its API shape.

    Defensive by design, for the same reason as
    :func:`build_classification_info`: this reads a JSON blob that an earlier
    version of the application wrote, and the stakes of rendering a bad one
    are higher here than anywhere else in the result.

    * a missing block becomes an explicit ``not_available``, never an empty
      grade;
    * an unrecognised status is demoted to ``failed`` rather than guessed at;
    * a block that claims ``completed`` but carries no grade group, no
      probability, or a probability outside [0, 1] is demoted to ``failed``
      rather than rendered as a confident grade.

    ``classification`` is this study's tumour-type block, read ONLY to check
    the grade model's cohort premise. The grade model was built on adult
    diffuse glioma and runs on any segmented study, so a meningioma or
    pituitary prediction means the grade falls outside its cohort. That
    withholds the malignancy statement and cautions the grade; it can never
    change the grade, the group or the probability.

    Nothing in this function can invent a grade: every failure path produces a
    status and a message and no ``grade_group`` at all.
    """
    # Read the tumour type defensively: a malformed classification block must
    # never stop a grade rendering, so anything unexpected becomes "unknown"
    # and the premise is simply unchecked.
    #
    # A WITHHELD tumour type is not read at all. The classifier is out of
    # domain on every study this application accepts and was right on six of
    # ten BraTS cases of known glioma, so letting it caution the grade points
    # the asymmetry the wrong way: the grade model is the in-domain one here,
    # and a caution driven by the weaker signal tells a reader to distrust the
    # better-supported claim. The grade's cohort limit is stated
    # unconditionally instead, which also covers the case this never could —
    # a genuine non-glioma that the classifier failed to flag.
    tumour_type, tumour_label = None, None
    if isinstance(classification, dict) and classification.get("status") == "completed":
        prediction = classification.get("prediction")
        asserted = (
            tumour_type_call(prediction, input_domain=input_domain).get("status")
            == "asserted"
        )
        if isinstance(prediction, dict) and asserted:
            tumour_type = prediction.get("class_key")
            tumour_label = prediction.get("label")
    premise = premise_for_type(tumour_type, tumour_label)

    if not isinstance(raw, dict):
        return WhoGradeInfo(status="not_available", message=_WHO_GRADE_ABSENT_MESSAGE)

    status = raw.get("status")
    if status not in {"completed", "not_available", "failed", "not_applicable"}:
        return WhoGradeInfo(
            status="failed",
            message="The stored WHO-grade record is not in a recognised form.",
        )

    if status != "completed":
        return WhoGradeInfo(
            status=status,
            message=raw.get("message") if isinstance(raw.get("message"), str) else None,
            limitations=[w for w in (raw.get("limitations") or []) if isinstance(w, str)],
            warnings=[w for w in (raw.get("warnings") or []) if isinstance(w, str)],
            malignancy=WhoGradeMalignancy.model_validate(malignancy_for_group(None)),
        )

    try:
        info = WhoGradeInfo.model_validate(raw)
    except Exception:  # noqa: BLE001 - a malformed record is never rendered as a grade
        logger.warning("who_grade_record_unparsable")
        return WhoGradeInfo(
            status="failed",
            message="The stored WHO-grade record could not be read.",
        )

    if info.grade_group is None or info.probability_grade_4 is None:
        return WhoGradeInfo(
            status="failed",
            message=(
                "The stored WHO-grade record is marked complete but carries no "
                "grade group."
            ),
            malignancy=WhoGradeMalignancy.model_validate(malignancy_for_group(None)),
        )

    # Derived here rather than read from the stored blob, on purpose. The
    # malignancy statement is a pure function of `grade_group` and of the WHO
    # CNS 2021 definition, so recomputing it on read is always correct, costs
    # nothing, and means a result written before this field existed gains it
    # without re-running inference. It also means a stored record cannot carry
    # a malignancy that disagrees with its own grade group: whatever the blob
    # says is discarded and the definition is applied again.
    info.malignancy = WhoGradeMalignancy.model_validate(
        malignancy_for_group(info.grade_group, premise)
    )
    info.cohort_premise = WhoGradeCohortPremise.model_validate(premise)

    # Also derived on read. The ensemble's seed probabilities are already in
    # the stored provenance, so every result written before this field existed
    # gains it without re-running inference — and a blob cannot carry a
    # "decisive" that disagrees with its own per-seed numbers.
    per_model = None
    if info.provenance is not None and info.provenance.per_model is not None:
        per_model = [
            entry.model_dump() if hasattr(entry, "model_dump") else entry
            for entry in info.provenance.per_model
        ]
    info.reliability = WhoGradeReliability.model_validate(
        reliability_for(
            info.probability_grade_4,
            info.grade_group,
            per_model,
            threshold=info.threshold if info.threshold is not None else 0.5,
        )
    )

    # A contradicted premise cautions the grade itself, not only the malignancy
    # line. The grade model's cohort is adult diffuse glioma; a grade for a
    # tumour the classifier calls a meningioma is a number from outside that
    # cohort, and a reader who takes only the headline should still see so.
    # The grade, the group and the probability are untouched.
    if premise["status"] == "contradicted":
        info.warnings = [*info.warnings, premise["message"]]
    return info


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
            classification=build_classification_info(metadata_data.get("classification")),
            who_grade=build_who_grade_info(
                metadata_data.get("who_grade"),
                metadata_data.get("classification"),
            ),
            input_similarity=build_input_similarity_info(
                metadata_data.get("input_similarity")
            ),
            slot_plausibility=build_slot_plausibility_info(
                metadata_data.get("slot_plausibility")
            ),
            correction=(
                self.correction_info(result.correction)
                if result.correction is not None
                else None
            ),
            provenance=provenance,
            research_demo=_research_demo_info(metadata_data.get("dicom")),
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

    # ── Reader corrections ───────────────────────────────────────────────────

    def correction_info(self, record) -> CorrectionInfo:
        """The API shape of a stored correction."""
        return CorrectionInfo(
            available=True,
            corrected_at=record.updated_at or record.created_at,
            voxels_added=record.voxels_added,
            voxels_removed=record.voxels_removed,
            voxels_relabelled=record.voxels_relabelled,
            note=record.note,
            sha256=record.sha256,
            base_segmentation_sha256=record.base_segmentation_sha256,
            measurements=CorrectionService.stored_measurements(record),
            grade_and_type_recomputed=False,
            detail=CORRECTION_NOTE,
        )

    async def store_correction(
        self,
        *,
        result: ResultRecord,
        upload,
        note: str | None,
        corrections: CorrectionService,
    ):
        """Validate and store a reader's corrected segmentation.

        Written to a temporary name first and only moved into place once it has
        been checked against the model's mask, so a refused correction never
        leaves a partial file where a valid one is expected.
        """
        from app.services.case_service import _stream_to_disk

        base_path = self.get_segmentation_file(result.result_id)
        storage = self._storage()
        job_id = result.job_id
        destination = storage.correction_path(result.case_id, job_id, CORRECTION_FILENAME)
        # The staging name must keep a loadable NIfTI extension: nibabel reads
        # the format from it, and `.nii.staging` is not one.
        staging = destination.parent / CORRECTION_FILENAME.replace(
            ".nii.gz", ".staging.nii.gz"
        )

        settings = get_settings()
        await _stream_to_disk(
            upload, staging, settings.max_upload_size_mb * 1024 * 1024, result.case_id
        )

        try:
            base, corrected = corrections.validate_against_base(staging, base_path)
            diff = corrections.diff(base, corrected)
            measurements = corrections.measurements_for(corrected, base_path)
        except Exception:
            staging.unlink(missing_ok=True)
            raise

        staging.replace(destination)
        metadata = json.loads(result.metadata_json) if result.metadata_json else {}
        return corrections.record_correction(
            result=result,
            stored_relpath=storage.relative_to_root(destination),
            corrected_path=destination,
            base_sha256=metadata.get("segmentation_sha256"),
            diff=diff,
            measurements=measurements,
            note=note,
        )

    def delete_correction(self, result: ResultRecord) -> None:
        """Remove a correction and its file. The model's mask is untouched."""
        record = result.correction
        if record is None:
            return
        try:
            path = self._storage().correction_path(
                result.case_id, result.job_id, CORRECTION_FILENAME
            )
            path.unlink(missing_ok=True)
        except (AppError, OSError):
            logger.warning(
                "correction_file_orphaned", extra={"result_id": result.result_id}
            )
        self.session.delete(record)
        self.session.flush()

    def get_correction_file(self, result_id: str) -> Path:
        """The corrected segmentation for this result, integrity-checked."""
        result = self.get_result(result_id)
        if result.correction is None:
            raise AppError(
                ErrorCode.RESULT_NOT_FOUND,
                "No reader correction exists for this result.",
                status_code=404,
            )
        path = self._storage().correction_path(
            result.case_id, result.job_id, CORRECTION_FILENAME
        )
        if not path.is_file():
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "The corrected segmentation file is missing.",
                status_code=404,
            )
        if sha256_file(path) != result.correction.sha256:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "The corrected segmentation on disk does not match the hash "
                "recorded when it was stored.",
                status_code=409,
            )
        return path


def _research_demo_info(dicom: object):
    """The ED-15 label for a DICOM-derived result; None for NIfTI or malformed metadata."""
    from app.schemas.results import ResearchDemoInfo

    if not isinstance(dicom, dict) or not isinstance(dicom.get("label"), str) or not dicom.get("label"):
        return None
    return ResearchDemoInfo(
        label=dicom["label"],
        note=str(dicom.get("note") or ""),
        profile=dicom.get("profile") if isinstance(dicom.get("profile"), str) else None,
        display_space=dicom.get("display_space") if isinstance(dicom.get("display_space"), str) else None,
    )
