"""Subjects and longitudinal comparison.

The one question this adds that the rest of the application cannot answer is
"did it change?", and the whole service is built around not answering it wrongly:

* A change is stated only between two studies that both carry an acquisition
  date. Upload order is not time order — a follow-up uploaded before its own
  baseline would invert the sign — and a volume change pointing the wrong way is
  worse than no number at all.
* Volumes are compared, never images. Nothing here co-registers anything.
* No response category is produced. RANO needs a reader-chosen slice,
  reader-drawn perpendiculars and non-imaging criteria this application does not
  hold.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timezone
from uuid import uuid4

from sqlalchemy.orm import Session

from app.core.constants import ErrorCode, JobStatus
from app.core.errors import AppError
from app.db.models import (
    CaseRecord,
    ClinicalContextRecord,
    JobRecord,
    PathologyRecord,
    Rano2AssessmentRecord,
    RanoAssessmentRecord,
    RanoLggAssessmentRecord,
    ResultRecord,
    SubjectRecord,
    TreatmentEventRecord,
)
from app.schemas.subjects import (
    ClinicalContextInput,
    ClinicalContextResponse,
    ClinicalContextView,
    PathologyInput,
    PathologyReconciliationResponse,
    PathologyResponse,
    RanoAssessmentInput,
    RanoAssessmentRecordResponse,
    RanoCriteriaSet,
    RanoTimepointAssessment,
    SubjectListResponse,
    RegionResectionResponse,
    ResectionAssessmentResponse,
    SubjectRanoResponse,
    SubjectResectionResponse,
    SubjectResponse,
    SubjectTimelineResponse,
    TimelineEntry,
    TimepointChange,
    TimepointVolumes,
    TreatmentEventInput,
    TreatmentEventListResponse,
    TreatmentEventResponse,
)
from app.services import pathology, rano, rano_lgg, resection
from app.services.clinical_context import (
    AGE_UNIT,
    CLINICAL_CONTEXT_DISCLAIMER,
    STEROID_DOSE_UNIT,
)
from app.services.activity import ActivityService, changed_field_names

logger = logging.getLogger(__name__)


def _context_changed_fields(before: dict | None, after: dict) -> list[str]:
    """Field names that this write changed. Never the values.

    A first write reports only the fields that were actually given a value.
    Explicit "unknown" sex and an entered steroid dose of zero both count:
    they are answers, not schema defaults. `changed_field_names` treats the
    string "unknown" as a default because pathology uses it that way, so this
    record does not share that helper.
    """
    if before is None:
        return sorted(name for name, value in after.items() if value is not None)
    return sorted(name for name, value in after.items() if before.get(name) != value)


REGISTRATION_NOTE = (
    "Volumes are compared; the images are not co-registered. Nothing in this "
    "application aligns one study to another, so a change in volume is a change "
    "in two independently segmented masks, not a measured change at the same "
    "anatomical location."
)

RESPONSE_ASSESSMENT_NOTE = (
    "No response category (CR / PR / SD / PD) is computed. RANO requires a "
    "reader-chosen slice, reader-drawn perpendicular diameters and non-imaging "
    "criteria — steroid dose, clinical status, time since radiotherapy — that "
    "this application does not hold."
)

RESECTION_NOTE = (
    "Extent of resection is computed from the dated studies either side of each "
    "recorded surgery. Surgeries come from this subject's treatment events, so a "
    "surgery that has not been recorded cannot be assessed. No gross-total or "
    "subtotal category is assigned, because published thresholds disagree."
)

CALCULATOR_NOTE = (
    "This applies published RANO thresholds to criteria a reader entered. It "
    "produces no measurement and no prediction. The sum of products of "
    "perpendicular diameters must be measured by a reader on a slice they chose; "
    "this application's automated mask extents are not RANO measurements, and an "
    "assessment that used one says so. Studies without an acquisition date are "
    "excluded, because a response category describes a change over time."
)


def _timepoint_response(assessment: rano.TimepointAssessment) -> RanoTimepointAssessment:
    """Copy a calculator result onto the API model.

    `imaging_confirmation_pending` is internal to the RANO 2.0 confirmation
    pass. The category, the provisional category and the reasons are what a
    reader sees.
    """
    payload = vars(assessment)
    payload.pop("imaging_confirmation_pending", None)
    return RanoTimepointAssessment(**payload)

_UNDATED_REASON = (
    "No change is stated because this study has no acquisition date. Without one "
    "its place in the series is upload order, which is not time order, so the "
    "direction of any change would be unverified."
)

_FIRST_IN_SERIES_REASON = (
    "This is the earliest study in the series. There is nothing before it to "
    "compare against."
)

_NO_DATED_PREDECESSOR_REASON = (
    "No earlier study in this series has both an acquisition date and a completed "
    "analysis, so there is nothing this study's volumes can be compared against "
    "in time."
)

_NO_VOLUMES_REASON = (
    "No change is stated because this study has no completed analysis to take "
    "volumes from."
)


class SubjectService:
    """Subject grouping and timeline assembly, scoped to one account."""

    def __init__(self, session: Session, *, owner_id: str | None = None) -> None:
        self.session = session
        self.owner_id = owner_id
        self.activity = ActivityService(session, owner_id=owner_id)

    # ── Subjects ─────────────────────────────────────────────────────────────

    def create_subject(self, label: str) -> SubjectRecord:
        now = datetime.now(timezone.utc)
        subject = SubjectRecord(
            subject_id=str(uuid4()),
            user_id=self.owner_id,
            label=label,
            created_at=now,
            updated_at=now,
        )
        self.session.add(subject)
        self.session.flush()
        logger.info("subject_created", extra={"subject_id": subject.subject_id})
        self.activity.record(
            "subject.created", entity_type="subject", entity_id=subject.subject_id
        )
        return subject

    def get_subject(self, subject_id: str) -> SubjectRecord:
        subject = self.session.get(SubjectRecord, subject_id)
        # Another account's subject is indistinguishable from a missing one.
        if subject is None or (self.owner_id is not None and subject.user_id != self.owner_id):
            raise AppError(
                ErrorCode.SUBJECT_NOT_FOUND,
                "No subject exists for the given identifier.",
                status_code=404,
            )
        return subject

    def list_subjects(self) -> SubjectListResponse:
        query = self.session.query(SubjectRecord)
        if self.owner_id is not None:
            query = query.filter(SubjectRecord.user_id == self.owner_id)
        subjects = query.order_by(
            SubjectRecord.created_at.desc(), SubjectRecord.subject_id.desc()
        ).all()
        return SubjectListResponse(
            subjects=[self.to_response(subject) for subject in subjects],
            total=len(subjects),
        )

    def update_subject(
        self,
        subject_id: str,
        *,
        label: str | None = None,
        radiotherapy_end_date: date | None = None,
        clear_radiotherapy_end_date: bool = False,
    ) -> SubjectRecord:
        subject = self.get_subject(subject_id)
        changed: list[str] = []
        if label is not None:
            subject.label = label
            changed.append("label")
        if clear_radiotherapy_end_date:
            subject.radiotherapy_end_date = None
            changed.append("radiotherapy_end_date")
        elif radiotherapy_end_date is not None:
            subject.radiotherapy_end_date = radiotherapy_end_date
            changed.append("radiotherapy_end_date")
        self.session.flush()
        self.activity.record(
            "subject.updated",
            entity_type="subject",
            entity_id=subject.subject_id,
            changed_fields=changed,
        )
        return subject

    def delete_subject(self, subject_id: str) -> None:
        """Delete a subject grouping. Refuses while studies are still attached.

        A subject is a label over cases, so deleting one must never delete
        imaging. Rather than silently detaching several cases, this refuses and
        tells the caller to detach or delete them first — the destructive reading
        of "delete this group" is the one a user would not expect.
        """
        subject = self.get_subject(subject_id)
        if subject.cases:
            raise AppError(
                ErrorCode.SUBJECT_HAS_CASES,
                f"This subject still has {len(subject.cases)} "
                f"{'study' if len(subject.cases) == 1 else 'studies'} attached. "
                "Detach or delete them first; deleting a subject never deletes "
                "imaging.",
                status_code=409,
            )
        self.session.delete(subject)
        self.session.flush()
        logger.info("subject_deleted", extra={"subject_id": subject_id})
        self.activity.record("subject.deleted", entity_type="subject", entity_id=subject_id)

    def to_response(self, subject: SubjectRecord) -> SubjectResponse:
        cases = subject.cases
        return SubjectResponse(
            subject_id=subject.subject_id,
            label=subject.label,
            radiotherapy_end_date=subject.radiotherapy_end_date,
            created_at=subject.created_at,
            updated_at=subject.updated_at,
            case_count=len(cases),
            dated_case_count=sum(1 for case in cases if case.study_date is not None),
        )

    # ── Timepoint assignment ─────────────────────────────────────────────────

    def assign_case(
        self,
        case: CaseRecord,
        *,
        subject_id: str | None = None,
        study_date: date | None = None,
        timepoint_label: str | None = None,
        detach: bool = False,
    ) -> CaseRecord:
        """Place a case in a subject's series. The caller owns the case lookup."""
        assigned: list[str] = []
        if detach:
            case.subject_id = None
            assigned.append("subject_id")
        elif subject_id is not None:
            # Validates ownership: a case cannot be attached to someone else's
            # subject, and attaching cannot reveal that one exists.
            self.get_subject(subject_id)
            case.subject_id = subject_id
            assigned.append("subject_id")

        if study_date is not None:
            case.study_date = study_date
            assigned.append("study_date")
        if timepoint_label is not None:
            assigned.append("timepoint_label")
            stripped = timepoint_label.strip()
            case.timepoint_label = stripped or None

        self.session.flush()
        logger.info(
            "case_timepoint_assigned",
            extra={"case_id": case.case_id, "subject_id": case.subject_id},
        )
        self.activity.record(
            "case.timepoint_assigned",
            entity_type="case",
            entity_id=case.case_id,
            changed_fields=assigned,
        )
        return case

    # ── Timeline ─────────────────────────────────────────────────────────────

    def timeline(self, subject_id: str) -> SubjectTimelineResponse:
        """A subject's studies in time order, with change between dated pairs."""
        subject = self.get_subject(subject_id)

        # Dated studies first, in date order; undated ones after, in upload
        # order. Mixing them by upload time would imply a sequence the dates
        # contradict.
        cases = sorted(
            subject.cases,
            key=lambda case: (
                case.study_date is None,
                case.study_date or date.max,
                case.created_at,
            ),
        )

        entries: list[TimelineEntry] = []
        previous: tuple[TimepointVolumes, date] | None = None

        for case in cases:
            job, result = self._latest_completed(case)
            volumes = self._volumes(result) if result is not None else None

            entry = TimelineEntry(
                case_id=case.case_id,
                study_date=case.study_date,
                timepoint_label=case.timepoint_label,
                created_at=case.created_at,
                ordering_basis="study_date" if case.study_date else "upload_time",
                job_id=job.job_id if job is not None else None,
                result_id=result.result_id if result is not None else None,
                analysis_status=job.status if job is not None else "NOT_STARTED",
                volumes=volumes,
                input_similarity_status=self._similarity_status(result),
            )

            # Four distinct reasons a change cannot be stated, each named
            # precisely: a reader who sees no number has to know which one it is.
            if volumes is None:
                entry.change_unavailable_reason = _NO_VOLUMES_REASON
            elif case.study_date is None:
                entry.change_unavailable_reason = _UNDATED_REASON
            elif previous is None:
                entry.change_unavailable_reason = (
                    _FIRST_IN_SERIES_REASON if not entries else _NO_DATED_PREDECESSOR_REASON
                )
            else:
                entry.change_from_previous = self._change(
                    previous[0], volumes, previous[1], case.study_date
                )

            entries.append(entry)

            # Only a dated study with volumes can be the baseline for the next
            # comparison.
            if volumes is not None and case.study_date is not None:
                previous = (volumes, case.study_date)

        return SubjectTimelineResponse(
            subject=self.to_response(subject),
            entries=entries,
            fully_dated=bool(cases) and all(case.study_date is not None for case in cases),
            registration_note=REGISTRATION_NOTE,
            response_assessment_note=RESPONSE_ASSESSMENT_NOTE,
        )

    def _latest_completed(
        self, case: CaseRecord
    ) -> tuple[JobRecord | None, ResultRecord | None]:
        """The case's most recent job, and its result when that job completed."""
        latest = max(case.jobs, key=lambda job: job.created_at, default=None)
        if latest is None:
            return None, None
        if latest.status != JobStatus.COMPLETED.value:
            # Report the live job's status, but take volumes only from a
            # completed one — including an older completed job, so a failed
            # re-run does not blank a timepoint that already had numbers.
            completed = [
                job for job in case.jobs if job.status == JobStatus.COMPLETED.value
            ]
            if not completed:
                return latest, None
            newest_completed = max(completed, key=lambda job: job.created_at)
            return latest, newest_completed.result
        return latest, latest.result

    def _volumes(self, result: ResultRecord) -> TimepointVolumes | None:
        """Nested-region volumes from a stored result, or None if unreadable."""
        if not result.measurements_json:
            return None
        try:
            data = json.loads(result.measurements_json)
        except ValueError:
            logger.warning("timeline_measurements_unparsable", extra={"case_id": result.case_id})
            return None

        composites = {
            entry.get("key"): entry
            for entry in (data.get("composites") or [])
            if isinstance(entry, dict)
        }
        if not composites:
            # A result stored before nested regions existed. Whole tumour is
            # still recoverable from the foreground, which is the same region.
            foreground = data.get("foreground_volume_cm3")
            if isinstance(foreground, (int, float)):
                return TimepointVolumes(whole_tumor_cm3=float(foreground))
            return None

        def volume(key: str) -> float | None:
            entry = composites.get(key)
            value = entry.get("volume_cm3") if isinstance(entry, dict) else None
            return float(value) if isinstance(value, (int, float)) else None

        return TimepointVolumes(
            whole_tumor_cm3=volume("WT"),
            tumor_core_cm3=volume("TC"),
            enhancing_cm3=volume("ET"),
        )

    def _similarity_status(self, result: ResultRecord | None) -> str | None:
        """The input-similarity verdict, so a timeline shows which studies to doubt."""
        if result is None or not result.metadata_json:
            return None
        try:
            metadata = json.loads(result.metadata_json)
        except ValueError:
            return None
        block = metadata.get("input_similarity")
        status = block.get("status") if isinstance(block, dict) else None
        return status if isinstance(status, str) else None

    def _change(
        self,
        before: TimepointVolumes,
        after: TimepointVolumes,
        before_date: date,
        after_date: date,
    ) -> TimepointChange:
        days = (after_date - before_date).days

        def delta(start: float | None, end: float | None) -> tuple[float | None, float | None]:
            if start is None or end is None:
                return None, None
            absolute = end - start
            # A percentage of zero is undefined, not infinite: a tumour that was
            # not there cannot have grown by a percentage.
            percent = (absolute / start * 100.0) if start > 0 else None
            return round(absolute, 4), (round(percent, 2) if percent is not None else None)

        whole_delta, whole_percent = delta(before.whole_tumor_cm3, after.whole_tumor_cm3)
        core_delta, core_percent = delta(before.tumor_core_cm3, after.tumor_core_cm3)
        enhancing_delta, enhancing_percent = delta(before.enhancing_cm3, after.enhancing_cm3)

        rate = None
        if whole_delta is not None and days > 0:
            rate = round(whole_delta / days * 30.0, 4)

        return TimepointChange(
            whole_tumor_cm3=whole_delta,
            whole_tumor_percent=whole_percent,
            tumor_core_cm3=core_delta,
            tumor_core_percent=core_percent,
            enhancing_cm3=enhancing_delta,
            enhancing_percent=enhancing_percent,
            days_since_previous=days,
            whole_tumor_cm3_per_30_days=rate,
        )

    # ── RANO assessment ──────────────────────────────────────────────────────

    def upsert_rano(
        self, case: CaseRecord, payload: RanoAssessmentInput
    ) -> RanoAssessmentRecord:
        """Store or replace the reader's entries for one study.

        The caller owns the case lookup, so ownership is already established.
        Only the entered criteria are stored; the category is computed on read.
        """
        record = case.rano_assessment
        if record is None:
            record = RanoAssessmentRecord(case_id=case.case_id, user_id=self.owner_id)
            self.session.add(record)

        record.spd_mm2 = payload.spd_mm2
        record.measurement_source = payload.measurement_source
        record.measurable_disease = payload.measurable_disease
        record.new_lesion = payload.new_lesion
        record.non_enhancing_progression = payload.non_enhancing_progression
        record.steroid_dose_mg = payload.steroid_dose_mg
        record.clinical_status = payload.clinical_status
        record.criteria_version = rano.CRITERIA_VERSION
        self.session.flush()
        logger.info("rano_assessment_saved", extra={"case_id": case.case_id})
        self.activity.record(
            "rano.recorded",
            entity_type="case",
            entity_id=case.case_id,
            changed_fields=sorted(payload.model_dump().keys()),
            detail=rano.CRITERIA_VERSION,
        )
        return record

    def upsert_rano_2(
        self, case: CaseRecord, payload: RanoAssessmentInput
    ) -> Rano2AssessmentRecord:
        """Store RANO 2.0 inputs beside any RANO 2010 row. Does not touch it."""
        if payload.clinical_setting is None:
            raise ValueError("RANO 2.0 requires a clinical setting.")
        record = case.rano_2_assessment
        if record is None:
            record = Rano2AssessmentRecord(
                case_id=case.case_id,
                user_id=self.owner_id,
                criteria_version=rano.CRITERIA_VERSION_RANO_2_0,
                clinical_setting=payload.clinical_setting,
            )
            self.session.add(record)

        record.criteria_version = rano.CRITERIA_VERSION_RANO_2_0
        record.spd_mm2 = payload.spd_mm2
        record.measurement_source = payload.measurement_source
        record.measurable_disease = payload.measurable_disease
        record.new_lesion = payload.new_lesion
        record.non_enhancing_progression = payload.non_enhancing_progression
        record.steroid_dose_mg = payload.steroid_dose_mg
        record.clinical_status = payload.clinical_status
        record.clinical_setting = payload.clinical_setting
        record.antiangiogenic_assessment = payload.antiangiogenic_assessment
        self.session.flush()
        logger.info("rano_2_assessment_saved", extra={"case_id": case.case_id})
        self.activity.record(
            "rano.recorded",
            entity_type="case",
            entity_id=case.case_id,
            changed_fields=sorted(payload.model_dump().keys()),
            detail=rano.CRITERIA_VERSION_RANO_2_0,
        )
        return record

    def upsert_rano_lgg(
        self, case: CaseRecord, payload: RanoAssessmentInput
    ) -> RanoLggAssessmentRecord:
        """Store RANO-LGG inputs. Does not write RANO 2010 or RANO 2.0."""
        record = case.rano_lgg_assessment
        if record is None:
            record = RanoLggAssessmentRecord(
                case_id=case.case_id,
                user_id=self.owner_id,
                criteria_version=rano_lgg.CRITERIA_VERSION_RANO_LGG,
                clinical_status=payload.clinical_status,
            )
            self.session.add(record)

        record.criteria_version = rano_lgg.CRITERIA_VERSION_RANO_LGG
        record.t2_flair_spd_mm2 = payload.t2_flair_spd_mm2
        record.measurement_source = payload.measurement_source
        record.measurable_disease = payload.measurable_disease
        record.new_lesion = payload.new_lesion
        record.new_or_increased_enhancement = payload.new_or_increased_enhancement
        record.unequivocal_nonmeasurable_progression = (
            payload.unequivocal_nonmeasurable_progression
        )
        record.residual_enhancement = payload.residual_enhancement
        record.steroid_dose_mg = payload.steroid_dose_mg
        record.clinical_status = payload.clinical_status
        self.session.flush()
        logger.info("rano_lgg_assessment_saved", extra={"case_id": case.case_id})
        self.activity.record(
            "rano.recorded",
            entity_type="case",
            entity_id=case.case_id,
            changed_fields=sorted(payload.model_dump().keys()),
            detail=rano_lgg.CRITERIA_VERSION_RANO_LGG,
        )
        return record

    def rano_record_response(
        self, record: RanoAssessmentRecord | Rano2AssessmentRecord | RanoLggAssessmentRecord
    ) -> RanoAssessmentRecordResponse:
        if isinstance(record, RanoLggAssessmentRecord):
            return RanoAssessmentRecordResponse(
                case_id=record.case_id,
                spd_mm2=None,
                measurement_source=record.measurement_source,  # type: ignore[arg-type]
                measurable_disease=record.measurable_disease,
                new_lesion=record.new_lesion,
                non_enhancing_progression=False,
                steroid_dose_mg=record.steroid_dose_mg,
                clinical_status=record.clinical_status,  # type: ignore[arg-type]
                criteria_version=record.criteria_version,
                clinical_setting=None,
                antiangiogenic_assessment=False,
                t2_flair_spd_mm2=record.t2_flair_spd_mm2,
                new_or_increased_enhancement=record.new_or_increased_enhancement,
                unequivocal_nonmeasurable_progression=(
                    record.unequivocal_nonmeasurable_progression
                ),
                residual_enhancement=record.residual_enhancement,
                updated_at=record.updated_at,
            )
        if isinstance(record, Rano2AssessmentRecord):
            version = record.criteria_version
            setting = record.clinical_setting
            antiangiogenic = record.antiangiogenic_assessment
            non_enhancing = record.non_enhancing_progression
            spd = record.spd_mm2
        else:
            version = rano.resolved_legacy_rano_2010_version(record.criteria_version)
            setting = None
            antiangiogenic = False
            non_enhancing = record.non_enhancing_progression
            spd = record.spd_mm2
        return RanoAssessmentRecordResponse(
            case_id=record.case_id,
            spd_mm2=spd,
            measurement_source=record.measurement_source,  # type: ignore[arg-type]
            measurable_disease=record.measurable_disease,
            new_lesion=record.new_lesion,
            non_enhancing_progression=non_enhancing,
            steroid_dose_mg=record.steroid_dose_mg,
            clinical_status=record.clinical_status,  # type: ignore[arg-type]
            criteria_version=version,
            clinical_setting=setting,  # type: ignore[arg-type]
            antiangiogenic_assessment=antiangiogenic,
            updated_at=record.updated_at,
        )

    def rano_series(self, subject_id: str) -> SubjectRanoResponse:
        """Compute the subject's RANO series from the entered criteria.

        Undated studies are excluded outright rather than placed by upload order:
        a response category describes a change over time, and a study with no
        acquisition date has no verifiable place in time. They are listed so the
        omission is visible rather than silent.
        """
        subject = self.get_subject(subject_id)
        course_ends, window_source = self._radiotherapy_end_dates(subject)

        legacy_inputs, excluded_undated, missing_legacy = self._rano_inputs(
            subject, lambda case: case.rano_assessment, rano_2=False
        )
        assessed = rano.assess_series_for_version(
            rano.CRITERIA_VERSION,
            legacy_inputs,
            radiotherapy_end_dates=course_ends,
            legacy_null_is_rano_2010=True,
        )
        legacy_set = RanoCriteriaSet(
            criteria_version=rano.CRITERIA_VERSION,
            assessments=[_timepoint_response(assessment) for assessment in assessed],
            excluded_undated_case_ids=sorted(excluded_undated),
            missing_assessment_case_ids=sorted(missing_legacy),
            calculator_note=CALCULATOR_NOTE,
        )

        rano2_inputs, excluded_2, missing_2 = self._rano_inputs(
            subject, lambda case: case.rano_2_assessment, rano_2=True
        )
        assessed_2 = rano.assess_series_rano_2(
            rano2_inputs, radiotherapy_end_dates=course_ends
        )
        rano2_set = RanoCriteriaSet(
            criteria_version=rano.CRITERIA_VERSION_RANO_2_0,
            assessments=[_timepoint_response(item) for item in assessed_2],
            excluded_undated_case_ids=sorted(excluded_2),
            missing_assessment_case_ids=sorted(missing_2),
            calculator_note=rano.RANO_2_CALCULATOR_NOTE,
            limitations=list(rano.RANO_2_LIMITATIONS),
        )

        lgg_inputs, excluded_lgg, missing_lgg = self._rano_lgg_inputs(subject)
        assessed_lgg = rano_lgg.assess_series_rano_lgg(lgg_inputs)
        lgg_set = RanoCriteriaSet(
            criteria_version=rano_lgg.CRITERIA_VERSION_RANO_LGG,
            assessments=[_timepoint_response(item) for item in assessed_lgg],
            excluded_undated_case_ids=sorted(excluded_lgg),
            missing_assessment_case_ids=sorted(missing_lgg),
            calculator_note=rano_lgg.RANO_LGG_CALCULATOR_NOTE,
            limitations=list(rano_lgg.RANO_LGG_LIMITATIONS),
        )
        version_label = (
            f"{rano.CRITERIA_VERSION}, {rano.CRITERIA_VERSION_RANO_2_0}, and "
            f"{rano_lgg.CRITERIA_VERSION_RANO_LGG}"
        )

        return SubjectRanoResponse(
            subject=self.to_response(subject),
            criteria_version=rano.CRITERIA_VERSION,
            assessments=legacy_set.assessments,
            excluded_undated_case_ids=legacy_set.excluded_undated_case_ids,
            missing_assessment_case_ids=legacy_set.missing_assessment_case_ids,
            radiotherapy_end_dates=course_ends,
            radiotherapy_window_source=window_source,
            calculator_note=CALCULATOR_NOTE,
            criteria_sets=[legacy_set, rano2_set, lgg_set],
            disclaimer=rano.rano_disclaimer(version_label),
        )

    def _rano_inputs(
        self,
        subject: SubjectRecord,
        record_for,
        *,
        rano_2: bool,
    ) -> tuple[list[rano.TimepointInput], list[str], list[str]]:
        """Dated studies with a stored row for one criteria table.

        The two tables are not mixed. A missing row is listed, not treated as a
        zero measurement.
        """
        excluded_undated: list[str] = []
        missing_assessment: list[str] = []
        inputs: list[rano.TimepointInput] = []
        for case in subject.cases:
            if case.study_date is None:
                excluded_undated.append(case.case_id)
                continue
            record = record_for(case)
            if record is None:
                missing_assessment.append(case.case_id)
                continue
            if not rano_2:
                stored = rano.resolved_legacy_rano_2010_version(record.criteria_version)
                if stored != rano.CRITERIA_VERSION:
                    # A row that names another version is not run through RANO 2010.
                    missing_assessment.append(case.case_id)
                    continue
            inputs.append(
                rano.TimepointInput(
                    case_id=case.case_id,
                    study_date=case.study_date,
                    spd_mm2=record.spd_mm2,
                    measurable_disease=record.measurable_disease,
                    new_lesion=record.new_lesion,
                    non_enhancing_progression=record.non_enhancing_progression,
                    steroid_dose_mg=record.steroid_dose_mg,
                    clinical_status=record.clinical_status,
                    measurement_source=record.measurement_source,
                    timepoint_label=case.timepoint_label,
                    clinical_setting=getattr(record, "clinical_setting", None),
                    antiangiogenic_assessment=getattr(
                        record, "antiangiogenic_assessment", False
                    ),
                )
            )
        return inputs, excluded_undated, missing_assessment

    def _rano_lgg_inputs(
        self, subject: SubjectRecord
    ) -> tuple[list[rano_lgg.RanoLggTimepointInput], list[str], list[str]]:
        """Dated studies with a stored RANO-LGG row. Other criteria tables are not read."""
        excluded_undated: list[str] = []
        missing_assessment: list[str] = []
        inputs: list[rano_lgg.RanoLggTimepointInput] = []
        for case in subject.cases:
            if case.study_date is None:
                excluded_undated.append(case.case_id)
                continue
            record = case.rano_lgg_assessment
            if record is None:
                missing_assessment.append(case.case_id)
                continue
            inputs.append(
                rano_lgg.RanoLggTimepointInput(
                    case_id=case.case_id,
                    study_date=case.study_date,
                    criteria_version=record.criteria_version,
                    t2_flair_spd_mm2=record.t2_flair_spd_mm2,
                    measurement_source=record.measurement_source,
                    measurable_disease=record.measurable_disease,
                    new_lesion=record.new_lesion,
                    new_or_increased_enhancement=record.new_or_increased_enhancement,
                    unequivocal_nonmeasurable_progression=(
                        record.unequivocal_nonmeasurable_progression
                    ),
                    residual_enhancement=record.residual_enhancement,
                    steroid_dose_mg=record.steroid_dose_mg,
                    clinical_status=record.clinical_status,
                    timepoint_label=case.timepoint_label,
                )
            )
        return inputs, excluded_undated, missing_assessment

    # ── Treatment events ─────────────────────────────────────────────────────

    def add_treatment_event(
        self, subject_id: str, payload: TreatmentEventInput
    ) -> TreatmentEventRecord:
        subject = self.get_subject(subject_id)
        event = TreatmentEventRecord(
            subject_id=subject.subject_id,
            user_id=self.owner_id,
            event_type=payload.event_type,
            start_date=payload.start_date,
            end_date=payload.end_date,
            label=payload.label,
        )
        self.session.add(event)
        self.session.flush()
        logger.info(
            "treatment_event_added",
            extra={"subject_id": subject_id, "event_type": payload.event_type},
        )
        self.activity.record(
            "treatment.added",
            entity_type="treatment_event",
            entity_id=event.event_id,
            detail=payload.event_type,
        )
        return event

    def get_treatment_event(self, event_id: str) -> TreatmentEventRecord:
        event = self.session.get(TreatmentEventRecord, event_id)
        # Another account's event is indistinguishable from a missing one.
        if event is None or (self.owner_id is not None and event.user_id != self.owner_id):
            raise AppError(
                ErrorCode.TREATMENT_EVENT_NOT_FOUND,
                "No treatment event exists for the given identifier.",
                status_code=404,
            )
        return event

    def update_treatment_event(
        self, event_id: str, payload: TreatmentEventInput
    ) -> TreatmentEventRecord:
        event = self.get_treatment_event(event_id)
        event.event_type = payload.event_type
        event.start_date = payload.start_date
        event.end_date = payload.end_date
        event.label = payload.label
        self.session.flush()
        self.activity.record(
            "treatment.updated",
            entity_type="treatment_event",
            entity_id=event.event_id,
            detail=payload.event_type,
        )
        return event

    def delete_treatment_event(self, event_id: str) -> None:
        event = self.get_treatment_event(event_id)
        self.session.delete(event)
        self.session.flush()
        logger.info("treatment_event_deleted", extra={"event_id": event_id})
        self.activity.record(
            "treatment.deleted", entity_type="treatment_event", entity_id=event_id
        )

    def treatment_events(self, subject_id: str) -> TreatmentEventListResponse:
        subject = self.get_subject(subject_id)
        events = sorted(
            subject.treatment_events,
            key=lambda event: (event.start_date, event.created_at),
        )
        dates, source = self._radiotherapy_end_dates(subject)
        return TreatmentEventListResponse(
            events=[self.treatment_event_response(event) for event in events],
            radiotherapy_end_dates=dates,
            radiotherapy_window_source=source,
        )

    def treatment_event_response(self, event: TreatmentEventRecord) -> TreatmentEventResponse:
        return TreatmentEventResponse(
            event_id=event.event_id,
            subject_id=event.subject_id,
            event_type=event.event_type,
            start_date=event.start_date,
            end_date=event.end_date,
            label=event.label,
            created_at=event.created_at,
            updated_at=event.updated_at,
        )

    def _radiotherapy_end_dates(self, subject: SubjectRecord) -> tuple[list[date], str]:
        """Every radiotherapy course end the RANO window should be taken from.

        Treatment events win. `SubjectRecord.radiotherapy_end_date` is only read
        when there are no radiotherapy events, so a date entered before treatment
        events existed keeps working without competing with real courses.

        A course with no end date uses its start: an unfinished course has not
        opened a post-radiotherapy window yet, but a single-day entry is the
        common way a reader records "radiotherapy finished here".
        """
        courses = [
            event.end_date or event.start_date
            for event in subject.treatment_events
            if event.event_type == "radiotherapy"
        ]
        if courses:
            return sorted(set(courses)), "treatment_events"
        if subject.radiotherapy_end_date is not None:
            return [subject.radiotherapy_end_date], "subject_field"
        return [], "none"

    # ── Pathology ────────────────────────────────────────────────────────────

    def upsert_pathology(self, subject_id: str, payload: PathologyInput) -> PathologyRecord:
        """Store or replace the recorded pathology for a subject.

        One record per subject, because pathology describes the tumour rather
        than one study. Nothing stored here alters any model output.
        """
        subject = self.get_subject(subject_id)
        record = subject.pathology
        is_new = record is None
        if record is None:
            record = PathologyRecord(subject_id=subject.subject_id, user_id=self.owner_id)
            self.session.add(record)

        # Field names only: the values stay in this one table rather than being
        # copied into the activity log.
        after = payload.model_dump()
        before = None if is_new else {name: getattr(record, name) for name in after}
        for name, value in after.items():
            setattr(record, name, value)
        self.session.flush()
        logger.info("pathology_recorded", extra={"subject_id": subject_id})
        self.activity.record(
            "pathology.recorded",
            entity_type="subject",
            entity_id=subject_id,
            changed_fields=changed_field_names(before, after),
        )
        return record

    def pathology_response(self, record: PathologyRecord) -> PathologyResponse:
        return PathologyResponse(
            subject_id=record.subject_id,
            diagnosis=record.diagnosis,
            tumour_family=record.tumour_family,
            who_grade=record.who_grade,
            idh_status=record.idh_status,
            codeletion_1p19q=record.codeletion_1p19q,
            mgmt_promoter=record.mgmt_promoter,
            atrx_status=record.atrx_status,
            tert_promoter=record.tert_promoter,
            egfr_amplification=record.egfr_amplification,
            cdkn2a_b_deletion=record.cdkn2a_b_deletion,
            h3k27m=record.h3k27m,
            ki67_percent=record.ki67_percent,
            report_date=record.report_date,
            updated_at=record.updated_at,
        )

    def delete_pathology(self, subject_id: str) -> None:
        subject = self.get_subject(subject_id)
        if subject.pathology is None:
            return
        self.session.delete(subject.pathology)
        self.session.flush()
        logger.info("pathology_deleted", extra={"subject_id": subject_id})
        self.activity.record(
            "pathology.deleted", entity_type="subject", entity_id=subject_id
        )

    # ── Demographic and clinical context ─────────────────────────────────────

    def clinical_context_view(self, subject_id: str) -> ClinicalContextView:
        """The saved context, or an explicit empty view when none exists.

        Reading this does not run a model. A subject with no row is not given
        default age, sex, KPS, symptoms, or a steroid dose of zero.
        """
        subject = self.get_subject(subject_id)
        return self.to_clinical_context_view(subject.clinical_context)

    def to_clinical_context_view(
        self, record: ClinicalContextRecord | None
    ) -> ClinicalContextView:
        return ClinicalContextView(
            has_record=record is not None,
            context=self.clinical_context_response(record) if record else None,
            disclaimer=CLINICAL_CONTEXT_DISCLAIMER,
            age_unit=AGE_UNIT,
            steroid_dose_unit=STEROID_DOSE_UNIT,
        )

    def upsert_clinical_context(
        self, subject_id: str, payload: ClinicalContextInput
    ) -> ClinicalContextRecord:
        """Store or update the subject's context. Does not run inference.

        One row per subject. Keys absent from the payload are left as stored,
        so a caller can correct one field without erasing the others. An
        explicit null clears that field. Pathology, segmentation, and response
        assessments are not written.
        """
        subject = self.get_subject(subject_id)
        record = subject.clinical_context
        is_new = record is None
        if record is None:
            record = ClinicalContextRecord(
                subject_id=subject.subject_id, user_id=self.owner_id
            )
            self.session.add(record)

        incoming = payload.model_dump(exclude_unset=True)
        before = None if is_new else {name: getattr(record, name) for name in incoming}
        for name, value in incoming.items():
            setattr(record, name, value)
        self.session.flush()
        self.session.refresh(record)
        # Subject id only. The values, and the symptom text in particular, stay
        # in this table rather than being copied into the log.
        logger.info("clinical_context_recorded", extra={"subject_id": subject_id})
        self.activity.record(
            "clinical_context.recorded",
            entity_type="subject",
            entity_id=subject_id,
            changed_fields=_context_changed_fields(before, incoming),
        )
        return record

    def clinical_context_response(self, record: ClinicalContextRecord) -> ClinicalContextResponse:
        return ClinicalContextResponse(
            clinical_context_id=record.clinical_context_id,
            subject_id=record.subject_id,
            age_years=record.age_years,
            sex=record.sex,
            kps=record.kps,
            presenting_symptoms=record.presenting_symptoms,
            baseline_steroid_dose_mg=record.baseline_steroid_dose_mg,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )

    def delete_clinical_context(self, subject_id: str) -> None:
        """Remove the context record. Never touches imaging or a prediction."""
        subject = self.get_subject(subject_id)
        if subject.clinical_context is None:
            return
        self.session.delete(subject.clinical_context)
        self.session.flush()
        logger.info("clinical_context_deleted", extra={"subject_id": subject_id})
        self.activity.record(
            "clinical_context.deleted", entity_type="subject", entity_id=subject_id
        )

    def pathology_reconciliation(self, subject_id: str) -> PathologyReconciliationResponse:
        """Compare the recorded pathology with what the models predicted.

        The grade compared is the one from the subject's **most recent dated
        study with a completed grade**. A pathology result describes the tumour,
        so comparing it with the latest available prediction is the comparison a
        reader wants; the study it came from is named in the response so the
        choice is visible rather than implicit.
        """
        subject = self.get_subject(subject_id)
        record = subject.pathology

        compared_case_id: str | None = None
        compared_date: date | None = None
        grade_group: str | None = None

        dated = sorted(
            (case for case in subject.cases if case.study_date is not None),
            key=lambda case: case.study_date,
            reverse=True,
        )
        for case in dated:
            _, result = self._latest_completed(case)
            group = self._grade_group(result)
            if group is not None:
                compared_case_id = case.case_id
                compared_date = case.study_date
                grade_group = group
                break

        reconciled = pathology.reconcile(
            record=(self.pathology_response(record).model_dump() if record else None),
            model_grade_group=grade_group,
        )

        return PathologyReconciliationResponse(
            has_pathology=reconciled.has_pathology,
            pathology=self.pathology_response(record) if record else None,
            grade=(
                reconciled.grade.__dict__ if reconciled.grade else None  # type: ignore[arg-type]
            ),
            cohort_premise=(
                reconciled.cohort_premise.__dict__ if reconciled.cohort_premise else None  # type: ignore[arg-type]
            ),
            missing_for_integrated_diagnosis=reconciled.missing_for_integrated_diagnosis,
            notes=reconciled.notes,
            compared_case_id=compared_case_id,
            compared_study_date=compared_date,
        )

    def _grade_group(self, result: ResultRecord | None) -> str | None:
        """The grade group a stored result recorded, if it completed."""
        if result is None or not result.metadata_json:
            return None
        try:
            metadata = json.loads(result.metadata_json)
        except ValueError:
            return None
        block = metadata.get("who_grade")
        if not isinstance(block, dict) or block.get("status") != "completed":
            return None
        group = block.get("grade_group")
        return group if group in {"4", "2-3"} else None

    # ── Extent of resection ──────────────────────────────────────────────────

    def resection(self, subject_id: str) -> SubjectResectionResponse:
        """Extent of resection across every recorded surgery.

        Composes what the subject already holds: surgery dates from treatment
        events, volumes from each dated study's completed result. A study with no
        acquisition date is excluded for the same reason it is everywhere else —
        it has no verifiable place either side of a surgery.
        """
        subject = self.get_subject(subject_id)

        studies: list[resection.StudyVolumes] = []
        for case in subject.cases:
            if case.study_date is None:
                continue
            _, result = self._latest_completed(case)
            volumes = self._volumes(result) if result is not None else None
            if volumes is None:
                continue
            studies.append(
                resection.StudyVolumes(
                    case_id=case.case_id,
                    study_date=case.study_date,
                    whole_tumor_cm3=volumes.whole_tumor_cm3,
                    tumor_core_cm3=volumes.tumor_core_cm3,
                    enhancing_cm3=volumes.enhancing_cm3,
                )
            )

        surgeries = [
            (event.event_id, event.start_date, event.label)
            for event in subject.treatment_events
            if event.event_type == "surgery"
        ]

        assessed = resection.assess_all(surgeries, studies)
        return SubjectResectionResponse(
            subject=self.to_response(subject),
            assessments=[
                self._resection_response(assessment) for assessment in assessed
            ],
            surgery_count=len(surgeries),
            note=RESECTION_NOTE,
        )

    def _resection_response(
        self, assessment: resection.ResectionAssessment
    ) -> ResectionAssessmentResponse:
        """Convert the dataclass, including its nested regions.

        `**vars()` would hand the nested `RegionResection` dataclasses straight
        to a field typed as the response model, which pydantic will not coerce.
        """
        fields = vars(assessment) | {
            "regions": [
                RegionResectionResponse(**vars(region)) for region in assessment.regions
            ]
        }
        return ResectionAssessmentResponse(**fields)
