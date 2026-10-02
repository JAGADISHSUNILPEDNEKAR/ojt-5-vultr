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
from app.db.models import CaseRecord, JobRecord, ResultRecord, SubjectRecord
from app.schemas.subjects import (
    SubjectListResponse,
    SubjectResponse,
    SubjectTimelineResponse,
    TimelineEntry,
    TimepointChange,
    TimepointVolumes,
)

logger = logging.getLogger(__name__)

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

    def rename_subject(self, subject_id: str, label: str) -> SubjectRecord:
        subject = self.get_subject(subject_id)
        subject.label = label
        self.session.flush()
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

    def to_response(self, subject: SubjectRecord) -> SubjectResponse:
        cases = subject.cases
        return SubjectResponse(
            subject_id=subject.subject_id,
            label=subject.label,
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
        if detach:
            case.subject_id = None
        elif subject_id is not None:
            # Validates ownership: a case cannot be attached to someone else's
            # subject, and attaching cannot reveal that one exists.
            self.get_subject(subject_id)
            case.subject_id = subject_id

        if study_date is not None:
            case.study_date = study_date
        if timepoint_label is not None:
            stripped = timepoint_label.strip()
            case.timepoint_label = stripped or None

        self.session.flush()
        logger.info(
            "case_timepoint_assigned",
            extra={"case_id": case.case_id, "subject_id": case.subject_id},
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
