"""Subject, timepoint and longitudinal-comparison payloads."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# A pseudonymous study identifier, never a patient identifier. See
# SubjectRecord: this application has no PHI story, so the field is constrained
# to a short label and the UI says what not to put in it.
LABEL_MAX_LENGTH = 64


class SubjectCreate(BaseModel):
    label: str = Field(min_length=1, max_length=LABEL_MAX_LENGTH)

    @field_validator("label")
    @classmethod
    def _strip(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("A subject label cannot be blank.")
        return stripped


class SubjectUpdate(BaseModel):
    label: str = Field(min_length=1, max_length=LABEL_MAX_LENGTH)

    @field_validator("label")
    @classmethod
    def _strip(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("A subject label cannot be blank.")
        return stripped


class SubjectResponse(BaseModel):
    subject_id: str
    label: str
    created_at: datetime
    updated_at: datetime
    case_count: int
    # How many of this subject's studies carry an acquisition date. Below two,
    # no change over time can be stated; the client uses this to say why.
    dated_case_count: int


class SubjectListResponse(BaseModel):
    subjects: list[SubjectResponse]
    total: int


class CaseTimepointUpdate(BaseModel):
    """Assign a case to a subject and place it in time.

    Every field is optional so one call can set any subset. `subject_id` of
    `None` is only meaningful alongside `detach`, because a JSON null and an
    absent key are indistinguishable here otherwise.
    """

    subject_id: str | None = None
    study_date: date | None = None
    timepoint_label: str | None = Field(default=None, max_length=LABEL_MAX_LENGTH)
    # Explicitly remove this case from its subject, rather than leaving it
    # ambiguous whether an absent subject_id means "unchanged" or "clear".
    detach: bool = False


class TimepointVolumes(BaseModel):
    """The nested-region volumes of one timepoint, in cm³."""

    whole_tumor_cm3: float | None = None
    tumor_core_cm3: float | None = None
    enhancing_cm3: float | None = None


class TimepointChange(BaseModel):
    """Change from the previous timepoint, in cm³ and percent.

    Only ever populated when **both** studies carry an acquisition date. Upload
    order is not time order, and a volume change with the wrong sign is worse
    than no change at all, so an undated pair reports volumes and no direction.
    """

    whole_tumor_cm3: float | None = None
    whole_tumor_percent: float | None = None
    tumor_core_cm3: float | None = None
    tumor_core_percent: float | None = None
    enhancing_cm3: float | None = None
    enhancing_percent: float | None = None
    days_since_previous: int | None = None
    # cm³ per 30 days of whole tumour. Null when the interval is zero days,
    # because a rate over no time is not a rate.
    whole_tumor_cm3_per_30_days: float | None = None


class TimelineEntry(BaseModel):
    case_id: str
    study_date: date | None = None
    timepoint_label: str | None = None
    created_at: datetime
    # Whether this entry's position in the series comes from an acquisition date
    # or only from when it was uploaded.
    ordering_basis: Literal["study_date", "upload_time"]
    job_id: str | None = None
    result_id: str | None = None
    analysis_status: str
    volumes: TimepointVolumes | None = None
    change_from_previous: TimepointChange | None = None
    # Why no change was computed, when none was.
    change_unavailable_reason: str | None = None
    input_similarity_status: str | None = None


class SubjectTimelineResponse(BaseModel):
    """A subject's studies in time order, with volume changes between them.

    Three statements this payload is careful about:

    * Volumes are compared; **images are not co-registered**. Nothing here
      aligns one study to another.
    * A change is reported only between two dated studies.
    * No response category (CR/PR/SD/PD) is computed. RANO needs a
      reader-chosen slice, reader-drawn perpendiculars and non-imaging criteria
      this application does not hold.
    """

    subject: SubjectResponse
    entries: list[TimelineEntry]
    # True when every entry carries an acquisition date, so the series is in
    # genuine time order rather than upload order.
    fully_dated: bool
    registration_note: str
    response_assessment_note: str
