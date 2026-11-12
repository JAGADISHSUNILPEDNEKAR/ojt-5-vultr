"""Subject, timepoint and longitudinal-comparison payloads."""

from datetime import date, datetime
from typing import Literal

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.services.rano import (
    CLINICAL_SETTING_NEWLY_DIAGNOSED_RADIOTHERAPY,
    CLINICAL_SETTING_PRETREATMENT,
    CRITERIA_VERSION,
    CRITERIA_VERSION_RANO_2_0,
)
from app.services.rano_lgg import CRITERIA_VERSION_RANO_LGG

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
    label: str | None = Field(default=None, min_length=1, max_length=LABEL_MAX_LENGTH)
    # End of the radiotherapy course. Opens the 12-week window in which RANO will
    # not call progression from imaging alone.
    radiotherapy_end_date: date | None = None
    clear_radiotherapy_end_date: bool = False

    @field_validator("label")
    @classmethod
    def _strip(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("A subject label cannot be blank.")
        return stripped


class SubjectResponse(BaseModel):
    subject_id: str
    label: str
    radiotherapy_end_date: date | None = None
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


# ─── RANO response assessment ────────────────────────────────────────────────

CLINICAL_STATUSES = ("improved", "stable", "worse")
MEASUREMENT_SOURCES = ("reader_entered", "automated_extent")


class RanoAssessmentInput(BaseModel):
    """What a reader enters for one study.

    These are inputs only. The category is computed from them on read and never
    stored, so correcting a threshold cannot leave a stale category behind.

    `criteria_version` selects the calculator. Omitting it keeps RANO 2010, which
    is the version every existing client already saved. RANO 2.0 is never the
    default, and it requires the reader to name the baseline setting.
    """

    spd_mm2: float | None = Field(default=None, ge=0)
    measurement_source: Literal["reader_entered", "automated_extent"] = "reader_entered"
    measurable_disease: bool = True
    new_lesion: bool = False
    non_enhancing_progression: bool = False
    steroid_dose_mg: float | None = Field(default=None, ge=0)
    clinical_status: Literal["improved", "stable", "worse"] = "stable"
    criteria_version: Literal[
        "RANO 2010 (high-grade glioma)",
        "RANO 2.0 (2023)",
        "RANO-LGG (2011)",
    ] = CRITERIA_VERSION
    # RANO 2.0 baseline rule. Ignored by the RANO 2010 calculator.
    clinical_setting: (
        Literal["newly_diagnosed_radiotherapy", "pretreatment"] | None
    ) = None
    antiangiogenic_assessment: bool = False
    # RANO-LGG only. The reader-entered T2/FLAIR product. Not the enhancing SPD
    # and not the automated NE measurement. Null means not entered.
    t2_flair_spd_mm2: float | None = Field(default=None, ge=0)
    new_or_increased_enhancement: bool = False
    unequivocal_nonmeasurable_progression: bool = False
    # Null when the reader did not say. Not converted to false or to zero.
    residual_enhancement: bool | None = None

    @model_validator(mode="after")
    def _version_requirements(self) -> "RanoAssessmentInput":
        if (
            self.criteria_version == CRITERIA_VERSION_RANO_2_0
            and self.clinical_setting
            not in {
                CLINICAL_SETTING_NEWLY_DIAGNOSED_RADIOTHERAPY,
                CLINICAL_SETTING_PRETREATMENT,
            }
        ):
            raise ValueError(
                "RANO 2.0 requires a clinical setting: newly diagnosed glioma "
                "treated with radiotherapy, or a pretreatment baseline. It is not "
                "inferred from the tumour grade."
            )
        if (
            self.criteria_version == CRITERIA_VERSION_RANO_LGG
            and "clinical_status" not in self.model_fields_set
        ):
            raise ValueError(
                "RANO-LGG requires a clinical status. It is not assumed stable, "
                "and it is not taken from the model's WHO grade."
            )
        return self


class RanoAssessmentRecordResponse(RanoAssessmentInput):
    """A stored assessment, echoed back with its case.

    `criteria_version` is the version the row was saved under. A historical
    RANO 2010 row whose column is null is reported as RANO 2010; the null is
    not rewritten.
    """

    case_id: str
    updated_at: datetime
    # The stored version string. A historical value is echoed, not rewritten
    # to the current calculator's version.
    criteria_version: str


class RanoTimepointAssessment(BaseModel):
    """What the criteria support saying about one study.

    `category` is what may be asserted. When confirmation is outstanding it is
    `not_evaluable` and `provisional_category` carries what the imaging suggests
    — the same shape this application uses elsewhere for a withheld headline.
    """

    case_id: str
    study_date: date
    timepoint_label: str | None = None
    category: Literal["CR", "PR", "MR", "SD", "PD", "not_evaluable"]
    provisional_category: Literal["CR", "PR", "MR", "SD", "PD"] | None = None
    confirmation_required: bool = False
    confirmed: bool | None = None
    pseudoprogression: bool = False
    is_baseline: bool = False
    spd_mm2: float | None = None
    baseline_spd_mm2: float | None = None
    nadir_spd_mm2: float | None = None
    nadir_date: date | None = None
    percent_change_from_baseline: float | None = None
    percent_change_from_nadir: float | None = None
    days_since_baseline: int | None = None
    within_post_radiotherapy_window: bool = False
    # Which radiotherapy course opened the window this study falls in.
    post_radiotherapy_window_from: date | None = None
    measurement_source: str = "reader_entered"
    reasons: list[str] = Field(default_factory=list)
    criteria_version: str
    # `reader_enhancing_spd` for RANO 2010 and RANO 2.0.
    # `reader_entered_t2_flair_product` for RANO-LGG.
    measurement_basis: str = "reader_enhancing_spd"
    # RANO 2.0. Absent on a RANO 2010 result.
    clinical_setting: str | None = None
    pre_baseline: bool = False
    antiangiogenic_assessment: bool = False
    non_enhancing_evaluated: bool = False


class RanoCriteriaSet(BaseModel):
    """One criteria version, computed only from the inputs stored under it."""

    criteria_version: str
    assessments: list[RanoTimepointAssessment]
    excluded_undated_case_ids: list[str] = Field(default_factory=list)
    missing_assessment_case_ids: list[str] = Field(default_factory=list)
    calculator_note: str
    limitations: list[str] = Field(default_factory=list)


class SubjectRanoResponse(BaseModel):
    """A subject's RANO series, computed from entered criteria.

    This is a calculator, not a measurement and not a prediction. It applies
    published thresholds to values a reader entered. Undated studies are excluded
    entirely: a response category describes a change over time, and a study with
    no acquisition date has no verifiable place in time.
    """

    subject: SubjectResponse
    criteria_version: str
    assessments: list[RanoTimepointAssessment]
    # Studies left out because they carry no acquisition date.
    excluded_undated_case_ids: list[str] = Field(default_factory=list)
    # Studies with a date but no entered assessment.
    missing_assessment_case_ids: list[str] = Field(default_factory=list)
    # Every radiotherapy course end the assessment was computed against, and
    # which source supplied them.
    radiotherapy_end_dates: list[date] = Field(default_factory=list)
    radiotherapy_window_source: Literal["treatment_events", "subject_field", "none"] = "none"
    calculator_note: str
    # Both criteria sets for this subject. The fields above stay the RANO 2010
    # set so an existing client keeps reading the version it already used.
    criteria_sets: list[RanoCriteriaSet] = Field(default_factory=list)
    disclaimer: str = ""


# ─── Treatment events ────────────────────────────────────────────────────────

EVENT_TYPES = ("surgery", "radiotherapy", "systemic_therapy", "other")
EVENT_LABEL_MAX_LENGTH = 120


class TreatmentEventInput(BaseModel):
    """One treatment event.

    Dose, fractionation and regimen go in `label` rather than being modelled:
    nothing computes on them, and a structured schema would be wrong in a dozen
    ways before it was right in one. The end of a radiotherapy course is the one
    field that is computed on — it opens the RANO window.
    """

    event_type: Literal["surgery", "radiotherapy", "systemic_therapy", "other"]
    start_date: date
    end_date: date | None = None
    label: str | None = Field(default=None, max_length=EVENT_LABEL_MAX_LENGTH)

    @field_validator("label")
    @classmethod
    def _strip_label(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None

    @model_validator(mode="after")
    def _check_range(self) -> "TreatmentEventInput":
        if self.end_date is not None and self.end_date < self.start_date:
            raise ValueError("A treatment event cannot end before it starts.")
        return self


class TreatmentEventResponse(TreatmentEventInput):
    event_id: str
    subject_id: str
    created_at: datetime
    updated_at: datetime


class TreatmentEventListResponse(BaseModel):
    """A subject's treatment events, earliest first.

    `radiotherapy_end_dates` is what the RANO calculator consumes: every
    radiotherapy course's end, so a study is judged against the course that
    preceded it rather than against one global date.
    """

    events: list[TreatmentEventResponse]
    radiotherapy_end_dates: list[date]
    # "treatment_events", "subject_field" or "none" — which source supplied the
    # dates above, so a reader can tell a legacy single date from real courses.
    radiotherapy_window_source: Literal["treatment_events", "subject_field", "none"]


# ─── Pathology and molecular profile ─────────────────────────────────────────

# A marker nobody looked at is distinct from one that came back negative, so
# "not_tested" and "unknown" are both offered and neither is a result.
MarkerPresence = Literal["present", "absent", "not_tested", "unknown"]
IdhStatus = Literal["mutant", "wildtype", "not_tested", "unknown"]
MethylationStatus = Literal["methylated", "unmethylated", "not_tested", "unknown"]
RetentionStatus = Literal["retained", "loss", "not_tested", "unknown"]
MutationStatus = Literal["mutant", "wildtype", "not_tested", "unknown"]

TumourFamily = Literal[
    "adult_diffuse_glioma",
    "other_glioma",
    "meningioma",
    "pituitary",
    "metastasis",
    "other",
    "unknown",
]

DIAGNOSIS_MAX_LENGTH = 160


class PathologyInput(BaseModel):
    """A recorded pathology result. Entered, never predicted.

    `diagnosis` is a diagnosis *line*, capped short on purpose: a pathology
    report is highly identifying and this application has no PHI handling, so the
    field is not a place to paste one.
    """

    diagnosis: str | None = Field(default=None, max_length=DIAGNOSIS_MAX_LENGTH)
    # Structured so the grade model's cohort premise can be checked without
    # parsing free text.
    tumour_family: TumourFamily = "unknown"
    who_grade: int | None = Field(default=None, ge=1, le=4)
    idh_status: IdhStatus = "unknown"
    codeletion_1p19q: MarkerPresence = "unknown"
    mgmt_promoter: MethylationStatus = "unknown"
    atrx_status: RetentionStatus = "unknown"
    tert_promoter: MutationStatus = "unknown"
    egfr_amplification: MarkerPresence = "unknown"
    cdkn2a_b_deletion: MarkerPresence = "unknown"
    h3k27m: MutationStatus = "unknown"
    ki67_percent: float | None = Field(default=None, ge=0, le=100)
    report_date: date | None = None

    @field_validator("diagnosis")
    @classmethod
    def _strip_diagnosis(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None


class PathologyResponse(PathologyInput):
    subject_id: str
    updated_at: datetime


class GradeReconciliationResponse(BaseModel):
    agreement: Literal["agrees", "disagrees", "out_of_model_range", "not_comparable"]
    pathology_grade: int | None = None
    model_grade_group: str | None = None
    model_overcalled: bool | None = None
    detail: str


class CohortPremiseCheckResponse(BaseModel):
    state: Literal["holds", "refuted", "unknown"]
    recorded_family: TumourFamily = "unknown"
    detail: str


class PathologyReconciliationResponse(BaseModel):
    """What a recorded pathology result lets this application say.

    A comparison, never a correction: no model output is altered by anything
    here, and the notes say so on every response.
    """

    has_pathology: bool
    pathology: PathologyResponse | None = None
    grade: GradeReconciliationResponse | None = None
    cohort_premise: CohortPremiseCheckResponse | None = None
    missing_for_integrated_diagnosis: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    # The study whose grade was compared, so a reader knows which one it was.
    compared_case_id: str | None = None
    compared_study_date: date | None = None


# ─── Demographic and clinical context ────────────────────────────────────────

# Entered, never predicted. Null means not recorded. Unknown sex is an explicit
# answer and is not the same as leaving the field blank.
RecordedSex = Literal["female", "male", "other", "unknown"]


class ClinicalContextInput(BaseModel):
    """A subject's demographic and clinical context.

    Every field is optional. A missing key on an update leaves the stored value
    alone. An explicit null clears that field. A steroid dose that was not
    recorded is null, never zero. Invalid numbers are rejected, not clamped.

    `baseline_steroid_dose_mg` is a dexamethasone-equivalent daily dose, in
    milligrams. Age is whole years. KPS is the Karnofsky scale, 0 to 100 in
    steps of 10. Presenting symptoms are kept as entered, up to 500 characters.
    """

    model_config = ConfigDict(extra="forbid")

    age_years: int | None = None
    sex: RecordedSex | None = None
    kps: int | None = None
    presenting_symptoms: str | None = Field(default=None, max_length=500)
    baseline_steroid_dose_mg: float | None = None

    @field_validator("age_years", "kps", mode="before")
    @classmethod
    def _whole_number_or_null(cls, value: object) -> object:
        if value is None:
            return None
        # `bool` is an int subclass, and a float must not be truncated into range.
        if type(value) is not int:
            raise ValueError("must be a whole number, or null when not recorded")
        return value

    @field_validator("age_years")
    @classmethod
    def _age_range(cls, value: int | None) -> int | None:
        if value is None:
            return None
        if value < 0 or value > 130:
            raise ValueError("must be from 0 to 130 years, or null when not recorded")
        return value

    @field_validator("kps")
    @classmethod
    def _kps_scale(cls, value: int | None) -> int | None:
        if value is None:
            return None
        if value not in range(0, 101, 10):
            raise ValueError(
                "must be a Karnofsky Performance Status from 0 to 100 in steps of 10, "
                "or null when not recorded"
            )
        return value

    @field_validator("presenting_symptoms")
    @classmethod
    def _symptoms(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "\x00" in value:
            raise ValueError("must not contain a null character")
        # A blank line is not recorded. Any other character, including internal
        # spaces, is kept exactly as entered.
        if value.strip() == "":
            return None
        return value

    @field_validator("baseline_steroid_dose_mg", mode="before")
    @classmethod
    def _steroid_dose(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                "must be a number of milligrams per day, or null when not recorded"
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("must be a finite number of milligrams per day")
        if value < 0:
            raise ValueError(
                "must be zero or greater. A dose that was not recorded is null, "
                "not zero and not a negative number"
            )
        return float(value)


class ClinicalContextResponse(ClinicalContextInput):
    """The stored record. Units are fixed; they are not a sixth entered field."""

    clinical_context_id: str
    subject_id: str
    created_at: datetime
    updated_at: datetime


class ClinicalContextView(BaseModel):
    """The record, or an explicit statement that none has been saved.

    `disclaimer` is target.md §7.10. It is present whether or not a record exists.
    """

    has_record: bool
    context: ClinicalContextResponse | None = None
    disclaimer: str
    age_unit: Literal["years"] = "years"
    steroid_dose_unit: Literal["mg/day dexamethasone-equivalent"] = (
        "mg/day dexamethasone-equivalent"
    )


# ─── Extent of resection ─────────────────────────────────────────────────────


class RegionResectionResponse(BaseModel):
    """Extent of resection for one region, in cm³ and percent."""

    key: Literal["ET", "TC", "WT"]
    pre_op_cm3: float
    residual_cm3: float
    removed_cm3: float
    # None when the pre-operative volume was zero: a percentage of nothing is
    # undefined, not 100%.
    percent_removed: float | None = None


class ResectionAssessmentResponse(BaseModel):
    """What the studies either side of one surgery support saying.

    **No gross-total / subtotal category is assigned.** Published thresholds
    disagree, so the percentage and the residual volume are reported instead —
    residual volume being what the survival literature associates with outcome.

    `timing` says whether the post-operative study falls inside the 72-hour
    window beyond which post-surgical reactive enhancement confounds the
    measurement. Dates are stored without times, so day 3 is `borderline` rather
    than rounded in either direction.
    """

    surgery_event_id: str
    surgery_date: date
    surgery_label: str | None = None
    pre_op_case_id: str | None = None
    pre_op_date: date | None = None
    post_op_case_id: str | None = None
    post_op_date: date | None = None
    days_before_surgery: int | None = None
    days_after_surgery: int | None = None
    timing: Literal["within_window", "borderline", "outside_window", "unknown"] = "unknown"
    regions: list[RegionResectionResponse] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class SubjectResectionResponse(BaseModel):
    """One assessment per recorded surgery, earliest first."""

    subject: SubjectResponse
    assessments: list[ResectionAssessmentResponse] = Field(default_factory=list)
    # Surgeries are read from treatment events; without one, nothing is assessed.
    surgery_count: int = 0
    note: str
