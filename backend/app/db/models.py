from __future__ import annotations

from datetime import date, datetime
from uuid import uuid4

from sqlalchemy import Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.constants import CaseStatus, JobStatus, JobType
from app.db.base import Base


class SubjectRecord(Base):
    """A subject that several studies belong to, so they can be compared over time.

    The label is a **pseudonymous study identifier**, not a patient identifier.
    Ingest profile ``ingest-nifti-v1`` clears NIfTI header fields when a study
    volume is stored. It does not edit this label. Packet profile ``packet-v1``
    omits the label from the tumor board packet and does not change the stored
    row. Nothing here is matched against a person.
    """

    __tablename__ = "subjects"

    subject_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    # Owning account, scoped exactly like cases and jobs.
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    # Superseded by `treatment_events`, which supports several radiotherapy
    # courses. Still read as a fallback so dates entered before treatment events
    # existed keep working, and still writable; a radiotherapy event always wins.
    radiotherapy_end_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    cases: Mapped[list[CaseRecord]] = relationship(back_populates="subject")
    treatment_events: Mapped[list[TreatmentEventRecord]] = relationship(
        back_populates="subject", cascade="all, delete-orphan"
    )
    pathology: Mapped[PathologyRecord | None] = relationship(
        back_populates="subject", uselist=False, cascade="all, delete-orphan"
    )
    # One demographic and clinical context record. Entered, never predicted,
    # and not a model input. See ClinicalContextRecord.
    clinical_context: Mapped[ClinicalContextRecord | None] = relationship(
        back_populates="subject", uselist=False, cascade="all, delete-orphan"
    )


class CaseRecord(Base):
    __tablename__ = "cases"

    case_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    # Owning account. Nullable only for rows created before authentication
    # existed; such legacy cases are visible to nobody until assigned
    # (scripts/assign_legacy_owner.py).
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    # Optional grouping, so a case can be compared with the same subject's
    # earlier studies. Nullable: a standalone case is the normal case, and every
    # case that existed before subjects did has none.
    subject_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("subjects.subject_id"), nullable=True, index=True
    )
    # Acquisition date, as entered by the user. Nullable, and the timeline
    # refuses to state a direction of change without it: upload order is not
    # time order, and a volume change with the wrong sign is worse than none.
    study_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    # A short free-form label for where this study sits in the series
    # ("baseline", "post-op", "3 month"). Display only; never parsed.
    timepoint_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default=CaseStatus.CREATED.value)
    has_ground_truth: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    total_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    validation_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Ingest profile record. Null means no profile was recorded — including
    # every case stored before ingest-nifti-v1. Never backfilled.
    ingest_deidentification_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    subject: Mapped[SubjectRecord | None] = relationship(back_populates="cases")
    rano_assessment: Mapped[RanoAssessmentRecord | None] = relationship(
        back_populates="case", uselist=False, cascade="all, delete-orphan"
    )
    rano_2_assessment: Mapped["Rano2AssessmentRecord | None"] = relationship(
        back_populates="case", uselist=False, cascade="all, delete-orphan"
    )
    rano_lgg_assessment: Mapped["RanoLggAssessmentRecord | None"] = relationship(
        back_populates="case", uselist=False, cascade="all, delete-orphan"
    )
    measurements: Mapped[list[ReaderMeasurementRecord]] = relationship(
        back_populates="case", cascade="all, delete-orphan"
    )
    key_images: Mapped[list[KeyImageRecord]] = relationship(
        back_populates="case", cascade="all, delete-orphan"
    )
    files: Mapped[list[CaseFileRecord]] = relationship(
        back_populates="case", cascade="all, delete-orphan"
    )
    # Optional derived map (ADC, rCBV, MRS map). Not one of `files`: those rows
    # are the four-modality contract plus an optional segmentation.
    reference_volume: Mapped["ReferenceVolumeRecord | None"] = relationship(
        back_populates="case", uselist=False, cascade="all, delete-orphan"
    )
    jobs: Mapped[list[JobRecord]] = relationship(
        back_populates="case", cascade="all, delete-orphan"
    )
    dicom_study: Mapped["DicomStudyRecord | None"] = relationship(
        back_populates="case", cascade="all, delete-orphan", uselist=False
    )


class SegmentationCorrectionRecord(Base):
    """A reader's corrected segmentation for one result.

    The model's own mask is **never overwritten**. A correction is stored beside
    it as a separate artifact, and both remain readable, because a corrected mask
    and a model mask are different claims and the application must be able to
    show which is which.

    `base_segmentation_sha256` records the exact model output the correction was
    made from, so a correction cannot be silently re-attributed to a different
    run of the same case.
    """

    __tablename__ = "segmentation_corrections"

    correction_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    result_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("results.result_id"), nullable=False, unique=True, index=True
    )
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    stored_relpath: Mapped[str] = mapped_column(String(512), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    # The model output this was corrected from.
    base_segmentation_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    voxels_added: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    voxels_removed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    voxels_relabelled: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # A short note on what was corrected. Not a clinical finding.
    note: Mapped[str | None] = mapped_column(String(256), nullable=True)
    measurements_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    result: Mapped[ResultRecord] = relationship(back_populates="correction")


class ReaderMeasurementRecord(Base):
    """A measurement a reader made on a case's MRI.

    Attached to the **case**, not to a result: the measurement is of the imaging,
    which is immutable once the case is READY, so it survives a re-run of the
    analysis that a result-scoped measurement would not.

    Enough is stored to redraw it exactly — plane, slice, the two points as
    fractions of the displayed slice, and the modality that was on screen. The
    modality matters: a region's intensity statistics are of whichever sequence
    was displayed, and the same rectangle over T1 and over FLAIR are different
    measurements.

    The computed values are stored rather than recomputed on read, because they
    are what the reader saw and quoted.
    """

    __tablename__ = "reader_measurements"

    # Monotonic, for the same reason `activity_events` has one: two measurements
    # stored in the same second tie on `created_at`, and ordering them by a
    # random UUID is no ordering at all.
    sequence: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    measurement_id: Mapped[str] = mapped_column(
        String(36), nullable=False, unique=True, index=True, default=lambda: str(uuid4())
    )
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cases.case_id"), nullable=False, index=True
    )
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    # "distance" or "region".
    tool: Mapped[str] = mapped_column(String(16), nullable=False)
    plane: Mapped[str] = mapped_column(String(16), nullable=False)
    slice_index: Mapped[int] = mapped_column(Integer, nullable=False)
    # Which sequence was displayed. Intensity statistics are of this one.
    modality: Mapped[str] = mapped_column(String(16), nullable=False)
    # The two points, as fractions of the displayed slice, so it can be redrawn.
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)
    # Distance measurements only.
    millimetres: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Region measurements only. Intensity values are in arbitrary units.
    area_mm2: Mapped[float | None] = mapped_column(Float, nullable=True)
    voxel_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mean_intensity: Mapped[float | None] = mapped_column(Float, nullable=True)
    sd_intensity: Mapped[float | None] = mapped_column(Float, nullable=True)
    min_intensity: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_intensity: Mapped[float | None] = mapped_column(Float, nullable=True)
    label: Mapped[str | None] = mapped_column(String(120), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    case: Mapped[CaseRecord] = relationship(back_populates="measurements")


class KeyImageRecord(Base):
    """A view of a case a reader marked as worth coming back to.

    Stored as a **reference to a view, not a rendered picture**. A PNG would be a
    second copy of imaging data in a place with no link back to the NIfTI it came
    from, and it would bake in a display window that this application treats as
    presentation rather than data — the same reason the viewer renders from the
    volume on every slice change instead of caching images. Re-rendering from the
    source means a key image can never disagree with the study it points at.

    Brightness and contrast are recorded because they are part of what the reader
    was looking at, and restoring them restores the view exactly. They never
    change voxel data.

    The percentile pair is recorded for the same reason and is the larger half
    of it: it is the mapping from this volume's own values to black and white,
    so the same slice at 1-99% and at 5-95% are two different pictures. Without
    it a restored key image would be a different view of the right slice.

    `SliceCaptureRecord` does store PNGs and does not contradict this. It is the
    narrow exception for documents that leave the application, where there is no
    volume to re-render from, and it is admissible only because the whole view
    reference is stored with every image. Nothing there replaces a key image:
    the reference remains the source of truth, and a capture sits beside one.
    """

    __tablename__ = "key_images"

    # Monotonic, for the same reason `activity_events` and `reader_measurements`
    # have one: rows created in the same second tie on `created_at`.
    sequence: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key_image_id: Mapped[str] = mapped_column(
        String(36), nullable=False, unique=True, index=True, default=lambda: str(uuid4())
    )
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cases.case_id"), nullable=False, index=True
    )
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    modality: Mapped[str] = mapped_column(String(16), nullable=False)
    plane: Mapped[str] = mapped_column(String(16), nullable=False)
    slice_index: Mapped[int] = mapped_column(Integer, nullable=False)
    # Display-only window settings, so the view can be restored as it was seen.
    brightness: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    contrast: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    # The percentile pair the volume was windowed at. Nullable: rows written
    # before per-sequence windowing existed have no window of their own, and a
    # reader restoring one should get the viewer's default rather than a
    # fabricated pair presented as what they saw.
    window_p_low: Mapped[float | None] = mapped_column(Float, nullable=True)
    window_p_high: Mapped[float | None] = mapped_column(Float, nullable=True)
    overlay_visible: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    caption: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    case: Mapped[CaseRecord] = relationship(back_populates="key_images")


class ActivityEventRecord(Base):
    """One recorded action: who did what to which entity, and when.

    **Append-only.** There is no update or delete path for these rows, because a
    log that can be rewritten records nothing.

    `entity_id` is deliberately **not a foreign key**. The most important thing
    this table can tell anyone is who deleted something, and a cascade would
    erase exactly that record along with the row it describes. These events
    outlive the entities they refer to.

    `changed_fields` names the fields a write touched; the **values are not
    stored**. That keeps clinical data in one place rather than copying it into a
    second table that nothing else protects, while still answering "who changed
    the IDH status".

    Rows are hash-chained. That is tamper evidence for someone who does not
    control the database file. An operator who can rewrite the file can rewrite
    the chain. It is not a regulatory audit record. See docs/activity_history.md.
    """

    __tablename__ = "activity_events"

    # A monotonic sequence, not a timestamp, is what orders a log: several events
    # recorded in one transaction share a timestamp to the second, and ordering
    # them by a random UUID is no ordering at all. It also gives the table a weak
    # tamper-evidence property — a gap means a row was removed — though only a
    # weak one, since the operator controls the database and could renumber.
    sequence: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(
        String(36), nullable=False, unique=True, index=True, default=lambda: str(uuid4())
    )
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    # A controlled vocabulary; see app/services/activity.py.
    action: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    entity_type: Mapped[str] = mapped_column(String(24), nullable=False)
    # Plain string, never a FK: this must survive the entity's deletion.
    entity_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    # Field names only, comma separated. Never values.
    changed_fields: Mapped[str | None] = mapped_column(String(512), nullable=True)
    # A short non-clinical note, e.g. a refusal reason or an export format.
    detail: Mapped[str | None] = mapped_column(String(256), nullable=True)
    # Role at the time of the event. Later role changes do not rewrite it.
    # ``unrecorded`` marks rows that existed before roles were stored.
    actor_role: Mapped[str | None] = mapped_column(String(32), nullable=True)
    # SHA-256 hex of the canonical payload, which includes prev_hash.
    prev_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    event_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Correlation id from the request, when the event was written inside one.
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # ``recorded`` for writes and exports, ``success`` for patient-data reads.
    outcome: Mapped[str | None] = mapped_column(String(16), nullable=True)


class AuditChainHead(Base):
    """The single committed tip of the audit chain.

    Event insert and this row move in one transaction. Sequence 0 and the
    genesis hash mean no event has been appended yet. Verification reads this
    row and does not update it.
    """

    __tablename__ = "audit_chain_head"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    event_hash: Mapped[str] = mapped_column(String(64), nullable=False)


class PathologyRecord(Base):
    """The confirmed pathology and molecular profile a reader recorded.

    One per subject, because pathology describes the tumour rather than one
    study. Every field is **entered**, never predicted: no model in this
    application produces a molecular marker, and nothing here is derived from
    imaging.

    Recording it does two things no imaging model can. WHO CNS 2021 grading of
    diffuse glioma is *molecularly defined*, so IDH status is what makes the
    grade model's cohort premise checkable rather than assumed. And it is the
    only route by which this project accumulates real outcome labels for its own
    models.

    Nothing recorded here alters a model output. Reconciliation is a comparison
    that is displayed, not a correction that is applied.
    """

    __tablename__ = "pathology_records"

    pathology_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    subject_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("subjects.subject_id"), nullable=False, unique=True, index=True
    )
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    # A diagnosis line, not a pasted report. Capped deliberately short.
    diagnosis: Mapped[str | None] = mapped_column(String(160), nullable=True)
    # Structured so the grade model's cohort premise can be checked without
    # parsing the free-text diagnosis.
    tumour_family: Mapped[str] = mapped_column(String(32), nullable=False, default="unknown")
    # 1-4 as the pathologist assigned it, or None when not graded.
    who_grade: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Molecular markers. Each carries "not_tested" and "unknown" distinctly:
    # a marker nobody looked at is not a marker that came back negative.
    idh_status: Mapped[str] = mapped_column(String(16), nullable=False, default="unknown")
    codeletion_1p19q: Mapped[str] = mapped_column(String(16), nullable=False, default="unknown")
    mgmt_promoter: Mapped[str] = mapped_column(String(16), nullable=False, default="unknown")
    atrx_status: Mapped[str] = mapped_column(String(16), nullable=False, default="unknown")
    tert_promoter: Mapped[str] = mapped_column(String(16), nullable=False, default="unknown")
    egfr_amplification: Mapped[str] = mapped_column(String(16), nullable=False, default="unknown")
    cdkn2a_b_deletion: Mapped[str] = mapped_column(String(16), nullable=False, default="unknown")
    h3k27m: Mapped[str] = mapped_column(String(16), nullable=False, default="unknown")
    ki67_percent: Mapped[float | None] = mapped_column(Float, nullable=True)
    report_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    subject: Mapped[SubjectRecord] = relationship(back_populates="pathology")


class ClinicalContextRecord(Base):
    """Age, sex, KPS, presenting symptoms, and baseline steroid dose.

    One per subject, following `PathologyRecord`: these describe the person and
    the presentation, not one study, and a second row over time is not what
    this table is. Every field is **entered by a user**. No model predicts
    them, and no model reads them.

    A null is "not recorded". It is not a guess, and a null steroid dose is
    not zero. Zero is stored only when a user entered zero.

    Nothing in this row is a covariate. The grade ensemble and the tumour-type
    classifier stay image-only; saving this row does not start inference and
    does not change a stored prediction. There is no adjusted grade.
    """

    __tablename__ = "clinical_context_records"

    clinical_context_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    subject_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("subjects.subject_id"), nullable=False, unique=True, index=True
    )
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    # Whole years, as entered. Null when the user left it blank.
    age_years: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # "female" | "male" | "other" | "unknown", or null when left blank.
    # "unknown" is an explicit answer. Null is not recorded. Neither is a guess.
    sex: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # Karnofsky Performance Status: 0, 10, …, 100. Null when not recorded.
    kps: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Free text, capped at the API. Preserved as entered. Null when blank.
    presenting_symptoms: Mapped[str | None] = mapped_column(String(500), nullable=True)
    # Dexamethasone-equivalent daily dose, in milligrams. Null is not zero.
    baseline_steroid_dose_mg: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    subject: Mapped[SubjectRecord] = relationship(back_populates="clinical_context")


class TreatmentEventRecord(Base):
    """One treatment event for a subject.

    A subject's treatment timeline is free-form by design: dose, fractionation
    and regimen are not modelled, because nothing computes on them and a
    structured schema for them would be wrong in a dozen ways before it was right
    in one. `label` takes whatever free text the oncologist needs to see.

    The one field that *is* computed on is the end of a radiotherapy course: it
    opens the 12-week window in which RANO will not call progression from imaging
    alone. Several courses are supported, which is why this replaced the single
    `SubjectRecord.radiotherapy_end_date`.
    """

    __tablename__ = "treatment_events"

    event_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    subject_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("subjects.subject_id"), nullable=False, index=True
    )
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    # "surgery" | "radiotherapy" | "systemic_therapy" | "other"
    event_type: Mapped[str] = mapped_column(String(24), nullable=False)
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    # End of a course. None for a point event such as surgery, or for a course
    # still running.
    end_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    label: Mapped[str | None] = mapped_column(String(120), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    subject: Mapped[SubjectRecord] = relationship(back_populates="treatment_events")


class RanoAssessmentRecord(Base):
    """What a reader entered for one study's RANO assessment.

    One per case. These are **inputs**, not outputs: the category is computed
    from them on read by `app/services/rano.py` and never stored, so correcting a
    rule or a threshold cannot leave stale categories behind in the database.
    """

    __tablename__ = "rano_assessments"

    assessment_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cases.case_id"), nullable=False, unique=True, index=True
    )
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    # Sum of products of perpendicular diameters, mm².
    spd_mm2: Mapped[float | None] = mapped_column(Float, nullable=True)
    # "reader_entered" or "automated_extent". An automated extent is not a RANO
    # measurement and the computed assessment says so.
    measurement_source: Mapped[str] = mapped_column(
        String(24), nullable=False, default="reader_entered"
    )
    measurable_disease: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    new_lesion: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    non_enhancing_progression: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    # Dexamethasone-equivalent daily dose.
    steroid_dose_mg: Mapped[float | None] = mapped_column(Float, nullable=True)
    clinical_status: Mapped[str] = mapped_column(String(16), nullable=False, default="stable")
    # Null on rows written before this column existed. Those rows are RANO 2010.
    # The null is not backfilled: reading resolves it, writing a new version does not.
    criteria_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    case: Mapped[CaseRecord] = relationship(back_populates="rano_assessment")


class Rano2AssessmentRecord(Base):
    """Reader inputs for one study under RANO 2.0.

    A second row, not a replacement. The same case may also hold a
    `RanoAssessmentRecord`. Saving one does not write the other, and the
    category is still computed on read by `assess_series_rano_2`.
    """

    __tablename__ = "rano_2_assessments"

    assessment_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cases.case_id"), nullable=False, unique=True, index=True
    )
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    criteria_version: Mapped[str] = mapped_column(String(64), nullable=False)
    spd_mm2: Mapped[float | None] = mapped_column(Float, nullable=True)
    measurement_source: Mapped[str] = mapped_column(
        String(24), nullable=False, default="reader_entered"
    )
    measurable_disease: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    new_lesion: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    non_enhancing_progression: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    steroid_dose_mg: Mapped[float | None] = mapped_column(Float, nullable=True)
    clinical_status: Mapped[str] = mapped_column(String(16), nullable=False, default="stable")
    # "newly_diagnosed_radiotherapy" or "pretreatment". The reader selects it.
    clinical_setting: Mapped[str] = mapped_column(String(40), nullable=False)
    antiangiogenic_assessment: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    case: Mapped[CaseRecord] = relationship(back_populates="rano_2_assessment")


class RanoLggAssessmentRecord(Base):
    """Reader inputs for one study under RANO-LGG.

    A third row. The same case may also hold a RANO 2010 row and a RANO 2.0
    row. Saving this one does not write the others. The category is computed
    on read by `assess_series_rano_lgg` from these inputs only.
    """

    __tablename__ = "rano_lgg_assessments"

    assessment_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cases.case_id"), nullable=False, unique=True, index=True
    )
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    criteria_version: Mapped[str] = mapped_column(String(64), nullable=False)
    # Reader-entered product of perpendicular diameters of the T2/FLAIR target
    # lesion, mm². Not the automated NE measurement. Null means not entered.
    t2_flair_spd_mm2: Mapped[float | None] = mapped_column(Float, nullable=True)
    measurement_source: Mapped[str] = mapped_column(
        String(24), nullable=False, default="reader_entered"
    )
    measurable_disease: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    new_lesion: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    new_or_increased_enhancement: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    unequivocal_nonmeasurable_progression: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    # Null when the reader did not say. Not a substitute for zero.
    residual_enhancement: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    steroid_dose_mg: Mapped[float | None] = mapped_column(Float, nullable=True)
    clinical_status: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    case: Mapped[CaseRecord] = relationship(back_populates="rano_lgg_assessment")


class CaseFileRecord(Base):
    __tablename__ = "case_files"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    case_id: Mapped[str] = mapped_column(String(36), ForeignKey("cases.case_id"), nullable=False, index=True)
    modality: Mapped[str] = mapped_column(String(16), nullable=False)
    stored_relpath: Mapped[str] = mapped_column(String(512), nullable=False)
    # Storage name (`t1.nii.gz`), not the client-supplied filename. Rows written
    # before ingest de-identification may still hold a client name; the case
    # API returns the storage basename instead.
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    shape_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    affine_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    spacing_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    warnings_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    content_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)

    case: Mapped[CaseRecord] = relationship(back_populates="files")


class JobRecord(Base):
    """Persistent job model with explicit state machine.

    States: QUEUED → RUNNING → COMPLETED | FAILED
    A queued job must never jump directly to COMPLETED without execution.
    """

    __tablename__ = "jobs"

    job_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    case_id: Mapped[str] = mapped_column(String(36), ForeignKey("cases.case_id"), nullable=False, index=True)
    # Copied from the case at creation; every job endpoint checks it.
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    job_type: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default=JobStatus.QUEUED.value, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    progress: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    inference_source: Mapped[str] = mapped_column(String(20), nullable=False, default="mock")
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Set only while a worker holds this job. Cleared on completion, failure,
    # and requeue. A commit is refused when the token no longer matches.
    worker_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    lease_token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # How many times crash recovery has requeued this job. An inference
    # failure does not increment it and is not retried.
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # claimed, inferring, outputs_on_disk, persisting. Null while queued.
    execution_phase: Mapped[str | None] = mapped_column(String(32), nullable=True)

    case: Mapped[CaseRecord] = relationship(back_populates="jobs")
    result: Mapped[ResultRecord | None] = relationship(
        back_populates="job", uselist=False, cascade="all, delete-orphan"
    )
    outbox: Mapped["JobOutboxRecord | None"] = relationship(
        back_populates="job", uselist=False, cascade="all, delete-orphan"
    )


class ResultRecord(Base):
    """Persistent result model. 1:1 with JobRecord.

    Stores artifact paths (relative, never exposed to API clients),
    measurements JSON, and metadata JSON.
    """

    __tablename__ = "results"

    result_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    job_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("jobs.job_id"), nullable=False, unique=True
    )
    case_id: Mapped[str] = mapped_column(String(36), ForeignKey("cases.case_id"), nullable=False, index=True)
    segmentation_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    measurements_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    job: Mapped[JobRecord] = relationship(back_populates="result")
    correction: Mapped[SegmentationCorrectionRecord | None] = relationship(
        back_populates="result", uselist=False, cascade="all, delete-orphan"
    )
    captures: Mapped[list[SliceCaptureRecord]] = relationship(
        back_populates="result", cascade="all, delete-orphan"
    )


class SliceCaptureRecord(Base):
    """A PNG of one rendered slice, stored **beside** the view reference it came from.

    `KeyImageRecord` above refuses to store pixels, for reasons that still hold:
    a picture is a second copy of imaging data, and it bakes in a display window
    that this application treats as presentation rather than data. This table
    does not reverse that judgement — it is the narrow exception that two
    deliverables cannot fake, a PDF report and a tumour-board packet, each of
    which must show what the reader was looking at on paper where no volume and
    no renderer exist.

    The exception is admissible only because the full view reference travels
    with every row. Sequence, plane, slice index, the percentile window,
    brightness and contrast, and the overlay state are all recorded, so the
    picture can always be traced back to the volume and the window that produced
    it — and a reader can re-open that view in the viewer and see the same thing.
    A row that could not do that is refused rather than stored
    (`schemas/slice_captures.py`), which is the one rule that keeps a stored PNG
    from becoming imaging data with no provenance.

    `provenance_verdict`, `model_version`, `checkpoint_id` and
    `segmentation_sha256` are stamped **by the server** from the result's own
    metadata, never taken from the client. They are what makes the image
    inseparable from whether its segmentation was verified: a capture of a
    result whose provenance could not be verified says so on the row, and a
    capture carrying overlay pixels can only exist where an overlay was
    displayable.

    The percentile window is **not nullable here**, unlike on a key image. A key
    image without one restores at the viewer's default, which is honest because
    nothing was rendered; a PNG was rendered at one specific window and claiming
    otherwise would describe a picture that does not exist.
    """

    __tablename__ = "slice_captures"

    # Monotonic, for the same reason the other reader-owned tables have one:
    # rows created in the same second tie on `created_at`.
    sequence: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    capture_id: Mapped[str] = mapped_column(
        String(36), nullable=False, unique=True, index=True, default=lambda: str(uuid4())
    )
    # Attached to the result, not the case: the overlay pixels in the image are
    # one job's output, and the provenance stamped beside them is that job's.
    result_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("results.result_id"), nullable=False, index=True
    )
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cases.case_id"), nullable=False, index=True
    )
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )

    # ── The stated view: everything needed to find this picture again ────────
    modality: Mapped[str] = mapped_column(String(16), nullable=False)
    plane: Mapped[str] = mapped_column(String(16), nullable=False)
    slice_index: Mapped[int] = mapped_column(Integer, nullable=False)
    window_p_low: Mapped[float] = mapped_column(Float, nullable=False)
    window_p_high: Mapped[float] = mapped_column(Float, nullable=False)
    brightness: Mapped[float] = mapped_column(Float, nullable=False)
    contrast: Mapped[float] = mapped_column(Float, nullable=False)
    # Whether overlay pixels are IN the image — not whether a toggle was on.
    overlay_visible: Mapped[bool] = mapped_column(Boolean, nullable=False)
    # Null when no overlay was drawn: there is no opacity of an absent overlay.
    overlay_opacity: Mapped[float | None] = mapped_column(Float, nullable=True)
    view_mode: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # Which labels were drawn, as a JSON array. Empty when the overlay was off:
    # the same slice with oedema hidden is a different picture.
    regions_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")

    # ── Stamped by the server from this result ───────────────────────────────
    provenance_verdict: Mapped[str] = mapped_column(String(16), nullable=False)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    checkpoint_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # The exact mask whose contours are in the image, when one was drawn.
    segmentation_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # ── The file itself ──────────────────────────────────────────────────────
    stored_relpath: Mapped[str] = mapped_column(String(512), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    byte_size: Mapped[int] = mapped_column(Integer, nullable=False)
    # Read from the PNG's own header, not from what the client claimed.
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    caption: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    result: Mapped[ResultRecord] = relationship(back_populates="captures")


class ReferenceVolumeRecord(Base):
    """One optional reference volume for a study.

    A derived parametric map the reader asked to look at — ADC, rCBV, or a
    single-volume MRS map. It is not a modality slot. The four-modality
    contract stays T1, T1ce, T2, and FLAIR, and this row is never an input to
    segmentation, grading, tumour-type classification, or the input-similarity
    check.

    `reference_type` is what the user selected. It is not inferred from the
    file name or from voxel values. `geometry_compatible` is a header
    comparison against the study MRI (shape, spacing, affine, orientation).
    A false value means the viewer withholds the volume. Nothing here
    resamples or registers it.

    The stored file is the upload bytes. `content_sha256` is the SHA-256 of
    those bytes. `stored_relpath` is relative storage, never returned by the API.
    """

    __tablename__ = "reference_volumes"

    reference_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cases.case_id"), nullable=False, unique=True, index=True
    )
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    reference_type: Mapped[str] = mapped_column(String(16), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_relpath: Mapped[str] = mapped_column(String(512), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    shape_json: Mapped[str] = mapped_column(Text, nullable=False)
    affine_json: Mapped[str] = mapped_column(Text, nullable=False)
    spacing_json: Mapped[str] = mapped_column(Text, nullable=False)
    geometry_compatible: Mapped[bool] = mapped_column(Boolean, nullable=False)
    geometry_detail: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    case: Mapped[CaseRecord] = relationship(back_populates="reference_volume")


class JobOutboxRecord(Base):
    """One publication intent for one job.

    Written in the same transaction as the QUEUED job. The broker is not
    part of that transaction. A row stays ``pending`` until a publisher
    observes a successful publish, so a crash between commit and publish
    is retryable. The payload is the job id and nothing else.
    """

    __tablename__ = "job_outbox"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    job_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("jobs.job_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending", index=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[str | None] = mapped_column(String(128), nullable=True)
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    job: Mapped[JobRecord] = relationship(back_populates="outbox")


class WorkerHeartbeatRecord(Base):
    """Liveness of one worker process. Recovery treats a silent worker as dead."""

    __tablename__ = "worker_heartbeats"

    worker_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="alive")
    inference_source: Mapped[str | None] = mapped_column(String(20), nullable=True)
    model_loaded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    app_role: Mapped[str | None] = mapped_column(String(16), nullable=True)


class ResourceLeaseRecord(Base):
    """One named capacity slot.

    ``gpu`` is the inference slot. There is one row, so one worker process
    may hold the accelerator. ``retention_sweep`` is unused as a lease; the
    sweep uses a PostgreSQL advisory lock instead. The row exists so a
    deployment can see the name.
    """

    __tablename__ = "resource_leases"

    resource_name: Mapped[str] = mapped_column(String(64), primary_key=True)
    holder_worker_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    job_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    acquired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class CoordinationLockRecord(Base):
    """A row locked with the surrounding transaction.

    PostgreSQL case-file exclusion uses an advisory lock. This row is the
    SQLite stand-in: updating it reserves the database write lock until
    commit, which is what the single-process tests already depend on.
    """

    __tablename__ = "coordination_locks"

    name: Mapped[str] = mapped_column(String(64), primary_key=True)


class DicomStudyRecord(Base):
    """One DICOM ingest, owned like a case.

    ``study_instance_uid`` is the DICOM study UID after de-identification
    kept it for geometry and for a later structure-set export. It is not a
    patient name. Patient name is not a column.
    """

    __tablename__ = "dicom_studies"

    study_row_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cases.case_id", ondelete="CASCADE"), nullable=False, unique=True, index=True
    )
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True, index=True
    )
    transport: Mapped[str] = mapped_column(String(16), nullable=False)
    study_instance_uid: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    deidentification_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    overrides_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    instance_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    case: Mapped[CaseRecord] = relationship(back_populates="dicom_study")
    runs: Mapped[list["DicomPreprocessingRunRecord"]] = relationship(
        back_populates="study", cascade="all, delete-orphan"
    )


class DicomPreprocessingRunRecord(Base):
    """One preprocessing attempt. A later attempt inserts another row.

    Rows are not rewritten into a success. ``inference_eligible`` is false
    unless every contract gate passed, which ``clinical-dicom-v1`` does not do.
    """

    __tablename__ = "dicom_preprocessing_runs"

    run_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    study_row_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("dicom_studies.study_row_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    case_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    job_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    profile: Mapped[str] = mapped_column(String(64), nullable=False)
    profile_version: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    inference_eligible: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    provenance_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    study: Mapped[DicomStudyRecord] = relationship(back_populates="runs")
