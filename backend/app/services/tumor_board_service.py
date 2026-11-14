"""Assemble a tumor board packet from records the application already stores.

The packet is a reading of existing rows. It does not render a NIfTI, recompute
a segmentation measurement, run inference, or write a clinical record. RANO
categories and extent-of-resection figures are the same calculations the
subject pages already perform on read; neither is stored back as a new
assessment.

De-identification profile `packet-v1` is applied here, on the way out. The
source rows are not modified.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date, datetime

from sqlalchemy.orm import Session

from app.core.constants import ErrorCode
from app.core.errors import AppError
from app.db.models import (
    CaseRecord,
    ClinicalContextRecord,
    PathologyRecord,
    Rano2AssessmentRecord,
    RanoAssessmentRecord,
    RanoLggAssessmentRecord,
    ResultRecord,
    SliceCaptureRecord,
)
from app.schemas.slice_captures import CAPTURE_NOTE
from app.schemas.deidentification import IngestDeidentificationView
from app.schemas.tumor_board import (
    CapturePreview,
    DeidentificationPreview,
    SectionPreview,
    TumorBoardPreview,
)
from app.services import rano, rano_lgg
from app.services.clinical_context import (
    CLINICAL_CONTEXT_DISCLAIMER,
    display_optional_number,
    display_sex,
    display_symptoms,
)
from app.services.ingest_deidentify import view_from_stored
from app.services.deidentify import (
    PROFILE_ID,
    PROFILE_LABEL,
    PROFILE_VERSION,
    RESIDUAL_LIMITATIONS,
    STANDING_OMISSIONS,
    cover_disclaimer,
    profile_statement,
    reader_token,
    scrub_free_text,
)
from app.services.result_service import ResultService
from app.services.slice_capture_store import (
    MAX_CAPTURE_BYTES,
    SliceCaptureStore,
    read_png_facts,
)
from app.services.subject_service import (
    CALCULATOR_NOTE,
    REGISTRATION_NOTE,
    RESECTION_NOTE,
    SubjectService,
)

logger = logging.getLogger(__name__)

MAX_PACKET_CAPTURES = 16

UNAVAILABLE = "unavailable"

_VOLUME_KEYS = ("WT", "TC", "ET")
_DERIVED_LABELS = (
    ("necrotic_fraction_of_core", "necrotic fraction of core"),
    ("edema_to_core_ratio", "edema-to-core ratio"),
)


@dataclass
class StoredMeasurements:
    """Volumes read out of a stored measurements document. Missing stays missing."""

    whole_tumor_cm3: float | None
    tumor_core_cm3: float | None
    enhancing_cm3: float | None
    regions_cm3: dict[str, float | None]
    derived: dict[str, float | None]
    legacy_foreground_only: bool
    non_enhancing_cm3: float | None


@dataclass
class VolumeRow:
    case_id: str
    study_date: date | None
    timepoint_label: str | None
    ordering_basis: str
    result_id: str | None
    measurements: StoredMeasurements | None
    unavailable_reason: str | None


@dataclass
class RanoRow:
    case_id: str
    study_date: date | None
    timepoint_label: str | None
    spd_mm2: float | None
    measurement_source: str
    measurable_disease: bool
    new_lesion: bool
    non_enhancing_progression: bool
    steroid_dose_mg: float | None
    clinical_status: str
    entered_by: str
    entered_on: date | None
    category: str | None
    provisional_category: str | None
    criteria_version: str | None
    reasons: list[str]
    pseudoprogression: bool
    confirmation_required: bool
    category_note: str
    clinical_setting: str | None = None
    antiangiogenic_assessment: bool = False
    # RANO-LGG. None on a RANO 2010 or RANO 2.0 row.
    t2_flair_spd_mm2: float | None = None
    new_or_increased_enhancement: bool | None = None
    unequivocal_nonmeasurable_progression: bool | None = None
    residual_enhancement: bool | None = None


@dataclass
class TreatmentRow:
    event_id: str
    event_type: str
    start_date: date
    end_date: date | None
    label: str | None
    entered_by: str


@dataclass
class PathologyView:
    present: bool
    lines: list[tuple[str, str]]
    entered_by: str
    entered_on: date | None
    note: str


@dataclass
class ClinicalContextSection:
    """User-entered context copied into the packet. Not a model output."""

    present: bool
    lines: list[tuple[str, str]]
    entered_by: str
    entered_on: date | None
    note: str
    disclaimer: str


def empty_clinical_context_section() -> ClinicalContextSection:
    return ClinicalContextSection(
        present=False,
        lines=[],
        entered_by="not recorded",
        entered_on=None,
        note="No demographic or clinical context has been entered.",
        disclaimer=CLINICAL_CONTEXT_DISCLAIMER,
    )


@dataclass
class ResectionRegionView:
    key: str
    pre_op_cm3: float
    residual_cm3: float
    removed_cm3: float
    percent_removed: float | None


@dataclass
class ResectionItem:
    surgery_event_id: str
    surgery_date: date
    surgery_label: str | None
    pre_op_case_id: str | None
    pre_op_date: date | None
    post_op_case_id: str | None
    post_op_date: date | None
    days_before_surgery: int | None
    days_after_surgery: int | None
    timing: str
    regions: list[ResectionRegionView]
    reasons: list[str]


@dataclass
class PacketCapture:
    capture_id: str
    result_id: str
    case_id: str
    modality: str
    plane: str
    slice_index: int
    window_p_low: float
    window_p_high: float
    brightness: float
    contrast: float
    overlay_visible: bool
    overlay_opacity: float | None
    view_mode: str | None
    regions_visible: tuple[int, ...]
    caption: str | None
    provenance_verdict: str
    model_version: str | None
    checkpoint_id: str | None
    segmentation_sha256: str | None
    png: bytes


@dataclass
class ProvenanceItem:
    result_id: str
    case_id: str
    verdict: str
    model_version: str | None
    checkpoint_id: str | None
    capture_ids: list[str]


@dataclass
class IngestStudy:
    case_id: str
    view: IngestDeidentificationView


@dataclass
class TumorBoardPacket:
    case_id: str
    subject_id: str | None
    study_date: date | None
    timepoint_label: str | None
    generated_at: datetime
    disclaimer: str
    omissions: list[str]
    captures: list[PacketCapture]
    capture_omission: str | None
    volume_rows: list[VolumeRow]
    region_columns: list[str]
    derived_columns: list[str]
    rano_rows: list[RanoRow]
    rano_missing_case_ids: list[str]
    treatments: list[TreatmentRow]
    pathology: PathologyView
    resection_items: list[ResectionItem]
    resection_recorded: bool
    provenance: list[ProvenanceItem]
    capture_note: str = CAPTURE_NOTE
    registration_note: str = REGISTRATION_NOTE
    calculator_note: str = CALCULATOR_NOTE
    resection_note: str = RESECTION_NOTE
    clinical_context: ClinicalContextSection = field(
        default_factory=empty_clinical_context_section
    )
    ingest_deidentification: IngestDeidentificationView = field(
        default_factory=IngestDeidentificationView
    )
    ingest_studies: list[IngestStudy] = field(default_factory=list)


def parse_stored_measurements(raw: str | None) -> StoredMeasurements | None:
    """Read volumes that were stored with a result.

    A missing key and a JSON null both stay `None`. A stored zero stays zero.
    Nothing here measures a mask.
    """
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None

    composites: dict[str, float | None] = {}
    composite_rows = data.get("composites")
    if isinstance(composite_rows, list):
        for entry in composite_rows:
            if not isinstance(entry, dict):
                continue
            key = entry.get("key")
            if key not in _VOLUME_KEYS or key in composites:
                continue
            composites[key] = _number(entry.get("volume_cm3"))

    regions: dict[str, float | None] = {}
    region_rows = data.get("regions")
    if isinstance(region_rows, list):
        for entry in region_rows:
            if not isinstance(entry, dict):
                continue
            name = entry.get("region")
            if not isinstance(name, str) or not name.strip():
                continue
            # Region names are written by the measurement service, not typed as
            # a patient identifier. They are copied as stored.
            label = name.strip()
            if label not in regions:
                regions[label] = _number(entry.get("volume_cm3"))

    derived: dict[str, float | None] = {}
    derived_raw = data.get("derived")
    if isinstance(derived_raw, dict):
        for key, label in _DERIVED_LABELS:
            if key in derived_raw:
                derived[label] = _number(derived_raw.get(key))

    # A missing object and a JSON null both stay None. A stored zero stays zero.
    # This is not read from WT, TC or ET.
    non_enhancing_cm3: float | None = None
    non_enhancing_raw = data.get("non_enhancing")
    if isinstance(non_enhancing_raw, dict) and "volume_cm3" in non_enhancing_raw:
        non_enhancing_cm3 = _number(non_enhancing_raw.get("volume_cm3"))

    legacy = False
    if not composites:
        foreground = _number(data.get("foreground_volume_cm3"))
        if (
            foreground is None
            and not regions
            and not derived
            and non_enhancing_cm3 is None
        ):
            return None
        if foreground is not None:
            composites = {"WT": foreground}
            legacy = True

    return StoredMeasurements(
        whole_tumor_cm3=composites.get("WT") if "WT" in composites else None,
        tumor_core_cm3=composites.get("TC") if "TC" in composites else None,
        enhancing_cm3=composites.get("ET") if "ET" in composites else None,
        regions_cm3=regions,
        derived=derived,
        legacy_foreground_only=legacy,
        non_enhancing_cm3=non_enhancing_cm3,
    )


def _number(value: object) -> float | None:
    """A stored number, or None when the cell was null or not a number.

    `bool` is an `int` in Python. A boolean is not a volume, so it is not
    coerced to 0 or 1.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


class TumorBoardService:
    """Build one packet for a case the caller already owns."""

    def __init__(
        self,
        session: Session,
        *,
        owner_id: str | None,
        subjects: SubjectService,
        results: ResultService,
        captures: SliceCaptureStore,
    ) -> None:
        self.session = session
        self.owner_id = owner_id
        self.subjects = subjects
        self.results = results
        self.captures = captures

    def build(
        self,
        case: CaseRecord,
        *,
        capture_ids: list[str] | None,
        generated_at: datetime,
    ) -> TumorBoardPacket:
        allowed = self._allowed_cases(case)
        allowed_ids = {item.case_id for item in allowed}
        omissions = list(STANDING_OMISSIONS)

        label = scrub_free_text(case.timepoint_label, field_name="timepoint label")
        omissions.extend(label.omissions)

        captures, capture_omission = self._captures(
            case, allowed_ids, capture_ids, omissions
        )
        volume_rows, region_columns, derived_columns = self._volumes(case, allowed, omissions)
        rano_rows, missing_rano = self._rano(case, allowed, omissions)
        treatments = self._treatments(case, omissions)
        pathology = self._pathology(case, omissions)
        clinical_context = self._clinical_context(case, omissions)
        resection_items, resection_recorded = self._resection(case, omissions)
        provenance = self._provenance(volume_rows, captures)

        entered_by, entered_on, criteria_version = _cover_attribution(rano_rows)
        packet = TumorBoardPacket(
            case_id=case.case_id,
            subject_id=case.subject_id,
            study_date=case.study_date,
            timepoint_label=label.text,
            generated_at=generated_at,
            disclaimer=cover_disclaimer(
                entered_by=entered_by,
                entered_on=entered_on,
                criteria_version=criteria_version,
            ),
            omissions=_unique(omissions),
            captures=captures,
            capture_omission=capture_omission,
            volume_rows=volume_rows,
            region_columns=region_columns,
            derived_columns=derived_columns,
            rano_rows=rano_rows,
            rano_missing_case_ids=missing_rano,
            treatments=treatments,
            pathology=pathology,
            clinical_context=clinical_context,
            resection_items=resection_items,
            resection_recorded=resection_recorded,
            provenance=provenance,
            ingest_deidentification=view_from_stored(case.ingest_deidentification_json),
            ingest_studies=[
                IngestStudy(
                    case_id=item.case_id,
                    view=view_from_stored(item.ingest_deidentification_json),
                )
                for item in allowed
            ],
        )
        return packet

    def preview(self, packet: TumorBoardPacket) -> TumorBoardPreview:
        return TumorBoardPreview(
            case_id=packet.case_id,
            subject_id=packet.subject_id,
            deidentification=DeidentificationPreview(
                profile_id=PROFILE_ID,
                version=PROFILE_VERSION,
                enabled=True,
                can_disable=False,
                statement=profile_statement(),
                omissions=list(packet.omissions),
                residual_limitations=list(RESIDUAL_LIMITATIONS),
            ),
            ingest_deidentification=packet.ingest_deidentification,
            sections=_sections(packet),
            captures=[
                CapturePreview(
                    capture_id=item.capture_id,
                    result_id=item.result_id,
                    case_id=item.case_id,
                    modality=item.modality,
                    plane=item.plane,
                    slice_index=item.slice_index,
                    provenance_verdict=item.provenance_verdict,
                    model_version=item.model_version,
                    checkpoint_id=item.checkpoint_id,
                )
                for item in packet.captures
            ],
            disclaimer=packet.disclaimer,
            capture_omission=packet.capture_omission,
        )

    def _allowed_cases(self, case: CaseRecord) -> list[CaseRecord]:
        """This case, plus the other studies of its subject when it has one.

        The subject lookup is owner-scoped. A case on another account's subject
        is a 404 from that lookup, same as opening the subject.
        """
        if case.subject_id is None:
            return [case]
        subject = self.subjects.get_subject(case.subject_id)
        owned = [
            item
            for item in subject.cases
            if self.owner_id is None or item.user_id == self.owner_id
        ]
        if not any(item.case_id == case.case_id for item in owned):
            owned.append(case)
        return sorted(
            owned,
            key=lambda item: (
                item.study_date is None,
                item.study_date or date.max,
                item.created_at,
            ),
        )

    def _captures(
        self,
        case: CaseRecord,
        allowed_ids: set[str],
        capture_ids: list[str] | None,
        omissions: list[str],
    ) -> tuple[list[PacketCapture], str | None]:
        records = [
            record
            for record in self.session.query(SliceCaptureRecord)
            .filter(SliceCaptureRecord.case_id.in_(allowed_ids))
            .all()
            if self.owner_id is None or record.user_id == self.owner_id
        ]
        by_id = {record.capture_id: record for record in records}
        omission: str | None = None
        if capture_ids is None:
            chosen = sorted(records, key=lambda record: record.sequence, reverse=True)
            if len(chosen) > MAX_PACKET_CAPTURES:
                left_out = len(chosen) - MAX_PACKET_CAPTURES
                chosen = chosen[:MAX_PACKET_CAPTURES]
                omission = (
                    f"{MAX_PACKET_CAPTURES} of {MAX_PACKET_CAPTURES + left_out} stored "
                    f"captures are included. {left_out} older captures were left out so "
                    "the packet stays bounded. They were not replaced with generated images."
                )
            chosen = sorted(chosen, key=lambda record: record.sequence)
        else:
            chosen = []
            for capture_id in capture_ids:
                record = by_id.get(capture_id)
                if record is None:
                    # A capture from another case, another subject, or another
                    # account is the same answer as a capture that does not exist.
                    raise AppError(
                        ErrorCode.CAPTURE_NOT_FOUND,
                        "No capture exists for the given identifier.",
                        status_code=404,
                        case_id=case.case_id,
                    )
                chosen.append(record)

        provenance_by_result: dict[str, object] = {}
        attached: list[PacketCapture] = []
        for record in chosen:
            if record.case_id not in allowed_ids:
                raise AppError(
                    ErrorCode.CAPTURE_NOT_FOUND,
                    "No capture exists for the given identifier.",
                    status_code=404,
                    case_id=case.case_id,
                )
            result = self.session.get(ResultRecord, record.result_id)
            if result is None or result.case_id not in allowed_ids:
                raise AppError(
                    ErrorCode.CAPTURE_NOT_FOUND,
                    "No capture exists for the given identifier.",
                    status_code=404,
                    case_id=case.case_id,
                )
            # Owner- and result-scoped read. Also checks the stored hash.
            stored = self.captures.get(result, record.capture_id)
            provenance = provenance_by_result.get(result.result_id)
            if provenance is None:
                provenance = self._provenance_for(result)
                provenance_by_result[result.result_id] = provenance
            self._assert_capture_current(stored, provenance, case_id=case.case_id)
            png = self.captures.file_for(stored).read_bytes()
            if len(png) > MAX_CAPTURE_BYTES:
                raise AppError(
                    ErrorCode.CAPTURE_TOO_LARGE,
                    f"A capture may not exceed {MAX_CAPTURE_BYTES // (1024 * 1024)} MB.",
                    status_code=413,
                    case_id=case.case_id,
                )
            read_png_facts(png)
            view = self.captures.to_response(stored)
            caption = scrub_free_text(view.caption, field_name="capture caption")
            omissions.extend(caption.omissions)
            attached.append(
                PacketCapture(
                    capture_id=view.capture_id,
                    result_id=view.result_id,
                    case_id=view.case_id,
                    modality=view.modality,
                    plane=view.plane,
                    slice_index=view.slice_index,
                    window_p_low=view.window_p_low,
                    window_p_high=view.window_p_high,
                    brightness=view.brightness,
                    contrast=view.contrast,
                    overlay_visible=view.overlay_visible,
                    overlay_opacity=view.overlay_opacity,
                    view_mode=view.view_mode,
                    regions_visible=tuple(view.regions_visible),
                    caption=caption.text,
                    provenance_verdict=view.provenance_verdict,
                    model_version=view.model_version,
                    checkpoint_id=view.checkpoint_id,
                    segmentation_sha256=view.segmentation_sha256,
                    png=png,
                )
            )
        return attached, omission

    def _provenance_for(self, result: ResultRecord):
        response = self.results.to_response(result)
        if response.provenance is None:
            raise AppError(
                ErrorCode.REPORT_PROVENANCE_UNAVAILABLE,
                "A result included in this packet has no provenance record, so "
                "the packet is not assembled with a verdict filled in.",
                status_code=409,
                case_id=result.case_id,
            )
        return response.provenance

    def _assert_capture_current(self, record: SliceCaptureRecord, provenance, *, case_id: str) -> None:
        if (
            record.provenance_verdict != provenance.status
            or (record.model_version or None) != (provenance.model_version or None)
            or (record.checkpoint_id or None) != (provenance.checkpoint_id or None)
        ):
            raise AppError(
                ErrorCode.CAPTURE_VIEW_STALE,
                "A capture in this packet was taken under a provenance verdict or "
                "model identity that is not its result's. Reload the result and "
                "capture the view again. The packet is not stamped with a verdict "
                "the images were not taken under.",
                status_code=409,
                case_id=case_id,
            )
        if not record.modality or not record.plane:
            raise AppError(
                ErrorCode.INVALID_CAPTURE,
                "This capture is missing its view reference, so it cannot be placed in a packet.",
                status_code=422,
                case_id=case_id,
            )

    def _volumes(
        self,
        case: CaseRecord,
        allowed: list[CaseRecord],
        omissions: list[str],
    ) -> tuple[list[VolumeRow], list[str], list[str]]:
        rows: list[VolumeRow] = []
        for item in allowed:
            label = scrub_free_text(item.timepoint_label, field_name="timepoint label")
            omissions.extend(label.omissions)
            _job, result = self.subjects._latest_completed(item)
            measurements = None
            reason = None
            result_id = None
            if result is None:
                reason = "No completed analysis is stored for this timepoint."
            else:
                result_id = result.result_id
                if not result.measurements_json:
                    reason = "This result has no stored measurements."
                else:
                    measurements = parse_stored_measurements(result.measurements_json)
                    if measurements is None:
                        reason = (
                            "Stored measurements could not be read. They were not replaced."
                        )
            rows.append(
                VolumeRow(
                    case_id=item.case_id,
                    study_date=item.study_date,
                    timepoint_label=label.text,
                    ordering_basis="study_date" if item.study_date else "upload_time",
                    result_id=result_id,
                    measurements=measurements,
                    unavailable_reason=reason,
                )
            )
        region_columns: list[str] = []
        derived_columns: list[str] = []
        for row in rows:
            if row.measurements is None:
                continue
            for name in row.measurements.regions_cm3:
                if name not in region_columns:
                    region_columns.append(name)
            for name in row.measurements.derived:
                if name not in derived_columns:
                    derived_columns.append(name)
        # The anchor case is always one of `allowed`. An empty list would mean
        # the case itself was dropped, which this method does not do.
        if not rows:
            logger.warning("tumor_board_no_cases", extra={"case_id": case.case_id})
        return rows, region_columns, derived_columns

    def _rano(
        self,
        case: CaseRecord,
        allowed: list[CaseRecord],
        omissions: list[str],
    ) -> tuple[list[RanoRow], list[str]]:
        calculated: dict[str, rano.TimepointAssessment] = {}
        calculated_2: dict[str, rano.TimepointAssessment] = {}
        calculated_lgg: dict[str, rano.TimepointAssessment] = {}
        if case.subject_id is not None:
            series = self.subjects.rano_series(case.subject_id)
            # Top-level assessments are the RANO 2010 set. They are not recomputed
            # under RANO 2.0 or RANO-LGG.
            calculated = {
                item.case_id: _assessment_from_response(item) for item in series.assessments
            }
            rano2 = next(
                (
                    item
                    for item in series.criteria_sets
                    if item.criteria_version == rano.CRITERIA_VERSION_RANO_2_0
                ),
                None,
            )
            if rano2 is not None:
                calculated_2 = {
                    item.case_id: _assessment_from_response(item) for item in rano2.assessments
                }
            lgg = next(
                (
                    item
                    for item in series.criteria_sets
                    if item.criteria_version == rano_lgg.CRITERIA_VERSION_RANO_LGG
                ),
                None,
            )
            if lgg is not None:
                calculated_lgg = {
                    item.case_id: _assessment_from_response(item) for item in lgg.assessments
                }
            missing = [
                case_id
                for case_id in series.missing_assessment_case_ids
                if case_id not in calculated_2 and case_id not in calculated_lgg
            ]
        else:
            missing = []
            record = case.rano_assessment
            if record is not None and case.study_date is not None:
                assessed = rano.assess_series(
                    [_timepoint_input(case, record)],
                    radiotherapy_end_dates=(),
                )
                if assessed:
                    calculated[case.case_id] = assessed[0]
            record_2 = case.rano_2_assessment
            if record_2 is not None and case.study_date is not None:
                assessed_2 = rano.assess_series_rano_2(
                    [_timepoint_input(case, record_2)],
                    radiotherapy_end_dates=(),
                )
                if assessed_2:
                    calculated_2[case.case_id] = assessed_2[0]
            record_lgg = case.rano_lgg_assessment
            if record_lgg is not None and case.study_date is not None:
                assessed_lgg = rano_lgg.assess_series_rano_lgg(
                    [_lgg_timepoint_input(case, record_lgg)]
                )
                if assessed_lgg:
                    calculated_lgg[case.case_id] = assessed_lgg[0]
            if record is None and record_2 is None and record_lgg is None:
                missing = [case.case_id]

        rows: list[RanoRow] = []
        seen_missing = set(missing)
        for item in allowed:
            legacy = item.rano_assessment
            current = item.rano_2_assessment
            low_grade = item.rano_lgg_assessment
            if legacy is None and current is None and low_grade is None:
                if item.case_id not in seen_missing:
                    seen_missing.add(item.case_id)
                continue
            label = scrub_free_text(item.timepoint_label, field_name="timepoint label")
            omissions.extend(label.omissions)
            if legacy is not None:
                rows.append(
                    _rano_packet_row(item, legacy, label.text, calculated.get(item.case_id))
                )
            if current is not None:
                rows.append(
                    _rano_packet_row(item, current, label.text, calculated_2.get(item.case_id))
                )
            if low_grade is not None:
                rows.append(
                    _rano_packet_row(
                        item, low_grade, label.text, calculated_lgg.get(item.case_id)
                    )
                )
        return rows, sorted(seen_missing)

    def _treatments(self, case: CaseRecord, omissions: list[str]) -> list[TreatmentRow]:
        if case.subject_id is None:
            return []
        listing = self.subjects.treatment_events(case.subject_id)
        rows: list[TreatmentRow] = []
        for event in listing.events:
            label = scrub_free_text(event.label, field_name="treatment label")
            omissions.extend(label.omissions)
            record = self.subjects.get_treatment_event(event.event_id)
            rows.append(
                TreatmentRow(
                    event_id=event.event_id,
                    event_type=event.event_type,
                    start_date=event.start_date,
                    end_date=event.end_date,
                    label=label.text,
                    entered_by=reader_token(record.user_id),
                )
            )
        return rows

    def _pathology(self, case: CaseRecord, omissions: list[str]) -> PathologyView:
        if case.subject_id is None:
            return PathologyView(
                present=False,
                lines=[],
                entered_by="not recorded",
                entered_on=None,
                note=(
                    "No pathology or molecular record is available. This case is "
                    "not linked to a subject, and those records are kept on the subject."
                ),
            )
        subject = self.subjects.get_subject(case.subject_id)
        record = subject.pathology
        if record is None:
            return PathologyView(
                present=False,
                lines=[],
                entered_by="not recorded",
                entered_on=None,
                note="No pathology or molecular record has been entered.",
            )
        diagnosis = scrub_free_text(record.diagnosis, field_name="pathology diagnosis")
        omissions.extend(diagnosis.omissions)
        return PathologyView(
            present=True,
            lines=_pathology_lines(record, diagnosis.text),
            entered_by=reader_token(record.user_id),
            entered_on=record.updated_at.date() if record.updated_at is not None else None,
            note=(
                "These values were entered by a person. unknown and not_tested are "
                "recorded statuses. They are not negative results, and they were "
                "not inferred. No model prediction is written into this section."
            ),
        )

    def _clinical_context(self, case: CaseRecord, omissions: list[str]) -> ClinicalContextSection:
        """Copy the saved context. Does not score it and does not run a model."""
        if case.subject_id is None:
            return ClinicalContextSection(
                present=False,
                lines=[],
                entered_by="not recorded",
                entered_on=None,
                note=(
                    "No demographic or clinical context is available. This case is "
                    "not linked to a subject, and that record is kept on the subject."
                ),
                disclaimer=CLINICAL_CONTEXT_DISCLAIMER,
            )
        subject = self.subjects.get_subject(case.subject_id)
        record = subject.clinical_context
        if record is None:
            return empty_clinical_context_section()
        symptoms = scrub_free_text(
            record.presenting_symptoms, field_name="presenting symptoms"
        )
        omissions.extend(symptoms.omissions)
        return ClinicalContextSection(
            present=True,
            lines=_clinical_context_lines(record, symptoms.text),
            entered_by=reader_token(record.user_id),
            entered_on=record.updated_at.date() if record.updated_at is not None else None,
            note=(
                "These values were entered by a user and are shown as entered. "
                "A blank field was not recorded, and it was not filled in. "
                "No model output was changed while this packet was assembled."
            ),
            disclaimer=CLINICAL_CONTEXT_DISCLAIMER,
        )

    def _resection(
        self, case: CaseRecord, omissions: list[str]
    ) -> tuple[list[ResectionItem], bool]:
        if case.subject_id is None:
            return [], False
        body = self.subjects.resection(case.subject_id)
        if body.surgery_count == 0:
            return [], False
        items: list[ResectionItem] = []
        for assessment in body.assessments:
            label = scrub_free_text(assessment.surgery_label, field_name="surgery label")
            omissions.extend(label.omissions)
            items.append(
                ResectionItem(
                    surgery_event_id=assessment.surgery_event_id,
                    surgery_date=assessment.surgery_date,
                    surgery_label=label.text,
                    pre_op_case_id=assessment.pre_op_case_id,
                    pre_op_date=assessment.pre_op_date,
                    post_op_case_id=assessment.post_op_case_id,
                    post_op_date=assessment.post_op_date,
                    days_before_surgery=assessment.days_before_surgery,
                    days_after_surgery=assessment.days_after_surgery,
                    timing=assessment.timing,
                    regions=[
                        ResectionRegionView(
                            key=region.key,
                            pre_op_cm3=region.pre_op_cm3,
                            residual_cm3=region.residual_cm3,
                            removed_cm3=region.removed_cm3,
                            percent_removed=region.percent_removed,
                        )
                        for region in assessment.regions
                    ],
                    reasons=list(assessment.reasons),
                )
            )
        return items, True

    def _provenance(
        self,
        rows: list[VolumeRow],
        captures: list[PacketCapture],
    ) -> list[ProvenanceItem]:
        by_result: dict[str, ProvenanceItem] = {}
        for row in rows:
            if row.result_id is None or row.result_id in by_result:
                continue
            result = self.session.get(ResultRecord, row.result_id)
            if result is None:
                continue
            try:
                provenance = self._provenance_for(result)
            except AppError:
                by_result[row.result_id] = ProvenanceItem(
                    result_id=row.result_id,
                    case_id=row.case_id,
                    verdict="not recorded",
                    model_version=None,
                    checkpoint_id=None,
                    capture_ids=[],
                )
                continue
            by_result[row.result_id] = ProvenanceItem(
                result_id=row.result_id,
                case_id=row.case_id,
                verdict=provenance.status,
                model_version=provenance.model_version,
                checkpoint_id=provenance.checkpoint_id,
                capture_ids=[],
            )
        for capture in captures:
            item = by_result.get(capture.result_id)
            if item is None:
                item = ProvenanceItem(
                    result_id=capture.result_id,
                    case_id=capture.case_id,
                    verdict=capture.provenance_verdict,
                    model_version=capture.model_version,
                    checkpoint_id=capture.checkpoint_id,
                    capture_ids=[],
                )
                by_result[capture.result_id] = item
            if capture.capture_id not in item.capture_ids:
                item.capture_ids.append(capture.capture_id)
        return list(by_result.values())


def _lgg_timepoint_input(
    case: CaseRecord, record: RanoLggAssessmentRecord
) -> rano_lgg.RanoLggTimepointInput:
    return rano_lgg.RanoLggTimepointInput(
        case_id=case.case_id,
        study_date=case.study_date,  # type: ignore[arg-type]
        criteria_version=record.criteria_version,
        t2_flair_spd_mm2=record.t2_flair_spd_mm2,
        measurement_source=record.measurement_source,
        measurable_disease=record.measurable_disease,
        new_lesion=record.new_lesion,
        new_or_increased_enhancement=record.new_or_increased_enhancement,
        unequivocal_nonmeasurable_progression=record.unequivocal_nonmeasurable_progression,
        residual_enhancement=record.residual_enhancement,
        steroid_dose_mg=record.steroid_dose_mg,
        clinical_status=record.clinical_status,
        timepoint_label=case.timepoint_label,
    )


def _timepoint_input(
    case: CaseRecord, record: RanoAssessmentRecord | Rano2AssessmentRecord
) -> rano.TimepointInput:
    return rano.TimepointInput(
        case_id=case.case_id,
        study_date=case.study_date,  # type: ignore[arg-type]
        spd_mm2=record.spd_mm2,
        measurable_disease=record.measurable_disease,
        new_lesion=record.new_lesion,
        non_enhancing_progression=record.non_enhancing_progression,
        steroid_dose_mg=record.steroid_dose_mg,
        clinical_status=record.clinical_status,
        measurement_source=record.measurement_source,
        timepoint_label=case.timepoint_label,
        clinical_setting=getattr(record, "clinical_setting", None),
        antiangiogenic_assessment=getattr(record, "antiangiogenic_assessment", False),
    )


def _assessment_from_response(item) -> rano.TimepointAssessment:
    """The series response is the calculator's output. Copy it; do not recompute."""
    return rano.TimepointAssessment(
        case_id=item.case_id,
        study_date=item.study_date,
        timepoint_label=item.timepoint_label,
        category=item.category,
        provisional_category=item.provisional_category,
        confirmation_required=item.confirmation_required,
        confirmed=item.confirmed,
        pseudoprogression=item.pseudoprogression,
        is_baseline=item.is_baseline,
        spd_mm2=item.spd_mm2,
        baseline_spd_mm2=item.baseline_spd_mm2,
        nadir_spd_mm2=item.nadir_spd_mm2,
        nadir_date=item.nadir_date,
        percent_change_from_baseline=item.percent_change_from_baseline,
        percent_change_from_nadir=item.percent_change_from_nadir,
        days_since_baseline=item.days_since_baseline,
        within_post_radiotherapy_window=item.within_post_radiotherapy_window,
        post_radiotherapy_window_from=item.post_radiotherapy_window_from,
        measurement_source=item.measurement_source,
        reasons=list(item.reasons),
        criteria_version=item.criteria_version,
        measurement_basis=item.measurement_basis,
    )


def _rano_packet_row(
    case: CaseRecord,
    record: RanoAssessmentRecord | Rano2AssessmentRecord | RanoLggAssessmentRecord,
    label: str | None,
    assessment: rano.TimepointAssessment | None,
) -> RanoRow:
    if assessment is None:
        note = (
            "Not calculated. This study has no acquisition date, so it has "
            "no verifiable place in a response series. The entered criteria "
            "are shown and were not turned into a category."
            if case.study_date is None
            else (
                "Not calculated. The entered criteria are shown. No category "
                "was produced for this study."
            )
        )
    else:
        note = (
            "Calculated from the entered criteria under "
            f"{assessment.criteria_version}. This is threshold arithmetic, "
            "not a model prediction."
        )
    return _rano_row(case, record, label, assessment, note)


def _rano_row(
    case: CaseRecord,
    record: RanoAssessmentRecord | Rano2AssessmentRecord | RanoLggAssessmentRecord,
    label: str | None,
    assessment: rano.TimepointAssessment | None,
    note: str,
) -> RanoRow:
    entered_on = record.updated_at.date() if record.updated_at is not None else None
    if isinstance(record, RanoLggAssessmentRecord):
        spd_mm2 = None
        non_enhancing = False
        t2_flair = record.t2_flair_spd_mm2
        increased = record.new_or_increased_enhancement
        nonmeasurable = record.unequivocal_nonmeasurable_progression
        residual = record.residual_enhancement
        setting = None
        antiangiogenic = False
    else:
        spd_mm2 = record.spd_mm2
        non_enhancing = record.non_enhancing_progression
        t2_flair = None
        increased = None
        nonmeasurable = None
        residual = None
        setting = getattr(record, "clinical_setting", None)
        antiangiogenic = bool(getattr(record, "antiangiogenic_assessment", False))
    return RanoRow(
        case_id=case.case_id,
        study_date=case.study_date,
        timepoint_label=label,
        spd_mm2=spd_mm2,
        measurement_source=record.measurement_source,
        measurable_disease=record.measurable_disease,
        new_lesion=record.new_lesion,
        non_enhancing_progression=non_enhancing,
        steroid_dose_mg=record.steroid_dose_mg,
        clinical_status=record.clinical_status,
        entered_by=reader_token(record.user_id),
        entered_on=entered_on,
        category=None if assessment is None else assessment.category,
        provisional_category=None if assessment is None else assessment.provisional_category,
        criteria_version=(
            record.criteria_version if assessment is None else assessment.criteria_version
        ),
        reasons=[] if assessment is None else list(assessment.reasons),
        pseudoprogression=False if assessment is None else assessment.pseudoprogression,
        confirmation_required=False if assessment is None else assessment.confirmation_required,
        category_note=note,
        clinical_setting=setting,
        antiangiogenic_assessment=antiangiogenic,
        t2_flair_spd_mm2=t2_flair,
        new_or_increased_enhancement=increased,
        unequivocal_nonmeasurable_progression=nonmeasurable,
        residual_enhancement=residual,
    )


def _clinical_context_lines(
    record: ClinicalContextRecord, symptoms: str | None
) -> list[tuple[str, str]]:
    """Five entered fields. Null stays 'not recorded'; zero stays zero."""
    return [
        ("Source", "Entered by a user. Not a model finding."),
        ("Age (years)", display_optional_number(record.age_years)),
        ("Sex", display_sex(record.sex)),
        ("KPS (0-100, steps of 10)", display_optional_number(record.kps)),
        ("Presenting symptoms", display_symptoms(symptoms)),
        (
            "Baseline steroid dose (mg/day, dexamethasone-equivalent)",
            display_optional_number(record.baseline_steroid_dose_mg),
        ),
    ]


def _pathology_lines(record: PathologyRecord, diagnosis: str | None) -> list[tuple[str, str]]:
    def marker(value: str) -> str:
        return value

    def optional_number(value: float | None) -> str:
        if value is None:
            return "not recorded"
        return format_measurement(value)

    return [
        ("Diagnosis line", diagnosis or "not recorded"),
        ("Tumour family", marker(record.tumour_family)),
        ("WHO grade", "not recorded" if record.who_grade is None else str(record.who_grade)),
        ("IDH status", marker(record.idh_status)),
        ("1p/19q codeletion", marker(record.codeletion_1p19q)),
        ("MGMT promoter", marker(record.mgmt_promoter)),
        ("ATRX", marker(record.atrx_status)),
        ("TERT promoter", marker(record.tert_promoter)),
        ("EGFR amplification", marker(record.egfr_amplification)),
        ("CDKN2A/B deletion", marker(record.cdkn2a_b_deletion)),
        ("H3 K27M", marker(record.h3k27m)),
        ("Ki-67 percent", optional_number(record.ki67_percent)),
        ("Report date", "not recorded" if record.report_date is None else record.report_date.isoformat()),
    ]


def _cover_attribution(rows: list[RanoRow]) -> tuple[str, str, str]:
    if not rows:
        return (
            "no reader (none recorded)",
            "not recorded",
            "not applied (no criteria were entered)",
        )
    readers = list(dict.fromkeys(row.entered_by for row in rows))
    dates = list(
        dict.fromkeys(
            "not recorded" if row.entered_on is None else row.entered_on.isoformat() for row in rows
        )
    )
    versions = list(
        dict.fromkeys(row.criteria_version for row in rows if row.criteria_version)
    )
    entered_by = readers[0] if len(readers) == 1 else "multiple readers (see section 4)"
    entered_on = dates[0] if len(dates) == 1 else "multiple dates (see section 4)"
    if not versions:
        version = "not applied (no category was calculated)"
    elif len(versions) == 1:
        version = versions[0]
    else:
        version = "multiple criteria versions (see section 4)"
    return entered_by, entered_on, version


def _sections(packet: TumorBoardPacket) -> list[SectionPreview]:
    imaging = (
        SectionPreview(
            id="imaging",
            title="MRI imaging overview",
            status="included",
            detail=f"{len(packet.captures)} stored capture(s). A capture is not a substitute for the volume.",
        )
        if packet.captures
        else SectionPreview(
            id="imaging",
            title="MRI imaging overview",
            status="unavailable",
            detail="No captured MRI slices are stored for this case. None will be generated.",
        )
    )
    measured = [
        row
        for row in packet.volume_rows
        if row.measurements is not None
    ]
    if measured and len(measured) == len(packet.volume_rows):
        volume_status = "included"
        volume_detail = f"{len(packet.volume_rows)} timepoint(s) with stored measurements."
    elif measured:
        volume_status = "partial"
        volume_detail = (
            f"{len(measured)} of {len(packet.volume_rows)} timepoints have stored "
            "measurements. The others are marked unavailable, not zero."
        )
    else:
        volume_status = "unavailable"
        volume_detail = "No stored tumor volumes are available. None will be invented."

    if packet.rano_rows and any(row.category is not None for row in packet.rano_rows):
        rano_status = "included"
        rano_detail = (
            f"{len(packet.rano_rows)} entered assessment(s). "
            "The category is calculated from those criteria. It is not a model prediction."
        )
    elif packet.rano_rows:
        rano_status = "partial"
        rano_detail = (
            "Criteria have been entered, but no response category was calculated. "
            "The entered values are included as entered."
        )
    else:
        rano_status = "unavailable"
        rano_detail = "No RANO criteria have been entered. No category will be generated."

    if packet.treatments:
        treatment_status = "included"
        treatment_detail = f"{len(packet.treatments)} treatment event(s), in start-date order."
    else:
        treatment_status = "unavailable"
        treatment_detail = "No treatment chronology has been recorded."

    if packet.pathology.present:
        pathology_status = "included"
        pathology_detail = "A pathology and molecular record has been entered. Values are shown as entered."
    else:
        pathology_status = "unavailable"
        pathology_detail = packet.pathology.note

    if packet.clinical_context.present:
        context_status = "included"
        context_detail = (
            "A demographic and clinical context record has been entered. "
            + packet.clinical_context.disclaimer
        )
    else:
        context_status = "unavailable"
        context_detail = (
            packet.clinical_context.note + " " + packet.clinical_context.disclaimer
        )

    if packet.resection_recorded and packet.resection_items:
        resection_status = "included"
        resection_detail = (
            f"{len(packet.resection_items)} surgery assessment(s) from stored volumes. "
            "No gross-total or subtotal category is assigned."
        )
    else:
        resection_status = "unavailable"
        resection_detail = "Extent of resection has not been recorded."

    return [
        SectionPreview(
            id="cover",
            title="Cover and case identification",
            status="included",
            detail=f"De-identification profile {PROFILE_LABEL}. Research prototype.",
        ),
        imaging,
        SectionPreview(
            id="volumes",
            title="Longitudinal tumor volume table",
            status=volume_status,  # type: ignore[arg-type]
            detail=volume_detail,
        ),
        SectionPreview(
            id="rano",
            title="RANO response assessment",
            status=rano_status,  # type: ignore[arg-type]
            detail=rano_detail,
        ),
        SectionPreview(
            id="treatment",
            title="Treatment chronology",
            status=treatment_status,  # type: ignore[arg-type]
            detail=treatment_detail,
        ),
        SectionPreview(
            id="pathology",
            title="Pathology and molecular information",
            status=pathology_status,  # type: ignore[arg-type]
            detail=pathology_detail,
        ),
        SectionPreview(
            id="clinical_context",
            title="Demographic and clinical context",
            status=context_status,  # type: ignore[arg-type]
            detail=context_detail,
        ),
        SectionPreview(
            id="resection",
            title="Extent of resection",
            status=resection_status,  # type: ignore[arg-type]
            detail=resection_detail,
        ),
        SectionPreview(
            id="provenance",
            title="Provenance and data limitations",
            status="included",
            detail=(
                f"{len(packet.provenance)} result(s) referenced. "
                f"Profile {PROFILE_LABEL}."
            ),
        ),
    ]


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def format_measurement(value: float | None) -> str:
    """Print a stored number without turning an absent value into zero."""
    if value is None:
        return UNAVAILABLE
    if value == 0:
        return "0"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def format_date(value: date | None) -> str:
    if value is None:
        return "not recorded"
    return value.isoformat()
