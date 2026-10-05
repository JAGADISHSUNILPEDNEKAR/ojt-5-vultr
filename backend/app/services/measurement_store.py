"""Storing and reading a reader's own measurements.

These are attributable claims, not derived numbers: each one records who made it
and when, and is recorded in the activity history like any other write.
"""

from __future__ import annotations

import logging
from uuid import uuid4

from sqlalchemy.orm import Session

from app.core.constants import ErrorCode
from app.core.errors import AppError
from app.db.models import CaseRecord, ReaderMeasurementRecord
from app.schemas.measurements import (
    ReaderMeasurementInput,
    ReaderMeasurementListResponse,
    ReaderMeasurementResponse,
)

logger = logging.getLogger(__name__)

INTENSITY_UNITS_NOTE = (
    "Distances are in millimetres and are in-plane only — within the displayed "
    "slice, not through the slab. Intensity statistics are in arbitrary units: "
    "MRI signal carries no standard scale, unlike CT Hounsfield numbers, so a "
    "mean is not comparable between studies, scanners or sequences, and the "
    "sequence each one was measured on is recorded with it."
)


class MeasurementStore:
    """Reader measurements for one account's cases."""

    def __init__(self, session: Session, *, owner_id: str | None = None) -> None:
        self.session = session
        self.owner_id = owner_id

    def add(self, case: CaseRecord, payload: ReaderMeasurementInput) -> ReaderMeasurementRecord:
        """Store one measurement. The caller owns the case lookup."""
        record = ReaderMeasurementRecord(
            measurement_id=str(uuid4()),
            case_id=case.case_id,
            user_id=self.owner_id,
            **payload.model_dump(),
        )
        self.session.add(record)
        self.session.flush()
        logger.info(
            "reader_measurement_added",
            extra={"case_id": case.case_id, "measurement_tool": payload.tool},
        )
        return record

    def get(self, measurement_id: str) -> ReaderMeasurementRecord:
        # Looked up by the public id, which is no longer the primary key.
        record = (
            self.session.query(ReaderMeasurementRecord)
            .filter(ReaderMeasurementRecord.measurement_id == measurement_id)
            .one_or_none()
        )
        # Another account's measurement is indistinguishable from a missing one.
        if record is None or (self.owner_id is not None and record.user_id != self.owner_id):
            raise AppError(
                ErrorCode.MEASUREMENT_NOT_FOUND,
                "No measurement exists for the given identifier.",
                status_code=404,
            )
        return record

    def delete(self, measurement_id: str) -> str:
        """Remove a measurement. Returns the case it belonged to."""
        record = self.get(measurement_id)
        case_id = record.case_id
        self.session.delete(record)
        self.session.flush()
        logger.info("reader_measurement_deleted", extra={"case_id": case_id})
        return case_id

    def list_for_case(self, case: CaseRecord) -> ReaderMeasurementListResponse:
        # By sequence, not timestamp: timestamps tie within a second.
        records = sorted(
            (
                record
                for record in case.measurements
                if self.owner_id is None or record.user_id == self.owner_id
            ),
            key=lambda record: record.sequence,
            reverse=True,
        )
        return ReaderMeasurementListResponse(
            measurements=[self.to_response(record) for record in records],
            total=len(records),
            intensity_units_note=INTENSITY_UNITS_NOTE,
        )

    def to_response(self, record: ReaderMeasurementRecord) -> ReaderMeasurementResponse:
        return ReaderMeasurementResponse(
            measurement_id=record.measurement_id,
            case_id=record.case_id,
            created_at=record.created_at,
            tool=record.tool,
            plane=record.plane,
            slice_index=record.slice_index,
            modality=record.modality,
            x1=record.x1,
            y1=record.y1,
            x2=record.x2,
            y2=record.y2,
            millimetres=record.millimetres,
            area_mm2=record.area_mm2,
            voxel_count=record.voxel_count,
            mean_intensity=record.mean_intensity,
            sd_intensity=record.sd_intensity,
            min_intensity=record.min_intensity,
            max_intensity=record.max_intensity,
            label=record.label,
        )
