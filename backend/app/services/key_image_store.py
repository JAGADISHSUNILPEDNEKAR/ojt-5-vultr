"""Storing and reading key images.

Each one is a reference to a view. Nothing is rendered or copied here, so a key
image cannot drift from the study it points at.
"""

from __future__ import annotations

import logging
from uuid import uuid4

from sqlalchemy.orm import Session

from app.core.constants import ErrorCode
from app.core.errors import AppError
from app.db.models import CaseRecord, KeyImageRecord
from app.schemas.key_images import KeyImageInput, KeyImageListResponse, KeyImageResponse

logger = logging.getLogger(__name__)

STORAGE_NOTE = (
    "A key image is a reference to a view — sequence, plane, slice and the "
    "display window — and is re-rendered from the study's own volume. No picture "
    "is stored, so a key image cannot disagree with the imaging it points at, and "
    "the display window it records changes presentation only and never voxel data. "
    "The window is a percentile range of that volume, not a calibrated tissue "
    "window: MRI carries no absolute intensity units, so it is meaningful for "
    "this study and for no other."
)


class KeyImageStore:
    """Key images for one account's cases."""

    def __init__(self, session: Session, *, owner_id: str | None = None) -> None:
        self.session = session
        self.owner_id = owner_id

    def add(self, case: CaseRecord, payload: KeyImageInput) -> KeyImageRecord:
        record = KeyImageRecord(
            key_image_id=str(uuid4()),
            case_id=case.case_id,
            user_id=self.owner_id,
            **payload.model_dump(),
        )
        self.session.add(record)
        self.session.flush()
        logger.info("key_image_added", extra={"case_id": case.case_id})
        return record

    def get(self, key_image_id: str) -> KeyImageRecord:
        record = (
            self.session.query(KeyImageRecord)
            .filter(KeyImageRecord.key_image_id == key_image_id)
            .one_or_none()
        )
        # Another account's key image is indistinguishable from a missing one.
        if record is None or (self.owner_id is not None and record.user_id != self.owner_id):
            raise AppError(
                ErrorCode.KEY_IMAGE_NOT_FOUND,
                "No key image exists for the given identifier.",
                status_code=404,
            )
        return record

    def delete(self, key_image_id: str) -> str:
        record = self.get(key_image_id)
        case_id = record.case_id
        self.session.delete(record)
        self.session.flush()
        logger.info("key_image_deleted", extra={"case_id": case_id})
        return case_id

    def list_for_case(self, case: CaseRecord) -> KeyImageListResponse:
        # By sequence, not timestamp: timestamps tie within a second.
        records = sorted(
            (
                record
                for record in case.key_images
                if self.owner_id is None or record.user_id == self.owner_id
            ),
            key=lambda record: record.sequence,
            reverse=True,
        )
        return KeyImageListResponse(
            key_images=[self.to_response(record) for record in records],
            total=len(records),
            storage_note=STORAGE_NOTE,
        )

    def to_response(self, record: KeyImageRecord) -> KeyImageResponse:
        return KeyImageResponse(
            key_image_id=record.key_image_id,
            case_id=record.case_id,
            created_at=record.created_at,
            modality=record.modality,
            plane=record.plane,
            slice_index=record.slice_index,
            brightness=record.brightness,
            contrast=record.contrast,
            window_p_low=record.window_p_low,
            window_p_high=record.window_p_high,
            overlay_visible=record.overlay_visible,
            caption=record.caption,
        )
