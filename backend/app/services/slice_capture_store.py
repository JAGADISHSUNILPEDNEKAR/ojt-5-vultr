"""Storing and reading captured slice images.

The attachment store beside `key_image_store.py`, and the inverse trade: a key
image stores a view and no pixels, a capture stores pixels **and** the whole
view. Both exist because each answers a question the other cannot — a key image
survives a re-run of the case, and a capture survives leaving the application.

Four rules keep a stored PNG from becoming imaging data with no provenance:

* **The view reference is mandatory.** `schemas/slice_captures.py` refuses a
  submission missing any part of it, and this module writes nothing until that
  validation has passed. A picture that cannot be traced back to the volume and
  the window that produced it is never stored.
* **The bytes must be a PNG this viewer could have rendered.** The magic number
  and the IHDR header are read here, and the width and height recorded are the
  file's own, not the client's claim.
* **Provenance is stamped by the server.** The verdict, model version,
  checkpoint and the SHA-256 of the mask that was drawn come from the result's
  metadata. The client declares the verdict it displayed, and a disagreement is
  refused: the page that rendered the image is stale, and a picture labelled
  with a verdict no longer in force is worse than no picture.
* **Overlay pixels require a displayable segmentation.** A capture claiming an
  overlay on a result whose provenance is invalid is a contradiction — the
  viewer withholds that segmentation — and it is refused rather than stored.
"""

from __future__ import annotations

import hashlib
import json
import logging
import struct
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.constants import ErrorCode
from app.core.errors import AppError
from app.db.models import ResultRecord, SliceCaptureRecord
from app.schemas.results import ProvenanceInfo
from app.schemas.slice_captures import (
    SliceCaptureListResponse,
    SliceCaptureResponse,
    SliceCaptureView,
)
from app.storage.filesystem import CaseStorage

logger = logging.getLogger(__name__)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# A 2D canvas of one MRI slice is tens of kilobytes; this is three orders of
# magnitude of headroom and still refuses an upload that is not a slice image.
MAX_CAPTURE_BYTES = 8 * 1024 * 1024

# Generous for any slice of any volume this application accepts, and a bound on
# what a single capture can cost to serve.
MAX_CAPTURE_PIXELS = 8192

# Which verdicts permit a segmentation on screen at all. Mirrors
# `canDisplaySegmentation` in the client's provenance gate.
_OVERLAY_DISPLAYABLE = frozenset({"verified_real", "synthetic"})


@dataclass(frozen=True)
class PngFacts:
    """What the PNG's own header says about it."""

    width: int
    height: int
    bit_depth: int
    color_type: int
    interlaced: bool


def read_png_facts(data: bytes) -> PngFacts:
    """Parse the PNG signature and IHDR, or refuse the bytes.

    Deliberately stdlib-only. §3.3 of target.md resolves the PDF question by
    making the browser the renderer precisely so the server needs no imaging
    stack, and a dependency added here to read a width would undo that.
    """
    if len(data) < len(PNG_MAGIC) + 25 or not data.startswith(PNG_MAGIC):
        raise AppError(
            ErrorCode.INVALID_CAPTURE,
            "A capture must be a PNG image; these bytes are not one.",
            status_code=422,
        )
    length, chunk_type = struct.unpack(">I4s", data[8:16])
    if chunk_type != b"IHDR" or length != 13:
        raise AppError(
            ErrorCode.INVALID_CAPTURE,
            "The PNG header could not be read, so this file is not a capture "
            "this viewer produced.",
            status_code=422,
        )
    width, height, bit_depth, color_type, _compression, _filter, interlace = struct.unpack(
        ">IIBBBBB", data[16:29]
    )
    if width == 0 or height == 0:
        raise AppError(
            ErrorCode.INVALID_CAPTURE,
            "A capture with no pixels is not an image of a slice.",
            status_code=422,
        )
    if width > MAX_CAPTURE_PIXELS or height > MAX_CAPTURE_PIXELS:
        raise AppError(
            ErrorCode.INVALID_CAPTURE,
            f"A capture may not exceed {MAX_CAPTURE_PIXELS} pixels on a side; "
            f"this one is {width}x{height}.",
            status_code=422,
        )
    if interlace:
        # The canvas never produces one, and an interlaced PNG cannot be
        # embedded in the PDF of item 6 without being decoded and re-encoded —
        # a second renderer, which is the thing §3.3 rules out.
        raise AppError(
            ErrorCode.INVALID_CAPTURE,
            "An interlaced PNG is not what this viewer renders, so this file "
            "did not come from a slice capture.",
            status_code=422,
        )
    return PngFacts(
        width=int(width),
        height=int(height),
        bit_depth=int(bit_depth),
        color_type=int(color_type),
        interlaced=False,
    )


class SliceCaptureStore:
    """Captured slice images for one account's results."""

    def __init__(self, session: Session, *, owner_id: str | None = None) -> None:
        self.session = session
        self.owner_id = owner_id

    # ── Writing ──────────────────────────────────────────────────────────────

    def add(
        self,
        *,
        result: ResultRecord,
        view: SliceCaptureView,
        provenance: ProvenanceInfo,
        png: bytes,
    ) -> SliceCaptureRecord:
        """Validate, write the file, then record it.

        In that order on purpose: every refusal below happens before anything is
        written, so a rejected capture never leaves a file on disk for a later
        listing to find without a row to describe it.
        """
        if len(png) > MAX_CAPTURE_BYTES:
            raise AppError(
                ErrorCode.CAPTURE_TOO_LARGE,
                f"A capture may not exceed {MAX_CAPTURE_BYTES // (1024 * 1024)} MB.",
                status_code=413,
                case_id=result.case_id,
            )
        facts = read_png_facts(png)
        self._assert_view_matches_result(view, provenance, case_id=result.case_id)

        capture_id = str(uuid4())
        storage = self._storage()
        destination = storage.capture_path(result.case_id, result.job_id, f"{capture_id}.png")
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            destination.write_bytes(png)
        except OSError as error:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "The capture could not be stored.",
                status_code=500,
                case_id=result.case_id,
            ) from error

        record = SliceCaptureRecord(
            capture_id=capture_id,
            result_id=result.result_id,
            case_id=result.case_id,
            user_id=self.owner_id,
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
            regions_json=json.dumps(view.regions_visible),
            # Stamped from the result, never from the client.
            provenance_verdict=provenance.status,
            model_version=provenance.model_version,
            checkpoint_id=provenance.checkpoint_id,
            segmentation_sha256=(
                provenance.segmentation_sha256 if view.overlay_visible else None
            ),
            stored_relpath=storage.capture_relpath(
                result.case_id, result.job_id, f"{capture_id}.png"
            ),
            sha256=hashlib.sha256(png).hexdigest(),
            byte_size=len(png),
            width=facts.width,
            height=facts.height,
            caption=view.caption,
        )
        self.session.add(record)
        self.session.flush()
        logger.info(
            "slice_capture_stored",
            extra={
                "result_id": result.result_id,
                "case_id": result.case_id,
                "status": provenance.status,
            },
        )
        return record

    def _assert_view_matches_result(
        self,
        view: SliceCaptureView,
        provenance: ProvenanceInfo,
        *,
        case_id: str,
    ) -> None:
        """Refuse a capture that disagrees with this result as it stands now.

        The verdict is the one check a client cannot be trusted with and the
        server cannot silently correct. Stamping the server's verdict over a
        different declared one would label the image with something the reader
        never saw; keeping the client's would label it with something no longer
        true. Both are worse than asking for the capture again from a reloaded
        page.
        """
        if view.displayed_provenance_verdict != provenance.status:
            raise AppError(
                ErrorCode.CAPTURE_VIEW_STALE,
                "The provenance verdict displayed when this image was captured "
                f"({view.displayed_provenance_verdict}) is no longer this "
                f"result's verdict ({provenance.status}). Reload the result and "
                "capture the view again; an image is never stored under a "
                "verdict that is not in force.",
                status_code=409,
                case_id=case_id,
            )
        if view.overlay_visible and provenance.status not in _OVERLAY_DISPLAYABLE:
            raise AppError(
                ErrorCode.INVALID_CAPTURE,
                "This capture claims a segmentation overlay, but this result's "
                "provenance is not verified and the viewer withholds its "
                "segmentation, so no overlay could have been drawn.",
                status_code=422,
                case_id=case_id,
            )

    # ── Reading ──────────────────────────────────────────────────────────────

    def get(self, result: ResultRecord, capture_id: str) -> SliceCaptureRecord:
        record = (
            self.session.query(SliceCaptureRecord)
            .filter(SliceCaptureRecord.capture_id == capture_id)
            .one_or_none()
        )
        # Another account's capture, and one belonging to a different result,
        # are both indistinguishable from a missing one.
        if (
            record is None
            or record.result_id != result.result_id
            or (self.owner_id is not None and record.user_id != self.owner_id)
        ):
            raise AppError(
                ErrorCode.CAPTURE_NOT_FOUND,
                "No capture exists for the given identifier.",
                status_code=404,
            )
        return record

    def file_for(self, record: SliceCaptureRecord) -> Path:
        """The stored PNG, checked against the hash recorded when it was stored.

        A capture whose bytes have changed is refused rather than served: the
        whole claim of a capture is that it is the picture that was taken.
        """
        path = self._storage().resolve_capture(record.case_id, record.stored_relpath)
        if hashlib.sha256(path.read_bytes()).hexdigest() != record.sha256:
            logger.error(
                "slice_capture_integrity_mismatch",
                extra={"result_id": record.result_id, "case_id": record.case_id},
            )
            raise AppError(
                ErrorCode.ARTIFACT_INTEGRITY_ERROR,
                "The stored image no longer matches the capture that was taken.",
                status_code=409,
                case_id=record.case_id,
            )
        return path

    def list_for_result(self, result: ResultRecord) -> SliceCaptureListResponse:
        # By sequence, not timestamp: several captures of one reading session
        # tie within a second.
        records = sorted(
            (
                record
                for record in result.captures
                if self.owner_id is None or record.user_id == self.owner_id
            ),
            key=lambda record: record.sequence,
            reverse=True,
        )
        return SliceCaptureListResponse(
            captures=[self.to_response(record) for record in records],
            total=len(records),
        )

    def delete(self, result: ResultRecord, capture_id: str) -> SliceCaptureRecord:
        """Remove a capture and its file. The view reference it was taken from
        is a key image or nothing at all, and is untouched either way."""
        record = self.get(result, capture_id)
        try:
            path = self._storage().resolve_capture(record.case_id, record.stored_relpath)
            path.unlink(missing_ok=True)
        except AppError:
            # A missing file must not keep the row alive: the caller's intent is
            # that this capture no longer exist.
            logger.warning(
                "slice_capture_file_absent_on_delete",
                extra={"result_id": record.result_id, "case_id": record.case_id},
            )
        self.session.delete(record)
        self.session.flush()
        logger.info(
            "slice_capture_deleted",
            extra={"result_id": record.result_id, "case_id": record.case_id},
        )
        return record

    def to_response(self, record: SliceCaptureRecord) -> SliceCaptureResponse:
        return SliceCaptureResponse(
            capture_id=record.capture_id,
            result_id=record.result_id,
            case_id=record.case_id,
            created_at=record.created_at,
            modality=record.modality,  # type: ignore[arg-type]
            plane=record.plane,  # type: ignore[arg-type]
            slice_index=record.slice_index,
            window_p_low=record.window_p_low,
            window_p_high=record.window_p_high,
            brightness=record.brightness,
            contrast=record.contrast,
            overlay_visible=record.overlay_visible,
            overlay_opacity=record.overlay_opacity,
            view_mode=record.view_mode,  # type: ignore[arg-type]
            regions_visible=_regions(record),
            caption=record.caption,
            provenance_verdict=record.provenance_verdict,  # type: ignore[arg-type]
            model_version=record.model_version,
            checkpoint_id=record.checkpoint_id,
            segmentation_sha256=record.segmentation_sha256,
            sha256=record.sha256,
            byte_size=record.byte_size,
            width=record.width,
            height=record.height,
        )

    def _storage(self) -> CaseStorage:
        return CaseStorage(Path(get_settings().upload_dir))


def _regions(record: SliceCaptureRecord) -> list[int]:
    """The drawn labels, or none if the row is unreadable.

    A malformed list yields an empty one rather than an error: the image and the
    rest of its view reference are still usable, and claiming regions that
    cannot be read would be worse than claiming none.
    """
    try:
        value = json.loads(record.regions_json or "[]")
    except (TypeError, ValueError):
        return []
    if not isinstance(value, list):
        return []
    return [int(label) for label in value if isinstance(label, int)]
