"""Captured slice images: the stated view that must travel with every PNG.

A key image is a reference to a view and stores no pixels. A capture is the
opposite trade and is accepted for exactly one reason: a PDF report and a
tumour-board packet are read on paper, where there is no volume to re-render
from. What keeps that from becoming imaging data with no provenance is this
module — **a PNG without its full view reference is refused, not repaired.**

Every field below is required. None of them has a default that could stand in
for a value the client did not send:

* the window is a complete percentile pair, low below high. A key image may
  have none and restore at the viewer's default; a PNG was rendered at one
  window, and a fabricated pair would describe a picture that does not exist.
* `brightness` and `contrast` are declared even though the viewer has defaults
  for them, because the image baked them in.
* `overlay_visible` means overlay pixels are **in the image**, not that a toggle
  was on, and when it is true the opacity, the view mode and at least one drawn
  region must be stated — an overlay with every region hidden draws nothing, so
  claiming one would be false.
* `displayed_provenance_verdict` is what the reader had on screen. The server
  compares it with its own verdict for the result and refuses a mismatch rather
  than storing an image labelled with a verdict no longer in force.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.core.constants import BRATS_SEG_LABELS

CAPTION_MAX_LENGTH = 200

# §7.4 of target.md, verbatim. Rendered by the client from this constant rather
# than from its own copy, so the two cannot drift.
CAPTURE_NOTE = (
    "This image is a rendering of a stated view — sequence, plane, slice and "
    "window are recorded with it. It is a picture of the data at one display "
    "setting, not the data. Measure on the volume in the viewer, never on this "
    "image."
)

# What is stored, and what the picture is not. The last sentence matters for
# anyone who tries to read a measurement off a capture: the image is the whole
# slice at its own voxel resolution, so the reader's zoom is not in it.
CAPTURE_STORAGE_NOTE = (
    "A capture is a PNG of the slice as it was drawn, stored beside the view "
    "reference rather than in place of it: sequence, plane, slice index, the "
    "percentile window, brightness, contrast and the overlay state are recorded "
    "with every image, so it can always be traced back to the volume and the "
    "window that produced it. The provenance verdict, model version and "
    "checkpoint that were on screen are stamped by the server, so an image "
    "cannot be separated from whether its segmentation was verified. The file is "
    "the slice at its own voxel resolution with the crosshair as drawn; zoom and "
    "pan are display transforms and are not baked into it."
)

ProvenanceVerdict = Literal["verified_real", "synthetic", "invalid"]


class SliceCaptureView(BaseModel):
    """The stated view a captured PNG is a rendering of.

    Also the multipart body of a capture upload: `SliceCaptureSubmission` adds
    the file to it, so a request missing any field below is a 422 that names the
    field, and no file is ever written.
    """

    modality: Literal["t1", "t1ce", "t2", "flair"]
    plane: Literal["axial", "coronal", "sagittal"]
    slice_index: int = Field(ge=0)
    # The percentile pair the volume was windowed at, not a calibrated tissue
    # window: MRI carries no absolute intensity units.
    window_p_low: float = Field(ge=0.0, le=100.0)
    window_p_high: float = Field(ge=0.0, le=100.0)
    # Display-only, bounded to what the viewer's own controls can produce.
    brightness: float = Field(ge=-1.0, le=1.0)
    contrast: float = Field(ge=0.5, le=2.0)
    overlay_visible: bool
    overlay_opacity: float | None = Field(default=None, ge=0.0, le=1.0)
    view_mode: Literal["overlay", "contour", "mask"] | None = None
    regions_visible: list[int] = Field(default_factory=list)
    displayed_provenance_verdict: ProvenanceVerdict
    caption: str | None = Field(default=None, max_length=CAPTION_MAX_LENGTH)

    @field_validator("caption")
    @classmethod
    def _strip(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None

    @field_validator("regions_visible")
    @classmethod
    def _known_labels(cls, value: list[int]) -> list[int]:
        drawable = sorted(BRATS_SEG_LABELS - {0})
        unknown = sorted(set(value) - set(drawable))
        if unknown:
            raise ValueError(f"regions_visible contains labels {unknown} outside {drawable}")
        return sorted(set(value))

    @model_validator(mode="after")
    def _window_is_a_range(self) -> "SliceCaptureView":
        if not self.window_p_low < self.window_p_high:
            raise ValueError("window_p_low must be below window_p_high")
        return self

    @model_validator(mode="after")
    def _overlay_state_is_consistent(self) -> "SliceCaptureView":
        """An overlay that is in the image must say what was drawn, and how.

        Refused rather than defaulted in both directions. A capture claiming an
        overlay with no visible region is claiming pixels that were never drawn;
        a capture with no overlay carrying an opacity is describing a setting
        that had no effect on the image.
        """
        if self.overlay_visible:
            if self.overlay_opacity is None:
                raise ValueError("overlay_opacity is required when overlay_visible is true")
            if self.view_mode is None:
                raise ValueError("view_mode is required when overlay_visible is true")
            if not self.regions_visible:
                raise ValueError(
                    "overlay_visible is true but no region was drawn; an overlay "
                    "with every region hidden draws nothing"
                )
        else:
            if self.overlay_opacity is not None or self.view_mode is not None:
                raise ValueError(
                    "overlay_opacity and view_mode describe an overlay that was "
                    "not in this image; omit them when overlay_visible is false"
                )
            if self.regions_visible:
                raise ValueError(
                    "regions_visible must be empty when overlay_visible is false"
                )
        return self


class SliceCaptureResponse(BaseModel):
    """One stored capture: its view, its provenance, and the file's own facts.

    `provenance_verdict`, `model_version`, `checkpoint_id` and
    `segmentation_sha256` are the server's, not the client's. `width` and
    `height` are read from the PNG header rather than claimed.
    """

    capture_id: str
    result_id: str
    case_id: str
    created_at: datetime

    modality: Literal["t1", "t1ce", "t2", "flair"]
    plane: Literal["axial", "coronal", "sagittal"]
    slice_index: int
    window_p_low: float
    window_p_high: float
    brightness: float
    contrast: float
    overlay_visible: bool
    overlay_opacity: float | None
    view_mode: Literal["overlay", "contour", "mask"] | None
    regions_visible: list[int]
    caption: str | None

    provenance_verdict: ProvenanceVerdict
    model_version: str | None
    checkpoint_id: str | None
    segmentation_sha256: str | None

    sha256: str
    byte_size: int
    width: int
    height: int
    note: str = CAPTURE_NOTE


class SliceCaptureListResponse(BaseModel):
    """A result's captures, newest first.

    Both notes are present even when the list is empty: a reader deciding
    whether to capture a slice needs to know what a capture is before there is
    one, and the client renders these rather than its own wording.
    """

    captures: list[SliceCaptureResponse]
    total: int
    capture_note: str = CAPTURE_NOTE
    storage_note: str = CAPTURE_STORAGE_NOTE
