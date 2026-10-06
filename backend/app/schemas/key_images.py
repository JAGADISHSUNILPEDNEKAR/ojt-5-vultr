"""Key image payloads.

A key image is a **reference to a view**, not a stored picture: modality, plane,
slice and the display window, which is enough to re-render it from the volume it
came from.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

CAPTION_MAX_LENGTH = 200


class KeyImageInput(BaseModel):
    """A view worth coming back to."""

    modality: Literal["t1", "t1ce", "t2", "flair"]
    plane: Literal["axial", "coronal", "sagittal"]
    slice_index: int = Field(ge=0)
    # Display-only, and bounded to what the viewer's own controls can produce.
    brightness: float = Field(default=0.0, ge=-1.0, le=1.0)
    contrast: float = Field(default=1.0, ge=0.5, le=2.0)
    overlay_visible: bool = True
    caption: str | None = Field(default=None, max_length=CAPTION_MAX_LENGTH)

    @field_validator("caption")
    @classmethod
    def _strip(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None


class KeyImageResponse(KeyImageInput):
    key_image_id: str
    case_id: str
    created_at: datetime


class KeyImageListResponse(BaseModel):
    """A case's key images, newest first.

    `storage_note` says what these are, because "key image" normally means a
    saved picture and these are not that.
    """

    key_images: list[KeyImageResponse]
    total: int
    storage_note: str
