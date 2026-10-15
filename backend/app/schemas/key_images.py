"""Key image payloads.

A key image is a **reference to a view**, not a stored picture: modality, plane,
slice and the display window, which is enough to re-render it from the volume it
came from.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

CAPTION_MAX_LENGTH = 200


class KeyImageInput(BaseModel):
    """A view worth coming back to."""

    modality: Literal["t1", "t1ce", "t2", "flair"]
    plane: Literal["axial", "coronal", "sagittal"]
    slice_index: int = Field(ge=0)
    # Display-only, and bounded to what the viewer's own controls can produce.
    brightness: float = Field(default=0.0, ge=-1.0, le=1.0)
    contrast: float = Field(default=1.0, ge=0.5, le=2.0)
    # The percentile pair the volume was windowed at. Nullable rather than
    # defaulted, because a key image saved before per-sequence windowing
    # existed genuinely does not have one, and a `null` a client restores at
    # its own default is honest where a fabricated 1/99 would not be.
    window_p_low: float | None = Field(default=None, ge=0.0, le=100.0)
    window_p_high: float | None = Field(default=None, ge=0.0, le=100.0)
    overlay_visible: bool = True
    caption: str | None = Field(default=None, max_length=CAPTION_MAX_LENGTH)

    @field_validator("caption")
    @classmethod
    def _strip(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None

    @model_validator(mode="after")
    def _window_is_a_range(self) -> "KeyImageInput":
        """A percentile pair is both bounds or neither, low below high.

        Refused rather than repaired: half a window, or an inverted one, would
        restore a view the reader never saw, and a key image's whole promise is
        that it restores what was on screen.
        """
        low, high = self.window_p_low, self.window_p_high
        if (low is None) != (high is None):
            raise ValueError(
                "window_p_low and window_p_high must be given together or not at all"
            )
        if low is not None and high is not None and not low < high:
            raise ValueError("window_p_low must be below window_p_high")
        return self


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
