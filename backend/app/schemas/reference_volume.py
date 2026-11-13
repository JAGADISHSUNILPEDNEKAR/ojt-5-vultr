"""Reference-volume API types.

The disclaimer is target.md §7.11. The view carries it so a client can render
the same sentence the server stores. It does not carry a measurement.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

ReferenceType = Literal["adc", "rcbv", "mrs_map"]


class ReferenceVolumeInfo(BaseModel):
    reference_id: str
    reference_type: ReferenceType
    reference_label: str
    original_filename: str
    size_bytes: int
    content_sha256: str
    shape: list[int]
    spacing: list[float]
    geometry_compatible: bool
    geometry_detail: str
    created_at: datetime
    updated_at: datetime


class ReferenceVolumeView(BaseModel):
    """A study's reference volume, or the explicit statement that it has none.

    `disclaimer` is target.md §7.11, present whether or not a volume is stored.
    `volume` is null when the study has no reference volume. The response has
    no filesystem path and no derived map statistic.
    """

    present: bool
    disclaimer: str
    volume: ReferenceVolumeInfo | None = None
