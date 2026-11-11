"""Reader measurement payloads.

A reader's measurement is a different kind of claim from an automated mask
extent: it is attributable to a person and a time, and it is the one a reader
would quote. These types carry enough to redraw it exactly and enough to say what
each number is.

Automated tumour-burden measurements, including the non-enhancing / T2-FLAIR
signal composite, are ``app.schemas.results.MeasurementsInfo``. They are mask
measurements, not reader measurements, and they are not stored in this module.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

MeasurementTool = Literal["distance", "region"]
MeasurementPlane = Literal["axial", "coronal", "sagittal"]
MeasurementModality = Literal["t1", "t1ce", "t2", "flair"]

LABEL_MAX_LENGTH = 120


class ReaderMeasurementInput(BaseModel):
    """A measurement as the viewer made it.

    Points are fractions of the displayed slice, which is what the viewer works
    in; storing pixels would break the moment the viewport resized.
    """

    tool: MeasurementTool
    plane: MeasurementPlane
    slice_index: int = Field(ge=0)
    # Intensity statistics are of this sequence: the same rectangle over T1 and
    # over FLAIR are different measurements.
    modality: MeasurementModality
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)
    millimetres: float | None = Field(default=None, ge=0.0)
    area_mm2: float | None = Field(default=None, ge=0.0)
    voxel_count: int | None = Field(default=None, ge=0)
    mean_intensity: float | None = None
    sd_intensity: float | None = Field(default=None, ge=0.0)
    min_intensity: float | None = None
    max_intensity: float | None = None
    label: str | None = Field(default=None, max_length=LABEL_MAX_LENGTH)

    @model_validator(mode="after")
    def _values_match_the_tool(self) -> "ReaderMeasurementInput":
        """A measurement must carry the values its own tool produces.

        Accepting a distance with no millimetres, or a region with no area,
        would store a measurement that cannot be read back as one.
        """
        if self.tool == "distance" and self.millimetres is None:
            raise ValueError("A distance measurement must carry its length in millimetres.")
        if self.tool == "region" and (self.area_mm2 is None or self.voxel_count is None):
            raise ValueError("A region measurement must carry its area and voxel count.")
        return self


class ReaderMeasurementResponse(ReaderMeasurementInput):
    measurement_id: str
    case_id: str
    created_at: datetime


class ReaderMeasurementListResponse(BaseModel):
    """A case's stored reader measurements, newest first.

    `intensity_units_note` is returned rather than left to the client, because a
    bare mean would read as a unit it does not have.
    """

    measurements: list[ReaderMeasurementResponse]
    total: int
    intensity_units_note: str
