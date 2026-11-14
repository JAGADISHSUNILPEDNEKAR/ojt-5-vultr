"""Request and preview payloads for the tumor board packet.

The preview is what the page shows before a PDF is built. It carries section
availability and the de-identification profile. It does not carry a subject
label, an account name, an email address, a filename, or a storage path.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.deidentification import IngestDeidentificationView


class TumorBoardPacketRequest(BaseModel):
    """Which stored captures to place in the packet.

    Identifiers only. Omitting the field includes every capture stored for
    this case and, when the case belongs to a subject, the other studies of
    that subject. There is no field that turns de-identification off, and an
    extra field is rejected rather than ignored.
    """

    model_config = ConfigDict(extra="forbid")

    capture_ids: list[str] | None = None

    @field_validator("capture_ids")
    @classmethod
    def _ids_are_tokens(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if len(value) > 16:
            raise ValueError("A packet includes at most 16 captures.")
        for item in value:
            if (
                not item
                or len(item) > 64
                or any(char in item for char in "/\\")
                or item != item.strip()
            ):
                raise ValueError("A capture id is an identifier, not a path.")
        if len(set(value)) != len(value):
            raise ValueError("Each capture may be included once.")
        return value


class DeidentificationPreview(BaseModel):
    profile_id: str
    version: str
    enabled: bool
    can_disable: bool
    statement: str
    omissions: list[str]
    residual_limitations: list[str]


class SectionPreview(BaseModel):
    id: str
    title: str
    status: Literal["included", "partial", "unavailable"]
    detail: str


class CapturePreview(BaseModel):
    capture_id: str
    result_id: str
    case_id: str
    modality: str
    plane: str
    slice_index: int
    provenance_verdict: str
    model_version: str | None = None
    checkpoint_id: str | None = None


class TumorBoardPreview(BaseModel):
    case_id: str
    subject_id: str | None = None
    deidentification: DeidentificationPreview
    # Separate from `deidentification`, which is packet-v1 presentation.
    # The default is an explicit "no ingest profile recorded" view.
    ingest_deidentification: IngestDeidentificationView = Field(
        default_factory=IngestDeidentificationView
    )
    sections: list[SectionPreview]
    captures: list[CapturePreview] = Field(default_factory=list)
    disclaimer: str
    capture_omission: str | None = None
