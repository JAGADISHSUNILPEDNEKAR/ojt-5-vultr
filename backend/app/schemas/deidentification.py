"""Read models for ingest de-identification.

These payloads name a profile and the categories it handled. They do not
carry header text, filenames, or any value the profile removed.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class IngestFileView(BaseModel):
    slot: str
    nifti_version: Literal[1, 2]
    fields_cleared: list[str] = Field(default_factory=list)
    extension_ecodes_cleared: list[int] = Field(default_factory=list)
    pre_voxel_gap_cleared: bool = False


class IngestDeidentificationView(BaseModel):
    """What the case API and the tumor board packet are allowed to say.

    `recorded` is false for every case stored before this profile existed.
    Those cases do not receive a profile id, a version, a timestamp, or the
    §7.13 disclaimer.
    """

    recorded: bool = False
    profile_id: str | None = None
    profile_version: str | None = None
    status: Literal["applied", "not_recorded"] = "not_recorded"
    applied_at: datetime | None = None
    passed: bool | None = None
    categories_removed: list[str] = Field(default_factory=list)
    categories_retained: list[str] = Field(default_factory=list)
    unsupported_fields: list[str] = Field(default_factory=list)
    files: list[IngestFileView] = Field(default_factory=list)
    disclaimer: str | None = None
    statement: str = "No ingest profile recorded."
    packet_note: str = (
        "No ingest profile is recorded for this case. Packet profile packet-v1 "
        "sanitizes this document at presentation. That presentation step does "
        "not establish that the source NIfTI was de-identified at ingestion."
    )
    residual_limitations: list[str] = Field(default_factory=list)


class ProfileField(BaseModel):
    field: str
    where: str
    action: str


class ProfileRejection(BaseModel):
    condition: str
    behavior: str


class IngestProfileDocument(BaseModel):
    """The identifier-field inventory. This is documentation, not a case."""

    profile_id: str
    profile_version: str
    label: str
    inventory_path: str
    disclaimer: str
    description: str
    removed: list[ProfileField]
    retained: list[ProfileField]
    rejected: list[ProfileRejection]
    residual_limitations: list[str]
    historical_cases: str
    filename_handling: str
    reference_volumes: str
    packet_distinction: str
    out_of_scope: list[str]
