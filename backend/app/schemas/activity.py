"""Activity history payloads."""

from datetime import datetime

from pydantic import BaseModel, Field


class ActivityEventResponse(BaseModel):
    """One recorded action.

    `changed_fields` names the fields a write touched; the values are
    deliberately absent, so this feed never becomes a second copy of clinical
    data. `entity_id` may refer to something that has since been deleted — that
    is the point, not a defect.
    """

    event_id: str
    # Monotonic. A gap means a row was removed from an append-only table.
    sequence: int
    occurred_at: datetime
    action: str
    entity_type: str
    entity_id: str
    changed_fields: list[str] = Field(default_factory=list)
    detail: str | None = None


class ActivityListResponse(BaseModel):
    """A page of the signed-in account's activity, newest first.

    **Not a compliance audit trail.** It is owner-scoped, so the only person who
    can read an event is the person it records; storage is the same database the
    operator controls; and there is no tamper detection. `scope_note` says so on
    every response rather than leaving the name to imply more.
    """

    events: list[ActivityEventResponse]
    total: int
    limit: int
    offset: int
    scope_note: str
