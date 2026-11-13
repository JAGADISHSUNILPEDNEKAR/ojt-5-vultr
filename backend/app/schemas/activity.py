"""Audit trail payloads.

``scope_note`` is the §7.12 disclaimer, verbatim. Verification is the result of
recomputing the chain. ``valid`` is true only when that recompute succeeded.
"""

from datetime import datetime

from pydantic import BaseModel, Field


class ActivityEventResponse(BaseModel):
    """One recorded action.

    `changed_fields` names the fields a write touched; the values are
    deliberately absent. `entity_id` may refer to something that has since been
    deleted. `actor_role` is the role stored on the event, not the actor's
    role now.
    """

    event_id: str
    sequence: int
    occurred_at: datetime
    action: str
    entity_type: str
    entity_id: str
    actor_role: str | None = None
    outcome: str | None = None
    request_id: str | None = None
    changed_fields: list[str] = Field(default_factory=list)
    detail: str | None = None


class AuditVerificationResponse(BaseModel):
    """Recompute of the whole chain. This object does not include other accounts' events."""

    valid: bool
    scope: str
    algorithm: str
    checked_through_sequence: int
    chain_head_sequence: int
    chain_head_matches: bool
    first_invalid_sequence: int | None = None
    reason: str | None = None
    event_count: int


class ActivityListResponse(BaseModel):
    """A page of the signed-in account's events, newest first.

    The list is owner-scoped. ``verification`` covers the whole chain and does
    not include another account's event bodies. ``scope_note`` is the §7.12
    disclaimer.
    """

    events: list[ActivityEventResponse]
    total: int
    limit: int
    offset: int
    scope_note: str
    verification: AuditVerificationResponse
