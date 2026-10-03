from fastapi import APIRouter, Depends, Query

from app.api.deps import get_activity_service
from app.auth.dependencies import get_current_user
from app.schemas.activity import ActivityEventResponse, ActivityListResponse
from app.services.activity import ActivityService

router = APIRouter(
    prefix="/activity", tags=["activity"], dependencies=[Depends(get_current_user)]
)

SCOPE_NOTE = (
    "Your own recorded activity, newest first. This is a history, not a compliance "
    "audit trail: it is scoped to your account, so the only person who can read "
    "these events is the person they record; they are stored in the same database "
    "the operator controls; and there is no tamper detection. Field names are "
    "recorded without their values, so this feed is never a second copy of "
    "clinical data."
)


@router.get("", response_model=ActivityListResponse)
def list_activity(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    entity_id: str | None = Query(
        default=None,
        description="Limit to one case, subject, result or treatment event. The "
        "entity may already have been deleted; its events survive it.",
    ),
    service: ActivityService = Depends(get_activity_service),
) -> ActivityListResponse:
    """The signed-in account's activity. Append-only; there is no write path."""
    events = service.list_events(limit=limit, offset=offset, entity_id=entity_id)
    return ActivityListResponse(
        events=[
            ActivityEventResponse(
                event_id=event.event_id,
                sequence=event.sequence,
                occurred_at=event.occurred_at,
                action=event.action,
                entity_type=event.entity_type,
                entity_id=event.entity_id,
                changed_fields=(
                    event.changed_fields.split(",") if event.changed_fields else []
                ),
                detail=event.detail,
            )
            for event in events
        ],
        total=service.count_events(entity_id=entity_id),
        limit=limit,
        offset=offset,
        scope_note=SCOPE_NOTE,
    )
