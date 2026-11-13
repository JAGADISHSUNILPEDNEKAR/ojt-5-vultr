from fastapi import APIRouter, Depends, Query

from app.api.deps import get_activity_service
from app.auth.authorization import require_permission
from app.auth.dependencies import get_current_user
from app.auth.roles import Permission
from app.schemas.activity import (
    ActivityEventResponse,
    ActivityListResponse,
    AuditVerificationResponse,
)
from app.services.activity import ActivityService
from app.services.audit_chain import AUDIT_TRAIL_DISCLAIMER, verify_chain

router = APIRouter(
    prefix="/activity", tags=["activity"], dependencies=[Depends(get_current_user)]
)


def _event_response(event) -> ActivityEventResponse:
    return ActivityEventResponse(
        event_id=event.event_id,
        sequence=event.sequence,
        occurred_at=event.occurred_at,
        action=event.action,
        entity_type=event.entity_type,
        entity_id=event.entity_id,
        actor_role=event.actor_role,
        outcome=event.outcome,
        request_id=event.request_id,
        changed_fields=event.changed_fields.split(",") if event.changed_fields else [],
        detail=event.detail,
    )


def _verification(service: ActivityService) -> AuditVerificationResponse:
    return AuditVerificationResponse.model_validate(verify_chain(service.session).as_dict())


@router.get(
    "/verification",
    response_model=AuditVerificationResponse,
    dependencies=[Depends(require_permission(Permission.AUDIT_READ))],
)
def verify_audit_trail(
    service: ActivityService = Depends(get_activity_service),
) -> AuditVerificationResponse:
    """Recompute the chain. Does not rewrite it and does not return other accounts' events."""
    return _verification(service)


@router.get(
    "",
    response_model=ActivityListResponse,
    dependencies=[Depends(require_permission(Permission.AUDIT_READ))],
)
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
    """The signed-in account's audit events. Append-only; there is no write path."""
    events = service.list_events(limit=limit, offset=offset, entity_id=entity_id)
    return ActivityListResponse(
        events=[_event_response(event) for event in events],
        total=service.count_events(entity_id=entity_id),
        limit=limit,
        offset=offset,
        scope_note=AUDIT_TRAIL_DISCLAIMER,
        verification=_verification(service),
    )
