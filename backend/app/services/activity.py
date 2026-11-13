"""Recording what was done, so a reader can reconstruct how a record got here.

Every write that touches clinical data goes through `ActivityService.record`,
along with every export, because an export is the point at which data leaves the
application and is the event most worth having a record of.

Three rules this module keeps:

* **Append only.** There is no update and no delete. A log that can be rewritten
  records nothing, so none is offered — not even to the owner.
* **Field names, never values.** A write records which fields it touched. Copying
  the values would duplicate clinical data into a second table that nothing else
  protects, and the useful question is "who changed the IDH status", not "to
  what" — the record itself answers that.
* **Events outlive their entities.** `entity_id` is a plain string rather than a
  foreign key, so deleting a case cannot erase the record of who deleted it.
* **Ordered by a monotonic sequence**, not by timestamp: several events in one
  transaction share a timestamp to the second, and the feed's order has to be
  defined regardless.

**This is not a compliance audit trail**, and nothing here should be described as
one. It is owner-scoped: the only person who can read an event is the person it
records. Storage is the same database the operator controls, and there is no
tamper detection. It is a history and a debugging aid. See
docs/activity_history.md for what would have to change.
"""

from __future__ import annotations

import logging
from uuid import uuid4

from sqlalchemy.orm import Session

from app.db.models import ActivityEventRecord

logger = logging.getLogger(__name__)

# The controlled vocabulary. A new action is added here rather than passed as a
# free string, so the feed cannot fill with one-off spellings of the same event.
ACTIONS: frozenset[str] = frozenset(
    {
        "case.created",
        "case.deleted",
        "case.timepoint_assigned",
        "case.analysis_started",
        "subject.created",
        "subject.updated",
        "subject.deleted",
        "pathology.recorded",
        "pathology.deleted",
        "clinical_context.recorded",
        "clinical_context.deleted",
        "reference_volume.uploaded",
        "reference_volume.replaced",
        "reference_volume.deleted",
        "rano.recorded",
        "treatment.added",
        "treatment.updated",
        "treatment.deleted",
        "key_image.added",
        "key_image.deleted",
        "measurement.added",
        "measurement.deleted",
        "result.corrected",
        "result.correction_removed",
        "capture.created",
        "capture.deleted",
        "export.measurements_csv",
        "export.segmentation",
        "export.capture",
        "export.report_pdf",
        "export.tumor_board_packet",
    }
)

ENTITY_TYPES: frozenset[str] = frozenset({"case", "subject", "result", "treatment_event"})

_MAX_CHANGED_FIELDS = 512
_MAX_DETAIL = 256


class ActivityService:
    """Append-only activity recording, scoped to one account."""

    def __init__(self, session: Session, *, owner_id: str | None = None) -> None:
        self.session = session
        self.owner_id = owner_id

    def record(
        self,
        action: str,
        *,
        entity_type: str,
        entity_id: str,
        changed_fields: list[str] | None = None,
        detail: str | None = None,
    ) -> ActivityEventRecord | None:
        """Record one action. Never raises.

        Recording is strictly additive to whatever the caller was doing: a
        failure here must not fail a deletion, an export or a save. A dropped
        event is logged and the caller continues.
        """
        try:
            if action not in ACTIONS:
                # A typo would otherwise sit silently in the feed forever.
                logger.warning("activity_action_unknown", extra={"status": action})
                return None
            if entity_type not in ENTITY_TYPES:
                logger.warning("activity_entity_type_unknown", extra={"status": entity_type})
                return None

            event = ActivityEventRecord(
                event_id=str(uuid4()),
                user_id=self.owner_id,
                action=action,
                entity_type=entity_type,
                entity_id=entity_id,
                changed_fields=(
                    ",".join(sorted(changed_fields))[:_MAX_CHANGED_FIELDS]
                    if changed_fields
                    else None
                ),
                detail=detail[:_MAX_DETAIL] if detail else None,
            )
            self.session.add(event)
            self.session.flush()
            return event
        except Exception:  # noqa: BLE001 - recording must never fail the caller
            logger.warning("activity_record_failed", extra={"status": action})
            return None

    def list_events(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        entity_id: str | None = None,
    ) -> list[ActivityEventRecord]:
        """The owner's events, newest first."""
        query = self.session.query(ActivityEventRecord)
        if self.owner_id is not None:
            query = query.filter(ActivityEventRecord.user_id == self.owner_id)
        if entity_id is not None:
            query = query.filter(ActivityEventRecord.entity_id == entity_id)
        # Ordered by the sequence, which is monotonic; timestamps tie within a
        # transaction and would leave the feed's order undefined.
        return (
            query.order_by(ActivityEventRecord.sequence.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )

    def count_events(self, *, entity_id: str | None = None) -> int:
        query = self.session.query(ActivityEventRecord)
        if self.owner_id is not None:
            query = query.filter(ActivityEventRecord.user_id == self.owner_id)
        if entity_id is not None:
            query = query.filter(ActivityEventRecord.entity_id == entity_id)
        return query.count()


def changed_field_names(before: dict | None, after: dict) -> list[str]:
    """Which fields a write actually changed, by name only.

    A first write reports every field it set to something other than the schema
    default, rather than all of them, so "recorded pathology" does not read as
    fifteen changes.
    """
    if before is None:
        return sorted(
            name
            for name, value in after.items()
            if value not in (None, "unknown", False)
        )
    return sorted(name for name, value in after.items() if before.get(name) != value)
