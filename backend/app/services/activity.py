"""Append-only, hash-chained record of what was done and what was opened.

Writes and exports go through ``record``. That call still refuses to fail the
clinical operation: a dropped write event is logged and the caller continues.

Reads of patient-derived data go through ``record_read``. That call is
mandatory. If the event cannot be stored, the read is refused. No preference,
role, query parameter, or header is consulted.

Both append to one hash chain. There is no update and no delete.

Field names, never values. ``entity_id`` is a plain string, not a foreign key,
so deleting a case cannot erase the record of who deleted it. Ordering is the
monotonic ``sequence``.

This is an operational audit trail for a research prototype. It is not a
regulatory record. The chain detects tampering by someone who does not control
the database file. It does not make the file immutable. See
docs/activity_history.md.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.auth.models import User
from app.auth.roles import JOB_RECOVERY_ACTOR, RETENTION_SWEEP_ACTOR, UNRECORDED_ROLE, is_assignable_role
from app.core.constants import ErrorCode
from app.core.errors import AppError
from app.core.logging import request_id_ctx
from app.db.models import ActivityEventRecord, AuditChainHead
from app.services.audit_chain import (
    CHAIN_HEAD_ID,
    GENESIS_PREV_HASH,
    event_digest,
)

logger = logging.getLogger(__name__)

# The controlled vocabulary. A new action is added here rather than passed as a
# free string, so the feed cannot fill with one-off spellings of the same event.
ACTIONS: frozenset[str] = frozenset(
    {
        "case.created",
        "case.deleted",
        "retention.sweep_started",
        "retention.case_deleted",
        "retention.skipped_active_job",
        "retention.skipped_ineligible",
        "retention.files_orphaned",
        "retention.case_failed",
        "retention.sweep_completed",
        "retention.sweep_failed",
        "case.ingest_deidentified",
        "case.ingest_rejected",
        "case.timepoint_assigned",
        "case.analysis_started",
        "case.viewed",
        "case.listed",
        "case.volume_viewed",
        "subject.created",
        "subject.updated",
        "subject.deleted",
        "subject.viewed",
        "subject.listed",
        "subject.timeline_viewed",
        "pathology.recorded",
        "pathology.deleted",
        "pathology.viewed",
        "clinical_context.recorded",
        "clinical_context.deleted",
        "clinical_context.viewed",
        "reference_volume.uploaded",
        "reference_volume.replaced",
        "reference_volume.deleted",
        "reference_volume.viewed",
        "reference_volume.file_viewed",
        "rano.recorded",
        "rano.viewed",
        "rano.series_viewed",
        "treatment.added",
        "treatment.updated",
        "treatment.deleted",
        "treatment.viewed",
        "resection.viewed",
        "key_image.added",
        "key_image.deleted",
        "key_image.viewed",
        "measurement.added",
        "measurement.deleted",
        "measurement.viewed",
        "result.corrected",
        "result.correction_removed",
        "result.viewed",
        "result.measurements_viewed",
        "result.classification_viewed",
        "result.who_grade_viewed",
        "report.viewed",
        "segmentation.viewed",
        "segmentation.corrected_viewed",
        "capture.created",
        "capture.deleted",
        "capture.listed",
        "capture.viewed",
        "tumor_board.viewed",
        "export.measurements_csv",
        "export.segmentation",
        "export.segmentation_corrected",
        "export.capture",
        "export.report_pdf",
        "job.recovered",
        "job.requeued",
        "job.recovery_failed",
        "export.tumor_board_packet",
        "dicom.study_received",
        "dicom.study_viewed",
        "dicom.preprocessing_refused",
        "dicom.preprocessing_awaiting_review",
        "dicom.modality_confirmed",
        "dicom.retrieval_failed",
        # Item 21. A structure object leaving this application is an export, and
        # a refusal is recorded too: "we would not emit a conformant object" is
        # part of the case's history.
        "export.dicom_seg",
        "export.dicom_rtstruct",
        "export.structure_refused",
        # The viewer asks whether an export is possible before offering the
        # button. It names one case, so it is a read, not an exempt probe.
        "structure_export.eligibility_viewed",
        # Item 22. Writing to an EHR is an attributable act, so each build and
        # each transmission is its own row; a build is not a send.
        "interop.fhir_report_built",
        "interop.hl7_oru_built",
        "interop.report_transmitted",
        "interop.transmission_refused",
        "interop.molecular_received",
        "interop.molecular_filled",
    }
)

ENTITY_TYPES: frozenset[str] = frozenset(
    {"case", "subject", "result", "treatment_event", "retention"}
)

# Whole-volume and image fetches. Slice navigation must not append one row per
# slice. A repeat of the same access inside this window is covered by the
# earlier success event and is not a second case-open or a second export.
COALESCED_READ_ACTIONS: frozenset[str] = frozenset(
    {
        "case.volume_viewed",
        "segmentation.viewed",
        "segmentation.corrected_viewed",
        "reference_volume.file_viewed",
        "capture.viewed",
        # The result page can poll these. One success event covers the window.
        "result.classification_viewed",
        "result.who_grade_viewed",
        "dicom.study_viewed",
        # The viewer may poll this while a reader works.
        "structure_export.eligibility_viewed",
    }
)
COALESCED_READ_WINDOW = timedelta(minutes=15)

_MAX_CHANGED_FIELDS = 512
_MAX_DETAIL = 256
_AUDIT_UNAVAILABLE = (
    "This access could not be recorded, so the data was not returned."
)


class ActivityService:
    """Append-only activity recording, scoped to one account when listing."""

    def __init__(
        self,
        session: Session,
        *,
        owner_id: str | None = None,
        actor_role: str | None = None,
    ) -> None:
        self.session = session
        self.owner_id = owner_id
        self.actor_role = actor_role

    def record(
        self,
        action: str,
        *,
        entity_type: str,
        entity_id: str,
        changed_fields: list[str] | None = None,
        detail: str | None = None,
    ) -> ActivityEventRecord | None:
        """Record one write or export. Never raises.

        A failure here must not fail a deletion, an export, or a save. A
        dropped event is logged and the caller continues. Read events do not
        use this method.
        """
        if not self._accepted(action, entity_type):
            return None
        try:
            with self.session.begin_nested():
                return self._append(
                    action,
                    entity_type=entity_type,
                    entity_id=entity_id,
                    changed_fields=changed_fields,
                    detail=detail,
                    outcome="recorded",
                )
        except Exception:  # noqa: BLE001 - a write event must not fail the caller
            logger.warning("activity_record_failed", extra={"status": action})
            return None

    def record_read(
        self,
        action: str,
        *,
        entity_type: str,
        entity_id: str,
        detail: str | None = None,
    ) -> ActivityEventRecord:
        """Record one successful read. Raises if the event is not stored.

        No argument selects whether this runs. Callers do not pass a flag.
        Repeated volume and capture fetches inside the coalesce window return
        the existing success event instead of appending another one. That
        existing event is the audit record for the repeat.
        """
        if not self._accepted(action, entity_type):
            raise AppError(ErrorCode.AUDIT_UNAVAILABLE, _AUDIT_UNAVAILABLE, 503)
        try:
            with self.session.begin_nested():
                self._lock_head()
                if action in COALESCED_READ_ACTIONS:
                    existing = self._coalesced(action, entity_id, detail)
                    if existing is not None:
                        return existing
                return self._append(
                    action,
                    entity_type=entity_type,
                    entity_id=entity_id,
                    changed_fields=None,
                    detail=detail,
                    outcome="success",
                    head_locked=True,
                )
        except AppError:
            raise
        except Exception as exc:  # noqa: BLE001 - refuse the read rather than skip the event
            logger.warning("audit_read_failed", extra={"status": action})
            raise AppError(ErrorCode.AUDIT_UNAVAILABLE, _AUDIT_UNAVAILABLE, 503) from exc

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

    def _accepted(self, action: str, entity_type: str) -> bool:
        if action not in ACTIONS:
            logger.warning("activity_action_unknown", extra={"status": action})
            return False
        if entity_type not in ENTITY_TYPES:
            logger.warning("activity_entity_type_unknown", extra={"status": entity_type})
            return False
        return True

    def _actor_role(self) -> str:
        # The retention scheduler is not an account. Keep the marker even when
        # the event is filed under the case owner's id so the trail can show it.
        if self.actor_role == RETENTION_SWEEP_ACTOR:
            return RETENTION_SWEEP_ACTOR
        if self.actor_role == JOB_RECOVERY_ACTOR:
            return JOB_RECOVERY_ACTOR
        if self.actor_role and is_assignable_role(self.actor_role):
            return self.actor_role
        if self.owner_id:
            user = self.session.get(User, self.owner_id)
            if user is not None and is_assignable_role(user.role):
                return user.role
        return UNRECORDED_ROLE

    def _request_id(self) -> str | None:
        current = request_id_ctx.get()
        if not current:
            return None
        return current[:64]

    def _lock_head(self) -> AuditChainHead:
        self.session.execute(
            text("UPDATE audit_chain_head SET sequence = sequence WHERE id = :id"),
            {"id": CHAIN_HEAD_ID},
        )
        head = self.session.get(AuditChainHead, CHAIN_HEAD_ID)
        if head is None:
            raise RuntimeError("audit chain head is missing")
        self.session.refresh(head)
        return head

    def _coalesced(
        self, action: str, entity_id: str, detail: str | None
    ) -> ActivityEventRecord | None:
        stored_detail = detail[:_MAX_DETAIL] if detail else None
        query = self.session.query(ActivityEventRecord).filter(
            ActivityEventRecord.user_id == self.owner_id,
            ActivityEventRecord.action == action,
            ActivityEventRecord.entity_id == entity_id,
            ActivityEventRecord.outcome == "success",
        )
        if stored_detail is None:
            query = query.filter(ActivityEventRecord.detail.is_(None))
        else:
            query = query.filter(ActivityEventRecord.detail == stored_detail)
        latest = query.order_by(ActivityEventRecord.sequence.desc()).first()
        if latest is None or latest.occurred_at is None:
            return None
        occurred = latest.occurred_at
        if occurred.tzinfo is None:
            occurred = occurred.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) - occurred <= COALESCED_READ_WINDOW:
            return latest
        return None

    def _append(
        self,
        action: str,
        *,
        entity_type: str,
        entity_id: str,
        changed_fields: list[str] | None,
        detail: str | None,
        outcome: str,
        head_locked: bool = False,
    ) -> ActivityEventRecord:
        head = self._lock_head() if not head_locked else self._locked_head()
        previous = GENESIS_PREV_HASH if int(head.sequence) == 0 else head.event_hash
        event = ActivityEventRecord(
            sequence=int(head.sequence) + 1,
            event_id=str(uuid4()),
            user_id=self.owner_id,
            actor_role=self._actor_role(),
            occurred_at=datetime.now(timezone.utc),
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            changed_fields=(
                ",".join(sorted(changed_fields))[:_MAX_CHANGED_FIELDS] if changed_fields else None
            ),
            detail=detail[:_MAX_DETAIL] if detail else None,
            request_id=self._request_id(),
            outcome=outcome,
            prev_hash=previous,
        )
        event.event_hash = event_digest(event)
        self.session.add(event)
        head.sequence = int(event.sequence)
        head.event_hash = event.event_hash
        self.session.flush()
        return event

    def _locked_head(self) -> AuditChainHead:
        head = self.session.get(AuditChainHead, CHAIN_HEAD_ID)
        if head is None:
            raise RuntimeError("audit chain head is missing")
        self.session.refresh(head)
        return head


def changed_field_names(before: dict | None, after: dict) -> list[str]:
    """Which fields a write actually changed, by name only.

    A first write reports every field it set to something other than the schema
    default, rather than all of them, so "recorded pathology" does not read as
    fifteen changes.
    """
    if before is None:
        return sorted(name for name, value in after.items() if value not in (None, "unknown", False))
    return sorted(name for name, value in after.items() if before.get(name) != value)
