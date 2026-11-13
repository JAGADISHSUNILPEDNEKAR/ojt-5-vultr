"""Hash-chained audit events.

SHA-256 over a canonical JSON payload. The chain is tamper-evident for anyone
who cannot rewrite the database. It is not immutable, not non-repudiation, and
not a regulatory audit control.

Canonical payload, UTF-8, keys in this order, ``separators=(",", ":")``,
``ensure_ascii=True``:

    hash_alg, sequence, event_id, user_id, actor_role, occurred_at, action,
    entity_type, entity_id, changed_fields, detail, request_id, outcome,
    prev_hash

Nulls are JSON null. ``occurred_at`` is UTC ``YYYY-MM-DDTHH:MM:SS.ffffffZ``.
Naive datetimes are treated as UTC. ``changed_fields`` is the stored
comma-separated string, or null. The first event's ``prev_hash`` is 64 zero
hex digits (the genesis predecessor, not a digest of an earlier event).

Historical rows hashed at migration time are a retrospective baseline. The
hash does not show they were tamper-evident before that migration.

Verification only reads. It does not rewrite a payload or a hash.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.auth.roles import UNRECORDED_ROLE
from app.db.models import ActivityEventRecord, AuditChainHead

logger = logging.getLogger(__name__)

HASH_ALGORITHM = "sha256"
GENESIS_PREV_HASH = "0" * 64
CHAIN_HEAD_ID = 1
CHAIN_SCOPE = "full_chain"

CANONICAL_FIELDS: tuple[str, ...] = (
    "hash_alg",
    "sequence",
    "event_id",
    "user_id",
    "actor_role",
    "occurred_at",
    "action",
    "entity_type",
    "entity_id",
    "changed_fields",
    "detail",
    "request_id",
    "outcome",
    "prev_hash",
)

# Exact §7.12 wording. Do not paraphrase.
AUDIT_TRAIL_DISCLAIMER = (
    "Access and modification events are recorded and hash-chained. This record is "
    "for operational traceability in a research prototype. It has not been assessed "
    "against 21 CFR Part 11, HIPAA technical safeguards, or any other regulatory "
    "audit standard."
)


def canonical_timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def canonical_bytes(payload: dict) -> bytes:
    body = {key: payload[key] for key in CANONICAL_FIELDS}
    return json.dumps(body, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def event_payload(event: ActivityEventRecord) -> dict:
    if event.occurred_at is None:
        raise ValueError("audit event is missing occurred_at")
    return {
        "hash_alg": HASH_ALGORITHM,
        "sequence": int(event.sequence),
        "event_id": event.event_id,
        "user_id": event.user_id,
        "actor_role": event.actor_role,
        "occurred_at": canonical_timestamp(event.occurred_at),
        "action": event.action,
        "entity_type": event.entity_type,
        "entity_id": event.entity_id,
        "changed_fields": event.changed_fields,
        "detail": event.detail,
        "request_id": event.request_id,
        "outcome": event.outcome,
        "prev_hash": event.prev_hash,
    }


def event_digest(event: ActivityEventRecord) -> str:
    return hashlib.sha256(canonical_bytes(event_payload(event))).hexdigest()


@dataclass(frozen=True)
class ChainVerification:
    valid: bool
    scope: str
    algorithm: str
    checked_through_sequence: int
    chain_head_sequence: int
    chain_head_matches: bool
    first_invalid_sequence: int | None
    reason: str | None
    event_count: int

    def as_dict(self) -> dict:
        return {
            "valid": self.valid,
            "scope": self.scope,
            "algorithm": self.algorithm,
            "checked_through_sequence": self.checked_through_sequence,
            "chain_head_sequence": self.chain_head_sequence,
            "chain_head_matches": self.chain_head_matches,
            "first_invalid_sequence": self.first_invalid_sequence,
            "reason": self.reason,
            "event_count": self.event_count,
        }


def _invalid(
    *,
    sequence: int | None,
    reason: str,
    checked_through: int,
    head: AuditChainHead | None,
    event_count: int,
    head_matches: bool = False,
) -> ChainVerification:
    return ChainVerification(
        valid=False,
        scope=CHAIN_SCOPE,
        algorithm=HASH_ALGORITHM,
        checked_through_sequence=checked_through,
        chain_head_sequence=0 if head is None else int(head.sequence),
        chain_head_matches=head_matches,
        first_invalid_sequence=sequence,
        reason=reason,
        event_count=event_count,
    )


def verify_chain(session: Session) -> ChainVerification:
    """Recompute the chain. Does not update rows or the chain head."""
    events = (
        session.query(ActivityEventRecord).order_by(ActivityEventRecord.sequence.asc()).all()
    )
    head = session.get(AuditChainHead, CHAIN_HEAD_ID)
    count = len(events)
    if head is None:
        return _invalid(
            sequence=None,
            reason="missing_chain_head",
            checked_through=0,
            head=None,
            event_count=count,
        )

    previous_hash = GENESIS_PREV_HASH
    previous_sequence = 0
    checked_through = 0
    for event in events:
        # A missing row leaves a sequence hole even when the next hash still
        # names the deleted predecessor. Report the hole first.
        if int(event.sequence) != previous_sequence + 1:
            return _invalid(
                sequence=int(event.sequence),
                reason="sequence_gap",
                checked_through=checked_through,
                head=head,
                event_count=count,
            )
        if event.prev_hash != previous_hash:
            reason = "invalid_genesis" if previous_sequence == 0 else "previous_hash_mismatch"
            return _invalid(
                sequence=int(event.sequence),
                reason=reason,
                checked_through=checked_through,
                head=head,
                event_count=count,
            )
        if not event.event_hash:
            return _invalid(
                sequence=int(event.sequence),
                reason="missing_event_hash",
                checked_through=checked_through,
                head=head,
                event_count=count,
            )
        try:
            recomputed = event_digest(event)
        except ValueError:
            return _invalid(
                sequence=int(event.sequence),
                reason="payload_hash_mismatch",
                checked_through=checked_through,
                head=head,
                event_count=count,
            )
        if recomputed != event.event_hash:
            return _invalid(
                sequence=int(event.sequence),
                reason="payload_hash_mismatch",
                checked_through=checked_through,
                head=head,
                event_count=count,
            )
        previous_hash = event.event_hash
        previous_sequence = int(event.sequence)
        checked_through = previous_sequence

    head_matches = int(head.sequence) == previous_sequence and head.event_hash == previous_hash
    if not head_matches:
        return _invalid(
            sequence=previous_sequence or None,
            reason="chain_head_mismatch",
            checked_through=checked_through,
            head=head,
            event_count=count,
            head_matches=False,
        )
    return ChainVerification(
        valid=True,
        scope=CHAIN_SCOPE,
        algorithm=HASH_ALGORITHM,
        checked_through_sequence=checked_through,
        chain_head_sequence=int(head.sequence),
        chain_head_matches=True,
        first_invalid_sequence=None,
        reason=None,
        event_count=count,
    )


def ensure_audit_chain(engine: Engine) -> None:
    """Idempotent startup: default empty roles, hash a trailing unchained suffix, set the tip.

    Rows that already have ``event_hash`` are not rewritten. A hashed prefix that
    does not already verify stops the backfill; holes are not filled and the
    verifier is left to report them. Filling null hashes on a pre-migration
    suffix is the retrospective baseline, not a repair.
    """
    from sqlalchemy.orm import Session as SessionClass

    with SessionClass(engine) as session:
        session.execute(
            text("UPDATE users SET role = 'researcher' WHERE role IS NULL OR trim(role) = ''")
        )
        head = session.get(AuditChainHead, CHAIN_HEAD_ID)
        if head is None:
            head = AuditChainHead(id=CHAIN_HEAD_ID, sequence=0, event_hash=GENESIS_PREV_HASH)
            session.add(head)
            session.flush()

        events = (
            session.query(ActivityEventRecord)
            .order_by(ActivityEventRecord.sequence.asc())
            .all()
        )
        previous = GENESIS_PREV_HASH
        expected = 1
        split = 0
        prefix_ok = True
        for event in events:
            if not event.event_hash:
                break
            if event.prev_hash != previous or int(event.sequence) != expected:
                prefix_ok = False
                logger.warning(
                    "audit_backfill_prefix_invalid", extra={"status": str(event.sequence)}
                )
                break
            previous = event.event_hash
            expected = int(event.sequence) + 1
            split += 1

        last_chained: ActivityEventRecord | None = events[split - 1] if split else None
        if prefix_ok:
            for event in events[split:]:
                if int(event.sequence) != expected:
                    logger.warning("audit_backfill_gap", extra={"status": str(event.sequence)})
                    break
                if not event.actor_role:
                    event.actor_role = UNRECORDED_ROLE
                if not event.outcome:
                    event.outcome = "recorded"
                event.prev_hash = previous
                event.event_hash = event_digest(event)
                previous = event.event_hash
                expected = int(event.sequence) + 1
                last_chained = event

        if last_chained is not None and int(head.sequence) < int(last_chained.sequence):
            head.sequence = int(last_chained.sequence)
            head.event_hash = last_chained.event_hash
        session.flush()
        session.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_activity_events_prev_hash "
                "ON activity_events(prev_hash)"
            )
        )
        session.commit()
