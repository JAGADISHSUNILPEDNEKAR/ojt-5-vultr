"""Account, session and password-reset logic.

Sessions are server-side rows. The browser holds only an opaque random token
(HttpOnly cookie); logout, password change and password reset delete rows, so
a stolen or old cookie stops working immediately rather than at some future
expiry.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth.models import AuthSession, PasswordResetToken, User
from app.auth.roles import DEFAULT_ROLE, is_assignable_role
from app.auth.schemas import UserPublic
from app.core.constants import ErrorCode
from app.auth.security import (
    as_utc,
    burn_password_check,
    hash_password,
    new_token,
    password_needs_rehash,
    token_digest,
    utcnow,
    verify_password,
)
from app.core.config import Settings
from app.core.errors import AppError

logger = logging.getLogger(__name__)

# Error codes surfaced to clients.
AUTH_REQUIRED = "AUTH_REQUIRED"
INVALID_CREDENTIALS = "INVALID_CREDENTIALS"
EMAIL_TAKEN = "EMAIL_TAKEN"
CSRF_FAILED = "CSRF_FAILED"
ORIGIN_REJECTED = "ORIGIN_REJECTED"
RATE_LIMITED = "RATE_LIMITED"
RESET_TOKEN_INVALID = "RESET_TOKEN_INVALID"

_INVALID_CREDENTIALS_MESSAGE = "Invalid email or password."
_LAST_SEEN_RESOLUTION = timedelta(seconds=60)


@dataclass
class IssuedSession:
    record: AuthSession
    token: str  # plaintext; goes into the cookie and nowhere else


def to_public(user: User) -> UserPublic:
    return UserPublic(
        id=user.id,
        full_name=user.full_name,
        email=user.email,
        role=user.role,
        created_at=user.created_at,
        last_login_at=user.last_login_at,
    )


class AuthService:
    def __init__(self, session: Session, settings: Settings) -> None:
        self.db = session
        self.settings = settings

    # ── Accounts ─────────────────────────────────────────────────────────────

    def get_user_by_email(self, email: str) -> User | None:
        return self.db.scalar(select(User).where(User.email == email.strip().lower()))

    def signup(self, *, full_name: str, email: str, password: str) -> User:
        if self.get_user_by_email(email) is not None:
            raise AppError(EMAIL_TAKEN, "An account with this email already exists.", 409)
        now = utcnow()
        user = User(
            full_name=full_name,
            email=email,
            password_hash=hash_password(password),
            role=DEFAULT_ROLE.value,
            is_active=True,
            created_at=now,
            updated_at=now,
        )
        self.db.add(user)
        try:
            self.db.flush()
        except IntegrityError:
            # Concurrent signup for the same address.
            self.db.rollback()
            raise AppError(EMAIL_TAKEN, "An account with this email already exists.", 409) from None
        logger.info("user_signed_up", extra={"user_id": user.id})
        return user

    def authenticate(self, email: str, password: str) -> User:
        """Same error, and the same Argon2 cost, for an unknown account, a
        wrong password and a disabled account."""
        user = self.get_user_by_email(email)
        if user is None:
            burn_password_check(password)
            logger.info("login_failed", extra={"reason": "invalid_credentials"})
            raise AppError(INVALID_CREDENTIALS, _INVALID_CREDENTIALS_MESSAGE, 401)
        if not verify_password(user.password_hash, password) or not user.is_active:
            logger.info("login_failed", extra={"reason": "invalid_credentials", "user_id": user.id})
            raise AppError(INVALID_CREDENTIALS, _INVALID_CREDENTIALS_MESSAGE, 401)
        if password_needs_rehash(user.password_hash):
            user.password_hash = hash_password(password)
        user.last_login_at = utcnow()
        self.db.flush()
        return user

    def update_profile(self, user: User, *, full_name: str) -> User:
        """Name only. Role is not a profile field."""
        user.full_name = full_name
        user.updated_at = utcnow()
        self.db.flush()
        return user

    def assign_role(self, user: User, role: str) -> User:
        """Operator path. Not mounted on any HTTP route.

        Self-service registration and profile updates cannot call this. There
        is no administrative account in this application, so exposing it as an
        API would be a public role-management mechanism this item does not add.
        """
        if not is_assignable_role(role):
            raise AppError(ErrorCode.INVALID_ROLE, "Unknown role.", 422)
        user.role = role
        user.updated_at = utcnow()
        self.db.flush()
        logger.info("role_assigned", extra={"user_id": user.id, "status": role})
        return user

    def change_password(
        self, user: User, *, current_password: str, new_password: str, keep_session_id: str
    ) -> None:
        if not verify_password(user.password_hash, current_password):
            raise AppError(INVALID_CREDENTIALS, "Current password is incorrect.", 400)
        user.password_hash = hash_password(new_password)
        user.updated_at = utcnow()
        # Every other browser signed in to this account is signed out.
        self.db.execute(
            delete(AuthSession).where(
                AuthSession.user_id == user.id, AuthSession.id != keep_session_id
            )
        )
        self.db.flush()
        logger.info("password_changed", extra={"user_id": user.id})

    # ── Sessions ─────────────────────────────────────────────────────────────

    def _session_lifetime(self, remember: bool) -> timedelta:
        if remember:
            return timedelta(days=self.settings.session_remember_days)
        return timedelta(hours=self.settings.session_ttl_hours)

    def create_session(self, user: User, *, remember: bool) -> IssuedSession:
        now = utcnow()
        # Housekeeping: drop this user's dead sessions.
        self.db.execute(
            delete(AuthSession).where(AuthSession.user_id == user.id, AuthSession.expires_at < now)
        )
        token = new_token()
        record = AuthSession(
            user_id=user.id,
            token_hash=token_digest(token),
            remember=remember,
            created_at=now,
            last_seen_at=now,
            expires_at=now + self._session_lifetime(remember),
        )
        self.db.add(record)
        self.db.flush()
        return IssuedSession(record=record, token=token)

    def _is_expired(self, record: AuthSession, now: datetime) -> bool:
        if as_utc(record.expires_at) <= now:
            return True
        # Remember-me sessions persist across browser restarts for their full
        # lifetime; ordinary sessions also end after a period of inactivity.
        if not record.remember:
            idle = timedelta(minutes=self.settings.session_idle_minutes)
            if as_utc(record.last_seen_at) + idle <= now:
                return True
        return False

    def resolve_session(self, token: str | None) -> tuple[AuthSession, User] | None:
        if not token or len(token) > 256:
            return None
        record = self.db.scalar(
            select(AuthSession).where(AuthSession.token_hash == token_digest(token))
        )
        if record is None:
            return None
        now = utcnow()
        user = record.user
        if self._is_expired(record, now) or user is None or not user.is_active:
            self.db.delete(record)
            self.db.flush()
            return None
        if now - as_utc(record.last_seen_at) >= _LAST_SEEN_RESOLUTION:
            record.last_seen_at = now
            self.db.flush()
        return record, user

    def rotate_session(self, record: AuthSession) -> IssuedSession:
        """Replace the session token (same lifetime) and refresh idle time."""
        token = new_token()
        record.token_hash = token_digest(token)
        record.last_seen_at = utcnow()
        self.db.flush()
        return IssuedSession(record=record, token=token)

    def revoke_session(self, token: str | None) -> None:
        if not token:
            return
        self.db.execute(delete(AuthSession).where(AuthSession.token_hash == token_digest(token)))
        self.db.flush()

    # ── Password reset ───────────────────────────────────────────────────────

    def create_reset_token(self, email: str) -> tuple[User, str] | None:
        """Returns None for unknown/disabled accounts; the caller answers the
        client identically either way."""
        user = self.get_user_by_email(email)
        if user is None or not user.is_active:
            return None
        now = utcnow()
        # A new request supersedes any link sent earlier.
        self.db.execute(
            delete(PasswordResetToken).where(
                PasswordResetToken.user_id == user.id, PasswordResetToken.used_at.is_(None)
            )
        )
        token = new_token()
        self.db.add(
            PasswordResetToken(
                user_id=user.id,
                token_hash=token_digest(token),
                created_at=now,
                expires_at=now + timedelta(minutes=self.settings.password_reset_ttl_minutes),
            )
        )
        self.db.flush()
        logger.info("password_reset_requested", extra={"user_id": user.id})
        return user, token

    def reset_password(self, token: str, new_password: str) -> User:
        invalid = AppError(
            RESET_TOKEN_INVALID,
            "This password reset link is invalid or has expired. Request a new one.",
            400,
        )
        record = self.db.scalar(
            select(PasswordResetToken).where(PasswordResetToken.token_hash == token_digest(token))
        )
        now = utcnow()
        if record is None or record.used_at is not None or as_utc(record.expires_at) <= now:
            raise invalid
        user = self.db.get(User, record.user_id)
        if user is None or not user.is_active:
            raise invalid
        record.used_at = now
        user.password_hash = hash_password(new_password)
        user.updated_at = now
        # Whoever may have had access is signed out everywhere.
        self.db.execute(delete(AuthSession).where(AuthSession.user_id == user.id))
        self.db.flush()
        logger.info("password_reset_completed", extra={"user_id": user.id})
        return user
