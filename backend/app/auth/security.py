"""Credential primitives: password hashing, opaque tokens, CSRF tokens.

Nothing here logs or returns a secret. Callers receive a plaintext token
exactly once (to set a cookie or build an email link) and persist only its
digest.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
from datetime import datetime, timezone

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.core.config import Settings

logger = logging.getLogger(__name__)

# argon2-cffi defaults are Argon2id with RFC 9106 "low memory" parameters
# (t=3, m=64 MiB, p=4).
_hasher = PasswordHasher()

PASSWORD_MIN_LENGTH = 8
# Bounded so a multi-megabyte "password" cannot be used to burn CPU/memory.
PASSWORD_MAX_LENGTH = 128
PASSWORD_POLICY_MESSAGE = (
    f"Password must be {PASSWORD_MIN_LENGTH}-{PASSWORD_MAX_LENGTH} characters and include "
    "at least three of: lowercase letters, uppercase letters, numbers, special characters."
)

# Verified against when the email is unknown, so a login for a nonexistent
# account costs the same Argon2 work as one for a real account.
_DUMMY_HASH = _hasher.hash(secrets.token_urlsafe(32))

# Generated once per process when AUTH_SECRET is unset (development only;
# production refuses to start without it). CSRF tokens then change on
# restart, which the frontend recovers from by re-reading /auth/me.
_EPHEMERAL_SECRET = secrets.token_bytes(32)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def as_utc(value: datetime) -> datetime:
    """SQLite returns naive datetimes even for timezone-aware columns."""
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


# ── Passwords ────────────────────────────────────────────────────────────────


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str | None, password: str) -> bool:
    try:
        return _hasher.verify(password_hash or _DUMMY_HASH, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def burn_password_check(password: str) -> None:
    """Spend one verification's worth of time for an unknown account."""
    verify_password(None, password)


def password_needs_rehash(password_hash: str) -> bool:
    try:
        return _hasher.check_needs_rehash(password_hash)
    except InvalidHashError:
        return False


def password_policy_violation(password: str) -> str | None:
    if not (PASSWORD_MIN_LENGTH <= len(password) <= PASSWORD_MAX_LENGTH):
        return PASSWORD_POLICY_MESSAGE
    classes = sum(
        bool(re.search(pattern, password))
        for pattern in (r"[a-z]", r"[A-Z]", r"[0-9]", r"[^A-Za-z0-9]")
    )
    if classes < 3:
        return PASSWORD_POLICY_MESSAGE
    return None


# ── Opaque tokens (sessions, password reset) ────────────────────────────────


def new_token() -> str:
    """256 bits from the OS CSPRNG, URL-safe."""
    return secrets.token_urlsafe(32)


def token_digest(token: str) -> str:
    """Storage form of a token. Plain SHA-256 is sufficient: the input is a
    256-bit random value, not a guessable secret."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# ── CSRF ─────────────────────────────────────────────────────────────────────


def _secret_bytes(settings: Settings) -> bytes:
    if settings.auth_secret and settings.auth_secret.get_secret_value():
        return settings.auth_secret.get_secret_value().encode("utf-8")
    return _EPHEMERAL_SECRET


def csrf_token_for(settings: Settings, session_token_hash: str) -> str:
    """Deterministic per-session CSRF token.

    The frontend receives it in the body of /auth/login, /auth/me and
    /auth/refresh, keeps it in memory, and echoes it in X-CSRF-Token on every
    state-changing request. A cross-site attacker can make the browser send
    the session cookie but cannot read this value.
    """
    return hmac.new(
        _secret_bytes(settings), f"csrf:{session_token_hash}".encode("utf-8"), hashlib.sha256
    ).hexdigest()


def csrf_matches(settings: Settings, session_token_hash: str, presented: str | None) -> bool:
    if not presented:
        return False
    return hmac.compare_digest(csrf_token_for(settings, session_token_hash), presented)
