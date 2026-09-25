"""FastAPI dependencies that authenticate and authorize requests.

`get_current_user` is the single gate for every medical-data endpoint: it
requires a live session cookie and, for state-changing methods, a valid
X-CSRF-Token and an allowed Origin.
"""

from __future__ import annotations

import re
from collections.abc import Generator
from dataclasses import dataclass

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.auth.models import AuthSession, User
from app.auth.security import csrf_matches
from app.auth.service import AUTH_REQUIRED, CSRF_FAILED, ORIGIN_REJECTED, RATE_LIMITED, AuthService
from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.rate_limit import SlidingWindowLimiter
from app.db.session import get_session

CSRF_HEADER = "X-CSRF-Token"
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_WINDOW_SECONDS = 15 * 60


@dataclass
class CurrentSession:
    user: User
    session: AuthSession


class AuthRateLimits:
    """Process-local limiters, one set per application instance."""

    def __init__(self, settings: Settings) -> None:
        self.login_ip = SlidingWindowLimiter(settings.login_attempts_per_window * 3, _WINDOW_SECONDS)
        self.login_email = SlidingWindowLimiter(settings.login_attempts_per_window, _WINDOW_SECONDS)
        self.reset_ip = SlidingWindowLimiter(
            settings.password_reset_requests_per_window * 3, _WINDOW_SECONDS
        )
        self.reset_email = SlidingWindowLimiter(
            settings.password_reset_requests_per_window, _WINDOW_SECONDS
        )
        self.signup_ip = SlidingWindowLimiter(settings.signups_per_hour, 60 * 60)


def client_ip(request: Request) -> str:
    # uvicorn --proxy-headers rewrites request.client from X-Forwarded-For.
    return request.client.host if request.client else "unknown"


def enforce_rate_limit(limiter: SlidingWindowLimiter, key: str) -> None:
    if not limiter.allow(key):
        raise AppError(
            RATE_LIMITED, "Too many attempts. Please wait a few minutes and try again.", 429
        )


def get_rate_limits(request: Request) -> AuthRateLimits:
    return request.app.state.auth_rate_limits


def get_auth_service(
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> Generator[AuthService, None, None]:
    yield AuthService(session, settings)


def origin_allowed(settings: Settings, origin: str) -> bool:
    origin = origin.rstrip("/")
    if origin in settings.cors_origin_list:
        return True
    return bool(settings.cors_origin_regex and re.fullmatch(settings.cors_origin_regex, origin))


def require_trusted_origin(
    request: Request, settings: Settings = Depends(get_settings)
) -> None:
    """Reject state-changing requests sent by a page on a foreign origin.

    Browsers always send Origin on cross-origin POST/PUT/PATCH/DELETE. A
    missing header means a same-origin request or a non-browser client, which
    CSRF cannot target. An opaque "null" origin (sandboxed frame, file://)
    is rejected.
    """
    if request.method in _SAFE_METHODS:
        return
    origin = request.headers.get("origin")
    if not origin:
        return
    same_origin = origin.rstrip("/") == str(request.base_url).rstrip("/")
    if not same_origin and not origin_allowed(settings, origin):
        raise AppError(ORIGIN_REJECTED, "Request origin is not allowed.", 403)


def _unauthenticated() -> AppError:
    return AppError(AUTH_REQUIRED, "Sign in to continue.", 401)


def get_current_session(
    request: Request,
    service: AuthService = Depends(get_auth_service),
    settings: Settings = Depends(get_settings),
    _origin: None = Depends(require_trusted_origin),
) -> CurrentSession:
    """Authenticated session, without the CSRF check (used by /auth/me and
    /auth/refresh so a client with a stale CSRF token can recover)."""
    resolved = service.resolve_session(request.cookies.get(settings.session_cookie_name))
    if resolved is None:
        raise _unauthenticated()
    record, user = resolved
    request.state.user_id = user.id
    return CurrentSession(user=user, session=record)


def get_current_session_csrf(
    request: Request,
    current: CurrentSession = Depends(get_current_session),
    settings: Settings = Depends(get_settings),
) -> CurrentSession:
    if request.method not in _SAFE_METHODS and not csrf_matches(
        settings, current.session.token_hash, request.headers.get(CSRF_HEADER)
    ):
        raise AppError(CSRF_FAILED, "Security token missing or expired. Refresh and try again.", 403)
    return current


def get_current_user(current: CurrentSession = Depends(get_current_session_csrf)) -> User:
    return current.user
