"""/api/v1/auth — account and session endpoints.

These endpoints handle account metadata only (name, email, credentials).
They never read, return or forward medical images or results.
"""

from __future__ import annotations

from urllib.parse import urlencode

from fastapi import APIRouter, BackgroundTasks, Depends, Request, Response

from app.auth.dependencies import (
    CurrentSession,
    AuthRateLimits,
    client_ip,
    enforce_rate_limit,
    get_auth_service,
    get_current_session,
    get_current_session_csrf,
    get_rate_limits,
    require_trusted_origin,
)
from app.auth.email import build_email_sender, deliver, password_reset_message
from app.auth.schemas import (
    AuthSessionResponse,
    ChangePasswordRequest,
    ForgotPasswordRequest,
    LoginRequest,
    MessageResponse,
    ResetPasswordRequest,
    SignupRequest,
    UpdateProfileRequest,
    UserPublic,
)
from app.auth.security import csrf_token_for
from app.auth.service import AuthService, IssuedSession, to_public
from app.core.config import Settings, get_settings

router = APIRouter(
    prefix="/auth", tags=["auth"], dependencies=[Depends(require_trusted_origin)]
)

FORGOT_PASSWORD_MESSAGE = (
    "If an account exists for this email, a password reset link has been sent."
)


def _no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"


def _set_session_cookie(response: Response, settings: Settings, issued: IssuedSession) -> None:
    max_age = None
    if issued.record.remember:
        max_age = settings.session_remember_days * 24 * 60 * 60
    response.set_cookie(
        key=settings.session_cookie_name,
        value=issued.token,
        max_age=max_age,  # None → browser-session cookie
        path="/api",
        domain=settings.cookie_domain or None,
        secure=settings.session_cookie_secure,
        httponly=True,
        samesite=settings.cookie_samesite,  # type: ignore[arg-type]
    )


def _clear_session_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        key=settings.session_cookie_name,
        path="/api",
        domain=settings.cookie_domain or None,
        secure=settings.session_cookie_secure,
        httponly=True,
        samesite=settings.cookie_samesite,  # type: ignore[arg-type]
    )


def _session_body(settings: Settings, issued_or_record, user) -> AuthSessionResponse:
    record = getattr(issued_or_record, "record", issued_or_record)
    return AuthSessionResponse(
        user=to_public(user),
        csrf_token=csrf_token_for(settings, record.token_hash),
        session_expires_at=record.expires_at,
    )


@router.post("/signup", response_model=AuthSessionResponse, status_code=201)
def signup(
    payload: SignupRequest,
    request: Request,
    response: Response,
    service: AuthService = Depends(get_auth_service),
    settings: Settings = Depends(get_settings),
    limits: AuthRateLimits = Depends(get_rate_limits),
) -> AuthSessionResponse:
    """Create an account and sign it in (a browser-session cookie)."""
    enforce_rate_limit(limits.signup_ip, client_ip(request))
    user = service.signup(
        full_name=payload.full_name, email=payload.email, password=payload.password
    )
    user.last_login_at = user.created_at
    issued = service.create_session(user, remember=False)
    _set_session_cookie(response, settings, issued)
    _no_store(response)
    return _session_body(settings, issued, user)


@router.post("/login", response_model=AuthSessionResponse)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    service: AuthService = Depends(get_auth_service),
    settings: Settings = Depends(get_settings),
    limits: AuthRateLimits = Depends(get_rate_limits),
) -> AuthSessionResponse:
    enforce_rate_limit(limits.login_ip, client_ip(request))
    enforce_rate_limit(limits.login_email, payload.email)
    user = service.authenticate(payload.email, payload.password)
    limits.login_email.reset(payload.email)
    # A pre-existing session cookie in this browser is replaced, never reused
    # (no session fixation).
    service.revoke_session(request.cookies.get(settings.session_cookie_name))
    issued = service.create_session(user, remember=payload.remember_me)
    _set_session_cookie(response, settings, issued)
    _no_store(response)
    return _session_body(settings, issued, user)


@router.post("/logout", status_code=204)
def logout(
    request: Request,
    response: Response,
    service: AuthService = Depends(get_auth_service),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Delete this browser's server-side session and clear the cookie.

    CSRF-checked whenever a live session exists; with no live session there is
    nothing to protect and the cookie is simply cleared.
    """
    token = request.cookies.get(settings.session_cookie_name)
    resolved = service.resolve_session(token)
    if resolved is not None:
        # Re-run the CSRF gate against the resolved session.
        get_current_session_csrf(
            request, CurrentSession(user=resolved[1], session=resolved[0]), settings
        )
        service.revoke_session(token)
    out = Response(status_code=204)
    _clear_session_cookie(out, settings)
    _no_store(out)
    return out


@router.get("/me", response_model=AuthSessionResponse)
def me(
    response: Response,
    current: CurrentSession = Depends(get_current_session),
    settings: Settings = Depends(get_settings),
) -> AuthSessionResponse:
    """The signed-in user and this session's CSRF token. 401 when signed out."""
    _no_store(response)
    return _session_body(settings, current.session, current.user)


@router.patch("/me", response_model=UserPublic)
def update_me(
    payload: UpdateProfileRequest,
    response: Response,
    current: CurrentSession = Depends(get_current_session_csrf),
    service: AuthService = Depends(get_auth_service),
) -> UserPublic:
    _no_store(response)
    return to_public(service.update_profile(current.user, full_name=payload.full_name))


@router.post("/refresh", response_model=AuthSessionResponse)
def refresh(
    response: Response,
    current: CurrentSession = Depends(get_current_session),
    service: AuthService = Depends(get_auth_service),
    settings: Settings = Depends(get_settings),
) -> AuthSessionResponse:
    """Rotate the session token of a live session and return a fresh CSRF
    token. An expired session is not revivable: the client must sign in."""
    issued = service.rotate_session(current.session)
    _set_session_cookie(response, settings, issued)
    _no_store(response)
    return _session_body(settings, issued, current.user)


@router.post("/change-password", response_model=AuthSessionResponse)
def change_password(
    payload: ChangePasswordRequest,
    response: Response,
    current: CurrentSession = Depends(get_current_session_csrf),
    service: AuthService = Depends(get_auth_service),
    settings: Settings = Depends(get_settings),
) -> AuthSessionResponse:
    """Change password; signs out every other session and rotates this one."""
    service.change_password(
        current.user,
        current_password=payload.current_password,
        new_password=payload.new_password,
        keep_session_id=current.session.id,
    )
    issued = service.rotate_session(current.session)
    _set_session_cookie(response, settings, issued)
    _no_store(response)
    return _session_body(settings, issued, current.user)


@router.post("/forgot-password", response_model=MessageResponse, status_code=202)
def forgot_password(
    payload: ForgotPasswordRequest,
    request: Request,
    background: BackgroundTasks,
    service: AuthService = Depends(get_auth_service),
    settings: Settings = Depends(get_settings),
    limits: AuthRateLimits = Depends(get_rate_limits),
) -> MessageResponse:
    """Always answers identically, whether or not the account exists.

    Email is sent after the response, so response time does not reveal
    whether a message was sent.
    """
    enforce_rate_limit(limits.reset_ip, client_ip(request))
    # Per-address limit is applied silently: exceeding it must not reveal
    # anything the generic answer does not.
    if limits.reset_email.allow(payload.email):
        issued = service.create_reset_token(payload.email)
        if issued is not None:
            user, token = issued
            message = password_reset_message(
                settings,
                to_email=user.email,
                full_name=user.full_name,
                reset_url=_reset_url(settings, token),
            )
            background.add_task(deliver, build_email_sender(settings), message)
    return MessageResponse(message=FORGOT_PASSWORD_MESSAGE)


@router.post("/reset-password", response_model=MessageResponse)
def reset_password(
    payload: ResetPasswordRequest,
    request: Request,
    service: AuthService = Depends(get_auth_service),
    limits: AuthRateLimits = Depends(get_rate_limits),
) -> MessageResponse:
    enforce_rate_limit(limits.reset_ip, client_ip(request))
    service.reset_password(payload.token, payload.password)
    return MessageResponse(message="Your password has been reset. Sign in with your new password.")


def _reset_url(settings: Settings, token: str) -> str:
    base = (settings.frontend_origin or "").strip().rstrip("/")
    if not base:
        origins = settings.cors_origin_list
        base = origins[0] if origins else "http://localhost:3000"
    return f"{base}/reset-password?{urlencode({'token': token})}"

