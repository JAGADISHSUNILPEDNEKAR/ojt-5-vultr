"""Authentication: signup, login, logout, sessions, CSRF, password reset."""

from __future__ import annotations

import email
import logging
import re
from datetime import timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.auth.models import AuthSession, PasswordResetToken, User
from app.auth.security import token_digest, utcnow
from app.core.config import Settings, get_settings
from app.db.session import SessionLocal
from tests.conftest import TEST_PASSWORD, authenticate, signup

NEW_PASSWORD = "Brand-New-Pass-42"


def _login(client: TestClient, email_addr: str, password: str, **extra):
    return client.post(
        "/api/v1/auth/login", json={"email": email_addr, "password": password, **extra}
    )


def _set_cookie_header(response) -> str:
    return response.headers.get("set-cookie", "")


def _fields(response) -> dict[str, str]:
    return {item["field"]: item["message"] for item in response.json().get("fields", [])}


def _latest_reset_token(tmp_path: Path) -> str:
    outbox = sorted((tmp_path / "outbox").glob("*.eml"))
    assert outbox, "no email written to the development outbox"
    message = email.message_from_bytes(outbox[-1].read_bytes())
    body = message.get_payload(decode=True).decode()
    url = re.search(r"https?://\S+/reset-password\?\S+", body).group(0)
    return parse_qs(urlparse(url).query)["token"][0]


def _signup_payload(**overrides):
    payload = {
        "full_name": "Ada Lovelace",
        "email": "ada@example.com",
        "password": TEST_PASSWORD,
        "confirm_password": TEST_PASSWORD,
        "acknowledged_research_use": True,
    }
    payload.update(overrides)
    return payload


# ── Signup ───────────────────────────────────────────────────────────────────


def test_signup_creates_account_hashes_password_and_signs_in(anon_client: TestClient) -> None:
    response = anon_client.post("/api/v1/auth/signup", json=_signup_payload())
    assert response.status_code == 201
    body = response.json()
    assert body["user"]["email"] == "ada@example.com"
    assert body["user"]["full_name"] == "Ada Lovelace"
    assert body["csrf_token"]
    assert "password" not in response.text
    assert "password_hash" not in body["user"]

    cookie = _set_cookie_header(response)
    assert "mts_session=" in cookie
    assert "HttpOnly" in cookie
    assert "samesite=lax" in cookie.lower()
    assert "Path=/api" in cookie
    assert response.headers["cache-control"] == "no-store"

    with SessionLocal() as db:
        user = db.query(User).filter_by(email="ada@example.com").one()
        assert user.password_hash.startswith("$argon2id$")
        assert TEST_PASSWORD not in user.password_hash
        session = db.query(AuthSession).filter_by(user_id=user.id).one()
        # Only the token digest is stored, never the cookie value itself.
        raw_cookie = anon_client.cookies.get("mts_session")
        assert session.token_hash == token_digest(raw_cookie)
        assert raw_cookie not in session.token_hash

    assert anon_client.get("/api/v1/auth/me").status_code == 200


def test_signup_duplicate_email_is_rejected_case_insensitively(anon_client: TestClient) -> None:
    assert anon_client.post("/api/v1/auth/signup", json=_signup_payload()).status_code == 201
    anon_client.cookies.clear()
    response = anon_client.post(
        "/api/v1/auth/signup", json=_signup_payload(email="  ADA@Example.com ")
    )
    assert response.status_code == 409
    assert response.json()["error"] == "EMAIL_TAKEN"


@pytest.mark.parametrize("bad", ["not-an-email", "a@b", "ada@", "@example.com", ""])
def test_signup_rejects_invalid_email(anon_client: TestClient, bad: str) -> None:
    response = anon_client.post("/api/v1/auth/signup", json=_signup_payload(email=bad))
    assert response.status_code == 422
    assert "email" in _fields(response)


@pytest.mark.parametrize(
    "weak",
    ["short1!", "alllowercase", "ALLUPPERCASE1", "lowercase123", "x" * 129 + "A1!"],
)
def test_signup_rejects_weak_password(anon_client: TestClient, weak: str) -> None:
    response = anon_client.post(
        "/api/v1/auth/signup", json=_signup_payload(password=weak, confirm_password=weak)
    )
    assert response.status_code == 422
    assert "password" in _fields(response)
    # The rejected password is never reflected back.
    assert weak not in response.text


def test_signup_rejects_password_mismatch(anon_client: TestClient) -> None:
    response = anon_client.post(
        "/api/v1/auth/signup", json=_signup_payload(confirm_password="Different-Pass-1")
    )
    assert response.status_code == 422
    assert "Passwords do not match." in _fields(response).values()


def test_signup_requires_research_use_acknowledgement(anon_client: TestClient) -> None:
    response = anon_client.post(
        "/api/v1/auth/signup", json=_signup_payload(acknowledged_research_use=False)
    )
    assert response.status_code == 422
    assert "acknowledged_research_use" in _fields(response)


def test_signup_rejects_unknown_fields(anon_client: TestClient) -> None:
    response = anon_client.post("/api/v1/auth/signup", json=_signup_payload(is_active=False))
    assert response.status_code == 422


# ── Login ────────────────────────────────────────────────────────────────────


def test_login_succeeds_and_sets_browser_session_cookie(anon_client: TestClient) -> None:
    signup(anon_client, email="ada@example.com")
    anon_client.cookies.clear()
    response = _login(anon_client, "ADA@example.com", TEST_PASSWORD)
    assert response.status_code == 200
    body = response.json()
    assert body["user"]["email"] == "ada@example.com"
    assert body["user"]["last_login_at"] is not None
    assert "password_hash" not in response.text
    cookie = _set_cookie_header(response)
    assert "HttpOnly" in cookie
    assert "Max-Age" not in cookie  # ends with the browser session
    assert anon_client.get("/api/v1/auth/me").json()["user"]["email"] == "ada@example.com"


def test_login_remember_me_sets_persistent_cookie(anon_client: TestClient) -> None:
    signup(anon_client, email="ada@example.com")
    anon_client.cookies.clear()
    response = _login(anon_client, "ada@example.com", TEST_PASSWORD, remember_me=True)
    assert response.status_code == 200
    assert f"Max-Age={14 * 24 * 3600}" in _set_cookie_header(response)


def test_login_wrong_password_and_unknown_account_are_indistinguishable(
    anon_client: TestClient,
) -> None:
    signup(anon_client, email="ada@example.com")
    anon_client.cookies.clear()
    wrong = _login(anon_client, "ada@example.com", "Wrong-Password-1")
    unknown = _login(anon_client, "nobody@example.com", "Wrong-Password-1")
    malformed = _login(anon_client, "not-an-email", "Wrong-Password-1")
    for response in (wrong, unknown, malformed):
        assert response.status_code == 401
        assert response.json()["error"] == "INVALID_CREDENTIALS"
        assert response.json()["detail"] == "Invalid email or password."
        assert "mts_session" not in _set_cookie_header(response)
    assert anon_client.get("/api/v1/auth/me").status_code == 401


def test_login_disabled_account_gets_generic_error(anon_client: TestClient) -> None:
    signup(anon_client, email="ada@example.com")
    anon_client.cookies.clear()
    with SessionLocal() as db:
        db.query(User).filter_by(email="ada@example.com").update({"is_active": False})
        db.commit()
    response = _login(anon_client, "ada@example.com", TEST_PASSWORD)
    assert response.status_code == 401
    assert response.json()["error"] == "INVALID_CREDENTIALS"


def test_login_is_rate_limited_per_email(anon_client: TestClient) -> None:
    signup(anon_client, email="ada@example.com")
    anon_client.cookies.clear()
    limit = get_settings().login_attempts_per_window
    for _ in range(limit):
        assert _login(anon_client, "ada@example.com", "Wrong-Password-1").status_code == 401
    blocked = _login(anon_client, "ada@example.com", TEST_PASSWORD)
    assert blocked.status_code == 429
    assert blocked.json()["error"] == "RATE_LIMITED"


def test_login_replaces_an_existing_session(anon_client: TestClient) -> None:
    signup(anon_client, email="ada@example.com")
    first_cookie = anon_client.cookies.get("mts_session")
    assert _login(anon_client, "ada@example.com", TEST_PASSWORD).status_code == 200
    assert anon_client.cookies.get("mts_session") != first_cookie
    with SessionLocal() as db:
        assert db.query(AuthSession).filter_by(token_hash=token_digest(first_cookie)).count() == 0


# ── Session / me / logout / refresh ─────────────────────────────────────────


def test_me_requires_authentication(anon_client: TestClient) -> None:
    response = anon_client.get("/api/v1/auth/me")
    assert response.status_code == 401
    assert response.json()["error"] == "AUTH_REQUIRED"


def test_me_rejects_forged_cookie(anon_client: TestClient) -> None:
    anon_client.cookies.set("mts_session", "forged-token-value-000000000000", path="/api")
    assert anon_client.get("/api/v1/auth/me").status_code == 401


def test_me_returns_user_without_sensitive_fields(client: TestClient) -> None:
    response = client.get("/api/v1/auth/me")
    assert response.status_code == 200
    body = response.json()
    assert set(body["user"]) == {
        "id",
        "full_name",
        "email",
        "role",
        "created_at",
        "last_login_at",
    }
    assert body["csrf_token"] == client.headers["X-CSRF-Token"]
    assert response.headers["cache-control"] == "no-store"


def test_logout_invalidates_the_server_side_session(client: TestClient) -> None:
    stolen_cookie = client.cookies.get("mts_session")
    response = client.post("/api/v1/auth/logout")
    assert response.status_code == 204
    assert 'mts_session=""' in _set_cookie_header(response) or "Max-Age=0" in _set_cookie_header(
        response
    )
    assert client.get("/api/v1/auth/me").status_code == 401
    assert client.post("/api/v1/cases").status_code == 401

    # Replaying the old cookie value does not work: the row is gone.
    client.cookies.set("mts_session", stolen_cookie, path="/api")
    assert client.get("/api/v1/auth/me").status_code == 401


def test_logout_requires_csrf_token_for_a_live_session(client: TestClient) -> None:
    response = client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": "wrong"})
    assert response.status_code == 403
    assert client.get("/api/v1/auth/me").status_code == 200


def test_logout_without_session_is_harmless(anon_client: TestClient) -> None:
    assert anon_client.post("/api/v1/auth/logout").status_code == 204


def test_expired_session_is_rejected_and_deleted(client: TestClient) -> None:
    token_hash = token_digest(client.cookies.get("mts_session"))
    with SessionLocal() as db:
        db.query(AuthSession).filter_by(token_hash=token_hash).update(
            {"expires_at": utcnow() - timedelta(seconds=1)}
        )
        db.commit()
    assert client.get("/api/v1/auth/me").status_code == 401
    assert client.post("/api/v1/auth/refresh").status_code == 401
    with SessionLocal() as db:
        assert db.query(AuthSession).filter_by(token_hash=token_hash).count() == 0


def test_idle_session_expires_but_remember_me_survives_idle(anon_client: TestClient) -> None:
    signup(anon_client, email="ada@example.com")
    idle = timedelta(minutes=get_settings().session_idle_minutes + 1)
    with SessionLocal() as db:
        db.query(AuthSession).update({"last_seen_at": utcnow() - idle})
        db.commit()
    assert anon_client.get("/api/v1/auth/me").status_code == 401

    _login(anon_client, "ada@example.com", TEST_PASSWORD, remember_me=True)
    with SessionLocal() as db:
        db.query(AuthSession).update({"last_seen_at": utcnow() - idle})
        db.commit()
    assert anon_client.get("/api/v1/auth/me").status_code == 200


def test_refresh_rotates_the_session_token(client: TestClient) -> None:
    old_cookie = client.cookies.get("mts_session")
    response = client.post("/api/v1/auth/refresh")
    assert response.status_code == 200
    new_cookie = client.cookies.get("mts_session")
    assert new_cookie and new_cookie != old_cookie
    assert response.json()["csrf_token"] != client.headers["X-CSRF-Token"]

    client.headers["X-CSRF-Token"] = response.json()["csrf_token"]
    assert client.get("/api/v1/auth/me").status_code == 200
    client.cookies.set("mts_session", old_cookie, path="/api")
    assert client.get("/api/v1/auth/me").status_code == 401


def test_update_profile_name(client: TestClient) -> None:
    response = client.patch("/api/v1/auth/me", json={"full_name": "  Grace   Hopper "})
    assert response.status_code == 200
    assert response.json()["full_name"] == "Grace Hopper"
    assert client.get("/api/v1/auth/me").json()["user"]["full_name"] == "Grace Hopper"


def test_change_password_signs_out_other_sessions(app, client: TestClient) -> None:
    other = TestClient(app)
    assert _login(other, "researcher@example.com", TEST_PASSWORD).status_code == 200

    wrong = client.post(
        "/api/v1/auth/change-password",
        json={
            "current_password": "Not-The-Password-1",
            "new_password": NEW_PASSWORD,
            "confirm_password": NEW_PASSWORD,
        },
    )
    assert wrong.status_code == 400

    response = client.post(
        "/api/v1/auth/change-password",
        json={
            "current_password": TEST_PASSWORD,
            "new_password": NEW_PASSWORD,
            "confirm_password": NEW_PASSWORD,
        },
    )
    assert response.status_code == 200
    client.headers["X-CSRF-Token"] = response.json()["csrf_token"]
    assert client.get("/api/v1/auth/me").status_code == 200
    assert other.get("/api/v1/auth/me").status_code == 401
    other.cookies.clear()
    assert _login(other, "researcher@example.com", NEW_PASSWORD).status_code == 200


# ── CSRF and origin checks ───────────────────────────────────────────────────


def test_state_changing_request_without_csrf_token_is_rejected(client: TestClient) -> None:
    del client.headers["X-CSRF-Token"]
    response = client.post("/api/v1/cases")
    assert response.status_code == 403
    assert response.json()["error"] == "CSRF_FAILED"


def test_csrf_token_from_another_session_is_rejected(app, client: TestClient) -> None:
    other = TestClient(app)
    other_csrf = signup(other, email="other@example.com")["csrf_token"]
    client.headers["X-CSRF-Token"] = other_csrf
    assert client.post("/api/v1/cases").status_code == 403


def test_safe_requests_do_not_need_csrf(client: TestClient) -> None:
    del client.headers["X-CSRF-Token"]
    assert client.get("/api/v1/auth/me").status_code == 200
    assert client.get("/api/v1/jobs").status_code == 200


@pytest.mark.parametrize("origin", ["https://evil.example", "null", "https://other-app.vercel.app"])
def test_foreign_origin_cannot_change_state(client: TestClient, origin: str) -> None:
    response = client.post("/api/v1/cases", headers={"Origin": origin})
    assert response.status_code == 403
    assert response.json()["error"] == "ORIGIN_REJECTED"
    response = client.post(
        "/api/v1/auth/login",
        json={"email": "researcher@example.com", "password": TEST_PASSWORD},
        headers={"Origin": origin},
    )
    assert response.status_code == 403


def test_allowed_origin_can_change_state(client: TestClient) -> None:
    response = client.post("/api/v1/cases", headers={"Origin": "http://localhost:3000"})
    assert response.status_code == 201


def test_credentialed_cors_never_uses_wildcard(anon_client: TestClient) -> None:
    response = anon_client.options(
        "/api/v1/auth/login",
        headers={
            "Origin": "https://ojt-5-test.vercel.app",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type, X-CSRF-Token",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "https://ojt-5-test.vercel.app"
    assert response.headers["access-control-allow-credentials"] == "true"
    assert "x-csrf-token" in response.headers["access-control-allow-headers"].lower()

    foreign = anon_client.options(
        "/api/v1/auth/login",
        headers={"Origin": "https://attacker.vercel.app", "Access-Control-Request-Method": "POST"},
    )
    assert foreign.status_code == 400
    assert "access-control-allow-origin" not in foreign.headers


def test_frontend_origin_is_added_to_cors_allowlist(monkeypatch) -> None:
    monkeypatch.setenv("FRONTEND_ORIGIN", "https://workbench.example.org/")
    get_settings.cache_clear()
    assert "https://workbench.example.org" in get_settings().cors_origin_list


# ── Password reset ───────────────────────────────────────────────────────────


def test_forgot_password_does_not_reveal_whether_account_exists(
    anon_client: TestClient, tmp_path: Path
) -> None:
    signup(anon_client, email="ada@example.com")
    anon_client.cookies.clear()
    known = anon_client.post("/api/v1/auth/forgot-password", json={"email": "ada@example.com"})
    unknown = anon_client.post(
        "/api/v1/auth/forgot-password", json={"email": "nobody@example.com"}
    )
    assert known.status_code == unknown.status_code == 202
    assert known.json() == unknown.json() == {
        "message": "If an account exists for this email, a password reset link has been sent."
    }
    # Exactly one message was actually produced — for the real account.
    assert len(list((tmp_path / "outbox").glob("*.eml"))) == 1


def test_reset_link_is_never_logged(
    anon_client: TestClient, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    signup(anon_client, email="ada@example.com")
    with caplog.at_level(logging.DEBUG):
        anon_client.post("/api/v1/auth/forgot-password", json={"email": "ada@example.com"})
    token = _latest_reset_token(tmp_path)
    assert token not in caplog.text
    with SessionLocal() as db:
        stored = db.query(PasswordResetToken).one()
        assert stored.token_hash == token_digest(token)


def test_password_reset_updates_password_and_revokes_sessions(
    anon_client: TestClient, tmp_path: Path
) -> None:
    signup(anon_client, email="ada@example.com")
    assert anon_client.get("/api/v1/auth/me").status_code == 200
    anon_client.post("/api/v1/auth/forgot-password", json={"email": "ada@example.com"})
    token = _latest_reset_token(tmp_path)

    response = anon_client.post(
        "/api/v1/auth/reset-password",
        json={"token": token, "password": NEW_PASSWORD, "confirm_password": NEW_PASSWORD},
    )
    assert response.status_code == 200
    # The session that existed before the reset is gone.
    assert anon_client.get("/api/v1/auth/me").status_code == 401
    anon_client.cookies.clear()
    assert _login(anon_client, "ada@example.com", TEST_PASSWORD).status_code == 401
    assert _login(anon_client, "ada@example.com", NEW_PASSWORD).status_code == 200


def test_password_reset_token_is_single_use(anon_client: TestClient, tmp_path: Path) -> None:
    signup(anon_client, email="ada@example.com")
    anon_client.post("/api/v1/auth/forgot-password", json={"email": "ada@example.com"})
    token = _latest_reset_token(tmp_path)
    payload = {"token": token, "password": NEW_PASSWORD, "confirm_password": NEW_PASSWORD}
    assert anon_client.post("/api/v1/auth/reset-password", json=payload).status_code == 200
    again = {"token": token, "password": "Another-Pass-77", "confirm_password": "Another-Pass-77"}
    reused = anon_client.post("/api/v1/auth/reset-password", json=again)
    assert reused.status_code == 400
    assert reused.json()["error"] == "RESET_TOKEN_INVALID"
    anon_client.cookies.clear()
    assert _login(anon_client, "ada@example.com", NEW_PASSWORD).status_code == 200


def test_password_reset_token_expires(anon_client: TestClient, tmp_path: Path) -> None:
    signup(anon_client, email="ada@example.com")
    anon_client.post("/api/v1/auth/forgot-password", json={"email": "ada@example.com"})
    token = _latest_reset_token(tmp_path)
    with SessionLocal() as db:
        db.query(PasswordResetToken).update({"expires_at": utcnow() - timedelta(seconds=1)})
        db.commit()
    response = anon_client.post(
        "/api/v1/auth/reset-password",
        json={"token": token, "password": NEW_PASSWORD, "confirm_password": NEW_PASSWORD},
    )
    assert response.status_code == 400
    assert response.json()["error"] == "RESET_TOKEN_INVALID"


def test_new_reset_request_supersedes_older_link(anon_client: TestClient, tmp_path: Path) -> None:
    signup(anon_client, email="ada@example.com")
    anon_client.post("/api/v1/auth/forgot-password", json={"email": "ada@example.com"})
    first = _latest_reset_token(tmp_path)
    anon_client.post("/api/v1/auth/forgot-password", json={"email": "ada@example.com"})
    second = _latest_reset_token(tmp_path)
    assert first != second
    payload = {"token": first, "password": NEW_PASSWORD, "confirm_password": NEW_PASSWORD}
    assert anon_client.post("/api/v1/auth/reset-password", json=payload).status_code == 400
    payload["token"] = second
    assert anon_client.post("/api/v1/auth/reset-password", json=payload).status_code == 200


def test_password_reset_rejects_unknown_token_and_weak_password(anon_client: TestClient) -> None:
    unknown = anon_client.post(
        "/api/v1/auth/reset-password",
        json={
            "token": "x" * 43,
            "password": NEW_PASSWORD,
            "confirm_password": NEW_PASSWORD,
        },
    )
    assert unknown.status_code == 400
    weak = anon_client.post(
        "/api/v1/auth/reset-password",
        json={"token": "x" * 43, "password": "weak", "confirm_password": "weak"},
    )
    assert weak.status_code == 422


def test_reset_link_uses_configured_frontend_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, app
) -> None:
    monkeypatch.setenv("FRONTEND_ORIGIN", "https://workbench.example.org")
    get_settings.cache_clear()
    with TestClient(app) as client:
        signup(client, email="ada@example.com")
        client.post("/api/v1/auth/forgot-password", json={"email": "ada@example.com"})
    body = sorted((tmp_path / "outbox").glob("*.eml"))[-1].read_text()
    assert "https://workbench.example.org/reset-password?token=" in body


# ── Configuration guards ─────────────────────────────────────────────────────


def _prod_settings(**overrides) -> Settings:
    values = dict(
        environment="production",
        inference_backend="pytorch",
        model_path=__file__,  # any existing file
        auth_secret="s" * 48,
        email_provider="smtp",
        smtp_host="smtp.example.org",
        email_from="no-reply@example.org",
        frontend_origin="https://ojt-5-test.vercel.app",
    )
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_production_configuration_is_accepted_when_complete() -> None:
    settings = _prod_settings()
    assert settings.session_cookie_secure is True


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"auth_secret": None}, "AUTH_SECRET"),
        ({"auth_secret": "too-short"}, "AUTH_SECRET"),
        ({"cookie_secure": False}, "COOKIE_SECURE"),
        ({"email_provider": "console"}, "EMAIL_PROVIDER=console"),
        ({"frontend_origin": None}, "FRONTEND_ORIGIN"),
        ({"cookie_samesite": "none", "cookie_secure": False}, "COOKIE_SAMESITE=none"),
        ({"cookie_samesite": "bogus"}, "COOKIE_SAMESITE"),
    ],
)
def test_unsafe_production_configuration_is_refused(overrides, message) -> None:
    with pytest.raises(ValidationError, match=message):
        _prod_settings(**overrides)


def test_development_defaults_use_insecure_cookie_for_plain_http(monkeypatch) -> None:
    monkeypatch.delenv("COOKIE_SECURE", raising=False)
    settings = Settings(_env_file=None, inference_backend="mock")
    assert settings.session_cookie_secure is False
    assert settings.email_provider == "console"


def test_authenticate_helper_round_trip(anon_client: TestClient) -> None:
    body = authenticate(anon_client, email="helper@example.com")
    assert anon_client.headers["X-CSRF-Token"] == body["csrf_token"]
