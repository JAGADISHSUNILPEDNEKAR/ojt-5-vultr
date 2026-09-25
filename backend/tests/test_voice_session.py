"""POST /api/v1/voice/session — ephemeral realtime session minting."""

from __future__ import annotations

import json

import httpx
import pytest

from app.core.config import get_settings
from app.services.voice.assistant_spec import ASSISTANT_TOOL_NAMES, ASSISTANT_TOOLS
from app.services.voice.session import (
    OPENAI_CLIENT_SECRETS_URL,
    OPENAI_REALTIME_CALLS_URL,
    OpenAIRealtimeProvider,
    SlidingWindowLimiter,
    VoiceSessionService,
)

SECRET_KEY = "sk-test-permanent-key-must-never-leak"

# The browser implements exactly these (frontend/src/services/voice/voiceTools.ts).
EXPECTED_TOOLS = (
    "get_viewer_state",
    "change_modality",
    "change_slice",
    "change_view",
    "toggle_segmentation",
    "get_measurements",
    "get_analysis_status",
)


def _install(app, monkeypatch, handler, **env) -> list[httpx.Request]:
    monkeypatch.setenv("OPENAI_API_KEY", SECRET_KEY)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    settings = get_settings()
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    provider = OpenAIRealtimeProvider(settings, transport=httpx.MockTransport(record))
    app.state.voice_sessions = VoiceSessionService(settings, provider=provider)
    return seen


def _ok(_: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"value": "ek_ephemeral_123", "expires_at": 1_900_000_000})


def test_not_configured_returns_503(client, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()
    client.app.state.voice_sessions = VoiceSessionService(get_settings())

    response = client.post("/api/v1/voice/session")

    assert response.status_code == 503
    assert response.json()["error"] == "VOICE_NOT_CONFIGURED"


def test_mints_ephemeral_session_without_exposing_key(client, monkeypatch):
    seen = _install(client.app, monkeypatch, _ok)

    response = client.post("/api/v1/voice/session")

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "provider": "openai-realtime",
        "client_secret": "ek_ephemeral_123",
        "expires_at": 1_900_000_000,
        "connect_url": OPENAI_REALTIME_CALLS_URL,
        "model": get_settings().voice_realtime_model,
        "tool_names": list(EXPECTED_TOOLS),
    }
    assert SECRET_KEY not in response.text
    assert response.headers["cache-control"] == "no-store"

    [upstream] = seen
    assert str(upstream.url) == OPENAI_CLIENT_SECRETS_URL
    assert upstream.headers["authorization"] == f"Bearer {SECRET_KEY}"


def test_session_binds_instructions_tools_and_barge_in(client, monkeypatch):
    seen = _install(client.app, monkeypatch, _ok, VOICE_SESSION_TTL_SECONDS="300")

    client.post("/api/v1/voice/session")

    payload = json.loads(seen[0].content)
    assert payload["expires_after"] == {"anchor": "created_at", "seconds": 300}
    session = payload["session"]
    assert session["type"] == "realtime"
    assert "not a doctor" in session["instructions"]
    assert "mock" in session["instructions"]
    assert [t["name"] for t in session["tools"]] == list(EXPECTED_TOOLS)
    assert all(t["type"] == "function" for t in session["tools"])
    turn = session["audio"]["input"]["turn_detection"]
    assert turn["interrupt_response"] is True
    assert "transcription" in session["audio"]["input"]


def test_tool_contract_matches_frontend():
    assert ASSISTANT_TOOL_NAMES == EXPECTED_TOOLS
    enums = {
        t["name"]: t["parameters"]["properties"] for t in ASSISTANT_TOOLS
    }
    assert enums["change_modality"]["modality"]["enum"] == ["T1", "T1CE", "T2", "FLAIR"]
    assert enums["change_view"]["view"]["enum"] == ["axial", "coronal", "sagittal", "3d"]
    for tool in ASSISTANT_TOOLS:
        assert tool["parameters"]["additionalProperties"] is False


@pytest.mark.parametrize("status", [400, 401, 429, 500])
def test_provider_rejection_is_sanitised(client, monkeypatch, status):
    def reject(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": f"bad key {SECRET_KEY}"}})

    _install(client.app, monkeypatch, reject)

    response = client.post("/api/v1/voice/session")

    assert response.status_code == 502
    assert response.json()["error"] == "VOICE_PROVIDER_ERROR"
    assert SECRET_KEY not in response.text


def test_provider_unreachable_returns_503(client, monkeypatch):
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    _install(client.app, monkeypatch, boom)

    response = client.post("/api/v1/voice/session")

    assert response.status_code == 503
    assert response.json()["error"] == "VOICE_PROVIDER_UNAVAILABLE"


def test_malformed_provider_response_returns_502(client, monkeypatch):
    _install(client.app, monkeypatch, lambda _: httpx.Response(200, json={"nope": 1}))

    response = client.post("/api/v1/voice/session")

    assert response.status_code == 502


def test_rate_limited_per_client(client, monkeypatch):
    _install(client.app, monkeypatch, _ok, VOICE_SESSIONS_PER_MINUTE="2")

    codes = [client.post("/api/v1/voice/session").status_code for _ in range(3)]

    assert codes == [200, 200, 429]
    assert client.post("/api/v1/voice/session").json()["error"] == "VOICE_RATE_LIMITED"


def test_sliding_window_recovers_after_window():
    now = [0.0]
    limiter = SlidingWindowLimiter(1, window_seconds=60, clock=lambda: now[0])
    assert limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.allow("b")
    now[0] = 60.0
    assert limiter.allow("a")


def test_key_is_secret_in_settings_repr(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET_KEY)
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.voice_configured
    assert SECRET_KEY not in repr(settings)
