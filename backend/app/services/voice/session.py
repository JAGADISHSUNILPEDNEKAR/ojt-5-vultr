"""Mint short-lived realtime voice sessions for the browser.

The browser talks to the voice provider directly over WebRTC, which keeps
audio latency low and keeps audio off this API server. To open that call it
needs a credential; it gets a client secret that is scoped to one session,
expires quickly, and has this application's instructions and tools already
bound into it. The long-lived provider key stays in this process.

Providers sit behind `VoiceProvider` so another realtime backend can be
added without touching the route or the frontend's tool layer.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.core.config import Settings
from app.core.errors import AppError
from app.services.voice.assistant_spec import (
    ASSISTANT_INSTRUCTIONS,
    ASSISTANT_TOOL_NAMES,
    ASSISTANT_TOOLS,
)

logger = logging.getLogger(__name__)

OPENAI_CLIENT_SECRETS_URL = "https://api.openai.com/v1/realtime/client_secrets"
OPENAI_REALTIME_CALLS_URL = "https://api.openai.com/v1/realtime/calls"

_UNAVAILABLE_DETAIL = "The voice service is unavailable right now. The viewer still works."


@dataclass(frozen=True)
class VoiceSession:
    provider: str
    client_secret: str
    expires_at: int | None
    connect_url: str
    model: str
    tool_names: tuple[str, ...]


class VoiceProvider(Protocol):
    name: str

    async def create_session(self) -> VoiceSession: ...


class OpenAIRealtimeProvider:
    """OpenAI Realtime API over WebRTC, authorised with an ephemeral secret."""

    name = "openai-realtime"

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self._settings = settings
        self._transport = transport

    def session_config(self) -> dict:
        s = self._settings
        return {
            "type": "realtime",
            "model": s.voice_realtime_model,
            "instructions": ASSISTANT_INSTRUCTIONS,
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "transcription": {"model": s.voice_transcription_model},
                    # Barge-in: the provider cancels the reply in progress and
                    # clears queued audio as soon as the user starts talking.
                    "turn_detection": {
                        "type": "semantic_vad",
                        "create_response": True,
                        "interrupt_response": True,
                    },
                },
                "output": {"voice": s.voice_name},
            },
            "tools": [{"type": "function", **tool} for tool in ASSISTANT_TOOLS],
            "tool_choice": "auto",
        }

    async def create_session(self) -> VoiceSession:
        s = self._settings
        assert s.openai_api_key is not None  # guarded by VoiceSessionService
        body = {
            "expires_after": {"anchor": "created_at", "seconds": s.voice_session_ttl_seconds},
            "session": self.session_config(),
        }
        try:
            async with httpx.AsyncClient(transport=self._transport, timeout=15.0) as client:
                response = await client.post(
                    OPENAI_CLIENT_SECRETS_URL,
                    json=body,
                    headers={
                        "Authorization": f"Bearer {s.openai_api_key.get_secret_value()}",
                        "Content-Type": "application/json",
                    },
                )
        except httpx.HTTPError as exc:
            logger.warning("voice_provider_unreachable", extra={"error": type(exc).__name__})
            raise AppError("VOICE_PROVIDER_UNAVAILABLE", _UNAVAILABLE_DETAIL, 503) from None

        if response.status_code != 200:
            # The provider's body can echo request details; log only the status.
            logger.warning("voice_provider_rejected", extra={"status_code": response.status_code})
            raise AppError("VOICE_PROVIDER_ERROR", _UNAVAILABLE_DETAIL, 502)

        try:
            payload = response.json()
            secret = payload["value"]
            if not isinstance(secret, str) or not secret:
                raise ValueError("empty client secret")
        except (ValueError, KeyError, TypeError):
            logger.warning("voice_provider_malformed_response")
            raise AppError("VOICE_PROVIDER_ERROR", _UNAVAILABLE_DETAIL, 502) from None

        expires_at = payload.get("expires_at")
        return VoiceSession(
            provider=self.name,
            client_secret=secret,
            expires_at=expires_at if isinstance(expires_at, int) else None,
            connect_url=OPENAI_REALTIME_CALLS_URL,
            model=s.voice_realtime_model,
            tool_names=ASSISTANT_TOOL_NAMES,
        )


class SlidingWindowLimiter:
    """Process-local per-key rate limit. Enough for a single-worker deployment."""

    def __init__(self, limit: int, window_seconds: float = 60.0, clock=time.monotonic):
        self._limit = limit
        self._window = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= self._window:
                hits.popleft()
            if len(hits) >= self._limit:
                return False
            hits.append(now)
            return True


class VoiceSessionService:
    def __init__(self, settings: Settings, provider: VoiceProvider | None = None):
        self._settings = settings
        self._provider = provider
        self._limiter = SlidingWindowLimiter(settings.voice_sessions_per_minute)

    def _resolve_provider(self) -> VoiceProvider:
        if self._provider is not None:
            return self._provider
        name = self._settings.voice_provider.strip().lower()
        if name != "openai" or not self._settings.voice_configured:
            raise AppError(
                "VOICE_NOT_CONFIGURED",
                "The voice assistant is not configured on this server.",
                503,
            )
        self._provider = OpenAIRealtimeProvider(self._settings)
        return self._provider

    async def create(self, client_key: str) -> VoiceSession:
        provider = self._resolve_provider()
        if not self._limiter.allow(client_key):
            raise AppError(
                "VOICE_RATE_LIMITED",
                "Too many voice sessions were started. Wait a minute and try again.",
                429,
            )
        return await provider.create_session()
