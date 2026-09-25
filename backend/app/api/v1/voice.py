"""Realtime voice session minting for the viewer's imaging assistant."""

from fastapi import APIRouter, Depends, Request, Response

from app.auth.dependencies import get_current_user
from app.auth.models import User
from app.schemas.voice import VoiceSessionResponse
from app.services.voice.session import VoiceSessionService

router = APIRouter(prefix="/voice", tags=["voice"], dependencies=[Depends(get_current_user)])


def get_voice_session_service(request: Request) -> VoiceSessionService:
    return request.app.state.voice_sessions


@router.post("/session", response_model=VoiceSessionResponse)
async def create_voice_session(
    response: Response,
    service: VoiceSessionService = Depends(get_voice_session_service),
    user: User = Depends(get_current_user),
) -> VoiceSessionResponse:
    # Rate-limited per account: each session spends provider credit.
    session = await service.create(f"user:{user.id}")
    # A client secret must never be cached by the browser or a proxy.
    response.headers["Cache-Control"] = "no-store"
    return VoiceSessionResponse(
        provider=session.provider,
        client_secret=session.client_secret,
        expires_at=session.expires_at,
        connect_url=session.connect_url,
        model=session.model,
        tool_names=list(session.tool_names),
    )
