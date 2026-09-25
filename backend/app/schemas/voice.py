from pydantic import BaseModel


class VoiceSessionResponse(BaseModel):
    """What the browser needs to open one realtime call — and nothing else."""

    provider: str
    client_secret: str
    expires_at: int | None
    connect_url: str
    model: str
    tool_names: list[str]
