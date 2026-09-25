from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_DIR = Path(__file__).resolve().parents[2]
_REPO_DIR = Path(__file__).resolve().parents[3]
_PRODUCTION_ENVIRONMENTS = frozenset({"production", "prod"})


class Settings(BaseSettings):
    """Environment-driven configuration. Never hardcode host paths or secrets."""

    model_config = SettingsConfigDict(
        env_file=(_REPO_DIR / ".env", _BACKEND_DIR / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    from pydantic import model_validator
    
    @model_validator(mode="after")
    def _validate_startup_config(self) -> "Settings":
        backend = (self.inference_backend or "").strip().lower()
        if backend == "mock" and self.environment.strip().lower() in _PRODUCTION_ENVIRONMENTS:
            raise ValueError(
                "INFERENCE_BACKEND=mock is not permitted when ENVIRONMENT="
                f"{self.environment!r}: mock inference produces a synthetic "
                "segmentation, not a prediction."
            )
        if backend == "pytorch":
            if not self.model_path:
                raise ValueError(
                    "INFERENCE_BACKEND=pytorch requires MODEL_PATH to be set "
                    "(e.g. MODEL_PATH=models/best_model.pth). pytorch is the "
                    "default backend; synthetic mock inference is only used when "
                    "INFERENCE_BACKEND=mock is set explicitly."
                )
            p = Path(self.model_path).expanduser()
            if not p.is_absolute():
                candidates = [
                    (_REPO_DIR / p).resolve(),
                    (_BACKEND_DIR / p).resolve(),
                    (Path.cwd() / p).resolve(),
                ]
                for candidate in candidates:
                    if candidate.exists():
                        p = candidate
                        break
            if not p.exists():
                raise ValueError(f"MODEL_PATH {self.model_path} does not exist")
            object.__setattr__(self, "model_path", str(p))
                
        # Validate concurrent jobs vs workers constraint
        if self.max_concurrent_jobs > self.inference_workers:
            raise ValueError(f"MAX_CONCURRENT_JOBS ({self.max_concurrent_jobs}) cannot exceed INFERENCE_WORKERS ({self.inference_workers})")
        
        return self

    environment: str = "development"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000,https://ojt-5-test.vercel.app"
    model_path: str | None = None
    model_version: str | None = None

    # ── Inference backend (Phase 6) ──────────────────────────────────────────
    # "pytorch" -> RealBraTSInferenceService (requires MODEL_PATH). Default.
    # "mock"    -> MockInferenceService (synthetic geometry, no checkpoint).
    #              Explicit opt-in only; never selected because a variable is
    #              missing, and refused outright when ENVIRONMENT=production.
    inference_backend: str = "pytorch"
    # "auto" resolves to CUDA when torch reports a device, otherwise CPU.
    inference_device: str = "auto"
    # Refuse a checkpoint whose recorded model/patch/preprocessing fingerprint
    # differs from the one this service reconstructs. Turning this off does NOT
    # relax state_dict loading, which is always strict.
    inference_strict_fingerprint: bool = True
    upload_dir: str = "./data/uploads"
    results_dir: str = "./data/results"
    temp_dir: str = "./data/tmp"
    max_upload_size_mb: int = 500
    database_url: str = "sqlite:///./data/app.db"
    
    # Phase 7 concurrency and reliability
    inference_workers: int = 1
    max_concurrent_jobs: int = 1
    job_timeout_seconds: int = 600

    # ── Voice assistant ──────────────────────────────────────────────────────
    # The provider key never leaves this process: the browser only ever
    # receives a short-lived client secret minted by POST /api/v1/voice/session.
    # Leaving OPENAI_API_KEY empty disables the assistant (the endpoint
    # answers 503 VOICE_NOT_CONFIGURED); the viewer is unaffected.
    voice_provider: str = "openai"
    openai_api_key: SecretStr | None = None
    voice_realtime_model: str = "gpt-realtime"
    voice_name: str = "marin"
    voice_transcription_model: str = "gpt-4o-mini-transcribe"
    # Lifetime of the client secret used to open the WebRTC call (10..7200 s).
    voice_session_ttl_seconds: int = Field(default=600, ge=10, le=7200)
    # Per-client cap on minted sessions. Each session spends provider credit.
    voice_sessions_per_minute: int = Field(default=6, ge=1)

    @property
    def voice_configured(self) -> bool:
        key = self.openai_api_key.get_secret_value().strip() if self.openai_api_key else ""
        return bool(key)

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def model_registered(self) -> bool:
        return bool(self.model_path and self.model_path.strip())

    @property
    def is_pytorch(self) -> bool:
        return self.inference_backend.lower() == "pytorch"


@lru_cache
def get_settings() -> Settings:
    return Settings()
