from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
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
                
        # Deliberately NOT symmetric with MODEL_PATH above, which is fatal.
        # Classification is additive: a missing classifier checkpoint must
        # yield an UnavailableClassificationService (every result then reports
        # "not_available"), never a server that refuses to start and takes
        # segmentation down with it. The path is only normalised here; the
        # factory reports a missing or unloadable file.
        if self.classifier_enabled and self.classifier_model_path:
            classifier_path = Path(self.classifier_model_path).expanduser()
            if not classifier_path.is_absolute():
                for candidate in (
                    (_REPO_DIR / classifier_path).resolve(),
                    (_BACKEND_DIR / classifier_path).resolve(),
                    (Path.cwd() / classifier_path).resolve(),
                ):
                    if candidate.exists():
                        classifier_path = candidate
                        break
            object.__setattr__(self, "classifier_model_path", str(classifier_path))

        self._validate_auth_config()

        # Validate concurrent jobs vs workers constraint
        if self.max_concurrent_jobs > self.inference_workers:
            raise ValueError(f"MAX_CONCURRENT_JOBS ({self.max_concurrent_jobs}) cannot exceed INFERENCE_WORKERS ({self.inference_workers})")

        role = self.app_role.strip().lower()
        if role not in {"api", "worker", "all"}:
            raise ValueError("APP_ROLE must be one of: api, worker, all")
        object.__setattr__(self, "app_role", role)
        if self.redis_url is not None and not str(self.redis_url).strip():
            object.__setattr__(self, "redis_url", None)
        if self.dicomweb_base_url is not None and not str(self.dicomweb_base_url).strip():
            object.__setattr__(self, "dicomweb_base_url", None)
        if self.lease_heartbeat_seconds >= self.lease_ttl_seconds:
            raise ValueError(
                "LEASE_HEARTBEAT_SECONDS must be lower than LEASE_TTL_SECONDS"
            )
        
        return self

    def _validate_auth_config(self) -> None:
        samesite = self.cookie_samesite.strip().lower()
        if samesite not in {"lax", "strict", "none"}:
            raise ValueError("COOKIE_SAMESITE must be one of: lax, strict, none")
        object.__setattr__(self, "cookie_samesite", samesite)
        provider = self.email_provider.strip().lower()
        if provider not in {"console", "smtp", "disabled"}:
            raise ValueError("EMAIL_PROVIDER must be one of: console, smtp, disabled")
        object.__setattr__(self, "email_provider", provider)
        if samesite == "none" and not self.session_cookie_secure:
            raise ValueError("COOKIE_SAMESITE=none requires COOKIE_SECURE=true (browsers reject it otherwise)")
        if provider == "smtp" and not (self.smtp_host and self.email_from):
            raise ValueError("EMAIL_PROVIDER=smtp requires SMTP_HOST and EMAIL_FROM")
        if self.is_production:
            secret = self.auth_secret.get_secret_value() if self.auth_secret else ""
            if len(secret) < 32:
                raise ValueError(
                    "AUTH_SECRET must be set to a random value of at least 32 characters "
                    "when ENVIRONMENT=production (e.g. `python -c \"import secrets; "
                    "print(secrets.token_urlsafe(48))\"`)."
                )
            if not self.session_cookie_secure:
                raise ValueError("COOKIE_SECURE cannot be false when ENVIRONMENT=production")
            if provider == "smtp" and not (self.frontend_origin or "").startswith("https://"):
                raise ValueError(
                    "FRONTEND_ORIGIN must be the https:// URL of the frontend when "
                    "ENVIRONMENT=production: password-reset links are built from it."
                )
            if provider == "console":
                raise ValueError(
                    "EMAIL_PROVIDER=console writes reset links to a local outbox and is "
                    "refused when ENVIRONMENT=production. Use smtp (or disabled)."
                )

    environment: str = "development"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000,https://ojt-5-test.vercel.app,https://ojt-5-hf.vercel.app"
    # Vercel preview deployments of THIS project only. Credentials are allowed,
    # so this must never match arbitrary *.vercel.app sites.
    cors_origin_regex: str = r"^https://(ojt-5-test|ojt-5-hf)(-[a-z0-9-]+)?\.vercel\.app$"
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
    # ── Tumour-type classification (additive) ────────────────────────────────
    # A second, INDEPENDENT pipeline. It never gates segmentation: with no
    # checkpoint registered the server is an ordinary segmentation server and
    # every result reports classification status "not_available".
    # There is deliberately no mock classifier — see
    # app/inference/classification/factory.py.
    classifier_enabled: bool = True
    classifier_model_path: str | None = None
    classifier_model_version: str | None = None
    classifier_device: str = "auto"
    # Refuse a classifier checkpoint whose recorded model/ROI/label-mapping
    # fingerprint differs from the one this service reconstructs. Turning this
    # off does NOT relax state_dict loading, which is always strict.
    classifier_strict_fingerprint: bool = True

    # ── WHO CNS grade group (additive, third pipeline) ───────────────────────
    # The frozen Phase 24 three-model ResNet-18 ensemble (ROI 1.75, epoch 8,
    # seeds 20240517/18/19, threshold 0.5). All three checkpoints must be
    # configured: a partial ensemble is a different model from the one that
    # was frozen and evaluated, so the factory refuses to serve one.
    #
    # Leaving the paths unset gives an ordinary server whose results report
    # who_grade "not_available". There is no mock and no synthetic fallback.
    who_grade_enabled: bool = True
    who_grade_checkpoint_20240517: str | None = None
    who_grade_checkpoint_20240518: str | None = None
    who_grade_checkpoint_20240519: str | None = None
    who_grade_device: str = "auto"

    upload_dir: str = "./data/uploads"
    results_dir: str = "./data/results"
    temp_dir: str = "./data/tmp"
    max_upload_size_mb: int = 500
    # Direct public URL of this backend (e.g. https://jagadish16-ojt-5-backend.hf.space).
    # When set or auto-detected from SPACE_HOST, the frontend streams large NIfTI
    # files directly to this origin with scoped upload tokens, bypassing Vercel's 4.5 MB proxy limit.
    direct_upload_base_url: str | None = None
    database_url: str = "sqlite:///./data/app.db"
    
    # Phase 7 concurrency and reliability
    inference_workers: int = 1
    max_concurrent_jobs: int = 1
    job_timeout_seconds: int = 600

    # api: HTTP process. Publishes jobs, does not load checkpoints.
    # worker: inference process. Loads checkpoints only after the GPU lease.
    # all: one process for local runs and the test suite.
    app_role: str = "all"
    # Empty uses the in-memory broker. That broker is not shared across
    # processes and does not survive a crash. Deployment sets a Redis URL.
    redis_url: str | None = None
    # How long a worker may stay silent before its GPU slot and running job
    # are treated as abandoned. The heartbeat must be shorter than this.
    lease_ttl_seconds: int = Field(default=120, ge=2, le=3600)
    lease_heartbeat_seconds: int = Field(default=15, ge=1, le=600)
    # A published job that is still QUEUED after this long is published again.
    queue_visibility_timeout_seconds: int = Field(default=120, ge=5, le=3600)
    # Extra requeues after a crash with no stored result. Inference failures
    # are not retried. 1 means one requeue, then JOB_INTERRUPTED.
    max_job_recovery_attempts: int = Field(default=1, ge=0, le=5)

    # DICOMweb is optional. Empty means file upload is the only transport.
    # The bearer token is never written to logs or API responses.
    dicomweb_base_url: str | None = None
    dicomweb_bearer_token: SecretStr | None = None
    dicomweb_timeout_seconds: float = Field(default=30.0, ge=1.0, le=120.0)

    # ── DICOM clinical preprocessing toolchain (Item 20, clinical-dicom-v2) ──
    # Unset means the toolchain is not configured: every DICOM study keeps the
    # clinical-dicom-v1 behaviour and is refused at the SRI24 / skull-strip
    # gates. When all four paths are set, each pin is verified at job time
    # (app.dicom.preprocess_engine); any mismatch also falls back to v1.
    # The atlas (CC BY-SA 3.0) and HD-BET weights (CC BY 4.0) are not shipped.
    dicom_registration_python: str | None = None
    dicom_skullstrip_python: str | None = None
    dicom_sri24_atlas_path: str | None = None
    dicom_hdbet_params_dir: str | None = None
    dicom_skullstrip_device: str = "cpu"
    dicom_tool_threads: int = Field(default=4, ge=1, le=64)
    dicom_preprocess_timeout_s: int = Field(default=1800, ge=60, le=14400)
    # Experimental handoff of a contract-passing clinical-dicom-v2 study to the
    # existing segmentation model (ED-15, superseding ED-7 only while enabled).
    # Off by default: with it off, every contract-passing study is refused with
    # dicom_inference_handoff_not_enabled exactly as before. Turning it on is an
    # owner decision (OD-1). The only mode is "research_demo": results carry a
    # "Research demonstration — not clinically validated" label. External
    # validation (Gate E) is not met and the QA bounds are PROPOSED (Gate F).
    # Accepts ENABLE_DICOM_INFERENCE or DICOM_INFERENCE_ENABLED.
    dicom_inference_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("ENABLE_DICOM_INFERENCE", "DICOM_INFERENCE_ENABLED",
                                      "dicom_inference_enabled"),
    )
    dicom_inference_mode: Literal["research_demo"] = "research_demo"
    # Operator override of the PROPOSED T1ce-to-atlas NMI floor (QA_BOUNDS, 1.20; ED-16). Unset keeps
    # 1.20. Real scans score ~1.09-1.11 when correctly registered (UPENN-GBM, 2026-11-20) while a
    # 180-degree template misregistration scored 1.073, so a lowered floor is NOT a validated gate:
    # every case run under it needs a visual registration check. Recorded on each study and result.
    dicom_qa_nmi_t1ce_min: float | None = Field(default=None, ge=1.05, le=2.0)

    # Item 22. Building a FHIR or HL7 payload is always allowed -- it is a local
    # document. *Transmitting* one writes into a hospital record, so it is off by
    # default and refuses without an endpoint: there is no default destination
    # that could be safe to guess. Nothing here makes the output clinically
    # usable; §7.16 travels inside every payload either way.
    interop_transmit_enabled: bool = False
    interop_fhir_base_url: str | None = None
    interop_hl7_endpoint: str | None = None
    interop_sending_facility: str = "RESEARCH"
    interop_receiving_application: str = ""
    interop_receiving_facility: str = ""

    # ── Retention sweep (in-process; not a second inference worker) ─────────
    # Disabled until an operator sets BOTH the flag and a window. There is no
    # default duration: this repository does not define an approved retention
    # period, and a silent default would delete patient-derived volumes.
    # The window is the age of cases.created_at, in whole days. It is not how
    # often the scheduler wakes up — that is the interval, in seconds.
    retention_sweep_enabled: bool = False
    retention_window_days: int | None = Field(default=None, ge=1)
    retention_sweep_interval_seconds: int = Field(default=3600, ge=1)
    retention_sweep_batch_size: int = Field(default=25, ge=1, le=200)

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

    # ── Authentication ───────────────────────────────────────────────────────
    # Server-side sessions: the browser holds only an opaque random token in an
    # HttpOnly cookie; the database stores its SHA-256. AUTH_SECRET signs the
    # per-session CSRF token and is never sent to the frontend.
    auth_secret: SecretStr | None = None
    # Public URL of the frontend, used to build password-reset links and added
    # to the CORS allowlist (e.g. https://ojt-5-test.vercel.app).
    frontend_origin: str | None = None
    session_cookie_name: str = "mts_session"
    # None → secure in production, insecure over plain-http local development.
    cookie_secure: bool | None = None
    # "lax" when the frontend reaches the API same-site (Vercel rewrite / Vite
    # proxy / nginx). "none" only for a cross-site API origin (requires HTTPS).
    cookie_samesite: str = "lax"
    cookie_domain: str | None = None
    session_ttl_hours: int = Field(default=12, ge=1, le=24 * 7)
    session_remember_days: int = Field(default=14, ge=1, le=90)
    session_idle_minutes: int = Field(default=60, ge=5, le=24 * 60)
    password_reset_ttl_minutes: int = Field(default=30, ge=5, le=24 * 60)
    # Per client IP and per email address, within a 15-minute window.
    login_attempts_per_window: int = Field(default=10, ge=1)
    password_reset_requests_per_window: int = Field(default=5, ge=1)
    signups_per_hour: int = Field(default=20, ge=1)

    # ── Email delivery (password reset) ─────────────────────────────────────
    # console  → development only: messages are written to DEV_OUTBOX_DIR as
    #            .eml files (never logged). Refused in production.
    # smtp     → any SMTP provider (SendGrid, Postmark, SES, Mailgun, ...).
    # disabled → reset requests are accepted but no email is sent.
    email_provider: str = "console"
    email_from: str | None = None
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_username: str | None = None
    smtp_password: SecretStr | None = None
    smtp_starttls: bool = True
    dev_outbox_dir: str = "./data/dev_outbox"

    @property
    def retention_sweep_active(self) -> bool:
        """True only when the sweep is enabled and a window is configured."""
        return bool(self.retention_sweep_enabled and self.retention_window_days)

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() in _PRODUCTION_ENVIRONMENTS

    @property
    def session_cookie_secure(self) -> bool:
        return self.cookie_secure if self.cookie_secure is not None else self.is_production

    @property
    def voice_configured(self) -> bool:
        key = self.openai_api_key.get_secret_value().strip() if self.openai_api_key else ""
        return bool(key)

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [origin.strip().rstrip("/") for origin in self.cors_origins.split(",") if origin.strip()]
        if self.frontend_origin and self.frontend_origin.strip().rstrip("/") not in origins:
            origins.append(self.frontend_origin.strip().rstrip("/"))
        return origins

    @property
    def who_grade_checkpoints(self) -> dict[int, str | None]:
        """Configured checkpoint path per locked seed, keyed by the seed.

        Returned for all three seeds whatever is set, so the factory reports
        exactly which ones are missing rather than failing on the first.
        """
        return {
            20240517: self.who_grade_checkpoint_20240517,
            20240518: self.who_grade_checkpoint_20240518,
            20240519: self.who_grade_checkpoint_20240519,
        }

    @property
    def who_grade_registered(self) -> bool:
        return self.who_grade_enabled and all(
            bool(path and path.strip())
            for path in self.who_grade_checkpoints.values()
        )

    @property
    def model_registered(self) -> bool:
        return bool(self.model_path and self.model_path.strip())

    @property
    def is_pytorch(self) -> bool:
        return self.inference_backend.lower() == "pytorch"


@lru_cache
def get_settings() -> Settings:
    return Settings()
