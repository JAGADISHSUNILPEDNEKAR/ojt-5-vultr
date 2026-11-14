from __future__ import annotations

import asyncio
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings


@pytest.fixture(autouse=True)
def _explicit_mock_inference(monkeypatch: pytest.MonkeyPatch):
    """Opt the test suite into synthetic mock inference — explicitly.

    The application default is the trained model, and mock is never selected
    implicitly. Tests that exercise the real backend override this with
    INFERENCE_BACKEND=pytorch. Setting it here also keeps a developer's local
    .env from leaking a different backend into the suite.
    """
    monkeypatch.setenv("INFERENCE_BACKEND", "mock")
    # A developer .env must not point the suite at a shared broker or turn
    # the API process into a worker-only process.
    monkeypatch.setenv("REDIS_URL", "")
    monkeypatch.setenv("APP_ROLE", "all")
    # A developer .env must not register the additive models. Tests that
    # want a classifier or a grade model install one, or set these themselves.
    monkeypatch.setenv("CLASSIFIER_ENABLED", "false")
    monkeypatch.setenv("CLASSIFIER_MODEL_PATH", "")
    monkeypatch.setenv("WHO_GRADE_ENABLED", "false")
    monkeypatch.setenv("WHO_GRADE_CHECKPOINT_20240517", "")
    monkeypatch.setenv("WHO_GRADE_CHECKPOINT_20240518", "")
    monkeypatch.setenv("WHO_GRADE_CHECKPOINT_20240519", "")
    monkeypatch.delenv("JOB_PAUSE_FILE", raising=False)
    # A developer .env must not arm destructive cleanup during the suite.
    monkeypatch.delenv("RETENTION_SWEEP_ENABLED", raising=False)
    monkeypatch.delenv("RETENTION_WINDOW_DAYS", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "500")
    monkeypatch.setenv("DEV_OUTBOX_DIR", str(tmp_path / "outbox"))
    monkeypatch.setenv("EMAIL_PROVIDER", "console")
    get_settings.cache_clear()
    from app.main import create_app

    application = create_app()
    yield application
    get_settings.cache_clear()


TEST_PASSWORD = "Correct-Horse-9"


def signup(
    client: TestClient,
    *,
    email: str = "researcher@example.com",
    full_name: str = "Test Researcher",
    password: str = TEST_PASSWORD,
) -> dict:
    """Create an account through the API. Returns the /auth/signup body."""
    response = client.post(
        "/api/v1/auth/signup",
        json={
            "full_name": full_name,
            "email": email,
            "password": password,
            "confirm_password": password,
            "acknowledged_research_use": True,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def authenticate(client: TestClient, **kwargs) -> dict:
    """Sign up and make every later request from `client` carry the session
    cookie (TestClient's cookie jar) and the CSRF header, as the frontend does."""
    body = signup(client, **kwargs)
    client.headers["X-CSRF-Token"] = body["csrf_token"]
    return body


@pytest.fixture
def anon_client(app) -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def client(app) -> TestClient:
    """An authenticated client. Existing API tests run as a signed-in user so
    the authentication, CSRF and ownership gates are always exercised."""
    with TestClient(app) as test_client:
        authenticate(test_client)
        yield test_client


def write_nifti(
    path: Path,
    *,
    shape: tuple[int, int, int] = (8, 8, 8),
    affine: np.ndarray | None = None,
    data: np.ndarray | None = None,
    zooms: tuple[float, float, float] | None = None,
    segmentation: bool = False,
    extra_label: int | None = None,
) -> Path:
    import nibabel as nib

    path.parent.mkdir(parents=True, exist_ok=True)
    if affine is None:
        affine = np.eye(4, dtype=np.float64)
    if data is None:
        if segmentation:
            volume = np.zeros(shape, dtype=np.int16)
            volume[1:4, 1:4, 1:4] = 1
            volume[2:5, 2:5, 2:5] = 2
            volume[3:6, 3:6, 3:6] = 4
            if extra_label is not None:
                volume[0, 0, 0] = extra_label
            data = volume
        else:
            data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    image = nib.Nifti1Image(data, affine)
    if zooms is not None:
        image.header.set_zooms(zooms)
    nib.save(image, str(path))
    return path


REQUIRED = ("t1", "t1ce", "t2", "flair")


def file_tuple(path: Path, filename: str | None = None) -> tuple[str, BytesIO, str]:
    """Create an upload file tuple from a NIfTI file path."""
    data = path.read_bytes()
    name = filename if filename is not None else path.name
    return (name, BytesIO(data), "application/octet-stream")


def create_ready_case_files(
    client: TestClient,
    tmp_path: Path,
    *,
    include_seg: bool = False,
    shape: tuple[int, int, int] = (8, 8, 8),
) -> dict:
    """Helper: create and upload all 4 required modalities, return predict response dict."""
    files = {
        name: file_tuple(write_nifti(tmp_path / f"{name}.nii.gz", shape=shape))
        for name in REQUIRED
    }
    if include_seg:
        files["seg"] = file_tuple(
            write_nifti(tmp_path / "seg.nii.gz", segmentation=True, shape=shape)
        )
    return files


def wait_for_job(client: TestClient, job_id: str, *, timeout: float = 10.0) -> dict:
    """Poll GET /api/v1/jobs/{job_id} until terminal state or timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/jobs/{job_id}")
        assert response.status_code == 200
        body = response.json()
        if body["status"] in ("COMPLETED", "FAILED"):
            return body
        time.sleep(0.1)
    raise TimeoutError(f"Job {job_id} did not complete within {timeout}s")
