"""Provenance, result isolation and input-integrity hardening.

These tests pin the guarantees the medical viewer relies on:

* mock inference is explicit and every mock result is classified `synthetic`
* a real result is `verified_real` only when its metadata positively says so
* missing / malformed / contradictory provenance is `invalid`, never "real"
* every job writes to its own directory, so a re-run cannot overwrite an
  earlier result's segmentation, and the served file is hash-verified
* each result records hashes of the MRI bytes inference read and of the output it wrote
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.services.ingest_deidentify import transform_nifti_bytes

from app.core.config import get_settings
from app.services.provenance import assess_provenance
from tests.conftest import (
    authenticate,
    REQUIRED,
    create_ready_case_files,
    file_tuple,
    wait_for_job,
    write_nifti,
)

CASE, JOB = "case-1", "job-1"


def _real_metadata(**overrides) -> dict:
    metadata = {
        "inference_source": "pytorch",
        "synthetic": False,
        "model_version": "unet3d-ep19-daebd45d19f8",
        "checkpoint_id": "daebd45d19f8",
        "case_id": CASE,
        "job_id": JOB,
        "input_sha256": {m: "0" * 64 for m in REQUIRED},
        "segmentation_sha256": "1" * 64,
    }
    metadata.update(overrides)
    return metadata


def _assess(metadata: dict, *, available: bool = True):
    return assess_provenance(
        metadata, record_case_id=CASE, record_job_id=JOB, segmentation_available=available
    )


# ── Classification ───────────────────────────────────────────────────────────


def test_consistent_real_metadata_is_verified_real() -> None:
    assert _assess(_real_metadata()) == ("verified_real", [])


def test_explicit_mock_metadata_is_synthetic() -> None:
    status, issues = _assess(
        _real_metadata(inference_source="mock", synthetic=True, model_version=None, checkpoint_id=None)
    )
    assert (status, issues) == ("synthetic", [])


@pytest.mark.parametrize(
    ("overrides", "expected_issue"),
    [
        ({"inference_source": None}, "inference_source is missing"),
        ({"inference_source": "tensorflow"}, "not a recognised backend"),
        ({"synthetic": None}, "synthetic flag is missing"),
        ({"synthetic": "false"}, "synthetic flag is missing"),
        ({"synthetic": True}, "marked synthetic"),
        ({"model_version": None}, "model_version is missing"),
        ({"checkpoint_id": None}, "checkpoint_id is missing"),
        ({"checkpoint_is_synthetic_fixture": True}, "synthetic fixture"),
        ({"segmentation_sha256": None}, "integrity hash"),
        ({"input_sha256": None}, "Input MRI hashes"),
        ({"job_id": "other-job"}, "job_id does not match"),
        ({"case_id": "other-case"}, "case_id does not match"),
    ],
)
def test_ambiguous_or_contradictory_provenance_is_invalid(overrides, expected_issue) -> None:
    status, issues = _assess(_real_metadata(**overrides))
    assert status == "invalid"
    assert any(expected_issue in issue for issue in issues), issues


def test_mock_marked_not_synthetic_is_invalid() -> None:
    status, issues = _assess(
        _real_metadata(inference_source="mock", synthetic=False, model_version=None, checkpoint_id=None)
    )
    assert status == "invalid"
    assert any("not marked synthetic" in issue for issue in issues)


def test_existing_segmentation_file_alone_is_not_provenance() -> None:
    status, _ = _assess({}, available=True)
    assert status == "invalid"


def test_missing_segmentation_artifact_is_invalid() -> None:
    status, issues = _assess(_real_metadata(), available=False)
    assert status == "invalid"
    assert any("does not exist" in issue for issue in issues)


# ── Mock results through the API ─────────────────────────────────────────────


def test_mock_result_is_reported_synthetic_with_hashes(client: TestClient, tmp_path: Path) -> None:
    files = create_ready_case_files(client, tmp_path)
    body = client.post("/api/v1/predict", files=files).json()
    job = wait_for_job(client, body["job_id"])
    result = client.get(f"/api/v1/results/{job['result_id']}").json()

    provenance = result["provenance"]
    assert provenance["status"] == "synthetic"
    assert provenance["synthetic"] is True
    assert provenance["inference_source"] == "mock"
    assert provenance["issues"] == []
    assert provenance["case_id"] == body["case_id"]
    assert provenance["job_id"] == body["job_id"]

    # Input hashes are the bytes inference reads. Ingest de-identification
    # rewrites the stored NIfTI before that read, so the digest is the
    # post-profile file, not the pre-profile gzip wrapper.
    for modality in REQUIRED:
        uploaded = (tmp_path / f"{modality}.nii.gz").read_bytes()
        stored, _outcome = transform_nifti_bytes(uploaded)
        assert provenance["input_sha256"][modality] == hashlib.sha256(stored).hexdigest()

    served = client.get(f"/api/v1/results/{job['result_id']}/artifacts/segmentation")
    assert served.status_code == 200
    assert served.headers["x-result-id"] == job["result_id"]
    assert hashlib.sha256(served.content).hexdigest() == provenance["segmentation_sha256"]


def test_result_without_provenance_is_never_reported_as_real(
    client: TestClient, tmp_path: Path
) -> None:
    """Legacy/malformed metadata must not be defaulted into a plausible value."""
    files = create_ready_case_files(client, tmp_path)
    job = wait_for_job(client, client.post("/api/v1/predict", files=files).json()["job_id"])

    from app.db.models import ResultRecord
    from app.db.session import SessionLocal

    with SessionLocal() as session:
        record = session.get(ResultRecord, job["result_id"])
        record.metadata_json = "{}"
        session.commit()

    provenance = client.get(f"/api/v1/results/{job['result_id']}").json()["provenance"]
    assert provenance["status"] == "invalid"
    assert provenance["inference_source"] == "unknown"
    assert provenance["synthetic"] is None


# ── Result isolation ─────────────────────────────────────────────────────────


def test_rerunning_a_case_never_overwrites_an_earlier_result(
    client: TestClient, tmp_path: Path
) -> None:
    files = create_ready_case_files(client, tmp_path)
    first = client.post("/api/v1/predict", files=files).json()
    case_id = first["case_id"]
    first_job = wait_for_job(client, first["job_id"])

    second = client.post(f"/api/v1/cases/{case_id}/predict").json()
    second_job = wait_for_job(client, second["job_id"])
    assert first_job["result_id"] != second_job["result_id"]

    case_root = Path(get_settings().upload_dir).resolve() / "cases" / case_id
    first_file = case_root / "jobs" / first["job_id"] / "segmentation.nii.gz"
    second_file = case_root / "jobs" / second["job_id"] / "segmentation.nii.gz"
    assert first_file.is_file() and second_file.is_file()
    assert not (case_root / "output" / "segmentation.nii.gz").exists()

    # The case-level compatibility route names the result it resolved to.
    latest = client.get(f"/api/v1/cases/{case_id}/artifacts/segmentation")
    assert latest.headers.get("x-result-id") == second_job["result_id"]

    # Changing the second job's artifact cannot change what the first serves.
    first_bytes = client.get(
        f"/api/v1/results/{first_job['result_id']}/artifacts/segmentation"
    ).content
    second_file.write_bytes(b"not the first job's segmentation")
    again = client.get(f"/api/v1/results/{first_job['result_id']}/artifacts/segmentation")
    assert again.status_code == 200
    assert again.content == first_bytes



def test_tampered_segmentation_is_refused(client: TestClient, tmp_path: Path) -> None:
    files = create_ready_case_files(client, tmp_path)
    body = client.post("/api/v1/predict", files=files).json()
    job = wait_for_job(client, body["job_id"])

    seg = (
        Path(get_settings().upload_dir).resolve()
        / "cases" / body["case_id"] / "jobs" / body["job_id"] / "segmentation.nii.gz"
    )
    seg.write_bytes(seg.read_bytes() + b"\0")

    response = client.get(f"/api/v1/results/{job['result_id']}/artifacts/segmentation")
    assert response.status_code == 409
    assert response.json()["error"] == "ARTIFACT_INTEGRITY_ERROR"


def test_unknown_result_segmentation_is_404(client: TestClient) -> None:
    response = client.get("/api/v1/results/00000000-0000-0000-0000-000000000000/artifacts/segmentation")
    assert response.status_code == 404


# ── Four-modality validation ────────────────────────────────────────────────


def _upload_case(client: TestClient, tmp_path: Path, volumes: dict[str, np.ndarray]) -> str:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    for modality, data in volumes.items():
        path = write_nifti(tmp_path / f"{modality}.nii.gz", data=data)
        response = client.post(
            f"/api/v1/cases/{case_id}/files/{modality}", files={"file": file_tuple(path)}
        )
        if response.status_code != 200:
            return response.json()["error"]
    return case_id


def test_all_zero_mri_volume_is_rejected(client: TestClient, tmp_path: Path) -> None:
    error = _upload_case(
        client, tmp_path, {"t1": np.zeros((8, 8, 8), dtype=np.float32)}
    )
    assert error == "EMPTY_VOLUME"


def test_identical_volumes_in_two_slots_are_flagged_not_silently_accepted(
    client: TestClient, tmp_path: Path
) -> None:
    rng = np.random.default_rng(0)
    shared = rng.random((8, 8, 8), dtype=np.float32) + 1
    volumes = {m: rng.random((8, 8, 8), dtype=np.float32) + 1 for m in REQUIRED}
    volumes["t2"] = shared
    volumes["flair"] = shared.copy()
    case_id = _upload_case(client, tmp_path, volumes)

    completed = client.post(f"/api/v1/cases/{case_id}/complete").json()
    assert completed["status"] == "READY"
    warnings = completed["validation"]["warnings"]
    assert any("FLAIR and T2 contain identical voxel data" in w for w in warnings), warnings
    notes = completed["validation"]["spatial"]["notes"]
    assert any("taken from the upload slot" in note for note in notes)


def test_singular_affine_is_rejected(client: TestClient, tmp_path: Path) -> None:
    import nibabel as nib

    case_id = client.post("/api/v1/cases").json()["case_id"]
    # nibabel refuses to write a singular affine itself, so set the sform rows
    # directly, as a file produced by another tool could.
    header = nib.Nifti1Header()
    header.set_data_shape((8, 8, 8))
    header.set_data_dtype(np.float32)
    header["qform_code"] = 0
    header["sform_code"] = 1
    header["srow_x"] = [1, 0, 0, 0]
    header["srow_y"] = [0, 1, 0, 0]
    header["srow_z"] = [0, 0, 0, 0]
    image = nib.Nifti1Image(np.ones((8, 8, 8), dtype=np.float32), None, header=header)
    path = tmp_path / "t1.nii.gz"
    nib.save(image, str(path))
    response = client.post(f"/api/v1/cases/{case_id}/files/t1", files={"file": file_tuple(path)})
    assert response.status_code == 422
    assert response.json()["error"] == "INVALID_NIFTI"


# ── Real (PyTorch) provenance ────────────────────────────────────────────────


@pytest.fixture
def trained_like_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Real PyTorch backend with a checkpoint that does NOT self-identify as a
    synthetic fixture (reduced width so it runs on a laptop CPU)."""
    torch = pytest.importorskip("torch")
    from tests.phase6_helpers import small_config, write_synthetic_checkpoint

    config = small_config()
    checkpoint = write_synthetic_checkpoint(tmp_path / "trained.pth", config)
    payload = torch.load(checkpoint, weights_only=False)
    payload.pop("synthetic_fixture")
    torch.save(payload, checkpoint)

    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("INFERENCE_BACKEND", "pytorch")
    monkeypatch.setenv("MODEL_PATH", str(checkpoint))
    monkeypatch.setenv("INFERENCE_DEVICE", "cpu")
    get_settings.cache_clear()

    from app.inference.pytorch_service import RealBraTSInferenceService
    import app.main as main_module

    def build_small(settings):
        service = RealBraTSInferenceService(
            Path(settings.model_path), device_preference="cpu", config=config
        )
        service.load()
        return service

    monkeypatch.setattr(main_module, "build_inference_service", build_small)
    with TestClient(main_module.create_app()) as test_client:
        authenticate(test_client)
        yield test_client
    get_settings.cache_clear()


def test_real_inference_is_verified_real_and_not_synthetic(
    trained_like_client: TestClient, tmp_path: Path
) -> None:
    files = create_ready_case_files(trained_like_client, tmp_path, shape=(16, 16, 16))
    body = trained_like_client.post("/api/v1/predict", files=files).json()
    assert body["inference"] == "pytorch"
    job = wait_for_job(trained_like_client, body["job_id"], timeout=120.0)
    assert job["status"] == "COMPLETED", job

    provenance = trained_like_client.get(f"/api/v1/results/{job['result_id']}").json()["provenance"]
    assert provenance["synthetic"] is False
    assert provenance["inference_source"] == "pytorch"
    assert provenance["status"] == "verified_real", provenance["issues"]
    assert provenance["model_version"] and provenance["checkpoint_id"]



# ── Legacy migration ─────────────────────────────────────────────────────────


def _make_legacy(client: TestClient, tmp_path: Path, *, same_writer: bool) -> dict:
    """Run a job, then rewrite it into the pre job-scoping storage layout."""
    import json
    import shutil

    from app.db.models import ResultRecord
    from app.db.session import SessionLocal

    body = client.post("/api/v1/predict", files=create_ready_case_files(client, tmp_path)).json()
    job = wait_for_job(client, body["job_id"])
    case_root = Path(get_settings().upload_dir).resolve() / "cases" / body["case_id"]
    job_dir = case_root / "jobs" / body["job_id"]
    output = case_root / "output"
    output.mkdir(exist_ok=True)
    shutil.move(str(job_dir / "segmentation.nii.gz"), output / "segmentation.nii.gz")

    with SessionLocal() as session:
        record = session.get(ResultRecord, job["result_id"])
        metadata = json.loads(record.metadata_json)
        for key in ("case_id", "job_id", "input_sha256", "segmentation_sha256"):
            metadata.pop(key)
        on_disk = dict(metadata)
        if not same_writer:
            on_disk["inference_timestamp"] = "2000-01-01T00:00:00+00:00"
        (output / "result.json").write_text(json.dumps(on_disk), encoding="utf-8")
        record.metadata_json = json.dumps(metadata)
        record.segmentation_path = "segmentation.nii.gz"
        session.commit()
    shutil.rmtree(job_dir)
    return job


def _run_migration(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    import importlib.util
    import sys

    script = Path(__file__).resolve().parents[1] / "scripts" / "migrate_job_scoped_results.py"
    spec = importlib.util.spec_from_file_location("migrate_job_scoped_results", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", ["migrate", *argv])
    assert module.main() == 0


def test_legacy_result_is_invalid_until_migrated(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _make_legacy(client, tmp_path, same_writer=True)
    before = client.get(f"/api/v1/results/{job['result_id']}").json()["provenance"]
    assert before["status"] == "invalid"

    _run_migration(monkeypatch)  # dry run changes nothing
    assert client.get(f"/api/v1/results/{job['result_id']}").json()["provenance"]["status"] == "invalid"

    _run_migration(monkeypatch, "--apply")
    after = client.get(f"/api/v1/results/{job['result_id']}").json()["provenance"]
    assert after["status"] == "synthetic", after["issues"]
    served = client.get(f"/api/v1/results/{job['result_id']}/artifacts/segmentation")
    assert hashlib.sha256(served.content).hexdigest() == after["segmentation_sha256"]


def test_overwritten_legacy_result_is_not_migrated(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _make_legacy(client, tmp_path, same_writer=False)
    _run_migration(monkeypatch, "--apply")
    provenance = client.get(f"/api/v1/results/{job['result_id']}").json()["provenance"]
    assert provenance["status"] == "invalid"
