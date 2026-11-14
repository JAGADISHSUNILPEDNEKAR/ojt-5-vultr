"""DICOM upload reaches a recorded refusal and never starts inference."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from pydicom import dcmread
from pydicom.filebase import DicomBytesIO
from pydicom.uid import generate_uid

from app.core.config import get_settings
from app.core.constants import JobStatus
from app.db.models import DicomPreprocessingRunRecord, JobRecord
from app.db.session import SessionLocal
from app.dicom.contract import DISCLAIMER_PREFIX, DISCLAIMER_REST, DISPLAY_CALIBRATION_NOTE
from app.services.job_recovery import recover_jobs
from tests.conftest import authenticate, wait_for_job
from tests.dicom_factory import PATIENT_SENTINEL, encode_slice, four_modality_study, series_bytes


def _upload(client: TestClient, files: list[tuple[str, bytes]], name: str = "study") -> dict:
    payload = [("files", (filename, blob, "application/dicom")) for filename, blob in files]
    response = client.post("/api/v1/dicom/studies", files=payload)
    assert response.status_code in {200, 202}, response.text
    body = response.json()
    if body.get("job_id") and body["status"] in {"queued", "preprocessing"}:
        wait_for_job(client, body["job_id"])
        body = client.get(f"/api/v1/dicom/studies/{body['study_row_id']}").json()
    return body


def test_upload_is_refused_before_inference_and_keeps_the_disclaimer(client: TestClient) -> None:
    body = _upload(client, four_modality_study())
    assert body["status"] == "refused"
    assert body["error_code"] == "missing_required_training_contract_parameter"
    assert body["inference_eligible"] is False
    assert body["similarity"]["status"] == "not_run"
    assert body["similarity"]["treated_as_pass"] is False
    assert "Ready" not in body["disclaimer"]
    assert DISCLAIMER_PREFIX.strip() in body["disclaimer"]
    assert DISCLAIMER_REST in body["disclaimer"]
    assert "incomplete" in body["disclaimer"]
    assert body["display_calibration_note"] == DISPLAY_CALIBRATION_NOTE
    assert PATIENT_SENTINEL not in json.dumps(body)
    root = Path(get_settings().upload_dir) / "cases" / body["case_id"]
    stored = list((root / "dicom" / "source").glob("*.dcm"))
    assert stored
    for path in stored:
        assert PATIENT_SENTINEL.encode() not in path.read_bytes()
    assert list((root / "input").glob("*.nii")) == []
    assert list((root / "input").glob("*.nii.gz")) == []
    predicted = client.post(f"/api/v1/cases/{body['case_id']}/predict")
    assert predicted.status_code == 409
    assert predicted.json()["error"] == "INVALID_CASE_STATE"
    created = client.post("/api/v1/cases")
    assert created.status_code == 201


def test_another_account_cannot_read_the_study(client: TestClient, app) -> None:
    body = _upload(client, four_modality_study())
    with TestClient(app) as other:
        authenticate(other, email="other-reader@example.com", full_name="Other Reader")
        hidden = other.get(f"/api/v1/dicom/studies/{body['study_row_id']}")
    assert hidden.status_code == 404
    assert hidden.json()["error"] == "DICOM_STUDY_NOT_FOUND"


def test_zip_upload_and_zip_slip(client: TestClient) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for index, (name, blob) in enumerate(four_modality_study()):
            archive.writestr(f"study/{index:04d}_{name}", blob)
    response = client.post(
        "/api/v1/dicom/studies",
        files=[("files", ("study.zip", buffer.getvalue(), "application/zip"))],
    )
    assert response.status_code == 202, response.text
    queued = response.json()
    wait_for_job(client, queued["job_id"])
    body = client.get(f"/api/v1/dicom/studies/{queued['study_row_id']}").json()
    assert body["status"] == "refused"
    assert body["error_code"] == "missing_required_training_contract_parameter"

    slipped = io.BytesIO()
    with zipfile.ZipFile(slipped, "w") as archive:
        archive.writestr("../secret.dcm", b"nope")
    rejected = client.post(
        "/api/v1/dicom/studies",
        files=[("files", ("bad.zip", slipped.getvalue(), "application/zip"))],
    )
    assert rejected.status_code == 422
    assert rejected.json()["error"] == "corrupt_dicom"


def test_burned_in_annotation_is_not_stored(client: TestClient) -> None:
    plane = np.zeros((4, 4), dtype=np.uint16)
    raw = encode_slice(
        pixels=plane,
        study_uid=generate_uid(),
        series_uid=generate_uid(),
        frame_uid=generate_uid(),
    )
    dataset = dcmread(DicomBytesIO(raw))
    dataset.BurnedInAnnotation = "YES"
    dataset.PatientName = PATIENT_SENTINEL
    encoded = DicomBytesIO()
    dataset.save_as(encoded)
    response = client.post(
        "/api/v1/dicom/studies",
        files=[("files", ("burned.dcm", encoded.getvalue(), "application/dicom"))],
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "refused"
    assert body["error_code"] == "unsupported_identifying_content"
    assert PATIENT_SENTINEL not in json.dumps(body)
    root = Path(get_settings().upload_dir) / "cases" / body["case_id"] / "dicom"
    assert not root.exists() or list(root.rglob("*.dcm")) == []


def test_reader_confirmation_keeps_the_first_run(client: TestClient) -> None:
    files = four_modality_study()
    first = dcmread(DicomBytesIO(files[0][1]))
    extra = series_bytes(
        study_uid=str(first.StudyInstanceUID),
        frame_uid=str(first.FrameOfReferenceUID),
        description="SAG T1",
        echo_time=11,
        repetition_time=480,
        fill=15,
    )
    files = files + [(f"t1b-{index}.dcm", blob) for index, blob in enumerate(extra)]
    waiting = _upload(client, files)
    assert waiting["status"] == "awaiting_review"
    assert waiting["reader_intervention_possible"] is True
    assert waiting["similarity"]["status"] == "not_run"
    by_description = {row["series_description"]: row["series_instance_uid"] for row in waiting["series"]}
    confirmed = client.post(
        f"/api/v1/dicom/studies/{waiting['study_row_id']}/modality-confirmation",
        json={
            "assignments": [
                {"series_instance_uid": by_description["AX T1"], "modality": "t1", "reason": "pre-contrast"},
                {"series_instance_uid": by_description["AX T1 GAD"], "modality": "t1ce"},
                {"series_instance_uid": by_description["AX T2"], "modality": "t2"},
                {"series_instance_uid": by_description["AX FLAIR"], "modality": "flair"},
            ]
        },
    )
    assert confirmed.status_code == 202, confirmed.text
    wait_for_job(client, confirmed.json()["job_id"])
    body = client.get(f"/api/v1/dicom/studies/{waiting['study_row_id']}").json()
    assert len(body["runs"]) == 2
    assert body["runs"][0]["status"] == "awaiting_review"
    assert body["status"] == "refused"
    assert body["inference_eligible"] is False
    assert body["error_code"] == "missing_required_training_contract_parameter"


def test_dicomweb_is_refused_when_unconfigured(client: TestClient) -> None:
    response = client.get("/api/v1/dicomweb/studies")
    assert response.status_code == 409
    assert response.json()["error"] == "DICOMWEB_NOT_CONFIGURED"
    profile = client.get("/api/v1/dicom/profile")
    assert profile.status_code == 200
    assert profile.json()["clinical_validation"] is False
    assert profile.json()["enhanced_mr"] == "refused"


def test_recovery_keeps_a_stored_refusal(client: TestClient, tmp_path: Path) -> None:
    body = _upload(client, four_modality_study())
    session = SessionLocal()
    try:
        job = session.get(JobRecord, body["job_id"])
        assert job is not None
        runs_before = (
            session.query(DicomPreprocessingRunRecord)
            .filter(DicomPreprocessingRunRecord.job_id == job.job_id)
            .count()
        )
        job.status = JobStatus.RUNNING.value
        job.worker_id = "dead-worker"
        job.lease_expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
        session.commit()
        report = recover_jobs(
            session,
            upload_root=Path(get_settings().upload_dir),
            max_attempts=2,
            visibility_timeout_seconds=30,
        )
        session.commit()
        assert body["job_id"] in report.completed
        session.refresh(job)
        assert job.status == JobStatus.COMPLETED.value
        runs_after = (
            session.query(DicomPreprocessingRunRecord)
            .filter(DicomPreprocessingRunRecord.job_id == job.job_id)
            .count()
        )
        assert runs_after == runs_before
    finally:
        session.close()


def test_recovery_requeues_an_interrupted_run(client: TestClient) -> None:
    body = _upload(client, four_modality_study())
    session = SessionLocal()
    try:
        job = session.get(JobRecord, body["job_id"])
        assert job is not None
        run = (
            session.query(DicomPreprocessingRunRecord)
            .filter(DicomPreprocessingRunRecord.job_id == job.job_id)
            .one()
        )
        run.status = "running"
        document = json.loads(run.provenance_json)
        document["status"] = "running"
        run.provenance_json = json.dumps(document)
        job.status = JobStatus.RUNNING.value
        job.worker_id = "dead-worker"
        job.lease_expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
        session.commit()
        report = recover_jobs(
            session,
            upload_root=Path(get_settings().upload_dir),
            max_attempts=2,
            visibility_timeout_seconds=30,
        )
        session.commit()
        session.refresh(job)
        session.refresh(run)
        assert job.job_id in report.requeued
        assert job.status == JobStatus.QUEUED.value
        assert run.status == "failed"
        assert json.loads(run.provenance_json)["reason_code"] == "worker_interrupted"
    finally:
        session.close()


def test_delete_is_refused_while_the_dicom_job_is_queued(client: TestClient, monkeypatch) -> None:
    from app.services import job_queue as job_queue_module

    def never_runs(self, item):  # noqa: ANN001, ARG002
        return None

    monkeypatch.setattr(job_queue_module.JobQueue, "_execute_job", never_runs)
    response = client.post(
        "/api/v1/dicom/studies",
        files=[("files", (name, blob, "application/dicom")) for name, blob in four_modality_study()],
    )
    assert response.status_code == 202, response.text
    case_id = response.json()["case_id"]
    deleted = client.delete(f"/api/v1/cases/{case_id}")
    assert deleted.status_code == 409
    assert deleted.json()["error"] == "CASE_HAS_ACTIVE_JOB"
