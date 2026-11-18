"""ED-15: the research-demonstration DICOM -> segmentation handoff, through the real
upload, job worker and predict endpoints.

The preprocessing toolchain is the shape-faithful fake from test_dicom_v2_pipeline and the
inference backend is the test-wide mock; synthetic DICOM objects only. These tests prove the
plumbing and its fail-closed behaviour, not segmentation quality.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.db.models import CaseRecord, DicomPreprocessingRunRecord, JobRecord
from app.db.session import SessionLocal
from app.dicom.contract import (
    DICOM_INFERENCE_HANDOFF_FAILED,
    DICOM_INFERENCE_HANDOFF_NOT_ENABLED,
    REGISTRATION_FAILURE,
    RESEARCH_DEMO_LABEL,
)
from app.dicom.preprocess_engine import Outcome
from tests.conftest import wait_for_job
from tests.dicom_factory import PATIENT_SENTINEL, four_modality_study
from tests.test_dicom_api import _upload
from tests.test_dicom_v2_service import _use_fake


@pytest.fixture
def handoff_on(monkeypatch):
    monkeypatch.setenv("ENABLE_DICOM_INFERENCE", "true")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(case_id: str) -> DicomPreprocessingRunRecord:
    with SessionLocal() as session:
        return (session.query(DicomPreprocessingRunRecord)
                .filter(DicomPreprocessingRunRecord.case_id == case_id)
                .order_by(DicomPreprocessingRunRecord.attempt.desc()).first())


def _case_root(case_id: str) -> Path:
    return Path(get_settings().upload_dir) / "cases" / case_id


def test_flag_defaults_off():
    assert get_settings().dicom_inference_enabled is False
    assert get_settings().dicom_inference_mode == "research_demo"


def test_contract_passing_study_is_segmented_through_the_shared_path(client: TestClient, monkeypatch, tmp_path,
                                                                      handoff_on):
    engine = _use_fake(monkeypatch, tmp_path)
    body = _upload(client, four_modality_study())
    assert engine.calls == ["register", "skull_strip"]
    assert body["status"] == "preprocessed" and body["error_code"] is None
    assert body["inference_eligible"] is True
    assert body["handoff"]["ok"] is True and body["handoff"]["label"] == RESEARCH_DEMO_LABEL
    assert body["handoff"]["channel_order"] == ["t1", "t1ce", "t2", "flair"]
    assert body["prediction"] and body["prediction"]["job_id"]
    assert PATIENT_SENTINEL not in json.dumps(body)

    job = wait_for_job(client, body["prediction"]["job_id"])
    assert job["status"] == "COMPLETED", job

    case_id = body["case_id"]
    doc = json.loads(_run(case_id).provenance_json)
    root = _case_root(case_id)
    # The inputs the model saw are byte-identical to the contract outputs, in channel order.
    for slot in ("t1", "t1ce", "t2", "flair"):
        attached = root / "input" / f"{slot}.nii.gz"
        assert attached.is_file()
        assert _sha(attached) == doc["model_inputs"][slot]["sha256"] == body["handoff"]["inputs_sha256"][slot]
    assert not any(isinstance(v, str) and str(root) in v for v in body["handoff"].values())

    with SessionLocal() as session:
        case = session.get(CaseRecord, case_id)
        assert case.status == "READY"
        jobs = session.query(JobRecord).filter(JobRecord.case_id == case_id).all()
        assert sorted(j.job_type for j in jobs) == ["DICOM_PREPROCESS", "PREDICT"]   # exactly one inference

    result_json = next((root / "jobs").glob("*/result.json"))
    meta = json.loads(result_json.read_text())
    assert meta["dicom"]["label"] == RESEARCH_DEMO_LABEL
    assert meta["dicom"]["profile"] == "clinical-dicom-v2"
    assert meta["dicom"]["inputs_sha256"] == body["handoff"]["inputs_sha256"]
    assert PATIENT_SENTINEL not in result_json.read_text()

    refreshed = client.get(f"/api/v1/dicom/studies/{body['study_row_id']}").json()
    assert refreshed["prediction"]["status"] == "COMPLETED"

    result = client.get(f"/api/v1/results/{job['result_id']}").json()
    assert result["research_demo"]["label"] == RESEARCH_DEMO_LABEL
    assert result["research_demo"]["profile"] == "clinical-dicom-v2"
    assert result["segmentation"]["available"] is True
    assert PATIENT_SENTINEL not in json.dumps(result)


def test_nifti_results_carry_no_research_demo_label():
    from app.services.result_service import _research_demo_info

    assert _research_demo_info(None) is None
    assert _research_demo_info({"label": ""}) is None
    assert _research_demo_info("x") is None


def test_tampered_model_input_is_refused_and_nothing_reaches_the_model(client: TestClient, monkeypatch, tmp_path,
                                                                       handoff_on):
    from app.dicom import pipeline

    real = pipeline._registered_path

    def tamper(**kwargs):
        document = real(**kwargs)
        if document.get("model_inputs"):
            path = Path(document["model_inputs"]["flair"]["path"])
            path.write_bytes(path.read_bytes() + b"\0")
        return document

    monkeypatch.setattr(pipeline, "_registered_path", tamper)
    _use_fake(monkeypatch, tmp_path)
    body = _upload(client, four_modality_study())
    assert body["status"] == "refused"
    assert body["error_code"] == DICOM_INFERENCE_HANDOFF_FAILED
    assert body["inference_eligible"] is False and body["prediction"] is None
    assert "model_input_sha256_mismatch:flair" in body["handoff"]["problems"]
    root = _case_root(body["case_id"])
    assert list((root / "input").glob("*.nii*")) == []
    assert client.post(f"/api/v1/cases/{body['case_id']}/predict").status_code == 409
    with SessionLocal() as session:
        kinds = [j.job_type for j in session.query(JobRecord).filter(JobRecord.case_id == body["case_id"])]
        assert kinds == ["DICOM_PREPROCESS"]


def test_pipeline_refusal_is_never_handed_off(client: TestClient, monkeypatch, tmp_path, handoff_on):
    _use_fake(monkeypatch, tmp_path, register=Outcome(False, REGISTRATION_FAILURE, "synthetic failure"))
    body = _upload(client, four_modality_study())
    assert body["status"] == "refused" and body["error_code"] == REGISTRATION_FAILURE
    assert body["handoff"] is None and body["prediction"] is None
    assert list((_case_root(body["case_id"]) / "input").glob("*.nii*")) == []


def test_v1_study_is_never_handed_off_even_with_the_flag(client: TestClient, handoff_on):
    body = _upload(client, four_modality_study())
    assert body["error_code"] == "missing_required_training_contract_parameter"
    assert body["handoff"] is None and body["inference_eligible"] is False
    assert client.post(f"/api/v1/cases/{body['case_id']}/predict").status_code == 409


def test_flag_off_keeps_ed7(client: TestClient, monkeypatch, tmp_path):
    _use_fake(monkeypatch, tmp_path)
    body = _upload(client, four_modality_study())
    assert body["error_code"] == DICOM_INFERENCE_HANDOFF_NOT_ENABLED
    assert body["handoff"] is None and body["prediction"] is None
    assert list((_case_root(body["case_id"]) / "input").glob("*.nii*")) == []


def test_unavailable_backend_refuses_without_handoff(client: TestClient, monkeypatch, tmp_path, handoff_on):
    from app.dicom import service as dicom_service

    real = dicom_service.execute_dicom_job

    class Down:
        available = False
        inference_source = "unavailable"

    monkeypatch.setattr(dicom_service, "execute_dicom_job",
                        lambda session, job_id, root, inference_service=None: real(session, job_id, root,
                                                                                  inference_service=Down()))
    _use_fake(monkeypatch, tmp_path)
    body = _upload(client, four_modality_study())
    assert body["status"] == "refused" and body["error_code"] == "dicom_inference_unavailable"
    assert body["prediction"] is None
    assert list((_case_root(body["case_id"]) / "input").glob("*.nii*")) == []
