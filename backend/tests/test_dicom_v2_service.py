"""clinical-dicom-v2 through the real upload, job worker and predict endpoints (Item 20, ED-7).

The toolchain is the shape-faithful fake from test_dicom_v2_pipeline; synthetic objects only.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.db.models import DicomPreprocessingRunRecord
from app.db.session import SessionLocal
from app.dicom import service as dicom_service
from app.dicom.contract import DICOM_INFERENCE_HANDOFF_NOT_ENABLED, REGISTRATION_FAILURE
from app.dicom.preprocess_engine import Outcome
from tests.dicom_factory import PATIENT_SENTINEL, four_modality_study
from tests.test_dicom_api import _upload
from tests.test_dicom_v2_pipeline import FakeEngine


def _use_fake(monkeypatch, tmp_path: Path, **kwargs) -> FakeEngine:
    engine = FakeEngine(tmp_path, **kwargs)
    monkeypatch.setattr(dicom_service, "_configured_engine",
                        lambda: (engine, {"configured": True, "verified": True, "problems": []}))
    return engine


def _latest_run(case_id: str) -> DicomPreprocessingRunRecord:
    with SessionLocal() as session:
        return (session.query(DicomPreprocessingRunRecord)
                .filter(DicomPreprocessingRunRecord.case_id == case_id)
                .order_by(DicomPreprocessingRunRecord.attempt.desc()).first())


def test_contract_passing_study_is_recorded_but_never_handed_to_inference(client: TestClient, monkeypatch, tmp_path):
    engine = _use_fake(monkeypatch, tmp_path)
    body = _upload(client, four_modality_study())
    assert engine.calls == ["register", "skull_strip"]
    assert body["error_code"] == DICOM_INFERENCE_HANDOFF_NOT_ENABLED
    assert body["inference_eligible"] is False
    assert PATIENT_SENTINEL not in json.dumps(body)

    run = _latest_run(body["case_id"])
    assert run.profile == "clinical-dicom-v2" and run.inference_eligible is False
    doc = json.loads(run.provenance_json)
    assert doc["contract_passed"] is True and doc["eligibility_problems"] == []
    assert doc["toolchain"]["verified"] is True
    assert set(doc["model_inputs"]) == {"t1", "t1ce", "t2", "flair"}

    root = Path(get_settings().upload_dir) / "cases" / body["case_id"]
    assert list((root / "input").glob("*.nii*")) == []          # nothing reached the inference input folder
    assert all(Path(v["path"]).is_relative_to(root / "dicom" / "preprocessed") for v in doc["model_inputs"].values())

    predicted = client.post(f"/api/v1/cases/{body['case_id']}/predict")
    assert predicted.status_code == 409 and predicted.json()["error"] == "INVALID_CASE_STATE"


def test_v2_refusal_keeps_its_pipeline_reason(client: TestClient, monkeypatch, tmp_path):
    _use_fake(monkeypatch, tmp_path, register=Outcome(False, REGISTRATION_FAILURE, "synthetic failure"))
    body = _upload(client, four_modality_study())
    assert body["status"] == "refused" and body["error_code"] == REGISTRATION_FAILURE
    doc = json.loads(_latest_run(body["case_id"]).provenance_json)
    assert doc["contract_passed"] is False and doc["profile"] == "clinical-dicom-v2"
    assert client.post(f"/api/v1/cases/{body['case_id']}/predict").status_code == 409


def test_unverified_toolchain_falls_back_to_v1(client: TestClient, monkeypatch):
    from app.dicom import preprocess_engine

    class Broken:
        device, threads, timeout_s = "cpu", 1, 60

        def problems(self):
            return ["atlas_sha256_mismatch"]

    monkeypatch.setattr(preprocess_engine.Toolchain, "from_settings", staticmethod(lambda _s: Broken()))
    body = _upload(client, four_modality_study())
    assert body["error_code"] == "missing_required_training_contract_parameter"
    doc = json.loads(_latest_run(body["case_id"]).provenance_json)
    assert doc["profile"] == "clinical-dicom-v1"
    assert doc["toolchain"] == {"configured": True, "verified": False, "problems": ["atlas_sha256_mismatch"]}


def test_unconfigured_toolchain_is_v1(client: TestClient):
    body = _upload(client, four_modality_study())
    doc = json.loads(_latest_run(body["case_id"]).provenance_json)
    assert doc["profile"] == "clinical-dicom-v1" and doc["toolchain"]["configured"] is False
    assert doc["contract_passed"] is False
