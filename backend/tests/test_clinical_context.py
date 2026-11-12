"""Demographic and clinical context.

Entered by a user, stored on the subject, shown beside the model output.
The grade model, the tumour-type classifier, and segmentation do not receive
it. A null steroid dose is not zero. Nothing here adjusts a grade.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

from fastapi.testclient import TestClient
from pypdf import PdfReader
from sqlalchemy import create_engine, inspect as sa_inspect, text
from io import BytesIO

from app.core.config import get_settings
from app.db.models import JobRecord, ResultRecord
from app.db.session import SessionLocal
from app.inference.classification.base import ClassificationService
from app.inference.classification.service import TumourTypeClassificationService
from app.inference.classification.unavailable import UnavailableClassificationService
from app.inference.grade.service import WhoGradeService
from app.inference.grade.unavailable import UnavailableWhoGradeService
from app.inference.mock import MockInferenceService
from app.inference.pytorch_service import RealBraTSInferenceService
from app.services.clinical_context import (
    CLINICAL_CONTEXT_DISCLAIMER,
    display_optional_number,
    display_sex,
)
from app.services.job_queue import JobQueue
from tests.conftest import authenticate, create_ready_case_files, wait_for_job

SYMPTOM = "olfactory hallucination at presentation"
BANNED_KEYS = {
    "age",
    "age_years",
    "sex",
    "kps",
    "presenting_symptoms",
    "baseline_steroid_dose_mg",
    "clinical_context",
    "adjusted_grade",
    "age_adjusted_grade",
}
CALL_KEYS = {
    "case_dir",
    "output_dir",
    "segmentation_path",
    "case_id",
    "job_id",
    "has_ground_truth",
}


def _subject(client: TestClient, label: str = "SUBJ-CTX") -> str:
    response = client.post("/api/v1/subjects", json={"label": label})
    assert response.status_code == 201, response.text
    return response.json()["subject_id"]


def _save(client: TestClient, subject_id: str, **payload) -> dict:
    response = client.put(
        f"/api/v1/subjects/{subject_id}/clinical-context", json=payload
    )
    assert response.status_code == 200, response.text
    return response.json()


def _get(client: TestClient, subject_id: str) -> dict:
    response = client.get(f"/api/v1/subjects/{subject_id}/clinical-context")
    assert response.status_code == 200, response.text
    return response.json()


def _ready_case(client: TestClient, tmp_path: Path) -> str:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    for modality, payload in create_ready_case_files(client, tmp_path).items():
        assert (
            client.post(
                f"/api/v1/cases/{case_id}/files/{modality}", files={"file": payload}
            ).status_code
            == 200
        )
    assert client.post(f"/api/v1/cases/{case_id}/complete").status_code == 200
    return case_id


def _scalar(sql: str):
    engine = create_engine(get_settings().database_url)
    with engine.connect() as connection:
        return connection.execute(text(sql)).scalar()


def _walk_keys(value: object, found: set[str]) -> None:
    if isinstance(value, dict):
        found.update(str(key) for key in value)
        for item in value.values():
            _walk_keys(item, found)
    elif isinstance(value, list):
        for item in value:
            _walk_keys(item, found)


def _flat_pdf(data: bytes) -> str:
    pages = [page.extract_text() or "" for page in PdfReader(BytesIO(data)).pages]
    return " ".join(" ".join(pages).split())


# ── Disclaimer and display rules ─────────────────────────────────────────────


def test_disclaimer_is_section_7_10_verbatim() -> None:
    raw = (Path(__file__).resolve().parents[2] / "target.md").read_text()
    lines: list[str] = []
    capture = False
    for line in raw.splitlines():
        if line.startswith("**§7.10"):
            capture = True
            continue
        if capture and line.startswith("**§7.11"):
            break
        if capture and line.startswith(">"):
            lines.append(line.lstrip(">").strip())
    assert " ".join(line for line in lines if line) == CLINICAL_CONTEXT_DISCLAIMER
    assert "adjusted for them" in CLINICAL_CONTEXT_DISCLAIMER
    assert "image-only" in CLINICAL_CONTEXT_DISCLAIMER


def test_zero_is_not_rendered_as_not_recorded() -> None:
    assert display_optional_number(None) == "not recorded"
    assert display_optional_number(0) == "0"
    assert display_optional_number(0.0) == "0"
    assert display_optional_number(4) == "4"
    assert display_sex(None) == "not recorded"
    assert display_sex("unknown") == "Unknown"


# ── Persistence and API ──────────────────────────────────────────────────────


def test_no_record_is_explicit_and_does_not_invent_values(client: TestClient) -> None:
    subject_id = _subject(client)

    body = _get(client, subject_id)

    assert body["has_record"] is False
    assert body["context"] is None
    assert body["disclaimer"] == CLINICAL_CONTEXT_DISCLAIMER
    assert body["age_unit"] == "years"
    assert body["steroid_dose_unit"] == "mg/day dexamethasone-equivalent"


def test_a_complete_record_is_stored_and_retrieved(client: TestClient) -> None:
    subject_id = _subject(client)

    saved = _save(
        client,
        subject_id,
        age_years=64,
        sex="female",
        kps=80,
        presenting_symptoms=SYMPTOM,
        baseline_steroid_dose_mg=4,
    )

    assert saved["has_record"] is True
    context = saved["context"]
    assert context["age_years"] == 64
    assert context["sex"] == "female"
    assert context["kps"] == 80
    assert context["presenting_symptoms"] == SYMPTOM
    assert context["baseline_steroid_dose_mg"] == 4
    assert context["subject_id"] == subject_id
    assert context["created_at"]
    assert context["updated_at"]
    assert saved["disclaimer"] == CLINICAL_CONTEXT_DISCLAIMER

    again = _get(client, subject_id)["context"]
    assert again["clinical_context_id"] == context["clinical_context_id"]
    assert again["presenting_symptoms"] == SYMPTOM


def test_a_partial_record_leaves_the_other_fields_null(client: TestClient) -> None:
    subject_id = _subject(client)

    context = _save(client, subject_id, age_years=70, sex="male")["context"]

    assert context["age_years"] == 70
    assert context["sex"] == "male"
    assert context["kps"] is None
    assert context["presenting_symptoms"] is None
    assert context["baseline_steroid_dose_mg"] is None
    assert _scalar("SELECT baseline_steroid_dose_mg FROM clinical_context_records") is None
    assert _scalar("SELECT kps FROM clinical_context_records") is None


def test_an_all_null_record_can_be_saved(client: TestClient) -> None:
    subject_id = _subject(client)

    body = _save(client, subject_id)

    assert body["has_record"] is True
    context = body["context"]
    assert context["age_years"] is None
    assert context["sex"] is None
    assert context["kps"] is None
    assert context["presenting_symptoms"] is None
    assert context["baseline_steroid_dose_mg"] is None
    assert _scalar("SELECT baseline_steroid_dose_mg FROM clinical_context_records") is None


def test_updating_one_field_keeps_the_others(client: TestClient) -> None:
    subject_id = _subject(client)
    _save(
        client,
        subject_id,
        age_years=64,
        sex="female",
        kps=80,
        presenting_symptoms=SYMPTOM,
        baseline_steroid_dose_mg=4,
    )

    context = _save(client, subject_id, kps=90)["context"]

    assert context["kps"] == 90
    assert context["age_years"] == 64
    assert context["sex"] == "female"
    assert context["presenting_symptoms"] == SYMPTOM
    assert context["baseline_steroid_dose_mg"] == 4
    assert _scalar("SELECT COUNT(*) FROM clinical_context_records") == 1


def test_explicit_zero_steroid_dose_is_not_a_missing_dose(client: TestClient) -> None:
    subject_id = _subject(client)

    zero = _save(client, subject_id, baseline_steroid_dose_mg=0)["context"]
    assert zero["baseline_steroid_dose_mg"] == 0
    assert _scalar("SELECT baseline_steroid_dose_mg FROM clinical_context_records") == 0

    cleared = _save(client, subject_id, baseline_steroid_dose_mg=None)["context"]
    assert cleared["baseline_steroid_dose_mg"] is None
    assert _scalar("SELECT baseline_steroid_dose_mg FROM clinical_context_records") is None

    # A later update that does not mention the dose must not turn the null into zero.
    kept = _save(client, subject_id, age_years=0)["context"]
    assert kept["age_years"] == 0
    assert kept["baseline_steroid_dose_mg"] is None


def test_unknown_sex_is_stored_and_omitted_sex_stays_null(client: TestClient) -> None:
    subject_id = _subject(client)

    unknown = _save(client, subject_id, sex="unknown")["context"]
    assert unknown["sex"] == "unknown"

    other = _subject(client, "SUBJ-NO-SEX")
    assert _save(client, other, age_years=40)["context"]["sex"] is None


def test_clinical_text_is_preserved_exactly(client: TestClient) -> None:
    subject_id = _subject(client)
    text = "seizure,  then headache"

    stored = _save(client, subject_id, presenting_symptoms=text)["context"]

    assert stored["presenting_symptoms"] == text
    assert _save(client, subject_id, presenting_symptoms="   ")["context"]["presenting_symptoms"] is None


def test_invalid_values_are_rejected_and_not_clamped(client: TestClient) -> None:
    subject_id = _subject(client)
    _save(client, subject_id, age_years=64, kps=80, baseline_steroid_dose_mg=4)

    def rejected(payload: dict) -> dict:
        response = client.put(
            f"/api/v1/subjects/{subject_id}/clinical-context", json=payload
        )
        assert response.status_code == 422, response.text
        body = response.json()
        assert body["error"] == "validation_error"
        return {item["field"]: item["message"] for item in body["fields"]}

    assert "whole number" in rejected({"age_years": 64.5})["age_years"]
    assert "0 to 130" in rejected({"age_years": 200})["age_years"]
    assert "0 to 130" in rejected({"age_years": -1})["age_years"]
    assert "steps of 10" in rejected({"kps": 15})["kps"]
    assert "steps of 10" in rejected({"kps": 110})["kps"]
    assert "steps of 10" in rejected({"kps": -10})["kps"]
    assert "null" in rejected({"baseline_steroid_dose_mg": -1})["baseline_steroid_dose_mg"].lower()
    assert "number" in rejected({"baseline_steroid_dose_mg": "high"})["baseline_steroid_dose_mg"]
    assert "female" in rejected({"sex": "probably"})["sex"]
    assert "adjusted_grade" in rejected({"adjusted_grade": 4})
    too_long = "x" * 501
    assert "500" in rejected({"presenting_symptoms": too_long})["presenting_symptoms"]
    assert too_long not in client.put(
        f"/api/v1/subjects/{subject_id}/clinical-context",
        json={"presenting_symptoms": too_long},
    ).text

    kept = _get(client, subject_id)["context"]
    assert kept["age_years"] == 64
    assert kept["kps"] == 80
    assert kept["baseline_steroid_dose_mg"] == 4


def test_context_does_not_overwrite_pathology_or_a_rano_steroid_dose(
    client: TestClient,
) -> None:
    subject_id = _subject(client)
    case_id = client.post("/api/v1/cases").json()["case_id"]
    assert (
        client.patch(
            f"/api/v1/cases/{case_id}",
            json={"subject_id": subject_id, "study_date": "2026-01-01"},
        ).status_code
        == 200
    )
    assert (
        client.put(
            f"/api/v1/subjects/{subject_id}/pathology",
            json={"who_grade": 3, "idh_status": "mutant"},
        ).status_code
        == 200
    )
    assert (
        client.put(
            f"/api/v1/cases/{case_id}/rano",
            json={"steroid_dose_mg": 4, "spd_mm2": 1000},
        ).status_code
        == 200
    )

    _save(client, subject_id, age_years=55, baseline_steroid_dose_mg=0)

    pathology = client.get(f"/api/v1/subjects/{subject_id}/pathology").json()["pathology"]
    assert pathology["who_grade"] == 3
    assert pathology["idh_status"] == "mutant"
    rano = client.get(f"/api/v1/cases/{case_id}/rano").json()
    assert rano["steroid_dose_mg"] == 4
    assert _get(client, subject_id)["context"]["baseline_steroid_dose_mg"] == 0


def test_another_account_cannot_read_or_write_the_record(client: TestClient, app) -> None:
    subject_id = _subject(client)
    _save(client, subject_id, age_years=64, presenting_symptoms=SYMPTOM)

    attacker = TestClient(app)
    authenticate(attacker, email="ctx-other@example.com")

    assert attacker.get(f"/api/v1/subjects/{subject_id}/clinical-context").status_code == 404
    assert (
        attacker.put(
            f"/api/v1/subjects/{subject_id}/clinical-context", json={"age_years": 10}
        ).status_code
        == 404
    )
    assert attacker.delete(f"/api/v1/subjects/{subject_id}/clinical-context").status_code == 404
    assert _get(client, subject_id)["context"]["age_years"] == 64
    assert _get(client, subject_id)["context"]["presenting_symptoms"] == SYMPTOM


def test_a_missing_subject_is_not_found(client: TestClient) -> None:
    missing = "00000000-0000-0000-0000-000000000000"
    assert client.get(f"/api/v1/subjects/{missing}/clinical-context").status_code == 404
    assert (
        client.put(
            f"/api/v1/subjects/{missing}/clinical-context", json={"age_years": 40}
        ).status_code
        == 404
    )


def test_deleting_the_record_leaves_imaging_and_a_second_delete_is_harmless(
    client: TestClient,
) -> None:
    subject_id = _subject(client)
    case_id = client.post("/api/v1/cases").json()["case_id"]
    client.patch(f"/api/v1/cases/{case_id}", json={"subject_id": subject_id})
    _save(client, subject_id, age_years=64)

    assert client.delete(f"/api/v1/subjects/{subject_id}/clinical-context").status_code == 204
    assert _get(client, subject_id)["has_record"] is False
    assert client.delete(f"/api/v1/subjects/{subject_id}/clinical-context").status_code == 204
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 200


def test_deleting_a_subject_removes_its_context_record(client: TestClient) -> None:
    subject_id = _subject(client)
    _save(client, subject_id, kps=100)

    assert client.delete(f"/api/v1/subjects/{subject_id}").status_code == 204
    assert _scalar("SELECT COUNT(*) FROM clinical_context_records") == 0


def test_the_table_is_created_with_nullable_columns(client: TestClient) -> None:
    # The client fixture boots the app, which creates missing tables.
    engine = create_engine(get_settings().database_url)
    inspector = sa_inspect(engine)
    assert "clinical_context_records" in inspector.get_table_names()
    columns = {column["name"]: column for column in inspector.get_columns("clinical_context_records")}
    for name in (
        "age_years",
        "sex",
        "kps",
        "presenting_symptoms",
        "baseline_steroid_dose_mg",
    ):
        assert columns[name]["nullable"] is True
    indexes = inspector.get_indexes("clinical_context_records")
    assert any(index["column_names"] == ["subject_id"] and index["unique"] for index in indexes)


def test_activity_records_field_names_and_not_the_symptom_text(
    client: TestClient, caplog
) -> None:
    subject_id = _subject(client)
    with caplog.at_level("INFO"):
        _save(
            client,
            subject_id,
            age_years=64,
            sex="unknown",
            presenting_symptoms=SYMPTOM,
            baseline_steroid_dose_mg=0,
        )

    response = client.get("/api/v1/activity")
    assert response.status_code == 200
    recorded = next(
        event for event in response.json()["events"] if event["action"] == "clinical_context.recorded"
    )
    assert set(recorded["changed_fields"]) == {
        "age_years",
        "sex",
        "presenting_symptoms",
        "baseline_steroid_dose_mg",
    }
    assert SYMPTOM not in json.dumps(recorded)
    assert "unknown" not in json.dumps(recorded["changed_fields"])
    matched = [
        record
        for record in caplog.records
        if record.getMessage() == "clinical_context_recorded"
    ]
    assert matched
    assert all(SYMPTOM not in str(record.__dict__) for record in matched)


def test_saving_context_does_not_create_a_job(client: TestClient) -> None:
    subject_id = _subject(client)
    with SessionLocal() as session:
        before = session.query(JobRecord).count()

    _save(client, subject_id, age_years=64, kps=70, presenting_symptoms=SYMPTOM)
    _save(client, subject_id, baseline_steroid_dose_mg=0)

    with SessionLocal() as session:
        assert session.query(JobRecord).count() == before


# ── Model independence ───────────────────────────────────────────────────────


def _parameter_names(function) -> set[str]:
    return set(inspect.signature(function).parameters) - {"self"}


def test_model_call_signatures_take_no_clinical_fields() -> None:
    functions = [
        WhoGradeService.predict,
        UnavailableWhoGradeService.predict,
        ClassificationService.classify,
        TumourTypeClassificationService.classify,
        UnavailableClassificationService.classify,
        RealBraTSInferenceService.predict,
        MockInferenceService.predict,
        JobQueue._grade_case,
        JobQueue._classify_case,
    ]
    for function in functions:
        names = _parameter_names(function)
        assert names.isdisjoint(BANNED_KEYS), function
        assert names <= CALL_KEYS, function


def test_inference_modules_do_not_reference_the_context_record() -> None:
    root = Path(__file__).resolve().parents[1] / "app"
    paths = [
        root / "services" / "job_queue.py",
        root / "services" / "report_pdf.py",
        root / "inference" / "grade" / "service.py",
        root / "inference" / "classification" / "service.py",
        root / "inference" / "pytorch_service.py",
        root / "inference" / "mock.py",
    ]
    tokens = (
        "age_years",
        "presenting_symptoms",
        "baseline_steroid_dose",
        "clinical_context",
        "ClinicalContext",
    )
    for path in paths:
        source = path.read_text()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "clinical_context" in node.module:
                raise AssertionError(f"{path} imports clinical context")
        for token in tokens:
            assert token not in source, f"{token} in {path}"


def _install_spies(app, monkeypatch) -> list[tuple[str, dict]]:
    queue = app.state.job_queue
    calls: list[tuple[str, dict]] = []
    original_predict = queue._inference_service.predict
    original_classify = queue._classify_case
    original_grade = queue._grade_case

    def _record(kind: str, function, args, kwargs) -> dict:
        bound = inspect.signature(function).bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        arguments.pop("self", None)
        calls.append((kind, arguments))
        return arguments

    def spy_predict(*args, **kwargs):
        _record("segmentation", original_predict, args, kwargs)
        return original_predict(*args, **kwargs)

    def spy_classify(*args, **kwargs):
        _record("classification", original_classify, args, kwargs)
        return original_classify(*args, **kwargs)

    def spy_grade(*args, **kwargs):
        _record("grade", original_grade, args, kwargs)
        return original_grade(*args, **kwargs)

    monkeypatch.setattr(queue._inference_service, "predict", spy_predict)
    monkeypatch.setattr(queue, "_classify_case", spy_classify)
    monkeypatch.setattr(queue, "_grade_case", spy_grade)
    return calls


def _assert_calls_are_image_only(calls: list[tuple[str, dict]]) -> None:
    assert {kind for kind, _ in calls} == {"segmentation", "classification", "grade"}
    for _, arguments in calls:
        assert set(arguments) <= CALL_KEYS
        assert set(arguments).isdisjoint(BANNED_KEYS)
        blob = repr(arguments)
        assert SYMPTOM not in blob
        assert "baseline_steroid_dose_mg" not in blob


def _metadata_keys(result_id: str) -> set[str]:
    with SessionLocal() as session:
        result = session.query(ResultRecord).filter_by(result_id=result_id).one()
        metadata = json.loads(result.metadata_json or "{}")
    found: set[str] = set()
    _walk_keys(metadata, found)
    return found


def test_a_stored_context_is_not_passed_into_inference(
    client: TestClient, app, tmp_path: Path, monkeypatch
) -> None:
    subject_id = _subject(client)
    _save(
        client,
        subject_id,
        age_years=71,
        sex="female",
        kps=80,
        presenting_symptoms=SYMPTOM,
        baseline_steroid_dose_mg=0,
    )
    case_id = _ready_case(client, tmp_path)
    assert (
        client.patch(
            f"/api/v1/cases/{case_id}",
            json={"subject_id": subject_id, "study_date": "2026-04-01"},
        ).status_code
        == 200
    )
    calls = _install_spies(app, monkeypatch)

    job = client.post(f"/api/v1/cases/{case_id}/predict").json()
    completed = wait_for_job(client, job["job_id"], timeout=30)
    assert completed["status"] == "COMPLETED"
    result_id = completed["result_id"]

    _assert_calls_are_image_only(calls)
    assert _metadata_keys(result_id).isdisjoint(BANNED_KEYS)
    with SessionLocal() as session:
        stored = session.query(ResultRecord).filter_by(result_id=result_id).one()
        assert SYMPTOM not in (stored.metadata_json or "")
        metadata_before = stored.metadata_json
        measurements_before = stored.measurements_json
    result_before = client.get(f"/api/v1/results/{result_id}").json()

    calls.clear()
    _save(client, subject_id, kps=50)
    assert calls == []
    assert client.get(f"/api/v1/results/{result_id}").json() == result_before
    with SessionLocal() as session:
        stored = session.query(ResultRecord).filter_by(result_id=result_id).one()
        assert stored.metadata_json == metadata_before
        assert stored.measurements_json == measurements_before
        assert session.query(JobRecord).count() == 1
    kept = _get(client, subject_id)["context"]
    assert kept["kps"] == 50
    assert kept["age_years"] == 71
    assert kept["presenting_symptoms"] == SYMPTOM
    assert kept["baseline_steroid_dose_mg"] == 0

    packet = client.post(f"/api/v1/cases/{case_id}/tumor-board-packet.pdf", json={})
    assert packet.status_code == 200, packet.text
    flat = _flat_pdf(packet.content)
    assert CLINICAL_CONTEXT_DISCLAIMER in flat
    assert SYMPTOM in flat
    assert "Age (years): 71" in flat
    assert "Baseline steroid dose (mg/day, dexamethasone-equivalent): 0" in flat
    assert "Entered by a user. Not a model finding." in flat
    preview = client.get(f"/api/v1/cases/{case_id}/tumor-board-packet").json()
    section = next(item for item in preview["sections"] if item["id"] == "clinical_context")
    assert section["status"] == "included"
    assert CLINICAL_CONTEXT_DISCLAIMER in section["detail"]
    assert SYMPTOM not in section["detail"]


def test_inference_completes_when_the_context_record_is_absent(
    client: TestClient, app, tmp_path: Path, monkeypatch
) -> None:
    case_id = _ready_case(client, tmp_path)
    calls = _install_spies(app, monkeypatch)

    job = client.post(f"/api/v1/cases/{case_id}/predict").json()
    completed = wait_for_job(client, job["job_id"], timeout=30)

    assert completed["status"] == "COMPLETED"
    _assert_calls_are_image_only(calls)
    assert _metadata_keys(completed["result_id"]).isdisjoint(BANNED_KEYS)


def test_inference_completes_when_every_context_field_is_null(
    client: TestClient, app, tmp_path: Path, monkeypatch
) -> None:
    subject_id = _subject(client)
    _save(client, subject_id)
    case_id = _ready_case(client, tmp_path)
    client.patch(
        f"/api/v1/cases/{case_id}",
        json={"subject_id": subject_id, "study_date": "2026-05-01"},
    )
    calls = _install_spies(app, monkeypatch)

    job = client.post(f"/api/v1/cases/{case_id}/predict").json()
    completed = wait_for_job(client, job["job_id"], timeout=30)

    assert completed["status"] == "COMPLETED"
    _assert_calls_are_image_only(calls)
    assert _metadata_keys(completed["result_id"]).isdisjoint(BANNED_KEYS)
    assert _get(client, subject_id)["context"]["age_years"] is None
    assert _get(client, subject_id)["context"]["baseline_steroid_dose_mg"] is None


def test_the_packet_states_a_missing_context_and_scrubs_symptom_text(
    client: TestClient,
) -> None:
    subject_id = _subject(client)
    case_id = client.post("/api/v1/cases").json()["case_id"]
    client.patch(f"/api/v1/cases/{case_id}", json={"subject_id": subject_id})

    missing = client.post(f"/api/v1/cases/{case_id}/tumor-board-packet.pdf", json={})
    assert missing.status_code == 200, missing.text
    missing_text = _flat_pdf(missing.content)
    assert CLINICAL_CONTEXT_DISCLAIMER in missing_text
    assert "No demographic or clinical context has been entered." in missing_text

    _save(
        client,
        subject_id,
        age_years=None,
        sex=None,
        presenting_symptoms="see jane@hospital.test tomorrow",
        baseline_steroid_dose_mg=None,
    )
    packet = client.post(f"/api/v1/cases/{case_id}/tumor-board-packet.pdf", json={})
    flat = _flat_pdf(packet.content)
    assert "jane@hospital.test" not in flat
    assert "[redacted]" in flat
    assert "see" in flat and "tomorrow" in flat
    assert CLINICAL_CONTEXT_DISCLAIMER in flat
    assert "not recorded" in flat
    stored = _get(client, subject_id)["context"]["presenting_symptoms"]
    assert stored == "see jane@hospital.test tomorrow"
