"""Per-user isolation of cases, scans, jobs, results, reports and artifacts.

User B holds a valid session throughout; every attempt to reach user A's
resources must fail exactly as if the identifier did not exist (404), so
B cannot even confirm that A's identifiers are real.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.db.models import CaseRecord, JobRecord
from app.db.session import SessionLocal
from tests.conftest import (
    authenticate,
    create_ready_case_files,
    file_tuple,
    wait_for_job,
    write_nifti,
)


@pytest.fixture
def owner_job(client: TestClient, tmp_path: Path) -> dict:
    """User A (the default `client`) runs a complete mock-inference job."""
    files = create_ready_case_files(client, tmp_path)
    accepted = client.post("/api/v1/predict", files=files)
    assert accepted.status_code == 202, accepted.text
    job = wait_for_job(client, accepted.json()["job_id"])
    assert job["status"] == "COMPLETED", job
    return job


@pytest.fixture
def intruder(app) -> TestClient:
    """User B: a different, fully authenticated account on the same server."""
    other = TestClient(app)
    authenticate(other, email="intruder@example.com", full_name="Other User")
    return other


def test_job_and_case_are_recorded_against_the_creating_user(
    client: TestClient, owner_job: dict
) -> None:
    me = client.get("/api/v1/auth/me").json()["user"]
    with SessionLocal() as db:
        assert db.get(JobRecord, owner_job["job_id"]).user_id == me["id"]
        assert db.get(CaseRecord, owner_job["case_id"]).user_id == me["id"]


def test_owner_can_access_all_of_their_resources(client: TestClient, owner_job: dict) -> None:
    case_id, job_id, result_id = owner_job["case_id"], owner_job["job_id"], owner_job["result_id"]
    for path in (
        f"/api/v1/cases/{case_id}",
        f"/api/v1/cases/{case_id}/artifacts/t1",
        f"/api/v1/cases/{case_id}/artifacts/segmentation",
        f"/api/v1/jobs/{job_id}",
        f"/api/v1/results/{result_id}",
        f"/api/v1/results/{result_id}/measurements",
        f"/api/v1/results/{result_id}/report",
        f"/api/v1/results/{result_id}/artifacts/segmentation",
    ):
        assert client.get(path).status_code == 200, path
    listed = client.get("/api/v1/jobs").json()
    assert [job["job_id"] for job in listed] == [job_id]


def test_user_cannot_access_another_users_job(intruder: TestClient, owner_job: dict) -> None:
    response = intruder.get(f"/api/v1/jobs/{owner_job['job_id']}")
    assert response.status_code == 404
    assert response.json()["error"] == "JOB_NOT_FOUND"
    assert intruder.get("/api/v1/jobs").json() == []


def test_user_cannot_access_another_users_result(intruder: TestClient, owner_job: dict) -> None:
    result_id = owner_job["result_id"]
    for path in (
        f"/api/v1/results/{result_id}",
        f"/api/v1/results/{result_id}/measurements",
        f"/api/v1/results/{result_id}/artifacts/segmentation",
    ):
        response = intruder.get(path)
        assert response.status_code == 404, path
        assert response.json()["error"] == "RESULT_NOT_FOUND"


def test_user_cannot_access_another_users_report(intruder: TestClient, owner_job: dict) -> None:
    response = intruder.get(f"/api/v1/results/{owner_job['result_id']}/report")
    assert response.status_code == 404
    assert response.json()["error"] == "RESULT_NOT_FOUND"


@pytest.mark.parametrize("artifact", ["t1", "t1ce", "t2", "flair", "segmentation"])
def test_user_cannot_download_another_users_scans_or_masks(
    intruder: TestClient, owner_job: dict, artifact: str
) -> None:
    response = intruder.get(f"/api/v1/cases/{owner_job['case_id']}/artifacts/{artifact}")
    assert response.status_code == 404
    assert response.json()["error"] == "CASE_NOT_FOUND"
    assert response.headers["content-type"].startswith("application/json")


def test_user_cannot_read_modify_or_run_another_users_case(
    client: TestClient, intruder: TestClient, tmp_path: Path
) -> None:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    t1 = write_nifti(tmp_path / "t1.nii.gz")

    assert intruder.get(f"/api/v1/cases/{case_id}").status_code == 404
    upload = intruder.post(f"/api/v1/cases/{case_id}/files/t1", files={"file": file_tuple(t1)})
    assert upload.status_code == 404
    assert intruder.post(f"/api/v1/cases/{case_id}/complete").status_code == 404
    assert intruder.post(f"/api/v1/cases/{case_id}/predict").status_code == 404

    # Nothing B attempted changed A's case.
    body = client.get(f"/api/v1/cases/{case_id}").json()
    assert body["files"] == []
    assert body["status"] == "CREATED"


def test_ownership_error_is_identical_to_a_missing_resource(
    intruder: TestClient, owner_job: dict
) -> None:
    real = intruder.get(f"/api/v1/jobs/{owner_job['job_id']}").json()
    missing = intruder.get("/api/v1/jobs/00000000-0000-0000-0000-000000000000").json()
    real.pop("request_id")
    missing.pop("request_id")
    assert real == missing


def test_unauthenticated_requests_cannot_reach_medical_data(
    anon_client: TestClient, owner_job: dict, tmp_path: Path
) -> None:
    case_id, job_id, result_id = owner_job["case_id"], owner_job["job_id"], owner_job["result_id"]
    for method, path in (
        ("get", f"/api/v1/cases/{case_id}"),
        ("get", f"/api/v1/cases/{case_id}/artifacts/t1"),
        ("get", f"/api/v1/jobs/{job_id}"),
        ("get", "/api/v1/jobs"),
        ("get", f"/api/v1/results/{result_id}"),
        ("get", f"/api/v1/results/{result_id}/measurements"),
        ("get", f"/api/v1/results/{result_id}/report"),
        ("get", f"/api/v1/results/{result_id}/artifacts/segmentation"),
        ("post", "/api/v1/cases"),
        ("post", f"/api/v1/cases/{case_id}/predict"),
        ("post", "/api/v1/voice/session"),
    ):
        response = getattr(anon_client, method)(path)
        assert response.status_code == 401, (method, path)
        assert response.json()["error"] == "AUTH_REQUIRED"

    files = create_ready_case_files(anon_client, tmp_path / "anon")
    assert anon_client.post("/api/v1/predict", files=files).status_code == 401
    # Public endpoints stay public (Render health checks).
    assert anon_client.get("/api/v1/health").status_code == 200


def test_legacy_cases_without_an_owner_are_visible_to_nobody(
    client: TestClient, intruder: TestClient
) -> None:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    with SessionLocal() as db:
        db.get(CaseRecord, case_id).user_id = None
        db.commit()
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 404
    assert intruder.get(f"/api/v1/cases/{case_id}").status_code == 404


def test_signed_out_owner_loses_access(client: TestClient, owner_job: dict) -> None:
    assert client.post("/api/v1/auth/logout").status_code == 204
    assert client.get(f"/api/v1/jobs/{owner_job['job_id']}").status_code == 401
