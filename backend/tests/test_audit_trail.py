"""Roles, mandatory read events, and the hash-chained audit trail.

Owner scoping stays absolute. A role that is allowed to perform an action
still cannot reach another account's record. A role that is denied cannot
perform that action on a record it owns.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from app.auth.models import User
from app.auth.roles import Role
from app.auth.service import AuthService
from app.core.config import get_settings
from app.core.constants import ErrorCode
from app.db.models import ActivityEventRecord, AuditChainHead
from app.db.session import SessionLocal, configure_database
from app.services.activity import ACTIONS, ActivityService
from app.services.audit_chain import (
    AUDIT_TRAIL_DISCLAIMER,
    GENESIS_PREV_HASH,
    verify_chain,
)
from tests.conftest import TEST_PASSWORD, authenticate

# Every patient-data GET is either a read event, an export, or an explicit
# exclusion (health, auth, job polling, the audit trail itself).
READ_GETS = {
    "/api/v1/cases",
    "/api/v1/cases/{case_id}",
    "/api/v1/cases/{case_id}/artifacts/{artifact}",
    "/api/v1/cases/{case_id}/key-images",
    "/api/v1/cases/{case_id}/measurements",
    "/api/v1/cases/{case_id}/rano",
    "/api/v1/cases/{case_id}/reference-volume",
    "/api/v1/cases/{case_id}/reference-volume/file",
    "/api/v1/cases/{case_id}/tumor-board-packet",
    "/api/v1/dicom/studies/{study_row_id}",
    "/api/v1/results/{result_id}",
    "/api/v1/results/{result_id}/artifacts/segmentation",
    "/api/v1/results/{result_id}/artifacts/segmentation-corrected",
    "/api/v1/results/{result_id}/captures",
    "/api/v1/results/{result_id}/captures/{capture_id}",
    "/api/v1/results/{result_id}/classification",
    # Item 21. Names one case and reports its source series and frame of
    # reference, so it is a patient-data read like dicom/studies/{id}.
    "/api/v1/results/{result_id}/export/structure-eligibility",
    "/api/v1/results/{result_id}/measurements",
    "/api/v1/results/{result_id}/report",
    "/api/v1/results/{result_id}/who-grade",
    "/api/v1/subjects",
    "/api/v1/subjects/{subject_id}",
    "/api/v1/subjects/{subject_id}/clinical-context",
    "/api/v1/subjects/{subject_id}/pathology",
    "/api/v1/subjects/{subject_id}/rano",
    "/api/v1/subjects/{subject_id}/resection",
    "/api/v1/subjects/{subject_id}/timeline",
    "/api/v1/subjects/{subject_id}/treatment",
}
EXPORT_GETS = {"/api/v1/results/{result_id}/measurements.csv"}
EXCLUDED_GETS = {
    "/api/v1/activity",
    "/api/v1/activity/verification",
    "/api/v1/auth/me",
    "/api/v1/dicom/profile",
    "/api/v1/dicomweb/studies",
    "/api/v1/health",
    # Profile inventory. No case, no header text, no patient-derived bytes.
    "/api/v1/deidentification/profiles/ingest-nifti-v1",
    "/api/v1/jobs",
    "/api/v1/jobs/{job_id}",
    "/api/v1/model/info",
}


def _assign(email: str, role: str) -> None:
    """Operator path. Not an HTTP route."""
    db = SessionLocal()
    try:
        user = db.scalar(select(User).where(User.email == email))
        assert user is not None
        AuthService(db, get_settings()).assign_role(user, role)
        db.commit()
    finally:
        db.close()


def _as(app, email: str, role: str) -> TestClient:
    client = TestClient(app)
    authenticate(client, email=email)
    _assign(email, role)
    return client


def _actions(client: TestClient) -> list[str]:
    response = client.get("/api/v1/activity")
    assert response.status_code == 200, response.text
    return [event["action"] for event in response.json()["events"]]


# ── Roles ────────────────────────────────────────────────────────────────────


def test_all_five_roles_are_assignable_and_invalid_roles_are_rejected(app) -> None:
    client = TestClient(app)
    authenticate(client, email="roles@example.com")
    for role in Role:
        _assign("roles@example.com", role.value)
        assert client.get("/api/v1/auth/me").json()["user"]["role"] == role.value

    db = SessionLocal()
    try:
        user = db.scalar(select(User).where(User.email == "roles@example.com"))
        with pytest.raises(Exception) as caught:
            AuthService(db, get_settings()).assign_role(user, "attending")
        assert getattr(caught.value, "error", None) == ErrorCode.INVALID_ROLE
        db.rollback()
    finally:
        db.close()


def test_signup_defaults_to_researcher_and_cannot_choose_a_role(anon_client: TestClient) -> None:
    rejected = anon_client.post(
        "/api/v1/auth/signup",
        json={
            "full_name": "Ada Lovelace",
            "email": "ada-role@example.com",
            "password": TEST_PASSWORD,
            "confirm_password": TEST_PASSWORD,
            "acknowledged_research_use": True,
            "role": "auditor",
        },
    )
    assert rejected.status_code == 422

    created = authenticate(anon_client, email="ada-role@example.com")
    assert created["user"]["role"] == "researcher"


def test_profile_update_cannot_change_role(client: TestClient) -> None:
    before = client.get("/api/v1/auth/me").json()["user"]["role"]
    rejected = client.patch("/api/v1/auth/me", json={"full_name": "Renamed", "role": "auditor"})
    assert rejected.status_code == 422
    me = client.get("/api/v1/auth/me").json()["user"]
    assert me["role"] == before
    renamed = client.patch("/api/v1/auth/me", json={"full_name": "Renamed"})
    assert renamed.status_code == 200
    assert renamed.json()["role"] == before


def test_there_is_no_http_role_assignment_route(client: TestClient) -> None:
    for path in ("/api/v1/auth/role", "/api/v1/users/role", "/api/v1/admin/roles"):
        for method in (client.post, client.put, client.patch):
            response = method(path, json={"role": "auditor"})
            assert response.status_code in (404, 405)
        assert client.delete(path).status_code in (404, 405)


def test_role_on_the_event_stays_when_the_account_role_changes(client: TestClient) -> None:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    _assign("researcher@example.com", "auditor")

    created = next(event for event in client.get("/api/v1/activity").json()["events"] if event["action"] == "case.created")
    assert created["actor_role"] == "researcher"

    assert client.get(f"/api/v1/cases/{case_id}").status_code == 200
    viewed = client.get("/api/v1/activity").json()["events"][0]
    assert viewed["action"] == "case.viewed"
    assert viewed["actor_role"] == "auditor"
    assert created["actor_role"] == "researcher"


def test_an_unknown_stored_role_grants_nothing(client: TestClient) -> None:
    db = SessionLocal()
    try:
        user = db.scalar(select(User).where(User.email == "researcher@example.com"))
        user.role = "superuser"
        db.commit()
    finally:
        db.close()

    response = client.get("/api/v1/cases")
    assert response.status_code == 403
    assert response.json()["error"] == ErrorCode.ROLE_FORBIDDEN


# ── Permissions, still inside owner scope ────────────────────────────────────


def test_resident_can_open_a_case_and_cannot_record_pathology(app) -> None:
    owner = _as(app, "resident@example.com", "resident")
    case_id = owner.post("/api/v1/cases").json()["case_id"]
    assert owner.get(f"/api/v1/cases/{case_id}").status_code == 200
    assert owner.delete(f"/api/v1/cases/{case_id}").status_code == 403

    # A resident does not hold subject-chart permissions, so they cannot create
    # the subject the pathology record would hang from.
    assert owner.post("/api/v1/subjects", json={"label": "R-1"}).status_code == 403


def test_oncologist_can_record_pathology_and_cannot_upload_mri(app, tmp_path: Path) -> None:
    from tests.conftest import file_tuple, write_nifti

    clinician = _as(app, "oncologist@example.com", "oncologist")
    subject_id = clinician.post("/api/v1/subjects", json={"label": "ONC-1"}).json()["subject_id"]
    saved = clinician.put(
        f"/api/v1/subjects/{subject_id}/pathology",
        json={"tumour_family": "adult_diffuse_glioma", "who_grade": 4, "idh_status": "wildtype"},
    )
    assert saved.status_code == 200

    assert clinician.post("/api/v1/cases").status_code == 403
    # The case id does not have to exist: the role is refused before a lookup.
    upload = clinician.post(
        "/api/v1/cases/00000000-0000-0000-0000-000000000000/files/t1",
        files={"file": file_tuple(write_nifti(tmp_path / "t1.nii.gz"))},
    )
    assert upload.status_code == 403


def test_auditor_can_read_and_cannot_export_or_write(app, tmp_path: Path) -> None:
    from tests.conftest import create_ready_case_files

    owner = TestClient(app)
    authenticate(owner, email="auditor@example.com")
    case_id = owner.post("/api/v1/cases").json()["case_id"]
    for modality, payload in create_ready_case_files(owner, tmp_path).items():
        assert owner.post(f"/api/v1/cases/{case_id}/files/{modality}", files={"file": payload}).status_code == 200
    _assign("auditor@example.com", "auditor")

    assert owner.get(f"/api/v1/cases/{case_id}").status_code == 200
    assert owner.get("/api/v1/activity").status_code == 200
    assert owner.delete(f"/api/v1/cases/{case_id}").status_code == 403
    assert owner.get(f"/api/v1/cases/{case_id}/artifacts/t1", params={"download": "true"}).status_code == 200
    # Primary MRI retrieval is a read, not an export route. CSV export is refused.
    # There is no result yet; the permission is what fails, for any id.
    exported = owner.get("/api/v1/results/00000000-0000-0000-0000-000000000000/measurements.csv")
    assert exported.status_code == 403


def test_a_role_never_opens_another_accounts_record(app, client: TestClient, tmp_path: Path) -> None:
    from tests.conftest import create_ready_case_files

    case_id = client.post("/api/v1/cases").json()["case_id"]
    for modality, payload in create_ready_case_files(client, tmp_path).items():
        client.post(f"/api/v1/cases/{case_id}/files/{modality}", files={"file": payload})
    client.post(f"/api/v1/cases/{case_id}/complete")
    subject_id = client.post("/api/v1/subjects", json={"label": "OWN"}).json()["subject_id"]
    client.put(f"/api/v1/subjects/{subject_id}/pathology", json={"who_grade": 2})
    client.put(
        f"/api/v1/subjects/{subject_id}/clinical-context",
        json={"age_years": 40},
    )
    client.post(
        f"/api/v1/subjects/{subject_id}/treatment",
        json={"event_type": "radiotherapy", "start_date": "2026-02-01"},
    )

    paths = [
        f"/api/v1/cases/{case_id}",
        f"/api/v1/cases/{case_id}/artifacts/t1",
        f"/api/v1/cases/{case_id}/reference-volume",
        f"/api/v1/cases/{case_id}/measurements",
        f"/api/v1/cases/{case_id}/rano",
        f"/api/v1/subjects/{subject_id}",
        f"/api/v1/subjects/{subject_id}/pathology",
        f"/api/v1/subjects/{subject_id}/clinical-context",
        f"/api/v1/subjects/{subject_id}/treatment",
        f"/api/v1/subjects/{subject_id}/rano",
        f"/api/v1/subjects/{subject_id}/timeline",
        f"/api/v1/subjects/{subject_id}/resection",
    ]
    for role in Role:
        other = _as(app, f"other-{role.value}@example.com", role.value)
        for path in paths:
            response = other.get(path)
            assert response.status_code == 404, f"{role.value} {path} -> {response.status_code}"
        assert "case.viewed" not in _actions(other)
        assert other.get("/api/v1/activity").json()["total"] == 0


def test_owning_a_record_does_not_override_a_denied_permission(app) -> None:
    owner = _as(app, "denied-owner@example.com", "researcher")
    subject_id = owner.post("/api/v1/subjects", json={"label": "MINE"}).json()["subject_id"]
    _assign("denied-owner@example.com", "resident")
    response = owner.put(f"/api/v1/subjects/{subject_id}/pathology", json={"who_grade": 3})
    assert response.status_code == 403
    assert "pathology.recorded" not in _actions(owner)


# ── Read events ──────────────────────────────────────────────────────────────


def test_opening_a_case_a_subject_and_a_result_is_recorded(
    client: TestClient, tmp_path: Path
) -> None:
    from tests.conftest import create_ready_case_files, wait_for_job

    case_id = client.post("/api/v1/cases").json()["case_id"]
    for modality, payload in create_ready_case_files(client, tmp_path).items():
        client.post(f"/api/v1/cases/{case_id}/files/{modality}", files={"file": payload})
    client.post(f"/api/v1/cases/{case_id}/complete")
    subject_id = client.post("/api/v1/subjects", json={"label": "READ"}).json()["subject_id"]
    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    result_id = wait_for_job(client, job_id, timeout=20.0)["result_id"]

    assert client.get(f"/api/v1/cases/{case_id}").status_code == 200
    assert client.get(f"/api/v1/subjects/{subject_id}").status_code == 200
    assert client.get(f"/api/v1/results/{result_id}").status_code == 200
    assert client.get(f"/api/v1/results/{result_id}/report").status_code == 200
    assert client.get(f"/api/v1/cases/{case_id}/artifacts/t1").status_code == 200
    assert client.get(f"/api/v1/cases/{case_id}/tumor-board-packet").status_code == 200

    actions = set(_actions(client))
    assert {
        "case.viewed",
        "subject.viewed",
        "result.viewed",
        "report.viewed",
        "case.volume_viewed",
        "tumor_board.viewed",
    } <= actions
    volume = next(
        event
        for event in client.get("/api/v1/activity").json()["events"]
        if event["action"] == "case.volume_viewed"
    )
    assert volume["detail"] == "t1"
    assert "wildtype" not in str(volume)


def test_repeated_volume_fetches_do_not_flood_and_export_stays_separate(
    client: TestClient, tmp_path: Path
) -> None:
    from tests.conftest import create_ready_case_files, wait_for_job

    case_id = client.post("/api/v1/cases").json()["case_id"]
    for modality, payload in create_ready_case_files(client, tmp_path).items():
        client.post(f"/api/v1/cases/{case_id}/files/{modality}", files={"file": payload})
    client.post(f"/api/v1/cases/{case_id}/complete")
    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    result_id = wait_for_job(client, job_id, timeout=20.0)["result_id"]
    url = f"/api/v1/results/{result_id}/artifacts/segmentation"

    assert client.get(url).status_code == 200
    assert client.get(url).status_code == 200
    assert client.get(url).status_code == 200
    viewed = [event for event in client.get("/api/v1/activity").json()["events"] if event["action"] == "segmentation.viewed"]
    assert len(viewed) == 1

    assert client.get(url, params={"download": "true"}).status_code == 200
    newest = client.get("/api/v1/activity").json()["events"][0]
    assert newest["action"] == "export.segmentation"


def test_a_failed_ownership_check_does_not_record_a_successful_read(
    client: TestClient, app
) -> None:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    before = client.get("/api/v1/activity").json()["total"]
    intruder = TestClient(app)
    authenticate(intruder, email="read-intruder@example.com")
    assert intruder.get(f"/api/v1/cases/{case_id}").status_code == 404
    assert intruder.get("/api/v1/activity").json()["total"] == 0
    assert client.get("/api/v1/activity").json()["total"] == before


def test_read_logging_ignores_client_suppression_flags(client: TestClient) -> None:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    response = client.get(
        f"/api/v1/cases/{case_id}",
        params={"audit": "false", "skip_audit": "1"},
        headers={"X-Skip-Audit": "1", "X-Audit-Log": "off"},
    )
    assert response.status_code == 200
    assert _actions(client)[0] == "case.viewed"


def test_a_lost_read_event_refuses_the_response(client: TestClient, monkeypatch) -> None:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    before = client.get("/api/v1/activity").json()["total"]

    def boom(self, *args, **kwargs):
        raise RuntimeError("audit store unavailable")

    monkeypatch.setattr(ActivityService, "_append", boom)
    response = client.get(f"/api/v1/cases/{case_id}")
    assert response.status_code == 503
    assert response.json()["error"] == ErrorCode.AUDIT_UNAVAILABLE
    monkeypatch.undo()
    assert client.get("/api/v1/activity").json()["total"] == before


def test_job_polling_is_not_a_case_open(client: TestClient, tmp_path: Path) -> None:
    from tests.conftest import create_ready_case_files

    case_id = client.post("/api/v1/cases").json()["case_id"]
    for modality, payload in create_ready_case_files(client, tmp_path).items():
        client.post(f"/api/v1/cases/{case_id}/files/{modality}", files={"file": payload})
    client.post(f"/api/v1/cases/{case_id}/complete")
    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    assert client.get(f"/api/v1/jobs/{job_id}").status_code == 200
    assert "case.viewed" not in _actions(client)
    assert "result.viewed" not in _actions(client)


def test_every_patient_data_get_is_classified(app) -> None:
    found = {
        path
        for path, operations in app.openapi()["paths"].items()
        if "get" in operations and path.startswith("/api/v1")
    }
    assert found == READ_GETS | EXPORT_GETS | EXCLUDED_GETS
    missing = [action for action in (
        "case.viewed",
        "case.listed",
        "case.volume_viewed",
        "subject.viewed",
        "subject.listed",
        "subject.timeline_viewed",
        "result.viewed",
        "result.measurements_viewed",
        "result.classification_viewed",
        "result.who_grade_viewed",
        "report.viewed",
        "segmentation.viewed",
        "segmentation.corrected_viewed",
        "reference_volume.viewed",
        "reference_volume.file_viewed",
        "pathology.viewed",
        "clinical_context.viewed",
        "rano.viewed",
        "rano.series_viewed",
        "treatment.viewed",
        "resection.viewed",
        "measurement.viewed",
        "key_image.viewed",
        "capture.listed",
        "capture.viewed",
        "tumor_board.viewed",
        "dicom.study_viewed",
    ) if action not in ACTIONS]
    assert missing == []


# ── Hash chain ───────────────────────────────────────────────────────────────


def test_the_chain_links_and_verification_does_not_rewrite(client: TestClient) -> None:
    client.post("/api/v1/cases")
    client.post("/api/v1/subjects", json={"label": "CHAIN"})
    body = client.get("/api/v1/activity/verification").json()
    assert body["valid"] is True
    assert body["algorithm"] == "sha256"
    assert body["scope"] == "full_chain"
    assert body["checked_through_sequence"] == body["event_count"]
    assert body["chain_head_matches"] is True

    db = SessionLocal()
    try:
        rows = db.query(ActivityEventRecord).order_by(ActivityEventRecord.sequence.asc()).all()
        assert rows[0].prev_hash == GENESIS_PREV_HASH
        for earlier, later in zip(rows, rows[1:]):
            assert later.prev_hash == earlier.event_hash
        target = rows[0]
        original_hash = target.event_hash
        original_detail = target.detail
        target.detail = "tampered"
        db.commit()
        broken = verify_chain(db)
        assert broken.valid is False
        assert broken.reason == "payload_hash_mismatch"
        assert broken.first_invalid_sequence == target.sequence
        reloaded = db.get(ActivityEventRecord, target.sequence)
        assert reloaded.detail == "tampered"
        assert reloaded.event_hash == original_hash
        reloaded.detail = original_detail
        db.commit()
    finally:
        db.close()


def test_chain_breaks_are_reported_and_left_in_place(client: TestClient) -> None:
    client.post("/api/v1/cases")
    client.post("/api/v1/subjects", json={"label": "A"})
    client.post("/api/v1/subjects", json={"label": "B"})
    db = SessionLocal()
    try:
        rows = db.query(ActivityEventRecord).order_by(ActivityEventRecord.sequence.asc()).all()
        second = int(rows[1].sequence)
        first_hash = rows[0].event_hash
        db.execute(
            text("UPDATE activity_events SET prev_hash = :prev WHERE sequence = :seq"),
            {"prev": "ab" * 32, "seq": second},
        )
        db.commit()
        broken = verify_chain(db)
        assert broken.valid is False
        assert broken.reason == "previous_hash_mismatch"
        assert broken.first_invalid_sequence == second
        assert db.get(ActivityEventRecord, second).prev_hash == "ab" * 32

        db.execute(
            text("UPDATE activity_events SET prev_hash = :prev WHERE sequence = :seq"),
            {"prev": first_hash, "seq": second},
        )
        db.execute(text("DELETE FROM activity_events WHERE sequence = :seq"), {"seq": second})
        db.commit()
        db.expire_all()
        gapped = verify_chain(db)
        assert gapped.valid is False
        assert gapped.reason == "sequence_gap"

        head = db.get(AuditChainHead, 1)
        head.sequence = 0
        head.event_hash = GENESIS_PREV_HASH
        db.commit()
        mismatch = verify_chain(db)
        assert mismatch.valid is False
        assert mismatch.reason in {"sequence_gap", "chain_head_mismatch", "previous_hash_mismatch"}
    finally:
        db.close()


def test_concurrent_appends_stay_one_chain(app) -> None:
    errors: list[str] = []

    def worker(index: int) -> None:
        db = SessionLocal()
        try:
            service = ActivityService(db, owner_id=None, actor_role="researcher")
            for step in range(8):
                event = service.record(
                    "case.created",
                    entity_type="case",
                    entity_id=f"{index}-{step}",
                )
                db.commit()
                if event is None:
                    errors.append(f"dropped {index}-{step}")
        except Exception as exc:  # noqa: BLE001 - the assertion reports it
            errors.append(repr(exc))
        finally:
            db.close()

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []

    db = SessionLocal()
    try:
        result = verify_chain(db)
        assert result.valid is True, result
        assert result.event_count == 32
    finally:
        db.close()


def test_restart_continues_the_same_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    url = f"sqlite:///{tmp_path / 'chain.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    configure_database(url)
    db = SessionLocal()
    first = ActivityService(db, owner_id=None, actor_role="researcher").record(
        "case.created", entity_type="case", entity_id="persisted"
    )
    db.commit()
    first_hash = first.event_hash
    db.close()

    configure_database(url)
    db = SessionLocal()
    second = ActivityService(db, owner_id=None, actor_role="resident").record(
        "subject.created", entity_type="subject", entity_id="later"
    )
    db.commit()
    assert second.prev_hash == first_hash
    assert verify_chain(db).valid is True
    assert db.get(ActivityEventRecord, first.sequence).event_hash == first_hash
    db.close()
    get_settings.cache_clear()


def test_migration_defaults_roles_and_hashes_history_without_rewriting_it(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE users (
            id VARCHAR(36) PRIMARY KEY,
            full_name VARCHAR(120) NOT NULL,
            email VARCHAR(254) NOT NULL,
            password_hash VARCHAR(255) NOT NULL,
            is_active BOOLEAN NOT NULL,
            created_at DATETIME,
            updated_at DATETIME,
            last_login_at DATETIME
        );
        CREATE TABLE activity_events (
            sequence INTEGER PRIMARY KEY,
            event_id VARCHAR(36) NOT NULL,
            user_id VARCHAR(36),
            occurred_at DATETIME,
            action VARCHAR(48) NOT NULL,
            entity_type VARCHAR(24) NOT NULL,
            entity_id VARCHAR(36) NOT NULL,
            changed_fields VARCHAR(512),
            detail VARCHAR(256)
        );
        INSERT INTO users (id, full_name, email, password_hash, is_active)
        VALUES ('user-old', 'Existing', 'old@example.com', 'hash', 1);
        INSERT INTO activity_events (
            sequence, event_id, user_id, occurred_at, action, entity_type, entity_id, detail
        ) VALUES (
            1, 'event-old', 'user-old', '2026-01-02 03:04:05',
            'case.created', 'case', 'case-old', 'keep-this-detail'
        );
        """
    )
    connection.commit()
    connection.close()

    url = f"sqlite:///{path}"
    configure_database(url)
    db = SessionLocal()
    try:
        user = db.get(User, "user-old")
        assert user.role == "researcher"
        event = db.get(ActivityEventRecord, 1)
        assert event.detail == "keep-this-detail"
        assert event.action == "case.created"
        assert event.entity_id == "case-old"
        assert event.actor_role == "unrecorded"
        assert event.prev_hash == GENESIS_PREV_HASH
        assert event.event_hash
        first_hash = event.event_hash
        assert verify_chain(db).valid is True
    finally:
        db.close()

    configure_database(url)
    db = SessionLocal()
    try:
        assert db.get(ActivityEventRecord, 1).event_hash == first_hash
        assert db.get(User, "user-old").role == "researcher"
        assert verify_chain(db).valid is True
    finally:
        db.close()


def test_a_fresh_database_starts_at_the_genesis_head(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'fresh.db'}"
    configure_database(url)
    db = SessionLocal()
    try:
        result = verify_chain(db)
        assert result.valid is True
        assert result.event_count == 0
        assert result.checked_through_sequence == 0
        head = db.get(AuditChainHead, 1)
        assert head.sequence == 0
        assert head.event_hash == GENESIS_PREV_HASH
    finally:
        db.close()


def test_activity_mutation_routes_stay_unrouted_and_services_do_not_edit(
    client: TestClient,
) -> None:
    for method in (client.post, client.put, client.patch, client.delete):
        assert method("/api/v1/activity").status_code == 405
        assert method("/api/v1/activity/verification").status_code == 405
    public = {name for name in dir(ActivityService) if not name.startswith("_")}
    assert "update" not in public
    assert "delete" not in public
    assert "delete_event" not in public


def test_disclaimer_is_the_section_7_12_sentence(client: TestClient) -> None:
    body = client.get("/api/v1/activity").json()
    assert body["scope_note"] == AUDIT_TRAIL_DISCLAIMER
    assert "HIPAA" in body["scope_note"]
    assert "has not been assessed" in body["scope_note"]
    lowered = body["scope_note"].lower()
    assert "compliant" not in lowered
    assert "immutable" not in lowered
