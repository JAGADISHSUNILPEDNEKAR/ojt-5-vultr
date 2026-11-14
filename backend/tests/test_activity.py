"""Activity history tests.

The property that gives this table its value is that **events outlive the things
they describe** — "who deleted this case" is worthless if deleting the case
erases it. That, append-only-ness, and the refusal to copy clinical values into
the feed are what these cover.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.services.activity import changed_field_names
from tests.conftest import authenticate, create_ready_case_files, wait_for_job


def _ready_case(client: TestClient, tmp_path: Path) -> str:
    case_id = client.post("/api/v1/cases").json()["case_id"]
    for modality, payload in create_ready_case_files(client, tmp_path).items():
        assert (
            client.post(f"/api/v1/cases/{case_id}/files/{modality}", files={"file": payload}).status_code
            == 200
        )
    assert client.post(f"/api/v1/cases/{case_id}/complete").status_code == 200
    return case_id


def _activity(client: TestClient, **params) -> dict:
    response = client.get("/api/v1/activity", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _actions(body: dict) -> list[str]:
    return [event["action"] for event in body["events"]]


# ── Recording ────────────────────────────────────────────────────────────────

def test_creating_a_case_is_recorded(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    body = _activity(client)

    assert "case.created" in _actions(body)
    created = next(e for e in body["events"] if e["action"] == "case.created")
    assert created["entity_type"] == "case"
    assert created["entity_id"] == case_id


def test_events_are_newest_first(client: TestClient, tmp_path: Path) -> None:
    _ready_case(client, tmp_path / "a")
    subject_id = client.post("/api/v1/subjects", json={"label": "SUBJ-1"}).json()["subject_id"]

    body = _activity(client)

    assert _actions(body)[0] == "subject.created"
    assert subject_id == body["events"][0]["entity_id"]


def test_a_subject_and_its_pathology_are_recorded(client: TestClient) -> None:
    subject_id = client.post("/api/v1/subjects", json={"label": "SUBJ-2"}).json()["subject_id"]
    client.put(
        f"/api/v1/subjects/{subject_id}/pathology",
        json={"tumour_family": "adult_diffuse_glioma", "who_grade": 4, "idh_status": "wildtype"},
    )

    body = _activity(client)

    assert _actions(body)[0] == "pathology.recorded"
    recorded = body["events"][0]
    # Field names, never values: the feed is not a second copy of clinical data.
    assert set(recorded["changed_fields"]) == {"tumour_family", "who_grade", "idh_status"}
    assert "wildtype" not in str(recorded)


def test_only_the_fields_that_changed_are_recorded_on_an_update(client: TestClient) -> None:
    subject_id = client.post("/api/v1/subjects", json={"label": "SUBJ-3"}).json()["subject_id"]
    client.put(
        f"/api/v1/subjects/{subject_id}/pathology",
        json={"tumour_family": "adult_diffuse_glioma", "who_grade": 4},
    )

    client.put(
        f"/api/v1/subjects/{subject_id}/pathology",
        json={"tumour_family": "adult_diffuse_glioma", "who_grade": 3},
    )

    latest = _activity(client)["events"][0]
    # Only the grade moved, so only the grade is reported.
    assert latest["changed_fields"] == ["who_grade"]


def test_assigning_a_timepoint_records_which_fields_were_set(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = client.post("/api/v1/subjects", json={"label": "SUBJ-4"}).json()["subject_id"]
    case_id = _ready_case(client, tmp_path)

    client.patch(
        f"/api/v1/cases/{case_id}",
        json={"subject_id": subject_id, "study_date": "2026-01-01"},
    )

    latest = _activity(client)["events"][0]
    assert latest["action"] == "case.timepoint_assigned"
    assert set(latest["changed_fields"]) == {"subject_id", "study_date"}


def test_treatment_events_are_recorded_with_their_type(client: TestClient) -> None:
    subject_id = client.post("/api/v1/subjects", json={"label": "SUBJ-5"}).json()["subject_id"]
    event = client.post(
        f"/api/v1/subjects/{subject_id}/treatment",
        json={"event_type": "radiotherapy", "start_date": "2026-02-01"},
    ).json()

    client.delete(f"/api/v1/subjects/treatment/{event['event_id']}")

    actions = _actions(_activity(client))
    assert actions[0] == "treatment.deleted"
    assert "treatment.added" in actions


# ── Exports ──────────────────────────────────────────────────────────────────

def test_a_csv_export_is_recorded(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)
    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    result_id = wait_for_job(client, job_id, timeout=20.0)["result_id"]

    client.get(f"/api/v1/results/{result_id}/measurements.csv")

    latest = _activity(client)["events"][0]
    # An export is the moment data leaves the application.
    assert latest["action"] == "export.measurements_csv"
    assert latest["entity_id"] == result_id


def test_only_a_downloaded_segmentation_is_recorded_not_a_viewer_stream(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)
    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    result_id = wait_for_job(client, job_id, timeout=20.0)["result_id"]
    url = f"/api/v1/results/{result_id}/artifacts/segmentation"

    client.get(url)
    assert "export.segmentation" not in _actions(_activity(client))

    client.get(url, params={"download": "true"})
    # The viewer streams this file on every slice change; only the attachment
    # form is an export.
    assert _activity(client)["events"][0]["action"] == "export.segmentation"


# ── Outliving the entity ─────────────────────────────────────────────────────

def test_deleting_a_case_leaves_the_record_of_who_deleted_it(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)

    assert client.delete(f"/api/v1/cases/{case_id}").status_code == 204

    body = _activity(client, entity_id=case_id)
    actions = _actions(body)
    # The whole point of not using a foreign key here.
    assert actions[0] == "case.deleted"
    assert "case.created" in actions
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 404


def test_deleting_a_subject_leaves_its_pathology_history(client: TestClient) -> None:
    subject_id = client.post("/api/v1/subjects", json={"label": "SUBJ-6"}).json()["subject_id"]
    client.put(f"/api/v1/subjects/{subject_id}/pathology", json={"who_grade": 4})

    assert client.delete(f"/api/v1/subjects/{subject_id}").status_code == 204

    actions = _actions(_activity(client, entity_id=subject_id))
    assert "subject.deleted" in actions
    assert "pathology.recorded" in actions


# ── Append-only and scoping ──────────────────────────────────────────────────

def test_there_is_no_write_path_for_activity(client: TestClient) -> None:
    # A log that can be rewritten records nothing, so no such route exists.
    for method in (client.post, client.put, client.patch, client.delete):
        response = method("/api/v1/activity")
        assert response.status_code == 405, f"{method.__name__} should not be routed"


def test_activity_is_owner_scoped(client: TestClient, app, tmp_path: Path) -> None:
    _ready_case(client, tmp_path)

    other = TestClient(app)
    authenticate(other, email="activity-other@example.com")
    other_case = _ready_case(other, tmp_path / "other")

    mine = _activity(client)
    theirs = _activity(other)

    assert all(e["entity_id"] != other_case for e in mine["events"])
    # case.created plus one ingest event for each of the four stored volumes.
    assert theirs["total"] == 5
    assert {event["entity_id"] for event in theirs["events"]} == {other_case}
    assert _actions(theirs).count("case.ingest_deidentified") == 4


def test_activity_requires_authentication(anon_client: TestClient) -> None:
    assert anon_client.get("/api/v1/activity").status_code == 401


def test_every_response_carries_the_audit_disclaimer(client: TestClient) -> None:
    from app.services.audit_chain import AUDIT_TRAIL_DISCLAIMER

    body = _activity(client)

    assert body["scope_note"] == AUDIT_TRAIL_DISCLAIMER
    assert "21 CFR Part 11" in body["scope_note"]
    assert "has not been assessed" in body["scope_note"]
    assert body["verification"]["scope"] == "full_chain"


def test_activity_pages(client: TestClient, tmp_path: Path) -> None:
    for index in range(3):
        client.post("/api/v1/subjects", json={"label": f"S{index}"})

    first = _activity(client, limit=2, offset=0)
    second = _activity(client, limit=2, offset=2)

    assert len(first["events"]) == 2
    assert len(second["events"]) == 1
    assert first["total"] == second["total"] == 3


def test_filtering_by_entity_returns_only_its_events(client: TestClient, tmp_path: Path) -> None:
    kept = _ready_case(client, tmp_path / "a")
    _ready_case(client, tmp_path / "b")

    body = _activity(client, entity_id=kept)

    assert body["total"] == 5
    assert {event["entity_id"] for event in body["events"]} == {kept}
    assert _actions(body).count("case.ingest_deidentified") == 4


# ── The field-name helper ────────────────────────────────────────────────────

def test_a_first_write_reports_only_the_fields_actually_set() -> None:
    names = changed_field_names(
        None,
        {"who_grade": 4, "idh_status": "unknown", "new_lesion": False, "diagnosis": None},
    )

    # "Recorded pathology" must not read as fifteen changes.
    assert names == ["who_grade"]


def test_an_update_reports_only_what_moved() -> None:
    before = {"who_grade": 4, "idh_status": "wildtype"}
    after = {"who_grade": 3, "idh_status": "wildtype"}

    assert changed_field_names(before, after) == ["who_grade"]


def test_an_unchanged_write_reports_nothing() -> None:
    same = {"who_grade": 4, "idh_status": "wildtype"}

    assert changed_field_names(same, dict(same)) == []


# ── Ordering ─────────────────────────────────────────────────────────────────

def test_events_in_one_request_are_ordered_by_sequence_not_timestamp(
    client: TestClient, tmp_path: Path
) -> None:
    """Several events can share a timestamp to the second.

    Creating a case records one event, each stored volume records ingest
    de-identification, and assigning a timepoint records another moments later.
    Ordering them by `occurred_at` alone would leave the feed's order undefined,
    so a monotonic sequence decides it.
    """
    subject_id = client.post("/api/v1/subjects", json={"label": "SEQ"}).json()["subject_id"]
    case_id = _ready_case(client, tmp_path)
    client.patch(f"/api/v1/cases/{case_id}", json={"subject_id": subject_id})

    events = _activity(client)["events"]
    sequences = [event["sequence"] for event in events]

    assert sequences == sorted(sequences, reverse=True)
    assert len(set(sequences)) == len(sequences)
    # Newest first. Ingest events sit between creation and the timepoint write.
    assert _actions(_activity(client)) == [
        "case.timepoint_assigned",
        "case.ingest_deidentified",
        "case.ingest_deidentified",
        "case.ingest_deidentified",
        "case.ingest_deidentified",
        "case.created",
        "subject.created",
    ]
    ingest_slots = [
        event["detail"]
        for event in events
        if event["action"] == "case.ingest_deidentified"
    ]
    assert ingest_slots == [
        "ingest-nifti-v1 version 1; slot flair",
        "ingest-nifti-v1 version 1; slot t2",
        "ingest-nifti-v1 version 1; slot t1ce",
        "ingest-nifti-v1 version 1; slot t1",
    ]


def test_the_sequence_survives_the_deletion_of_its_entity(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)
    prior = _activity(client, entity_id=case_id)["events"]
    newest_before = prior[0]["sequence"]
    oldest_before = prior[-1]["sequence"]

    client.delete(f"/api/v1/cases/{case_id}")

    events = _activity(client, entity_id=case_id)["events"]
    assert events[0]["action"] == "case.deleted"
    assert events[0]["sequence"] > newest_before
    assert any(event["sequence"] == newest_before for event in events)
    assert events[-1]["sequence"] == oldest_before
