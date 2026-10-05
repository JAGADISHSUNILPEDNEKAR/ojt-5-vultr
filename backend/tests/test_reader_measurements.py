"""Reader measurement tests.

A reader's measurement is an attributable claim, so these cover what makes it
one: it records which sequence it was measured on, it survives a re-run of the
analysis, and it refuses to store a measurement that cannot be read back as one.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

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


def distance(**overrides) -> dict:
    payload = {
        "tool": "distance",
        "plane": "axial",
        "slice_index": 77,
        "modality": "t1ce",
        "x1": 0.2, "y1": 0.3, "x2": 0.7, "y2": 0.8,
        "millimetres": 34.2,
        "label": "Largest axial diameter",
    }
    payload.update(overrides)
    return payload


def region(**overrides) -> dict:
    payload = {
        "tool": "region",
        "plane": "coronal",
        "slice_index": 40,
        "modality": "flair",
        "x1": 0.1, "y1": 0.1, "x2": 0.4, "y2": 0.4,
        "area_mm2": 268.0,
        "voxel_count": 268,
        "mean_intensity": 412.5,
        "sd_intensity": 88.25,
        "min_intensity": 120.0,
        "max_intensity": 910.0,
    }
    payload.update(overrides)
    return payload


def _add(client: TestClient, case_id: str, payload: dict):
    return client.post(f"/api/v1/cases/{case_id}/measurements", json=payload)


def _list(client: TestClient, case_id: str) -> dict:
    response = client.get(f"/api/v1/cases/{case_id}/measurements")
    assert response.status_code == 200, response.text
    return response.json()


# ── Storing ──────────────────────────────────────────────────────────────────

def test_a_distance_round_trips_with_everything_needed_to_redraw_it(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)

    created = _add(client, case_id, distance())
    assert created.status_code == 201, created.text
    body = created.json()

    assert body["millimetres"] == 34.2
    assert body["label"] == "Largest axial diameter"
    # Enough to put it back on the right slice of the right plane.
    assert (body["plane"], body["slice_index"]) == ("axial", 77)
    assert (body["x1"], body["y1"], body["x2"], body["y2"]) == (0.2, 0.3, 0.7, 0.8)


def test_a_region_records_the_sequence_it_was_measured_on(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)

    body = _add(client, case_id, region()).json()

    # The same rectangle over T1 and over FLAIR are different measurements.
    assert body["modality"] == "flair"
    assert body["mean_intensity"] == 412.5
    assert body["sd_intensity"] == 88.25


def test_measurements_are_listed_newest_first(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)
    _add(client, case_id, distance(label="first"))
    _add(client, case_id, region())

    body = _list(client, case_id)

    assert body["total"] == 2
    assert body["measurements"][0]["tool"] == "region"


def test_the_listing_says_what_the_numbers_are(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    note = _list(client, case_id)["intensity_units_note"]

    # A bare mean would read as a unit it does not have.
    assert "arbitrary units" in note
    assert "no standard scale" in note
    assert "in-plane only" in note


def test_a_measurement_survives_a_rerun_of_the_analysis(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)
    _add(client, case_id, distance())

    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    assert wait_for_job(client, job_id, timeout=20.0)["status"] == "COMPLETED"

    # It is a measurement of the imaging, not of a result.
    assert _list(client, case_id)["total"] == 1


# ── Refusing ─────────────────────────────────────────────────────────────────

def test_a_distance_without_a_length_is_refused(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    response = _add(client, case_id, distance(millimetres=None))

    # It could not be read back as a distance.
    assert response.status_code == 422


def test_a_region_without_an_area_is_refused(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    assert _add(client, case_id, region(area_mm2=None)).status_code == 422
    assert _add(client, case_id, region(voxel_count=None)).status_code == 422


def test_a_point_outside_the_slice_is_refused(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    assert _add(client, case_id, distance(x1=1.4)).status_code == 422
    assert _add(client, case_id, distance(y2=-0.1)).status_code == 422


def test_an_unknown_plane_or_modality_is_refused(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    assert _add(client, case_id, distance(plane="oblique")).status_code == 422
    assert _add(client, case_id, distance(modality="dwi")).status_code == 422


def test_a_negative_slice_index_is_refused(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    assert _add(client, case_id, distance(slice_index=-1)).status_code == 422


# ── Removing and scoping ─────────────────────────────────────────────────────

def test_a_measurement_can_be_removed(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)
    measurement_id = _add(client, case_id, distance()).json()["measurement_id"]

    assert client.delete(f"/api/v1/cases/measurements/{measurement_id}").status_code == 204

    assert _list(client, case_id)["total"] == 0


def test_removing_an_unknown_measurement_is_404(client: TestClient, tmp_path: Path) -> None:
    response = client.delete(
        "/api/v1/cases/measurements/00000000-0000-0000-0000-000000000000"
    )

    assert response.status_code == 404
    assert response.json()["error"] == "MEASUREMENT_NOT_FOUND"


def test_measurements_are_owner_scoped(client: TestClient, app, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)
    measurement_id = _add(client, case_id, distance()).json()["measurement_id"]

    attacker = TestClient(app)
    authenticate(attacker, email="measurement-thief@example.com")

    assert attacker.get(f"/api/v1/cases/{case_id}/measurements").status_code == 404
    assert (
        attacker.delete(f"/api/v1/cases/measurements/{measurement_id}").status_code == 404
    )
    assert _list(client, case_id)["total"] == 1


def test_deleting_a_case_takes_its_measurements(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)
    measurement_id = _add(client, case_id, distance()).json()["measurement_id"]

    assert client.delete(f"/api/v1/cases/{case_id}").status_code == 204

    assert client.delete(
        f"/api/v1/cases/measurements/{measurement_id}"
    ).status_code == 404


def test_measurements_are_recorded_in_the_activity_history(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)

    _add(client, case_id, region())

    latest = client.get("/api/v1/activity?limit=1").json()["events"][0]
    assert latest["action"] == "measurement.added"
    # A reader measurement is an attributable claim.
    assert "region on flair coronal" in latest["detail"]
