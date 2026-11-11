"""Persistence for two RANO criteria versions on one timepoint.

Historical `rano_assessments` rows with a null `criteria_version` stay RANO 2010.
Saving RANO 2.0 writes a different row and does not recategorise the first.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.core.config import get_settings
from app.services.rano import CRITERIA_VERSION, CRITERIA_VERSION_RANO_2_0
from tests.test_subjects_timeline import _assign, _rano, _ready_case, _save_rano, _subject


def _save_rano_2(client: TestClient, case_id: str, **payload) -> dict:
    body = {
        "criteria_version": CRITERIA_VERSION_RANO_2_0,
        "clinical_setting": "pretreatment",
        "antiangiogenic_assessment": False,
    }
    body.update(payload)
    response = client.put(f"/api/v1/cases/{case_id}/rano", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _column(sql: str):
    engine = create_engine(get_settings().database_url)
    with engine.connect() as connection:
        return connection.execute(text(sql)).scalar()


def test_a_new_rano_2010_assessment_stores_its_version(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)
    stored = _save_rano(client, case_id, spd_mm2=1000.0)

    assert stored["criteria_version"] == CRITERIA_VERSION
    assert _column("SELECT criteria_version FROM rano_assessments") == CRITERIA_VERSION


def test_a_historical_null_version_stays_null_and_is_still_rano_2010(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    baseline = _ready_case(client, tmp_path / "a")
    follow = _ready_case(client, tmp_path / "b")
    _assign(client, baseline, subject_id=subject_id, study_date="2026-01-01")
    _assign(client, follow, subject_id=subject_id, study_date="2026-03-01")
    _save_rano(client, baseline, spd_mm2=1000.0, steroid_dose_mg=4.0)
    _save_rano(client, follow, spd_mm2=400.0, steroid_dose_mg=4.0)

    engine = create_engine(get_settings().database_url)
    with engine.begin() as connection:
        connection.execute(text("UPDATE rano_assessments SET criteria_version = NULL"))

    body = _rano(client, subject_id)
    assert [item["category"] for item in body["assessments"]] == ["not_evaluable", "PR"]
    assert body["criteria_version"] == CRITERIA_VERSION
    assert body["assessments"][1]["criteria_version"] == CRITERIA_VERSION
    # Reading the series must not backfill the column.
    assert _column("SELECT COUNT(*) FROM rano_assessments WHERE criteria_version IS NULL") == 2
    echoed = client.get(f"/api/v1/cases/{follow}/rano").json()
    assert echoed["criteria_version"] == CRITERIA_VERSION
    engine = create_engine(get_settings().database_url)
    with engine.connect() as connection:
        stored = connection.execute(
            text("SELECT criteria_version FROM rano_assessments WHERE case_id = :case_id"),
            {"case_id": follow},
        ).scalar()
    assert stored is None


def test_both_versions_can_exist_for_one_timepoint_and_editing_one_keeps_the_other(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    baseline = _ready_case(client, tmp_path / "a")
    follow = _ready_case(client, tmp_path / "b")
    _assign(client, baseline, subject_id=subject_id, study_date="2026-01-01")
    _assign(client, follow, subject_id=subject_id, study_date="2026-06-01")
    # Pre-treatment numbers that disagree once a post-RT baseline is used.
    _save_rano(client, baseline, spd_mm2=2000.0, steroid_dose_mg=4.0)
    _save_rano(client, follow, spd_mm2=600.0, steroid_dose_mg=4.0)
    client.patch(
        f"/api/v1/subjects/{subject_id}",
        json={"radiotherapy_end_date": "2026-01-15"},
    )
    _save_rano_2(
        client,
        baseline,
        spd_mm2=2000.0,
        steroid_dose_mg=4.0,
        clinical_setting="newly_diagnosed_radiotherapy",
    )
    _save_rano_2(
        client,
        follow,
        spd_mm2=600.0,
        steroid_dose_mg=4.0,
        clinical_setting="newly_diagnosed_radiotherapy",
    )

    legacy = client.get(f"/api/v1/cases/{follow}/rano").json()
    current = client.get(
        f"/api/v1/cases/{follow}/rano",
        params={"criteria_version": CRITERIA_VERSION_RANO_2_0},
    ).json()
    assert legacy["criteria_version"] == CRITERIA_VERSION
    assert legacy["spd_mm2"] == 600.0
    assert current["criteria_version"] == CRITERIA_VERSION_RANO_2_0
    assert current["clinical_setting"] == "newly_diagnosed_radiotherapy"

    _save_rano_2(
        client,
        follow,
        spd_mm2=900.0,
        steroid_dose_mg=4.0,
        clinical_setting="newly_diagnosed_radiotherapy",
    )
    assert client.get(f"/api/v1/cases/{follow}/rano").json()["spd_mm2"] == 600.0
    _save_rano(client, follow, spd_mm2=700.0, steroid_dose_mg=4.0)
    assert (
        client.get(
            f"/api/v1/cases/{follow}/rano",
            params={"criteria_version": CRITERIA_VERSION_RANO_2_0},
        ).json()["spd_mm2"]
        == 900.0
    )

    body = _rano(client, subject_id)
    by_version = {item["criteria_version"]: item for item in body["criteria_sets"]}
    assert set(by_version) == {
        CRITERIA_VERSION,
        CRITERIA_VERSION_RANO_2_0,
        "RANO-LGG (2011)",
    }
    assert by_version["RANO-LGG (2011)"]["assessments"] == []
    legacy_follow = next(
        item
        for item in by_version[CRITERIA_VERSION]["assessments"]
        if item["case_id"] == follow
    )
    current_follow = next(
        item
        for item in by_version[CRITERIA_VERSION_RANO_2_0]["assessments"]
        if item["case_id"] == follow
    )
    # RANO 2010 still compares 700 with the first study, 2000: a 65% decrease.
    assert legacy_follow["category"] == "PR"
    assert legacy_follow["baseline_spd_mm2"] == 2000.0
    # RANO 2.0 does not use the 1 January scan, which is before radiotherapy
    # ended on 15 January. The June scan is the post-RT baseline, not a response.
    assert current_follow["is_baseline"] is True
    assert current_follow["category"] == "not_evaluable"
    assert "never recategorised" in body["disclaimer"]
    assert CRITERIA_VERSION in body["disclaimer"]
    assert CRITERIA_VERSION_RANO_2_0 in body["disclaimer"]
    assert body["criteria_version"] == CRITERIA_VERSION
    assert [item["category"] for item in body["assessments"]] == [
        item["category"] for item in by_version[CRITERIA_VERSION]["assessments"]
    ]


def test_rano_2_without_a_setting_is_rejected(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)
    response = client.put(
        f"/api/v1/cases/{case_id}/rano",
        json={"criteria_version": CRITERIA_VERSION_RANO_2_0, "spd_mm2": 10},
    )
    assert response.status_code == 422


def test_get_without_a_version_does_not_return_the_rano_2_row(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)
    _save_rano_2(client, case_id, spd_mm2=10)
    assert client.get(f"/api/v1/cases/{case_id}/rano").json() is None


def test_a_case_from_another_subject_is_not_a_comparison_point(
    client: TestClient, tmp_path: Path
) -> None:
    first = _subject(client, "SUBJ-A")
    second = _subject(client, "SUBJ-B")
    own = _ready_case(client, tmp_path / "a")
    other = _ready_case(client, tmp_path / "b")
    _assign(client, own, subject_id=first, study_date="2026-01-01")
    _assign(client, other, subject_id=second, study_date="2026-02-01")
    _save_rano(client, own, spd_mm2=1000.0)
    _save_rano(client, other, spd_mm2=100.0)
    _save_rano_2(client, other, spd_mm2=100.0)

    body = _rano(client, first)
    ids = {item["case_id"] for item in body["assessments"]}
    assert ids == {own}
    for criteria_set in body["criteria_sets"]:
        assert all(item["case_id"] == own for item in criteria_set["assessments"])


def test_deleting_a_case_removes_both_criteria_rows(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    case_id = _ready_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id, study_date="2026-01-01")
    _save_rano(client, case_id, spd_mm2=1000.0)
    _save_rano_2(client, case_id, spd_mm2=1000.0)

    assert client.delete(f"/api/v1/cases/{case_id}").status_code == 204
    assert _column("SELECT COUNT(*) FROM rano_assessments") == 0
    assert _column("SELECT COUNT(*) FROM rano_2_assessments") == 0
