"""Subjects and the longitudinal timeline.

The dangerous failure here is a change with the wrong sign — "the tumour shrank"
when it grew — which is exactly what upload order produces when a follow-up is
uploaded before its own baseline. Most of these tests exist to pin that down:
a change is stated only between two dated studies, and the series is ordered by
acquisition date rather than by when the files arrived.
"""

from __future__ import annotations

import json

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


def _analysed_case(client: TestClient, tmp_path: Path) -> str:
    case_id = _ready_case(client, tmp_path)
    job_id = client.post(f"/api/v1/cases/{case_id}/predict").json()["job_id"]
    assert wait_for_job(client, job_id, timeout=20.0)["status"] == "COMPLETED"
    return case_id


def _subject(client: TestClient, label: str = "SUBJ-001") -> str:
    response = client.post("/api/v1/subjects", json={"label": label})
    assert response.status_code == 201, response.text
    return response.json()["subject_id"]


def _assign(client: TestClient, case_id: str, **payload) -> dict:
    response = client.patch(f"/api/v1/cases/{case_id}", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def _timeline(client: TestClient, subject_id: str) -> dict:
    response = client.get(f"/api/v1/subjects/{subject_id}/timeline")
    assert response.status_code == 200, response.text
    return response.json()


# ── Subjects ─────────────────────────────────────────────────────────────────

def test_a_subject_is_created_with_a_label(client: TestClient) -> None:
    body = client.post("/api/v1/subjects", json={"label": "  SUBJ-007  "}).json()

    # Whitespace is stripped so two labels cannot differ invisibly.
    assert body["label"] == "SUBJ-007"
    assert body["case_count"] == 0
    assert body["dated_case_count"] == 0


def test_a_blank_label_is_rejected(client: TestClient) -> None:
    assert client.post("/api/v1/subjects", json={"label": "   "}).status_code == 422
    assert client.post("/api/v1/subjects", json={"label": ""}).status_code == 422


def test_subjects_are_listed_newest_first(client: TestClient) -> None:
    first = _subject(client, "A")
    second = _subject(client, "B")

    body = client.get("/api/v1/subjects").json()

    assert [s["subject_id"] for s in body["subjects"]] == [second, first]
    assert body["total"] == 2


def test_a_subject_can_be_renamed(client: TestClient) -> None:
    subject_id = _subject(client, "OLD")

    body = client.patch(f"/api/v1/subjects/{subject_id}", json={"label": "NEW"}).json()

    assert body["label"] == "NEW"


def test_one_account_cannot_see_or_touch_anothers_subject(client: TestClient, app) -> None:
    subject_id = _subject(client, "PRIVATE")

    other = TestClient(app)
    authenticate(other, email="other@example.com")

    assert other.get(f"/api/v1/subjects/{subject_id}").status_code == 404
    assert other.get(f"/api/v1/subjects/{subject_id}/timeline").status_code == 404
    assert other.delete(f"/api/v1/subjects/{subject_id}").status_code == 404
    assert other.get("/api/v1/subjects").json()["total"] == 0


def test_deleting_a_subject_with_studies_is_refused(client: TestClient, tmp_path: Path) -> None:
    subject_id = _subject(client)
    case_id = _ready_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id)

    response = client.delete(f"/api/v1/subjects/{subject_id}")

    # Deleting a grouping label must never delete imaging.
    assert response.status_code == 409
    assert response.json()["error"] == "SUBJECT_HAS_CASES"
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 200


def test_a_subject_can_be_deleted_once_its_studies_are_detached(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    case_id = _ready_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id)

    _assign(client, case_id, detach=True)

    assert client.delete(f"/api/v1/subjects/{subject_id}").status_code == 204
    # The imaging survives the grouping.
    assert client.get(f"/api/v1/cases/{case_id}").status_code == 200


# ── Timepoint assignment ─────────────────────────────────────────────────────

def test_assigning_a_case_records_its_subject_date_and_label(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client, "SUBJ-042")
    case_id = _ready_case(client, tmp_path)

    body = _assign(
        client,
        case_id,
        subject_id=subject_id,
        study_date="2026-03-14",
        timepoint_label="baseline",
    )

    assert body["subject_id"] == subject_id
    assert body["subject_label"] == "SUBJ-042"
    assert body["study_date"] == "2026-03-14"
    assert body["timepoint_label"] == "baseline"


def test_a_case_cannot_be_attached_to_another_accounts_subject(
    client: TestClient, app, tmp_path: Path
) -> None:
    subject_id = _subject(client, "MINE")

    other = TestClient(app)
    authenticate(other, email="thief@example.com")
    case_id = _ready_case(other, tmp_path / "other")

    response = other.patch(f"/api/v1/cases/{case_id}", json={"subject_id": subject_id})

    assert response.status_code == 404
    assert response.json()["error"] == "SUBJECT_NOT_FOUND"


def test_a_date_can_be_corrected_after_an_analysis_has_run(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    case_id = _analysed_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id, study_date="2026-01-01")

    body = _assign(client, case_id, study_date="2026-02-02")

    # Correcting metadata must not disturb the result.
    assert body["study_date"] == "2026-02-02"
    entry = _timeline(client, subject_id)["entries"][0]
    assert entry["result_id"] is not None
    assert entry["volumes"]["whole_tumor_cm3"] is not None


def test_the_worklist_shows_a_cases_subject_and_timepoint(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client, "SUBJ-999")
    case_id = _ready_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id, study_date="2026-05-05", timepoint_label="3 month")

    row = next(r for r in client.get("/api/v1/cases").json()["cases"] if r["case_id"] == case_id)

    assert row["subject_label"] == "SUBJ-999"
    assert row["study_date"] == "2026-05-05"
    assert row["timepoint_label"] == "3 month"


# ── Timeline ordering ────────────────────────────────────────────────────────

def test_the_series_is_ordered_by_acquisition_date_not_upload_order(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    # The follow-up is uploaded FIRST, which is how a sign gets inverted.
    follow_up = _analysed_case(client, tmp_path / "followup")
    baseline = _analysed_case(client, tmp_path / "baseline")

    _assign(client, follow_up, subject_id=subject_id, study_date="2026-06-01")
    _assign(client, baseline, subject_id=subject_id, study_date="2026-01-01")

    entries = _timeline(client, subject_id)["entries"]

    assert [e["case_id"] for e in entries] == [baseline, follow_up]
    assert all(e["ordering_basis"] == "study_date" for e in entries)


def test_undated_studies_sort_after_dated_ones(client: TestClient, tmp_path: Path) -> None:
    subject_id = _subject(client)
    undated = _analysed_case(client, tmp_path / "undated")
    dated = _analysed_case(client, tmp_path / "dated")

    _assign(client, undated, subject_id=subject_id)
    _assign(client, dated, subject_id=subject_id, study_date="2026-04-04")

    entries = _timeline(client, subject_id)["entries"]

    # Placing an undated study among dated ones would imply a sequence the
    # dates do not support.
    assert [e["case_id"] for e in entries] == [dated, undated]
    assert entries[0]["ordering_basis"] == "study_date"
    assert entries[1]["ordering_basis"] == "upload_time"
    assert _timeline(client, subject_id)["fully_dated"] is False


def test_a_fully_dated_series_says_so(client: TestClient, tmp_path: Path) -> None:
    subject_id = _subject(client)
    case_id = _analysed_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id, study_date="2026-02-02")

    assert _timeline(client, subject_id)["fully_dated"] is True


def test_an_empty_subject_is_not_fully_dated(client: TestClient) -> None:
    subject_id = _subject(client)

    body = _timeline(client, subject_id)

    assert body["entries"] == []
    # Vacuous truth would read as reassurance about a series that does not exist.
    assert body["fully_dated"] is False


# ── Change between timepoints ────────────────────────────────────────────────

def test_a_change_is_stated_between_two_dated_studies(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    baseline = _analysed_case(client, tmp_path / "a")
    follow_up = _analysed_case(client, tmp_path / "b")
    _assign(client, baseline, subject_id=subject_id, study_date="2026-01-01")
    _assign(client, follow_up, subject_id=subject_id, study_date="2026-01-31")

    entries = _timeline(client, subject_id)["entries"]

    assert entries[0]["change_from_previous"] is None
    change = entries[1]["change_from_previous"]
    assert change is not None
    assert change["days_since_previous"] == 30
    # Both mock segmentations are the same shape, so the delta is zero — the
    # point is that a number is produced and the interval is right.
    assert change["whole_tumor_cm3"] == 0.0
    assert change["whole_tumor_cm3_per_30_days"] == 0.0


def test_the_first_study_says_there_is_nothing_before_it(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    case_id = _analysed_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id, study_date="2026-01-01")

    entry = _timeline(client, subject_id)["entries"][0]

    assert entry["change_from_previous"] is None
    assert "earliest study" in entry["change_unavailable_reason"]


def test_no_change_is_stated_for_an_undated_study(client: TestClient, tmp_path: Path) -> None:
    subject_id = _subject(client)
    dated = _analysed_case(client, tmp_path / "dated")
    undated = _analysed_case(client, tmp_path / "undated")
    _assign(client, dated, subject_id=subject_id, study_date="2026-01-01")
    _assign(client, undated, subject_id=subject_id)

    entries = _timeline(client, subject_id)["entries"]
    undated_entry = next(e for e in entries if e["case_id"] == undated)

    # This is the sign-inversion guard: no date, no direction.
    assert undated_entry["change_from_previous"] is None
    assert "no acquisition date" in undated_entry["change_unavailable_reason"]
    assert undated_entry["volumes"]["whole_tumor_cm3"] is not None


def test_a_dated_study_with_no_dated_predecessor_says_which_reason_applies(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    undated = _analysed_case(client, tmp_path / "undated")
    dated = _analysed_case(client, tmp_path / "dated")
    _assign(client, undated, subject_id=subject_id)
    _assign(client, dated, subject_id=subject_id, study_date="2026-07-07")

    entries = _timeline(client, subject_id)["entries"]
    # Dated sorts first, so it IS the earliest entry in the series.
    assert entries[0]["case_id"] == dated
    assert "earliest study" in entries[0]["change_unavailable_reason"]


def test_a_study_with_no_analysis_reports_no_volumes(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    case_id = _ready_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id, study_date="2026-01-01")

    entry = _timeline(client, subject_id)["entries"][0]

    assert entry["analysis_status"] == "NOT_STARTED"
    assert entry["volumes"] is None
    assert "no completed analysis" in entry["change_unavailable_reason"]


def test_an_unanalysed_study_does_not_become_a_baseline_for_the_next(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    unanalysed = _ready_case(client, tmp_path / "none")
    analysed = _analysed_case(client, tmp_path / "done")
    _assign(client, unanalysed, subject_id=subject_id, study_date="2026-01-01")
    _assign(client, analysed, subject_id=subject_id, study_date="2026-02-01")

    entries = _timeline(client, subject_id)["entries"]
    second = next(e for e in entries if e["case_id"] == analysed)

    # There are no volumes to compare against, so no change is invented.
    assert second["change_from_previous"] is None
    assert "No earlier study" in second["change_unavailable_reason"]


def test_the_timeline_carries_its_two_standing_caveats(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)

    body = _timeline(client, subject_id)

    assert "not co-registered" in body["registration_note"]
    assert "CR / PR / SD / PD" in body["response_assessment_note"]
    assert "RANO requires" in body["response_assessment_note"]


def test_the_timeline_carries_each_studys_input_similarity_verdict(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    case_id = _analysed_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id, study_date="2026-01-01")

    entry = _timeline(client, subject_id)["entries"][0]

    # A reader comparing two timepoints needs to know which of them to doubt.
    assert entry["input_similarity_status"] in {
        "below_reference",
        "within_reference",
        "above_reference",
        "not_available",
    }


def test_deleting_a_case_removes_it_from_the_timeline(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    keep = _analysed_case(client, tmp_path / "keep")
    drop = _analysed_case(client, tmp_path / "drop")
    _assign(client, keep, subject_id=subject_id, study_date="2026-01-01")
    _assign(client, drop, subject_id=subject_id, study_date="2026-02-01")

    assert client.delete(f"/api/v1/cases/{drop}").status_code == 204

    entries = _timeline(client, subject_id)["entries"]
    assert [e["case_id"] for e in entries] == [keep]


# ── Change arithmetic ────────────────────────────────────────────────────────
#
# The pipeline tests above run on the mock, whose segmentation is the same shape
# every time, so every delta they produce is zero. These exercise the arithmetic
# directly, because the sign is the thing that must not be wrong.

from datetime import date  # noqa: E402

from app.schemas.subjects import TimepointVolumes  # noqa: E402
from app.services.subject_service import SubjectService  # noqa: E402


def _change(before_cm3: float | None, after_cm3: float | None, days: int = 30):
    service = SubjectService.__new__(SubjectService)  # no session needed
    return service._change(
        TimepointVolumes(whole_tumor_cm3=before_cm3, tumor_core_cm3=before_cm3),
        TimepointVolumes(whole_tumor_cm3=after_cm3, tumor_core_cm3=after_cm3),
        date(2026, 1, 1),
        date(2026, 1, 1) + __import__("datetime").timedelta(days=days),
    )


def test_growth_is_positive_and_shrinkage_is_negative() -> None:
    grew = _change(10.0, 15.0)
    shrank = _change(15.0, 10.0)

    # A sign error here would read as "the tumour shrank" when it grew.
    assert grew.whole_tumor_cm3 == 5.0
    assert grew.whole_tumor_percent == 50.0
    assert shrank.whole_tumor_cm3 == -5.0
    assert round(shrank.whole_tumor_percent, 2) == -33.33


def test_the_rate_is_per_thirty_days_not_per_interval() -> None:
    over_60_days = _change(10.0, 16.0, days=60)

    assert over_60_days.days_since_previous == 60
    assert over_60_days.whole_tumor_cm3 == 6.0
    # 6 cm³ over 60 days is 3 cm³ per 30 days, not 6.
    assert over_60_days.whole_tumor_cm3_per_30_days == 3.0


def test_no_rate_is_produced_for_two_studies_on_the_same_day() -> None:
    same_day = _change(10.0, 12.0, days=0)

    assert same_day.whole_tumor_cm3 == 2.0
    assert same_day.days_since_previous == 0
    # A rate over no elapsed time is not a rate.
    assert same_day.whole_tumor_cm3_per_30_days is None


def test_growth_from_zero_has_no_percentage() -> None:
    from_nothing = _change(0.0, 4.0)

    assert from_nothing.whole_tumor_cm3 == 4.0
    # A tumour that was not segmented cannot have grown by a percentage.
    assert from_nothing.whole_tumor_percent is None


def test_a_region_missing_from_either_study_yields_no_change_for_it() -> None:
    service = SubjectService.__new__(SubjectService)
    change = service._change(
        TimepointVolumes(whole_tumor_cm3=10.0, enhancing_cm3=None),
        TimepointVolumes(whole_tumor_cm3=12.0, enhancing_cm3=3.0),
        date(2026, 1, 1),
        date(2026, 2, 1),
    )

    assert change.whole_tumor_cm3 == 2.0
    # No baseline for the enhancing region means no change for it, not a change
    # from zero.
    assert change.enhancing_cm3 is None
    assert change.enhancing_percent is None


# ── RANO assessment over the API ─────────────────────────────────────────────

def _save_rano(client: TestClient, case_id: str, **payload) -> dict:
    response = client.put(f"/api/v1/cases/{case_id}/rano", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def _rano(client: TestClient, subject_id: str) -> dict:
    response = client.get(f"/api/v1/subjects/{subject_id}/rano")
    assert response.status_code == 200, response.text
    return response.json()


def test_rano_criteria_round_trip(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    _save_rano(
        client,
        case_id,
        spd_mm2=1200.0,
        steroid_dose_mg=4.0,
        clinical_status="stable",
        new_lesion=False,
    )
    stored = client.get(f"/api/v1/cases/{case_id}/rano").json()

    assert stored["spd_mm2"] == 1200.0
    assert stored["steroid_dose_mg"] == 4.0
    assert stored["measurement_source"] == "reader_entered"


def test_a_case_with_no_entered_criteria_returns_null(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)

    assert client.get(f"/api/v1/cases/{case_id}/rano").json() is None


def test_saving_criteria_twice_replaces_them(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    _save_rano(client, case_id, spd_mm2=1000.0)
    _save_rano(client, case_id, spd_mm2=600.0, clinical_status="improved")

    stored = client.get(f"/api/v1/cases/{case_id}/rano").json()
    assert stored["spd_mm2"] == 600.0
    assert stored["clinical_status"] == "improved"


def test_the_series_computes_a_category_from_entered_criteria(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    baseline = _ready_case(client, tmp_path / "a")
    follow_up = _ready_case(client, tmp_path / "b")
    _assign(client, baseline, subject_id=subject_id, study_date="2026-01-01")
    _assign(client, follow_up, subject_id=subject_id, study_date="2026-02-01")
    _save_rano(client, baseline, spd_mm2=1000.0)
    _save_rano(client, follow_up, spd_mm2=400.0)

    body = _rano(client, subject_id)

    assert [a["category"] for a in body["assessments"]] == ["not_evaluable", "PR"]
    assert body["criteria_version"].startswith("RANO 2010")
    assert "produces no measurement and no prediction" in body["calculator_note"]


def test_a_category_is_recomputed_after_a_correction_never_stored_stale(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    baseline = _ready_case(client, tmp_path / "a")
    follow_up = _ready_case(client, tmp_path / "b")
    _assign(client, baseline, subject_id=subject_id, study_date="2026-01-01")
    _assign(client, follow_up, subject_id=subject_id, study_date="2026-02-01")
    _save_rano(client, baseline, spd_mm2=1000.0)
    _save_rano(client, follow_up, spd_mm2=400.0)
    assert _rano(client, subject_id)["assessments"][1]["category"] == "PR"

    # Correcting the measurement must re-derive the category.
    _save_rano(client, follow_up, spd_mm2=1400.0)

    assert _rano(client, subject_id)["assessments"][1]["category"] == "PD"


def test_recording_the_radiotherapy_end_date_withholds_an_early_progression(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    baseline = _ready_case(client, tmp_path / "a")
    follow_up = _ready_case(client, tmp_path / "b")
    _assign(client, baseline, subject_id=subject_id, study_date="2026-01-01")
    _assign(client, follow_up, subject_id=subject_id, study_date="2026-02-01")
    _save_rano(client, baseline, spd_mm2=1000.0)
    _save_rano(client, follow_up, spd_mm2=1400.0)
    assert _rano(client, subject_id)["assessments"][1]["category"] == "PD"

    response = client.patch(
        f"/api/v1/subjects/{subject_id}", json={"radiotherapy_end_date": "2026-01-01"}
    )
    assert response.status_code == 200
    assert response.json()["radiotherapy_end_date"] == "2026-01-01"

    withheld = _rano(client, subject_id)["assessments"][1]
    # Inside the 12-week window RANO does not allow calling progression from
    # imaging alone, so the category is withheld and the suggestion is provisional.
    assert withheld["category"] == "not_evaluable"
    assert withheld["provisional_category"] == "PD"
    assert withheld["within_post_radiotherapy_window"] is True


def test_undated_studies_are_excluded_from_rano_and_listed(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    dated = _ready_case(client, tmp_path / "a")
    undated = _ready_case(client, tmp_path / "b")
    _assign(client, dated, subject_id=subject_id, study_date="2026-01-01")
    _assign(client, undated, subject_id=subject_id)
    _save_rano(client, dated, spd_mm2=1000.0)
    _save_rano(client, undated, spd_mm2=400.0)

    body = _rano(client, subject_id)

    # A response category describes a change over time; an undated study has no
    # verifiable place in time. The omission is listed, not silent.
    assert [a["case_id"] for a in body["assessments"]] == [dated]
    assert body["excluded_undated_case_ids"] == [undated]


def test_studies_without_entered_criteria_are_listed_as_missing(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    assessed = _ready_case(client, tmp_path / "a")
    bare = _ready_case(client, tmp_path / "b")
    _assign(client, assessed, subject_id=subject_id, study_date="2026-01-01")
    _assign(client, bare, subject_id=subject_id, study_date="2026-02-01")
    _save_rano(client, assessed, spd_mm2=1000.0)

    body = _rano(client, subject_id)

    assert body["missing_assessment_case_ids"] == [bare]
    assert len(body["assessments"]) == 1


def test_an_automated_measurement_is_disclaimed_through_the_api(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    baseline = _ready_case(client, tmp_path / "a")
    follow_up = _ready_case(client, tmp_path / "b")
    _assign(client, baseline, subject_id=subject_id, study_date="2026-01-01")
    _assign(client, follow_up, subject_id=subject_id, study_date="2026-02-01")
    _save_rano(client, baseline, spd_mm2=1000.0, measurement_source="automated_extent")
    _save_rano(client, follow_up, spd_mm2=400.0, measurement_source="automated_extent")

    reasons = " ".join(_rano(client, subject_id)["assessments"][1]["reasons"])

    assert "not a reader-drawn RANO measurement" in reasons


def test_rano_criteria_are_owner_scoped(client: TestClient, app, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)
    _save_rano(client, case_id, spd_mm2=1000.0)

    attacker = TestClient(app)
    authenticate(attacker, email="rano-thief@example.com")

    assert attacker.get(f"/api/v1/cases/{case_id}/rano").status_code == 404
    assert attacker.put(f"/api/v1/cases/{case_id}/rano", json={"spd_mm2": 1.0}).status_code == 404


def test_deleting_a_case_removes_its_rano_assessment(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    case_id = _ready_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id, study_date="2026-01-01")
    _save_rano(client, case_id, spd_mm2=1000.0)

    assert client.delete(f"/api/v1/cases/{case_id}").status_code == 204

    # The cascade must take the assessment with it.
    assert _rano(client, subject_id)["assessments"] == []


def test_a_negative_measurement_is_rejected(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    response = client.put(f"/api/v1/cases/{case_id}/rano", json={"spd_mm2": -5.0})

    assert response.status_code == 422


def test_an_unknown_clinical_status_is_rejected(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)

    response = client.put(
        f"/api/v1/cases/{case_id}/rano", json={"clinical_status": "deteriorating"}
    )

    assert response.status_code == 422


# ── Treatment events ─────────────────────────────────────────────────────────

def _add_event(client: TestClient, subject_id: str, **payload) -> dict:
    response = client.post(
        f"/api/v1/subjects/{subject_id}/treatment",
        json={"event_type": "surgery", "start_date": "2026-01-01", **payload},
    )
    assert response.status_code == 201
    return response.json()


def _treatment(client: TestClient, subject_id: str) -> dict:
    response = client.get(f"/api/v1/subjects/{subject_id}/treatment")
    assert response.status_code == 200
    return response.json()


def test_treatment_events_roundtrip_earliest_first(client: TestClient) -> None:
    subject_id = _subject(client)
    _add_event(
        client,
        subject_id,
        event_type="radiotherapy",
        start_date="2026-03-01",
        end_date="2026-04-15",
        label="60 Gy / 30 fx with concurrent TMZ",
    )
    _add_event(
        client,
        subject_id,
        event_type="surgery",
        start_date="2026-01-15",
        label="Right temporal craniotomy, subtotal resection",
    )

    body = _treatment(client, subject_id)
    assert [e["event_type"] for e in body["events"]] == ["surgery", "radiotherapy"]
    assert body["radiotherapy_end_dates"] == ["2026-04-15"]
    assert body["radiotherapy_window_source"] == "treatment_events"


def test_a_treatment_event_can_be_edited_and_deleted(client: TestClient) -> None:
    subject_id = _subject(client)
    event = _add_event(client, subject_id, event_type="surgery", start_date="2026-01-01")

    update = client.put(
        f"/api/v1/subjects/treatment/{event['event_id']}",
        json={"event_type": "surgery", "start_date": "2026-01-02", "label": "Biopsy"},
    )
    assert update.status_code == 200
    assert update.json()["start_date"] == "2026-01-02"
    assert update.json()["label"] == "Biopsy"

    delete = client.delete(f"/api/v1/subjects/treatment/{event['event_id']}")
    assert delete.status_code == 204
    assert _treatment(client, subject_id)["events"] == []


def test_treatment_events_are_owner_scoped(client: TestClient, app) -> None:
    subject_id = _subject(client)
    event = _add_event(client, subject_id, event_type="surgery", start_date="2026-01-01")

    attacker = TestClient(app)
    authenticate(attacker, email="treatment-thief@example.com")

    assert attacker.get(f"/api/v1/subjects/{subject_id}/treatment").status_code == 404
    assert attacker.delete(f"/api/v1/subjects/treatment/{event['event_id']}").status_code == 404
    assert (
        attacker.put(
            f"/api/v1/subjects/treatment/{event['event_id']}",
            json={"event_type": "surgery", "start_date": "2026-01-01"},
        ).status_code
        == 404
    )
    # The real owner still has it.
    assert len(_treatment(client, subject_id)["events"]) == 1


def test_deleting_a_subject_takes_its_treatment_events(client: TestClient) -> None:
    subject_id = _subject(client)
    event = _add_event(client, subject_id, event_type="surgery", start_date="2026-01-01")

    assert client.delete(f"/api/v1/subjects/{subject_id}").status_code == 204

    # The cascade removes the events with the subject; no imaging was involved.
    assert client.delete(f"/api/v1/subjects/treatment/{event['event_id']}").status_code == 404


def test_a_radiotherapy_event_withholds_a_progression_inside_its_window(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    baseline = _ready_case(client, tmp_path / "a")
    follow_up = _ready_case(client, tmp_path / "b")
    _assign(client, baseline, subject_id=subject_id, study_date="2026-04-01")
    _assign(client, follow_up, subject_id=subject_id, study_date="2026-05-01")
    _save_rano(client, baseline, spd_mm2=1000.0)
    _save_rano(client, follow_up, spd_mm2=1400.0)
    assert _rano(client, subject_id)["assessments"][1]["category"] == "PD"

    _add_event(client, subject_id, event_type="radiotherapy", start_date="2026-02-15",
               end_date="2026-03-31")

    body = _rano(client, subject_id)
    withheld = body["assessments"][1]
    assert withheld["category"] == "not_evaluable"
    assert withheld["provisional_category"] == "PD"
    assert withheld["post_radiotherapy_window_from"] == "2026-03-31"
    assert body["radiotherapy_window_source"] == "treatment_events"


def test_a_study_before_re_irradiation_is_not_judged_against_it(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    baseline = _ready_case(client, tmp_path / "a")
    follow_up = _ready_case(client, tmp_path / "b")
    _assign(client, baseline, subject_id=subject_id, study_date="2026-01-01")
    _assign(client, follow_up, subject_id=subject_id, study_date="2026-02-01")
    _save_rano(client, baseline, spd_mm2=1000.0)
    _save_rano(client, follow_up, spd_mm2=1400.0)

    # A course that ends long AFTER both studies must not open a window over them.
    _add_event(client, subject_id, event_type="radiotherapy", start_date="2026-09-01",
               end_date="2026-10-15")

    assessment = _rano(client, subject_id)["assessments"][1]
    assert assessment["within_post_radiotherapy_window"] is False
    assert assessment["category"] == "PD"


# ── Pathology over the API ───────────────────────────────────────────────────

def _save_pathology(client: TestClient, subject_id: str, **payload) -> dict:
    response = client.put(f"/api/v1/subjects/{subject_id}/pathology", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def _pathology(client: TestClient, subject_id: str) -> dict:
    response = client.get(f"/api/v1/subjects/{subject_id}/pathology")
    assert response.status_code == 200, response.text
    return response.json()


def test_a_subject_with_no_pathology_says_the_premise_is_unchecked(client: TestClient) -> None:
    subject_id = _subject(client)

    body = _pathology(client, subject_id)

    assert body["has_pathology"] is False
    assert body["pathology"] is None
    assert "unchecked" in " ".join(body["notes"])


def test_pathology_round_trips(client: TestClient) -> None:
    subject_id = _subject(client)

    _save_pathology(
        client,
        subject_id,
        diagnosis="Astrocytoma, IDH-mutant, CNS WHO grade 3",
        tumour_family="adult_diffuse_glioma",
        who_grade=3,
        idh_status="mutant",
        codeletion_1p19q="absent",
        mgmt_promoter="methylated",
        ki67_percent=12.5,
        report_date="2026-02-20",
    )

    body = _pathology(client, subject_id)
    record = body["pathology"]
    assert record["who_grade"] == 3
    assert record["idh_status"] == "mutant"
    assert record["ki67_percent"] == 12.5
    assert record["report_date"] == "2026-02-20"
    assert body["has_pathology"] is True


def test_saving_pathology_twice_replaces_it(client: TestClient) -> None:
    subject_id = _subject(client)
    _save_pathology(client, subject_id, who_grade=2, idh_status="mutant")

    _save_pathology(client, subject_id, who_grade=4, idh_status="wildtype")

    record = _pathology(client, subject_id)["pathology"]
    assert record["who_grade"] == 4
    assert record["idh_status"] == "wildtype"


def test_a_diagnosis_line_is_capped_rather_than_accepting_a_pasted_report(
    client: TestClient,
) -> None:
    subject_id = _subject(client)

    response = client.put(
        f"/api/v1/subjects/{subject_id}/pathology", json={"diagnosis": "x" * 400}
    )

    # A pathology report is highly identifying and this application has no PHI
    # handling; the field is not a place to paste one.
    assert response.status_code == 422


def test_an_out_of_range_grade_is_rejected(client: TestClient) -> None:
    subject_id = _subject(client)

    assert (
        client.put(f"/api/v1/subjects/{subject_id}/pathology", json={"who_grade": 5}).status_code
        == 422
    )
    assert (
        client.put(f"/api/v1/subjects/{subject_id}/pathology", json={"who_grade": 0}).status_code
        == 422
    )


def test_an_unknown_marker_value_is_rejected(client: TestClient) -> None:
    subject_id = _subject(client)

    response = client.put(
        f"/api/v1/subjects/{subject_id}/pathology", json={"idh_status": "probably"}
    )

    assert response.status_code == 422


def test_pathology_reconciles_against_the_latest_graded_study(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    case_id = _analysed_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id, study_date="2026-01-01")
    _save_pathology(client, subject_id, tumour_family="adult_diffuse_glioma", who_grade=4,
                    idh_status="wildtype")

    body = _pathology(client, subject_id)

    assert body["cohort_premise"]["state"] == "holds"
    # The mock backend registers no grade model, so there is nothing to compare
    # the recorded grade against — and that is reported rather than guessed.
    assert body["grade"]["agreement"] == "not_comparable"
    assert body["compared_case_id"] is None


def test_a_refuted_premise_is_reported_without_touching_the_grade(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    case_id = _analysed_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id, study_date="2026-01-01")

    job_id = client.get("/api/v1/cases").json()["cases"][0]["latest_job_id"]
    result_id = client.get(f"/api/v1/jobs/{job_id}").json()["result_id"]
    before = client.get(f"/api/v1/results/{result_id}").json()

    _save_pathology(client, subject_id, tumour_family="meningioma", who_grade=1)

    body = _pathology(client, subject_id)
    assert body["cohort_premise"]["state"] == "refuted"
    assert any("never alters a model output" in note for note in body["notes"])

    # The strongest form of "a comparison, not a correction": the stored result
    # is byte-identical after a pathology that refutes its premise.
    after = client.get(f"/api/v1/results/{result_id}").json()
    assert json.dumps(after["who_grade"]) == json.dumps(before["who_grade"])
    assert json.dumps(after["classification"]) == json.dumps(before["classification"])


def test_an_incomplete_molecular_profile_is_called_incomplete(client: TestClient) -> None:
    subject_id = _subject(client)
    _save_pathology(client, subject_id, tumour_family="adult_diffuse_glioma", who_grade=4,
                    idh_status="not_tested")

    body = _pathology(client, subject_id)

    assert body["missing_for_integrated_diagnosis"] == ["IDH1/2 mutation status"]
    assert "molecularly defined" in " ".join(body["notes"])


def test_pathology_can_be_deleted(client: TestClient) -> None:
    subject_id = _subject(client)
    _save_pathology(client, subject_id, who_grade=4)

    assert client.delete(f"/api/v1/subjects/{subject_id}/pathology").status_code == 204

    assert _pathology(client, subject_id)["has_pathology"] is False


def test_deleting_pathology_twice_is_not_an_error(client: TestClient) -> None:
    subject_id = _subject(client)

    assert client.delete(f"/api/v1/subjects/{subject_id}/pathology").status_code == 204


def test_pathology_is_owner_scoped(client: TestClient, app) -> None:
    subject_id = _subject(client)
    _save_pathology(client, subject_id, who_grade=4)

    attacker = TestClient(app)
    authenticate(attacker, email="pathology-thief@example.com")

    assert attacker.get(f"/api/v1/subjects/{subject_id}/pathology").status_code == 404
    assert (
        attacker.put(f"/api/v1/subjects/{subject_id}/pathology", json={"who_grade": 2}).status_code
        == 404
    )
    assert attacker.delete(f"/api/v1/subjects/{subject_id}/pathology").status_code == 404
    assert _pathology(client, subject_id)["pathology"]["who_grade"] == 4


def test_deleting_a_subject_takes_its_pathology(client: TestClient) -> None:
    subject_id = _subject(client)
    _save_pathology(client, subject_id, who_grade=4)

    assert client.delete(f"/api/v1/subjects/{subject_id}").status_code == 204

    assert client.get(f"/api/v1/subjects/{subject_id}/pathology").status_code == 404


# ── Extent of resection over the API ─────────────────────────────────────────

def _resection(client: TestClient, subject_id: str) -> dict:
    response = client.get(f"/api/v1/subjects/{subject_id}/resection")
    assert response.status_code == 200, response.text
    return response.json()


def test_a_subject_with_no_surgery_has_nothing_to_assess(client: TestClient) -> None:
    subject_id = _subject(client)

    body = _resection(client, subject_id)

    assert body["surgery_count"] == 0
    assert body["assessments"] == []
    assert "treatment events" in body["note"]


def test_resection_is_measured_across_a_recorded_surgery(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    pre = _analysed_case(client, tmp_path / "pre")
    post = _analysed_case(client, tmp_path / "post")
    _assign(client, pre, subject_id=subject_id, study_date="2026-03-08")
    _assign(client, post, subject_id=subject_id, study_date="2026-03-11")
    _add_event(client, subject_id, event_type="surgery", start_date="2026-03-10",
               label="Gross total resection")

    body = _resection(client, subject_id)

    assert body["surgery_count"] == 1
    assessment = body["assessments"][0]
    assert assessment["pre_op_case_id"] == pre
    assert assessment["post_op_case_id"] == post
    assert assessment["days_before_surgery"] == 2
    assert assessment["days_after_surgery"] == 1
    assert assessment["timing"] == "within_window"
    # The mock segments the same shape each time, so the measured change is
    # zero; what matters is that both regions were compared.
    assert {r["key"] for r in assessment["regions"]} == {"ET", "TC", "WT"}


def test_a_late_post_operative_study_is_flagged_outside_the_window(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    pre = _analysed_case(client, tmp_path / "pre")
    post = _analysed_case(client, tmp_path / "post")
    _assign(client, pre, subject_id=subject_id, study_date="2026-03-08")
    _assign(client, post, subject_id=subject_id, study_date="2026-04-20")
    _add_event(client, subject_id, event_type="surgery", start_date="2026-03-10")

    assessment = _resection(client, subject_id)["assessments"][0]

    assert assessment["timing"] == "outside_window"
    assert "reactive enhancement" in " ".join(assessment["reasons"])


def test_no_gross_total_category_is_returned_by_the_api(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    pre = _analysed_case(client, tmp_path / "pre")
    post = _analysed_case(client, tmp_path / "post")
    _assign(client, pre, subject_id=subject_id, study_date="2026-03-08")
    _assign(client, post, subject_id=subject_id, study_date="2026-03-11")
    _add_event(client, subject_id, event_type="surgery", start_date="2026-03-10")

    assessment = _resection(client, subject_id)["assessments"][0]

    # Published thresholds disagree, so no category is manufactured.
    assert "No gross-total / subtotal category is assigned" in " ".join(assessment["reasons"])
    assert "category" not in assessment


def test_an_undated_study_is_not_used_as_either_side(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    undated = _analysed_case(client, tmp_path / "undated")
    _assign(client, undated, subject_id=subject_id)
    _add_event(client, subject_id, event_type="surgery", start_date="2026-03-10")

    assessment = _resection(client, subject_id)["assessments"][0]

    # It has no verifiable place either side of the surgery.
    assert assessment["regions"] == []
    assert "no dated study before the surgery" in " ".join(assessment["reasons"])


def test_only_a_surgery_event_triggers_an_assessment(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    _add_event(client, subject_id, event_type="radiotherapy", start_date="2026-03-10")

    body = _resection(client, subject_id)

    assert body["surgery_count"] == 0


def test_resection_is_owner_scoped(client: TestClient, app) -> None:
    subject_id = _subject(client)

    attacker = TestClient(app)
    authenticate(attacker, email="resection-thief@example.com")

    assert attacker.get(f"/api/v1/subjects/{subject_id}/resection").status_code == 404
