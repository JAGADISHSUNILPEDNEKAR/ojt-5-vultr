"""RANO-LGG (van den Bent et al., Lancet Oncol 2011) as its own criteria set.

Thresholds follow the reproduction of that paper in Chukwueke and Wen, CNS
Oncology 2019, Table 3, and the baseline-or-best-response comparison in Kim
et al., Seminars in Radiation Oncology 2015, Table 1. Minor response is at
least 25% and less than 50% (van den Bent et al., Neuro-Oncology 2025).
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.core.config import get_settings
from app.services.rano import (
    CRITERIA_VERSION,
    CRITERIA_VERSION_RANO_2_0,
    assess_series_for_version,
)
from app.services.rano_lgg import (
    CRITERIA_VERSION_RANO_LGG,
    RanoLggTimepointInput,
    assess_series_rano_lgg,
)
from tests.test_subjects_timeline import (
    _analysed_case,
    _assign,
    _rano,
    _ready_case,
    _save_rano,
    _subject,
)

BASE = date(2026, 1, 1)


def _point(day: int, product: float | None, **overrides) -> RanoLggTimepointInput:
    values = dict(
        case_id=f"d{day}",
        study_date=BASE + timedelta(days=day),
        t2_flair_spd_mm2=product,
        steroid_dose_mg=0.0,
        clinical_status="stable",
        residual_enhancement=False,
        measurable_disease=True,
        measurement_source="reader_entered",
    )
    values.update(overrides)
    return RanoLggTimepointInput(**values)


def _categories(points: list[RanoLggTimepointInput]) -> list[str]:
    return [item.category for item in assess_series_rano_lgg(points)]


def _follow(points: list[RanoLggTimepointInput]):
    assessed = assess_series_rano_lgg(points)
    return assessed[-1]


def test_partial_response_is_at_least_50_percent_below_baseline_and_needs_four_weeks() -> None:
    just_under = _follow([_point(0, 1000), _point(40, 500.1)])
    exact = assess_series_rano_lgg([_point(0, 1000), _point(40, 500), _point(80, 500)])
    above = assess_series_rano_lgg(
        [_point(0, 1000), _point(40, 499.9), _point(80, 499.9)]
    )
    assert just_under.category == "MR"
    assert exact[1].category == "PR"
    assert exact[1].confirmed is True
    assert exact[2].provisional_category == "PR"
    assert above[1].category == "PR"


def test_partial_response_is_not_asserted_before_28_days() -> None:
    short = _follow([_point(0, 1000), _point(27, 500)])
    exact = assess_series_rano_lgg([_point(0, 1000), _point(28, 500), _point(56, 500)])
    assert short.category == "not_evaluable"
    assert short.provisional_category == "PR"
    assert "4 weeks" in " ".join(short.reasons)
    assert exact[1].category == "PR"
    assert exact[1].confirmed is True
    assert (exact[1].study_date - exact[0].study_date).days == 28


def test_an_unsustained_partial_response_is_not_asserted() -> None:
    # 600 is 40% below baseline (minor response) and under 25% above the
    # nadir of 500, so the partial response is not still present.
    lost = assess_series_rano_lgg(
        [_point(0, 1000), _point(40, 500), _point(80, 600)]
    )
    assert lost[1].category == "not_evaluable"
    assert lost[1].confirmed is False
    assert lost[2].category == "MR"


def test_minor_response_bounds() -> None:
    just_under = _follow([_point(0, 1000), _point(40, 750.1)])
    exact = _follow([_point(0, 1000), _point(40, 750)])
    just_over = _follow([_point(0, 1000), _point(40, 749.9)])
    just_under_pr = _follow([_point(0, 1000), _point(40, 500.1)])
    assert just_under.category == "SD"
    assert exact.category == "MR"
    assert just_over.category == "MR"
    assert just_under_pr.category == "MR"
    assert "four-week" not in " ".join(exact.reasons).lower() or "does not require" in " ".join(
        exact.reasons
    )


def test_progression_is_25_percent_above_nadir_not_baseline() -> None:
    just_under = _follow([_point(0, 1000, steroid_dose_mg=4), _point(40, 1249.9, steroid_dose_mg=4)])
    exact = _follow([_point(0, 1000, steroid_dose_mg=4), _point(40, 1250, steroid_dose_mg=4)])
    just_over = _follow([_point(0, 1000, steroid_dose_mg=4), _point(40, 1250.1, steroid_dose_mg=4)])
    rebound = _follow(
        [
            _point(0, 1000, steroid_dose_mg=4),
            _point(40, 400, steroid_dose_mg=4),
            _point(80, 500, steroid_dose_mg=4),
        ]
    )
    assert just_under.category == "SD"
    assert exact.category == "PD"
    assert just_over.category == "PD"
    # 500 is 25% above the nadir of 400 and still 50% below baseline.
    assert rebound.category == "PD"
    assert rebound.baseline_spd_mm2 == 1000
    assert rebound.nadir_spd_mm2 == 400


def test_a_size_increase_on_a_lower_steroid_dose_is_not_progression() -> None:
    held = _follow(
        [_point(0, 1000, steroid_dose_mg=8), _point(40, 1300, steroid_dose_mg=4)]
    )
    assert held.category == "not_evaluable"
    assert held.provisional_category is None
    assert "not called progression" in " ".join(held.reasons)


def test_a_rebound_below_baseline_on_a_lower_steroid_dose_can_still_be_minor_response() -> None:
    # 1000 → 400 → 600 is 40% below baseline and 50% above nadir.
    # Steroids fell, so the nadir increase is not progression. 40% is minor response.
    assessed = _follow(
        [
            _point(0, 1000, steroid_dose_mg=8),
            _point(40, 400, steroid_dose_mg=8),
            _point(80, 600, steroid_dose_mg=4),
        ]
    )
    assert assessed.category == "MR"
    assert "not called progression" in " ".join(assessed.reasons) or "lower" in " ".join(
        assessed.reasons
    )


def test_new_lesion_and_new_enhancement_and_clinical_decline_are_progression() -> None:
    lesion = _follow([_point(0, 1000), _point(40, 1000, new_lesion=True)])
    enhancement = _follow(
        [_point(0, 1000), _point(40, 800, new_or_increased_enhancement=True)]
    )
    worse = _follow([_point(0, 1000), _point(40, 400, clinical_status="worse")])
    assert lesion.category == "PD"
    assert enhancement.category == "PD"
    assert worse.category == "PD"
    assert "radiation field" in " ".join(lesion.reasons)


def test_steroid_increase_alone_is_not_progression() -> None:
    increased = _follow(
        [_point(0, 1000, steroid_dose_mg=2), _point(40, 1000, steroid_dose_mg=4)]
    )
    assert increased.category == "not_evaluable"
    assert increased.provisional_category != "PD"
    assert "not progression" in " ".join(increased.reasons)


def test_missing_steroid_is_not_zero_and_blocks_a_measured_response() -> None:
    missing = _follow(
        [_point(0, 1000, steroid_dose_mg=4), _point(40, 500, steroid_dose_mg=None)]
    )
    explicit_zero = assess_series_rano_lgg(
        [
            _point(0, 1000, steroid_dose_mg=4),
            _point(40, 500, steroid_dose_mg=0),
            _point(80, 500, steroid_dose_mg=0),
        ]
    )
    assert missing.category == "not_evaluable"
    assert missing.provisional_category == "PR"
    assert "not zero" in " ".join(missing.reasons)
    assert explicit_zero[1].category == "PR"
    assert explicit_zero[1].confirmed is True


def test_complete_response_requires_a_recorded_zero_dose_and_no_residual_enhancement() -> None:
    ready = _follow(
        [
            _point(0, 1000, steroid_dose_mg=4),
            _point(40, 0, steroid_dose_mg=0, residual_enhancement=False),
        ]
    )
    # No four-week requirement is stated for complete response, so it is asserted
    # on this study. The provisional partial response above was the unconfirmed
    # partial-response path; this one meets complete response first.
    asserted = assess_series_rano_lgg(
        [
            _point(0, 1000, steroid_dose_mg=4),
            _point(40, 0, steroid_dose_mg=0, residual_enhancement=False),
        ]
    )[1]
    unknown = _follow(
        [
            _point(0, 1000, steroid_dose_mg=4),
            _point(40, 0, steroid_dose_mg=0, residual_enhancement=None),
        ]
    )
    still_on_steroids = assess_series_rano_lgg(
        [
            _point(0, 1000, steroid_dose_mg=4),
            _point(40, 0, steroid_dose_mg=2, residual_enhancement=False),
            _point(80, 0, steroid_dose_mg=2, residual_enhancement=False),
        ]
    )[1]
    assert asserted.category == "CR"
    assert "physiologic" in " ".join(asserted.reasons)
    assert unknown.category == "not_evaluable"
    assert unknown.provisional_category == "PR"
    assert still_on_steroids.category == "PR"
    assert ready.category == asserted.category


def test_a_missing_product_is_not_zero_and_a_missing_baseline_is_not_evaluable() -> None:
    missing = _follow([_point(0, 1000), _point(40, None)])
    no_baseline_product = _follow([_point(0, None), _point(40, 400)])
    assert missing.category == "not_evaluable"
    assert missing.spd_mm2 is None
    assert "not zero" in " ".join(missing.reasons)
    assert no_baseline_product.category == "not_evaluable"
    assert no_baseline_product.percent_change_from_baseline is None


def test_non_measurable_disease_does_not_use_the_percentage_thresholds() -> None:
    stable = _follow(
        [
            _point(0, 1000, measurable_disease=False),
            _point(40, 200, measurable_disease=False),
        ]
    )
    progressed = _follow(
        [
            _point(0, 1000, measurable_disease=False),
            _point(
                40,
                200,
                measurable_disease=False,
                unequivocal_nonmeasurable_progression=True,
            ),
        ]
    )
    assert stable.category == "SD"
    assert stable.category != "PR"
    assert progressed.category == "PD"


def test_an_automated_extent_is_not_a_target_lesion_and_is_not_the_baseline() -> None:
    assessed = assess_series_rano_lgg(
        [
            _point(0, 50, measurement_source="automated_extent", case_id="auto"),
            _point(10, 1000, case_id="base"),
            _point(50, 400, case_id="later"),
            _point(90, 400, case_id="confirm"),
        ]
    )
    by_id = {item.case_id: item for item in assessed}
    assert by_id["auto"].category == "not_evaluable"
    assert by_id["auto"].is_baseline is False
    assert "NE measurement" in " ".join(by_id["auto"].reasons)
    assert by_id["base"].is_baseline is True
    assert by_id["later"].category == "PR"
    assert by_id["later"].baseline_spd_mm2 == 1000


def test_a_foreign_stored_version_is_not_recategorised() -> None:
    assessed = assess_series_rano_lgg(
        [
            _point(0, 1000),
            _point(40, 400, criteria_version="RANO-LGG (draft)", case_id="old"),
        ]
    )
    assert assessed[1].category == "not_evaluable"
    assert assessed[1].criteria_version == "RANO-LGG (draft)"
    assert "not recategorised" in " ".join(assessed[1].reasons).lower() or (
        "not" in " ".join(assessed[1].reasons).lower()
        and "recategorised" in " ".join(assessed[1].reasons).lower()
    )


def test_dispatch_does_not_run_lgg_inputs_through_rano_2010() -> None:
    from app.services.rano import TimepointInput

    assessed = assess_series_for_version(
        CRITERIA_VERSION_RANO_LGG,
        [TimepointInput(case_id="a", study_date=BASE, spd_mm2=1000)],
        legacy_null_is_rano_2010=False,
    )
    assert assessed[0].category == "not_evaluable"
    assert assessed[0].criteria_version == CRITERIA_VERSION_RANO_LGG
    assert "not recategorised" in " ".join(assessed[0].reasons).lower() or (
        "not a calculator" in " ".join(assessed[0].reasons)
    )


def test_the_baseline_itself_is_not_a_response() -> None:
    assessed = assess_series_rano_lgg([_point(0, 0, steroid_dose_mg=0)])
    assert assessed[0].is_baseline is True
    assert assessed[0].category == "not_evaluable"


def _save_lgg(client: TestClient, case_id: str, **payload) -> dict:
    body = {
        "criteria_version": CRITERIA_VERSION_RANO_LGG,
        "clinical_status": "stable",
        "measurable_disease": True,
        "steroid_dose_mg": 0,
        "residual_enhancement": False,
    }
    body.update(payload)
    response = client.put(f"/api/v1/cases/{case_id}/rano", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _column(sql: str, **params):
    engine = create_engine(get_settings().database_url)
    with engine.connect() as connection:
        return connection.execute(text(sql), params).scalar()


def test_saving_lgg_does_not_write_the_other_criteria_tables(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    case_id = _ready_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id, study_date="2026-01-01")
    _save_rano(client, case_id, spd_mm2=1000, steroid_dose_mg=4)
    client.put(
        f"/api/v1/cases/{case_id}/rano",
        json={
            "criteria_version": CRITERIA_VERSION_RANO_2_0,
            "clinical_setting": "pretreatment",
            "spd_mm2": 800,
            "steroid_dose_mg": 4,
        },
    )
    stored = _save_lgg(
        client,
        case_id,
        t2_flair_spd_mm2=400,
        spd_mm2=99999,
        steroid_dose_mg=0,
    )
    assert stored["criteria_version"] == CRITERIA_VERSION_RANO_LGG
    assert stored["t2_flair_spd_mm2"] == 400
    assert stored["spd_mm2"] is None

    _save_lgg(client, case_id, t2_flair_spd_mm2=450, steroid_dose_mg=0)
    assert client.get(f"/api/v1/cases/{case_id}/rano").json()["spd_mm2"] == 1000
    rano2 = client.get(
        f"/api/v1/cases/{case_id}/rano",
        params={"criteria_version": CRITERIA_VERSION_RANO_2_0},
    ).json()
    assert rano2["spd_mm2"] == 800
    echoed = client.get(
        f"/api/v1/cases/{case_id}/rano",
        params={"criteria_version": CRITERIA_VERSION_RANO_LGG},
    ).json()
    assert echoed["t2_flair_spd_mm2"] == 450
    assert _column("SELECT spd_mm2 FROM rano_assessments") == 1000
    assert _column("SELECT spd_mm2 FROM rano_2_assessments") == 800
    assert _column("SELECT t2_flair_spd_mm2 FROM rano_lgg_assessments") == 450


def test_a_historical_lgg_version_is_not_rewritten(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    baseline = _ready_case(client, tmp_path / "a")
    follow = _ready_case(client, tmp_path / "b")
    _assign(client, baseline, subject_id=subject_id, study_date="2026-01-01")
    _assign(client, follow, subject_id=subject_id, study_date="2026-03-01")
    _save_lgg(client, baseline, t2_flair_spd_mm2=1000, steroid_dose_mg=4)
    _save_lgg(client, follow, t2_flair_spd_mm2=400, steroid_dose_mg=4)
    engine = create_engine(get_settings().database_url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE rano_lgg_assessments SET criteria_version = 'RANO-LGG (draft)' "
                "WHERE case_id = :case_id"
            ),
            {"case_id": follow},
        )
    body = _rano(client, subject_id)
    by_version = {item["criteria_version"]: item for item in body["criteria_sets"]}
    lgg = by_version[CRITERIA_VERSION_RANO_LGG]
    follow_row = next(item for item in lgg["assessments"] if item["case_id"] == follow)
    assert follow_row["category"] == "not_evaluable"
    assert follow_row["criteria_version"] == "RANO-LGG (draft)"
    assert _column(
        "SELECT criteria_version FROM rano_lgg_assessments WHERE case_id = :case_id",
        case_id=follow,
    ) == "RANO-LGG (draft)"


def test_the_subject_series_returns_all_three_criteria_sets(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    case_id = _ready_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id, study_date="2026-04-01")
    _save_lgg(client, case_id, t2_flair_spd_mm2=1000, steroid_dose_mg=4)
    body = _rano(client, subject_id)
    versions = {item["criteria_version"] for item in body["criteria_sets"]}
    assert versions == {CRITERIA_VERSION, CRITERIA_VERSION_RANO_2_0, CRITERIA_VERSION_RANO_LGG}
    assert CRITERIA_VERSION_RANO_LGG in body["disclaimer"]
    assert "never recategorised" in body["disclaimer"]
    assert body["criteria_version"] == CRITERIA_VERSION
    lgg = next(
        item
        for item in body["criteria_sets"]
        if item["criteria_version"] == CRITERIA_VERSION_RANO_LGG
    )
    assert lgg["assessments"][0]["is_baseline"] is True
    assert lgg["assessments"][0]["measurement_basis"] == "reader_entered_t2_flair_product"
    assert "NE measurement" in " ".join(lgg["assessments"][0]["reasons"])


def test_get_without_a_version_does_not_return_the_lgg_row(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)
    _save_lgg(client, case_id, t2_flair_spd_mm2=10, steroid_dose_mg=0)
    assert client.get(f"/api/v1/cases/{case_id}/rano").json() is None


def test_omitting_clinical_status_is_rejected_and_a_missing_dose_is_stored_null(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)
    rejected = client.put(
        f"/api/v1/cases/{case_id}/rano",
        json={"criteria_version": CRITERIA_VERSION_RANO_LGG, "t2_flair_spd_mm2": 10},
    )
    assert rejected.status_code == 422
    stored = _save_lgg(
        client,
        case_id,
        t2_flair_spd_mm2=10,
        steroid_dose_mg=None,
        clinical_status="stable",
    )
    assert stored["steroid_dose_mg"] is None
    assert _column("SELECT steroid_dose_mg FROM rano_lgg_assessments") is None


def test_deleting_a_case_removes_the_lgg_row(client: TestClient, tmp_path: Path) -> None:
    case_id = _ready_case(client, tmp_path)
    _save_lgg(client, case_id, t2_flair_spd_mm2=10, steroid_dose_mg=0)
    assert client.delete(f"/api/v1/cases/{case_id}").status_code == 204
    assert _column("SELECT COUNT(*) FROM rano_lgg_assessments") == 0


def test_who_grade_does_not_select_or_change_a_criteria_set(
    client: TestClient, tmp_path: Path
) -> None:
    subject_id = _subject(client)
    case_id = _analysed_case(client, tmp_path)
    _assign(client, case_id, subject_id=subject_id, study_date="2026-01-01")

    def _set_grade(group: str | None, numeric: int | None) -> None:
        payload = {
            "who_grade": {
                "status": "completed",
                "grade_group": group,
                "who_grade": numeric,
            }
        }
        engine = create_engine(get_settings().database_url)
        with engine.begin() as connection:
            connection.execute(
                text(
                    "UPDATE results SET metadata_json = :metadata WHERE case_id = :case_id"
                ),
                {"metadata": json.dumps(payload), "case_id": case_id},
            )

    for group, numeric in (("2-3", 2), ("2-3", 3), ("4", 4), (None, None)):
        _set_grade(group, numeric)
        assert client.get(f"/api/v1/cases/{case_id}/rano").json() is None
        assert (
            client.get(
                f"/api/v1/cases/{case_id}/rano",
                params={"criteria_version": CRITERIA_VERSION_RANO_LGG},
            ).json()
            is None
        )
        assert _column("SELECT COUNT(*) FROM rano_lgg_assessments") == 0
        assert _column("SELECT COUNT(*) FROM rano_assessments") == 0
        assert _column("SELECT COUNT(*) FROM rano_2_assessments") == 0

    client.put(
        f"/api/v1/subjects/{subject_id}/pathology",
        json={"who_grade": 2, "tumour_family": "adult_diffuse_glioma"},
    )
    assert _column("SELECT COUNT(*) FROM rano_lgg_assessments") == 0

    _set_grade(None, None)
    _save_lgg(client, case_id, t2_flair_spd_mm2=640, steroid_dose_mg=2, clinical_status="stable")
    _set_grade("4", 4)
    client.put(
        f"/api/v1/subjects/{subject_id}/pathology",
        json={"who_grade": 4, "tumour_family": "adult_diffuse_glioma"},
    )
    echoed = client.get(
        f"/api/v1/cases/{case_id}/rano",
        params={"criteria_version": CRITERIA_VERSION_RANO_LGG},
    ).json()
    assert echoed["t2_flair_spd_mm2"] == 640
    assert echoed["criteria_version"] == CRITERIA_VERSION_RANO_LGG
    assert _column("SELECT COUNT(*) FROM rano_assessments") == 0
    assert _column("SELECT COUNT(*) FROM rano_2_assessments") == 0


def test_a_grade_field_in_the_body_does_not_choose_lgg(
    client: TestClient, tmp_path: Path
) -> None:
    case_id = _ready_case(client, tmp_path)
    response = client.put(
        f"/api/v1/cases/{case_id}/rano",
        json={"spd_mm2": 1000, "grade_group": "2-3", "who_grade": 2},
    )
    assert response.status_code == 200
    assert response.json()["criteria_version"] == CRITERIA_VERSION
    assert _column("SELECT COUNT(*) FROM rano_lgg_assessments") == 0
