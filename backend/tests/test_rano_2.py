"""RANO 2.0 calculator tests.

Expected categories come from Wen et al., J Clin Oncol 2023;41(33):5187-5199
(RANO 2.0), not from the RANO 2010 implementation. Where a category for a failed
steroid condition is the residual "stable disease" category, that reading is the
summary table in Ellingson et al., AJNR 2024, which operationalises RANO 2.0.
Each test names the rule it is checking.

This file does not change RANO 2010 expectations. Those stay in test_rano.py.
"""

from __future__ import annotations

from datetime import date, timedelta

from app.services.rano import (
    CRITERIA_VERSION,
    CRITERIA_VERSION_RANO_2_0,
    T2_FLAIR_CAVEAT,
    TimepointInput,
    assess_series,
    assess_series_for_version,
    assess_series_rano_2,
    resolved_legacy_rano_2010_version,
)

BASE = date(2026, 1, 1)


def point(day: int, spd: float | None = None, **overrides) -> TimepointInput:
    values = {
        "clinical_setting": "pretreatment",
        "antiangiogenic_assessment": False,
        "steroid_dose_mg": 4.0,
    }
    values.update(overrides)
    return TimepointInput(
        case_id=f"case-{day}",
        study_date=BASE + timedelta(days=day),
        spd_mm2=spd,
        **values,
    )


def categories(assessments) -> list[str]:
    return [item.category for item in assessments]


def reasons(assessment) -> str:
    return " ".join(assessment.reasons)


# ── The two calculators stay separate ────────────────────────────────────────

def test_rano_2010_does_not_read_a_rano_2_setting() -> None:
    """Wen 2023 moves the baseline. RANO 2010 must not."""
    series = [
        point(0, 2000.0, clinical_setting="newly_diagnosed_radiotherapy"),
        point(40, 1000.0, clinical_setting="newly_diagnosed_radiotherapy"),
    ]
    legacy = assess_series(series, radiotherapy_end_dates=[BASE + timedelta(days=5)])
    # Day 40 is a 50% decrease from the first study. RANO 2010 still uses that
    # first study as baseline, even if a caller attached a RANO 2.0 setting.
    assert legacy[1].category == "PR"
    assert legacy[1].criteria_version == CRITERIA_VERSION
    assert legacy[0].is_baseline is True


def test_a_null_version_is_rano_2010_only_as_the_legacy_rule() -> None:
    assert resolved_legacy_rano_2010_version(None) == CRITERIA_VERSION
    assert resolved_legacy_rano_2010_version("") == CRITERIA_VERSION
    assert resolved_legacy_rano_2010_version(CRITERIA_VERSION_RANO_2_0) == (
        CRITERIA_VERSION_RANO_2_0
    )


def test_dispatch_does_not_treat_a_null_rano_2_version_as_rano_2010() -> None:
    assessments = assess_series_for_version(
        None,
        [point(0, 1000.0), point(40, 400.0)],
        legacy_null_is_rano_2010=False,
    )
    assert assessments[1].category == "not_evaluable"
    assert "not recategorised" in reasons(assessments[1])


# ── Baseline and nadir (Wen 2023, Definition of Radiologic Response) ─────────

def test_partial_response_is_measured_from_baseline_not_nadir() -> None:
    # 1000 → 400 (nadir, PR) → 450. 450 is still ≥50% below baseline and is not
    # a 25% increase from the nadir.
    assessments = assess_series_rano_2(
        [point(0, 1000.0), point(40, 400.0), point(80, 450.0)]
    )

    assert categories(assessments) == ["not_evaluable", "PR", "PR"]
    assert assessments[2].percent_change_from_baseline == -55.0
    assert assessments[2].percent_change_from_nadir == 12.5
    assert "from baseline, not from the nadir" in reasons(assessments[2])
    assert assessments[2].criteria_version == CRITERIA_VERSION_RANO_2_0


def test_progression_is_measured_from_the_nadir_not_baseline_or_the_previous_scan() -> None:
    # 1000 → 400 → 520 is +30% from the nadir of 400 and still below baseline.
    # 1000 → 300 → 350 → 400 compares the last study with 300, not with 350.
    rebound = assess_series_rano_2(
        [point(0, 1000.0), point(40, 400.0), point(80, 520.0)]
    )
    assert rebound[2].category == "PD"
    assert rebound[2].nadir_spd_mm2 == 400.0
    assert rebound[2].percent_change_from_nadir == 30.0
    assert rebound[2].percent_change_from_baseline == -48.0
    assert "not from baseline" in reasons(rebound[2])

    later = assess_series_rano_2(
        [point(0, 1000.0), point(40, 300.0), point(80, 350.0), point(120, 400.0)]
    )
    assert later[3].nadir_spd_mm2 == 300.0
    assert later[3].nadir_date == BASE + timedelta(days=40)
    assert later[3].category == "PD"


def test_thresholds_are_the_published_50_and_25_percent_cuts() -> None:
    # Wen 2023: PR is ≥50% decrease from baseline; PD is ≥25% increase from nadir.
    just_under_pr = assess_series_rano_2([point(0, 1000.0), point(40, 510.0)])
    exact_pr = assess_series_rano_2([point(0, 1000.0), point(40, 500.0)])
    just_under_pd = assess_series_rano_2([point(0, 1000.0), point(40, 1240.0)])
    exact_pd = assess_series_rano_2([point(0, 1000.0), point(40, 1250.0)])

    assert just_under_pr[1].category == "SD"
    assert exact_pr[1].category == "PR"
    assert just_under_pd[1].category == "SD"
    assert just_under_pd[1].percent_change_from_nadir == 24.0
    assert exact_pd[1].category == "PD"


def test_no_measurable_disease_at_baseline_cannot_be_a_response() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 40.0, measurable_disease=False),
            point(40, 10.0, measurable_disease=False),
        ]
    )
    assert "cannot have a partial or complete response" in reasons(assessments[0])
    assert assessments[1].category == "SD"


def test_a_zero_nadir_is_not_a_percentage_increase() -> None:
    assessments = assess_series_rano_2([point(0, 0.0), point(40, 400.0)])
    assert assessments[1].percent_change_from_nadir is None
    assert "not a 25% calculation" in reasons(assessments[1])
    assert assessments[1].category == "PD"


def test_a_missing_measurement_stays_unavailable() -> None:
    assessments = assess_series_rano_2([point(0, 1000.0), point(40, None)])
    assert assessments[1].category == "not_evaluable"
    assert assessments[1].spd_mm2 is None
    assert "No measurement was entered" in reasons(assessments[1])


def test_a_missing_clinical_setting_does_not_pick_a_baseline() -> None:
    assessments = assess_series_rano_2(
        [point(0, 1000.0, clinical_setting=None), point(40, 400.0, clinical_setting=None)]
    )
    assert all(item.category == "not_evaluable" for item in assessments)
    assert all(item.is_baseline is False for item in assessments)
    assert "do not share one clinical setting" in reasons(assessments[0])


def test_mixed_settings_are_not_compared() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, clinical_setting="pretreatment"),
            point(40, 400.0, clinical_setting="newly_diagnosed_radiotherapy"),
        ]
    )
    assert all(item.category == "not_evaluable" for item in assessments)
    assert "not compared" in reasons(assessments[1])


# ── Newly diagnosed post-radiotherapy baseline (Wen 2023, Baseline MRI) ─────

def test_pre_radiotherapy_scans_are_not_the_baseline_or_the_nadir() -> None:
    """The postsurgical scan is not the response baseline when radiotherapy was given."""
    rt_end = BASE + timedelta(days=10)
    post = rt_end + timedelta(days=28)
    follow = post + timedelta(days=90)
    assessments = assess_series_rano_2(
        [
            point(
                0,
                500.0,
                clinical_setting="newly_diagnosed_radiotherapy",
            ),
            TimepointInput(
                case_id="post",
                study_date=post,
                spd_mm2=1000.0,
                clinical_setting="newly_diagnosed_radiotherapy",
            ),
            TimepointInput(
                case_id="follow",
                study_date=follow,
                spd_mm2=1200.0,
                clinical_setting="newly_diagnosed_radiotherapy",
            ),
        ],
        radiotherapy_end_dates=[rt_end],
    )

    pre = assessments[0]
    assert pre.pre_baseline is True
    assert pre.is_baseline is False
    assert pre.category == "not_evaluable"
    assert "not the baseline, and it is not a nadir" in reasons(pre)

    baseline = assessments[1]
    assert baseline.is_baseline is True
    assert baseline.case_id == "post"
    assert "inside the 21–35 day window" in reasons(baseline)

    # 1200 vs the post-RT nadir of 1000 is +20%, not progression. Using the
    # pre-RT 500 mm² as the nadir would have called this progression.
    follow_up = assessments[2]
    assert follow_up.nadir_spd_mm2 == 1000.0
    assert follow_up.baseline_spd_mm2 == 1000.0
    assert follow_up.percent_change_from_nadir == 20.0
    assert follow_up.category == "SD"


def test_partial_response_uses_the_post_radiotherapy_baseline() -> None:
    # Pre-RT 2000, post-RT baseline 1000, later 600. Against the post-RT
    # baseline that is a 40% decrease (stable). Against the pre-RT scan it
    # would be a 70% decrease (partial response). RANO 2.0 uses the post-RT scan.
    rt_end = BASE + timedelta(days=10)
    assessments = assess_series_rano_2(
        [
            point(0, 2000.0, clinical_setting="newly_diagnosed_radiotherapy"),
            point(38, 1000.0, clinical_setting="newly_diagnosed_radiotherapy"),
            point(140, 600.0, clinical_setting="newly_diagnosed_radiotherapy"),
        ],
        radiotherapy_end_dates=[rt_end],
    )
    assert assessments[0].pre_baseline is True
    assert assessments[1].is_baseline is True
    assert "inside the 21–35 day window" in reasons(assessments[1])
    assert assessments[2].baseline_spd_mm2 == 1000.0
    assert assessments[2].percent_change_from_baseline == -40.0
    assert assessments[2].category == "SD"


def test_a_missing_radiotherapy_date_does_not_invent_a_baseline() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, clinical_setting="newly_diagnosed_radiotherapy"),
            point(40, 400.0, clinical_setting="newly_diagnosed_radiotherapy"),
        ]
    )
    assert all(item.is_baseline is False for item in assessments)
    assert all(item.category == "not_evaluable" for item in assessments)
    assert "not treated as radiotherapy not having occurred" in reasons(assessments[0])
    assert "earliest scan was not used" in reasons(assessments[0])


def test_no_scan_on_or_after_radiotherapy_leaves_the_baseline_unavailable() -> None:
    assessments = assess_series_rano_2(
        [point(0, 1000.0, clinical_setting="newly_diagnosed_radiotherapy")],
        radiotherapy_end_dates=[BASE + timedelta(days=30)],
    )
    assert assessments[0].pre_baseline is True
    assert "post-radiotherapy baseline is unavailable" in reasons(assessments[0])


def test_a_post_radiotherapy_scan_outside_21_to_35_days_is_used_and_labelled() -> None:
    assessments = assess_series_rano_2(
        [point(10, 1000.0, clinical_setting="newly_diagnosed_radiotherapy")],
        radiotherapy_end_dates=[BASE],
    )
    assert assessments[0].is_baseline is True
    assert "outside that window" in reasons(assessments[0])
    assert "10 days" in reasons(assessments[0])


def test_reirradiation_does_not_move_the_original_baseline() -> None:
    first = BASE
    second = BASE + timedelta(days=200)
    assessments = assess_series_rano_2(
        [
            point(28, 1000.0, clinical_setting="newly_diagnosed_radiotherapy"),
            point(220, 800.0, clinical_setting="newly_diagnosed_radiotherapy"),
        ],
        radiotherapy_end_dates=[first, second],
    )
    assert assessments[0].is_baseline is True
    assert assessments[1].baseline_spd_mm2 == 1000.0
    assert assessments[1].is_baseline is False


# ── Non-enhancing disease (Wen 2023, Evaluation of Nonenhancing Progression) ─

def test_non_enhancing_progression_is_not_applied_unless_antiangiogenic() -> None:
    assessments = assess_series_rano_2(
        [point(0, 1000.0), point(40, 1000.0, non_enhancing_progression=True)]
    )
    assert assessments[1].category == "SD"
    assert assessments[1].non_enhancing_evaluated is False
    assert "flag was not applied" in reasons(assessments[1])
    assert T2_FLAIR_CAVEAT in reasons(assessments[1])
    assert "union of labels {1, 2}" in reasons(assessments[1])


def test_antiangiogenic_non_enhancing_progression_is_the_reader_judgement() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, antiangiogenic_assessment=True),
            point(
                40,
                1000.0,
                antiangiogenic_assessment=True,
                non_enhancing_progression=True,
            ),
        ]
    )
    assert assessments[1].category == "PD"
    assert assessments[1].non_enhancing_evaluated is True
    assert "reader's judgement" in reasons(assessments[1])
    assert "not the stored NE measurement" in reasons(assessments[1])


# ── Corticosteroids ──────────────────────────────────────────────────────────

def test_a_measured_increase_on_a_lower_steroid_dose_is_stable_disease() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=8.0),
            point(40, 1400.0, steroid_dose_mg=2.0),
        ]
    )
    assert assessments[1].category == "SD"
    assert assessments[1].provisional_category is None
    assert "lower than the dose at the nadir" in reasons(assessments[1])


def test_a_measured_increase_without_a_steroid_dose_is_not_called_progression() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=None),
            point(40, 1400.0, steroid_dose_mg=None),
        ]
    )
    assert assessments[1].category == "not_evaluable"
    assert assessments[1].provisional_category == "PD"
    assert "unavailable" in reasons(assessments[1])
    assert assessments[1].imaging_confirmation_pending is False


def test_a_new_lesion_on_a_lower_steroid_dose_is_still_progression() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=8.0),
            point(40, 1000.0, steroid_dose_mg=2.0, new_lesion=True),
        ]
    )
    assert assessments[1].category == "PD"


def test_a_partial_response_on_an_increased_steroid_dose_is_stable_disease() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=2.0),
            point(40, 400.0, steroid_dose_mg=8.0),
        ]
    )
    assert assessments[1].category == "SD"
    assert "dose has increased" in reasons(assessments[1])


def test_a_partial_response_without_a_steroid_dose_is_not_called() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=None),
            point(40, 400.0, steroid_dose_mg=None),
        ]
    )
    assert assessments[1].category == "not_evaluable"
    assert assessments[1].provisional_category == "PR"
    assert "unavailable" in reasons(assessments[1])


def test_disappearance_off_steroids_is_a_complete_response() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=4.0),
            point(40, 0.0, steroid_dose_mg=0.0),
        ]
    )
    assert assessments[1].category == "CR"
    assert assessments[1].confirmation_required is True


def test_disappearance_on_a_stable_steroid_dose_is_a_partial_response_not_complete() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=4.0),
            point(40, 0.0, steroid_dose_mg=4.0),
        ]
    )
    assert assessments[1].category == "PR"
    assert "does not meet" in reasons(assessments[1])
    assert "complete response" in reasons(assessments[1])


def test_disappearance_without_a_steroid_dose_does_not_call_complete_response() -> None:
    assessments = assess_series_rano_2(
        [point(0, 1000.0, steroid_dose_mg=4.0), point(40, 0.0, steroid_dose_mg=None)]
    )
    assert assessments[1].category == "not_evaluable"
    assert assessments[1].provisional_category == "CR"
    assert "not called" in reasons(assessments[1])


# ── Confirmation inside 12 weeks (Wen 2023) ──────────────────────────────────

def test_imaging_progression_inside_12_weeks_is_not_asserted() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=4.0),
            point(30, 1400.0, steroid_dose_mg=4.0),
        ],
        radiotherapy_end_dates=[BASE],
    )
    withheld = assessments[1]
    assert withheld.category == "not_evaluable"
    assert withheld.provisional_category == "PD"
    assert withheld.imaging_confirmation_pending is True
    assert withheld.within_post_radiotherapy_window is True
    assert "additional 25%" in reasons(withheld)


def test_confirmation_requires_an_additional_25_percent_not_merely_still_above_nadir() -> None:
    # 1000 → 1250 (+25%, preliminary) → 1400 is only +12% against 1250.
    # Still above the nadir threshold, but Wen requires an additional 25%.
    not_confirmed = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=4.0),
            point(30, 1250.0, steroid_dose_mg=4.0),
            point(70, 1400.0, steroid_dose_mg=4.0),
        ],
        radiotherapy_end_dates=[BASE],
    )
    early = not_confirmed[1]
    assert early.pseudoprogression is True
    assert early.category == "not_evaluable"
    assert early.confirmed is False

    confirmed = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=4.0),
            point(30, 1250.0, steroid_dose_mg=4.0),
            point(70, 1600.0, steroid_dose_mg=4.0),
        ],
        radiotherapy_end_dates=[BASE],
    )
    promoted = confirmed[1]
    assert promoted.category == "PD"
    assert promoted.provisional_category is None
    assert promoted.confirmed is True
    assert "date of progression stays on this scan" in reasons(promoted)


def test_a_scan_sooner_than_four_weeks_does_not_confirm_or_deny() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=4.0),
            point(30, 1400.0, steroid_dose_mg=4.0),
            point(50, 1100.0, steroid_dose_mg=4.0),
        ],
        radiotherapy_end_dates=[BASE],
    )
    assert assessments[1].pseudoprogression is False
    assert assessments[1].confirmed is None
    assert assessments[1].category == "not_evaluable"


def test_progression_outside_12_weeks_does_not_wait_for_confirmation() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=4.0),
            point(120, 1400.0, steroid_dose_mg=4.0),
        ],
        radiotherapy_end_dates=[BASE],
    )
    assert assessments[1].within_post_radiotherapy_window is False
    assert assessments[1].category == "PD"
    assert assessments[1].confirmation_required is False


def test_clinical_deterioration_inside_the_window_is_progression_without_confirmation() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=4.0),
            point(30, 1000.0, steroid_dose_mg=4.0, clinical_status="worse"),
        ],
        radiotherapy_end_dates=[BASE],
    )
    assert assessments[1].category == "PD"
    assert assessments[1].imaging_confirmation_pending is False
    assert "not inferred" in reasons(assessments[1])


def test_a_new_lesion_inside_the_window_is_not_asserted() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=4.0),
            point(30, 1000.0, steroid_dose_mg=4.0, new_lesion=True),
        ],
        radiotherapy_end_dates=[BASE],
    )
    assert assessments[1].category == "not_evaluable"
    assert assessments[1].provisional_category == "PD"
    assert "radiation field" in reasons(assessments[1])


def test_a_new_lesion_outside_the_window_is_progression() -> None:
    assessments = assess_series_rano_2(
        [point(0, 1000.0), point(40, 1000.0, new_lesion=True, steroid_dose_mg=0.0)]
    )
    assert assessments[1].category == "PD"


def test_a_response_is_confirmed_only_when_it_holds_four_weeks_later() -> None:
    held = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=4.0),
            point(40, 400.0, steroid_dose_mg=4.0),
            point(80, 380.0, steroid_dose_mg=4.0),
        ]
    )
    assert held[1].category == "PR"
    assert held[1].confirmed is True

    lost = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=4.0),
            point(40, 400.0, steroid_dose_mg=4.0),
            point(80, 900.0, steroid_dose_mg=4.0),
        ]
    )
    assert lost[1].category == "PR"
    assert lost[1].confirmed is False

    open_ended = assess_series_rano_2(
        [
            point(0, 1000.0, steroid_dose_mg=4.0),
            point(40, 400.0, steroid_dose_mg=4.0),
        ]
    )
    assert open_ended[1].confirmed is None


def test_an_automated_extent_is_not_a_rano_assessment() -> None:
    assessments = assess_series_rano_2(
        [
            point(0, 1000.0, measurement_source="automated_extent", steroid_dose_mg=0),
            point(40, 400.0, measurement_source="automated_extent", steroid_dose_mg=0),
        ]
    )
    assert "not a RANO assessment" in reasons(assessments[1])


def test_pretreatment_selection_uses_the_first_measured_study() -> None:
    assessments = assess_series_rano_2(
        [point(0, 1000.0), point(40, 900.0, steroid_dose_mg=0.0)]
    )
    assert assessments[0].is_baseline is True
    assert "pretreatment baseline" in reasons(assessments[0])
    assert "14-day limit" in reasons(assessments[0])
    assert assessments[1].category == "SD"


def test_an_empty_series_assesses_nothing() -> None:
    assert assess_series_rano_2([]) == []


def test_the_series_is_ordered_by_study_date() -> None:
    assessments = assess_series_rano_2(
        [point(80, 520.0, steroid_dose_mg=4), point(0, 1000.0, steroid_dose_mg=4), point(40, 400.0, steroid_dose_mg=4)]
    )
    assert [item.study_date for item in assessments] == [
        BASE,
        BASE + timedelta(days=40),
        BASE + timedelta(days=80),
    ]
    assert categories(assessments) == ["not_evaluable", "PR", "PD"]
