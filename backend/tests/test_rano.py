"""RANO calculator tests.

This module computes a clinical response category, so the tests are written
against the published rules rather than against the implementation:

* progression is measured from the **nadir**, a partial response from
  **baseline** — using one for both is the error the calculator exists to remove;
* inside 12 weeks of radiotherapy an imaging-only progression is **withheld**,
  and a later stable scan makes the earlier one pseudoprogression;
* corticosteroid dose gates both the progression and the response criterion.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.services.rano import (
    CRITERIA_VERSION,
    TimepointInput,
    assess_series,
)

BASE = date(2026, 1, 1)


def point(
    day: int,
    spd: float | None = None,
    **overrides,
) -> TimepointInput:
    return TimepointInput(
        case_id=f"case-{day}",
        study_date=BASE + timedelta(days=day),
        spd_mm2=spd,
        **overrides,
    )


def categories(assessments) -> list[str]:
    return [a.category for a in assessments]


# ── Baseline ─────────────────────────────────────────────────────────────────

def test_the_first_study_is_a_baseline_and_not_a_response() -> None:
    [baseline] = assess_series([point(0, 1000.0)])

    assert baseline.is_baseline is True
    assert baseline.category == "not_evaluable"
    assert "Baseline for this series" in " ".join(baseline.reasons)
    assert baseline.criteria_version == CRITERIA_VERSION


def test_a_baseline_without_a_measurement_cannot_anchor_the_series() -> None:
    assessments = assess_series([point(0), point(30, 800.0)])

    assert "cannot serve as the baseline" in " ".join(assessments[0].reasons)
    # The second study becomes the baseline instead.
    assert assessments[1].is_baseline is True


def test_no_measurable_disease_at_baseline_rules_out_partial_response() -> None:
    assessments = assess_series(
        [
            point(0, 40.0, measurable_disease=False),
            point(30, 10.0, measurable_disease=False),
        ]
    )

    assert "Partial response cannot be assessed" in " ".join(assessments[0].reasons)
    # A 75% decrease would be a PR with measurable disease; here it is not.
    assert assessments[1].category == "SD"


# ── Progression is measured from the nadir ───────────────────────────────────

def test_progression_is_measured_from_the_nadir_not_from_baseline() -> None:
    # 1000 → 400 (response) → 520. That is 30% above the nadir of 400, which is
    # progression, while still 48% BELOW baseline.
    assessments = assess_series([point(0, 1000.0), point(30, 400.0), point(60, 520.0)])

    assert categories(assessments) == ["not_evaluable", "PR", "PD"]
    final = assessments[2]
    assert final.nadir_spd_mm2 == 400.0
    assert final.percent_change_from_nadir == 30.0
    assert final.percent_change_from_baseline == -48.0
    assert "measured from the nadir, not from baseline" in " ".join(final.reasons)


def test_an_increase_just_under_the_threshold_is_stable_disease() -> None:
    assessments = assess_series([point(0, 1000.0), point(30, 1240.0)])

    # 24% is not 25%.
    assert assessments[1].category == "SD"
    assert assessments[1].percent_change_from_nadir == 24.0


def test_an_increase_exactly_at_the_threshold_is_progression() -> None:
    assessments = assess_series([point(0, 1000.0), point(30, 1250.0)])

    assert assessments[1].category == "PD"


def test_the_nadir_is_the_smallest_prior_measurement_not_the_previous_one() -> None:
    # 1000 → 300 (nadir) → 350 → 400. The last study is compared against 300,
    # not against the 350 immediately before it.
    assessments = assess_series(
        [point(0, 1000.0), point(30, 300.0), point(60, 350.0), point(90, 400.0)]
    )

    assert assessments[3].nadir_spd_mm2 == 300.0
    assert assessments[3].percent_change_from_nadir == pytest.approx(33.33, abs=0.01)
    assert assessments[3].category == "PD"


# ── Partial and complete response ────────────────────────────────────────────

def test_a_fifty_percent_decrease_from_baseline_is_a_partial_response() -> None:
    assessments = assess_series([point(0, 1000.0), point(30, 500.0)])

    assert assessments[1].category == "PR"
    assert assessments[1].percent_change_from_baseline == -50.0
    assert "measured from baseline, not" in " ".join(assessments[1].reasons)


def test_a_decrease_short_of_the_threshold_is_stable_disease() -> None:
    assessments = assess_series([point(0, 1000.0), point(30, 510.0)])

    assert assessments[1].category == "SD"


def test_the_disappearance_of_all_enhancement_off_steroids_is_a_complete_response() -> None:
    assessments = assess_series(
        [point(0, 1000.0, steroid_dose_mg=4.0), point(30, 0.0, steroid_dose_mg=0.0)]
    )

    assert assessments[1].category == "CR"
    assert assessments[1].confirmation_required is True


def test_no_enhancement_but_still_on_steroids_is_not_a_complete_response() -> None:
    assessments = assess_series(
        [point(0, 1000.0, steroid_dose_mg=4.0), point(30, 0.0, steroid_dose_mg=2.0)]
    )

    # RANO requires the patient to be off corticosteroids for a CR.
    assert assessments[1].category == "SD"
    assert "off corticosteroids" in " ".join(assessments[1].reasons)


def test_a_complete_response_with_no_recorded_steroid_dose_says_it_is_unverified() -> None:
    assessments = assess_series([point(0, 1000.0), point(30, 0.0)])

    assert assessments[1].category == "CR"
    assert "unverified" in " ".join(assessments[1].reasons)


# ── Corticosteroid gating ────────────────────────────────────────────────────

def test_a_measured_increase_on_reduced_steroids_is_not_called_progression() -> None:
    assessments = assess_series(
        [point(0, 1000.0, steroid_dose_mg=8.0), point(30, 1400.0, steroid_dose_mg=2.0)]
    )

    # RANO requires the increase to occur on a stable or increasing dose.
    assert assessments[1].category == "not_evaluable"
    assert assessments[1].provisional_category == "PD"
    assert assessments[1].confirmation_required is True
    assert "dose was reduced" in " ".join(assessments[1].reasons)


def test_a_measured_response_on_increased_steroids_is_not_called_a_response() -> None:
    assessments = assess_series(
        [point(0, 1000.0, steroid_dose_mg=2.0), point(30, 400.0, steroid_dose_mg=8.0)]
    )

    assert assessments[1].category == "SD"
    assert "dose has increased" in " ".join(assessments[1].reasons)


def test_a_new_lesion_on_reduced_steroids_is_still_progression() -> None:
    assessments = assess_series(
        [
            point(0, 1000.0, steroid_dose_mg=8.0),
            point(30, 1000.0, steroid_dose_mg=2.0, new_lesion=True),
        ]
    )

    # The steroid gate applies to the measurement criterion, not to a new lesion.
    assert assessments[1].category == "PD"


# ── Non-measurement progression ──────────────────────────────────────────────

def test_a_new_lesion_is_progression_with_the_radiation_field_caveat() -> None:
    assessments = assess_series([point(0, 1000.0), point(30, 900.0, new_lesion=True)])

    assert assessments[1].category == "PD"
    assert "outside the radiation field" in " ".join(assessments[1].reasons)


def test_non_enhancing_progression_is_progression() -> None:
    assessments = assess_series(
        [point(0, 1000.0), point(30, 900.0, non_enhancing_progression=True)]
    )

    assert assessments[1].category == "PD"
    assert "non-enhancing" in " ".join(assessments[1].reasons)


def test_clinical_deterioration_is_progression_and_says_whose_judgement_it_is() -> None:
    assessments = assess_series(
        [point(0, 1000.0), point(30, 900.0, clinical_status="worse")]
    )

    assert assessments[1].category == "PD"
    assert "reader's judgement" in " ".join(assessments[1].reasons)


def test_a_study_with_no_measurement_and_no_other_finding_is_not_evaluable() -> None:
    assessments = assess_series([point(0, 1000.0), point(30)])

    assert assessments[1].category == "not_evaluable"
    assert "No measurement was entered" in " ".join(assessments[1].reasons)


# ── The post-radiotherapy window ─────────────────────────────────────────────

def test_an_imaging_only_progression_inside_the_window_is_withheld() -> None:
    assessments = assess_series(
        [point(0, 1000.0), point(30, 1400.0)],
        radiotherapy_end_dates=[BASE],
    )

    withheld = assessments[1]
    # Pseudoprogression is common here, so RANO does not allow calling PD.
    assert withheld.category == "not_evaluable"
    assert withheld.provisional_category == "PD"
    assert withheld.within_post_radiotherapy_window is True
    assert "pseudoprogression is common" in " ".join(withheld.reasons)


def test_progression_outside_the_window_is_asserted_normally() -> None:
    assessments = assess_series(
        [point(0, 1000.0), point(120, 1400.0)],
        radiotherapy_end_dates=[BASE],
    )

    # 120 days is past the 84-day window.
    assert assessments[1].within_post_radiotherapy_window is False
    assert assessments[1].category == "PD"


def test_clinical_deterioration_inside_the_window_is_still_progression() -> None:
    assessments = assess_series(
        [point(0, 1000.0), point(30, 1400.0, clinical_status="worse")],
        radiotherapy_end_dates=[BASE],
    )

    # The window caveat is about imaging; clinical decline is not imaging.
    assert assessments[1].category == "PD"


def test_a_later_stable_scan_makes_an_early_increase_pseudoprogression() -> None:
    assessments = assess_series(
        [point(0, 1000.0), point(30, 1400.0), point(70, 1050.0)],
        radiotherapy_end_dates=[BASE],
    )

    early = assessments[1]
    assert early.pseudoprogression is True
    assert early.confirmed is False
    assert early.category == "not_evaluable"
    assert "retrospectively pseudoprogression" in " ".join(early.reasons)


def test_a_later_progressing_scan_confirms_progression_inside_the_window() -> None:
    assessments = assess_series(
        [point(0, 1000.0), point(30, 1400.0), point(70, 1800.0)],
        radiotherapy_end_dates=[BASE],
    )

    early = assessments[1]
    assert early.pseudoprogression is False
    assert early.confirmed is True
    # Confirmation promotes the withheld category to an asserted one.
    assert early.category == "PD"
    assert early.provisional_category is None


def test_a_confirmatory_scan_must_be_at_least_four_weeks_later() -> None:
    assessments = assess_series(
        [point(0, 1000.0), point(30, 1400.0), point(50, 1050.0)],
        radiotherapy_end_dates=[BASE],
    )

    # 20 days is not 4 weeks, so nothing is settled by it.
    assert assessments[1].pseudoprogression is False
    assert assessments[1].confirmed is None


def test_the_window_does_not_apply_before_radiotherapy_ends() -> None:
    assessments = assess_series(
        [point(0, 1000.0), point(30, 1400.0)],
        radiotherapy_end_dates=[BASE + timedelta(days=60)],
    )

    # The studies precede the end of radiotherapy.
    assert assessments[1].within_post_radiotherapy_window is False
    assert assessments[1].category == "PD"


# ── Sustained responses ──────────────────────────────────────────────────────

def test_a_response_sustained_four_weeks_later_is_confirmed() -> None:
    assessments = assess_series([point(0, 1000.0), point(30, 400.0), point(60, 380.0)])

    assert assessments[1].category == "PR"
    assert assessments[1].confirmed is True
    assert "Confirmed by the study on 2026-03-02" in " ".join(assessments[1].reasons)


def test_a_response_that_does_not_hold_is_marked_unsustained() -> None:
    assessments = assess_series([point(0, 1000.0), point(30, 400.0), point(60, 900.0)])

    assert assessments[1].category == "PR"
    assert assessments[1].confirmed is False
    assert "Not sustained" in " ".join(assessments[1].reasons)


def test_the_latest_response_is_unconfirmed_rather_than_denied() -> None:
    assessments = assess_series([point(0, 1000.0), point(30, 400.0)])

    assert assessments[1].category == "PR"
    assert assessments[1].confirmation_required is True
    # Nothing later exists yet, so confirmation is open, not failed.
    assert assessments[1].confirmed is None


# ── Provenance of the measurement ────────────────────────────────────────────

def test_an_automated_measurement_disclaims_being_a_rano_assessment() -> None:
    assessments = assess_series(
        [
            point(0, 1000.0, measurement_source="automated_extent"),
            point(30, 400.0, measurement_source="automated_extent"),
        ]
    )

    reasons = " ".join(assessments[1].reasons)
    assert "not a reader-drawn RANO measurement" in reasons
    assert "not a RANO assessment" in reasons
    assert assessments[1].measurement_source == "automated_extent"


def test_a_reader_entered_measurement_carries_no_such_disclaimer() -> None:
    assessments = assess_series([point(0, 1000.0), point(30, 400.0)])

    assert "not a RANO assessment" not in " ".join(assessments[1].reasons)


# ── Ordering and arithmetic ──────────────────────────────────────────────────

def test_the_series_is_assessed_in_study_date_order_whatever_the_input_order() -> None:
    out_of_order = [point(60, 520.0), point(0, 1000.0), point(30, 400.0)]

    assessments = assess_series(out_of_order)

    assert [a.study_date for a in assessments] == [
        BASE,
        BASE + timedelta(days=30),
        BASE + timedelta(days=60),
    ]
    assert categories(assessments) == ["not_evaluable", "PR", "PD"]


def test_a_zero_baseline_yields_no_percentage() -> None:
    assessments = assess_series([point(0, 0.0), point(30, 100.0)])

    # A percentage of nothing is undefined, not infinite.
    assert assessments[1].percent_change_from_baseline is None
    assert assessments[1].percent_change_from_nadir is None


def test_enhancement_reappearing_from_zero_is_not_a_percentage_increase() -> None:
    assessments = assess_series([point(0, 0.0), point(30, 400.0)])

    # 400 mm² where there was none is the appearance of disease. RANO assesses
    # that as a new lesion, not as a 25% increase against zero.
    reasons = " ".join(assessments[1].reasons)
    assert "reappeared where there was none" in reasons
    assert "as a new lesion rather than as a percentage" in reasons
    assert "25% increase" not in reasons


def test_reappearing_enhancement_still_needs_the_field_qualification() -> None:
    assessments = assess_series([point(0, 0.0), point(30, 400.0)])

    # It is reported as progression, but with the same qualification a new
    # lesion carries.
    assert assessments[1].category == "PD"
    assert "radiation field" in " ".join(assessments[1].reasons)


def test_days_since_baseline_is_reported() -> None:
    assessments = assess_series([point(0, 1000.0), point(45, 900.0)])

    assert assessments[1].days_since_baseline == 45


def test_an_empty_series_assesses_nothing() -> None:
    assert assess_series([]) == []


# ── Multiple radiotherapy courses (re-irradiation) ───────────────────────────

def test_a_study_is_judged_against_the_course_that_ended_before_it() -> None:
    # Courses ending on day 0 and day 200. The day-30 study belongs to the first
    # window; the day-210 study to the second.
    first_course = BASE
    second_course = BASE + timedelta(days=200)

    assessments = assess_series(
        [point(0, 1000.0), point(30, 1400.0), point(210, 2000.0)],
        radiotherapy_end_dates=[first_course, second_course],
    )

    assert assessments[1].post_radiotherapy_window_from == first_course
    assert assessments[2].post_radiotherapy_window_from == second_course

    # The day-30 increase was withheld, then confirmed by the next scan — which
    # progressed further — so it is promoted to an asserted progression. The
    # confirming date is in the reason, because 180 days is a long interval for a
    # reader to accept as confirmation.
    assert assessments[1].category == "PD"
    assert assessments[1].confirmed is True
    assert second_course.isoformat() not in " ".join(assessments[1].reasons)
    assert "2026-07-30" in " ".join(assessments[1].reasons)

    # The last study has nothing after it, so its category stays withheld.
    assert assessments[2].category == "not_evaluable"
    assert assessments[2].provisional_category == "PD"


def test_two_withheld_progressions_stay_withheld_without_a_later_scan() -> None:
    assessments = assess_series(
        [point(0, 1000.0), point(30, 1400.0)],
        radiotherapy_end_dates=[BASE],
    )

    assert assessments[1].category == "not_evaluable"
    assert assessments[1].provisional_category == "PD"
    assert assessments[1].confirmed is None


def test_a_course_in_the_future_does_not_open_a_window_over_earlier_studies() -> None:
    # The only course ends well after both studies.
    assessments = assess_series(
        [point(0, 1000.0), point(30, 1400.0)],
        radiotherapy_end_dates=[BASE + timedelta(days=300)],
    )

    assert assessments[1].within_post_radiotherapy_window is False
    assert assessments[1].post_radiotherapy_window_from is None
    # Outside any window, progression is asserted normally.
    assert assessments[1].category == "PD"


def test_a_study_between_courses_falls_outside_both_windows() -> None:
    assessments = assess_series(
        [point(0, 1000.0), point(150, 1400.0)],
        radiotherapy_end_dates=[BASE, BASE + timedelta(days=300)],
    )

    # Day 150 is 150 days after the first course and before the second.
    assert assessments[1].within_post_radiotherapy_window is False
    assert assessments[1].category == "PD"


def test_the_most_recent_applicable_course_wins() -> None:
    # Two courses both within 12 weeks of the study; the later one applies.
    early = BASE
    late = BASE + timedelta(days=40)

    assessments = assess_series(
        [point(0, 1000.0), point(60, 1400.0)],
        radiotherapy_end_dates=[early, late],
    )

    assert assessments[1].post_radiotherapy_window_from == late


def test_the_window_reason_names_the_course_it_was_judged_against() -> None:
    assessments = assess_series(
        [point(0, 1000.0), point(30, 1400.0)],
        radiotherapy_end_dates=[BASE],
    )

    assert f"end of radiotherapy on {BASE.isoformat()}" in " ".join(assessments[1].reasons)


def test_no_courses_means_no_window() -> None:
    assessments = assess_series([point(0, 1000.0), point(30, 1400.0)])

    assert assessments[1].within_post_radiotherapy_window is False
    assert assessments[1].category == "PD"
