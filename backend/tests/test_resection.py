"""Extent-of-resection tests.

Two properties carry the weight: the post-operative scan's **timing** decides
whether the number means anything at all, and no gross-total category is ever
assigned, because published thresholds disagree.
"""

from __future__ import annotations

from datetime import date, timedelta

from app.services.resection import StudyVolumes, assess_all, assess_resection

SURGERY = date(2026, 3, 10)


def study(day_offset: int, et: float | None = 10.0, tc: float | None = 20.0,
          wt: float | None = 50.0) -> StudyVolumes:
    return StudyVolumes(
        case_id=f"case{day_offset:+d}",
        study_date=SURGERY + timedelta(days=day_offset),
        enhancing_cm3=et,
        tumor_core_cm3=tc,
        whole_tumor_cm3=wt,
    )


def assess(studies: list[StudyVolumes], label: str | None = "Resection"):
    return assess_resection(
        surgery_event_id="event-1",
        surgery_date=SURGERY,
        surgery_label=label,
        studies=studies,
    )


def region(result, key: str):
    return next(r for r in result.regions if r.key == key)


# ── Picking the two studies ──────────────────────────────────────────────────

def test_the_nearest_studies_either_side_are_chosen() -> None:
    result = assess([study(-30), study(-2), study(+1), study(+40)])

    assert result.pre_op_case_id == "case-2"
    assert result.post_op_case_id == "case+1"
    assert result.days_before_surgery == 2
    assert result.days_after_surgery == 1


def test_a_study_on_the_day_of_surgery_counts_as_post_operative() -> None:
    result = assess([study(-5), study(0)])

    # An operative-day scan shows the resection cavity; it is the one worth
    # comparing against.
    assert result.post_op_case_id == "case+0"
    assert result.days_after_surgery == 0
    assert result.timing == "within_window"


def test_no_pre_operative_study_means_no_measurement() -> None:
    result = assess([study(+1)])

    assert result.regions == []
    assert "no dated study before the surgery" in " ".join(result.reasons)


def test_no_post_operative_study_means_no_measurement() -> None:
    result = assess([study(-1)])

    assert result.regions == []
    assert "no dated study after it" in " ".join(result.reasons)


# ── The 72-hour window ───────────────────────────────────────────────────────

def test_a_scan_within_two_days_is_unambiguously_inside_the_window() -> None:
    for offset in (0, 1, 2):
        result = assess([study(-1), study(offset)])
        # Day 2 is at most 71:59 whatever time of day either happened.
        assert result.timing == "within_window", offset
    assert "inside the 72-hour window" in " ".join(assess([study(-1), study(2)]).reasons)


def test_a_scan_on_day_three_is_borderline_because_only_dates_are_stored() -> None:
    result = assess([study(-1), study(3)])

    # Day 3 spans 48 to 96 hours; rounding it either way would be a guess.
    assert result.timing == "borderline"
    joined = " ".join(result.reasons)
    assert "between 48 and 96" in joined
    assert "cannot be settled from the dates alone" in joined


def test_a_later_scan_is_outside_the_window_and_says_why() -> None:
    result = assess([study(-1), study(14)])

    assert result.timing == "outside_window"
    joined = " ".join(result.reasons)
    assert "beyond the 72-hour window" in joined
    # The mechanism, not just the verdict.
    assert "reactive enhancement" in joined


def test_volumes_are_still_reported_outside_the_window() -> None:
    result = assess([study(-1, et=10.0), study(30, et=4.0)])

    # The caveat is about interpretation; the arithmetic is unchanged.
    assert region(result, "ET").percent_removed == 60.0


# ── The arithmetic ───────────────────────────────────────────────────────────

def test_the_percentage_and_the_residual_are_both_reported() -> None:
    result = assess([study(-1, et=20.0), study(1, et=3.0)])

    enhancing = region(result, "ET")
    assert enhancing.pre_op_cm3 == 20.0
    assert enhancing.residual_cm3 == 3.0
    assert enhancing.removed_cm3 == 17.0
    assert enhancing.percent_removed == 85.0


def test_enhancing_tumour_is_reported_first() -> None:
    result = assess([study(-1), study(1)])

    # Extent of resection is conventionally measured on enhancing tumour.
    assert [r.key for r in result.regions] == ["ET", "TC", "WT"]


def test_a_complete_resection_reports_a_zero_residual() -> None:
    result = assess([study(-1, et=12.0), study(1, et=0.0)])

    enhancing = region(result, "ET")
    assert enhancing.residual_cm3 == 0.0
    assert enhancing.percent_removed == 100.0


def test_tumour_growth_across_the_surgery_gives_a_negative_percentage() -> None:
    result = assess([study(-1, et=10.0), study(1, et=12.0)])

    # Not clamped: a larger post-operative volume is a real finding, whether it
    # is residual disease, haemorrhage or segmentation error.
    assert region(result, "ET").percent_removed == -20.0
    assert region(result, "ET").removed_cm3 == -2.0


def test_nothing_to_resect_yields_no_percentage() -> None:
    result = assess([study(-1, et=0.0), study(1, et=0.0)])

    # A percentage of nothing is undefined, not 100 %.
    assert region(result, "ET").percent_removed is None
    assert region(result, "ET").residual_cm3 == 0.0


def test_a_region_missing_from_either_study_is_omitted() -> None:
    result = assess([study(-1, et=None), study(1, et=5.0)])

    assert {r.key for r in result.regions} == {"TC", "WT"}


def test_no_regions_at_all_says_so() -> None:
    result = assess([study(-1, et=None, tc=None, wt=None), study(1, et=None, tc=None, wt=None)])

    assert result.regions == []
    assert "nothing can be compared" in " ".join(result.reasons)


# ── What it refuses to say ───────────────────────────────────────────────────

def test_no_gross_total_category_is_ever_assigned() -> None:
    # Even a 99.9 % resection gets no category, because thresholds disagree.
    result = assess([study(-1, et=100.0), study(1, et=0.1)])

    joined = " ".join(result.reasons)
    assert "No gross-total / subtotal category is assigned" in joined
    assert "thresholds" in joined and "disagree" in joined
    assert not any(word in joined for word in ("is a gross total", "is a subtotal"))


def test_the_automated_and_uncoregistered_caveat_is_always_present() -> None:
    result = assess([study(-1), study(1)])

    joined = " ".join(result.reasons)
    assert "not co-registered" in joined
    # The specific way this measurement goes wrong.
    assert "Blood products" in joined
    assert "inflates the residual volume" in joined


# ── Several surgeries ────────────────────────────────────────────────────────

def test_each_surgery_is_assessed_separately_earliest_first() -> None:
    second = SURGERY + timedelta(days=200)
    studies = [
        study(-1, et=20.0),
        study(1, et=5.0),
        StudyVolumes(
            case_id="case-re-pre",
            study_date=second - timedelta(days=2),
            enhancing_cm3=50.0,
            tumor_core_cm3=60.0,
            whole_tumor_cm3=90.0,
        ),
        StudyVolumes(
            case_id="case-re-post",
            study_date=second + timedelta(days=1),
            enhancing_cm3=8.0,
            tumor_core_cm3=12.0,
            whole_tumor_cm3=40.0,
        ),
    ]

    results = assess_all(
        [("event-2", second, "Re-resection"), ("event-1", SURGERY, "Resection")],
        studies,
    )

    assert [r.surgery_label for r in results] == ["Resection", "Re-resection"]
    assert results[0].post_op_case_id == "case+1"
    assert results[1].pre_op_case_id == "case-re-pre"
    assert region(results[1], "ET").percent_removed == 84.0


def test_a_surgery_with_nothing_either_side_still_appears() -> None:
    results = assess_all([("event-1", SURGERY, None)], [])

    # The surgery is part of the record even when it cannot be measured.
    assert len(results) == 1
    assert results[0].regions == []
