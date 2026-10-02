"""RANO response assessment, as a calculator over entered criteria.

This produces no measurement and no prediction. It applies the published
threshold logic to values a reader enters, which is where the real difficulty
lives: the comparison baselines differ between categories, the post-radiotherapy
window changes what progression may be called, and corticosteroid dose gates the
imaging criterion. Those are the parts that are got wrong by hand.

Criteria implemented: **RANO 2010 for high-grade glioma** (Wen et al.), whose
measurement is the sum of the products of perpendicular diameters (SPD) of
measurable enhancing lesions.

* Progression  — SPD ≥ 25 % above the **nadir** (smallest prior measurement,
  baseline or best response), a new lesion, unequivocal non-enhancing
  progression, or clear clinical deterioration.
* Partial response — SPD ≥ 50 % below **baseline**, sustained ≥ 4 weeks, on a
  corticosteroid dose that is the same or lower, without clinical decline.
* Complete response — all enhancing disease gone, sustained ≥ 4 weeks, off
  corticosteroids.
* Stable disease — none of the above.

Two comparison points, not one: progression is measured from the nadir and
partial response from baseline. Using either for both is the common error this
module exists to remove.

Within **12 weeks** of the end of radiotherapy, an imaging-based progression
cannot be asserted: RANO requires two sequential scans ≥ 4 weeks apart, or a new
lesion clearly outside the radiation field, or pathological confirmation. This
module does not know the radiation field, so inside that window it withholds the
category and reports a `provisional_category` instead — the same shape the rest
of this application uses when a headline is not supported. If a later scan shows
stable disease or a response, the earlier one is marked retrospectively as
pseudoprogression.

RANO 2.0 (2023) revises several of these rules, including the baseline for newly
diagnosed glioblastoma and the handling of non-enhancing tumour. It is not
implemented here, and `criteria_version` says which rule set produced a result.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

CRITERIA_VERSION = "RANO 2010 (high-grade glioma)"

# Thresholds, named rather than inlined so a reader can check them against the
# publication without reading the branching.
PROGRESSION_INCREASE_FROM_NADIR = 1.25
PARTIAL_RESPONSE_DECREASE_FROM_BASELINE = 0.50
# A response or a progression must hold for at least four weeks.
SUSTAINED_DAYS = 28
# Pseudoprogression is most likely within twelve weeks of chemoradiotherapy.
POST_RADIOTHERAPY_WINDOW_DAYS = 84
# RANO measurable disease: both perpendicular diameters at least 10 mm.
MEASURABLE_MIN_DIAMETER_MM = 10.0

ClinicalStatus = str  # "improved" | "stable" | "worse"
Category = str  # "CR" | "PR" | "SD" | "PD" | "not_evaluable"


@dataclass(frozen=True)
class TimepointInput:
    """What a reader entered for one study, plus how it was measured."""

    case_id: str
    study_date: date
    # Sum of products of perpendicular diameters, mm². None when not measured.
    spd_mm2: float | None = None
    # Whether any enhancing lesion meets the ≥10 mm bidimensional threshold.
    measurable_disease: bool = True
    new_lesion: bool = False
    non_enhancing_progression: bool = False
    # Dexamethasone-equivalent daily dose. None when not recorded.
    steroid_dose_mg: float | None = None
    clinical_status: ClinicalStatus = "stable"
    # "reader_entered" or "automated_extent". An automated extent is not a RANO
    # measurement, and an assessment that used one says so.
    measurement_source: str = "reader_entered"
    timepoint_label: str | None = None


@dataclass
class TimepointAssessment:
    """What the criteria support saying about one study."""

    case_id: str
    study_date: date
    timepoint_label: str | None
    category: Category
    # Set only when `category` is "not_evaluable" because confirmation is
    # outstanding: what the imaging suggests, pending that confirmation.
    provisional_category: Category | None = None
    confirmation_required: bool = False
    # True/False once a later study settles it; None while unresolved.
    confirmed: bool | None = None
    pseudoprogression: bool = False
    is_baseline: bool = False
    spd_mm2: float | None = None
    baseline_spd_mm2: float | None = None
    nadir_spd_mm2: float | None = None
    nadir_date: date | None = None
    percent_change_from_baseline: float | None = None
    percent_change_from_nadir: float | None = None
    days_since_baseline: int | None = None
    within_post_radiotherapy_window: bool = False
    # Which radiotherapy course opened the window this study falls in, so the
    # reader can see which course a withheld category was judged against.
    post_radiotherapy_window_from: date | None = None
    measurement_source: str = "reader_entered"
    reasons: list[str] = field(default_factory=list)
    criteria_version: str = CRITERIA_VERSION


def _percent(current: float, reference: float) -> float | None:
    """Change as a percentage, or None when the reference is zero.

    A percentage of nothing is undefined, not infinite.
    """
    if reference <= 0:
        return None
    return round((current - reference) / reference * 100.0, 2)


def assess_series(
    timepoints: list[TimepointInput],
    *,
    radiotherapy_end_dates: Sequence[date] = (),
) -> list[TimepointAssessment]:
    """Assess every timepoint in a series, in study-date order.

    `timepoints` must already be the dated studies; an undated study has no
    verifiable place in a series and is excluded by the caller for the same
    reason the volume timeline excludes it.

    `radiotherapy_end_dates` may hold several courses. Each study is judged
    against the most recent course that ended **on or before** it: a study taken
    before a re-irradiation course must not be judged against that later course,
    and a single global date would do exactly that.
    """
    ordered = sorted(timepoints, key=lambda point: point.study_date)
    assessments: list[TimepointAssessment] = []

    baseline: TimepointInput | None = None
    # (spd, date) of the smallest measurement seen before the current study.
    nadir: tuple[float, date] | None = None

    for point in ordered:
        window_from = _applicable_radiotherapy_end(point.study_date, radiotherapy_end_dates)
        in_window = window_from is not None
        assessment = TimepointAssessment(
            case_id=point.case_id,
            study_date=point.study_date,
            timepoint_label=point.timepoint_label,
            category="not_evaluable",
            spd_mm2=point.spd_mm2,
            within_post_radiotherapy_window=in_window,
            post_radiotherapy_window_from=window_from,
            measurement_source=point.measurement_source,
        )

        if point.measurement_source == "automated_extent":
            assessment.reasons.append(
                "The measurement for this study is this application's automated "
                "mask extent, not a reader-drawn RANO measurement. RANO requires a "
                "reader-chosen slice and reader-drawn perpendicular diameters, so "
                "this category is not a RANO assessment."
            )

        if baseline is None:
            _assess_baseline(assessment, point)
            if point.spd_mm2 is not None:
                baseline = point
                nadir = (point.spd_mm2, point.study_date)
            assessments.append(assessment)
            continue

        assessment.baseline_spd_mm2 = baseline.spd_mm2
        assessment.days_since_baseline = (point.study_date - baseline.study_date).days
        if nadir is not None:
            assessment.nadir_spd_mm2, assessment.nadir_date = nadir

        _assess_followup(assessment, point, baseline, nadir, in_window)
        assessments.append(assessment)

        # The nadir is the smallest measurement seen so far, which is what the
        # NEXT study is compared against.
        if point.spd_mm2 is not None and (nadir is None or point.spd_mm2 < nadir[0]):
            nadir = (point.spd_mm2, point.study_date)

    _resolve_confirmations(assessments)
    return assessments


def _applicable_radiotherapy_end(
    study: date, radiotherapy_end_dates: Sequence[date]
) -> date | None:
    """The course whose post-radiotherapy window this study falls in, if any.

    Only courses that ended on or before the study count — a study cannot sit in
    the window of a course that had not finished yet. Of those, the most recent
    is the one that applies.
    """
    candidates = [
        end
        for end in radiotherapy_end_dates
        if 0 <= (study - end).days <= POST_RADIOTHERAPY_WINDOW_DAYS
    ]
    return max(candidates) if candidates else None


def _assess_baseline(assessment: TimepointAssessment, point: TimepointInput) -> None:
    """The first study sets the reference; it is not itself a response."""
    assessment.is_baseline = True
    if point.spd_mm2 is None:
        assessment.reasons.append(
            "No measurement was entered for this study, so it cannot serve as the "
            "baseline for a response assessment."
        )
        return

    assessment.baseline_spd_mm2 = point.spd_mm2
    assessment.nadir_spd_mm2 = point.spd_mm2
    assessment.nadir_date = point.study_date
    assessment.days_since_baseline = 0
    assessment.reasons.append(
        "Baseline for this series. A response category describes a change from a "
        "baseline, so the first study has none."
    )
    if not point.measurable_disease:
        assessment.reasons.append(
            "No measurable enhancing disease at baseline — RANO requires two "
            f"perpendicular diameters of at least {MEASURABLE_MIN_DIAMETER_MM:.0f} mm. "
            "Partial response cannot be assessed by measurement in this series; only "
            "complete response, progression and stable disease."
        )


def _assess_followup(
    assessment: TimepointAssessment,
    point: TimepointInput,
    baseline: TimepointInput,
    nadir: tuple[float, date] | None,
    in_window: bool,
) -> None:
    """Apply the criteria to a study that has a baseline before it."""
    baseline_spd = baseline.spd_mm2
    assert baseline_spd is not None  # a baseline is only set with a measurement

    if point.spd_mm2 is not None:
        assessment.percent_change_from_baseline = _percent(point.spd_mm2, baseline_spd)
        if nadir is not None:
            assessment.percent_change_from_nadir = _percent(point.spd_mm2, nadir[0])

    # ── Progression ──────────────────────────────────────────────────────────
    progression_reasons: list[str] = []
    imaging_only = True

    if point.new_lesion:
        progression_reasons.append(
            "A new lesion was recorded. RANO counts a new measurable lesion as "
            "progression only when it is clearly outside the radiation field, is "
            "pathologically confirmed, or is confirmed by a subsequent scan — this "
            "application does not know the radiation field, so that qualification "
            "is left to the reader."
        )
    if point.non_enhancing_progression:
        progression_reasons.append(
            "Unequivocal progression of non-enhancing (T2/FLAIR) disease was recorded."
        )
    if point.clinical_status == "worse":
        progression_reasons.append(
            "Clinical deterioration was recorded. RANO counts this as progression "
            "when it is not attributable to another cause, which is the reader's "
            "judgement rather than this calculator's."
        )
        imaging_only = False

    # A percentage increase needs something to increase from. Enhancement
    # appearing where the nadir was zero is the appearance of disease, which RANO
    # handles as a new lesion rather than as a 25% increase, so the measurement
    # criterion does not fire on it.
    measured_progression = (
        point.spd_mm2 is not None
        and nadir is not None
        and nadir[0] > 0
        and point.spd_mm2 >= nadir[0] * PROGRESSION_INCREASE_FROM_NADIR
    )
    if measured_progression:
        assert nadir is not None and assessment.percent_change_from_nadir is not None
        progression_reasons.append(
            f"The measurement is {assessment.percent_change_from_nadir:+.1f}% against the "
            f"nadir of {nadir[0]:.0f} mm² on {nadir[1].isoformat()}, which reaches the "
            f"{(PROGRESSION_INCREASE_FROM_NADIR - 1) * 100:.0f}% increase RANO requires "
            "for progression. Progression is measured from the nadir, not from baseline."
        )
    elif (
        point.spd_mm2 is not None
        and point.spd_mm2 > 0
        and nadir is not None
        and nadir[0] == 0
    ):
        progression_reasons.append(
            "Enhancing disease has reappeared where there was none. RANO assesses the "
            "appearance of enhancement as a new lesion rather than as a percentage "
            "increase, and whether it qualifies as progression depends on the radiation "
            "field or pathological confirmation, which this application does not know."
        )

    if progression_reasons:
        steroids_reduced = _steroids_reduced(baseline, point)
        if measured_progression and steroids_reduced:
            # RANO requires the increase to occur on a stable or increasing dose.
            assessment.category = "not_evaluable"
            assessment.provisional_category = "PD"
            assessment.confirmation_required = True
            assessment.reasons.extend(progression_reasons)
            assessment.reasons.append(
                "The corticosteroid dose was reduced since baseline. RANO requires a "
                "measured increase to occur on a stable or increasing dose, so this "
                "cannot be called progression without a confirmatory scan."
            )
            return

        if in_window and imaging_only:
            assessment.category = "not_evaluable"
            assessment.provisional_category = "PD"
            assessment.confirmation_required = True
            assessment.reasons.extend(progression_reasons)
            course = assessment.post_radiotherapy_window_from
            assessment.reasons.append(
                f"This study is within {POST_RADIOTHERAPY_WINDOW_DAYS // 7} weeks of the "
                f"end of radiotherapy on {course.isoformat() if course else 'an unknown date'}, "
                "where pseudoprogression is common. RANO requires two sequential scans at "
                "least 4 weeks apart, a new lesion clearly outside the radiation field, or "
                "pathological confirmation before progression may be called."
            )
            return

        assessment.category = "PD"
        assessment.reasons.extend(progression_reasons)
        return

    # ── Complete response ────────────────────────────────────────────────────
    clinically_acceptable = point.clinical_status in {"stable", "improved"}

    if point.spd_mm2 == 0 and clinically_acceptable:
        if point.steroid_dose_mg is not None and point.steroid_dose_mg > 0:
            assessment.category = "SD"
            assessment.reasons.append(
                "All enhancing disease has disappeared, but RANO requires the patient "
                "to be off corticosteroids for a complete response. Recorded as stable "
                "disease."
            )
            return
        assessment.category = "CR"
        assessment.confirmation_required = True
        assessment.reasons.append(
            "All measurable enhancing disease has disappeared. A complete response "
            "must be sustained for at least 4 weeks, so it is unconfirmed until a "
            "later study shows the same."
        )
        if point.steroid_dose_mg is None:
            assessment.reasons.append(
                "No corticosteroid dose was recorded. RANO requires the patient to be "
                "off corticosteroids for a complete response; that condition is "
                "unverified here."
            )
        return

    # ── Partial response ─────────────────────────────────────────────────────
    measured_response = (
        point.spd_mm2 is not None
        and baseline_spd > 0
        and point.spd_mm2 <= baseline_spd * PARTIAL_RESPONSE_DECREASE_FROM_BASELINE
    )
    if measured_response and clinically_acceptable and baseline.measurable_disease:
        if _steroids_increased(baseline, point):
            assessment.category = "SD"
            assessment.reasons.append(
                "The measurement meets the 50% decrease RANO requires for a partial "
                "response, but the corticosteroid dose has increased since baseline, "
                "which RANO does not allow for a response. Recorded as stable disease."
            )
            return
        assessment.category = "PR"
        assessment.confirmation_required = True
        assert assessment.percent_change_from_baseline is not None  # baseline_spd > 0
        assessment.reasons.append(
            f"The measurement is {assessment.percent_change_from_baseline:+.1f}% against "
            f"the baseline of {baseline_spd:.0f} mm², which reaches the "
            f"{PARTIAL_RESPONSE_DECREASE_FROM_BASELINE * 100:.0f}% decrease RANO requires "
            "for a partial response. A partial response is measured from baseline, not "
            "from the nadir, and must be sustained for at least 4 weeks."
        )
        return

    # ── Stable disease ───────────────────────────────────────────────────────
    if point.spd_mm2 is None:
        assessment.category = "not_evaluable"
        assessment.reasons.append(
            "No measurement was entered for this study, and no new lesion, "
            "non-enhancing progression or clinical deterioration was recorded, so no "
            "category can be determined."
        )
        return

    assessment.category = "SD"
    assessment.reasons.append(
        "The measurement meets neither the 50% decrease from baseline for a partial "
        "response nor the 25% increase from the nadir for progression."
    )
    if not clinically_acceptable:
        assessment.reasons.append("Clinical status was not recorded as stable or improved.")


def _steroids_reduced(baseline: TimepointInput, point: TimepointInput) -> bool:
    if baseline.steroid_dose_mg is None or point.steroid_dose_mg is None:
        return False
    return point.steroid_dose_mg < baseline.steroid_dose_mg


def _steroids_increased(baseline: TimepointInput, point: TimepointInput) -> bool:
    if baseline.steroid_dose_mg is None or point.steroid_dose_mg is None:
        return False
    return point.steroid_dose_mg > baseline.steroid_dose_mg


def _resolve_confirmations(assessments: list[TimepointAssessment]) -> None:
    """Settle what a later study can say about an earlier one.

    Two retrospective judgements, both of which need the whole series:

    * A response (CR/PR) is confirmed when a study at least 4 weeks later still
      shows at least that response.
    * A provisional progression inside the post-radiotherapy window **was**
      pseudoprogression when a study at least 4 weeks later shows stable disease
      or a response.
    """
    for index, assessment in enumerate(assessments):
        later = [
            other
            for other in assessments[index + 1 :]
            if (other.study_date - assessment.study_date).days >= SUSTAINED_DAYS
        ]

        if assessment.category in {"CR", "PR"} and assessment.confirmation_required:
            if not later:
                assessment.confirmed = None
                continue
            sustained = later[0].category in {"CR", "PR"}
            assessment.confirmed = sustained
            assessment.reasons.append(
                "Confirmed by the study on " + later[0].study_date.isoformat() + "."
                if sustained
                else "Not sustained: the study on "
                + later[0].study_date.isoformat()
                + " does not show a response."
            )

        if (
            assessment.provisional_category == "PD"
            and assessment.within_post_radiotherapy_window
        ):
            if not later:
                continue
            if later[0].category in {"SD", "PR", "CR"}:
                assessment.pseudoprogression = True
                assessment.confirmed = False
                assessment.reasons.append(
                    "The study on "
                    + later[0].study_date.isoformat()
                    + " does not show progression, so this study is retrospectively "
                    "pseudoprogression rather than progression."
                )
            elif later[0].category == "PD" or later[0].provisional_category == "PD":
                assessment.confirmed = True
                assessment.category = "PD"
                assessment.provisional_category = None
                assessment.reasons.append(
                    "Confirmed as progression by the study on "
                    + later[0].study_date.isoformat()
                    + ", at least 4 weeks later, which RANO requires inside the "
                    "post-radiotherapy window."
                )
