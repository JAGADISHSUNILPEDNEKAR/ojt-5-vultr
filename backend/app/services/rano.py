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

RANO 2.0 (Wen et al., J Clin Oncol 2023) is a second calculator in this module,
`assess_series_rano_2`. It does not replace the rules above. `criteria_version`
says which rule set produced a result. A null version on a historical
`rano_assessments` row is RANO 2010, because that table was written only by
this path; that rule is not applied to any other table.

RANO-LGG is not this calculator. It lives in `app/services/rano_lgg.py` and
reads `rano_lgg_assessments` only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

CRITERIA_VERSION = "RANO 2010 (high-grade glioma)"
CRITERIA_VERSION_RANO_2_0 = "RANO 2.0 (2023)"

CLINICAL_SETTING_NEWLY_DIAGNOSED_RADIOTHERAPY = "newly_diagnosed_radiotherapy"
CLINICAL_SETTING_PRETREATMENT = "pretreatment"
CLINICAL_SETTINGS = (
    CLINICAL_SETTING_NEWLY_DIAGNOSED_RADIOTHERAPY,
    CLINICAL_SETTING_PRETREATMENT,
)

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
    # RANO 2.0 only. The reader selects the baseline rule. RANO 2010 ignores both.
    clinical_setting: str | None = None
    antiangiogenic_assessment: bool = False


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
    # What the number in `spd_mm2` is. RANO-LGG sets the T2/FLAIR product.
    # The default is the enhancing sum this module already used.
    measurement_basis: str = "reader_enhancing_spd"
    # RANO 2.0 only. Defaults keep a RANO 2010 assessment unchanged.
    clinical_setting: str | None = None
    pre_baseline: bool = False
    antiangiogenic_assessment: bool = False
    non_enhancing_evaluated: bool = False
    # Set when imaging progression inside 12 weeks is waiting on the additional
    # 25% increase. A steroid gap is not this, and a later scan must not promote it.
    imaging_confirmation_pending: bool = False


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


# ── RANO 2.0 (Wen et al., J Clin Oncol 2023) ─────────────────────────────────
#
# Separate from RANO 2010. Thresholds that happen to use the same numbers are
# still named here, so a change to one standard cannot move the other.

# Wen 2023: ≥25% increase in the sum of products of perpendicular diameters
# compared with the smallest measurement at baseline or after therapy starts.
RANO2_PROGRESSION_INCREASE_FROM_NADIR = 1.25
# Wen 2023: ≥50% decrease compared with baseline.
RANO2_PARTIAL_RESPONSE_DECREASE_FROM_BASELINE = 0.50
# Wen 2023: a response is sustained for at least 4 weeks, and confirmation of
# progression inside 12 weeks is a repeat MRI (the example intervals are 4 or 8
# weeks). 28 days is four weeks.
RANO2_SUSTAINED_DAYS = 28
# Wen 2023: pseudoprogression is addressed in the 12 weeks after radiotherapy.
# Twelve weeks is 84 days. The same paper also says "3 months" for that period;
# this calculator uses the 12-week figure, not 90 days.
RANO2_POST_RADIOTHERAPY_WINDOW_DAYS = 84
# Wen 2023: the post-radiotherapy baseline is performed around 4 weeks,
# stated as 21–35 days from the end of radiotherapy.
RANO2_BASELINE_WINDOW_MIN_DAYS = 21
RANO2_BASELINE_WINDOW_MAX_DAYS = 35

T2_FLAIR_CAVEAT = (
    "T2/FLAIR signal is not specific to tumour. It may include treatment effect "
    "and gliosis."
)

RANO_2_CALCULATOR_NOTE = (
    "This applies published RANO 2.0 thresholds (Wen et al., J Clin Oncol 2023) "
    "to criteria a reader entered. It produces no measurement and no prediction. "
    "It is a subset of that standard: reader-entered two-dimensional sums only. "
    "Volumetric thresholds and iRANO are not implemented. RANO-LGG is a separate "
    "criteria set and is not applied by this calculator. Studies without an "
    "acquisition date are excluded, because a response category describes a "
    "change over time."
)

RANO_2_LIMITATIONS: tuple[str, ...] = (
    "This is a subset of RANO 2.0 (Wen et al., Journal of Clinical Oncology "
    "2023;41(33):5187-5199). It is not complete compliance with that standard.",
    "The measurement is the reader-entered two-dimensional sum of products of "
    "perpendicular diameters. The 65% volume decrease and 40% volume increase "
    "are not applied. Mask-derived volumes are not RANO measurements.",
    "The stored NE measurement, the union of BraTS labels {1, 2}, is not a "
    "reader-drawn T2/FLAIR target-lesion product and is not used to call a "
    "category. " + T2_FLAIR_CAVEAT,
    "For contrast-enhancing disease, non-enhancing progression is not a "
    "progression criterion unless the reader selects antiangiogenic assessment. "
    "Minor response is not a category of this calculator. RANO-LGG is a separate "
    "criteria set and its rules are not applied here.",
    "iRANO is not implemented. Confirmation of imaging progression is required "
    "only inside 12 weeks after a recorded radiotherapy end.",
    "KPS, ECOG and NANO thresholds are not represented. Clinical status is the "
    "entered value only, and it is not inferred.",
    "A physiologic corticosteroid replacement dose is not distinguished from any "
    "dose above zero.",
    "The radiation field and histopathology are not recorded, so they cannot "
    "waive confirmation inside 12 weeks. Leptomeningeal disease is not an "
    "entered finding.",
    "Re-irradiation does not move the response baseline. The ≤14 day interval "
    "between a pretreatment scan and the start of treatment is not checked, "
    "because a treatment start other than a radiotherapy end date is not recorded.",
)

RANO_DISCLAIMER = (
    "Calculated from criteria you entered, under {criteria version}. This is "
    "threshold arithmetic over your inputs, not a model prediction and not a "
    "response assessment. Criteria version is recorded with every assessment; "
    "assessments stored under an earlier version are never recategorised. Where two "
    "criteria versions disagree for this timepoint, both are shown — the choice "
    "between them is clinical and is yours."
)


def rano_disclaimer(criteria_version: str) -> str:
    """The §7.9 wording, with the criteria version filled in and not paraphrased."""
    return RANO_DISCLAIMER.format(**{"criteria version": criteria_version})


def resolved_legacy_rano_2010_version(stored: str | None) -> str:
    """Version for a row in `rano_assessments`.

    Rows written before the column existed have a null version. That table was
    only ever written by the RANO 2010 save path, so null means RANO 2010. This
    is not inferred from the category, and it is not used for `rano_2_assessments`.
    """
    if stored is None or stored == "":
        return CRITERIA_VERSION
    return stored


def assess_series_for_version(
    version: str | None,
    timepoints: list[TimepointInput],
    *,
    radiotherapy_end_dates: Sequence[date] = (),
    legacy_null_is_rano_2010: bool = False,
) -> list[TimepointAssessment]:
    """Dispatch on the version stored with the inputs.

    `legacy_null_is_rano_2010` is only for the original `rano_assessments` table.
    """
    if version is None or version == "":
        resolved = CRITERIA_VERSION if legacy_null_is_rano_2010 else ""
    else:
        resolved = version
    if resolved == CRITERIA_VERSION:
        return assess_series(timepoints, radiotherapy_end_dates=radiotherapy_end_dates)
    if resolved == CRITERIA_VERSION_RANO_2_0:
        return assess_series_rano_2(
            timepoints, radiotherapy_end_dates=radiotherapy_end_dates
        )
    return _unsupported_version(timepoints, stored=version)


def assess_series_rano_2(
    timepoints: list[TimepointInput],
    *,
    radiotherapy_end_dates: Sequence[date] = (),
) -> list[TimepointAssessment]:
    """RANO 2.0 over one series. Does not apply RANO 2010 rules.

    Progressive disease is compared with the nadir. Partial response is compared
    with the baseline. Wen et al., J Clin Oncol 2023.
    """
    ordered = sorted(timepoints, key=lambda point: point.study_date)
    if not ordered:
        return []

    settings = {point.clinical_setting for point in ordered}
    if len(settings) != 1 or None in settings:
        named = ", ".join(sorted(str(item) for item in settings))
        return _unavailable_series(
            ordered,
            "The entered RANO 2.0 assessments do not share one clinical setting "
            f"({named}). The baseline rule depends on that setting, so no category "
            "was calculated and the scans were not compared. Nothing was inferred.",
        )

    setting = next(iter(settings))
    if setting not in CLINICAL_SETTINGS:
        return _unavailable_series(
            ordered,
            f"Clinical setting {setting!r} is not a RANO 2.0 baseline rule this "
            "calculator implements, so no category was calculated.",
        )

    if setting == CLINICAL_SETTING_NEWLY_DIAGNOSED_RADIOTHERAPY:
        return _assess_newly_diagnosed(ordered, radiotherapy_end_dates)
    return _assess_pretreatment(ordered, radiotherapy_end_dates)


def _unsupported_version(
    timepoints: list[TimepointInput], stored: str | None
) -> list[TimepointAssessment]:
    label = "missing" if not stored else stored
    return _unavailable_series(
        sorted(timepoints, key=lambda point: point.study_date),
        f"Criteria version {label} is not a calculator this application implements. "
        "These inputs were not recategorised under another version.",
        criteria_version=stored or "unknown",
    )


def _unavailable_series(
    ordered: list[TimepointInput],
    reason: str,
    *,
    criteria_version: str = CRITERIA_VERSION_RANO_2_0,
) -> list[TimepointAssessment]:
    assessments: list[TimepointAssessment] = []
    for point in ordered:
        assessment = _blank_rano2(point, criteria_version=criteria_version)
        assessment.reasons.append(reason)
        assessments.append(assessment)
    return assessments


def _blank_rano2(
    point: TimepointInput, *, criteria_version: str = CRITERIA_VERSION_RANO_2_0
) -> TimepointAssessment:
    return TimepointAssessment(
        case_id=point.case_id,
        study_date=point.study_date,
        timepoint_label=point.timepoint_label,
        category="not_evaluable",
        spd_mm2=point.spd_mm2,
        measurement_source=point.measurement_source,
        criteria_version=criteria_version,
        clinical_setting=point.clinical_setting,
        antiangiogenic_assessment=point.antiangiogenic_assessment,
        non_enhancing_evaluated=point.antiangiogenic_assessment,
    )


def _course_in_window_rano2(study: date, radiotherapy_end_dates: Sequence[date]) -> date | None:
    """Most recent radiotherapy end on or before `study`, inside 12 weeks."""
    candidates = [
        end
        for end in radiotherapy_end_dates
        if 0 <= (study - end).days <= RANO2_POST_RADIOTHERAPY_WINDOW_DAYS
    ]
    return max(candidates) if candidates else None


def _note_automated(assessment: TimepointAssessment, point: TimepointInput) -> None:
    if point.measurement_source == "automated_extent":
        assessment.reasons.append(
            "The measurement for this study is this application's automated "
            "mask extent, not a reader-drawn RANO measurement. RANO requires a "
            "reader-chosen slice and reader-drawn perpendicular diameters, so "
            "this category is not a RANO assessment."
        )


def _assess_newly_diagnosed(
    ordered: list[TimepointInput], radiotherapy_end_dates: Sequence[date]
) -> list[TimepointAssessment]:
    """First post-radiotherapy MRI is the baseline. Pre-radiotherapy scans are not."""
    if not radiotherapy_end_dates:
        return _unavailable_series(
            ordered,
            "The reader selected newly diagnosed glioma treated with radiotherapy, "
            "so RANO 2.0 requires the first post-radiotherapy MRI as the baseline "
            "(Wen et al., J Clin Oncol 2023). No radiotherapy end date is recorded. "
            "A missing date is not treated as radiotherapy not having occurred, and "
            "the earliest scan was not used as the baseline.",
        )

    anchor = min(radiotherapy_end_dates)
    pre = [point for point in ordered if point.study_date < anchor]
    post = [point for point in ordered if point.study_date >= anchor]
    assessments = [_pre_radiotherapy(point, anchor) for point in pre]
    if not post:
        for assessment in assessments:
            assessment.reasons.append(
                "No study on or after the radiotherapy end date "
                f"{anchor.isoformat()} has been entered, so the RANO 2.0 "
                "post-radiotherapy baseline is unavailable. Earlier studies are "
                "not used in its place."
            )
        return assessments

    assessments.extend(_assess_from_baseline(post, radiotherapy_end_dates, anchor=anchor))
    return assessments


def _pre_radiotherapy(point: TimepointInput, anchor: date) -> TimepointAssessment:
    assessment = _blank_rano2(point)
    window_from = None
    assessment.pre_baseline = True
    assessment.reasons.append(
        "This study is before the end of radiotherapy on "
        f"{anchor.isoformat()}. RANO 2.0 (Wen et al., J Clin Oncol 2023) uses the "
        "first post-radiotherapy MRI as the response baseline for newly diagnosed "
        "glioma treated with radiotherapy, not the postsurgical or pre-radiotherapy "
        "scan. This study is not the baseline, and it is not a nadir."
    )
    _note_automated(assessment, point)
    # A study dated before radiotherapy ended is not inside that course's window.
    assessment.within_post_radiotherapy_window = window_from is not None
    return assessment


def _assess_pretreatment(
    ordered: list[TimepointInput], radiotherapy_end_dates: Sequence[date]
) -> list[TimepointAssessment]:
    """Reader-selected pretreatment baseline: first measured study, not a post-RT scan."""
    return _assess_from_baseline(ordered, radiotherapy_end_dates, anchor=None)


def _assess_from_baseline(
    ordered: list[TimepointInput],
    radiotherapy_end_dates: Sequence[date],
    *,
    anchor: date | None,
) -> list[TimepointAssessment]:
    assessments: list[TimepointAssessment] = []
    baseline: TimepointInput | None = None
    # spd, date, steroid dose at the smallest measurement so far.
    nadir: tuple[float, date, float | None] | None = None

    for point in ordered:
        window_from = _course_in_window_rano2(point.study_date, radiotherapy_end_dates)
        assessment = _blank_rano2(point)
        assessment.within_post_radiotherapy_window = window_from is not None
        assessment.post_radiotherapy_window_from = window_from
        _note_automated(assessment, point)

        if baseline is None:
            _assess_rano2_baseline(assessment, point, anchor)
            if point.spd_mm2 is not None:
                baseline = point
                nadir = (point.spd_mm2, point.study_date, point.steroid_dose_mg)
            assessments.append(assessment)
            continue

        assert baseline.spd_mm2 is not None
        assessment.baseline_spd_mm2 = baseline.spd_mm2
        assessment.days_since_baseline = (point.study_date - baseline.study_date).days
        if nadir is not None:
            assessment.nadir_spd_mm2 = nadir[0]
            assessment.nadir_date = nadir[1]

        _assess_followup_rano2(assessment, point, baseline, nadir, window_from is not None)
        assessments.append(assessment)

        if point.spd_mm2 is not None and (nadir is None or point.spd_mm2 < nadir[0]):
            nadir = (point.spd_mm2, point.study_date, point.steroid_dose_mg)

    _resolve_confirmations_rano2(assessments)
    return assessments


def _assess_rano2_baseline(
    assessment: TimepointAssessment, point: TimepointInput, anchor: date | None
) -> None:
    assessment.is_baseline = True
    if point.spd_mm2 is None:
        assessment.is_baseline = False
        if anchor is None:
            assessment.reasons.append(
                "No measurement was entered for this study, so it cannot serve as "
                "the pretreatment baseline."
            )
        else:
            assessment.reasons.append(
                "No measurement was entered for this post-radiotherapy study, so "
                "it cannot serve as the RANO 2.0 baseline."
            )
        return

    assessment.baseline_spd_mm2 = point.spd_mm2
    assessment.nadir_spd_mm2 = point.spd_mm2
    assessment.nadir_date = point.study_date
    assessment.days_since_baseline = 0

    if anchor is None:
        assessment.reasons.append(
            "Baseline for this series. The reader selected a pretreatment baseline "
            "(newly diagnosed glioma not undergoing radiotherapy, or recurrent "
            "disease). RANO 2.0 uses that MRI, not a post-radiotherapy scan. This "
            "calculator does not check the 14-day limit before treatment start, "
            "because a treatment start other than a radiotherapy end date is not "
            "recorded. A response category describes a change from this baseline, "
            "so this study has none."
        )
    else:
        elapsed = (point.study_date - anchor).days
        if RANO2_BASELINE_WINDOW_MIN_DAYS <= elapsed <= RANO2_BASELINE_WINDOW_MAX_DAYS:
            assessment.reasons.append(
                "Baseline for this series: the first MRI on or after radiotherapy "
                f"ended on {anchor.isoformat()}, {elapsed} days later, inside the "
                "21–35 day window RANO 2.0 recommends (Wen et al., J Clin Oncol "
                "2023). A response category describes a change from this baseline, "
                "so this study has none."
            )
        else:
            assessment.reasons.append(
                "Baseline for this series: the first MRI on or after radiotherapy "
                f"ended on {anchor.isoformat()}. RANO 2.0 recommends that scan at "
                f"about 4 weeks (21–35 days) after radiotherapy. This scan is "
                f"{elapsed} days after that date, outside that window. It is still "
                "the first scan on or after radiotherapy, so it is the baseline "
                "used here, and that timing is part of the result. A response "
                "category describes a change from this baseline, so this study has none."
            )

    if not point.measurable_disease:
        assessment.reasons.append(
            "No measurable disease at baseline. RANO 2.0 defines measurable disease "
            "as both perpendicular diameters at least 10 mm, and a patient without "
            "measurable disease cannot have a partial or complete response by "
            "measurement. Stable disease is the best radiographic outcome unless "
            "progression is met."
        )


def _dose_relation(reference: float | None, current: float | None) -> str:
    """'decreased', 'increased', 'unchanged', or 'unavailable'. Never guesses."""
    if reference is None or current is None:
        return "unavailable"
    if current < reference:
        return "decreased"
    if current > reference:
        return "increased"
    return "unchanged"


def _assess_followup_rano2(
    assessment: TimepointAssessment,
    point: TimepointInput,
    baseline: TimepointInput,
    nadir: tuple[float, date, float | None] | None,
    in_window: bool,
) -> None:
    baseline_spd = baseline.spd_mm2
    assert baseline_spd is not None

    if point.spd_mm2 is not None:
        assessment.percent_change_from_baseline = _percent(point.spd_mm2, baseline_spd)
        if nadir is not None:
            assessment.percent_change_from_nadir = _percent(point.spd_mm2, nadir[0])

    progression_reasons: list[str] = []
    imaging_only = True

    if point.new_lesion:
        progression_reasons.append(
            "A new lesion was recorded. RANO 2.0 counts a new measurable lesion as "
            "progression unless confirmation is required, in which case it is added "
            "to the sum and progression requires a further increase of at least 25% "
            "(Wen et al., J Clin Oncol 2023). This application does not know whether "
            "the lesion is measurable, whether it lies outside the radiation field, "
            "or whether there is pathological confirmation, and it does not add a "
            "lesion into the sum separately from the sum the reader entered."
        )
    if point.clinical_status == "worse":
        progression_reasons.append(
            "Clinical deterioration was recorded. RANO 2.0 counts clinical "
            "deterioration as progression when it is not attributable to another "
            "cause, which is the reader's judgement. KPS, ECOG and NANO thresholds "
            "are not represented, so the entered status is used as entered and is "
            "not inferred. Clinical deterioration does not wait on a confirmation scan."
        )
        imaging_only = False
    if point.non_enhancing_progression and point.antiangiogenic_assessment:
        progression_reasons.append(
            "Antiangiogenic assessment was selected, so unequivocal non-enhancing "
            "progression recorded by the reader counts as progression. RANO 2.0 "
            "retains T2/FLAIR evaluation for agents that affect vascular permeability "
            "(Wen et al., J Clin Oncol 2023). This is the reader's judgement, not "
            "the stored NE measurement. NE is the union of BraTS labels {1, 2} and "
            "is not a RANO target-lesion product. " + T2_FLAIR_CAVEAT
        )
    elif point.non_enhancing_progression:
        assessment.reasons.append(
            "Unequivocal non-enhancing progression was recorded. RANO 2.0 does not "
            "use non-enhancing disease to determine progression for contrast-enhancing "
            "glioblastoma unless the reader selects antiangiogenic assessment "
            "(Wen et al., J Clin Oncol 2023). The flag was not applied. The stored "
            "NE measurement (union of labels {1, 2}) was not used. " + T2_FLAIR_CAVEAT
        )

    measured_progression = (
        point.spd_mm2 is not None
        and nadir is not None
        and nadir[0] > 0
        and point.spd_mm2 >= nadir[0] * RANO2_PROGRESSION_INCREASE_FROM_NADIR
    )
    if measured_progression:
        assert nadir is not None and assessment.percent_change_from_nadir is not None
        progression_reasons.append(
            f"The measurement is {assessment.percent_change_from_nadir:+.1f}% against the "
            f"nadir of {nadir[0]:.0f} mm² on {nadir[1].isoformat()}, which reaches the "
            "25% increase RANO 2.0 requires for progression. Progression is measured "
            "from the nadir (the smallest measurement at baseline or after the start "
            "of therapy), not from baseline (Wen et al., J Clin Oncol 2023)."
        )
    elif (
        point.spd_mm2 is not None
        and point.spd_mm2 > 0
        and nadir is not None
        and nadir[0] == 0
    ):
        progression_reasons.append(
            "Enhancing disease has reappeared where the nadir was zero. A percentage "
            "increase against zero is undefined, so this is not a 25% calculation. "
            "RANO 2.0 treats new measurable disease as progression unless confirmation "
            "is required. The radiation field and pathology are not known here."
        )

    steroid_state = "unavailable"
    if measured_progression and nadir is not None:
        steroid_state = _dose_relation(nadir[2], point.steroid_dose_mg)

    # The measurement criterion is one reason. Any further reason is a
    # non-measurement progression criterion, which the steroid gate does not remove.
    other_progression = (
        len(progression_reasons) > 1 if measured_progression else bool(progression_reasons)
    )

    if measured_progression and not other_progression and steroid_state == "decreased":
        assessment.category = "SD"
        assessment.reasons.extend(progression_reasons)
        assessment.reasons.append(
            "The corticosteroid dose is lower than the dose at the nadir. RANO 2.0 "
            "requires a measured increase to occur on a stable or increasing "
            "corticosteroid dose (Wen et al., J Clin Oncol 2023), so this is not "
            "called progression. Recorded as stable disease, which is the category "
            "when progression is not met."
        )
        return

    if measured_progression and not other_progression and steroid_state == "unavailable":
        assessment.category = "not_evaluable"
        assessment.provisional_category = "PD"
        assessment.confirmation_required = True
        assessment.reasons.extend(progression_reasons)
        assessment.reasons.append(
            "The corticosteroid dose was not recorded on this study or at the nadir. "
            "RANO 2.0 requires a stable or increasing dose before a measured increase "
            "is progression. That condition is unavailable, so it is not treated as "
            "met and progression is not called."
        )
        if in_window:
            assessment.reasons.append(
                "This study is also inside 12 weeks after radiotherapy. Confirmation "
                "was not applied, because the corticosteroid condition is unavailable."
            )
        return

    if progression_reasons and in_window and imaging_only:
        assessment.category = "not_evaluable"
        assessment.provisional_category = "PD"
        assessment.confirmation_required = True
        assessment.imaging_confirmation_pending = True
        assessment.reasons.extend(progression_reasons)
        course = assessment.post_radiotherapy_window_from
        assessment.reasons.append(
            "This study is within 12 weeks (84 days) of the end of radiotherapy on "
            f"{course.isoformat() if course else 'an unknown date'}. RANO 2.0 "
            "requires confirmation before imaging progression is called in this "
            "period: a later MRI showing an additional 25% or greater increase in "
            "area compared with this scan, or histopathologic evidence of recurrent "
            "tumour (Wen et al., J Clin Oncol 2023). Pathology and the radiation "
            "field are not available here, so they do not waive confirmation."
        )
        return

    if progression_reasons:
        assessment.category = "PD"
        assessment.reasons.extend(progression_reasons)
        return

    clinically_acceptable = point.clinical_status in {"stable", "improved"}
    if (
        point.spd_mm2 == 0
        and clinically_acceptable
        and baseline.measurable_disease
        and not point.new_lesion
    ):
        _complete_or_partial_clearance(assessment, point, baseline, baseline_spd)
        return

    measured_response = (
        point.spd_mm2 is not None
        and baseline_spd > 0
        and point.spd_mm2 <= baseline_spd * RANO2_PARTIAL_RESPONSE_DECREASE_FROM_BASELINE
        and not point.new_lesion
    )
    if measured_response and clinically_acceptable and baseline.measurable_disease:
        _partial_response(assessment, point, baseline, baseline_spd)
        return

    if point.spd_mm2 is None:
        assessment.category = "not_evaluable"
        assessment.reasons.append(
            "No measurement was entered for this study, and no new lesion, "
            "qualifying non-enhancing progression or clinical deterioration was "
            "recorded, so no category can be determined."
        )
        return

    assessment.category = "SD"
    if not baseline.measurable_disease and measured_response:
        assessment.reasons.append(
            "The decrease would meet the partial-response threshold, but baseline "
            "disease was not measurable, so RANO 2.0 does not call a response. "
            "Recorded as stable disease."
        )
        return
    assessment.reasons.append(
        "The measurement meets neither the 50% decrease from baseline for a partial "
        "response nor the 25% increase from the nadir for progression."
    )
    if not clinically_acceptable:
        assessment.reasons.append("Clinical status was not recorded as stable or improved.")


def _complete_or_partial_clearance(
    assessment: TimepointAssessment,
    point: TimepointInput,
    baseline: TimepointInput,
    baseline_spd: float,
) -> None:
    """Disappearance of enhancement. Off steroids is CR; a recorded dose above zero is not."""
    if point.steroid_dose_mg is None:
        assessment.category = "not_evaluable"
        assessment.provisional_category = "CR"
        assessment.confirmation_required = True
        assessment.reasons.append(
            "All measurable enhancing disease has disappeared, and clinical status "
            "is stable or improved. RANO 2.0 requires the patient to be off "
            "corticosteroids for a complete response (Wen et al., J Clin Oncol 2023). "
            "No dose was recorded, so that condition is unavailable and complete "
            "response is not called."
        )
        return

    if point.steroid_dose_mg == 0:
        assessment.category = "CR"
        assessment.confirmation_required = True
        assessment.reasons.append(
            "All measurable enhancing disease has disappeared and the recorded "
            "corticosteroid dose is zero. A complete response must be sustained for "
            "at least 4 weeks (Wen et al., J Clin Oncol 2023). A physiologic "
            "replacement dose is not distinguished from any dose above zero; zero "
            "is the only dose treated as off corticosteroids."
        )
        return

    relation = _dose_relation(baseline.steroid_dose_mg, point.steroid_dose_mg)
    if relation == "increased":
        assessment.category = "SD"
        assessment.reasons.append(
            "All enhancing disease has disappeared, but the corticosteroid dose has "
            "increased since baseline. RANO 2.0 requires a stable or decreasing dose "
            "for a partial response and no corticosteroids for a complete response, "
            "so neither response is called. Recorded as stable disease."
        )
        return
    if relation == "unavailable":
        assessment.category = "not_evaluable"
        assessment.provisional_category = "PR"
        assessment.confirmation_required = True
        assessment.reasons.append(
            "All enhancing disease has disappeared, which meets the 50% decrease "
            "from baseline, but a dose above zero is not a complete response and the "
            "baseline corticosteroid dose was not recorded. Whether the dose is "
            "stable or decreasing is unavailable, so a partial response is not called."
        )
        return

    assessment.category = "PR"
    assessment.confirmation_required = True
    assessment.percent_change_from_baseline = _percent(0.0, baseline_spd)
    assessment.reasons.append(
        "All enhancing disease has disappeared, which meets the 50% decrease from "
        f"baseline ({baseline_spd:.0f} mm²) for a partial response. A corticosteroid "
        "dose above zero does not meet RANO 2.0's requirement to be off "
        "corticosteroids for a complete response. A physiologic replacement dose is "
        "not distinguished from any other dose. Recorded as an unconfirmed partial "
        "response, measured from baseline, not from the nadir."
    )


def _partial_response(
    assessment: TimepointAssessment,
    point: TimepointInput,
    baseline: TimepointInput,
    baseline_spd: float,
) -> None:
    relation = _dose_relation(baseline.steroid_dose_mg, point.steroid_dose_mg)
    if relation == "increased":
        assessment.category = "SD"
        assessment.reasons.append(
            "The measurement meets the 50% decrease RANO 2.0 requires for a partial "
            "response, compared with baseline, but the corticosteroid dose has "
            "increased since baseline. RANO 2.0 requires a stable or decreasing dose "
            "(Wen et al., J Clin Oncol 2023). Recorded as stable disease."
        )
        return
    if relation == "unavailable":
        assessment.category = "not_evaluable"
        assessment.provisional_category = "PR"
        assessment.confirmation_required = True
        assessment.reasons.append(
            "The measurement meets the 50% decrease from baseline for a partial "
            "response, but the corticosteroid dose was not recorded on this study or "
            "at baseline. RANO 2.0 requires a stable or decreasing dose. That "
            "condition is unavailable, so a partial response is not called."
        )
        return

    assessment.category = "PR"
    assessment.confirmation_required = True
    assert assessment.percent_change_from_baseline is not None
    assessment.reasons.append(
        f"The measurement is {assessment.percent_change_from_baseline:+.1f}% against "
        f"the baseline of {baseline_spd:.0f} mm², which reaches the 50% decrease "
        "RANO 2.0 requires for a partial response. A partial response is measured "
        "from baseline, not from the nadir, and must be sustained for at least 4 "
        "weeks (Wen et al., J Clin Oncol 2023)."
    )


def _resolve_confirmations_rano2(assessments: list[TimepointAssessment]) -> None:
    """Confirm a response at ≥4 weeks, and imaging progression only inside 12 weeks.

    Wen 2023: inside 12 weeks, confirmation is an additional ≥25% increase in area
    compared with the scan on which progression was first measured. The date of
    progression stays on that earlier scan. A later scan that does not show that
    increase is not confirmation. Outside 12 weeks, confirmation is not required.
    """
    for index, assessment in enumerate(assessments):
        later = [
            other
            for other in assessments[index + 1 :]
            if not other.pre_baseline
            and (other.study_date - assessment.study_date).days >= RANO2_SUSTAINED_DAYS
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

        if not assessment.imaging_confirmation_pending:
            continue
        if not later:
            continue
        confirmer = later[0]
        if (
            assessment.spd_mm2 is None
            or confirmer.spd_mm2 is None
            or assessment.spd_mm2 <= 0
        ):
            assessment.reasons.append(
                "Confirmation inside 12 weeks needs an additional 25% increase in "
                "the entered sum of products compared with this scan (Wen et al., "
                "J Clin Oncol 2023). A measurement is missing or the earlier sum is "
                "zero, so that increase is unavailable. This study is not called "
                "progression and is not called pseudoprogression."
            )
            continue
        additional = _percent(confirmer.spd_mm2, assessment.spd_mm2)
        required = (RANO2_PROGRESSION_INCREASE_FROM_NADIR - 1) * 100
        if (
            additional is not None
            and confirmer.spd_mm2 >= assessment.spd_mm2 * RANO2_PROGRESSION_INCREASE_FROM_NADIR
        ):
            assessment.confirmed = True
            assessment.category = "PD"
            assessment.provisional_category = None
            assessment.reasons.append(
                "Confirmed as progression by the study on "
                f"{confirmer.study_date.isoformat()}, which is an additional "
                f"{additional:+.1f}% against this scan and reaches the further 25% "
                "increase RANO 2.0 requires inside 12 weeks of radiotherapy. The "
                "date of progression stays on this scan (Wen et al., J Clin Oncol 2023)."
            )
        else:
            assessment.pseudoprogression = True
            assessment.confirmed = False
            shown = "unavailable" if additional is None else f"{additional:+.1f}%"
            assessment.reasons.append(
                "The study on "
                f"{confirmer.study_date.isoformat()} does not show an additional "
                f"{required:.0f}% increase against this scan ({shown}), so this "
                "imaging change is not confirmed as progression. It is recorded as "
                "pseudoprogression. A new lesion that was not included in the "
                "entered sum is not confirmed from the checkbox alone."
            )
