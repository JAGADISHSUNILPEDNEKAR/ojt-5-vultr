"""Extent of resection, from the studies either side of a surgery.

Composes what the subject already holds: the surgery date comes from a treatment
event, the volumes from the nested regions of each study's result.

Three decisions shape this module.

**It reports no GTR / STR category.** Published thresholds genuinely disagree —
one volumetric study calls <0.175 cm³ residual enhancing tumour a gross total
resection, RANO Resect defines its own classes, and other series use 95 %, 98 %
or "no measurable residual". Picking one and printing a category would
manufacture agreement that the literature does not have. The percentage and the
**residual volume** are reported instead, and residual volume is what the
survival literature actually associates with outcome.

**Timing is checked, because it decides whether the number means anything.**
Extent of resection is measured on an early post-operative scan: beyond roughly
72 hours, post-surgical reactive enhancement is segmented along with residual
tumour and the measurement stops being one. This application stores dates and
not times, so day 3 spans 48 to 96 hours and is genuinely ambiguous; it is
reported as borderline rather than rounded in either direction.

**Enhancing tumour is the primary region**, because that is what extent of
resection is conventionally measured on. Core and whole tumour are reported
beside it, not instead of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

# Beyond this, post-surgical reactive enhancement confounds the measurement.
POST_OP_WINDOW_DAYS = 3
# A scan this many days after surgery is unambiguously inside 72 hours, whatever
# time of day either happened.
UNAMBIGUOUS_WINDOW_DAYS = 2

TimingState = str  # "within_window" | "borderline" | "outside_window" | "unknown"


@dataclass
class StudyVolumes:
    """One study's nested-region volumes, in cm³."""

    case_id: str
    study_date: date
    whole_tumor_cm3: float | None = None
    tumor_core_cm3: float | None = None
    enhancing_cm3: float | None = None


@dataclass
class RegionResection:
    """Extent of resection for one region."""

    key: str
    pre_op_cm3: float
    residual_cm3: float
    removed_cm3: float
    # None when the pre-operative volume is zero: there was nothing to resect, so
    # no proportion of it was removed.
    percent_removed: float | None = None


@dataclass
class ResectionAssessment:
    """What the studies either side of one surgery support saying."""

    surgery_event_id: str
    surgery_date: date
    surgery_label: str | None = None
    pre_op_case_id: str | None = None
    pre_op_date: date | None = None
    post_op_case_id: str | None = None
    post_op_date: date | None = None
    days_before_surgery: int | None = None
    days_after_surgery: int | None = None
    timing: TimingState = "unknown"
    regions: list[RegionResection] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


_NO_CATEGORY_NOTE = (
    "No gross-total / subtotal category is assigned. Published thresholds "
    "disagree — volumetric series have used <0.175 cm³ residual enhancing "
    "tumour, 95 %, 98 % and 'no measurable residual' — so the percentage and the "
    "residual volume are reported instead. Residual volume is what the survival "
    "literature associates with outcome."
)

_AUTOMATED_NOTE = (
    "Volumes come from this application's automated segmentation of two "
    "independently segmented studies, which are not co-registered. Blood "
    "products and post-surgical enhancement at the resection margin can be "
    "segmented as tumour, which inflates the residual volume."
)


def _timing(days_after: int) -> TimingState:
    if days_after < 0:
        return "unknown"
    if days_after <= UNAMBIGUOUS_WINDOW_DAYS:
        return "within_window"
    if days_after == POST_OP_WINDOW_DAYS:
        return "borderline"
    return "outside_window"


def _region(key: str, pre: float | None, post: float | None) -> RegionResection | None:
    if pre is None or post is None:
        return None
    removed = pre - post
    # A percentage of nothing is undefined, not 100 %.
    percent = round(removed / pre * 100.0, 2) if pre > 0 else None
    return RegionResection(
        key=key,
        pre_op_cm3=round(pre, 4),
        residual_cm3=round(post, 4),
        removed_cm3=round(removed, 4),
        percent_removed=percent,
    )


def assess_resection(
    *,
    surgery_event_id: str,
    surgery_date: date,
    surgery_label: str | None,
    studies: list[StudyVolumes],
) -> ResectionAssessment:
    """Extent of resection across one surgery.

    The pre-operative study is the latest dated study **before** the surgery, and
    the post-operative study the earliest dated study **after** it. A study on
    the day of surgery is treated as post-operative, because an operative-day
    scan that shows the resection cavity is the one worth comparing against.
    """
    assessment = ResectionAssessment(
        surgery_event_id=surgery_event_id,
        surgery_date=surgery_date,
        surgery_label=surgery_label,
    )

    before = [s for s in studies if s.study_date < surgery_date]
    after = [s for s in studies if s.study_date >= surgery_date]

    pre_op = max(before, key=lambda s: s.study_date, default=None)
    post_op = min(after, key=lambda s: s.study_date, default=None)

    if pre_op is None or post_op is None:
        missing = []
        if pre_op is None:
            missing.append("no dated study before the surgery")
        if post_op is None:
            missing.append("no dated study after it")
        assessment.reasons.append(
            "Extent of resection cannot be measured because there is "
            + " and ".join(missing)
            + "."
        )
        return assessment

    assessment.pre_op_case_id = pre_op.case_id
    assessment.pre_op_date = pre_op.study_date
    assessment.post_op_case_id = post_op.case_id
    assessment.post_op_date = post_op.study_date
    assessment.days_before_surgery = (surgery_date - pre_op.study_date).days
    days_after = (post_op.study_date - surgery_date).days
    assessment.days_after_surgery = days_after
    assessment.timing = _timing(days_after)

    for key, pre_value, post_value in (
        ("ET", pre_op.enhancing_cm3, post_op.enhancing_cm3),
        ("TC", pre_op.tumor_core_cm3, post_op.tumor_core_cm3),
        ("WT", pre_op.whole_tumor_cm3, post_op.whole_tumor_cm3),
    ):
        region = _region(key, pre_value, post_value)
        if region is not None:
            assessment.regions.append(region)

    if not assessment.regions:
        assessment.reasons.append(
            "Neither study has volumes for any region, so nothing can be compared."
        )
        return assessment

    if assessment.timing == "within_window":
        assessment.reasons.append(
            f"The post-operative study is {days_after} "
            f"{'day' if days_after == 1 else 'days'} after the surgery, inside the "
            "72-hour window in which post-surgical reactive enhancement does not yet "
            "confound the measurement."
        )
    elif assessment.timing == "borderline":
        assessment.reasons.append(
            "The post-operative study is 3 days after the surgery. This application "
            "stores dates and not times, so that is somewhere between 48 and 96 "
            "hours — it may fall outside the 72-hour window, and whether the "
            "measurement is confounded cannot be settled from the dates alone."
        )
    elif assessment.timing == "outside_window":
        assessment.reasons.append(
            f"The post-operative study is {days_after} days after the surgery, well "
            "beyond the 72-hour window. Post-surgical reactive enhancement is "
            "expected by then and is segmented along with any residual tumour, so "
            "this is not a reliable extent of resection."
        )
    else:
        assessment.reasons.append(
            "The post-operative study's date does not sit after the surgery, so the "
            "two cannot be compared as before and after."
        )

    assessment.reasons.append(_NO_CATEGORY_NOTE)
    assessment.reasons.append(_AUTOMATED_NOTE)
    return assessment


def assess_all(
    surgeries: list[tuple[str, date, str | None]],
    studies: list[StudyVolumes],
) -> list[ResectionAssessment]:
    """One assessment per surgery, earliest first."""
    return [
        assess_resection(
            surgery_event_id=event_id,
            surgery_date=surgery_date,
            surgery_label=label,
            studies=studies,
        )
        for event_id, surgery_date, label in sorted(surgeries, key=lambda s: s[1])
    ]
