"""RANO-LGG, as a calculator over reader-entered T2/FLAIR criteria.

This is a separate criteria set from RANO 2010 and from RANO 2.0. It does not
read `rano_assessments` or `rano_2_assessments`, and it does not read the WHO
grade. The measurement is the product of perpendicular diameters a reader
entered for the T2/FLAIR target lesion. The stored `NE` measurement is not an
input.

Source. van den Bent MJ, Wefel JS, Schiff D, et al. Response assessment in
neuro-oncology (a report of the RANO group): assessment of outcome in trials
of diffuse low-grade gliomas. *Lancet Oncol.* 2011;12(6):583-593.
doi:10.1016/S1470-2045(11)70057-2.

The Lancet table is not available as open full text here. The thresholds below
are those reproduced with permission from that paper in Chukwueke UN, Wen PY.
*CNS Oncol.* 2019;8(1):CNS28. Table 3. doi:10.2217/cns-2018-0007, and the
comparison point and steroid condition restated by Kim MM, Lawrence TS, Cao Y.
*Semin Radiat Oncol.* 2015;25(3):172-180. Table 1, which cites van den Bent
2011. The minor-response bounds follow van den Bent MJ, et al. *Neuro-Oncology.*
2025. doi:10.1093/neuonc/noaf173: at least 25% and less than 50%.

This is a supported subset. Rules that publication states and this data model
cannot represent stay unsupported, and the affected category is not asserted.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from app.services.rano import T2_FLAIR_CAVEAT, TimepointAssessment

CRITERIA_VERSION_RANO_LGG = "RANO-LGG (2011)"

# Chukwueke & Wen 2019 Table 3, from van den Bent 2011: ≥50% decrease.
PARTIAL_RESPONSE_REMAINING = 0.50
# At least 25% and less than 50% decrease. Exactly 50% is a partial response.
# Exactly 25% is a minor response: stable disease in the same table is a
# decrease of less than 25%.
MINOR_RESPONSE_REMAINING = 0.75
# Kim 2015 Table 1, citing van den Bent 2011: ≥25% increase from baseline or
# best response, on a stable or increasing corticosteroid dose.
PROGRESSION_INCREASE = 1.25
# Partial response is sustained for at least 4 weeks. Four weeks is 28 days.
# The reproduced table states that duration for partial response only.
PARTIAL_RESPONSE_SUSTAINED_DAYS = 28

MEASUREMENT_BASIS = "reader_entered_t2_flair_product"

RANO_LGG_CALCULATOR_NOTE = (
    "This applies a supported subset of RANO-LGG (van den Bent et al., "
    "Lancet Oncol 2011) to criteria a reader entered. It produces no "
    "measurement and no prediction. The T2/FLAIR product of perpendicular "
    "diameters is entered by the reader. The stored NE measurement is not a "
    "RANO-LGG target-lesion product and is not used. "
    + T2_FLAIR_CAVEAT
    + " Studies without an acquisition date are excluded, because a response "
    "category describes a change over time. The model's WHO grade does not "
    "select this criteria set."
)

RANO_LGG_LIMITATIONS: tuple[str, ...] = (
    "This is a subset of RANO-LGG (van den Bent et al., Lancet Oncology "
    "2011;12(6):583-593, doi:10.1016/S1470-2045(11)70057-2). It is not complete "
    "compliance with that standard. The Lancet table was applied from the "
    "reproduction published with permission from that paper (Chukwueke and Wen, "
    "CNS Oncology 2019, Table 3) and from Kim et al., Seminars in Radiation "
    "Oncology 2015, Table 1, which cites the 2011 paper.",
    "The measurement is the reader-entered product of perpendicular diameters "
    "of the T2/FLAIR target lesion. The stored NE measurement, the union of "
    "BraTS labels {1, 2}, is not that product and is not used. "
    + T2_FLAIR_CAVEAT,
    "A physiologic corticosteroid replacement dose is not distinguished from "
    "any dose above zero. Complete response requires a recorded dose of zero.",
    "Whether new T2/FLAIR signal is radiation effect is the reader's judgement. "
    "The radiation field is not known, and there is no automatic "
    "post-radiotherapy window.",
    "Failure to return for evaluation, death, and attribution of deterioration "
    "to a comorbid event are not represented. Clinical status is the entered "
    "value.",
    "KPS, cognition, seizure control, and patient-reported outcomes are not "
    "represented.",
    "Volumetric thresholds and growth-rate kinetics are not applied. A numeric "
    "minimum diameter is not enforced; the reader marks the lesion measurable "
    "or not.",
    "Minor response has no duration in the reproduced 2011 table, and none is "
    "applied. The four-week requirement is applied to partial response only. "
    "Complete response has no four-week requirement in that table, and none is "
    "applied.",
    "iRANO is not implemented. The model's WHO grade does not select this "
    "criteria set.",
)

_AUTOMATED = (
    "The entered product is marked as an automated mask extent. RANO-LGG "
    "requires a reader-selected T2/FLAIR target lesion and reader-drawn "
    "perpendicular diameters. The stored NE measurement is not that product "
    "and was not used, so no category was calculated. " + T2_FLAIR_CAVEAT
)

_NOT_THIS_VERSION = (
    "This row is stored under a different criteria version. It was not "
    "recategorised under RANO-LGG (2011)."
)


@dataclass(frozen=True)
class RanoLggTimepointInput:
    """Reader inputs for one study under RANO-LGG. Nothing here is inferred."""

    case_id: str
    study_date: date
    criteria_version: str = CRITERIA_VERSION_RANO_LGG
    # Product of perpendicular diameters of the T2/FLAIR target lesion, mm².
    # None means not entered. Zero is an entered zero.
    t2_flair_spd_mm2: float | None = None
    measurement_source: str = "reader_entered"
    measurable_disease: bool = True
    new_lesion: bool = False
    new_or_increased_enhancement: bool = False
    unequivocal_nonmeasurable_progression: bool = False
    # None: not recorded. True: residual enhancement remains. False: the reader
    # confirms enhancement is absent or resolved.
    residual_enhancement: bool | None = None
    steroid_dose_mg: float | None = None
    clinical_status: str = "stable"
    timepoint_label: str | None = None


def assess_series_rano_lgg(
    timepoints: list[RanoLggTimepointInput],
) -> list[TimepointAssessment]:
    """Assess one RANO-LGG series. Does not apply RANO 2010 or RANO 2.0."""
    ordered = sorted(timepoints, key=lambda point: point.study_date)
    if not ordered:
        return []

    baseline_index = _baseline_index(ordered)
    drafts: list[_Draft] = []
    for index, point in enumerate(ordered):
        if point.criteria_version != CRITERIA_VERSION_RANO_LGG:
            drafts.append(_Draft(_foreign(point), meets_partial=False))
            continue
        if point.measurement_source == "automated_extent":
            drafts.append(_Draft(_automated(point), meets_partial=False))
            continue
        if baseline_index is None:
            drafts.append(_Draft(_no_reference(point, is_baseline=False), meets_partial=False))
            continue
        if index == baseline_index:
            drafts.append(_Draft(_baseline(point), meets_partial=False))
            continue
        if index < baseline_index:
            drafts.append(_Draft(_before_baseline(point), meets_partial=False))
            continue
        baseline = ordered[baseline_index]
        nadir_spd, nadir_dose, nadir_date = _nadir(ordered, baseline_index, index)
        drafts.append(
            _follow_up(point, baseline, nadir_spd, nadir_dose, nadir_date)
        )

    _confirm_partial_responses(drafts)
    return [draft.assessment for draft in drafts]


@dataclass
class _Draft:
    assessment: TimepointAssessment
    meets_partial: bool


def _baseline_index(ordered: list[RanoLggTimepointInput]) -> int | None:
    """First reader-entered row under this version.

    An automated extent is not a baseline. A later complete measurement does
    not replace an earlier reader-entered row whose product is missing: that
    earlier row is the baseline, and the missing product stays missing.
    """
    for index, point in enumerate(ordered):
        if point.criteria_version != CRITERIA_VERSION_RANO_LGG:
            continue
        if point.measurement_source == "automated_extent":
            continue
        return index
    return None


def _usable(point: RanoLggTimepointInput) -> bool:
    return (
        point.criteria_version == CRITERIA_VERSION_RANO_LGG
        and point.measurement_source == "reader_entered"
        and point.measurable_disease
        and point.t2_flair_spd_mm2 is not None
    )


def _shell(point: RanoLggTimepointInput, **overrides: object) -> TimepointAssessment:
    assessment = TimepointAssessment(
        case_id=point.case_id,
        study_date=point.study_date,
        timepoint_label=point.timepoint_label,
        category="not_evaluable",
        spd_mm2=point.t2_flair_spd_mm2,
        measurement_source=point.measurement_source,
        criteria_version=point.criteria_version or CRITERIA_VERSION_RANO_LGG,
        measurement_basis=MEASUREMENT_BASIS,
    )
    for key, value in overrides.items():
        setattr(assessment, key, value)
    return assessment


def _foreign(point: RanoLggTimepointInput) -> TimepointAssessment:
    assessment = _shell(point)
    assessment.reasons.append(_NOT_THIS_VERSION)
    return assessment


def _automated(point: RanoLggTimepointInput) -> TimepointAssessment:
    assessment = _shell(point)
    assessment.reasons.append(_AUTOMATED)
    return assessment


def _no_reference(point: RanoLggTimepointInput, *, is_baseline: bool) -> TimepointAssessment:
    assessment = _shell(point, is_baseline=is_baseline)
    assessment.reasons.append(
        "No reader-entered RANO-LGG baseline is available, so no category was "
        "calculated. A missing measurement was not treated as zero."
    )
    return assessment


def _before_baseline(point: RanoLggTimepointInput) -> TimepointAssessment:
    assessment = _shell(point)
    assessment.reasons.append(
        "This study is not the RANO-LGG baseline and is not compared. An "
        "automated extent earlier in the series was not used as the baseline."
    )
    return assessment


def _baseline(point: RanoLggTimepointInput) -> TimepointAssessment:
    assessment = _shell(
        point,
        is_baseline=True,
        baseline_spd_mm2=point.t2_flair_spd_mm2,
        nadir_spd_mm2=point.t2_flair_spd_mm2,
        nadir_date=point.study_date,
        days_since_baseline=0,
    )
    assessment.reasons.append(
        "This is the baseline for RANO-LGG. A response category describes a "
        "change from the baseline scan, so the baseline itself is not a "
        "response (van den Bent et al., Lancet Oncol 2011)."
    )
    if point.t2_flair_spd_mm2 is None:
        assessment.reasons.append(
            "No reader-entered T2/FLAIR product was recorded. A missing "
            "measurement is not zero, so later percentage changes cannot be "
            "calculated."
        )
    elif not point.measurable_disease:
        assessment.reasons.append(
            "The reader recorded the T2/FLAIR lesion as not measurable. "
            "Percentage change is not calculated from this baseline."
        )
    else:
        assessment.reasons.append(
            "Reader-entered T2/FLAIR product of perpendicular diameters "
            f"({point.t2_flair_spd_mm2:g} mm²). This is not the automated NE "
            "measurement. " + T2_FLAIR_CAVEAT
        )
    return assessment


def _nadir(
    ordered: list[RanoLggTimepointInput], baseline_index: int, current_index: int
) -> tuple[float | None, float | None, date | None]:
    """Smallest prior reader-entered product, baseline or best response."""
    chosen_spd: float | None = None
    chosen_dose: float | None = None
    chosen_date: date | None = None
    for point in ordered[baseline_index:current_index]:
        if not _usable(point) or point.t2_flair_spd_mm2 is None:
            continue
        if chosen_spd is None or point.t2_flair_spd_mm2 < chosen_spd:
            chosen_spd = point.t2_flair_spd_mm2
            chosen_dose = point.steroid_dose_mg
            chosen_date = point.study_date
    return chosen_spd, chosen_dose, chosen_date


def _follow_up(
    point: RanoLggTimepointInput,
    baseline: RanoLggTimepointInput,
    nadir_spd: float | None,
    nadir_dose: float | None,
    nadir_date: date | None,
) -> _Draft:
    assessment = _shell(
        point,
        baseline_spd_mm2=baseline.t2_flair_spd_mm2,
        nadir_spd_mm2=nadir_spd,
        nadir_date=nadir_date,
        days_since_baseline=(point.study_date - baseline.study_date).days,
    )
    if baseline.t2_flair_spd_mm2 is not None and point.t2_flair_spd_mm2 is not None:
        assessment.percent_change_from_baseline = _percent(
            point.t2_flair_spd_mm2, baseline.t2_flair_spd_mm2
        )
    if nadir_spd is not None and point.t2_flair_spd_mm2 is not None:
        assessment.percent_change_from_nadir = _percent(point.t2_flair_spd_mm2, nadir_spd)

    progression = _progression_reasons(point, nadir_spd, nadir_dose, nadir_date)
    if progression.category == "PD":
        assessment.category = "PD"
        assessment.reasons.extend(progression.reasons)
        return _Draft(assessment, meets_partial=False)
    if progression.category == "not_evaluable" and progression.blocks:
        assessment.category = "not_evaluable"
        assessment.provisional_category = progression.provisional
        assessment.reasons.extend(progression.reasons)
        return _Draft(assessment, meets_partial=False)

    assessment.reasons.extend(progression.reasons)

    if not point.measurable_disease or not baseline.measurable_disease:
        _nonmeasurable(assessment, point, baseline)
        return _Draft(assessment, meets_partial=False)
    if point.t2_flair_spd_mm2 is None or baseline.t2_flair_spd_mm2 is None:
        assessment.reasons.append(
            "A reader-entered T2/FLAIR product is missing. A missing "
            "measurement is not zero, so no percentage category was calculated."
        )
        return _Draft(assessment, meets_partial=False)
    if baseline.t2_flair_spd_mm2 <= 0:
        assessment.reasons.append(
            "The baseline T2/FLAIR product is zero. A percentage change from "
            "zero is undefined and was not treated as a response or as "
            "progression."
        )
        return _Draft(assessment, meets_partial=False)

    return _response_or_stable(
        assessment,
        point,
        baseline,
        withheld_size_increase=progression.withheld_size_increase,
    )


def _response_or_stable(
    assessment: TimepointAssessment,
    point: RanoLggTimepointInput,
    baseline: RanoLggTimepointInput,
    *,
    withheld_size_increase: bool,
) -> _Draft:
    current = point.t2_flair_spd_mm2
    reference = baseline.t2_flair_spd_mm2
    assert current is not None and reference is not None
    steroid = _steroid_versus_baseline(point, baseline)
    clinically_ok = point.clinical_status in {"stable", "improved"}

    if current == 0 and _complete_response_ready(point, steroid, clinically_ok):
        assessment.category = "CR"
        assessment.reasons.append(
            "The reader-entered T2/FLAIR product is zero, no new lesion and no "
            "new or increased enhancement were recorded, the reader confirmed "
            "that residual enhancement is absent, the recorded corticosteroid "
            "dose is zero, and clinical status is stable or improved. Complete "
            "response in the reproduced RANO-LGG table does not add a four-week "
            "requirement, so none was applied. A physiologic replacement dose "
            "above zero is not distinguished and was not treated as off "
            "corticosteroids."
        )
        return _Draft(assessment, meets_partial=False)

    if current <= reference * PARTIAL_RESPONSE_REMAINING:
        if current == 0 and point.residual_enhancement is not False:
            assessment.reasons.append(
                "Complete response was not called. The reproduced criteria "
                "require enhancement to have resolved when it had been present, "
                "and residual enhancement was not recorded as absent."
            )
        elif current == 0 and point.steroid_dose_mg != 0:
            assessment.reasons.append(
                "Complete response was not called. It requires a recorded "
                "corticosteroid dose of zero. A dose above zero is not treated "
                "as a physiologic replacement dose."
            )
        if steroid == "missing" or not clinically_ok:
            assessment.category = "not_evaluable"
            assessment.provisional_category = "PR"
            assessment.confirmation_required = True
            assessment.reasons.append(
                "The T2/FLAIR product is at least 50% below baseline, which is "
                "the partial-response threshold. "
                + (
                    "No corticosteroid dose was recorded. A missing dose is not "
                    "zero and is not treated as stable."
                    if steroid == "missing"
                    else "Clinical status was not recorded as stable or improved."
                )
            )
            return _Draft(assessment, meets_partial=False)
        if steroid == "increased":
            assessment.reasons.append(
                "The T2/FLAIR product is at least 50% below baseline, but the "
                "corticosteroid dose is higher than at baseline. Partial "
                "response requires the same or a lower dose, so partial "
                "response was not called."
            )
            return _Draft(assessment, meets_partial=False)
        assessment.category = "PR"
        assessment.confirmation_required = True
        assessment.reasons.append(
            "The reader-entered T2/FLAIR product is at least 50% below "
            "baseline, on a corticosteroid dose that is the same or lower, "
            "with clinical status stable or improved, and without a new lesion "
            "or new or increased enhancement. Partial response must be "
            "sustained for at least 4 weeks."
        )
        return _Draft(assessment, meets_partial=True)

    if current <= reference * MINOR_RESPONSE_REMAINING:
        return _Draft(
            _minor_or_blocked(assessment, point, steroid, clinically_ok),
            meets_partial=False,
        )

    return _Draft(
        _stable_or_blocked(
            assessment,
            steroid,
            clinically_ok,
            withheld_size_increase=withheld_size_increase,
        ),
        meets_partial=False,
    )


def _complete_response_ready(
    point: RanoLggTimepointInput, steroid: str, clinically_ok: bool
) -> bool:
    # "Off corticosteroids" is the current recorded dose, not a comparison with
    # baseline. `steroid` is unused on purpose: a missing baseline dose does not
    # turn a recorded zero into a missing dose.
    del steroid
    return (
        clinically_ok
        and point.steroid_dose_mg == 0
        and point.residual_enhancement is False
        and not point.new_lesion
        and not point.new_or_increased_enhancement
    )


def _minor_or_blocked(
    assessment: TimepointAssessment,
    point: RanoLggTimepointInput,
    steroid: str,
    clinically_ok: bool,
) -> TimepointAssessment:
    if steroid == "missing" or not clinically_ok or steroid == "increased":
        assessment.category = "not_evaluable"
        if steroid != "increased" and clinically_ok:
            assessment.provisional_category = "MR"
        assessment.reasons.append(
            "The T2/FLAIR product decreased by at least 25% and less than 50% "
            "from baseline, which is the minor-response range. "
            + _response_gate_reason(steroid, clinically_ok, "Minor response")
        )
        return assessment
    if point.new_lesion or point.new_or_increased_enhancement:
        assessment.category = "PD"
        return assessment
    assessment.category = "MR"
    assessment.reasons.append(
        "The reader-entered T2/FLAIR product decreased by at least 25% and "
        "less than 50% from baseline, on a corticosteroid dose that is the "
        "same or lower, with clinical status stable or improved, and without "
        "a new lesion or new or increased enhancement. The reproduced RANO-LGG "
        "table does not require a duration for minor response, so none was "
        "applied (van den Bent et al., Lancet Oncol 2011; van den Bent et al., "
        "Neuro-Oncology 2025, doi:10.1093/neuonc/noaf173)."
    )
    return assessment


def _stable_or_blocked(
    assessment: TimepointAssessment,
    steroid: str,
    clinically_ok: bool,
    *,
    withheld_size_increase: bool,
) -> TimepointAssessment:
    change = assessment.percent_change_from_baseline
    if withheld_size_increase:
        assessment.category = "not_evaluable"
        assessment.reasons.append(
            "The product increased by at least 25% from baseline or best "
            "response. That increase was not called progression because the "
            "corticosteroid dose was lower than at the reference scan. Stable "
            "disease requires an increase of less than 25%, so stable disease "
            "was not called either."
        )
        return assessment
    if steroid == "same_or_lower" and clinically_ok:
        assessment.category = "SD"
        assessment.reasons.append(
            "The reader-entered T2/FLAIR product does not meet complete "
            "response, partial response, minor response, or progression. "
            "Corticosteroid dose is the same or lower than baseline and "
            "clinical status is stable or improved."
        )
        return assessment
    assessment.category = "not_evaluable"
    assessment.reasons.append(
        "The T2/FLAIR product does not meet a response or progression "
        f"threshold{'' if change is None else f' ({change:g}% from baseline)'}. "
        + _response_gate_reason(steroid, clinically_ok, "Stable disease")
    )
    return assessment


def _nonmeasurable(
    assessment: TimepointAssessment,
    point: RanoLggTimepointInput,
    baseline: RanoLggTimepointInput,
) -> None:
    steroid = _steroid_versus_baseline(point, baseline)
    clinically_ok = point.clinical_status in {"stable", "improved"}
    assessment.reasons.append(
        "Measurable T2/FLAIR disease was not recorded. Percentage thresholds "
        "are not applied. The entered product, if any, was not used as a "
        "target-lesion measurement."
    )
    if point.unequivocal_nonmeasurable_progression:
        assessment.category = "PD"
        assessment.reasons.append(
            "The reader recorded unequivocal progression of non-measurable "
            "disease. That entered finding is progression."
        )
        return
    if steroid == "same_or_lower" and clinically_ok:
        assessment.category = "SD"
        assessment.reasons.append(
            "No new lesion, no new or increased enhancement, and no "
            "unequivocal progression of non-measurable disease were recorded. "
            "Corticosteroid dose is the same or lower than baseline and "
            "clinical status is stable or improved, so this is stable disease "
            "rather than a measured response."
        )
        return
    assessment.category = "not_evaluable"
    assessment.reasons.append(
        _response_gate_reason(steroid, clinically_ok, "Stable disease")
    )


@dataclass
class _Progression:
    category: str | None = None
    provisional: str | None = None
    reasons: list[str] | None = None
    blocks: bool = False
    withheld_size_increase: bool = False

    def __post_init__(self) -> None:
        if self.reasons is None:
            self.reasons = []


def _progression_reasons(
    point: RanoLggTimepointInput,
    nadir_spd: float | None,
    nadir_dose: float | None,
    nadir_date: date | None,
) -> _Progression:
    result = _Progression()
    reasons = result.reasons
    assert reasons is not None
    if point.new_lesion:
        result.category = "PD"
        reasons.append(
            "A new lesion was recorded. RANO-LGG counts a new lesion as "
            "progression. This calculator does not know the radiation field; "
            "the reader did not attribute this lesion to radiation effect."
        )
    if point.new_or_increased_enhancement:
        result.category = "PD"
        reasons.append(
            "New or increased contrast enhancement was recorded. The "
            "reproduced RANO-LGG criteria count that as progression "
            "(radiological evidence of malignant transformation)."
        )
    if point.clinical_status == "worse":
        result.category = "PD"
        reasons.append(
            "Clinical deterioration was recorded. RANO-LGG counts clear "
            "clinical deterioration as progression. Attribution to a comorbid "
            "event is the reader's judgement and was taken as entered. A "
            "decrease in corticosteroid dose was not itself treated as "
            "deterioration."
        )
    if point.unequivocal_nonmeasurable_progression and point.measurable_disease:
        result.category = "PD"
        reasons.append(
            "The reader recorded unequivocal progression of non-measurable "
            "disease."
        )
    if result.category == "PD":
        return result

    if (
        not point.measurable_disease
        or point.t2_flair_spd_mm2 is None
        or nadir_spd is None
    ):
        return result
    if nadir_spd <= 0:
        reasons.append(
            "A percentage increase from a zero T2/FLAIR product is undefined "
            "and was not called progression. Reappearance was not treated as "
            "a new lesion unless the reader recorded one."
        )
        return result
    if point.t2_flair_spd_mm2 < nadir_spd * PROGRESSION_INCREASE:
        return result

    compared = nadir_date.isoformat() if hasattr(nadir_date, "isoformat") else "the nadir"
    if point.steroid_dose_mg is None or nadir_dose is None:
        result.category = "not_evaluable"
        result.provisional = "PD"
        result.blocks = True
        reasons.append(
            "The reader-entered T2/FLAIR product is at least 25% above the "
            f"smallest prior product ({compared}). Progression on size requires "
            "a stable or increasing corticosteroid dose. A missing dose is not "
            "zero and is not treated as stable, so progression was not called."
        )
        return result
    if point.steroid_dose_mg < nadir_dose:
        result.withheld_size_increase = True
        reasons.append(
            "The reader-entered T2/FLAIR product is at least 25% above the "
            f"smallest prior product ({compared}), but the corticosteroid dose "
            "is lower than the dose at that scan. The reproduced criteria "
            "require a stable or increasing dose before that increase is "
            "called progression, so it was not."
        )
        return result
    result.category = "PD"
    reasons.append(
        "The reader-entered T2/FLAIR product is at least 25% above the "
        f"smallest prior product (baseline or best response, {compared}), on "
        "a stable or increasing corticosteroid dose."
    )
    return result


def _steroid_versus_baseline(
    point: RanoLggTimepointInput, baseline: RanoLggTimepointInput
) -> str:
    if point.steroid_dose_mg is None or baseline.steroid_dose_mg is None:
        return "missing"
    if point.steroid_dose_mg > baseline.steroid_dose_mg:
        return "increased"
    return "same_or_lower"


def _response_gate_reason(steroid: str, clinically_ok: bool, category_name: str) -> str:
    if steroid == "missing":
        return (
            f"{category_name} requires a corticosteroid dose that is the same "
            "or lower than baseline. No dose was recorded. A missing dose is "
            "not zero and is not treated as stable."
        )
    if steroid == "increased":
        return (
            f"The corticosteroid dose is higher than at baseline. {category_name} "
            "requires the same or a lower dose. An increase in corticosteroids "
            "alone is not progression."
        )
    if not clinically_ok:
        return "Clinical status was not recorded as stable or improved."
    return f"{category_name} could not be confirmed from the entered criteria."


def _confirm_partial_responses(drafts: list[_Draft]) -> None:
    """Partial response must still be present at least 28 days later.

    Resolved from the end of the series so a later provisional partial
    response can confirm an earlier one. Minor response and complete response
    are not passed through this rule.
    """
    for index in range(len(drafts) - 1, -1, -1):
        draft = drafts[index]
        if not draft.meets_partial:
            continue
        assessment = draft.assessment
        later = [
            other.assessment
            for other in drafts[index + 1 :]
            if (other.assessment.study_date - assessment.study_date).days
            >= PARTIAL_RESPONSE_SUSTAINED_DAYS
        ]
        if not later:
            assessment.category = "not_evaluable"
            assessment.provisional_category = "PR"
            assessment.confirmation_required = True
            assessment.confirmed = None
            assessment.reasons.append(
                "Partial response has to be sustained for at least 4 weeks. "
                "No later study at least 28 days after this one is available, "
                "so partial response is not asserted."
            )
            continue
        confirmer = later[0]
        sustained = confirmer.category in {"PR", "CR"} or confirmer.provisional_category == "PR"
        assessment.confirmed = sustained
        if sustained:
            assessment.reasons.append(
                "Sustained on the study of "
                + confirmer.study_date.isoformat()
                + ", at least 4 weeks later."
            )
            continue
        assessment.category = "not_evaluable"
        assessment.provisional_category = None
        assessment.confirmation_required = True
        assessment.reasons.append(
            "Not sustained: the study of "
            + confirmer.study_date.isoformat()
            + " does not still show a partial or complete response. Partial "
            "response was not asserted."
        )


def _percent(current: float, reference: float) -> float | None:
    if reference <= 0:
        return None
    return round((current - reference) / reference * 100.0, 2)
