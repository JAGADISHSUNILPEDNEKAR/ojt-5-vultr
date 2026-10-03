"""Reconciling a recorded pathology result against what the models predicted.

This module compares and never corrects. A model's grade stays exactly what the
model produced; nothing here rewrites an output, and no imaging prediction is
treated as evidence about the pathology or the reverse.

Three statements it can make that imaging alone cannot:

1. **Whether the grade model's cohort premise holds.** The grade ensemble was
   developed on adult diffuse glioma and has no tumour-type gate, so every grade
   it reports rests on a premise this application could not check. A recorded
   tumour family checks it — and can refute it.

2. **Whether the model's grade group matches the pathologist's grade.** The model
   reports a group ("4" or "2-3") because it cannot separate grade 2 from grade 3,
   so agreement is evaluated against the group, not against a single number.

3. **Whether the integrated diagnosis is complete.** WHO CNS 2021 grading of
   diffuse glioma is molecularly defined: without IDH status a diffuse-glioma
   grade is not a WHO CNS 2021 integrated diagnosis, whoever assigned it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Families for which the grade model's premise holds, is refuted, or is unknown.
PREMISE_HOLDS = "adult_diffuse_glioma"
PREMISE_UNKNOWN = {"unknown", "other"}

# A marker nobody looked at is not a marker that came back negative.
ABSENT_MARKER_STATES = frozenset({"not_tested", "unknown"})

AgreementState = str  # "agrees" | "disagrees" | "out_of_model_range" | "not_comparable"
PremiseState = str  # "holds" | "refuted" | "unknown"


@dataclass
class GradeReconciliation:
    """How a recorded grade compares with a predicted grade group."""

    agreement: AgreementState
    pathology_grade: int | None = None
    model_grade_group: str | None = None
    # True when the model named a higher grade than the pathologist did, false
    # when lower; None when they agree or cannot be compared.
    model_overcalled: bool | None = None
    detail: str = ""


@dataclass
class CohortPremiseCheck:
    """Whether the grade model's adult-diffuse-glioma premise holds here."""

    state: PremiseState
    recorded_family: str = "unknown"
    detail: str = ""


@dataclass
class PathologyReconciliation:
    """Everything a recorded pathology result lets this application say."""

    has_pathology: bool
    grade: GradeReconciliation | None = None
    cohort_premise: CohortPremiseCheck | None = None
    # Markers that WHO CNS 2021 needs for this family and that were not recorded.
    missing_for_integrated_diagnosis: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def check_cohort_premise(tumour_family: str) -> CohortPremiseCheck:
    """Does the grade model's cohort premise hold for this tumour?"""
    if tumour_family == PREMISE_HOLDS:
        return CohortPremiseCheck(
            state="holds",
            recorded_family=tumour_family,
            detail=(
                "The recorded pathology is an adult diffuse glioma, which is the "
                "cohort the grade model was developed and evaluated on. Its grade "
                "no longer rests on an unchecked premise — though the model's own "
                "limits, including a specificity of 0.474 on the grade 2-3 group, "
                "are unchanged by this."
            ),
        )

    if tumour_family in PREMISE_UNKNOWN:
        return CohortPremiseCheck(
            state="unknown",
            recorded_family=tumour_family,
            detail=(
                "The recorded pathology does not say which tumour family this is, so "
                "the grade model's premise — that the study is an adult diffuse "
                "glioma — remains unchecked, exactly as it is without any pathology."
            ),
        )

    return CohortPremiseCheck(
        state="refuted",
        recorded_family=tumour_family,
        detail=(
            f"The recorded pathology is {tumour_family.replace('_', ' ')}, which is "
            "not an adult diffuse glioma. The grade model has no tumour-type gate, "
            "so it graded this study anyway, but its premise does not hold here and "
            "its grade should not be read as a WHO CNS grade for this tumour. The "
            "derived benign/malignant statement rests on the same premise and fails "
            "with it."
        ),
    )


def reconcile_grade(
    pathology_grade: int | None, model_grade_group: str | None
) -> GradeReconciliation:
    """Compare a pathologist's grade with the model's grade group."""
    if pathology_grade is None or model_grade_group is None:
        missing = "no grade was recorded" if pathology_grade is None else "no model grade exists"
        return GradeReconciliation(
            agreement="not_comparable",
            pathology_grade=pathology_grade,
            model_grade_group=model_grade_group,
            detail=f"No comparison is possible because {missing} for this subject.",
        )

    # The model reports a group because it cannot separate grade 2 from grade 3;
    # agreement is evaluated against the group, never against a single number.
    if model_grade_group == "4":
        model_grades = {4}
    elif model_grade_group == "2-3":
        model_grades = {2, 3}
    else:
        return GradeReconciliation(
            agreement="not_comparable",
            pathology_grade=pathology_grade,
            model_grade_group=model_grade_group,
            detail=(
                f"The stored model grade group {model_grade_group!r} is not one this "
                "application recognises, so no comparison is made."
            ),
        )

    if pathology_grade not in {2, 3, 4}:
        return GradeReconciliation(
            agreement="out_of_model_range",
            pathology_grade=pathology_grade,
            model_grade_group=model_grade_group,
            detail=(
                f"The pathologist assigned grade {pathology_grade}. The grade model "
                "distinguishes only grade 4 from grade 2-3 within adult diffuse "
                "glioma, so this grade is outside the range it can express and the "
                "two are not comparable."
            ),
        )

    if pathology_grade in model_grades:
        return GradeReconciliation(
            agreement="agrees",
            pathology_grade=pathology_grade,
            model_grade_group=model_grade_group,
            detail=(
                f"The pathologist assigned grade {pathology_grade}, which falls in the "
                f"model's predicted group {model_grade_group}. Agreement on one subject "
                "is not evidence of accuracy."
            ),
        )

    overcalled = min(model_grades) > pathology_grade
    direction = (
        "a higher grade than the pathologist did"
        if overcalled
        else "a lower grade than the pathologist did"
    )
    return GradeReconciliation(
        agreement="disagrees",
        pathology_grade=pathology_grade,
        model_grade_group=model_grade_group,
        model_overcalled=overcalled,
        detail=(
            f"The pathologist assigned grade {pathology_grade} and the model predicted "
            f"group {model_grade_group}, so the model named {direction}. The pathology "
            "is the reference standard here; the model's output is left unchanged."
        ),
    )


def missing_markers(record: dict) -> list[str]:
    """Markers WHO CNS 2021 needs for this family that were not recorded.

    Only asked of a diffuse glioma: for any other family these markers are not
    what the classification turns on, and listing them would imply otherwise.
    """
    if record.get("tumour_family") != PREMISE_HOLDS:
        return []

    required = [("idh_status", "IDH1/2 mutation status")]
    missing = [
        label for key, label in required if record.get(key, "unknown") in ABSENT_MARKER_STATES
    ]

    # 1p/19q only separates oligodendroglioma from astrocytoma once IDH is mutant,
    # so it is required only then.
    if record.get("idh_status") == "mutant" and record.get(
        "codeletion_1p19q", "unknown"
    ) in ABSENT_MARKER_STATES:
        missing.append("1p/19q codeletion status (required once IDH is mutant)")

    return missing


def reconcile(record: dict | None, model_grade_group: str | None) -> PathologyReconciliation:
    """The full comparison for one subject."""
    if record is None:
        return PathologyReconciliation(
            has_pathology=False,
            notes=[
                "No pathology has been recorded for this subject. The grade model's "
                "premise that this is an adult diffuse glioma is therefore unchecked, "
                "and no molecular information is available."
            ],
        )

    premise = check_cohort_premise(record.get("tumour_family", "unknown"))
    grade = reconcile_grade(record.get("who_grade"), model_grade_group)
    missing = missing_markers(record)

    notes: list[str] = []
    if missing:
        notes.append(
            "WHO CNS 2021 grading of diffuse glioma is molecularly defined. Without "
            + ", ".join(missing)
            + ", the recorded grade is not a complete WHO CNS 2021 integrated "
            "diagnosis — whoever assigned it."
        )
    notes.append(
        "Pathology recorded here never alters a model output. This is a comparison, "
        "displayed for the reader; no prediction is rewritten by it."
    )

    return PathologyReconciliation(
        has_pathology=True,
        grade=grade,
        cohort_premise=premise,
        missing_for_integrated_diagnosis=missing,
        notes=notes,
    )
