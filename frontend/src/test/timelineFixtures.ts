/**
 * Timeline fixtures.
 *
 * The caveat strings are the backend's own wording (app/services/
 * subject_service.py), because the panel must display what the backend said
 * rather than a paraphrase that could drift from it.
 */

import type {
  PathologyReconciliationResponse,
  PathologyResponse,
  RanoTimepointAssessment,
  SubjectRanoResponse,
  SubjectResponse,
  SubjectTimelineResponse,
  TimelineEntry,
} from "../types/api";

export const REGISTRATION_NOTE =
  "Volumes are compared; the images are not co-registered. Nothing in this " +
  "application aligns one study to another, so a change in volume is a change " +
  "in two independently segmented masks, not a measured change at the same " +
  "anatomical location.";

export const RESPONSE_NOTE =
  "No response category (CR / PR / SD / PD) is computed. RANO requires a " +
  "reader-chosen slice, reader-drawn perpendicular diameters and non-imaging " +
  "criteria — steroid dose, clinical status, time since radiotherapy — that " +
  "this application does not hold.";

export const FIRST_IN_SERIES_REASON =
  "This is the earliest study in the series. There is nothing before it to " +
  "compare against.";

export const UNDATED_REASON =
  "No change is stated because this study has no acquisition date. Without one " +
  "its place in the series is upload order, which is not time order, so the " +
  "direction of any change would be unverified.";

export function subject(overrides: Partial<SubjectResponse> = {}): SubjectResponse {
  return {
    subject_id: "subject-1",
    label: "SUBJ-001",
    radiotherapy_end_date: null,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    case_count: 2,
    dated_case_count: 2,
    ...overrides,
  };
}

export function entry(overrides: Partial<TimelineEntry> = {}): TimelineEntry {
  return {
    case_id: "case-baseline",
    study_date: "2026-01-10",
    timepoint_label: "baseline",
    created_at: "2026-01-10T08:00:00Z",
    ordering_basis: "study_date",
    job_id: "job-1",
    result_id: "result-1",
    analysis_status: "COMPLETED",
    volumes: { whole_tumor_cm3: 20.5, tumor_core_cm3: 8.25, enhancing_cm3: 3.1 },
    change_from_previous: null,
    change_unavailable_reason: FIRST_IN_SERIES_REASON,
    input_similarity_status: "within_reference",
    ...overrides,
  };
}

/** A baseline followed by a study that grew, 30 days later. */
export function growingTimeline(): SubjectTimelineResponse {
  return {
    subject: subject(),
    entries: [
      entry(),
      entry({
        case_id: "case-followup",
        study_date: "2026-02-09",
        timepoint_label: "1 month",
        created_at: "2026-02-09T08:00:00Z",
        job_id: "job-2",
        result_id: "result-2",
        volumes: { whole_tumor_cm3: 26.0, tumor_core_cm3: 11.0, enhancing_cm3: 5.0 },
        change_from_previous: {
          whole_tumor_cm3: 5.5,
          whole_tumor_percent: 26.83,
          tumor_core_cm3: 2.75,
          tumor_core_percent: 33.33,
          enhancing_cm3: 1.9,
          enhancing_percent: 61.29,
          days_since_previous: 30,
          whole_tumor_cm3_per_30_days: 5.5,
        },
        change_unavailable_reason: null,
      }),
    ],
    fully_dated: true,
    registration_note: REGISTRATION_NOTE,
    response_assessment_note: RESPONSE_NOTE,
  };
}

/** A dated baseline plus an undated study, which can carry no change. */
export function partiallyDatedTimeline(): SubjectTimelineResponse {
  return {
    subject: subject({ dated_case_count: 1 }),
    entries: [
      entry(),
      entry({
        case_id: "case-undated",
        study_date: null,
        timepoint_label: null,
        ordering_basis: "upload_time",
        job_id: "job-3",
        result_id: "result-3",
        volumes: { whole_tumor_cm3: 14.0, tumor_core_cm3: 5.0, enhancing_cm3: 1.0 },
        change_from_previous: null,
        change_unavailable_reason: UNDATED_REASON,
        input_similarity_status: "below_reference",
      }),
    ],
    fully_dated: false,
    registration_note: REGISTRATION_NOTE,
    response_assessment_note: RESPONSE_NOTE,
  };
}

export function emptyTimeline(): SubjectTimelineResponse {
  return {
    subject: subject({ case_count: 0, dated_case_count: 0 }),
    entries: [],
    fully_dated: false,
    registration_note: REGISTRATION_NOTE,
    response_assessment_note: RESPONSE_NOTE,
  };
}


// ─── RANO ────────────────────────────────────────────────────────────────────

export const CALCULATOR_NOTE =
  "This applies published RANO thresholds to criteria a reader entered. It " +
  "produces no measurement and no prediction. The sum of products of " +
  "perpendicular diameters must be measured by a reader on a slice they chose; " +
  "this application's automated mask extents are not RANO measurements, and an " +
  "assessment that used one says so. Studies without an acquisition date are " +
  "excluded, because a response category describes a change over time.";

export const CRITERIA_VERSION = "RANO 2010 (high-grade glioma)";

export function ranoAssessment(
  overrides: Partial<RanoTimepointAssessment> = {},
): RanoTimepointAssessment {
  return {
    case_id: "case-baseline",
    study_date: "2026-01-10",
    timepoint_label: "baseline",
    category: "not_evaluable",
    provisional_category: null,
    confirmation_required: false,
    confirmed: null,
    pseudoprogression: false,
    is_baseline: true,
    spd_mm2: 1000,
    baseline_spd_mm2: 1000,
    nadir_spd_mm2: 1000,
    nadir_date: "2026-01-10",
    percent_change_from_baseline: null,
    percent_change_from_nadir: null,
    days_since_baseline: 0,
    within_post_radiotherapy_window: false,
    measurement_source: "reader_entered",
    reasons: ["Baseline for this series."],
    criteria_version: CRITERIA_VERSION,
    ...overrides,
  };
}

export function ranoSeries(
  overrides: Partial<SubjectRanoResponse> = {},
): SubjectRanoResponse {
  return {
    subject: subject(),
    criteria_version: CRITERIA_VERSION,
    assessments: [
      ranoAssessment(),
      ranoAssessment({
        case_id: "case-followup",
        study_date: "2026-02-09",
        timepoint_label: "1 month",
        category: "PR",
        is_baseline: false,
        spd_mm2: 400,
        nadir_spd_mm2: 1000,
        percent_change_from_baseline: -60,
        percent_change_from_nadir: -60,
        days_since_baseline: 30,
        confirmation_required: true,
        reasons: ["The measurement is -60.0% against the baseline of 1000 mm²."],
      }),
    ],
    excluded_undated_case_ids: [],
    missing_assessment_case_ids: [],
    calculator_note: CALCULATOR_NOTE,
    ...overrides,
  };
}

/** A progression withheld because the study sits inside the post-RT window. */
export function withheldProgressionSeries(): SubjectRanoResponse {
  return ranoSeries({
    subject: subject({ radiotherapy_end_date: "2026-01-05" }),
    assessments: [
      ranoAssessment(),
      ranoAssessment({
        case_id: "case-followup",
        study_date: "2026-02-09",
        category: "not_evaluable",
        provisional_category: "PD",
        confirmation_required: true,
        is_baseline: false,
        spd_mm2: 1400,
        percent_change_from_nadir: 40,
        percent_change_from_baseline: 40,
        within_post_radiotherapy_window: true,
        reasons: [
          "This study is within 12 weeks of the end of radiotherapy, where " +
            "pseudoprogression is common.",
        ],
      }),
    ],
  });
}


// ─── Pathology ───────────────────────────────────────────────────────────────

export function pathologyRecord(
  overrides: Partial<PathologyResponse> = {},
): PathologyResponse {
  return {
    subject_id: "subject-1",
    diagnosis: "Astrocytoma, IDH-mutant, CNS WHO grade 3",
    tumour_family: "adult_diffuse_glioma",
    who_grade: 3,
    idh_status: "mutant",
    codeletion_1p19q: "absent",
    mgmt_promoter: "methylated",
    atrx_status: "loss",
    tert_promoter: "wildtype",
    egfr_amplification: "not_tested",
    cdkn2a_b_deletion: "absent",
    h3k27m: "unknown",
    ki67_percent: 12.5,
    report_date: "2026-02-20",
    updated_at: "2026-02-21T00:00:00Z",
    ...overrides,
  };
}

export const NEVER_ALTERS_NOTE =
  "Pathology recorded here never alters a model output. This is a comparison, " +
  "displayed for the reader; no prediction is rewritten by it.";

/** Premise holds, and the model overcalled the grade. */
export function pathologyDisagreeing(
  overrides: Partial<PathologyReconciliationResponse> = {},
): PathologyReconciliationResponse {
  return {
    has_pathology: true,
    pathology: pathologyRecord(),
    grade: {
      agreement: "disagrees",
      pathology_grade: 3,
      model_grade_group: "4",
      model_overcalled: true,
      detail:
        "The pathologist assigned grade 3 and the model predicted group 4, so the " +
        "model named a higher grade than the pathologist did. The pathology is the " +
        "reference standard here; the model's output is left unchanged.",
    },
    cohort_premise: {
      state: "holds",
      recorded_family: "adult_diffuse_glioma",
      detail:
        "The recorded pathology is an adult diffuse glioma, which is the cohort the " +
        "grade model was developed and evaluated on.",
    },
    missing_for_integrated_diagnosis: [],
    notes: [NEVER_ALTERS_NOTE],
    compared_case_id: "case-followup",
    compared_study_date: "2026-02-09",
    ...overrides,
  };
}

/** Premise refuted: the recorded pathology is not a diffuse glioma. */
export function pathologyRefuted(): PathologyReconciliationResponse {
  return pathologyDisagreeing({
    pathology: pathologyRecord({ tumour_family: "meningioma", who_grade: 1 }),
    grade: {
      agreement: "out_of_model_range",
      pathology_grade: 1,
      model_grade_group: "2-3",
      model_overcalled: null,
      detail:
        "The pathologist assigned grade 1. The grade model distinguishes only grade " +
        "4 from grade 2-3 within adult diffuse glioma, so this grade is outside the " +
        "range it can express and the two are not comparable.",
    },
    cohort_premise: {
      state: "refuted",
      recorded_family: "meningioma",
      detail:
        "The recorded pathology is meningioma, which is not an adult diffuse " +
        "glioma. The derived benign/malignant statement rests on the same premise " +
        "and fails with it.",
    },
  });
}

export function pathologyAbsent(): PathologyReconciliationResponse {
  return {
    has_pathology: false,
    pathology: null,
    grade: null,
    cohort_premise: null,
    missing_for_integrated_diagnosis: [],
    notes: [
      "No pathology has been recorded for this subject. The grade model's premise " +
        "that this is an adult diffuse glioma is therefore unchecked, and no " +
        "molecular information is available.",
    ],
    compared_case_id: null,
    compared_study_date: null,
  };
}
