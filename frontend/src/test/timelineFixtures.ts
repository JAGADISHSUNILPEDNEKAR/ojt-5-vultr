/**
 * Timeline fixtures.
 *
 * The caveat strings are the backend's own wording (app/services/
 * subject_service.py), because the panel must display what the backend said
 * rather than a paraphrase that could drift from it.
 */

import type {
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
