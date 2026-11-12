# Demographic and clinical context

Item 14 of `target.md`. One record per subject, following `PathologyRecord`.
The values are entered by a user and displayed for reference. They are not
predicted, and they are not model inputs.

Age and sex as covariates of the grade model stay out of scope. That boundary
is `target.md` §6.3 and is unchanged.

## Fields

| Field | Stored as | Validation |
|---|---|---|
| Age | `age_years`, integer or null | Whole years, 0 to 130 inclusive. Outside that range the request is rejected. It is not clamped |
| Sex | `sex`, string or null | `female`, `male`, `other`, or `unknown`. `unknown` is an explicit answer. Null means the field was left blank |
| KPS | `kps`, integer or null | Karnofsky Performance Status: 0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100 |
| Presenting symptoms | `presenting_symptoms`, text or null | At most 500 characters. Non-blank text is stored as entered, including internal spaces. A blank is stored as null |
| Baseline steroid dose | `baseline_steroid_dose_mg`, number or null | Dexamethasone-equivalent daily dose, in milligrams (`mg/day dexamethasone-equivalent`). Zero is a real entry. Null is not zero. Negative numbers are rejected |

Every field is optional. A record can be saved with any subset, including none
of them. An update that omits a key leaves the stored value. An explicit null
clears that key.

## Where it lives

The row is `clinical_context_records`, one per subject (`subject_id` is unique).
It is not a history of doses over time. A study shows the record of the subject
it is linked to. A study with no subject has no record to show.

`create_all` creates the table on startup. This project does not use a migration
framework; a new table is created, and existing rows are not rewritten.

`GET`, `PUT`, and `DELETE /api/v1/subjects/{subject_id}/clinical-context` are
owner-scoped. Another account receives 404. The activity log records
`clinical_context.recorded` and `clinical_context.deleted` with field names
only, never the symptom text or the dose.

## Where it is shown

- The subject page, section **Demographic and Clinical Context**.
- The result page and the on-screen report, directly after the WHO grade panel,
  so it sits beside the tumour-type and grade output.
- The tumor board packet, as its own section, with the saved values. Symptom
  text goes through the packet's existing free-text scrub. The stored row is
  not modified.

A missing field is shown as not recorded. The steroid unit is on the label
whether or not a dose was entered.

The Item 6 PDF report is not changed. That document has no subject-context
section, and this task does not add one. Report generation does not read the
record and does not rerun inference.

## What the models do with it

Nothing. Segmentation, the tumour-type classifier, and the WHO grade ensemble
are called with the study files and the segmentation path. Their functions do
not take age, sex, KPS, symptoms, or steroid dose. Saving or editing the record
does not enqueue a job and does not modify a stored result.

The disclaimer, target.md §7.10, is `CLINICAL_CONTEXT_DISCLAIMER` in
`backend/app/services/clinical_context.py` and the same sentence in
`frontend/src/lib/clinicalContext.ts`:

> Entered by a user and displayed for reference. The grade and tumour-type models are image-only: they take no demographic or clinical covariates and did not see any of these values. Nothing on this result is adjusted for them.

There is no adjusted grade, no age-adjusted grade, and no clinical risk score.
