# Tumor Segmentation Workbench API

This document describes the REST API for the Tumor Segmentation Workbench. The API is versioned under `/api/v1` and is built with FastAPI.

## Base Path
`/api/v1`

## Endpoints Summary

1. `GET /health`
2. `GET /model/info`
3. `POST /cases`
4. `GET /cases/{case_id}`
5. `POST /cases/{case_id}/files/{modality}`
6. `POST /cases/{case_id}/complete`
7. `GET /cases/{case_id}/artifacts/{artifact}`
8. `POST /cases/{case_id}/predict`
9. `POST /predict`
10. `POST /evaluate`
11. `GET /jobs/{job_id}`
12. `GET /results/{result_id}`
13. `GET /results/{result_id}/measurements`
14. `GET /results/{result_id}/report`
15. `GET /results/{result_id}/classification`
16. `GET /results/{result_id}/who-grade`

---

## Health & Model Info

### `GET /health`
Returns the operational status of the API and the inference backend.
- **Response `200 OK`**:
  ```json
  {
    "status": "ok",
    "model_loaded": true,
    "inference_source": "pytorch",
    "classifier_loaded": true,
    "who_grade_loaded": true
  }
  ```
  `classifier_loaded` and `who_grade_loaded` are additive pipelines: `false`
  for either is a normal state and never degrades `status`. `who_grade_loaded`
  is true only when ALL THREE frozen grade checkpoints were hash-verified and
  loaded — a partial ensemble is never reported as loaded.

### `GET /model/info`
Returns detailed information about the loaded inference model, configuration, and device parameters.
- **Response `200 OK`**: (ModelInfoResponse)

---

## Case Lifecycle

A case represents a single study (a patient session) requiring multiple MRI modalities.

### `POST /cases`
Create a new, empty case.
- **Response `201 Created`**:
  ```json
  {
    "case_id": "uuid",
    "status": "CREATED",
    "created_at": "timestamp",
    "modalities_present": [],
    "has_ground_truth": false
  }
  ```

### `GET /cases/{case_id}`
Retrieve the current status of a case.
- **Response `200 OK`**: CaseResponse
- **Errors**: `404 CASE_NOT_FOUND`

### `POST /cases/{case_id}/files/{modality}`
Upload a single NIfTI file for a specific modality (`t1`, `t1ce`, `t2`, `flair`, `seg`).
- **Request**: `multipart/form-data` with `file`
- **Response `200 OK`**: CaseResponse (updated `modalities_present`)
- **Errors**: `404 CASE_NOT_FOUND`, `400 INVALID_MODALITY`, `413 CASE_TOO_LARGE`, `422 INVALID_NIFTI`, `409 DUPLICATE_MODALITY`

### `POST /cases/{case_id}/complete`
Finalize the case upload phase. Validates that all required modalities (T1, T1ce, T2, FLAIR) are present and shape-aligned.
- **Response `200 OK`**: CaseResponse (status becomes `READY`)
- **Errors**: `404 CASE_NOT_FOUND`, `409 INVALID_CASE_STATE`, `400 MISSING_MODALITY`, `422 MISMATCHED_SHAPES`

### `GET /cases/{case_id}/artifacts/{artifact}`
Download an artifact associated with a case (e.g., `t1.nii.gz`, `segmentation.nii.gz`).
- **Response `200 OK`**: Streamed binary NIfTI file (application/gzip).
- **Errors**: `404 ARTIFACT_NOT_FOUND`, `400 INVALID_ARTIFACT`

---

## Inference (Prediction & Evaluation)

### `POST /predict`
Upload all files, create a case, validate it, and enqueue it for prediction in a single shot.
- **Request**: `multipart/form-data` with `t1`, `t1ce`, `t2`, `flair`
- **Response `202 Accepted`**:
  ```json
  {
    "job_id": "uuid",
    "case_id": "uuid",
    "status": "QUEUED",
    "inference": "pytorch",
    "message": "Job queued for trained 3D U-Net inference. Poll GET /api/v1/jobs/{job_id} for status."
  }
  ```
- **Errors**: `503 MODEL_UNAVAILABLE`, `400 MISSING_MODALITY`, `413 CASE_TOO_LARGE`, `422 INVALID_NIFTI`

### `POST /evaluate`
Similar to `/predict`, but requires a ground truth segmentation (`seg`) to generate quantitative metrics.
- **Request**: `multipart/form-data` with `t1`, `t1ce`, `t2`, `flair`, `seg`
- **Response `202 Accepted`**: PredictAcceptedResponse

### `POST /cases/{case_id}/predict`
Start inference for an already uploaded and `READY` case.
- **Response `202 Accepted`**: PredictAcceptedResponse
- **Errors**: `503 MODEL_UNAVAILABLE`, `409 INVALID_CASE_STATE`

---

## Job Lifecycle

### `GET /jobs/{job_id}`
Poll the status of an async inference job.
- **Lifecycle**: `QUEUED` → `RUNNING` → `COMPLETED` | `FAILED`
- **Response `200 OK`**:
  ```json
  {
    "job_id": "uuid",
    "case_id": "uuid",
    "status": "COMPLETED",
    "progress": 100,
    "result_id": "uuid",
    "inference_source": "pytorch"
  }
  ```
- **Errors**: `404 JOB_NOT_FOUND`

---

## Results

### `GET /results/{result_id}`
Get the complete result payload for a finished inference job, including measurements and provenance.
- **Response `200 OK`**: ResultResponse
- **Errors**: `404 RESULT_NOT_FOUND`

### `GET /results/{result_id}/measurements`
Get only the volumetric measurements portion of the result.
- **Response `200 OK`**: MeasurementsInfo schema.

### `GET /results/{result_id}/report`
Get the structured data needed to render the clinical report.
- **Response `200 OK`**: ReportResponse schema.

### `GET /results/{result_id}/classification`
Get only the tumour-type classification block.
- **Response `200 OK`**: ClassificationInfo schema. Always 200 for a result
  that exists; the body's `status` carries whether a classification was
  produced.

### `GET /results/{result_id}/who-grade`
Get only the WHO CNS grade-group block.
- **Response `200 OK`**: WhoGradeInfo schema. Always 200 for a result that
  exists — a 404 would be indistinguishable from an unknown result id.

---

## The two prediction blocks on a result

`ResultResponse` carries THREE independent outputs. Each is always present and
each is read `status`-first; none of them gates the others.

| Block | Model | Output |
| --- | --- | --- |
| `segmentation` / `measurements` | trained 3D U-Net | tumour regions and volumes |
| `classification` | tumour-type ResNet-18 (figshare) | meningioma / glioma / pituitary |
| `who_grade` | frozen Phase 24 3-model ResNet-18 ensemble (UCSF-PDGM) | WHO CNS Grade 4 **or** Grade 2-3 |

### `who_grade`

The grade model is **binary**: grade 4 versus grade 2-3 taken as one class. It
does not distinguish grade 2 from grade 3, so `grade_group` is `"4"` or
`"2-3"` and never `"2"` or `"3"`.

```json
{
  "status": "completed",
  "classification": "WHO CNS Grade 4",
  "grade_group": "4",
  "probability_grade_4": 0.9989,
  "probability_grade_2_3": 0.0011,
  "threshold": 0.5,
  "provenance": {
    "model_version": "who-grade-resnet18-roi-v2",
    "roi_context_factor": 1.75,
    "roi_size": 128,
    "epoch": 8,
    "ensemble_size": 3,
    "seeds": [20240517, 20240518, 20240519],
    "valid_slices": 20,
    "threshold": 0.5,
    "mask_source": "whole-tumour mask derived from the segmentation this job's 3D U-Net produced for the uploaded study"
  },
  "limitations": ["..."],
  "disclaimer": "Research decision-support output \u2014 not a clinical diagnosis. ..."
}
```

- `status` is one of `completed`, `not_available`, `failed`,
  `not_applicable`. Every status other than `completed` carries a `message`
  and **no** grade group, no probability and no provenance: there is no shape
  in which a client can render a grade that no model produced.
- `probability_grade_4` is the model's **uncalibrated** output (Brier 0.0783,
  ECE 0.0621, no post-hoc calibration). Render it as "model probability",
  never as a confidence or as a calibrated per-patient probability.
- `provenance.held_out_test_metrics` are DATASET-level figures for the
  98-patient held-out cohort. They describe the model, not the study on
  screen.
- `classification.who_grade` is a separate, unrelated field: it reports
  `not_implemented` because the *tumour-type* model's training dataset
  carries no grade labels. It is not this block.
- The grade model is off unless three checkpoint paths are configured; see
  `docs/who_grade_production_integration.md`.

---

## Demographic and clinical context

One record per subject. Entered by the signed-in user. Not predicted, and not
read by segmentation, the tumour-type classifier, or the WHO grade ensemble.
Saving it does not start inference.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/subjects/{subject_id}/clinical-context` | The saved record, or `has_record: false` when none exists |
| `PUT` | `/api/v1/subjects/{subject_id}/clinical-context` | Create or update. Omitted keys are left as stored. An explicit `null` clears that field |
| `DELETE` | `/api/v1/subjects/{subject_id}/clinical-context` | Remove the record. Does not delete imaging or a prediction |

Fields, all optional:

| Field | Rule |
|---|---|
| `age_years` | Whole years, 0 to 130, or `null`. Not clamped |
| `sex` | `female`, `male`, `other`, `unknown`, or `null`. `unknown` is an explicit answer. `null` means not recorded |
| `kps` | Karnofsky Performance Status: 0, 10, 20, 30, 40, 50, 60, 70, 80, 90, or 100, or `null` |
| `presenting_symptoms` | Text, at most 500 characters, kept as entered. Blank becomes `null` |
| `baseline_steroid_dose_mg` | Dexamethasone-equivalent daily dose, in milligrams. Zero stays zero. `null` is not zero |

The response always includes the §7.10 disclaimer. Units are fixed:
`age_unit` is `years`, `steroid_dose_unit` is `mg/day dexamethasone-equivalent`.
Another account receives 404. Invalid values receive 422 and are not stored.
The record is not part of `POST /cases/{case_id}/predict`.

The tumor board packet prints the saved values and the same disclaimer. The
Item 6 report PDF does not: that document has no subject-context section.

## Reference sequence

One optional NIfTI volume per ready study. View only. Not a fifth modality,
and not an input to segmentation, the WHO grade model, or the tumour-type
classifier. Uploading, replacing, or deleting it does not start inference.
See [reference_sequences.md](reference_sequences.md).

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/cases/{case_id}/reference-volume` | The stored map, or `present: false` when the study has none. Always includes the §7.11 disclaimer |
| `POST` | `/api/v1/cases/{case_id}/reference-volume` | Multipart `file` plus form field `reference_type` (`adc`, `rcbv`, or `mrs_map`). Replaces the one stored volume |
| `GET` | `/api/v1/cases/{case_id}/reference-volume/file` | The stored NIfTI. Download name `reference-{type}.nii` or `.nii.gz`. No filesystem path |
| `DELETE` | `/api/v1/cases/{case_id}/reference-volume` | `204`. Removes that file and row only |

The case must be `READY` (`409 INVALID_CASE_STATE` otherwise). Another
account, or a case the caller does not own, is `404`. A file that is not a
3D `.nii` or `.nii.gz` is `422`. A 4D series is `422 INVALID_DIMENSION`.
The type must be one of the three tokens (`422 INVALID_REFERENCE_TYPE`).
The response has no path and no derived statistic. `artifacts/adc` is not a
route for this file.

## Error Format
All application errors follow the `AppError` schema (HTTP 4xx/5xx):
```json
{
  "error": {
    "code": "MISSING_MODALITY",
    "detail": "Required modality 'T1' is missing.",
    "case_id": "uuid"
  }
}
```
