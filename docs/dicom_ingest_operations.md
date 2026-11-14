# DICOM ingest operations

Research-use prototype. Not a diagnostic device, not clinically validated, not a hospital archive.

## Transport

- `POST /api/v1/dicom/studies` with multipart field `files`: one or more `.dcm`, or one `.zip` of a single study. Requires `CASE_WRITE`.
- `GET /api/v1/dicom/studies/{study_row_id}` returns the latest provenance. Requires `PATIENT_DATA_READ`. Another account receives 404.
- `POST /api/v1/dicom/studies/{study_row_id}/modality-confirmation` with `{ "assignments": [{ "series_instance_uid", "modality", "reason" }] }` when the latest run says a reader can assign series.
- `GET /api/v1/dicomweb/studies` and `POST /api/v1/dicomweb/retrieve` with `{ "study_instance_uid" }` when `DICOMWEB_BASE_URL` is set. Otherwise 409 `DICOMWEB_NOT_CONFIGURED`.
- `GET /api/v1/dicom/profile` lists the SOP class, transfer syntaxes, and the two stages this profile will not pretend to pass.

The bearer token, when set, is sent only as an `Authorization` header. It is not logged. Patient name and MRN are not logged.

## What is accepted

SOP class `1.2.840.10008.5.1.4.1.1.4` (classic MR Image Storage), one frame, `MONOCHROME2` or `MONOCHROME1`, one sample per pixel. Transfer syntaxes:

- `1.2.840.10008.1.2` Implicit VR Little Endian
- `1.2.840.10008.1.2.1` Explicit VR Little Endian
- `1.2.840.10008.1.2.2` Explicit VR Big Endian

Compressed syntaxes and Enhanced MR (`1.2.840.10008.5.1.4.1.1.4.1`) are refused. At most 2000 instances. Upload size is `MAX_UPLOAD_SIZE_MB`.

## Modality rules

A slot is `identified` only when a name token (description, sequence, vendor name, or contrast agent) is corroborated by timing or contrast. Description alone is `candidate`. Timing alone is `candidate` with no modality. Conflicts are `ambiguous`. Contrast plus a T1 name is `t1ce` only. Two identified series for one slot need a reader. Localizers (`LOCALIZER`, `SCOUT`, `SURVEY`) are excluded and cannot be assigned. The reader must name exactly four distinct, non-excluded series in this study.

Vendor tokens treated as names: MPRAGE, MP-RAGE, BRAVO, SPGR, FSPGR, TFE (T1); CUBE T2, SPACE T2 (T2); CUBE FLAIR, SPACE FLAIR (FLAIR).

## Refusal codes

`unsupported_sop_class`, `unsupported_transfer_syntax`, `corrupt_dicom`, `incomplete_series`, `duplicate_instance`, `inconsistent_slice_geometry`, `missing_required_modality`, `ambiguous_modality`, `invalid_modality_assignment`, `unsupported_multiframe`, `registration_failure`, `registration_quality_failure`, `skull_stripping_failure`, `invalid_final_spacing`, `invalid_orientation`, `incompatible_reference_space_geometry`, `failed_coregistration`, `non_finite_pixel_values`, `invalid_dimensions`, `failed_input_similarity_check`, `missing_preprocessing_dependency`, `missing_required_training_contract_parameter`, `preprocessing_timeout`, `preprocessing_resource_failure`, `mixed_study`, `incompatible_frame_of_reference`, `unsupported_identifying_content`, `partial_transfer`, `retrieval_failed`, `worker_interrupted`.

A completed preprocessing job can still have study status `refused`. `FAILED` is reserved for timeout and crash. The UI must not show Ready. Current studies stop at `missing_required_training_contract_parameter` because SRI24 and skull stripping are not in the repository.

## De-identification (`ingest-dicom-v1`)

Original bytes are hashed and discarded. The stored object is a rewritten working copy under `cases/{case_id}/dicom/source/{index}.dcm`. Patient name, ID, birth date, sex, age, institution, physicians, operators, accession, study id, station name, device serial number, and study description are removed. Private tags are removed. Series description and geometry tags are kept so a reader can assign modalities. `BurnedInAnnotation = YES` is not stored. Pixel burn-in is not inspected. This is de-identification, not anonymisation, and not HIPAA Safe Harbor.

## Provenance

Schema version 1. Stages, in order: `instance_validation`, `series_integrity`, `modality_identification`, `volume_assembly`, `orientation_lps`, `resample_1mm`, `common_grid`, `sri24_registration`, `skull_stripping`, `contract_validation`, `input_similarity`. Early failure fills later stages as `not_run`. Software versions recorded: pydicom, nibabel, numpy, scipy. SRI24 and skull-stripping versions are null.

## Resources

CPU work on the inference worker. No extra GPU and no second queue. The worker still holds its process-lifetime GPU lease, so a DICOM job occupies the inference slot. Timeout is `JOB_TIMEOUT_SECONDS` and is recorded as `preprocessing_timeout`. Retry uses `MAX_JOB_RECOVERY_ATTEMPTS`. Large studies need more than the 4G compose limit; raise the worker memory before pointing this at clinical-size series. SQLite remains valid for a single process. PostgreSQL databases already stamped `0002` receive the tables from `0003_dicom_ingest`.

## Troubleshooting

| What you see | What it means |
|---|---|
| 409 `DICOMWEB_NOT_CONFIGURED` | Upload still works. Set `DICOMWEB_BASE_URL` to enable retrieve. |
| 422 `corrupt_dicom` | The file or zip could not be read, or the zip path was unsafe. Nothing was stored. |
| Study `awaiting_review` | Metadata did not identify four unique series. Confirm them. The first run is kept. |
| Study `refused`, reason `missing_required_training_contract_parameter` | Geometry may have succeeded. SRI24 or skull stripping was not run. Inference stays blocked. |
| Job `FAILED`, `preprocessing_timeout` | The worker stopped the job. No segmentation was started. |
| Predict 409 `INVALID_CASE_STATE` | The DICOM contract has not passed. NIfTI cases are unaffected. |
