# DICOM ingest architecture

`clinical-dicom-v1` is a research-use path beside NIfTI upload. It does not replace NIfTI upload, the inference contract, or the Redis job queue.

## Transport

Authenticated multipart upload of `.dcm` and `.zip` is the path that always exists. Optional QIDO-RS plus per-instance WADO-RS runs when `DICOMWEB_BASE_URL` is set. The application is not a PACS. C-FIND, C-MOVE, Orthanc, and dcm4chee are not built in. A zip entry containing `..` or an absolute path is rejected and nothing from that archive is stored.

## Where the work runs

`POST /api/v1/dicom/studies` de-identifies bytes in the request, stores the rewritten copies, and inserts a `DICOM_PREPROCESS` job plus an outbox row on the existing queue. The inference worker claims that job. The branch does not load a checkpoint and does not call `predict`. The process may already hold the single GPU lease, because that lease is how the worker is allowed to reserve jobs. There is no second broker.

Derived NIfTI is not written. Checksums of resampled arrays live in the provenance document. A crash cannot leave files that look like model inputs.

## Provenance

`dicom_studies` and `dicom_preprocessing_runs` are added by migration `0003_dicom_ingest`. A run is versioned and is not overwritten. Reader confirmation and a later reprocess insert a new job and a new run. The first run stays.

A run is `inference_eligible` only when every stage passed, SRI24 has a transform checksum, skull stripping has a mask checksum, and input similarity returned `below_reference`, `within_reference`, or `above_reference` from `preprocessed_model_inputs` with four checksums and `treated_as_pass` not set. Production never stores that document. `execute_dicom_job` also forces the flag false.

Predict is refused with 409 when a DICOM study exists and no run is inference-eligible. NIfTI cases have no DICOM row and are unchanged. A case is never set to `READY` by this path.

## Recovery

A stored refusal or reader hold completes the interrupted job. It is not run again. A run left `running` is marked `failed` with `worker_interrupted` and the job is requeued once, under the existing attempt limit. Source DICOM is not deleted by output cleanup. Timeout uses `preprocessing_timeout` and does not start inference.

## What this is not

No DICOM-SEG, RTSTRUCT, HL7, or FHIR. No survival model, confidence percentage, age or sex covariates, image-based modality classification, or GSDF. De-identification is `ingest-dicom-v1`, not anonymisation and not HIPAA Safe Harbor. Pixel burn-in is `not_inspected`. `BurnedInAnnotation = YES` is refused and not stored.
