# Document 7 — API Specification

Base path: `/api/v1`

## 1. Health Check
* **Endpoint:** `GET /api/v1/health`
* **Authorization:** None
* **Response (200 OK):**
```json
{
  "status": "ok",
  "model_loaded": true
}
```

## 2. Model Info
* **Endpoint:** `GET /api/v1/model/info`
* **Authorization:** None (V1: session-gated)
* **Response (200 OK):**
```json
{
  "checkpoint_id": "unet3d-v1-ep180",
  "dataset_version": "brats-2021-v1",
  "trained_on_split": "official_train",
  "headline_metrics": {"mean_dice": 0.81, "mean_hd95_mm": 4.2},
  "num_classes": 4,
  "input_modalities": ["T1", "T1ce", "T2", "FLAIR"]
}
```

## 3. Submit Case for Segmentation
* **Endpoint:** `POST /api/v1/predict`
* **Authorization:** None (V1: session-gated)
* **Request:** `multipart/form-data` with 4 named file fields (`t1`, `t1ce`, `t2`, `flair`)
* **Response (202 Accepted):**
```json
{
  "job_id": "job_9f1a3b21",
  "status": "queued"
}
```
* **Errors:** `400` missing modality; `413` file too large; `422` unparsable NIfTI.

## 4. Submit Case for Evaluation
* **Endpoint:** `POST /api/v1/evaluate`
* **Authorization:** None (V1: session-gated)
* **Request:** As `/predict`, plus a `seg` ground-truth file field.
* **Response (202 Accepted):**
```json
{
  "job_id": "job_9f1a3b22",
  "status": "queued"
}
```
* **Errors:** As `/predict`, plus `400` if `seg` shape doesn't match the image modalities.

## 5. Poll / Fetch Job Result
* **Endpoint:** `GET /api/v1/results/{id}`
* **Authorization:** None (V1: session-gated; only the owning session may fetch)
* **Response (200 OK, done):**
```json
{
  "job_id": "job_9f1a3b22",
  "status": "done",
  "case_id": "case_7d2e1a90",
  "mask_url": "/api/v1/cases/case_7d2e1a90/mask",
  "mesh_url": "/api/v1/cases/case_7d2e1a90/mesh",
  "metrics": {
    "dice": {"necrotic": 0.71, "edema": 0.84, "enhancing": 0.79, "mean": 0.78},
    "hd95_mm": {"necrotic": 5.1, "edema": 3.2, "enhancing": 4.0, "mean": 4.1}
  },
  "checkpoint_id": "unet3d-v1-ep180",
  "created_at": "2026-08-27T10:00:00Z"
}
```
* **Response (200 OK, running):** `{"job_id": "...", "status": "running"}`
* **Response (200 OK, failed):** `{"job_id": "...", "status": "failed", "error": "oom", "detail": "..."}`
* **Errors:** `404` unknown job ID.

## 6. List Cases (V1 — History Screen)
* **Endpoint:** `GET /api/v1/cases`
* **Authorization:** Session-gated
* **Response (200 OK):** Paginated array of `CaseSummary` objects.

## 6b. Tumor board packet

Session-gated. Another account's case is 404.

* **Preview:** `GET /api/v1/cases/{case_id}/tumor-board-packet`
* **PDF:** `POST /api/v1/cases/{case_id}/tumor-board-packet.pdf`
* **Request body:** `{ "capture_ids": ["..."] }` optional. Omit the field to include every stored capture for this case and its subject (at most 16). Identifiers only. There is no field that turns de-identification off; an extra field is 422, and `?deidentify=false` (or `anonymize`) is 422 `PACKET_DEIDENTIFICATION_LOCKED`.
* **Preview response:** section status (`included`, `partial`, `unavailable`), capture descriptors without paths, and `deidentification` with `profile_id` `packet-v1`, `version` `1`, `enabled: true`, `can_disable: false`. The subject label, account name, email and filenames are not in the body.
* **PDF response:** `application/pdf`, `Content-Disposition: attachment`, header `X-Deidentification-Profile: packet-v1`.
* **Errors:** `404` unknown case, other owner, or a capture that is not part of this case; `409` a capture whose provenance no longer matches its result; `422` a bad id or an attempt to disable de-identification; `500` `PACKET_PDF_FAILED` if composition throws. Failed generation does not record `export.tumor_board_packet`.

De-identification here is not anonymisation. Dates and image content remain. `deidentification` is packet profile `packet-v1`. `ingest_deidentification` is the separate ingest record from item 17 (`ingest-nifti-v1`, or `not_recorded` when the case has none). See `docs/deidentification_ingest.md`.

## 6b-2. Ingest de-identification

* **Inventory:** `GET /api/v1/deidentification/profiles/ingest-nifti-v1`. Read-only. Session required. No case body. `POST` and `PUT` are 405.
* **Case response:** `ingest_deidentification` on `GET /api/v1/cases/{case_id}`. `status` is `applied` or `not_recorded`. A historical case has `profile_id`, `profile_version`, `applied_at`, and `disclaimer` null. The §7.13 `disclaimer` is present only when a profile was applied.
* **Upload:** the profile runs inside case-file upload. There is no flag to skip it. Unsafe metadata is 422 `METADATA_REQUIRES_REVIEW` and the file is not stored. The client filename is not returned.

## 6c. Reference sequence

Session-gated. Another account's case is 404. The study must be `READY`.

* **Read:** `GET /api/v1/cases/{case_id}/reference-volume` — `present`, the §7.11 `disclaimer`, and `volume` or `null`. No filesystem path and no measurement.
* **Store:** `POST /api/v1/cases/{case_id}/reference-volume` — multipart `file` and form `reference_type` of `adc`, `rcbv`, or `mrs_map`. One volume per study; a second post replaces it. Does not enqueue inference.
* **Bytes:** `GET /api/v1/cases/{case_id}/reference-volume/file` — the stored `.nii` or `.nii.gz`, named `reference-{type}.nii[.gz]`.
* **Remove:** `DELETE /api/v1/cases/{case_id}/reference-volume` — `204`. Primary MRI, masks, measurements, and results stay.
* **Errors:** `404` unknown case or other owner, or no volume on the file and delete routes; `409 INVALID_CASE_STATE` before the study is ready; `422` for a bad type, a non-NIfTI file, a 2D file, or a 4D series.

This is not `GET /artifacts/{name}`. ADC, rCBV, and an MRS map are not artifact names. See `docs/reference_sequences.md`.

## 6d. Roles and audit trail

Session-gated. Another account's patient-derived record stays 404 when the role is allowed to read, and 403 `ROLE_FORBIDDEN` when it is not. Signup ignores a `role` field (422). `PATCH /api/v1/auth/me` still accepts `full_name` only. There is no role-assignment route.

`GET /api/v1/auth/me` includes `role`.

* **List:** `GET /api/v1/activity?limit=&offset=` — the signed-in account's events, newest first. Requires `audit.read`. Each event adds `actor_role`, `outcome`, and `request_id`. `changed_fields` stays a list of names. `scope_note` is the §7.12 sentence. `verification` is a recompute of the whole chain (`valid`, `scope` `full_chain`, `checked_through_sequence`, `chain_head_sequence`, `chain_head_matches`, `first_invalid_sequence`, `reason`, `event_count`) and does not include another account's event bodies.
* **Verify:** `GET /api/v1/activity/verification` — the same verification object.
* **Writes:** `POST`, `PUT`, `PATCH`, and `DELETE` on both paths are unrouted (405).

A patient-data GET that cannot store its read event returns `503 AUDIT_UNAVAILABLE` and does not return the record. Query parameters and headers do not disable that write. See `docs/activity_history.md` for the route inventory and the canonical hash.

## 6e. Structure export — DICOM-SEG and RTSTRUCT (item 21)

Session-gated. Both exports require `export`; the eligibility probe requires
`patient_data.read` and is a **read-logged** GET
(`structure_export.eligibility_viewed`, coalesced).

* **Segmentation:** `POST /api/v1/results/{result_id}/export/dicom-seg?origin=&modality=&series_instance_uid=`
  — a binary multi-frame DICOM Segmentation (`1.2.840.10008.5.1.4.1.1.66.4`) on
  the **source series' grid**, `application/dicom`. `origin` is `model` (default)
  or `reader`; `modality` defaults to `t1ce`.
* **Structure set:** `POST /api/v1/results/{result_id}/export/rtstruct` — an RT
  Structure Set (`1.2.840.10008.5.1.4.1.1.481.3`) whose contours trace exact
  voxel boundaries. Same query parameters.
* **Eligibility:** `GET /api/v1/results/{result_id}/export/structure-eligibility?modality=`
  — `{eligible, reason_code?, detail?, modality?, source_series_instance_uid?,
  frame_of_reference_uid?, slices?, preprocessing_run_id?, profile?}`. Answers
  the question without building anything, so the viewer can say why an export is
  unavailable before a reader tries.

Responses carry `X-Research-Use-Only: true`, `X-Structure-Origin`,
`X-Source-Series-Instance-UID`, `X-Structures` and `X-Preprocessing-Run-Id`.

**A case that did not arrive as DICOM is refused**, `409 STRUCTURE_EXPORT_REFUSED`,
with the reason in the message: `not_a_dicom_case`, `no_source_geometry_recorded`,
`no_atlas_transform_recorded`, `series_not_found`, `series_not_assigned`,
`no_frame_of_reference_recorded`, `no_segmentation_available`,
`segmentation_has_no_labelled_voxel` or `recorded_geometry_unusable`. A refusal is
recorded as `export.structure_refused`. An object that cannot reference its source
SOP Instance UIDs is not a lesser export; a planning system would reject it or
place it at the wrong coordinates.

Structures are the composite regions **WT, TC and ET**, nested as the viewer
reports them. A reader's corrected mask (item 10) exports as a **distinct,
separately named** object with its own Series Instance UID and
`ROIGenerationAlgorithm: MANUAL`. §7.15 travels inside the object:
`StructureSetLabel` (SH, 16 characters) carries a short marker, `StructureSetName`
and `StructureSetDescription` the full sentence, and every `ROIName` and
`SegmentLabel` is prefixed `RESEARCH-`.

## 6f. Record interoperability — FHIR and HL7 (item 22)

Session-gated. Building requires `export`; inbound molecular data requires
`clinical.write`.

* **FHIR:** `POST /api/v1/results/{result_id}/interop/fhir?bundle=` — a FHIR R4
  transaction `Bundle` (or a bare `DiagnosticReport` with `bundle=false`),
  `application/fhir+json`. `status` is `preliminary`, never `final`.
* **HL7 v2:** `POST /api/v1/results/{result_id}/interop/hl7-oru` — an
  `ORU^R01` message, version 2.5.1, CR-separated, `MSH-11` `P`, `OBR-25` `P` and
  every `OBX-11` `P`.
* **Transmit:** `POST /api/v1/results/{result_id}/interop/transmit?fmt=fhir|hl7v2`
  — **refuses.** `409 INTEROP_TRANSMISSION_REFUSED` when disabled (the default) or
  when no endpoint is configured; `501` when one is configured, because this build
  has no verified transport and will not write into a chart untested. Download the
  payload and send it through a validated interface engine.
* **Inbound molecular:** `POST /api/v1/interop/molecular` with
  `{subject_id, values, source, apply_fills}` — returns a **proposal**:
  `{safe_to_fill, conflicts, agreements, ignored, applied, applied_automatically,
  note}`. Fields whose stored value was absent are fillable; a disagreement is a
  conflict that only a person resolves; an unrecognised value is reported, not
  guessed. `apply_fills` writes the fillable fields only — never a conflict.

§7.16 travels inside the payload: for FHIR in `conclusion`, a `meta.security`
`HRESCH` label and a tag; for HL7 in an `NTE` attached to **each** `OBX`, because
interface engines map OBX rows and drop trailing notes. No `Patient` resource and
no `PID-5` are written — this application stores no patient name or birth date.

Each act is recorded separately: `interop.fhir_report_built`,
`interop.hl7_oru_built`, `interop.transmission_refused`,
`interop.molecular_received`, `interop.molecular_filled`.

## 7. Aggregate Dashboard Metrics
* **Endpoint:** `GET /api/v1/metrics`
* **Authorization:** Session-gated
* **Response (200 OK):** Aggregate Dice/HD95 distributions, per-class breakdown, inference-time statistics across all/filtered evaluated cases.
