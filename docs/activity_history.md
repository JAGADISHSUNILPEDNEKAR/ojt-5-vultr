# Audit trail

**Status:** shipped as target.md item 16.
**Filename:** this document keeps the name `activity_history.md`. The product name is **Audit Trail**.
**API path:** `GET /api/v1/activity` and `GET /api/v1/activity/verification` stay, so existing clients keep working. The screen is `/app/activity`.

The record is an append-only, hash-chained log of reads, writes, deletes, and exports of patient-derived data. It is operational traceability for a research prototype. It is not a regulatory audit system.

The sentence below is `AUDIT_TRAIL_DISCLAIMER` in `backend/app/services/audit_chain.py` and `frontend/src/lib/audit.ts`. The list response copies it into `scope_note`. The page renders `scope_note` verbatim.

> Access and modification events are recorded and hash-chained. This record is for operational traceability in a research prototype. It has not been assessed against 21 CFR Part 11, HIPAA technical safeguards, or any other regulatory audit standard.

Nothing in the application calls the chain immutable, claims 21 CFR Part 11 or HIPAA compliance, or says the prototype is ready for departmental or clinical deployment.

---

## 1. Roles

Stored on `users.role`. Machine values and display names:

| Value | Display name |
|---|---|
| `attending_radiologist` | Attending radiologist |
| `resident` | Resident |
| `oncologist` | Oncologist |
| `researcher` | Researcher |
| `auditor` | Auditor |

Signup and migration both set `researcher`. Open registration has no credentialing step, so a new account is not an attending radiologist, an oncologist, or an auditor. A missing or blank role is filled with `researcher` at startup. A stored value that is not one of the five (`superuser`, empty after a hand edit that bypasses the check) grants no permissions.

`unrecorded` is not a role and not a permission. It is the `actor_role` written onto events that existed before this column, so a historical row is not labelled with a role the account did not have at the time.

Users cannot set a role on signup (`extra=forbid` rejects a `role` field), on profile update (name only), or through any HTTP route. `AuthService.assign_role` exists for an operator running code against the database. It is not mounted. There is no public administrator API and no role that can change another account's role.

## 2. Permission matrix

Checks live in `backend/app/auth/authorization.py`. A route dependency calls `require_permission` before the handler loads a record. The frontend hiding a control is not authorization.

| Permission | Attending | Resident | Oncologist | Researcher | Auditor |
|---|---|---|---|---|---|
| `patient_data.read` | yes | yes | yes | yes | yes |
| `case.write` | yes | yes | yes | yes | |
| `case.delete` | yes | | | yes | |
| `segmentation.write` | yes | yes | | yes | |
| `reference.write` | yes | yes | | yes | |
| `subject.write` | yes | | yes | yes | |
| `clinical.write` | yes | | yes | yes | |
| `rano.write` | yes | | yes | yes | |
| `treatment.write` | yes | | yes | yes | |
| `export` | yes | yes | yes | yes | |
| `audit.read` | yes | yes | yes | yes | |

`case.write` covers creating a case, uploading MRI, completing a study, assigning a timepoint, and starting prediction. `segmentation.write` covers measurements, key images, corrections, and captures. `clinical.write` covers pathology and clinical context. `export` covers CSV, report PDF, tumor-board PDF, and `download=true` on a file route.

**Unresolved policy.** `attending_radiologist` and `researcher` currently hold the same owner-scoped set. Restricting the default research account would remove capabilities the product already had, and there is no public way to restore them. Resident, oncologist, and auditor are narrower. That equality is a credentialing decision left open, not a decorative label.

No permission grants a global bypass. An unknown role is an empty set.

## 3. Ownership stays absolute

`owner_id` is unchanged. A role never opens another account's case, subject, result, volume, correction, report, pathology, clinical context, RANO row, treatment event, reference volume, or measurement.

- Own record and allowed permission: the handler runs.
- Own record and denied permission: 403 `ROLE_FORBIDDEN`, before the body is returned. A denied write does not record a successful change.
- Another account's id and an allowed permission: 404, the same as before. The handler's owner filter still applies.
- Another account's id and a denied permission: 403. The permission check runs before lookup, so a denied role does not learn whether the id exists.

The audit list is the signed-in account's events. Verification walks the whole chain and does not return another account's event bodies.

## 4. Read-route inventory

A successful read of patient-derived data is recorded with `ActivityService.record_read` after the ownership check succeeds. `detail` carries an artifact name, a capture id, or `limit`/`offset`. It does not carry clinical values, MRI bytes, report text, or symptoms.

| GET | Event |
|---|---|
| `/api/v1/cases` | `case.listed` (`entity_id` is the owner id) |
| `/api/v1/cases/{case_id}` | `case.viewed` |
| `/api/v1/cases/{case_id}/artifacts/{artifact}` | `case.volume_viewed` |
| `/api/v1/cases/{case_id}/measurements` | `measurement.viewed` |
| `/api/v1/cases/{case_id}/key-images` | `key_image.viewed` |
| `/api/v1/cases/{case_id}/rano` | `rano.viewed` |
| `/api/v1/cases/{case_id}/reference-volume` | `reference_volume.viewed` |
| `/api/v1/cases/{case_id}/reference-volume/file` | `reference_volume.file_viewed` |
| `/api/v1/cases/{case_id}/tumor-board-packet` | `tumor_board.viewed` |
| `/api/v1/subjects` | `subject.listed` |
| `/api/v1/subjects/{subject_id}` | `subject.viewed` |
| `/api/v1/subjects/{subject_id}/timeline` | `subject.timeline_viewed` |
| `/api/v1/subjects/{subject_id}/rano` | `rano.series_viewed` |
| `/api/v1/subjects/{subject_id}/treatment` | `treatment.viewed` |
| `/api/v1/subjects/{subject_id}/pathology` | `pathology.viewed` |
| `/api/v1/subjects/{subject_id}/clinical-context` | `clinical_context.viewed` |
| `/api/v1/subjects/{subject_id}/resection` | `resection.viewed` |
| `/api/v1/results/{result_id}` | `result.viewed` |
| `/api/v1/results/{result_id}/measurements` | `result.measurements_viewed` |
| `/api/v1/results/{result_id}/report` | `report.viewed` |
| `/api/v1/results/{result_id}/classification` | `result.classification_viewed` |
| `/api/v1/results/{result_id}/who-grade` | `result.who_grade_viewed` |
| `/api/v1/results/{result_id}/artifacts/segmentation` inline | `segmentation.viewed` |
| `/api/v1/results/{result_id}/artifacts/segmentation-corrected` inline | `segmentation.corrected_viewed` |
| `/api/v1/results/{result_id}/captures` | `capture.listed` |
| `/api/v1/results/{result_id}/captures/{capture_id}` inline | `capture.viewed` |
| `/api/v1/results/{result_id}/export/structure-eligibility` | `structure_export.eligibility_viewed` (coalesced) |

`download=true` on segmentation, corrected segmentation, or a capture is an export (`export.segmentation`, `export.segmentation_corrected`, `export.capture`) and requires `export`. It is not also recorded as a read. CSV measurements, the report PDF, and the tumor-board PDF are exports only.

A DICOM-SEG or RT Structure Set export records `export.dicom_seg` or `export.dicom_rtstruct`. A **refused** structure export records `export.structure_refused` with the reason code in `detail`: "this case could not produce a conformant object" is part of its history, not an absence of one. Building a FHIR or HL7 payload records `interop.fhir_report_built` or `interop.hl7_oru_built`, each noting that the payload was **not transmitted**; a transmission attempt records `interop.transmission_refused`. Inbound molecular data records `interop.molecular_received` with counts only, and `interop.molecular_filled` with `changed_fields` when a reader applies the fields that replaced no human entry. No conflict is ever applied, so no conflict is ever recorded as a write.

These GETs are not patient-data reads and are not logged as one: `/api/v1/health`, `/api/v1/model/info`, `/api/v1/auth/me`, `/api/v1/jobs`, `/api/v1/jobs/{job_id}`, `/api/v1/activity`, `/api/v1/activity/verification`, `/api/v1/deidentification/profiles/ingest-nifti-v1`. The profile inventory names fields and does not return a case. Job polling is authorized with `patient_data.read` and writes no event. Listing the trail does not record a read of the trail.

An inline volume or segmentation response still sends bytes to the viewer. That is a read. An auditor can open it and cannot export CSV or PDF. Repeated fetches of the same volume, segmentation, reference file, capture, classification, WHO-grade payload, or structure-export eligibility probe inside 15 minutes reuse the existing success event instead of appending another row. Opening a case is not coalesced. A case open is not a download.

## 5. Event semantics

Each row stores `event_id`, monotonic `sequence`, `occurred_at`, `user_id` (the owner whose account the event belongs to), `actor_role` at event time, `action`, `entity_type`, `entity_id` (plain string, not a foreign key), `changed_fields` (sorted field names, never values), `detail` (short operational note), `request_id` when the request middleware set one, `outcome`, `prev_hash`, and `event_hash`.

`outcome` is `recorded` for a write or export and `success` for a read. A failed ownership check is not a successful read and is not written. A write that the service refuses is not written as a success.

`actor_role` is copied onto the row. Changing the account's role later does not rewrite past events.

Ingest de-identification records `case.ingest_deidentified` after a study volume is stored under `ingest-nifti-v1`. `detail` is the profile label and the modality slot. It does not include header text or the client filename. `case.ingest_rejected` is recorded when the profile refuses the file (`METADATA_REQUIRES_REVIEW`). `detail` is the reason code. A file that is not a NIfTI stays `INVALID_NIFTI` and does not use that action.

The retention sweep, when an operator has configured it, records `retention.sweep_started`, `retention.case_deleted`, `retention.skipped_active_job`, `retention.skipped_ineligible`, `retention.files_orphaned`, `retention.case_failed`, `retention.sweep_completed`, and `retention.sweep_failed`. Case events are filed under the account that owned the case so that account's audit trail shows the removal. `actor_role` is `retention_sweep`, which is not a user role and grants no permission. Sweep-level events have no account. `detail` is a reason code or a count (`active_job`, `timestamp_unusable`, `case_files_orphaned`, `jobs=N`, `window_days=N`). It does not include filenames, header text, or patient demographics. A user deleting their own case still records `case.deleted` with that user's role. See [docs/retention_sweep.md](docs/retention_sweep.md).

Job recovery records `job.recovered`, `job.requeued`, and `job.recovery_failed` under the case owner's account. `actor_role` is `job_recovery`, which is not a user role and grants no permission. `detail` is `job_id` plus a reason code (`completed_from_result`, `interrupted_before_result`, `case_missing`, `retry_exhausted`, `outputs_uncertain`). It does not include file contents or patient demographics. Changing the database engine does not make this chain immutable or regulatory-grade. Historical hashes are copied as they are. See [docs/infrastructure_postgres_queue.md](docs/infrastructure_postgres_queue.md).

## 6. Append-only

There is no update and no delete route for events, and no service method that edits one. `POST`, `PUT`, `PATCH`, and `DELETE` on `/api/v1/activity` and `/api/v1/activity/verification` are unrouted. Deleting a case or a subject does not cascade into `activity_events`. A correction to the record of an event would be a new event.

Users cannot delete, update, or suppress their own rows. A query parameter, header, or client flag does not turn recording off.

## 7. Hash and canonical form

Algorithm: SHA-256. The digest is the hex SHA-256 of the UTF-8 canonical JSON of one object, with this field order:

`hash_alg`, `sequence`, `event_id`, `user_id`, `actor_role`, `occurred_at`, `action`, `entity_type`, `entity_id`, `changed_fields`, `detail`, `request_id`, `outcome`, `prev_hash`.

`hash_alg` inside the payload is the string `sha256`. JSON uses `ensure_ascii=True`, separators `( ",", ":" )`, and JSON null for a missing value. `changed_fields` is the stored comma-separated sorted string, or null. Timestamps are UTC `YYYY-MM-DDTHH:MM:SS.ffffffZ`. A naive datetime is treated as UTC. The digest does not depend on Python dict insertion order.

The predecessor of sequence 1 is the genesis value: 64 hex zeros. It is not itself a digest.

## 8. Genesis and chain head

`audit_chain_head` is one row, `id = 1`, holding the latest `sequence` and `event_hash`. A fresh database starts at sequence 0 and the genesis hash, with `event_count` 0. Verification of that state is valid.

## 9. Concurrency

Appends serialize on the head row: `UPDATE audit_chain_head SET sequence = sequence WHERE id = 1`, then read the head, insert the next sequence, set `prev_hash` from the head (genesis when the head is 0), compute the digest, advance the head, and flush. The insert and the head update commit in the same transaction. The sequence comes from that row, not from a process-local counter. SQLite is opened with a 30-second busy timeout so a second writer waits. A unique index on `prev_hash` rejects a second row that names the same predecessor. The code does not assume SQLite's default isolation is enough on its own.

## 10. Verification

`verify_chain` walks every event in sequence order and recomputes each digest. It does not update, delete, or repair a row. It reports the first invalid sequence and a reason:

`invalid_genesis`, `sequence_gap`, `previous_hash_mismatch`, `missing_event_hash`, `payload_hash_mismatch`, `missing_chain_head`, `chain_head_mismatch`.

A missing middle row is reported as `sequence_gap` before the predecessor check, because the next row's `prev_hash` still names the deleted event. `checked_through_sequence` is the last good sequence, or 0 when the first event fails. `scope` is `full_chain`. The UI says the chain is verified only when `valid` is true, and it shows an integrity warning otherwise, including the last verified sequence.

Deleting the tail and rewinding the head to the new tail leaves a prefix that still verifies. The verifier cannot see a row that is no longer there and whose head was moved to match. That is an operator trust boundary, not a silent repair.

## 11. Historical migration

Startup calls `ensure_audit_chain` after the additive columns in `backend/app/db/session.py`:

- `users.role` `VARCHAR(32) NOT NULL DEFAULT 'researcher'`
- `activity_events.actor_role`, `prev_hash`, `event_hash`, `request_id`, `outcome`

Existing users with a null or blank role become `researcher`. User ids, ownership, and sessions are not rewritten. Existing event payloads, timestamps, and sequences are not rewritten. Only a trailing run of rows that have no `event_hash`, after a prefix that already verifies, is hashed. Those filled rows get `actor_role = unrecorded` and `outcome = recorded`. Their hashes are a retrospective integrity baseline. They are not evidence the rows were tamper-evident before the migration. A hole in front of an already-hashed row is left alone. The head moves forward to the last chained sequence and is never rewound by migration. A second startup does not rehash a row that already has `event_hash`.

## 12. Failure handling

Writes and exports use `record`. It appends inside a savepoint and swallows a failure so a deletion, export, or save still completes. The dropped event is logged.

Reads of patient-derived data use `record_read`. The event is committed with the request. If the append fails, the handler raises `503 AUDIT_UNAVAILABLE` and the response is not a successful unaudited read. The savepoint is rolled back before that error, so a failed attempt is not committed when the session commits the `AppError`.

## 13. Trust boundary

The chain detects a modified payload, a modified hash, a broken predecessor, a reorder that changes sequence or payload, a gap, an invalid genesis link, and a head that does not match the last row. It does not provide absolute immutability. Anyone who can rewrite the database file can rewrite a consistent prefix. It has not been assessed against 21 CFR Part 11, HIPAA technical safeguards, or any other regulatory audit standard. SQLite remains a single-writer database. PostgreSQL is item 19 and is not part of this work.

## 14. What the screen shows

The nav label and the page heading are **Audit Trail**. Each row shows the actor's role at event time, the action, whether it was a read, write, delete, or export, the entity type, the entity id, the timestamp, and the sequence. Field names are shown. Clinical values are not. Verification shows the scope `full chain` and the sequence it reached. A failed verification is an integrity warning. The account page shows the role and does not offer a control to change it.

Pathology and subject warnings say ingest de-identification does not clear those free-text fields. They no longer say there is no audit trail, and they no longer say the application has no de-identification.
