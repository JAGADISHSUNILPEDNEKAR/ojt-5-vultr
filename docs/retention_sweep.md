# Retention sweep

**Status:** shipped as target.md item 18. Completes P0-8.
**Scheduler:** one in-process asyncio task beside the inference worker.
**Coordination:** on PostgreSQL the sweep takes session advisory lock `190720` so a second API replica skips the pass. Job submission and case deletion take transaction advisory lock `190719` through the row commit. SQLite uses the `coordination_locks` row plus the process thread lock. A `QUEUED` or `RUNNING` job is still the 409, including a job delivered by Redis.

This is operational cleanup for a research prototype. It is not a regulatory retention program. It has not been assessed against HIPAA, GDPR, or any clinical-record retention schedule. Turning it on does not make the prototype fit for departmental or clinical use.

## What is eligible

The clock is `cases.created_at`: when the case row was stored.

| Timestamp | Used? | Why |
|---|---|---|
| `created_at` | Yes | The moment this application stored the case |
| `updated_at` | No | Last mutation of the case row (upload, validation, edits). Not last use |
| `study_date` | No | A clinical date a person typed. Nullable. Not storage age |
| Last access | No | The application does not record one, and this item does not add one |

A case is eligible when `created_at` is a real timestamp and `created_at <= now - RETENTION_WINDOW_DAYS`. The instant exactly at the cutoff is eligible. A newer timestamp is left alone.

`cases.created_at` is `NOT NULL`, so a missing timestamp cannot be stored. The candidate query also excludes nulls. A non-null value that is not a timestamp (`not-a-date`, an empty string, any other unparseable text, or a number SQLite stored in place of a date) is not eligible. The sweep records `retention.skipped_ineligible` with detail `timestamp_unusable` and leaves the row in place. It does not treat a missing or broken clock as expiry.

The sweep does not rewrite `ingest_deidentification_json`. Deleting a case removes that row, including its ingest record, through the existing delete. A case that is not eligible keeps the value it had, including `not_recorded`.

## What is not a retention period

Three different settings:

| Setting | Unit | Default | Meaning |
|---|---|---|---|
| `RETENTION_SWEEP_ENABLED` | boolean | `false` | Master switch |
| `RETENTION_WINDOW_DAYS` | whole days | unset | How old `created_at` must be before a case may be deleted |
| `RETENTION_SWEEP_INTERVAL_SECONDS` | seconds | `3600` | How often the task wakes |
| `RETENTION_SWEEP_BATCH_SIZE` | cases | `25` (max 200) | How many oldest cases one wake inspects |

There is no default window. The repository does not contain an approved retention period, so the task ships disabled. Setting the flag without a window does not delete anything and does not start the task. An operator has to choose the number of days and review it before enabling destructive cleanup.

`RETENTION_WINDOW_DAYS=0` is rejected at startup. To keep cleanup off, leave `RETENTION_SWEEP_ENABLED` false.

The interval is not the policy. A 30-day window checked every hour still deletes only cases whose `created_at` is at least 30 days old.

## How a wake runs

1. Wait the interval. The process does not delete cases during startup, including when no case is eligible.
2. Read the oldest `RETENTION_SWEEP_BATCH_SIZE` cases that have a non-null `created_at`, ordered by `created_at` then `case_id`.
3. Re-read each timestamp and skip anything that is inside the window or not a timestamp.
4. Call `CaseService.delete_case` for each eligible case. That is the same function as `DELETE /api/v1/cases/{case_id}`.
5. Wait the interval again.

One wake does not overlap another wake in this process. A case that fails does not stop the rest of the batch. A failed wake is logged and the task waits the interval again. It does not spin.

The task is not a second inference worker. `INFERENCE_WORKERS` stays the inference pool. Celery and Redis are not used.

## Active jobs

`delete_case` refuses a case that has a `QUEUED` or `RUNNING` job with `409 CASE_HAS_ACTIVE_JOB`. The sweep does not catch that and delete anyway. It records `retention.skipped_active_job` with detail `active_job` and tries that case again on a later wake, after the job is no longer active.

Job submission and the deletion check share one process lock. The lock covers the check and the database commit. A job cannot be committed after the check has decided the case is idle and before the case rows are committed. The single worker only reads files for a job that is already `QUEUED` or `RUNNING`, and those states are the 409 guard. The lock is not held during filesystem removal: by then the case row is gone, so a new job cannot attach to it.

The public delete route is unchanged. It is still owner-scoped, it still returns 404 for another account's case, and it still returns 409 while that case's own job is queued or running. There is no HTTP route that runs the sweep.

## Rows, then files

`delete_case` resolves the stored case directory and refuses path traversal, a symlink that resolves outside the upload root, and a deletion of a storage root. That check happens before any row is deleted.

It then deletes the case row. Jobs, results, case files, and the other case-owned rows go with it through the existing cascades. The subject row is not a case-owned row and stays. The deletion is committed before the directory is removed.

If removing the directory raises `OSError`, the rows stay deleted. The log line is `case_files_orphaned`. The sweep also records `retention.files_orphaned` with that same detail. A later wake does not recreate the row and does not use the leftover directory as a reason to touch any other case. The orphan directory is an operator problem; the sweep has no row left to retry.

A directory that is already missing is not an error. The rows are still deleted.

## Activity

Every sweep action is an activity event, written through `ActivityService.record` onto the same hash chain as item 16. Write events stay best-effort: a dropped event is logged and is not described as stored. The chain is tamper evidence for someone who does not control the database file. It is not an immutable or regulatory audit record.

| Action | Entity | Detail |
|---|---|---|
| `retention.sweep_started` | `retention` (the sweep id) | `window_days`, `interval_seconds`, `batch` |
| `retention.case_deleted` | `case` | `jobs=N` |
| `retention.skipped_active_job` | `case` | `active_job` |
| `retention.skipped_ineligible` | `case` | `timestamp_unusable` |
| `retention.files_orphaned` | `case` | `case_files_orphaned` |
| `retention.case_failed` | `case` | an error code, or `unexpected` |
| `retention.sweep_completed` | `retention` | the count line |
| `retention.sweep_failed` | `retention` | `sweep_failed` |

Case events use the owning account's id so that account's audit trail lists them. `actor_role` is `retention_sweep`. That value is not one of the five user roles and it grants nothing. Sweep-level events have a null account. A manual delete still records `case.deleted` under the signed-in user's role.

Payloads carry no filenames, no NIfTI header text, and no patient demographics.

## Operating it

```bash
RETENTION_SWEEP_ENABLED=true
RETENTION_WINDOW_DAYS=90
RETENTION_SWEEP_INTERVAL_SECONDS=3600
RETENTION_SWEEP_BATCH_SIZE=25
```

`90` above is an illustration, not a recommended clinical period. Pick the number deliberately.

Startup log when the task is running:

`retention_sweep_started` with `status` `window_days=…;interval_seconds=…;batch=…`

Startup log when it is not:

`retention_sweep_disabled` with `reason` `disabled` or `window_not_configured`

A finished wake logs `retention_sweep_completed` with the same count line stored on the activity event: `examined`, `deleted`, `skipped_active_job`, `skipped_ineligible`, `files_orphaned`, `unexpected`. A wake that throws logs `retention_sweep_failed`. Those log lines do not include case ids. `case_files_orphaned` is the existing deletion log and still includes the case id, because that is the line operators already use to find a leftover directory.

Shutdown sets the stop flag, waits for the current wake (up to 30 seconds), then cancels the task and waits for it. The inference worker is stopped after that.

## Storage limits

The deployment is one container and SQLite. The filesystem is ephemeral unless a persistent disk is attached.

A wake can remove case rows from the current database file and directories under the current upload root. It cannot promise that a deleted file stays deleted across a container restart that loses the disk, and it cannot promise that a restart which loses the database still deletes files that were only on a previous disk. A persistent volume and a backup policy are deployment concerns. This sweep is not either of those.
