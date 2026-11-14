# PostgreSQL and the external job queue

Target.md item 19. PostgreSQL is the supported application database. Redis Streams deliver job ids. Job status stays in PostgreSQL. One GPU lease is the concurrency limit.

This is a research prototype. Moving the database and the queue does not make it a medical device, and it does not make the audit trail immutable or regulatory-grade.

## 1. Previous and current architecture

Previously the application stored rows in SQLite and kept job ids in a process-local `asyncio.Queue`. One process ran inference. A crash dropped every id that had not been picked up, and a `QUEUED` or `RUNNING` row could sit forever. A second API process could not see that queue. SQLite was also the wrong database for several concurrent readers, and a Space disk can disappear on restart.

Now:

- PostgreSQL holds users, cases, jobs, results, and the audit chain.
- A job insert and an outbox row commit in one transaction.
- A publisher process sends `{job_id}` to Redis. Nothing else goes in the message: no volume, no name, no MRN, no result.
- `python -m app.worker` claims the job in PostgreSQL, holds the GPU lease, and runs inference.
- Recovery runs at worker start and every 15 seconds. A live lease is left alone.

`APP_ROLE=all` with SQLite and no `REDIS_URL` is still how tests and the Hugging Face entry boot. That broker is in-memory. It is not durable and it is not shared. It is not the deployment described here.

## 2. PostgreSQL

Compose uses Postgres 16. The integration tests for this item ran against PostgreSQL 15.15 on the developer machine. The application uses SQLAlchemy with the `postgresql+psycopg` driver.

```text
DATABASE_URL=postgresql+psycopg://mts:PASSWORD@postgres:5432/mts
```

`postgres://`, `postgresql://`, and `postgresql+psycopg2://` are rewritten to `postgresql+psycopg://`. The engine uses `pool_pre_ping`, pool size 5, and max overflow 10.

Schema upgrades are versioned in `schema_migrations`:

- `0001_baseline` creates any missing table and does not alter one that already exists.
- `0002_queue_infrastructure` adds queue columns that are still missing and seeds `coordination_locks` and `resource_leases`.

`create_all()` is not the production upgrade path. Startup calls `upgrade()` and then the existing audit-chain backfill, which hashes only a trailing suffix whose `event_hash` is null. It does not rewrite a hash that is already stored. Startup does not copy a SQLite file.

## 3. Redis Streams

Compose uses Redis 7 with AOF (`appendonly yes`). The stream is `mts:jobs`. The consumer group is `mts-workers`.

Delivery is at least once. Redis does not provide exactly-once delivery, and this design does not claim it.

- Publish is `XADD` of a single field, `job_id`.
- A worker reads with `XREADGROUP` count 1, so it does not prefetch a pile of jobs.
- Ack is `XACK` after the handler returns.
- A message that stays pending longer than `QUEUE_VISIBILITY_TIMEOUT_SECONDS` can be taken with `XAUTOCLAIM`.
- A second delivery of the same id claims the row only if it is still `QUEUED`, or if this same worker already owns an unexpired lease. Otherwise the handler does not run inference.

Celery was not added. Job status must stay in PostgreSQL, and a Celery result backend plus prefetch would fight the single GPU lease.

## 4. Environment variables

| Variable | Role |
|---|---|
| `DATABASE_URL` | PostgreSQL URL in deployment. SQLite URL for a single process |
| `REDIS_URL` | Redis URL. Empty selects the in-memory broker |
| `APP_ROLE` | `api`, `worker`, or `all` |
| `LEASE_TTL_SECONDS` | How long a GPU lease and a job lease last without a heartbeat. Default 120. Minimum 2 |
| `LEASE_HEARTBEAT_SECONDS` | Heartbeat interval. Must be shorter than the TTL. Default 15 |
| `QUEUE_VISIBILITY_TIMEOUT_SECONDS` | When a published id is published again. Default 120 |
| `MAX_JOB_RECOVERY_ATTEMPTS` | How many times an interrupted job with no result may be requeued. Default 1 |
| `UPLOAD_DIR` | Shared case files. The API and the worker must see the same directory |
| `INFERENCE_WORKERS` / `MAX_CONCURRENT_JOBS` | Kept for the existing settings check. They do not raise the GPU lease above 1 |

`mts-local-dev` in the compose files is a local default. Change it before any shared or long-lived deployment. It is not a production secret.

## 5. Database migration command

```text
python -m app.db.sqlite_to_postgres \
  --source sqlite:////absolute/path/app.db \
  --target postgresql+psycopg://USER:PASSWORD@HOST:5432/DB
```

Run this yourself. Application startup will not.

The source is opened with SQLite URI mode `ro`. The command does not delete or overwrite it. The target must already be empty of application rows. Seed rows in `coordination_locks` and `resource_leases` are replaced from the source when the source has those tables. The copy is one PostgreSQL transaction. A failure rolls that transaction back, prints `migration failed`, and leaves the source in place. Fix the cause and run the command again against the same empty target. A second successful copy is refused, because the target is no longer empty.

Primary keys, owner ids, timestamps, JSON text, nulls, job rows, and audit hashes are copied. Hashes are not recomputed. After the commit, serial sequences for `activity_events`, `reader_measurements`, `key_images`, and `slice_captures` are moved to the copied maximum when PostgreSQL has a sequence for that column.

The command prints a row count per table.

## 6. Data verification

After the command:

- The printed count for each table matches a `SELECT COUNT(*)` on the source and the target.
- `activity_events.sequence`, `event_hash`, and `prev_hash` match the source row for row.
- `verify_chain` on the target is valid. A chain that does not verify aborts the copy before commit.
- `cases.ingest_deidentification_json` matches, including null (`not_recorded` for cases stored before the profile existed).
- The source file is still present.

An empty event table is not a failed chain. There is nothing historical to re-hash.

## 7. Backup and rollback

Before a copy, take a file copy of the SQLite database and a `pg_dump` of the target if it already holds anything you need. The copy refuses a non-empty target, so the usual rollback is: drop or truncate the PostgreSQL application tables, restore from `pg_dump` if you had one, and leave the SQLite file where it is. Do not point `DATABASE_URL` at PostgreSQL until the counts and the chain check above have been read.

PostgreSQL backups after cutover are `pg_dump` of the application database. Redis AOF is the broker's own persistence. The case files under `UPLOAD_DIR` are a third store. A database backup without the files, or files without the database, is not a complete restore. The Hugging Face Space disk is still ephemeral; this item does not move that entry off SQLite.

## 8. Worker startup and shutdown

```text
APP_ROLE=worker python -m app.worker
```

The API process (`APP_ROLE=api`) publishes and does not load checkpoints. Do not run a second `APP_ROLE=all` beside a worker: both would try to take the GPU lease, and the one that wins loads the weights.

Startup order: PostgreSQL, Redis, then the API and one worker per GPU. The worker takes the lease before it loads models. SIGTERM stops new reservations, waits up to 30 seconds for the in-flight handler, then releases the lease. SIGKILL skips that release. The lease expires, and the next recovery pass handles the job.

## 9. Publication and delivery

1. The API inserts the job as `QUEUED` and the outbox row as `pending`, then commits.
2. The publisher sends the job id. On success the outbox becomes `published`.
3. On broker failure the row stays `pending`, `attempts` increases, and `available_at` backs off up to 60 seconds. The job stays `QUEUED`.
4. The worker loads the job from PostgreSQL and claims it.
5. Ack happens after the handler returns. A crash before ack leaves the Redis message pending for `XAUTOCLAIM`.

The database commit and the Redis publish are not one transaction. The outbox is what closes that gap. A published id that nobody consumes is reset to `pending` after the visibility timeout, including while the process stays up.

## 10. Crash recovery

| State | What recovery does |
|---|---|
| `QUEUED`, case gone | `FAILED`, `JOB_INTERRUPTED` |
| `QUEUED`, outbox pending or missing | Stays `QUEUED`. A missing outbox row is created |
| `QUEUED`, published longer ago than the visibility timeout | Outbox returns to `pending` and is published again |
| `RUNNING`, lease unexpired and `worker_id` set | Left running |
| `RUNNING`, a result row exists | `COMPLETED`. Inference is not run again |
| `RUNNING`, no result, output directory removed | `QUEUED` again, `attempt` incremented, one time by default |
| `RUNNING`, output directory still present after a failed delete, or already requeued once | `FAILED`, `JOB_INTERRUPTED` |

A worker whose lease is gone raises internally and does not write the failure itself. Recovery owns that job, so a stale process and a new worker do not both finish it. `commit_allowed` is false unless this process still holds the GPU row and the job lease.

Activity actions are `job.recovered`, `job.requeued`, and `job.recovery_failed`. The actor is `job_recovery`, which is not a role and has no permissions.

## 11. GPU concurrency

The limit is 1. It is a constant, `GPU_CONCURRENCY_LIMIT`, not an environment variable. Parallel inference can exhaust one GPU. This item did not measure a safe higher number, so the limit was not raised.

The lease is one `resource_leases` row named `gpu`. The worker holds it from startup until shutdown or until the heartbeat stops. Releasing it between jobs would let a second process load a second copy of the weights onto the same GPU. The worker acquires it before loading checkpoints and before reading a volume into the model. Classification and WHO-grade run inside that same job, under the same hold. A second process's `try_acquire_gpu` fails while the lease is unexpired.

`INFERENCE_WORKERS` and `MAX_CONCURRENT_JOBS` remain in settings. They do not grant a second GPU slot.

There is no separate CPU job class. A job that reaches inference takes the same slot.

## 12. Retention and deletion

`CaseService.delete_case`, the 409 `CASE_HAS_ACTIVE_JOB`, rows-then-files, and `case_files_orphaned` are unchanged. `QUEUED` and `RUNNING` still block deletion, including a job that Redis has not delivered yet and a job whose worker holds the GPU lease.

On PostgreSQL, submission and deletion take transaction advisory lock `190719` until the row commit. Two API processes cannot pass the idle check at the same time. The sweep takes session advisory lock `190720` and skips the pass when another replica holds it. Recovery takes transaction advisory lock `190721`. SQLite uses the `coordination_locks` rows (`case_files`, `job_recovery`) plus the original thread lock. The sweep actor remains `retention_sweep`.

## 13. Health and logs

`GET /api/v1/health` still returns `status: ok` when the database answers. It also returns `database` (`ok` or `error`), `broker` (`ok`, `error`, or `memory`), `worker` (`embedded`, `available`, or `unavailable`), and `gpu_concurrency_limit` (1). A failed database probe is HTTP 503 and `status: unavailable`. The home page shows database, queue, and worker when those fields are present.

Log events use job ids and reason codes. They do not include voxel data, names, MRNs, or upload header text. Useful messages include `job_enqueued`, `queue_publication_failed`, `queue_publication_retry`, `job_delivered`, `gpu_lease_acquired`, `gpu_lease_denied`, `inference_started`, `job_requeued`, `job_recovered_completed`, `job_recovery_failed`, `gpu_lease_expired`, `worker_shutdown`, and `broker_unavailable`.

## 14. Scaling

Run one API replica or several. Run one worker per GPU, and only one worker for one GPU. A second worker on the same GPU blocks on the lease and must not be used to add throughput. Do not scale `APP_ROLE=all`.

The API and the worker share `UPLOAD_DIR`. Splitting them onto hosts with different disks will make the worker fail the job because the volumes are not there.

## 15. Persistent storage

| Store | What it holds | What a restart loses if it is ephemeral |
|---|---|---|
| PostgreSQL volume | Rows, including the audit chain and the outbox | The application record |
| Redis AOF volume | Pending and queued job ids | In-flight delivery. Committed jobs remain recoverable from PostgreSQL |
| `UPLOAD_DIR` volume | NIfTI inputs and job outputs | The files a row points at |

The in-memory broker has no volume. Do not use it for more than one process.

## 16. Known limitations

- Docker Compose was updated and was not started here. Docker was not available in the environment where this item was verified.
- The GPU limit of 1 was not established by measuring a second concurrent inference on a real accelerator. It is the previous safety position, enforced across processes.
- A handler that passes `JOB_TIMEOUT_SECONDS` is still failed while the inference thread may still be running. That pre-existing timeout behaviour was not redesigned.
- The Hugging Face `app.py` entry still sets SQLite. It is a single container, not this deployment.
- Duplicate Redis delivery is safe because the claim is idempotent. It is not exactly-once.
- The audit chain still detects a rewrite by someone who does not control the database. PostgreSQL does not make it immutable.
- Item 20 (DICOM/DICOMweb ingest) is not part of this work.
