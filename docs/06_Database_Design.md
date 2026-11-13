# Document 6 — Database / Data Design

## Entity Relationship Diagram

```mermaid
erDiagram
    CASES ||--o{ JOBS : owns
    JOBS ||--|| RESULTS : produces
    RESULTS ||--o{ METRICS : "breaks down into"
    CHECKPOINTS ||--o{ JOBS : "used by"

    CASES {
        uuid case_id PK
        string modalities_present
        boolean has_ground_truth
        timestamp uploaded_at
    }

    JOBS {
        uuid job_id PK
        uuid case_id FK
        string job_type
        string status
        string checkpoint_id
        timestamp created_at
    }

    RESULTS {
        uuid result_id PK
        uuid job_id FK
        string mask_path
        string mesh_path
        float mean_dice
        float mean_hd95_mm
        timestamp created_at
    }

    METRICS {
        uuid id PK
        uuid result_id FK
        string class_name
        float dice
        float hd95_mm
    }

    CHECKPOINTS {
        string checkpoint_id PK
        string dataset_version
        string trained_on_split
        float mean_dice
        float mean_hd95_mm
        timestamp created_at
    }
```

*(See `ERD_diagram.png` for the rendered version of this diagram.)*

## Database Schema Specification

### Table: `cases`
| Field | Type | Constraint | Description |
| :--- | :--- | :--- | :--- |
| `case_id` | UUID | Primary Key, Default `gen_random_uuid()` | Opaque, non-guessable case identifier |
| `modalities_present` | TEXT[] | Not Null | Which of T1/T1ce/T2/FLAIR were uploaded |
| `has_ground_truth` | BOOLEAN | Default `false` | Whether a `seg` file was provided |
| `uploaded_at` | TIMESTAMPTZ | Default `NOW()` | Upload timestamp |

### Table: `jobs`
| Field | Type | Constraint | Description |
| :--- | :--- | :--- | :--- |
| `job_id` | UUID | Primary Key | Opaque, server-generated job identifier |
| `case_id` | UUID | Foreign Key (`cases.case_id`) | Target case |
| `job_type` | VARCHAR(20) | `predict` \| `evaluate` | Which pipeline was requested |
| `status` | VARCHAR(20) | `queued`, `running`, `done`, `failed` | Job lifecycle state |
| `checkpoint_id` | VARCHAR(64) | Foreign Key (`checkpoints.checkpoint_id`) | Model version used |
| `created_at` | TIMESTAMPTZ | Default `NOW()` | Timestamp |

### Table: `results`
| Field | Type | Constraint | Description |
| :--- | :--- | :--- | :--- |
| `result_id` | UUID | Primary Key | Result identifier |
| `job_id` | UUID | Foreign Key (`jobs.job_id`), Unique | Owning job (1:1) |
| `mask_path` | TEXT | Not Null | Location of the resampled-back segmentation mask |
| `mesh_path` | TEXT | Nullable | Location of the exported 3D mesh, if generated |
| `mean_dice` | NUMERIC(5,4) | Nullable | Macro-average Dice across foreground classes |
| `mean_hd95_mm` | NUMERIC(6,2) | Nullable | Macro-average HD95 in millimeters |
| `created_at` | TIMESTAMPTZ | Default `NOW()` | Timestamp |

### Table: `metrics`
| Field | Type | Constraint | Description |
| :--- | :--- | :--- | :--- |
| `id` | UUID | Primary Key | Row identifier |
| `result_id` | UUID | Foreign Key (`results.result_id`) | Owning result |
| `class_name` | VARCHAR(30) | Not Null | e.g. `necrotic`, `edema`, `enhancing` |
| `dice` | NUMERIC(5,4) | Nullable | Per-class Dice (nullable when explicitly flagged undefined) |
| `hd95_mm` | NUMERIC(6,2) | Nullable | Per-class HD95 in millimeters |

### Table: `checkpoints`
| Field | Type | Constraint | Description |
| :--- | :--- | :--- | :--- |
| `checkpoint_id` | VARCHAR(64) | Primary Key | e.g. `unet3d-v1-ep180` |
| `dataset_version` | VARCHAR(64) | Not Null | Dataset release identifier used for training |
| `trained_on_split` | VARCHAR(30) | Not Null | e.g. `official_train` |
| `mean_dice` | NUMERIC(5,4) | Not Null | Headline validation Dice |
| `mean_hd95_mm` | NUMERIC(6,2) | Not Null | Headline validation HD95 |
| `created_at` | TIMESTAMPTZ | Default `NOW()` | Registration timestamp |

## Indexing Strategy
* B-tree index on `jobs(case_id)` and `jobs(status)` for fast case lookups and dashboard filtering by job state.
* B-tree index on `metrics(result_id)` for fast per-class metric retrieval on the Results Dashboard.
* Unique constraint on `results(job_id)` to enforce the 1:1 job→result relationship.

## Reference volumes (target.md item 15)

`reference_volumes` is one row per case (`case_id` unique, cascading with the
case). Columns cover the user-selected type (`adc`, `rcbv`, `mrs_map`), the
original filename, the relative storage path, byte size, SHA-256 of the file,
shape, affine, and spacing as JSON, a boolean for header compatibility, the
geometry sentence, and timestamps. The file is `cases/{id}/reference/volume.nii`
or `volume.nii.gz`, outside `input/`. Deleting the row deletes that file only.
The four modality files, segmentation, measurements, and result rows are not
columns of this table and are not updated when it changes. See
`docs/reference_sequences.md`.

## Roles and the audit trail (target.md item 16)

`users.role` is `VARCHAR(32)`, not null, default `researcher`. Existing rows
with a null or blank role are set to `researcher` at startup. The column is
added through `_ADDITIVE_COLUMNS` in `backend/app/db/session.py`.

`activity_events` keeps its monotonic `sequence` primary key and plain-string
`entity_id`. Additive columns: `actor_role`, `prev_hash`, `event_hash`,
`request_id`, `outcome`. A unique index `uq_activity_events_prev_hash` is
created after historical rows are hashed, so a second row cannot name the same
predecessor. Deleting a case or subject does not delete these rows.

`audit_chain_head` is one row (`id = 1`) with `sequence` and `event_hash`.
Startup creates it at sequence 0 and 64 hex zeros when it is missing, then
hashes only a trailing unhashed suffix. A second startup does not rewrite a
row that already has `event_hash` and does not rewind the head. See
`docs/activity_history.md`.
