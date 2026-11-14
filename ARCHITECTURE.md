# Architecture — Phase 6 + Classification

Research / decision-support prototype. **Not a diagnostic device. Not clinically validated.**

## Boundary

Training stays outside the served application — in a separate notebook for the
3D U-Net, and under `training/classification/` for the tumour-type classifier.
This application validates and stores BraTS NIfTI cases, runs them through a
replaceable inference service, extracts quantitative measurements, evaluates
accuracy against ground truth, classifies the tumour type, and visualizes the
result.

Clinical DICOM ingest (`clinical-dicom-v1`) is a separate path. It records
what it can reconstruct and refuses a study before inference when SRI24
registration or skull stripping cannot be reproduced. See
[docs/dicom_architecture.md](docs/dicom_architecture.md).

Two implementations sit behind that boundary, selected by `INFERENCE_BACKEND`:
`MockInferenceService` (synthetic geometric mask, no checkpoint) and
`RealBraTSInferenceService` (the trained 3D U-Net from the notebook). See
[docs/Phase6_Real_Inference.md](docs/Phase6_Real_Inference.md) for the
notebook→production parity table and [docs/16_System_and_Segmentation_Architectures.md](docs/16_System_and_Segmentation_Architectures.md)
for the complete layer-by-layer 3D U-Net and cloud scalable architecture diagrams.

```mermaid
flowchart LR
    User[User] --> FE[React SPA]
    FE -->|REST /api/v1| BE[FastAPI]
    BE --> Cases[CaseService]
    Cases --> Val[NIfTI validation]
    Cases --> Store[Isolated filesystem]
    Cases --> DB[(PostgreSQL)]
    BE --> Queue[Outbox and Redis job id]
    Queue --> Worker[Inference worker, one GPU lease]
    Worker --> Inf[InferenceService protocol]
    Inf --> Mock[MockInferenceService]
    Inf --> Real[RealBraTSInferenceService]
    Real --> Ckpt[(best_model.pth)]
    Worker --> Measure[MeasurementService]
    Worker --> Metrics[MetricsService]
    Worker --> Cls[ClassificationService protocol]
    Cls --> ClsReal[TumourTypeClassificationService]
    Cls --> ClsNone[UnavailableClassificationService]
    ClsReal --> ClsCkpt[(classifier.pth)]
    Worker --> Res[ResultService]
    Res --> Artifacts[segmentation.nii.gz + result.json]
    FE -->|artifact stream| Artifacts
```

The frontend never learns which implementation ran. It sees `inference_source`
(`mock`, `pytorch`, or `unavailable`) and an artifact URL. No frontend file
changed in Phase 6.

## Public API

Ingest endpoints create a case, validate it, enqueue a job, and return **202**:

- `POST /api/v1/predict` — four modalities
- `POST /api/v1/evaluate` — four modalities plus `seg` (Dice/HD95 computed post-inference)

Upload UX needs per-file progress, so these case endpoints are **additive**
(not a competing product API):

- `POST /api/v1/cases`
- `POST /api/v1/cases/{case_id}/files/{modality}`
- `POST /api/v1/cases/{case_id}/complete`
- `GET  /api/v1/cases/{case_id}`
- `POST /api/v1/cases/{case_id}/predict` — 202, or 409 if the case is not READY
- `GET  /api/v1/cases/{case_id}/artifacts/{artifact}` — streams an allowlisted NIfTI
- `GET/POST/DELETE /api/v1/cases/{case_id}/reference-volume` — optional ADC, rCBV, or MRS map, view only
- `GET  /api/v1/cases/{case_id}/reference-volume/file` — that NIfTI; not an artifact name

Subjects and longitudinal comparison:

- `GET    /api/v1/subjects/{id}/rano` — response assessment over the series
- `GET    /api/v1/subjects/{id}/resection` — extent of resection per surgery
- `GET/PUT/DELETE /api/v1/subjects/{id}/pathology` — recorded pathology, reconciled
- `GET/POST /api/v1/subjects/{id}/treatment` — treatment events on the chronology
- `PUT/DELETE /api/v1/subjects/treatment/{event_id}` — edit or remove one event
- `PUT    /api/v1/cases/{case_id}/rano` / `GET` — the reader's entered criteria

- `POST   /api/v1/subjects` — create a subject (a pseudonymous study label)
- `GET    /api/v1/subjects` — the account's subjects
- `GET    /api/v1/subjects/{id}` / `PATCH` — read / rename
- `DELETE /api/v1/subjects/{id}` — 409 while studies are attached; never deletes imaging
- `GET    /api/v1/subjects/{id}/timeline` — studies in time order with volume change
- `PATCH  /api/v1/cases/{case_id}` — assign subject, acquisition date, timepoint label

Activity history:

- `GET /api/v1/activity` — the account's own recorded actions, append-only

Key images:

- `GET/POST /api/v1/cases/{case_id}/key-images` — views worth returning to
- `DELETE /api/v1/cases/key-images/{key_image_id}` — remove one

Captured slice images:

- `GET/POST /api/v1/results/{result_id}/captures` — a PNG of a rendered slice, with the view it is a rendering of
- `GET      /api/v1/results/{result_id}/captures/{capture_id}` — the stored image, hash-checked
- `DELETE   /api/v1/results/{result_id}/captures/{capture_id}` — remove one

Reader measurements:

- `GET/POST /api/v1/cases/{case_id}/measurements` — a reader's own measurements
- `DELETE /api/v1/cases/measurements/{measurement_id}` — remove one

Worklist and deletion:

- `GET    /api/v1/cases` — the account's cases, newest first, paged
- `DELETE /api/v1/cases/{case_id}` — irreversible; 409 while a job is active

Job, result, and report endpoints:

- `GET /api/v1/jobs/{job_id}` — status, progress, `result_id` when COMPLETED
- `GET /api/v1/results/{result_id}` — measurements, evaluation, segmentation availability
- `GET /api/v1/results/{result_id}/measurements` — granular tumor volumes and bounding boxes
- `GET /api/v1/results/{result_id}/report` — diagnostic report summary payload
- `GET /api/v1/results/{result_id}/measurements.csv` — one row per region, as an attachment
- `PUT/DELETE /api/v1/results/{result_id}/correction` — a reader's corrected mask
- `GET /api/v1/results/{result_id}/artifacts/segmentation-corrected` — streams it

## Inference boundary

`backend/app/inference/base.py` defines the `InferenceService` protocol and the
`InferenceResult` dataclass. `app/inference/factory.py` maps `INFERENCE_BACKEND`
to an implementation and is the single construction site, called from
`main.py`'s lifespan. PyTorch is imported only on the `pytorch` path, so mock
mode runs on a host with no torch installed.

`RealBraTSInferenceService` loads its checkpoint once at startup and every job
reuses that in-memory model. If the checkpoint is missing, corrupt, or
architecturally incompatible, startup still succeeds but installs
`UnavailableInferenceService`: `/health` reports `model_loaded: false` and
`inference_source: "unavailable"`, and the ingest endpoints return
**503 `MODEL_UNAVAILABLE`** rather than accepting doomed jobs or silently
falling back to synthetic output.

Execution runs through `JobQueue`. PostgreSQL is the source of truth for job
status. Redis Streams deliver a job id, at least once. One database lease
allows a single worker process to load checkpoints, so two replicas cannot
run inference on one GPU at the same time. The in-process threading lock is
only a backstop inside that process. With no `REDIS_URL` the broker is an
in-memory stand-in used by tests and by a single local process; it does not
survive a crash and it is not shared. See
[docs/infrastructure_postgres_queue.md](docs/infrastructure_postgres_queue.md).

## Frontend (`frontend/`)

- **React + TypeScript + Vite**, Tailwind CSS, strict mode.
- **API client**: every request goes through `src/lib/api.ts`, which resolves its
  origin from `VITE_API_URL` (empty = same-origin / Vite proxy). No component
  hardcodes a host.
- **State**: React local state for UI transitions; URL parameters drive case/job lookup.

**Phase 4 visualization** — entirely in-browser, with no PACS/Orthanc dependency:

- **Parsing**: `nifti-reader-js` + `pako` decode `.nii` and `.nii.gz` into Float32
  arrays, preserving affine and spacing, and retain the original header bytes
  and stored voxel payload for `niftiWriter.ts`.
- **Writing**: `src/lib/niftiWriter.ts` serialises that parsed volume back to
  NIfTI. The contract is below. It does not resample and it does not rebuild
  the affine.
- **2D multiplanar slicing**: `src/lib/sliceExtraction.ts` extracts arbitrary
  axial/coronal/sagittal slices from the flat array, applies percentile window
  normalization, and composites the overlay into an `ImageData` for canvas.
- **Coordinate convention**: NIfTI **RAS+** assumed across all axes. No reorientation,
  no resampling.
- **3D mesh generation**: dependency-free marching cubes in `src/lib/meshGeneration.ts`,
  scaling vertices by voxel spacing, with a per-region triangle budget.
- **3D rendering**: `Three.js` via `react-three-fiber`, with `OrbitControls` for
  rotate / zoom / pan.
- **Keyboard**: `KeyJ` / `KeyL` step the active plane, `KeyI` / `KeyK` cycle planes
  (`src/hooks/useSliceKeyboard.ts`).

### Client-side NIfTI writing

`writeNifti(volume, options?)` in `src/lib/niftiWriter.ts` returns the file
bytes. `options.gzip` wraps them with `pako`. `options.role` is `"volume"` or
`"correction"`. The input volume is not modified.

This is the contract. It is not universal NIfTI support.

| | Supported | Not written |
|---|---|---|
| Container | Single-file NIfTI-1 (`n+1`) and NIfTI-2 (`n+2`), little-endian | `.hdr`/`.img` pairs (`ni1`, `ni2`); big-endian |
| Compression | Uncompressed `.nii`, and `.nii.gz` via `pako` | Anything that is not a valid gzip of those bytes |
| Datatypes | uint8, int16, uint16, int32, float32. float64 round-trips only when every voxel is still the parsed value | RGB, complex, int8, uint32, int64, float128. An edit of float64, or of an int32 value the float32 view cannot hold, is refused |
| Rank | 3D, including a trailing axis of length 0 or 1 | A real 4D (or higher) volume |

The header is the byte string the parser retained, from offset 0 through
`vox_offset`. That includes `dim`, `pixdim` (and qfac), `qform_code`,
`sform_code`, the quaternion and its offsets, `srow_x` / `srow_y` / `srow_z`,
`xyzt_units` (spatial units in the low bits, temporal units in the next),
datatype, bitpix, and `scl_slope` / `scl_inter`. Those fields are not
recomputed from spacing. A rotation, a translation and an anisotropic `pixdim`
therefore survive as stored. `scl_slope` is preserved and is not applied; the
written numbers are the stored voxels, not display-windowed values.

On an unchanged little-endian volume the voxel payload is those original
bytes. An edited volume is re-encoded into the source datatype
only when every original value survives that round trip exactly. A value that
does not fit the datatype is refused.

A correction write (`role: "correction"`) additionally requires every voxel to
be a finite integer in `{0, 1, 2, 4}`. Those are `BRATS_LABELS` in
`src/types/viewer.ts`: background, necrotic core, edema, enhancing tumour.
Label 3 is not remapped to 4. `labelConvention.ts` only explains how an
uploaded ground truth's numbering was read for scoring; the writer does not
apply that reading. The correction endpoint's own set is the same
`{0, 1, 2, 4}`.

The writer also refuses a missing header, a truncated or inconsistent one,
dimensions that are not positive or do not match the voxel array, a non-finite
or singular affine, and spacing that is not finite and non-zero. It does not
resample.

`backend/tests/test_nifti_writer_correction.py` parses a real segmentation with
this writer, submits the file to `PUT /api/v1/results/{id}/correction`, and
checks that the endpoint accepts the geometry and the labels. The model's mask
is not replaced and inference is not run again.

## Classification boundary

A **second, independent pipeline**. `app/inference/classification/base.py`
defines the `ClassificationService` protocol; `classification/factory.py` is
its single construction site, called from `main.py`'s lifespan alongside — and
never coupled to — `build_inference_service`. Nothing under
`app/inference/brats/` is imported or modified by it, so the trained 3D U-Net
cannot be destabilised by anything in the classifier.

It outputs a **tumour type** distribution (meningioma / glioma / pituitary)
over the tumour ROI of the case's T1ce volume — though on the input this
application accepts, that output is not asserted as the study's type; see
*The tumour type is not asserted* below. It predicts **no WHO grade and no
benign/malignant status**: the training dataset (figshare DOI
10.6084/m9.figshare.1512427.v8, CC BY 4.0) carries neither label. Both are
reported on every result as an explicit `not_implemented` status with a
reason, never as an absent field. See
[docs/Classification_Feature.md](docs/Classification_Feature.md).

Both tasks do appear elsewhere in the result, from a different source, and the
`not_implemented` reasons name that source so the two statements do not read
as a contradiction. The **WHO CNS grade** comes from the separate grade
ensemble below. **Benign/malignant** comes from no model at all: it is the
WHO CNS 2021 definition applied to the predicted grade group — every diffuse
glioma of grade 2 and above is malignant — carrying no probability, an
`is_prediction: false` the client reads structurally, and the premise it rests
on (that the tumour is a diffuse glioma, which this system cannot establish).
Neither dataset in this repository carries a malignancy label, so a trained
malignancy classifier was never an option; see
[docs/grade_benign_malignant.md](docs/grade_benign_malignant.md) for the three
implementations that were rejected, and
[docs/grade_dataset_comparison.md](docs/grade_dataset_comparison.md) §8 for why
importing one trained on an external dataset was rejected too.

### The tumour type is not asserted on the input this app accepts

`REQUIRED_MODALITIES` is `(t1, t1ce, t2, flair)`, so a case cannot reach READY
without all four and **every study this application receives is
skull-stripped BraTS-format data at 1.0 mm**. The classifier was trained on
non-skull-stripped clinical T1ce at 0.49 mm. There is therefore no upload path
on which it is in domain, which is why the two domain warnings in
`classification/service.py` are emitted unconditionally rather than detected
per case: the condition they describe is always true.

Hand-checked on 2026-10-01 against ten studies that are glioma by dataset
construction, the classifier returned the correct type on **six** — BraTS 2021
six of seven, **BraTS-Africa nought of three** — against a held-out macro F1 of
**0.958** on its own figshare test split. The gap is the acquisition domain,
not noise.

So `classification/domain.py` decides, on read, whether the prediction may be
stated as this study's tumour type, and on BraTS input the answer is always no.
`ClassificationInfo.call` carries `status: "withheld"` with the reason and the
measurement; the panel renders "Not predicted" in the headline slot and an em
dash for confidence, and still shows the full distribution underneath, framed
as what it measures — the model, not the patient. The prediction object is
never altered or dropped. There is no branch on *which* class was predicted:
suppressing only the answers that look wrong would use ground truth this
system does not have.

**Why the headline and not a caution.** WHO CNS 2021 grades meningioma 1–3.
There is no grade 4 meningioma. A "Meningioma" headline beside the grade
panel's "WHO CNS Grade 4" therefore asserted a pair that cannot exist, with
nothing on screen to say which half was wrong — and a caveat printed under a
3xl class name does not reach the reader who takes the headline, who is
exactly the reader this matters for. Withholding the headline removes the pair
structurally; wording does not.

### A grade probability carries its own reliability

The ensemble returns one number and the threshold turns it into one of two
strings. That step discards two things, and `grade/reliability.py` puts both
back on read. Neither changes the grade, the group or the probability.

**Does the ensemble agree with itself?** The locked primary model is the
arithmetic *mean* of three seeds' probabilities (pre-registration §10, not a
majority vote). The mean can cross the threshold while most members sit on the
other side. Measured on 2026-10-02:

| study | mean | seeds | |
|---|---:|---|---|
| `BraTS-SSA-00040` | 0.5176 | 0.4106 / 0.7762 / 0.3660 | **2 of 3 predict grade 2-3** |
| `BraTS-SSA-00018` | 0.5944 | 0.2292 / 0.8662 / 0.6879 | 1 of 3 predicts grade 2-3 |
| `BraTS2021_00002` | 0.9982 | 1.0000 / 1.0000 / 0.9946 | unanimous |

For `00040` the product displayed "WHO CNS Grade 4" while two of its three
models predicted the opposite. The mean stays the output — it is locked and is
not second-guessed — but `reliability.status` is `"unresolved"`, the headline
is demoted and chipped, and every seed is shown. Seed disagreement qualifies;
it can never overturn.

**Has a probability this size ever been right?** From the model's own
calibration record (75 inner-split patients):

| bin | n | predicted | actually grade 4 |
|---|---:|---:|---:|
| 0.9–1.0 | 49 | 0.970 | **0.959** |
| 0.8–0.9 | 10 | 0.873 | 0.700 |
| 0.7–0.8 | 6 | 0.757 | **0.500** |
| 0.6–0.7 | 2 | 0.623 | **0.500** |
| 0.5–0.6 | **0** | — | **never measured** |

Only the top bin is trustworthy; below 0.8 the observed rate is a coin flip,
and the 0.5–0.6 bin — where both near-threshold Africa studies land — holds no
calibration patients at all. The bins are small and come from the inner
calibration subset rather than the test split, so the panel labels them
indicative rather than a measured error rate.

Shown alongside both, on every completed grade, is the **operating point**:
87 of 98 test studies were called grade 4, specificity 0.4737, trained on 396
grade-4 against 99 lower-grade patients. Grade 4 is this model's majority
answer, so a grade-4 result carries less information than a grade 2-3 one —
and a reader cannot discount it correctly without being told.

### The grade's cohort limit is unconditional

The grade model has **no tumour-type gate** — it grades any segmented study.
An earlier version used the tumour-type prediction in one direction, to
**withhold**: a meningioma or pituitary prediction contradicted the
diffuse-glioma premise, suppressed the malignancy statement
(`status: "withheld"`, no `call`) and put a cohort caution above the grade.

That machinery is intact and still reachable through `input_domain`, but **it
no longer fires on any real case**, because the tumour type is no longer
asserted on BraTS input. The asymmetry argument in `grade/malignancy.py`
remains sound — suppression can only cost a caveat, never manufacture a claim,
which is the opposite of the chaining `grade_task_definition.md` §9.2 forbids
— but it was pointed the wrong way for this cohort. The grade model is the
in-domain one on every study here; the type classifier, right six times in
ten, is not. A caution driven by the weaker signal told the reader to distrust
the better-supported claim.

The protection is not dropped, it is moved somewhere it always applies: the
grade panel states its cohort **unconditionally** (`who-grade-cohort-scope`) —
developed and evaluated on adult diffuse glioma only, no tumour-type gate, a
grade means where the study falls *if* it is an adult diffuse glioma, and WHO
CNS 2021 grade 4 does not apply to every tumour type. That also covers the
case a classifier-driven caution never could: a genuine non-glioma the
classifier failed to flag. The grade, the group and the probability are never
altered by any of this.

The grade output is a **group** — `"4"` or `"2-3"` — and the schema admits no
other value, so no client can split a distinction the model cannot make. That
grouping began as a limit of the frozen test split (8 grade-3 patients cannot
measure a grade-3 recall) and is now also a measured property of the model:
Phase 25 trained a 3-class head on the same ROI and it separated grade 2 from
grade 3 at **AUC 0.489, 95 % CI [0.363, 0.629]** out-of-fold on 80 lower-grade
development patients, identifying **none of the 35 grade-3 patients**. Under
the decision rule fixed before that run, the 3-class block is not shipped and
no 3-class checkpoint exists here; the finding itself is served on every grade
provenance and rendered in the panel, so the grouping is explained with
evidence rather than asserted. See
[docs/grade_3class_exploratory_results.md](docs/grade_3class_exploratory_results.md).

There is deliberately **no mock classifier**. A synthetic segmentation is a
visibly geometric mask; a synthetic "Glioma — 94%" is indistinguishable from a
real prediction on screen. The only two states are "a trained model classified
this" and "no classification was produced". A checkpoint that self-identifies
as a synthetic fixture is refused at load.

Classification runs inside the job, **after** segmentation, in its own error
boundary (`JobQueue._classify_case`, which never raises). Its four statuses:

- `completed` — a trained model read this case's MRI
- `not_available` — no classifier registered (the default; not an error)
- `failed` — a classifier is loaded but this case could not be classified
- `not_applicable` — the segmentation holds no tumour region

**A classification failure never fails the job.** Segmentation, measurements,
evaluation and visualisation stay fully available in every one of those states.
Conversely, a failed segmentation means no result exists at all, so
classification never runs and never claims anything.

The two models never hold the device at the same time: the classifier acquires
the same `_inference_lock`, and releases its device cache when it is done.

## Case states

`CREATED` → `UPLOADING` → `VALIDATING` → `READY` or `FAILED`

## Job states

`QUEUED` → `RUNNING` → `COMPLETED` or `FAILED`

Transitions are explicit in `JobService`; there are no ad-hoc booleans.

## Storage

```text
{UPLOAD_DIR}/cases/{case-uuid}/input/{modality}.nii[.gz]
{UPLOAD_DIR}/cases/{case-uuid}/reference/volume.nii[.gz]
{UPLOAD_DIR}/cases/{case-uuid}/output/segmentation.nii.gz
{UPLOAD_DIR}/cases/{case-uuid}/output/result.json
{UPLOAD_DIR}/cases/{case-uuid}/metadata/case.json
```

`reference/` holds at most one optional ADC, rCBV, or MRS-map NIfTI. It is not
an input modality. Inference lists `input/` only. See
[docs/reference_sequences.md](docs/reference_sequences.md).

Original filenames are never used as filesystem paths. Files are not served by the
frontend origin. Artifact URLs accept only the keys in `VIEWER_ARTIFACTS`; anything
else is a 400 before any path is constructed, so the route cannot be walked.

## Validation

**Hard failure:** unreadable NIfTI, not 3D, non-finite affine/spacing/voxels, missing
required modality, duplicate modality, shape/affine/spacing mismatch, a `seg`
label outside `{0,1,2,3,4}`, case over `MAX_UPLOAD_SIZE_MB`.

**Warning only:** all-zero volume; qform/sform disagreement; a `seg` in the BraTS
2023 or BraTS 2024 numbering.

No resampling, and no file is rewritten on upload.

## BraTS label semantics

### Three numberings in, one out

| Release | Label set | `3` | `4` |
|---|---|---|---|
| BraTS 2021 | `{0,1,2,4}` | — | enhancing tumour |
| BraTS 2023 (BraTS-Africa / SSA) | `{0,1,2,3}` | enhancing tumour | — |
| BraTS 2024 post-treatment | `{0,1,2,3,4}` | enhancing tumour | resection cavity |

NCR `1` and ED `2` are unchanged throughout. `{0,1,2,4}` is the canonical set and
everything this service writes, measures, scores and displays uses it.

Note what the table makes plain: `4` means enhancing tumour in one release and a
surgical void in another. Reading a 2024 mask as 2021 would score a resection
cavity as enhancing tumour — the single mistake this area makes easy.

`detect_label_convention()` in `app/core/constants.py` places an uploaded mask by
its label set, and `canonical_brats_mask()` is the one place those numbers are
rewritten. Rules they enforce:

* A mask holding **both** `3` and `4` is 2024, not an error. No earlier release
  uses the two together, so the pair identifies the release on its own.
* A 2024 mask's resection cavity is mapped to **background**, not to a tumour
  label. The canonical set has no number for it and the segmentation model has
  no such class, so it is dropped rather than folded into something it is not.
  Cavity voxels then score as background and a prediction that fills the cavity
  is counted wrong — the honest reading of a model that cannot name it. How many
  voxels this excluded is reported as
  `evaluation.ground_truth_resection_cavity_voxels` rather than left to be
  inferred from a Dice score that moved.
* A mask of only `{0,1,2}` is treated as canonical. The conventions agree on
  those labels and nothing is rewritten either way.
* The **stored file is never rewritten**. Remapping happens when the ground truth
  is read for scoring, so the bytes on disk stay the ones the reader uploaded.
* Accepting a `3` is a validation **warning**, surfaced on the case and repeated
  on the result as `evaluation.ground_truth_label_convention`. Scoring a BraTS
  2023 ground truth as if it were canonical would report ET and TC Dice of 0
  against a correct prediction, so which numbering was read is never implicit.

**The one corner detection cannot resolve.** A 2024 post-treatment mask for a
case with a resection cavity but *no* enhancing tumour is `{0,1,2,4}`, byte-for-byte
the shape of a 2021 mask, and its cavity is read as enhancing tumour. No property
of the label set separates the two — closing it requires the reader to state the
release on upload, not a cleverer rule here. It is documented rather than guessed
at.

### Internal class 3 is a different thing

The mock generates internally with `3` for ET and converts once, in
`to_brats_labels()`, before anything is written to disk. Every exported artifact
and every API response uses canonical BraTS labels. A real model that emits class
`3` must call the same function — internal class `3` is never displayed as
"BraTS label 3". That `3` is this application's own class index and has nothing
to do with the BraTS 2023 label of the same number; `canonical_brats_mask()` is
for uploaded data, `to_brats_labels()` for data this service generated.

The frontend keeps the matching display config in `src/types/viewer.ts`
(`REGION_CONFIG`), keyed by BraTS label. Results and viewer read the same table,
so colours cannot drift apart.

## Measurements

Volumes are computed as `voxel_count × sx × sy × sz` from the NIfTI header zooms,
reported in mm³ and cm³ alongside the raw voxel count. Voxel counts are never
presented as physical volume.

### Nested regions are reported beside the labels, not instead of them

The segmentation stores three disjoint labels (NCR 1, ED 2, ET 4). Both the
BraTS evaluation convention and clinical reading use their **nested unions**
instead: WT = {1,2,4} ⊇ TC = {1,4} ⊇ ET = {4}. Per-label NCR Dice on one case
is noisy — the notebook measured a 0.286 standard deviation — and a reader acts
on tumour core, not on necrosis alone.

`COMPOSITE_REGIONS` in `app/core/constants.py` is the single definition, and
`measurements.composites` and `evaluation.per_composite` carry the results. A
composite has a `key` (`WT`/`TC`/`ET`) and a `labels` list, never a single
`label`, so no client can mistake one for a raw segmentation value. The
frontend renders them from `REGION_SCHEMES.brats` in `src/lib/tumorRegions.ts`
— the same table the 3D viewer draws from, so a region cannot be named one
thing in the results and another in the viewer.

Why this matters beyond convention: on a case where the enhancing boundary
moves inside the core, per-label NCR Dice falls to 0.936 and ET to 0.840 while
**TC Dice is exactly 1.0**. The voxels moved within the tumour core. The
per-label view cannot show that; the nested view can.

### Non-enhancing / T2-FLAIR signal is reported beside those regions

`NON_ENHANCING_LABELS` in `app/core/constants.py` is `(1, 2)`. It is not an
entry in `COMPOSITE_REGIONS`, and it is not a new segmentation label. Label 1
is the stored NCR label: BraTS merged necrotic core with the former
non-enhancing tumour label, and this application does not split them. Label 2
is peritumoral edema. Label 4, enhancing tumour, is excluded, as is label 3
and background. The resulting mask is `measurements.non_enhancing` (`NE`).

WT, TC and ET are unchanged: WT = {1,2,4}, TC = {1,4}, ET = {4}. `NE` overlaps
WT on labels 1 and 2 and overlaps TC on label 1. That overlap is the same
voxels counted again under a different question. It is not a second tumour
and not an additional model class.

Volume is `voxel_count × sx × sy × sz`, in mm³ and cm³. The maximal 3D
diameter and the in-plane major, minor and bidimensional product are the same
voxel-centre measurements `geometry.py` already computes for WT, TC and ET.
The affine is applied only to the scanner-space centroid. An empty mask is
`present: false`, volume 0, extent null. A result stored before the field
existed validates with `non_enhancing: null`. Null is not written as 0.

The measurement's label is: "T2/FLAIR signal is not specific to tumour. It
may include treatment effect and gliosis." Model version and checkpoint stay
on the result provenance, as they do for every other mask measurement.
`source` is `segmentation_mask`. A reader correction is measured by the same
function and stored on the correction, beside the model's measurements; the
model mask, the WHO grade and the tumour type are not recomputed. Exports
serialise the stored object. They do not measure the mask again. RANO 2.0 does
not call a category from `NE`. RANO-LGG is not computed from it.

The two means are both reported and never conflated. `mean_dice` / `mean_hd95`
keep their existing meaning — the mean over the per-label classes — and
`mean_composite_dice` / `mean_composite_hd95` are the BraTS-convention mean
over WT/TC/ET. Redefining the existing field would have changed a displayed
number's meaning silently, so it was not touched.

Every number in the block is on the canonical labels whatever the uploaded
ground truth used, so `evaluation.ground_truth_label_convention` states which
numbering was read. It is also a column in the measurements CSV: a Dice value
is not interpretable without knowing that a `3` in the reader's own file was
scored as enhancing tumour.

### Extents are mask measurements, and say so

`app/services/geometry.py` adds, per region, a maximal 3D extent and an
in-plane major/minor pair with their product. Every distance is between voxel
**centres** scaled by spacing, so each reads up to one voxel width shorter than
the edge-to-edge distance a reader measures with a caliper. The farthest pair
is found on convex-hull vertices of the border voxels, which is exact (the
maximum across a solid is attained on its surface) and cheap; degenerate
clouds — collinear, coplanar, or too few points — fall back to the full point
set, which stays correct because such a mask is small by construction.

The in-plane pair is taken on the slice holding the most voxels of that region,
along the axis the affine identifies as axial. The minor is the widest
*crossing* perpendicular to the major axis, measured within one-voxel bands
along it, not the total perpendicular width: the total width of a 5 × 9 mm
rectangle across its own diagonal is 8.7 mm, wider than the rectangle's short
side, because it spans two corners no single line through the shape touches.
The banded measurement returns 5.7 mm, a width that exists inside the mask. A
band can still bridge a hole, so an annular cross-section reports its outer
width — that is a property of the definition, not a defect, and the number is
labelled an automated extent everywhere it appears.

`bidimensional_product_mm2` is **not a RANO measurement** and the panel says
so: RANO requires a reader-chosen slice and reader-drawn perpendiculars. No
response category (CR/PR/SD/PD) is computed anywhere in this application, and
the voice assistant is instructed to refuse one — it sees a single study and
has no prior to compare against.

### The centroid was renamed because it was mislabelled

`centroid_mm` was `voxel_index × spacing`, which ignores the affine origin and
direction, so it was not a coordinate anyone could quote. It is now
`centroid_voxel_mm_offset`, which is what it is, beside
`centroid_scanner_mm` = `affine @ [i,j,k,1]`. Without a usable affine the
scanner coordinate is `None` rather than a number that silently means something
else.

### Derived ratios

`measurements.derived` carries ET presence, the necrotic fraction of the core
and the edema-to-core ratio. A ratio whose denominator is empty is `null`,
never `0.0`: "no tumour core was segmented" and "the core is 0% necrotic" are
different statements, and a zero would read as the second.

## Input similarity is advisory, and a geometry check could not have done it

Both shipped models degrade on BraTS-SSA, and that was documented only in
markdown — not on screen, for the case in front of the reader. It is now
assessed per case and reported on every result.

The natural first instinct, a training-geometry guard, **cannot see this
domain**: measured locally, BraTS-SSA is 240×240×155 at 1.0 mm and
skull-stripped, exactly like BraTS 2021. A geometry guard passes all of it. What
differs is acquisition quality, which shows up as tissue contrast.

`app/validation/input_domain.py` measures, per modality over the non-zero
foreground, the **bulk fraction** `IQR / (p95 - p5)` — the share of the
distribution's spread held in its middle half. It is a ratio of two spreads, so
any affine rescaling of intensity cancels (verified to ~3e-8): a scanner's gain
cannot move it, and neither can the per-case z-score the model's own
preprocessing applies. It measures distribution shape, which is what the
acquisition changes.

Measured on the studies available: BraTS 2021 (n=7) 0.2883–0.3565, BraTS-SSA
(n=5) 0.1970–0.2697 — **disjoint**, all five shift studies below the reference
range. Under leave-one-out, 1 of 7 reference studies also falls below. Both
numbers are reported, in `docs/input_domain_reference.json` and in the panel.

**No threshold and no score.** A cut at the midpoint of that gap would separate
12 of 12 studies, and the number would be meaningless — fitted to the same 12 it
was tested on, at n=7 and n=5. Two aggregations that looked more sophisticated
(max |z| and RMS z over nine features) were tried first and **failed to
separate**; the negative result is recorded in
[docs/input_domain_check.md](docs/input_domain_check.md) §4 because it is the
reason the shipped check reports a side of a range rather than a score. This is
the same rule the grade calibration bins already follow: report what was
measured, label it indicative, refuse to turn it into a confidence number.

Four statuses: `below_reference`, `within_reference` (explicitly **not** a clean
bill of health), `above_reference` (unmeasured — the degradation domain sat
below, not above) and `not_available`. The last is load-bearing: a missing
reference, an unreadable stored record, or fewer than four measurable modalities
all report it rather than the reassuring `within_reference`, and the panel never
styles it as reassurance.

It runs in its own error boundary after inference, like classification and the
grade, so it can never fail a job, and it never alters a segmentation, a
measurement or a prediction. On both the results page and the report it is
rendered **above** every prediction, because it qualifies all of them — a reader
has to pass it before reaching a grade rather than finding it as a footnote.

## Worklist, deletion and exports

**Worklist.** `GET /api/v1/cases` is owner-scoped exactly like every other case
route, so it lists one account's work and cannot reveal that another account's
case exists. A row is a `CaseSummary`, deliberately cheaper than `CaseResponse`:
no per-file detail and no validation report, with the case's most recent job
folded in from the already-loaded relationship, so listing 25 cases costs no
query per row and links straight to a result without a second request.

**Deletion.** `DELETE /api/v1/cases/{case_id}` removes the case, its jobs, its
results (by cascade) and its directory on disk. Three decisions in it:

- **A case with a QUEUED or RUNNING job is refused with 409
  `CASE_HAS_ACTIVE_JOB`.** An active job holds the case's input directory open,
  and deleting it from under the worker would turn a user's delete into a
  confusing job failure somewhere else.
- **Rows first, then files, and a filesystem error does not undo the rows.**
  `get_session` rolls back on any non-`AppError`, so a raising `rmtree` would
  resurrect the case rows while its directory is already partly gone — a case
  listed with broken files, which is worse than an unreachable orphan directory.
  `OSError` is therefore caught and logged as `case_files_orphaned`, the delete
  still returns 204, and the bytes become an operator problem with a log line to
  find them by. Reporting failure here would tell the user deletion failed when
  the case is in fact gone.
- **The path is built by `_case_root`**, which rejects traversal and asserts the
  result sits inside the upload root; `delete_case` re-asserts immediately before
  `rmtree` and refuses to delete a storage root. A case whose directory is
  already gone is not an error — the caller's intent is that it not exist.

Another account's case is a **404 on delete**, exactly as on read, so ids cannot
be probed for existence.

**Exports.** `app/services/export_service.py` serialises a result; it never
recomputes anything, so an export cannot disagree with the screen. One row per
region — nested regions first, then per-label, then a `total` row so a sheet
summed by hand cannot double-count the nested ones — and the case, result, job,
model and input-similarity identifiers repeat on **every** row, so rows from many
cases concatenate into one sheet and each stays self-describing.

The segmentation route gained `?download=true`, which switches the content
disposition to attachment and names the file after its result so two downloads
from different jobs cannot collide on disk. The viewer keeps the inline form.

Both downloads go through the frontend API client rather than a plain anchor, so
the session cookie, CSRF header and 401-refresh apply; an anchor straight to the
API path would fail silently on an expired session.

**Report PDF.** `POST /api/v1/results/{result_id}/report.pdf` assembles a PDF
from the result the report page already shows and from slice captures the
browser stored. The body is a list of capture ids. The server does not render
a slice, does not read a NIfTI for this route, and does not recompute a
volume, a Dice score or a probability. `fpdf2` places the stored PNGs and the
serialised sections; it needs no cairo and no pango. Pillow is pulled in by
`fpdf2` only to embed those PNGs.

The PDF is built on each request and returned as `application/pdf`. It is not
kept as a second file: a stored copy could disagree with a later reading of
the result, and the captures — the pixels — already live in the job directory
and are deleted with the case. The download is named `report_{result_id}.pdf`.

Every page footer carries the §7.5 research-use disclaimer, the result's
provenance verdict, model version and checkpoint (each missing value written
as "not recorded"), the generation time and the result id. A `synthetic` or
`invalid` verdict is also stamped in the header of every page. The PDF
document subject is that same verdict. The route records `export.report_pdf`.

Tests in `backend/tests/test_report_pdf.py` open the PDF, check the nine
report sections, the embedded PNG dimensions, the footer on every page, the
synthetic and invalid stamps, ownership, capture association, a malformed
PNG, a missing model identity, and a composer failure that does not record
an export or return a filesystem path. The frontend tests in
`ReportPage.test.tsx` cover the generate action, the capture ids it sends,
the loading and error states, and that the on-screen sections stay.

Page layout shared with the tumor board packet — the header, footer, tables
and Latin-1 text mapping — lives in `app/services/pdf_compose.py`. The report
keeps its own sections and its own §7.5 disclaimer. Moving the layout did not
change what the report PDF says.

**Tumor board packet.** `GET /api/v1/cases/{case_id}/tumor-board-packet`
previews the sections. `POST /api/v1/cases/{case_id}/tumor-board-packet.pdf`
returns the PDF. Both are owner-scoped: another account's case is a 404.
The body may name capture ids. Omitting it includes the captures stored for
this case and, when the case belongs to a subject, the other studies of that
subject, up to 16, newest first. A capture from another case is a 404, the
same answer as a capture that does not exist. The server does not render a
slice and does not recompute a stored volume.

The sections are the cover, the stored PNG captures, the longitudinal volume
**table** (not a chart), RANO criteria and the category calculated from them,
treatment events, the pathology and molecular record, extent of resection, and
provenance. A missing record is written as unavailable. A missing measurement
is not written as zero. RANO categories and resection figures are the
calculations the subject pages already perform on read. Neither is saved back
as a new assessment, and neither is attributed to the segmentation model.

**Ingest profile `ingest-nifti-v1` (version 1)** runs when a study NIfTI is
stored. It is a different operation from the packet profile below. A case
with an empty ingest record is shown as having no ingest profile recorded.
See `docs/deidentification_ingest.md`.

**De-identification profile `packet-v1` (version 1)** is applied to every
packet and cannot be turned off. A query parameter or a JSON field that tries
to disable it is rejected with 422. The profile is named on the cover, in the
footer, in the preview, in the `X-Deidentification-Profile` response header,
and on the `export.tumor_board_packet` activity event. It is de-identification,
not anonymisation.

What the profile removes, without editing the stored rows: the free-text
subject label; account display names and email addresses (an entered-by line
is a `reader-` token from the account id); original filenames and storage
paths; and emails, telephone numbers, labelled record numbers and long digit
strings inside timepoint labels, treatment notes, the diagnosis line and
capture captions. Each removal is listed in the packet. Study dates, treatment
dates and pathology report dates are kept, because the meeting, the RANO
window and the 72-hour resection check depend on them. Image pixels are not
altered. A name typed into free text without one of those patterns is not
detected. The packet says so.

## Longitudinal comparison refuses to guess the direction of change

A `SubjectRecord` groups several studies so they can be compared, and `cases`
gains `subject_id`, `study_date` and `timepoint_label`. All three are nullable:
a standalone case is the normal case, and every case uploaded before subjects
existed has none. The new table arrives through `create_all`; the three columns
through `_ADDITIVE_COLUMNS` in `app/db/session.py`, the project's existing
idempotent additive-column path. Nothing is dropped or rewritten.

**The acquisition date is load-bearing, and its absence is not papered over.**
Upload order is not time order. A follow-up uploaded before its own baseline
would invert the sign of every delta, and *"the tumour shrank" when it grew is
worse than no number at all*. So:

- The series is ordered by `study_date`. Undated studies sort **after** all dated
  ones, because interleaving them by upload time would imply a sequence the dates
  contradict.
- A change is stated **only** between two studies that both carry a date. Every
  entry without one carries `change_unavailable_reason`, and there are four
  distinct reasons — no completed analysis, no date on this study, earliest in the
  series, no dated predecessor — because a reader who sees no number has to know
  which case applies.
- `ordering_basis` is `study_date` or `upload_time` per entry, and `fully_dated`
  is false for an empty subject: a vacuous truth would read as reassurance about
  a series that does not exist.

**Two caveats travel with every timeline**, owned by the backend so the client
cannot paraphrase them into something weaker: volumes are compared and **the
images are not co-registered** (nothing here aligns one study to another), and
**no response category is computed** — RANO needs a reader-chosen slice,
reader-drawn perpendiculars, and non-imaging criteria (steroid dose, clinical
status, time since radiotherapy) this application does not hold.

Each entry also carries that study's `input_similarity_status`, so a reader
comparing two timepoints can see which of the two to doubt.

**A percentage of zero is null, not infinity.** A tumour that was not segmented
cannot have grown by a percentage. Likewise `whole_tumor_cm3_per_30_days` is null
for two studies on the same day: a rate over no elapsed time is not a rate.

**Deleting a subject never deletes imaging.** A subject is a label over cases, so
`DELETE /subjects/{id}` is refused with 409 `SUBJECT_HAS_CASES` while any study is
attached, rather than silently detaching several — the destructive reading of
"delete this group" is the one a user would not expect.

**The subject label is a pseudonymous study identifier, not a patient
identifier.** Ingest profile `ingest-nifti-v1` clears NIfTI header fields when
a study volume is stored. It does not edit this label. The form says so where
the label is typed. Packet profile `packet-v1` omits the label from the tumor
board packet and does not change the stored row. See
`docs/deidentification_ingest.md`.

**The timeline is a table, not a line chart.** A series here is two or three
sparse acquisitions; a line between them implies the volume took a path it was
never measured on, and reading a slope off two points is the mistake the panel
exists to prevent. The numbers and their intervals are stated instead. A chart
becomes defensible once a series routinely carries enough timepoints to have a
shape.

## RANO is a calculator, and the automated product is not its input

The bidimensional product this application computes is **not** a RANO
measurement, which ruled out the obvious design: feeding it into a RANO
calculation would produce an authoritative-looking category from a non-RANO
measurement. So the reader enters the sum of products of perpendicular diameters
and `app/services/rano.py` applies the published thresholds — leaving the
calculator exactly the work that is error-prone by hand.

**The comparison bases differ by category, and that is the point.** Progression
is measured from the **nadir**, a partial response from **baseline**. A lesion
that fell 1000 → 400 mm² and rebounded to 520 is progression (30 % above nadir)
while still 48 % below baseline. Using one base for both changes the answer.

**Corticosteroid dose gates the measurement criteria.** An increase on a reduced
dose is not progression; a decrease on an increased dose is not a response. The
gate applies to the measurement criterion only — a new lesion on a reduced dose
is still progression.

**The radiotherapy window comes from treatment events, per study.** A
`TreatmentEventRecord` holds a type, a date range and a free-text label; dose,
fractionation and regimen are *not* modelled, because nothing computes on them
and a structured schema for them would be wrong in a dozen ways before it was
right in one. The one value that is computed on is the end of a radiotherapy
course.

Several courses are supported, and **each study is judged against the most
recent course that ended on or before it**. Re-irradiation is ordinary in
recurrent glioma, and the single global date this replaced would judge an early
study against a course that had not happened yet. A course with no end date uses
its start, since a single-day entry is how a reader usually records "radiotherapy
finished here".

`SubjectRecord.radiotherapy_end_date` is superseded but still read **as a
fallback**, so a date entered before treatment events existed keeps working; a
radiotherapy event always wins, and the response payload reports
`radiotherapy_window_source` so a legacy single date is distinguishable from real
courses. The UI says so too, and points at the replacement.

Treatment and imaging render on **one merged chronology**, not side by side. The
reading that matters is the adjacency — "radiotherapy ended 31 March, MRI 1 May,
inside the window" — and two separate lists leave the reader to do that alignment
in their head, which is exactly where pseudoprogression gets misread as
progression.

**Inside 12 weeks of radiotherapy an imaging-only progression is withheld.**
RANO requires two scans ≥ 4 weeks apart, a new lesion clearly outside the
radiation field, or pathological confirmation; this application does not know the
field. So `category` becomes `not_evaluable` and `provisional_category` carries
`PD` — the same withheld-headline shape the tumour-type panel uses — and the UI
renders "Progression suspected — not confirmed", never a bare `PD` chip and never
nothing. Because the whole series is available, a later scan **settles** it: SD
or better marks the earlier study `pseudoprogression`, while further progression
promotes it to an asserted `PD`. That is a judgement no single-timepoint tool can
make.

**Nothing is stored but the reader's inputs.** Every category is computed on
read, so correcting one measurement re-derives every category downstream of it —
the nadir may have moved. A stored category would go stale silently.

An automated extent may be taken as a starting point in the entry form; doing so
sets `measurement_source` to `automated_extent` and every assessment computed
from it carries a reason saying it is not a RANO assessment. `criteria_version`
names the rule set behind every result. RANO 2010 is
`RANO 2010 (high-grade glioma)`. RANO 2.0 is `RANO 2.0 (2023)`, a separate
calculator and a separate stored row. RANO-LGG is `RANO-LGG (2011)`, a third
calculator in `app/services/rano_lgg.py` and a third stored row,
`rano_lgg_assessments`. Its measurement is the reader-entered T2/FLAIR product,
not the automated NE measurement and not the enhancing SPD. A null version on a
historical `rano_assessments` row is RANO 2010 and is not rewritten. The model's
WHO grade does not select any of the three. See
[docs/rano_response_assessment.md](docs/rano_response_assessment.md) for the
rule sets, their sources and their limits.

## Side by side makes the registration caveat literal

On the volume timeline, "the images are not co-registered" qualified a *number*.
In two linked panes it qualifies what the reader is looking at: someone scrolling
linked slices will assume the two panes show the same anatomical plane, and
nothing in this application has established that. So the caveat renders **above**
the images, not under them, and the linking control states what it links.

`frontend/src/lib/comparison.ts` decides which linking is defensible from the two
grids alone:

- **Identical shape and spacing → link by slice index.** The same index is the
  same grid position, which is the strongest statement available without
  registration, and still not the same anatomy: two scans of one head are not
  aligned by having the same dimensions.
- **Different grid → link by relative depth.** Index linking would be actively
  misleading — slice 77 of 155 and slice 77 of 60 are nowhere near each other — so
  the position is scaled instead: rough and monotonic, explicitly not anatomical.
  The differences are listed on screen.
- **Either volume unusable → no linking**, and the toggle is disabled.

Spacing is compared with a tolerance, because two headers' floats are not
bit-identical and that is not a real difference. `mapSliceIndex` always clamps
into the target volume rather than returning an index that would read outside it,
and a single-slice source maps to the middle of the target rather than its first
slice.

One sequence shows on both sides at once, since comparing T1ce against T1ce is
the clinical reading, and the selector moves both panes together. Each pane reads
its own volume at its own index: no resampling, no reorientation and no
registration is applied to either study, which the page says in as many words.

A study that fails to load reports on its own side and leaves the other pane
working; a study with no segmentation shows its MRI rather than erroring, since a
missing overlay is not a failure of the comparison.

## Recorded pathology checks a premise the models could not

The grade ensemble has **no tumour-type gate**: it grades any segmented study, so
every grade it has ever reported rested on a premise — that the study is an adult
diffuse glioma — which this application could not check. `ARCHITECTURE.md` already
said the cohort scope was stated unconditionally for exactly that reason.

A recorded pathology checks it, and can refute it. `PathologyRecord` holds one
record per subject (pathology describes the tumour, not one study) with a
structured `tumour_family`, the pathologist's WHO grade, and the molecular markers
WHO CNS 2021 turns on: IDH, 1p/19q, MGMT, ATRX, TERT, EGFR amplification,
CDKN2A/B, H3 K27M and Ki-67. Every field is **entered** — no model in this
application produces a molecular marker, and nothing here derives from imaging.

`app/services/pathology.py` is a pure module making three statements imaging
alone cannot:

1. **Whether the cohort premise holds.** `holds`, `refuted` or `unknown`. A
   refuted premise says so plainly and notes that the derived benign/malignant
   statement rests on the same premise and fails with it. Confirming the cohort
   does **not** improve the model's own limits, and the text says so — specificity
   on the grade 2-3 group is still 0.474.
2. **Whether the grade matched.** Compared against the model's *group*, never a
   single number, because the model cannot separate grade 2 from grade 3: both
   grade 2 and grade 3 agree with `"2-3"`. A WHO grade 1 tumour is reported as
   `out_of_model_range` rather than as a disagreement, since grade 1 is outside
   what the model can express. Disagreement names the direction and states that
   the pathology is the reference standard.
3. **Whether the diagnosis is complete.** WHO CNS 2021 grading of diffuse glioma
   is molecularly defined, so without IDH status a diffuse-glioma grade is not a
   WHO CNS 2021 integrated diagnosis, whoever assigned it. 1p/19q becomes required
   only once IDH is mutant, and these markers are not demanded of a non-glioma,
   where they are not what the classification turns on.

**A comparison, never a correction.** No model output is altered by anything
recorded here, every reconciliation response says so, and a test asserts the
strongest form of it: the stored result is **byte-identical** after a pathology
that refutes its premise.

**Every marker distinguishes "not tested" from "not recorded."** A marker nobody
looked at is not a marker that came back negative, and collapsing the two would
let an untested gene read as a wildtype result.

The `diagnosis` field is a diagnosis *line*, capped at 160 characters, and the
form says not to paste a report or enter identifiers. A pathology report is
highly identifying. Ingest de-identification does not clear this line.
Packet profile `packet-v1` may scrub identifier-shaped tokens when a packet
is assembled. That is presentation sanitization, not ingest de-identification.

Secondary payoff worth naming: this is the only route by which the project
accumulates **real outcome labels** for its own models. Agreement on one subject
is not evidence of accuracy, and the panel says that too.

## Demographic and clinical context is recorded, and is not a model input

`ClinicalContextRecord` is one row per subject, the same shape as
`PathologyRecord`. It holds five fields a user types: age in whole years, sex
(`female`, `male`, `other`, `unknown`, or blank), Karnofsky Performance Status
on the 0–100 scale in steps of 10, presenting symptoms, and a baseline steroid
dose in mg/day dexamethasone-equivalent. A blank is null. A steroid dose of
zero is stored only when the user entered zero.

The grade ensemble and the tumour-type classifier do not read the row.
Segmentation does not either. Saving it does not start a job and does not
change a stored grade or tumour type. There is no adjusted grade. The sentence
in target.md §7.10 is the disclaimer, shared as `CLINICAL_CONTEXT_DISCLAIMER`
and shown with the record. See [docs/clinical_context.md](docs/clinical_context.md).

## A reference sequence is shown, and is not a model input

`ReferenceVolumeRecord` is one row per case. The file is
`cases/{id}/reference/volume.nii` or `volume.nii.gz`, outside `input/`. The
reader names it `adc`, `rcbv`, or `mrs_map`. The viewer can put that one volume
in place of one grid pane and can put the four sequences back. A header that
does not match T1, T1ce, T2, and FLAIR on shape, spacing, affine, and
orientation is stored and not drawn. Nothing resamples it.

Segmentation, the grade ensemble, the tumour-type classifier, and the
input-similarity check do not read the file. No measurement is derived from it.
The sentence in target.md §7.11 is the disclaimer, shared as
`REFERENCE_SEQUENCE_DISCLAIMER` and shown on the reference pane. See
[docs/reference_sequences.md](docs/reference_sequences.md).

## The audit trail records reads and writes, and is hash-chained

Five roles sit on `users.role`: attending radiologist, resident, oncologist,
researcher, and auditor. Signup and existing accounts default to researcher.
There is no HTTP route that assigns a role. Permissions are checked on the
backend before a handler loads a record. `owner_id` is unchanged: a role never
opens another account's data. Attending radiologist and researcher currently
share the same owner-scoped permission set, because there is no credentialing
authority and no public way to restore a capability a default account lost.
Resident, oncologist, and auditor are narrower. That equality is an unresolved
policy, documented in [docs/activity_history.md](docs/activity_history.md).

Reads of patient-derived data are events. A successful read is stored before
the response is treated as audited. If that write fails, the API returns
`503 AUDIT_UNAVAILABLE` instead of an unaudited success. Writes and exports
still use best-effort recording so a dropped event does not fail a deletion,
an export, or a save. Opening a case is one event. Repeated volume and
segmentation fetches inside 15 minutes collapse to one read. `download=true`,
CSV, and PDF stay exports. Job polling, health, model info, auth, and the
trail's own GET are not logged as patient-data reads.

Each row commits to a canonical JSON payload, its sequence, the previous
hash, and SHA-256. The chain head and the insert commit together. A verifier
recomputes the chain, reports the first break, and does not repair it.
Historical rows hashed at migration are a retrospective baseline, with
`actor_role` `unrecorded`. The chain is tamper evidence against a reader who
cannot rewrite the database file. It is not immutability, and it has not been
assessed against 21 CFR Part 11 or HIPAA.

`scope_note` is the §7.12 sentence, verbatim. The screen is titled Audit Trail
and says the chain is verified only when verification returns `valid: true`.

Three rules in `app/services/activity.py` still hold:

- **Append only.** No update, no delete, not even for the owner; a test asserts
  every write method on the route is unrouted. Deleting a case does not cascade
  into the event table.
- **Events outlive their entities.** `entity_id` is a plain string and
  deliberately **not** a foreign key.
- **Field names, never values.** A write records which fields it touched.

**Ordering is by a monotonic `sequence`, not by timestamp.** The sequence is
database-backed. A gap is one of the breaks the verifier reports.

See [docs/activity_history.md](docs/activity_history.md).

## Extent of resection answers everything except the question most asked

`app/services/resection.py` composes what the subject already holds: surgery
dates from treatment events, volumes from each dated study's result. The
pre-operative study is the latest dated study before the surgery, the
post-operative one the earliest after it, and a study **on** the day of surgery
counts as post-operative — an operative-day scan showing the resection cavity is
the one worth comparing against.

**It assigns no gross-total / subtotal category.** Published thresholds genuinely
disagree: volumetric series have used <0.175 cm³ residual enhancing tumour, 95 %,
98 % and "no measurable residual", and RANO Resect defines its own classes.
Picking one and printing a category would manufacture agreement the literature
does not have. The percentage and the **residual volume** are reported instead,
residual volume being what the survival literature associates with outcome, and
the reason states why no category appears. A test asserts no bare category label
renders anywhere.

**Timing is given equal weight to the number, because it decides whether the
number means anything.** Beyond roughly 72 hours, post-surgical reactive
enhancement is segmented along with residual tumour. This application stores
dates without times, so the window is resolved as far as dates allow and no
further:

| Days after surgery | `timing` | Why |
|---|---|---|
| 0–2 | `within_window` | At most 71:59 whatever time of day either happened |
| 3 | `borderline` | Spans 48 to 96 hours — genuinely unresolvable from dates |
| ≥4 | `outside_window` | At least 72:01 |

Day 3 is reported as borderline rather than rounded in either direction, and the
reason says the dates alone cannot settle it.

**Enhancing tumour is the primary region**, because that is what extent of
resection is conventionally measured on; core and whole tumour are reported
beside it, not instead of it. A negative percentage is not clamped — a larger
post-operative volume is a real finding, whether residual disease, haemorrhage or
segmentation error — and a zero pre-operative volume yields `null` rather than
100 %. Every assessment carries the caveat that blood products and enhancement at
the resection margin can be segmented as tumour, which inflates the residual.

## A corrected mask is a different claim from a model mask

A radiologist will not sign off on a contour they cannot change, so a reader's
corrected segmentation can be stored. Four rules keep it from ever being read as
model output.

**The browser can write the NIfTI this endpoint already accepts.**
`frontend/src/lib/niftiWriter.ts` is the client side of that contract. It is
not a second NIfTI library: `nifti-reader-js` still parses, and the writer
copies the header that parse retained. Details are under *Client-side NIfTI
writing* above.

**The viewer edits a working copy, then this writer uploads it.**
`frontend/src/lib/maskEdit.ts` paints and erases one display slice. The model
mask array is never passed to those functions. `useContourEditing` keeps the
original model mask as a reference it does not write, a working copy, and the
last correction the endpoint has accepted. Save builds the file with
`writeNifti({ ...model, data: working }, { role: "correction", gzip: true })`
and `PUT /api/v1/results/{id}/correction`. The persisted copy is replaced only
after that response. A failed save leaves the working voxels in place.

The brush is a closed disk. Display pixel `(c, r)` covers
`[c, c+1] × [r, r+1]`, scaled by the active plane's in-plane spacing, and the
pixel is inside when the distance from the centre to that rectangle is at most
the radius. The radius is millimetres when both spacings are positive and
finite; otherwise the control is labelled in voxels and spacing is treated as 1.
The pointer is mapped by inverting the existing zoom/pan transform and the
canvas `object-contain` letterbox, then `displayToVoxel` for that plane. Axial,
coronal and sagittal each use their own plane geometry. The eraser sets voxels
of the selected label to 0 and leaves every other label. The brush writes the
selected label, which is 1, 2 or 4. Label 3 is rejected and is not remapped.

One pointer gesture is one undo entry: the changed indices and their previous
and new values, not a copy of the volume. History keeps 50 gestures. Older
gestures remain in the working mask, and the editor says they can no longer be
undone. A gesture that changes no voxel is dropped and does not mark the copy
dirty. Undo back to the baseline clears the dirty flag. Slice-to-slice copy
writes the current slice's labels onto the previous or next slice of the same
plane. It does not interpolate, and no slice is marked interpolated because
interpolation is not offered. §7.8 is shown on the editor.

The 3D view is given the model mask and cannot be opened while editing. If the
selected MRI and the segmentation are not on the same grid, editing is disabled
and the reason is the existing alignment message. A plane whose spacing unit
differs from the active plane is not painted. Shift-drag still pans. Primary
drag paints, and it does not also measure. Measurements already saved are left
as they were and are not presented as measurements of the working copy.
Orthogonal planes refresh when the gesture commits. The browser's Back button
is not intercepted; the viewer's own links ask before discarding a dirty copy,
and `beforeunload` fires while it is dirty.

**The model's mask is never overwritten.** A correction is written beside it in
the job's own directory and both stay readable. A test asserts the result's
`measurements` are byte-identical after a correction that erases the entire mask.

**A correction must be on the same grid.** Different shape or affine means it is
a mask of something else, and it is refused with `SHAPE_MISMATCH` or
`AFFINE_MISMATCH` rather than resampled — this application resamples nothing,
anywhere, and the error message says so. Labels outside `{0,1,2,4}` are refused
too. A refused correction leaves **no file behind**: the upload is streamed to a
staging name and only moved into place after it validates.

**It records what it was corrected from.** The base mask's SHA-256 is stored, so
a correction cannot be silently re-attributed to a different run of the same
case.

**No prediction is recomputed from it.** This is the decision most worth stating.
The WHO grade and the tumour type were produced from the model's own mask;
re-running them on a human-corrected mask would be a *different inference that
has not been performed*. Measurements **are** recomputed and reported **beside**
the originals rather than replacing them, so a reader sees what the edit changed
rather than only its result. `CorrectionInfo.grade_and_type_recomputed` is a
field fixed at `false` rather than prose, so a client reads it structurally.

The diff is recorded as three separate counts — added, removed and relabelled —
because "voxels changed" alone would not distinguish adding tumour from calling
one sub-region another.

**In-viewer editing uses that same upload.** The brush and eraser are on the
existing slice canvas. They do not add an endpoint, a writer, or a 3D brush.
Inference is not run again, and the WHO grade and tumour type are not
recomputed from the edited mask.

## Reader measurements say what kind of number each one is

`frontend/src/lib/measurement.ts` adds a caliper and a region tool. Unlike the
automated extents from the mask, these are a reader's own measurement — the more
trustworthy kind — which is exactly why the geometry has to be right.

**Distance is physical, not pixels.** A displayed slice has two in-plane voxel
axes with their own spacings, often unequal, and the distance uses each axis's
own spacing. It also takes the spacing of *that plane's* axes rather than axes 0
and 1, which a sagittal measurement would otherwise get wrong. Display flips
cancel for a distance — |Δ| is the same either way — but they do **not** cancel
when mapping a region back to voxel indices, so the region path applies them, and
a test pins that a flipped display measures the voxels the reader drew over
rather than their mirror image.

**A distance is in-plane and says so.** Two points on one slice are coplanar by
construction; a lesion running obliquely through the slab is longer than any
measurement here. Starting a measurement on a different plane abandons the
previous one, because two points on different planes are not a distance.

**Intensity statistics are labelled arbitrary units.** MRI signal carries no
standard scale — unlike CT Hounsfield numbers it is not comparable between
studies, scanners or sequences — so a bare "mean 412" would read as a unit it
does not have. The readout says so beside every region measurement.

The overlay is an SVG **above** the canvas rather than drawn into it, so a
measurement can never become part of the rendered slice or be exported with it.
A measurement tool takes the click when one is active, because it and the
crosshair would otherwise fight over the same gesture.

**Measurements are saved on the case, not the result.** The imaging is what was
measured, and it is immutable once the case is READY, so a measurement survives a
re-run of the analysis that a result-scoped one would not; a test asserts exactly
that.

A stored measurement carries **the sequence it was measured on**, because that is
part of the measurement rather than context around it: the same rectangle over T1
and over FLAIR are different measurements, and a mean intensity means nothing
without knowing which sequence produced it. It also carries the plane, the slice
and both points as fractions of the displayed slice, which is enough to redraw it
exactly — storing pixels would break the moment the viewport resized.

The schema **refuses a measurement that cannot be read back as one**: a distance
with no length, or a region with no area or voxel count, is rejected rather than
stored as a row that means nothing. Each measurement is attributable — it records
who made it and when — and is written to the audit trail like any other
write.

Ordering repeats the lesson from `activity_events`: the table has a monotonic
`sequence`, because two measurements stored in the same second tie on
`created_at` and ordering them by a random UUID is no ordering at all.

## A key image is a reference, not a picture

"Key image" normally means a saved snapshot. These are not: a `KeyImageRecord`
stores the sequence, plane, slice and display window, and the view is re-rendered
from the study's own volume.

Storing a PNG was the obvious alternative and was rejected for two reasons. It
would be **a second copy of imaging data** in a place with no link back to the
NIfTI it came from — the thing the provenance layer exists to prevent elsewhere.
And it would **bake in a display window**, which this application treats as
presentation rather than data: brightness and contrast never touch voxel values,
and the viewer re-renders from the volume on every slice change rather than
caching images precisely so that what is on screen is always the data.

Re-rendering from the source means a key image can never disagree with the study
it points at. `storage_note` says all of this on every response, because a reader
who assumed a snapshot would also assume it stays fixed if the study changed.

Brightness and contrast **are** recorded, because they are part of what the
reader was looking at, and restoring a key image restores the whole view rather
than only its slice. The window values are bounded to what the viewer's own
controls can produce, so a stored key image cannot describe a view the viewer
cannot show.

Like `activity_events` and `reader_measurements`, the table has a monotonic
`sequence`: rows created in the same second tie on `created_at`.

## A captured slice image is the narrow exception, and carries its own view

`slice_captures` stores PNGs, which the section above rejects. It does not
reverse that judgement: it is the one case the reasoning does not cover. A PDF
report and a tumour-board packet are read on paper, where no volume and no
renderer exist, so there the choice is not "pixels or a reference" but "pixels
or nothing".

**The browser is the renderer.** `PlaneView` draws the slice, the overlay and
the crosshair onto a 2D canvas, so `toBlob()` yields exactly what the reader
saw. Rendering slices server-side instead would mean re-implementing the
affine-derived orientation, the percentile normalisation and the overlay
compositing in Python — a second renderer that can drift from the screen, which
the rule that an export never disagrees with the screen forbids. The shape is
therefore: client renders → server validates, stamps and stores → server
serves.

What keeps a stored PNG from becoming a second copy of imaging data with no
provenance is that **the view reference is mandatory and complete**. Sequence,
plane, slice index, the percentile window, brightness, contrast and the overlay
state are recorded with every image, and a submission missing any of them is a
422 that names the field — before the file is read. The percentile pair is *not*
nullable here, unlike on a key image: a key image without one restores at the
viewer's default, which is honest because nothing was rendered, but a PNG was
rendered at one window and claiming otherwise would describe a picture that does
not exist.

The provenance block is **stamped by the server** from the result's own
metadata: the verdict, the model version, the checkpoint, and the SHA-256 of the
mask whose contours are in the image. The client declares the verdict it had on
screen and a disagreement is refused as stale (409) rather than reconciled —
stamping the server's verdict over a different one would label the image with
something the reader never saw, and keeping the client's would label it with
something no longer true. An overlay claimed on a result whose provenance is
invalid is refused outright: the viewer withholds that segmentation, so no
overlay could have been drawn. Together these mean an image cannot be separated
from whether its segmentation was verified.

The bytes are checked too, with the standard library and no imaging
dependency: the PNG signature and the IHDR header are parsed, the recorded
width and height are the file's own rather than a client's claim, and an
interlaced file is refused because the canvas never produces one and it could
not be embedded in a PDF without being decoded and re-encoded.

Two things are deliberately **not** in the picture. Zoom and pan are CSS
transforms on the canvas's container, so a capture is the whole slice at its own
voxel resolution rather than the magnified crop — cropping to the viewport would
need resampling, and a zoomed PNG invites measuring off a picture at an unstated
scale. Reader measurements are drawn in a React overlay above the canvas, not on
it. The note that ships with the feature says both, and says the one thing that
matters most: this is a picture of the data at one display setting, not the
data. Without that note from the server the capture button is not offered at
all.

The roadmap for the remaining clinical gaps is [roadmap.md](roadmap.md).
