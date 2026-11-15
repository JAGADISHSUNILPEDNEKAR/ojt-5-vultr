---
title: Medical Tumor Segmentation API
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: gradio
python_version: "3.11"
app_file: app.py
pinned: false
---

# Medical Image Segmentation & Tumor Detection

Research / decision-support prototype for BraTS-format brain MRI tumor sub-region segmentation.

**This is not a medical device. It is not clinically validated. It must not be used for diagnosis or treatment decisions.**

The 3D U-Net is trained in a separate notebook. This repository contains **Phase 7**: Production Hardening & Security. Building on Phase 6's verified ML parity, Phase 7 adds robust configuration, CPU/GPU resource management, single-worker GPU inference locks, memory bounds, path traversal prevention, artifact validation, and production Docker infrastructure.

Two inference backends are selectable at runtime via `INFERENCE_BACKEND`:

- `pytorch` (default) — `RealBraTSInferenceService` runs the trained checkpoint. Results carry `inference_source: "pytorch"` and `synthetic: false`.
- `mock` — `MockInferenceService` synthesizes a geometric mask for pipeline tests. **Explicit opt-in only**: it is never selected because the variable is missing, and it is refused when `ENVIRONMENT=production`. Every screen that shows such a result is marked synthetic.

The trained checkpoint is committed at `models/best_model.pth` (the only `.pth` exempted from `.gitignore`); set `MODEL_PATH=models/best_model.pth`. With the default backend and no usable `MODEL_PATH`, the API fails fast at startup instead of degrading to synthetic output.

### Result provenance and the medical viewer

- Every job writes to its own directory, `cases/<case_id>/jobs/<job_id>/`, so re-running a case never overwrites an earlier result. Each result records `case_id`, `job_id`, the SHA-256 of the four input volumes and of its segmentation, alongside `inference_source`, `model_version` and `checkpoint_id`.
- `provenance.status` in every result response is the backend's verdict: `verified_real`, `synthetic`, or `invalid` (missing, malformed or contradictory metadata — never defaulted to "real").
- The viewer loads a segmentation only through `GET /api/v1/results/{result_id}/artifacts/segmentation` (hash-verified; 409 if the file changed) and only when provenance is `verified_real` or explicitly `synthetic`; otherwise it shows the MRI and withholds the segmentation with the reasons. `GET /cases/{id}/artifacts/segmentation` remains for compatibility and returns the latest result, named in `X-Result-Id`.
- Results created before job-scoping can be migrated when provably attributable: `python backend/scripts/migrate_job_scoped_results.py` (dry run) then `--apply`.
- Modality identity (T1/T1ce/T2/FLAIR) comes from the upload slot. Validation checks co-registration, finite and non-empty voxels, and flags byte-identical volumes in two slots; it does not determine MRI contrast from the image.

### Phase 7: Production Hardening & Deployment [✓]

Transformed the functional Phase 6 prototype into a robust, observable deployment.
- **Strict Startup Validation**: Fails fast if configuration limits are impossible (e.g., max concurrent jobs > inference workers) or if the PyTorch backend is selected but the checkpoint is missing.
- **Resource Management**: Single-worker asyncio JobQueue protected by a `threading.Lock` prevents multiple PyTorch inference jobs from colliding on the GPU. Explicit CPU `gc.collect()` prevents memory ballooning over time.
- **API Security**: Added `X-Content-Type-Options: nosniff` headers, strict NIfTI magic-byte sniffing (`\x1f\x8b` for gzip), file size upload limits, and path traversal prevention for artifacts.
- **Job Reliability**: A committed job is not left `QUEUED` or `RUNNING` after a crash. Recovery requeues an interrupted job once when no result was stored, completes it when a result row already exists, and fails it with `JOB_INTERRUPTED` when another run would mix two outputs. See [docs/infrastructure_postgres_queue.md](docs/infrastructure_postgres_queue.md).
- **Observability**: Added structured JSON logging for inference telemetry (timings, backend, patch counts) via `_LOGGED_EXTRA_FIELDS` allowlist, plus a startup configuration log.
- **Docker Profiles**: Hardened CPU deployment (`Dockerfile.backend`) with a non-root `appuser` and healthcheck, plus UNTESTED template architectures for `Dockerfile.backend.gpu` and `docker-compose.gpu.yml` for future NVIDIA integration.

See [docs/Phase7_Production_Hardening.md](docs/Phase7_Production_Hardening.md) for full configuration and deployment details.

### Retention sweep

Scheduled cleanup is off until an operator sets `RETENTION_SWEEP_ENABLED=true` and `RETENTION_WINDOW_DAYS` to a positive number of days. There is no default retention period. The window is the age of `cases.created_at`. The sweep reuses case deletion, including the active-job 409 guard, and runs in-process beside the single inference worker. It does not provide regulatory retention compliance. The Space disk is ephemeral unless a persistent disk is attached. See [docs/retention_sweep.md](docs/retention_sweep.md).

### Phase 6: Real PyTorch Model Integration [✓]

Connected the trained research pipeline to the production application with documented notebook parity.
- **Exact architecture reconstruction**: the notebook's custom `UNet3D` — 5 encoder stages, channel schedule `[32, 64, 128, 256, 320]`, 18,774,756 parameters, two 3×3×3 `Conv3d(bias=False)` → `InstanceNorm3d(affine=True)` → `LeakyReLU(0.01)` per block, strided-conv downsampling, transposed-conv upsampling. Not nnU-Net, not MONAI, not SegResNet (ADR-001).
- **Strict checkpoint loading**: reads the notebook's `save_checkpoint` payload format, verifies its recorded model/patch/preprocessing fingerprint, and always loads weights with `strict=True`. Missing, corrupt, and incompatible checkpoints each fail with a specific message; none are silently tolerated.
- **Preprocessing parity**: per-case foreground-only z-score per modality with background pinned at 0, union-foreground bounding-box crop with a 4-voxel margin, channels ordered `[T1, T1ce, T2, FLAIR]`. No resampling and no reorientation — the notebook measured neither as needed.
- **Gaussian sliding-window inference**: 128³ patches, overlap 0.5 (stride 64), separable Gaussian importance map (σ = 0.125 × dim), weighted accumulation and normalization, end-only padding that inverts by a plain crop.
- **Post-processing and export**: per-class connected-component filtering (min 50 voxels), internal `{0,1,2,3}` → BraTS `{0,1,2,4}` restoration, inverse crop back to the original volume, and a `segmentation.nii.gz` carrying the input's affine, spacing, and qform/sform codes.
- **Verified parity**: `scripts/notebook_parity_check.py` runs a verbatim transcription of the notebook's inference path alongside the production modules and compares preprocessed voxels, normalization statistics, crop box, probability map, labels, and exported mask. Bit-exact at the real trained geometry (240×240×155 volume, 128³ patches).

- **Verified against the trained checkpoint**: `best_model.pth` (epoch 28 / 30-epoch cycle, global step 29,029, 18,774,756 parameters, saved 2026-09-22) loads with `strict=True` into the reconstructed network, and its recorded configuration fingerprint `af663316e8bd` matches this service's derived fingerprint exactly — confirming the transcribed preprocessing, patch, and model configuration field-for-field.

#### 250-Case Held-Out Validation Evaluation

The 30-epoch production model was evaluated against the previous 20-epoch checkpoint on the canonical 250-case held-out split (`train=1001, val=250`) under identical sliding-window inference conditions:

**Dice Similarity Coefficients:**

| Metric | 20-epoch (ep19) | 30-epoch (ep28) | Change |
|---|---:|---:|---:|
| **WT Dice** | 0.9266 | 0.9288 | +0.0023 |
| **TC Dice** | 0.8829 | 0.8869 | +0.0040 |
| **ET Dice** | 0.8262 | **0.8429** | **+0.0166** |
| **Mean WT/TC/ET** | 0.8786 | **0.8862** | **+0.0076** |
| **Mean NCR/ED/ET** | 0.8150 | **0.8289** | **+0.0139** |

**95th-Percentile Hausdorff Distance (HD95, lower is better):**

| Region | 20-epoch (ep19) | 30-epoch (ep28) | Δ HD95 |
|---|---:|---:|---:|
| **WT** | 6.756 mm | 6.639 mm | −0.117 mm |
| **TC** | 6.981 mm | **5.165 mm** | **−1.759 mm** |
| **ET** | 6.239 mm | **4.488 mm** | **−1.721 mm** |
| **NCR** | 7.987 mm | 5.948 mm | −0.883 mm |
| **ED** | 6.420 mm | 6.405 mm | −0.015 mm |

**Evaluation Context & Caveats:**
- **Validation vs. Test Split**: This 250-case cohort represents a held-out **validation set used for checkpoint selection** via proxy Dice during training, not an unseen external test set.
- **TC Dice Significance**: The improvement in TC Dice (+0.0040) is not statistically significant (95% CI [−0.0014, +0.0096], p = 0.051).
- **HD95 Distribution**: Most of the reduction in mean HD95 for TC and ET (both ~−1.7 mm) comes from fewer gross boundary failures (cases above 20 mm fell from 21 to 13). Typical-case medians improved by roughly one voxel step (e.g. ET 1.207 → 1.000 mm, TC 1.732 → 1.414 mm).
- **HD95 Implementation**: The HD95 values above come from the training notebook's HD95 implementation. The application's `MetricsService` computes HD95 differently, so HD95 shown in the app for a case will not match these figures exactly (e.g. BraTS2021_00002, 20-epoch model: app 2.83 / 17.92 / 3.00 mm vs notebook 4.12 / 19.70 / 3.96 mm for NCR / ED / ET). Dice values agree exactly between the two.
- **Known Regressions & Outliers**:
  - `BraTS2021_01551`: Identified with a distant false-positive prediction island.
  - `BraTS2021_00380`: Exhibits a genuine regression where the 30-epoch model labels ET more conservatively than the 20-epoch model.

Run it:

```bash
INFERENCE_BACKEND=pytorch MODEL_PATH=models/best_model.pth uvicorn app.main:app
```

See [docs/Phase6_Real_Inference.md](docs/Phase6_Real_Inference.md) for the full parity table, configuration reference, checkpoint verification, and known limitations.

### Phase 4: Medical Image Visualization [✓]

Built an in-browser MRI visualization suite without relying on external medical servers.
- **In-Memory NIfTI Engine**: Parses `.nii.gz` volumes using `nifti-reader-js`, preserving spatial affine geometry and scaling data without resampling.
- **Multiplanar Slicing**: Extracts and normalizes arbitrary Axial, Coronal, and Sagittal slices natively via HTML Canvas rendering for smooth performance.
- **3D Tumor Extraction**: A custom marching cubes engine generates lightweight, WebGL-ready triangle meshes directly from the segmentation voxel masks.
- **Interactive Tooling**: Crosshair synchronization across 2D planes, overlay opacity and per-region visibility, modality toggling (T1, T1ce, T2, FLAIR), keyboard slice step-through, a case metadata panel, and interactive 3D OrbitControls (via `react-three-fiber`).

### Phase 5: Reports, Measurements & Results [✓]

Built a clinical results presentation and quantitative measurement pipeline consuming segmentation results.
- **Volumetric Extraction**: `MeasurementService` calculates exact physical tumor volumes (cm³ and mm³), voxel counts, 3D axis-aligned bounding boxes, and physical centroids for WT (Whole Tumor), TC (Tumor Core), and ET (Enhancing Tumor) preserving NIfTI affine spacing.
- **Quantitative Metrics Evaluation**: `MetricsService` computes Dice Similarity Coefficients and 95th-percentile Hausdorff Distance (HD95) using surface boundary extraction via binary erosion, with graceful handling of clinically empty mask edge cases.
- **Model Provenance**: Explicit tracking of model version, checkpoint identifier, inference timestamp, and synthetic disclaimer flags.
- **Clinical Report Page**: Report view (`/cases/:caseId/jobs/:jobId/report`) with volumetric summaries, comparative ground-truth evaluation, and non-diagnostic disclaimers. **Generate PDF** asks the server to assemble that report with the MRI slices captured in the viewer (`POST /api/v1/results/{result_id}/report.pdf`). The browser remains the imaging renderer.
- **Tumour-Type Classification**: A second, independent ResNet-18 pipeline that predicts tumour type (meningioma / glioma / pituitary) from the tumour ROI of the case's T1ce volume, with per-class probabilities and full checkpoint provenance. It predicts **no WHO grade and no benign/malignant status** — its training dataset carries neither label, and both are reported as an explicit `not_implemented` status rather than an empty field, naming the separate source each one comes from elsewhere in the result. A classification failure never fails the segmentation job. Held-out test, patient level (n=48): accuracy 0.9583, balanced accuracy 0.9608, macro F1 0.9578, ROC-AUC (one-vs-rest, macro) 0.9912 — **measured on the Cheng/figshare dataset it was trained on, not on BraTS and not clinically**. See [docs/classification_v1.md](docs/classification_v1.md) for the release audit and [docs/Classification_Feature.md](docs/Classification_Feature.md) for the design rationale.

## Current status

| Capability | Status |
|---|---|
| Frontend shell | Phase 1 |
| Backend health | Phase 7 (Rich provenance: parameters, fingerprint, patch size, device) |
| Case upload + NIfTI validation | Phase 7 (Strict sizing, content sniffing) |
| Async job queue + result endpoints | Phase 7 (GPU locks, crash recovery, timeout safety) |
| Mock inference (synthetic, non-clinical) | Phase 3 |
| 2D multiplanar viewer + 3D tumor mesh | Phase 4 |
| Measurements UI | Phase 5 (volumetric summary, regional breakdown, printable report) |
| Real model inference | Phase 6 (`INFERENCE_BACKEND=pytorch`, verified parity) |
| Dice / HD95 evaluation | Phase 5 (evaluated against ground truth segmentation) |
| Tumour-type classification | `CLASSIFIER_MODEL_PATH` (ResNet-18 ROI classifier; type only, no grade) |
| Production Docker / Security | Phase 7 (Non-root, limits, healthchecks, strict logs) |

## Requirements

- Python 3.12+
- Node.js 20+
- Docker (optional)

## Environment

Copy `.env.example` to `.env` and adjust if needed. Do not commit secrets.

| Variable | Purpose |
|---|---|
| `ENVIRONMENT` | `development` / `production` |
| `LOG_LEVEL` | Backend log level |
| `CORS_ORIGINS` | Comma-separated browser origins |
| `VITE_API_URL` | Browser API origin. Empty = same-origin / Vite proxy |
| `INFERENCE_BACKEND` | `pytorch` (default) or `mock` (explicit opt-in; refused in production) |
| `MODEL_PATH` | Path to the trained `best_model.pth`. Required for `pytorch` |
| `MODEL_VERSION` | Optional label. Empty = derived from the checkpoint's digest and epoch |
| `INFERENCE_DEVICE` | `auto` (default) / `cpu` / `mps` / `cuda` / `cuda:0` |
| `INFERENCE_STRICT_FINGERPRINT` | `true` (default). Never relaxes `state_dict` strictness |
| `INFERENCE_WORKERS` | Max active processing workers (must be ≥ MAX_CONCURRENT_JOBS) |
| `MAX_CONCURRENT_JOBS` | GPU protection concurrency limit (default 1) |
| `JOB_TIMEOUT_SECONDS` | Run timeout before aborting job (default 1800) |
| `UPLOAD_DIR` / `RESULTS_DIR` / `TEMP_DIR` | Isolated storage directories |
| `DATABASE_URL` | Application database. `sqlite:///./data/app.db` is the single-process default. Deployment uses PostgreSQL. See [docs/infrastructure_postgres_queue.md](docs/infrastructure_postgres_queue.md) |
| `REDIS_URL` | Redis Streams URL. Empty uses an in-memory broker in this process only |
| `APP_ROLE` | `api` (no checkpoints), `worker` (`python -m app.worker`), or `all` (one process, the test default) |
| `MAX_UPLOAD_SIZE_MB` | Limit for the **entire case** (sum of files), default 500 |
| `OPENAI_API_KEY` | Optional. Enables the viewer's imaging assistant. Server-side only — never a `VITE_*` variable |
| `VOICE_REALTIME_MODEL` / `VOICE_NAME` | Realtime model and voice (default `gpt-realtime` / `marin`) |
| `VOICE_TRANSCRIPTION_MODEL` | Model that transcribes the user's speech for the transcript |
| `VOICE_SESSION_TTL_SECONDS` / `VOICE_SESSIONS_PER_MINUTE` | Client-secret lifetime; per-IP session rate limit |

The imaging assistant is documented in [docs/Voice_Assistant.md](docs/Voice_Assistant.md).

## Accounts and data ownership

The workbench (`/app/*`) and every case, job, result and artifact endpoint require
sign-in. Each case and job belongs to the account that created it, and other
accounts get a 404. Sessions are server-side and use an HttpOnly cookie with
CSRF protection; passwords are hashed with Argon2id. For local development no
extra setup is needed: sign up at `/signup`, and password-reset emails are written to
`backend/data/dev_outbox/`. Production requires `AUTH_SECRET`, SMTP settings and
the Vercel `/api` rewrite. See [docs/Authentication.md](docs/Authentication.md).

## Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

- API: http://localhost:8000
- OpenAPI: http://localhost:8000/docs
- Health: `GET /api/v1/health` → `{ "status": "ok", "model_loaded": false, "inference_source": "mock" }`
  With `INFERENCE_BACKEND=pytorch` and a loaded checkpoint: `{ "status": "ok", "model_loaded": true, "inference_source": "pytorch" }`
- Upload: http://localhost:3000/upload
- Case API: `POST /api/v1/cases`, `POST /api/v1/cases/{id}/files/{modality}`, `POST /api/v1/cases/{id}/complete`
- Inference: `POST /api/v1/cases/{id}/predict` → 202 with a `job_id` (409 if the case is not READY)
- Polling: `GET /api/v1/jobs/{job_id}`, then `GET /api/v1/results/{result_id}`
- Report PDF: `POST /api/v1/results/{result_id}/report.pdf` with `{ "capture_ids": ["…"] }` — session required, owner scoped, returns `application/pdf`. Capture ids must belong to that result. Provenance is read from the result, not the body. A `synthetic` or `invalid` verdict is stamped on every page.
- Viewer artifacts: `GET /api/v1/cases/{id}/artifacts/{t1|t1ce|t2|flair|segmentation}`
- PRD ingest (upload + validate + enqueue in one call): `POST /api/v1/predict`, `POST /api/v1/evaluate` — 202 with a `job_id`

```bash
cd backend
source .venv/bin/activate
pytest
```

## Frontend

```bash
cd frontend
npm install
npm run dev
npm test
npm run build
```

App: http://localhost:3000 — use **Upload MRI** to assign T1 / T1ce / T2 / FLAIR (and optional `seg`),
run the analysis, then open the viewer.

BraTS 2021, BraTS 2023 (BraTS-Africa / BraTS-SSA among them) and BraTS 2024
post-treatment studies are all accepted. A BraTS 2023 or 2024 study names its
volumes `-t1n` / `-t1c` / `-t2w` / `-t2f` and labels enhancing tumour `3` rather
than `4`; the upload page states this, and a `3` ground truth is scored on the
canonical labels with the numbering it arrived in reported beside the metrics.

A BraTS 2024 post-treatment mask additionally carries a **resection cavity at
`4`** — the number 2021 uses for enhancing tumour. A mask holding `3` and `4`
together is therefore read as 2024, since no earlier release uses both. The
cavity is scored as background because the segmentation model has no class for
it, and how many voxels that excluded is reported beside the Dice table. One
corner this cannot resolve: a 2024 mask with a cavity but no enhancing tumour
is `{0,1,2,4}` and indistinguishable from a 2021 mask, so its cavity would be
read as enhancing tumour.

Note that BraTS-Africa is the measured degradation domain for both the
tumour-type classifier and the WHO-grade model — see
`docs/input_domain_check.md` and the reliability notes on each panel.

A second, separate check asks whether the four uploaded volumes are in the
slots they were declared in, because a T1ce uploaded into the T2 slot produces
a confident and completely invalid segmentation. It compares five intensity
relationships between the co-registered volumes and warns when one inverts; it
never reassigns a slot and never blocks a job. Measured on the 15 studies
available locally it flagged no correct assignment and caught every T1ce/T2,
T1/T2 and T2/FLAIR swap, but a T1/T1ce swap is invisible to it by
construction — see `docs/slot_plausibility_check.md`.

The segmentation model was trained on BraTS 2021 geometry (240×240×155 @ 1.0 mm,
orientation L/P/S) and this service never resamples or reorients an upload, so a
study distributed on a different grid — the 2024 post-treatment release on
Kaggle is 182×218×182 in L/A/S — reaches the model anterior/posterior-flipped
relative to its training data. It runs, and the metrics are computed honestly,
but the segmentation quality is not comparable to a 2021-geometry case.

### Viewer controls

| Input | Action |
|---|---|
| `J` / `L` | Step back / forward through the active plane |
| `I` / `K` | Cycle which plane the keyboard steps |
| Click a plane | Sync the crosshair across the other two, and make that plane active |
| Drag / scroll / right-drag in 3D | Rotate / zoom / pan the tumor mesh |
| `Capture` on a pane | Store that slice as a PNG together with the view it was rendered at — sequence, plane, slice, window, overlay state and the provenance verdict that was on screen |

## Docker

```bash
docker compose up --build
```

- Web: http://localhost:3000 (nginx proxies `/api` to the backend)
- API: http://localhost:8000/docs

The compose file mounts `./models` read-only at `/models` and passes
`INFERENCE_BACKEND`, `MODEL_PATH`, `MODEL_VERSION` and `INFERENCE_DEVICE` through
from the environment, so real inference runs with:

```bash
INFERENCE_BACKEND=pytorch MODEL_PATH=/models/best_model.pth docker compose up --build
```

The backend image is `python:3.12-slim` and installs the **CPU** torch wheel — it
starts and serves without a GPU, but full-scale 128³ inference on CPU is not
practical (see `docs/Phase6_Real_Inference.md` §9). A CUDA base image is still
required for GPU deployment. Keep the code importable on 3.12 (no reliance on
PEP 649 deferred annotations).

## Inference boundary

`backend/app/inference/base.py` defines the `InferenceService` protocol.
`MockInferenceService` and `RealBraTSInferenceService` both satisfy it, and
`app/inference/factory.py` picks between them from `INFERENCE_BACKEND`. Swapping
implementations touches one construction site in `app/main.py` — no route, schema, or
frontend change. The UI must not assume a model is loaded.

Mock output is deterministic and clearly synthetic: a centered ellipsoid with concentric
ED / NCR / ET shells, `synthetic: true` on every measurement payload, and
`inference_source: "mock"` on every job and result.

## Classification boundary

`backend/app/inference/classification/` is a **separate** pipeline with its own
protocol, factory, checkpoint and failure modes. It is additive: with
`CLASSIFIER_MODEL_PATH` unset the application behaves exactly as before and
every result reports `classification.status = "not_available"`.

There is deliberately **no mock classifier**. A synthetic segmentation is a
visibly geometric mask a viewer can recognise as fake; a synthetic
"Glioma — 94%" is indistinguishable from a real prediction on screen. A
checkpoint that self-identifies as a synthetic fixture is refused at load.

Training lives outside the served application, under `training/classification/`
(`prepare_dataset.py` → `train.py` → `evaluate.py`), and shares its frozen
label mapping and ROI preprocessing with the service by importing them, so the
two cannot drift.

## Documentation

Product requirements: `docs/Complete_PRD.md`. Architecture notes: `ARCHITECTURE.md`.

DICOM ingest is partial. Classic MR can be uploaded and is refused before inference because SRI24 registration and skull stripping are not in this repository. See `docs/dicom_preprocessing_contract.md`, `docs/dicom_architecture.md`, and `docs/dicom_ingest_operations.md`.

Tumour-type classification:

| Document | Contents |
|---|---|
| [`docs/classification_v1.md`](docs/classification_v1.md) | **v1 release audit** — architecture trace, leakage audit, reproduced metrics, parity result, real-MRI E2E, benchmark, test results, release checklist |
| [`docs/classification_v1_model_card.md`](docs/classification_v1_model_card.md) | Model card — dataset, licence, label mapping, training config, split, metrics, limitations, intended and non-intended use, medical disclaimer |
| [`docs/classification_v1_evaluation.md`](docs/classification_v1_evaluation.md) | Full metrics: per class, both patient-aggregation rules, calibration |
| [`docs/classification_v1_error_analysis.md`](docs/classification_v1_error_analysis.md) | Every held-out test error, measured |
| [`docs/Classification_Feature.md`](docs/Classification_Feature.md) | Design rationale: why this dataset, why ROI crops, why no grade |
| [`docs/grade_dataset_comparison.md`](docs/grade_dataset_comparison.md) | **WHO-grade research (Phase 1–3)** — dataset investigation, verified grade labels, comparison table, recommendation. No model exists |
| [`docs/grade_task_definition.md`](docs/grade_task_definition.md) | What "grade" means, pipeline compatibility, patient-level split, scale analysis, metrics, aggregation and calibration plan |
| [`docs/grade_training_plan.md`](docs/grade_training_plan.md) | Data acquisition, architecture comparison, baseline-first protocol, test-set rule, external validation, error analysis |
| [`docs/grade_model_card.md`](docs/grade_model_card.md) | Pre-registration model card — every metric field reads "not measured, no model trained" |
| [`docs/grade_dataset_label_audit.json`](docs/grade_dataset_label_audit.json) | Machine-readable label/leakage audit, reproduced by `training/grade/audit_grade_labels.py` |
| [`docs/grade_manifest.csv`](docs/grade_manifest.csv) | Frozen patient-level manifest — 501 studies, 495 patients, binary labels, stratified splits, U-Net exposure |
| [`docs/grade_manifest.lock.json`](docs/grade_manifest.lock.json) | Cryptographic lock file — SHA-256 integrity hash, provenance metadata, split distributions |
| [`docs/grade_training_report.md`](docs/grade_training_report.md) | **Phase 21 training report** — data acquisition blocker, storage audit, verified manifest, test results |
| [`docs/grade_model_card_update.md`](docs/grade_model_card_update.md) | Model card update — confirms pre-registration status, frozen patient split, segmentation exposure audit |
| [`docs/grade_experiment_results.json`](docs/grade_experiment_results.json) | Machine-readable experiment results — stop condition, acquisition routes, verification status |
| [`docs/grade_data_acquisition.md`](docs/grade_data_acquisition.md) | **Phase 21B data acquisition report** — selective Faspex fetch, physical modality verification, BraTS label audit, cached ROIs |
| [`docs/grade_manifest_resolved.csv`](docs/grade_manifest_resolved.csv) | Resolved study manifest — 501 studies with relative paths to T1, T1c, T2, FLAIR, and segmentation NIfTI volumes |
| [`docs/grade_data_resolution.json`](docs/grade_data_resolution.json) | Machine-readable resolution audit — volume geometry, datatype, label set {0, 1, 2, 4}, full gzip integrity |
| [`docs/grade_modality_verification.json`](docs/grade_modality_verification.json) | Machine-readable modality verification — contrast ratios across 501 studies, CSF suppression, enhancement |
| [`docs/grade_cache_manifest.json`](docs/grade_cache_manifest.json) | Machine-readable ROI cache manifest — preprocessing config, slice indices, bounding boxes, cryptographic hashes |
| [`docs/grade_baseline_results.md`](docs/grade_baseline_results.md) | **Phase 22 baseline report** — majority / logistic / gradient-boosted baselines on 22 segmentation-derived features, validation metrics with CIs, the compartment-annotation circularity finding, and the CNN gate. No test-set performance was calculated |
| [`docs/grade_feature_definition.json`](docs/grade_feature_definition.json) | Machine-readable feature contract — definition, source, units, normalisation and clinical reading for every feature |
| [`docs/grade_baseline_results.json`](docs/grade_baseline_results.json) | Machine-readable baseline results — hyperparameter grids, coefficients, importances, sanity checks, feature ablation, escalation decision |
| [`docs/grade_baseline_validation_metrics.json`](docs/grade_baseline_validation_metrics.json) | Machine-readable validation metrics — full metric set per model with Wilson and patient-bootstrap intervals |
| [`docs/grade_baseline_config.json`](docs/grade_baseline_config.json) | Machine-readable experiment config — seeds, grids, software versions, manifest hash, test-split status |
| [`docs/grade_resnet18_preregistration.md`](docs/grade_resnet18_preregistration.md) | **Phase 23 pre-registration** — input representation, ROI, slice selection, aggregation, architecture, search space, checkpoint rule and escalation bar, all fixed before the first validation forward pass |
| [`docs/grade_resnet18_results.md`](docs/grade_resnet18_results.md) | **Phase 23 ResNet-18 report** — 4-channel `[T1c, FLAIR, T2, binary ROI]` CNN, patient-level validation metrics with CIs, calibration, exposure and failure analysis, train-only CV. Escalation criterion **not** met; no test-set performance was calculated |
| [`docs/grade_resnet18_metrics.json`](docs/grade_resnet18_metrics.json) | Machine-readable Phase 23 metrics — full patient-level metric set with intervals, the recomputed non-circular reference baseline, checkpoint selection and escalation decision |
| [`docs/grade_resnet18_config.json`](docs/grade_resnet18_config.json) | Machine-readable Phase 23 config — seeds, three-configuration search space, train-only channel statistics, ROI contract, conv1 adaptation rule, versions |
| [`docs/grade_resnet18_training_history.json`](docs/grade_resnet18_training_history.json) | Machine-readable training history — per-epoch loss and patient-level validation metrics for all three configurations |
| [`docs/grade_resnet18_calibration.json`](docs/grade_resnet18_calibration.json) | Machine-readable calibration — ECE, Brier, reliability bins, fitted temperature |
| [`docs/grade_resnet18_failure_analysis.json`](docs/grade_resnet18_failure_analysis.json) | Machine-readable failure analysis — the 10 misclassified validation patients and the patterns examined |
| [`docs/grade_resnet18_roi_v2_preregistration.md`](docs/grade_resnet18_roi_v2_preregistration.md) | **Phase 24 pre-registration** — six fixed ROI context factors, train-only ROI selection, ROC-AUC checkpoint rule, three seeds, and the two validation conditions, all fixed before the first training step; plus Amendment 1 recording the computational-cost fallback |
| [`docs/grade_resnet18_roi_v2_results.md`](docs/grade_resnet18_roi_v2_results.md) | **Phase 24 ROI report** — the tighter ROI improved train-only CV monotonically across all six candidates, but validation balanced accuracy fell to 0.7623 once checkpoints were no longer chosen on the split being reported. Escalation criterion **not** met; outcome STATE C; no test-set performance was calculated |
| [`docs/grade_resnet18_roi_v2_cv_results.json`](docs/grade_resnet18_roi_v2_cv_results.json) | Machine-readable Phase 24 Stage A — per factor, seed and fold, the selected epochs, the H2 stability comparison, and the unbalanced recomputation that is recorded but does not govern the ROI choice |
| [`docs/grade_resnet18_roi_v2_metrics.json`](docs/grade_resnet18_roi_v2_metrics.json) | Machine-readable Phase 24 metrics — both validation conditions with intervals, seed spread, escalation decision, Phase 23 comparison and exposure breakdown |
| [`docs/grade_resnet18_roi_v2_config.json`](docs/grade_resnet18_roi_v2_config.json) | Machine-readable Phase 24 config — seeds, ROI geometry per candidate, checkpoint rule, per-condition epoch counts, channel statistics, versions |
| [`docs/grade_resnet18_roi_v2_training_history.json`](docs/grade_resnet18_roi_v2_training_history.json) | Machine-readable Phase 24 training history — per-epoch loss and fold-internal held-out metrics for all 50 Stage A runs, plus the Stage C loss curves |
| [`docs/grade_resnet18_roi_v2_calibration.json`](docs/grade_resnet18_roi_v2_calibration.json) | Machine-readable Phase 24 calibration — the train-only inner-split procedure, fitted temperature, and why it cannot move a prediction at a fixed threshold |
| [`docs/grade_resnet18_roi_v2_failure_analysis.json`](docs/grade_resnet18_roi_v2_failure_analysis.json) | Machine-readable Phase 24 failure analysis — per-patient outcomes, tumour volume, ROI tumour share, confidence and exposure, with the Phase 25 proposals kept separate from the frozen result |
| [`docs/grade_3class_exploratory_preregistration.md`](docs/grade_3class_exploratory_preregistration.md) | **Phase 25 pre-registration** — the exploratory 3-class (grade 2 / 3 / 4) question, repeated stratified CV on the 397 train+validation patients, the epoch fixed before the first fit, and the decision rule that fixes in advance what each possible answer obliges the product to do. The frozen test split is not opened |
| [`docs/grade_3class_exploratory_results.md`](docs/grade_3class_exploratory_results.md) | **Phase 25 results** — outcome `NO_SEPARATION`. A 3-class model on the same ROI separated grade 2 from grade 3 at **AUC 0.489 (95 % CI 0.363–0.629)** out-of-fold on 80 lower-grade patients, and identified **none of the 35 grade-3 patients**. Under the rule fixed before the first fit the 3-class block is not shipped, no checkpoint was refit, and the binary headline is unchanged |
| [`docs/grade_3class_exploratory_cv_results.json`](docs/grade_3class_exploratory_cv_results.json) | Machine-readable Phase 25 results — 15 fits, per-grade metrics with intervals, confusion matrix, the AUC(2 vs 3) decision, per-repeat stability and the collapsed-binary comparison |
| [`docs/grade_3class_exploratory_out_of_fold.json`](docs/grade_3class_exploratory_out_of_fold.json) | Machine-readable out-of-fold predictions — one 3-class probability vector per development patient |
| [`docs/grade_benign_malignant.md`](docs/grade_benign_malignant.md) | **Benign / malignant** — why no model predicts it (neither dataset carries the label; UCSF-PDGM is 100 % malignant), the three implementations rejected including the tumour-type→malignancy mapping, and the WHO CNS 2021 definition that is applied instead |

Machine-readable artefacts sit beside them:
`classification_v1_evaluation.json`, `classification_v1_leakage_audit.json`,
`classification_v1_error_analysis.json`, `classification_v1_benchmark.json`,
`grade_dataset_label_audit.json`, `grade_manifest.lock.json`, `grade_experiment_results.json`,
`grade_data_resolution.json`, `grade_modality_verification.json`, `grade_cache_manifest.json`,
`grade_feature_definition.json`, `grade_baseline_results.json`,
`grade_baseline_validation_metrics.json`, `grade_baseline_config.json`,
`grade_resnet18_config.json`, `grade_resnet18_metrics.json`,
`grade_resnet18_training_history.json`, `grade_resnet18_calibration.json`,
`grade_resnet18_failure_analysis.json`, `grade_resnet18_roi_v2_cv_results.json`,
`grade_resnet18_roi_v2_metrics.json`, `grade_resnet18_roi_v2_config.json`,
`grade_resnet18_roi_v2_calibration.json`,
`grade_resnet18_roi_v2_failure_analysis.json`,
`grade_resnet18_roi_v2_training_history.json`.

The grade feature tables (`feature_table_train.parquet`, `feature_table_val.parquet`)
and the fitted baseline estimators stay out of Git, in
`/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_baselines/`. Regenerate both
with `training/grade/features.py` then `training/grade/baseline.py`; neither can
read the frozen test split.

The Phase 23 ResNet-18 checkpoint (45 MB) and its slice- and patient-level
prediction CSVs stay out of Git too, in
`/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_resnet18/`. Regenerate with
`training/grade/resnet18.py`, which reads the frozen Phase 21B ROI cache and
refuses the test split in two places. The model is a research experiment: it is
not wired into the API, `who_grade` is not implemented, and its checkpoint
contract records `research_only: true`.

The Phase 24 ROI caches (six context factors), its 10 cross-validation cells and
its six checkpoints stay out of Git as well, in
`/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_resnet18_roi_v2/`. Rebuild the
caches with `training/grade/roi_v2_cache.py`, run the stages with
`training/grade/roi_v2.py` and the analysis with
`training/grade/roi_v2_report.py`. None of the three can reach the frozen test
split: every route to the manifest goes through `features.load_rows`, which drops
test rows before a caller sees them and raises if asked for them, and the Phase 24
cache tree contains no test directory at all. Phase 24 changed no production file,
`who_grade` remains `not_implemented`, and the research checkpoints are not
reachable from the application.
