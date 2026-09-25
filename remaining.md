# Repository Audit — Brain Tumor Segmentation Workbench

**Date:** 2026-09-25
**Scope:** The whole repository as it stands in the working tree: backend, frontend, ML pipeline, notebook, Docker, docs and tests.
**Method:** I read the code paths end to end, ran both test suites, and ran one real end-to-end job on the trained checkpoint with BraTS2021_00003, measuring its timings. No application code was changed for this audit.

**Evidence labels used throughout:**

| Label | Meaning |
|---|---|
| **Implemented** | The code exists. |
| **Tested** | Automated tests exercise it. |
| **Measured** | I observed it during this audit. |
| **Validated** | Checked against an independent reference. |
| **Clinically validated** | Nothing in this repository is clinically validated. |
| **Cannot be verified from repository** | The claim depends on artifacts that are not committed. |

> **Working-tree note.** The authentication and ownership system (`backend/app/auth/`, `frontend/src/auth/`, `docs/Authentication.md`, owner-scoped services) is implemented and tested but **not committed**. Its test results are listed below. It has not been checked in a real browser, because the Chrome extension was not connected.

---

## 1. Executive Summary

The core ML pipeline is unusually disciplined for a prototype:

* The architecture is reconstructed exactly from the notebook.
* The checkpoint loads with `strict=True` and its fingerprint is verified.
* The notebook-parity script reports bit-exact preprocessing and inference.
* Provenance is honest (`verified_real` / `synthetic` / `invalid`).
* Labels are mapped correctly (internal 3 → BraTS 4).
* Outputs are written per job, with SHA-256 integrity checks.
* The 2D viewer derives display orientation from the NIfTI affine.
* The 3D view is a real marching-cubes surface built from the actual segmentation.
* The backend suite passes 357 tests (3 skipped, plus 1 slow test that also passes). The frontend suite passes 277.

The main risks are elsewhere:

1. **Silent input-geometry mismatch (ML correctness, CRITICAL).** Inference does no reorientation or resampling, on the assumption that inputs look like BraTS: LPS orientation, 1 mm isotropic. Upload validation only checks that the four modalities **agree with each other**. It never checks that they match the training geometry. A RAS-oriented or anisotropic clinical NIfTI is accepted and segmented, with no warning, even though the result is likely wrong.
2. **Reliability bugs in the job queue (HIGH).**
   * A job timeout does not stop the inference thread. It keeps running and holding the inference lock, and later jobs' timeout clocks start while they wait on that lock.
   * A full queue returns HTTP 500 and leaves a job permanently `QUEUED`.
3. **Deployment gaps (HIGH).**
   * `docker/nginx.conf` has no `client_max_body_size`. Nginx then uses its 1 MB default, so real MRI uploads through the Docker frontend fail with 413.
   * `frontend/vercel.json` has no `/api` rewrite. The new cookie-based authentication needs one, or `COOKIE_SAMESITE=none` together with cross-site cookies, which browsers increasingly block.
   * The database and uploads live on SQLite and a local disk, which is ephemeral on Render without a persistent disk.
4. **Checkpoint provenance cannot be reproduced (HIGH, medical reliability).**
   * The deployed checkpoint is `best_model.pth`: epoch 28, saved 2026-09-22, SHA prefix `bba425f8`.
   * The committed notebook's full-volume evaluation is dated 2026-09-16, so it was run on an earlier checkpoint.
   * The README's epoch-28 numbers have no committed script or output.
   * The app's HD95 implementation gives different values from the notebook's. The README says so.
5. **Performance (HIGH UX impact).** Measured on Apple MPS: 8 patches of 128³ took **276 s**, about 34 s per patch. The notebook measured 0.5 s per patch on a Tesla T4. No CPU vs MPS vs CUDA benchmark exists, and CPU inference on Render **cannot be verified from repository**.
6. **Visible product defects (LOW effort).**
   * The dashboard copy says "trained model … is not loaded" and "Inference remains unavailable". Both are false.
   * Two landing-page cards link to routes that do not exist (`/app/cases/:id/analysis` and `/app/cases/:id/results`).
   * Switching modality in the viewer resets the slice position.
   * Grayscale is normalized **per slice**, so brightness shifts while scrolling.

**Verdict:** this is a strong research prototype. It is **not production-ready** until the Phase 0–2 items in §18 are done. It must not be presented as clinically validated.

---

## 2. Architecture Overview

```
Browser (React 18 + Vite + TS + Tailwind)
  /            LandingApp (three.js marketing scene, static GLB assets, illustrative metrics)
  /login /signup /forgot-password /reset-password     (auth pages — uncommitted)
  /app/*  RequireAuth → Layout → Home | Upload | Results | Report | Viewer | Account
  lib/api.ts apiFetch: cookie session + X-CSRF-Token + bounded 401 refresh
  lib/nifti.ts (nifti-reader-js + pako)  → sliceExtraction.ts (2D) / meshGeneration.ts (3D MC)
  voice: OpenAI Realtime over WebRTC with a short-lived client secret minted by the backend
        │  HTTPS (Vite proxy / nginx / intended Vercel rewrite)
FastAPI (single process, uvicorn)
  /api/v1/health, /model/info                                   public
  /api/v1/auth/*                                                 auth (uncommitted)
  /api/v1/cases, /predict, /evaluate, /cases/{id}/predict        owner-scoped
  /api/v1/jobs, /jobs/{id}, /results/{id}[/measurements|/report|/artifacts/segmentation]
  /api/v1/voice/session
  JobQueue: asyncio.Queue(maxsize=100), 1 worker, run_in_executor + threading.Lock
  InferenceService: RealBraTSInferenceService (pytorch) | MockInferenceService | Unavailable
  SQLite via SQLAlchemy (create_all + additive column step, no Alembic)
  Filesystem: UPLOAD_DIR/cases/<case_id>/{input,jobs/<job_id>,output,tmp}
```

**Traced execution flow**

| Stage | Implementation | Status |
|---|---|---|
| Upload | `UploadPage.tsx`: `createCase` → `uploadCaseFile` (XHR, one call per modality) → `completeCase` → `predictCase`. Server side, `CaseService.add_file` streams to disk with a size cap. | Implemented, tested |
| Validation | `validation/nifti.py` `inspect_nifti`: 3D after squeeze, finite affine and data, spacing > 0, non-singular affine, non-empty volume, BraTS seg labels. `assert_spatially_compatible`: shape, spacing, affine and orientation are **equal across modalities**. `duplicate_content_warnings` flags identical volumes. | Implemented, tested. **Does not check training geometry.** |
| Modality loading | `pytorch_service._resolve_modalities`, fixed `MODALITY_ORDER` (t1, t1ce, t2, flair), never sorted. | Implemented, tested |
| Preprocessing | `brats/preprocessing.py`: foreground z-score per modality, union-foreground bbox crop with 4-voxel margin. No resampling or reorientation. | Implemented. Parity with the notebook is tested. |
| Inference | `brats/sliding_window.py`: 128³ patches, overlap 0.5, Gaussian σ = 0.125·dim, end-only padding, zero-coverage assertion. | Implemented, tested, measured |
| Postprocessing | Per-class CC filter (< 50 voxels removed), 3 → 4 label restoration with assertion, inverse crop, NIfTI written with the input's affine and qform/sform. | Implemented, tested |
| Measurements | `MeasurementService`: per-label voxel counts × voxel volume, voxel-index bbox, centroid = voxel × spacing. | Implemented. Only 3 unit tests. |
| Metrics | `MetricsService`: per-label (NCR/ED/ET) Dice and HD95 via erosion border + KD-tree, pooled 95th percentile. | Implemented. **Differs from the notebook's HD95.** Only 4 tests. |
| Storage | `ResultRecord` stores the job-relative segmentation path, measurements JSON and metadata JSON (with input and seg SHA-256). | Implemented, tested |
| API response | `ResultService.to_response` + `assess_provenance`. | Implemented, tested |
| Visualization | `ViewerPage` loads the selected modality plus the result's segmentation; `PlaneView` renders; `Tumor3DViewer` meshes the segmentation and the brain surface. | Implemented. Unit-tested with mocked data. |
| Report | `ReportPage`: HTML report, `window.print()` for PDF. | Implemented, minimal |

---

## 3. Current Feature Inventory

| Area | Feature | Status | Evidence | Quality | Notes |
|---|---|---|---|---|---|
| ML | 3D U-Net reconstruction | COMPLETE | `inference/brats/model.py`, `config.py`; `test_brats_model.py` | High | 18,774,756 params, matches the notebook |
| ML | Checkpoint loading + fingerprint | COMPLETE | `brats/checkpoint.py`, `strict=True`; `test_brats_checkpoint.py` | High | Falls back to `weights_only=False` (see §8) |
| ML | Preprocessing parity | COMPLETE | `preprocessing.py`, `scripts/notebook_parity_check.py`, `test_notebook_parity.py` | High | Parity holds **only for BraTS-geometry inputs** |
| ML | Orientation / spacing handling | MISSING | No reorientation, resampling or geometry check (`preprocessing.py`, `nifti.py`) | — | Critical gap, §5 |
| ML | Sliding window + Gaussian blending | COMPLETE | `sliding_window.py`; `test_brats_sliding_window.py` | High | CPU `gc.collect()` runs on every patch |
| ML | CC filter + label mapping | COMPLETE | `postprocess.py`; `test_brats_postprocess.py` | High | |
| ML | Mock backend | MOCK (explicit) | `inference/mock.py`, refused in production (`config.py`) | Good | Clearly labelled synthetic |
| ML | Provenance (inputs/seg SHA, model version) | COMPLETE | `services/provenance.py`, `result_service.py` | High | |
| ML | Evaluation of the deployed checkpoint | NEEDS VALIDATION | README table only; the notebook evaluation predates the ep28 checkpoint | — | Cannot be verified from repository |
| Medical | Per-region volumes | COMPLETE | `measurement_service.py` | Medium | Raw labels only; no WT/TC composites |
| Medical | Centroid / bbox | PARTIALLY IMPLEMENTED | `centroid_mm = voxel × spacing` | Low | Not scanner coordinates despite the name |
| Medical | Dice / HD95 | INCONSISTENT | `metrics_service.py` vs README "HD95 implementation" note | Medium | Per-label only; HD95 ≠ notebook |
| Medical | Uncertainty / confidence | MISSING | Softmax is discarded after argmax (`pytorch_service.py`) | — | Not recommended yet, §15 |
| Backend | Case upload / validation | COMPLETE | `case_service.py`, `nifti.py` | Good | Decompression-bomb risk, §8 |
| Backend | Async jobs | PARTIALLY IMPLEMENTED | `job_queue.py` | Medium | Timeout, queue-full and cancellation bugs, §4 |
| Backend | Job cancellation / retry | MISSING | — | — | |
| Backend | Case / result deletion | MISSING | No DELETE endpoints | — | Needed for data retention |
| Backend | Auth, sessions, CSRF, ownership | COMPLETE (uncommitted) | `app/auth/*`, `deps.py`, `test_auth.py`, `test_ownership.py` | High | Not browser-verified |
| Backend | Email verification | MISSING | — | — | Optional, §15 |
| Backend | Audit trail | MISSING | Logs only | — | |
| Frontend | Upload flow | COMPLETE | `UploadPage.tsx` | Good | Always uses `/cases/{id}/predict`; `/predict` and `/evaluate` are unused by the UI |
| Frontend | Job progress | PARTIALLY IMPLEMENTED | `ResultsPage.tsx` polling; progress values 10/30/80/100 | Low | No ETA; ~5 min spent at "30%" |
| Frontend | 2D viewer (3 planes, overlay, opacity, zoom/pan, contours) | COMPLETE | `PlaneView.tsx`, `sliceExtraction.ts` | Good | Per-slice normalization, no spacing aspect, slice reset |
| Frontend | Window/level | PARTIALLY IMPLEMENTED | Brightness/contrast on 8-bit grayscale | Low | Not true W/L |
| Frontend | 3D viewer | COMPLETE | `meshGeneration.ts` (real MC + affine), `Tumor3DViewer.tsx` | Good | Main-thread meshing; label-level shells only |
| Frontend | Report | PARTIALLY IMPLEMENTED | `ReportPage.tsx` + `window.print()` | Medium | Visual style differs from the workbench |
| Frontend | Export (NIfTI / CSV) | MISSING in UI | The API serves the segmentation; no download button | — | |
| Frontend | Dashboard copy | BROKEN (content) | `HomePage.tsx` says "model … not loaded", "Inference remains unavailable" | — | Stale since Phase 6 |
| Frontend | Landing product cards | BROKEN | `landing/lib/links.ts` `ROUTES.analysis/results` link to `/app/cases/:id/...` | — | No such routes in `App.tsx` |
| Frontend | Landing metrics | PLACEHOLDER (labelled) | `landing/lib/scene.ts` `ILLUSTRATIVE_METRICS` | OK | Values differ from the real evaluation |
| Voice | Imaging assistant | COMPLETE (optional) | `voice/*`, backend mints client secret | Good | Sends measurements and audio to OpenAI, §8 |
| Ops | Docker (CPU) | PARTIALLY IMPLEMENTED | `Dockerfile.backend`, `nginx.conf` | Medium | nginx 1 MB body limit, no security headers |
| Ops | GPU Docker | PLACEHOLDER | README: "UNTESTED template" | — | |
| Ops | CI/CD | MISSING | No `.github/`, no pipeline config | — | |
| Ops | Render config | MISSING | No `render.yaml`; Render URL not in repo | — | Cannot be verified from repository |
| Data | Migrations | PARTIALLY IMPLEMENTED | `create_all` + `_apply_additive_columns` | Medium | No Alembic |
| Data | Retention / cleanup | MISSING | Uploads kept forever | — | |

---

## 4. Critical Bugs

Severity reflects real impact; "critical" is not used for style issues.

| # | Bug | Evidence | Impact | Severity |
|---|---|---|---|---|
| B1 | **Inputs outside the training geometry are silently accepted and segmented.** | `validation/nifti.py` compares modalities only with each other. `preprocessing.py` skips reorientation because `orientation_uniform_across_dataset=True`. `pytorch_service._build_metadata` records `input_orientation`/`input_spacing` but never checks them. | A RAS or anisotropic NIfTI (common after DICOM → NIfTI conversion) feeds the network axes it never saw. The output is plausible-looking and wrong. | CRITICAL |
| B2 | **Timeout does not stop inference.** | `JobQueue._execute_job` wraps `run_in_executor` in `asyncio.wait_for`. On timeout the thread keeps running; `_inference_lock` stays held; the job is marked FAILED while the thread later tries `complete_job` (INVALID_JOB_STATE) and writes files into the job directory. | Zombie inference; the next job's timeout clock ticks while it is blocked on the lock, causing cascading false timeouts. With 276 s per case on MPS, and slower CPUs, this is reachable. | HIGH |
| B3 | **Queue full → 500 + orphaned job.** | `predict.py`: `session.commit()` then `queue.enqueue(...)`, which raises `RuntimeError` on `QueueFull`, uncaught. | The client gets a generic 500; the job stays `QUEUED` until restart (then `recover_stale_jobs` fails it). | MEDIUM |
| B4 | **nginx rejects real uploads.** | `docker/nginx.conf` has no `client_max_body_size` (default 1 MB). | The docker-compose deployment cannot upload typical BraTS files (a few MB each) through port 3000. | HIGH (Docker deploy) |
| B5 | **Missing `MODEL_PATH` file crashes startup.** | `core/config.py` `_validate_startup_config` raises `ValueError` if the path doesn't exist, contradicting `inference/factory.py`, which is documented as "never raises … UnavailableInferenceService". | Crash loop on Render instead of a healthy API reporting `model_loaded=false`. | MEDIUM |
| B6 | **Stale dashboard copy.** | `HomePage.tsx`: "The trained model is developed separately and is not loaded", "Inference remains unavailable", "not scored in this phase". | Users are told the product doesn't do what it does. | MEDIUM (trust) |
| B7 | **Dead landing links.** | `landing/lib/links.ts` `analysis: '/app/cases/:id/analysis'`, `results: '/app/cases/:id/results'`, used by `ProductFlow.tsx` cards. | Clicking shows an empty workbench page. | LOW |
| B8 | **Modality switch resets slice position.** | `ViewerPage.tsx` `loadMRI` → `slices = computeSlices(...)` on every modality change. | The user loses their place when comparing T1ce vs FLAIR, which is the core comparison task. | MEDIUM (UX) |
| B9 | **Per-slice intensity normalization.** | `PlaneView.tsx` → `normalizeToGrayscale(mriSlice.values)` with 1–99 percentiles **per slice**. | Brightness and contrast shift while scrolling; the same tissue looks different on adjacent slices. | MEDIUM |
| B10 | **Vercel deployment + cookie auth.** | `frontend/vercel.json` has only the SPA rewrite. With `VITE_API_URL` empty, `/api` requests hit `index.html`; with it set, cookies are cross-site (`COOKIE_SAMESITE=lax` default) and login won't persist. | Deploying the auth work as-is breaks login in production. | HIGH (on deploy) |

---

## 5. Medical / ML Gaps

**Checks that pass:**

* All four modalities are used, in a guaranteed order.
* Inter-modality alignment is enforced.
* Normalization and crop match the notebook, with bit-exact parity per `notebook_parity_check.py`.
* The sliding window leaves no coverage gaps (asserted).
* Gaussian blending matches the notebook.
* The CC filter is per class.
* Label restoration is asserted.
* The output affine and form codes are preserved.
* Model version and checkpoint SHA are recorded per result.
* Inference is deterministic (no TTA or dropout at eval).
* Failures produce safe messages and no partial result.

**Gaps:**

1. **No training-geometry guard (B1).**
   * **Fix:** in `assert_spatially_compatible`, or in a new `assert_training_geometry`, require `aff2axcodes == ('L','P','S')` and spacing within ±1% of 1.0 mm. Either reject with a clear `UNSUPPORTED_GEOMETRY` error, or, better, reorient to LPS and resample, then invert on export. Start by rejecting; that is simple and honest. Also warn when the shape is far from 240×240×155.
2. **Skull-stripping assumption.** Foreground is defined as `voxel != 0`. A non-skull-stripped scan gives a foreground that includes skull and background noise, so normalization statistics and the crop both drift. No check exists.
   * **Fix:** a QC warning when the non-zero fraction exceeds roughly 60% of the volume. The BraTS brain fraction is typically much lower; calibrate the threshold on training data before enforcing it.
3. **Deployed checkpoint ≠ evaluated checkpoint in the repo.**
   * The notebook's Stage G output (mean foreground Dice 0.815, 250 cases) is dated 2026-09-16.
   * `models/best_model.pth` is epoch 28, saved 2026-09-22.
   * The README's epoch-28 table has no committed evaluation script, per-case CSV or output. **Cannot be verified from repository.**
   * **Fix:** commit the evaluation script and per-case CSV. Record the checkpoint SHA-256 (not only the 12-character prefix) next to the metrics.
4. **Validation split used for model selection.** Reported metrics are optimistic, and the README acknowledges this. There is no independent test set. Do not present these numbers as generalization performance.
5. **README wording contradiction.** The heading says "250-Case **Held-Out** Validation", while the caveat says the set was "used for checkpoint selection". Rename the heading to "Validation-split evaluation (used for checkpoint selection)".
6. **Notebook narrative inconsistency.** The failure-mode cell text still says "Patch size 64³ (selected due to CPU-only session)" and "base_channels=16 (derated for CPU)". The actual run used 128³ and 32. This is stale template text in a research artifact; annotate or remove it.
7. **Metric conventions.**
   * The app reports per-label NCR/ED/ET Dice/HD95 and a mean over them.
   * BraTS and the README use WT (1∪2∪4), TC (1∪4) and ET (4).
   * Clinically, WT and TC are the more interpretable regions; NCR alone is noisy (notebook NCR Dice std 0.286).
   * **Fix:** add WT/TC/ET to `MetricsService` and `MeasurementService`, and keep per-label values as detail.
8. **HD95 differs from the notebook** (README example: app 2.83 mm vs notebook 4.12 mm for NCR).
   * Two implementations of the same metric in one project is a correctness smell.
   * **Fix:** pick one, preferably the notebook's (the published numbers come from it), and add a test against a fixed reference, e.g. hand-computed spheres with known surface distance.
9. **Centroid is not in scanner space.** `centroid_mm = voxel_index × spacing` ignores the affine origin and direction. Either rename it to `centroid_voxel_mm_offset` or compute `affine @ [i,j,k,1]`. The bounding box is in voxel indices, which is fine but should be labelled so.
10. **No input-intensity QC.** A modality uploaded into the wrong slot (e.g. T2 in the FLAIR slot) is undetectable by design (`MODALITY_IDENTITY_NOTE`). That is honest. A cheap heuristic warning is possible (per-modality foreground intensity ratios versus training statistics) but it must be labelled heuristic. This is Tier 2, not essential.
11. **Uncertainty.** The softmax is discarded. Do **not** add "confidence" percentages without calibration (§15). A defensible later addition is a per-voxel max-softmax map shown only as "low-margin regions", after a calibration check on the validation set.

**Metrics that are useful to a clinician:**

* WT, TC and ET volumes in cm³.
* ET presence/absence.
* Maximal extent (longest axis of WT/ET) in mm.
* A later-scan volume delta (longitudinal).

**Metrics that are noise for clinicians:**

* Per-label HD95 on a single case without ground truth (it doesn't exist).
* Mean Dice shown to four decimals.
* Specificity: trivially about 1.0 because of the huge background; don't add it.
* Precision/recall: acceptable in a research "evaluation" tab only when ground truth is uploaded.

---

## 6. Frontend / UX Gaps

**F1. Dashboard misinformation (B6).**
* **Why it's a problem:** it destroys trust on the first screen.
* **What should change:** state the real pipeline.
* **How it should work:** "Upload four modalities → the trained 3D U-Net runs (≈N min on this server) → review segmentation, volumes and provenance." Pull N from recent `total_seconds`.

**F2. Progress is opaque.**
* **Why it's a problem:** the job sits at 30% for ~5 minutes (`job_queue.py` sets 10/30/80/100), and users assume it has hung.
* **What should change:** show real progress.
* **How it should work:** report `patch k / N` from `sliding_window_infer` through a progress callback (cheap). Show the queue position and an ETA from the last N jobs' `inference_seconds`.

**F3. Slice reset on modality change (B8).**
* **Why it's a problem:** it breaks the core side-by-side reading task.
* **What should change:** keep the slice indices when the new volume has the same shape; only recompute on a shape change.
* **How it should work:** cache loaded volumes per modality, so switching back is instant.

**F4. Per-slice normalization (B9).**
* **Why it's a problem:** it is inconsistent and misleading.
* **What should change:** compute the 1–99 percentiles once per volume over the foreground, and apply brightness/contrast on top.
* **How it should work:** offer a real window/level (centre/width) control with presets, which radiologists expect.

**F5. No spacing-aware aspect ratio.** The canvas is sized in voxels (`PlaneView.tsx` `canvas.width = …width`). It's harmless for 1 mm isotropic BraTS, but wrong for anisotropic data. Scale CSS size by spacing, or block anisotropic input (ties to B1).

**F6. Report page style drift.** `ReportPage.tsx` uses `rounded-xl`, `slate-*` and shadows; the workbench uses square `ink/paper/accent` cards. Unify it with the workbench, and add print CSS for A4.

**F7. No export in the UI.**
* **Why it's a problem:** researchers need the mask and the numbers outside the app.
* **What should change / how:** add "Download segmentation (.nii.gz)" (the endpoint exists) and "Download measurements (.csv)" buttons.

**F8. Landing page weight and dead links (B7).** The landing loads a 1,356-line three.js scene and GLB models, while its product cards are broken. Fix the links first. Consider lazy-loading the landing bundle, since the `vite build` chunk-size warning is present.

**F9. Terminology.** "Evaluate" and "Predict" jobs are distinct in the API but merged in the UI (upload with seg ⇒ metrics). That's fine; make the results page say "Ground truth provided — evaluation metrics shown" explicitly.

**F10. Empty-segmentation state.** Verify with a no-tumor case; "No tumor voxels predicted" should be an explicit state in the viewer, 3D view and report. `MeasurementService` handles it (`present=False`), but the UI copy **cannot be verified from repository** without a no-tumor test fixture in the frontend tests.

**F11. Accessibility.**
* Good: skip link, aria labels on the viewer, progressbar roles.
* Gaps: the 3D viewer has no text alternative summarising the regions; keyboard slice navigation exists (`useSliceKeyboard`) but is undocumented in the UI.

**F12. Mobile.** The auth pages and dashboard are responsive. The three-plane viewer is not usable on phones; say so rather than trying to make it work.

---

## 7. Backend / API Gaps

| Endpoint | Purpose | Auth | Validation | Error handling | Tests | Issues |
|---|---|---|---|---|---|---|
| GET `/health` | Liveness + model state | Public | — | Good | `test_health.py` | Doesn't report queue depth or disk space |
| GET `/model/info` | Model provenance | Public | — | Good | `test_phase6_integration.py` | Exposes device/GPU name publicly (low) |
| POST `/auth/signup` `/login` `/logout` `/refresh` `/change-password` `/forgot-password` `/reset-password`, GET/PATCH `/auth/me` | Accounts | Mixed | Pydantic, strict | Good | `test_auth.py` (43) | Uncommitted; in-process rate limits |
| POST `/cases` | Create case | User + CSRF | — | Good | `test_cases.py` | No per-user quota |
| GET `/cases/{id}` | Case detail | Owner | UUID not validated (404 anyway) | Good | yes | No list-my-cases endpoint |
| POST `/cases/{id}/files/{modality}` | Upload | Owner + CSRF | Extension, size, NIfTI parse | Good | yes | Full-body spool before check; decompression bomb (§8) |
| POST `/cases/{id}/complete` | Validate case | Owner + CSRF | Spatial compatibility | Good | yes | No training-geometry check (B1) |
| GET `/cases/{id}/artifacts/{artifact}` | Stream NIfTI | Owner | Allowlist | Good | `test_artifacts.py` | `segmentation` alias = latest result (implicit) |
| POST `/predict`, `/evaluate` | One-shot ingest + job | User + CSRF | Magic bytes, size | Good | yes | **Unused by the UI** — duplicate surface |
| POST `/cases/{id}/predict` | Run job | Owner + CSRF | READY state | Enqueue failure → 500 (B3) | yes | No idempotency: double-click = two jobs |
| GET `/jobs` | List my jobs | User | limit 1–100 | Good | `test_ownership.py` | No pagination cursor |
| GET `/jobs/{id}` | Job status | Owner | — | Good | yes | No queue position |
| GET `/results/{id}` | Result | Owner | — | Good | yes | |
| GET `/results/{id}/measurements`, `/report` | Sub-views | Owner | — | Good | yes | `response_model=dict` — untyped OpenAPI |
| GET `/results/{id}/artifacts/segmentation` | Mask download | Owner | SHA-256 integrity | Good | yes | |
| POST `/voice/session` | Mint OpenAI secret | User + CSRF | — | 503 if unconfigured | `test_voice_session.py` | Rate-limited per user |
| **missing** | DELETE case/result, cancel job, list cases, export CSV | — | — | — | — | Needed for retention, UX and data rights |

**Other gaps:**

* **Concurrency:** a single worker is correct for one GPU. SQLite with `check_same_thread=False` plus a worker thread works, but it is a scaling ceiling.
* **Idempotency:** none on job creation. Add an `Idempotency-Key`, or reject a new job while one is QUEUED/RUNNING for the same case.
* **Cancellation:** none. It needs cooperative cancellation checked between patches, because a thread can't be killed. This also fixes B2.
* **Retries:** none. That's acceptable; failed inference is usually deterministic. Offer "Re-run" in the UI (it exists: `ResultsPage` → `predictCase`).
* **`get_session` commits on `AppError`** (`db/session.py`). This is intentional for failure bookkeeping, but it means a route that mutates state and then raises an `AppError` persists partial changes. Document the rule, or narrow it.
* **Error envelope:** consistent (`APIError`) everywhere. Good.

---

## 8. Security Findings

| Sev | Finding | Evidence | Fix |
|---|---|---|---|
| HIGH | **Decompression bomb / memory DoS on upload.** `inspect_nifti` loads full voxel data (`mmap=False`, `np.asanyarray(image.dataobj)`) with no check of header dims/dtype first. A small `.nii.gz` can declare a huge array. | `validation/nifti.py` | Read the header first; reject if `prod(dims) × itemsize` exceeds a cap (e.g. 512³ × 4 B), before touching `dataobj`. |
| HIGH | **Deployment without the Vercel rewrite breaks auth**, or forces third-party cookies. | `frontend/vercel.json` | Add the `/api/:path*` → Render rewrite (§12). |
| MEDIUM | **`torch.load(weights_only=False)` fallback** = arbitrary code execution if the checkpoint file is replaced. | `brats/checkpoint.py` `_load_payload` | Re-save the checkpoint without the NumPy RNG state so `weights_only=True` succeeds, then remove the fallback (or gate it behind an explicit env flag). Record the full SHA-256 and verify it at startup. |
| MEDIUM | **Voice assistant sends derived medical data to a third party.** Tool results include tumor volumes and region names, plus the user's audio, all sent to OpenAI Realtime. Voxels and masks are not sent. | `services/voice/voiceTools.ts` `summariseMeasurements` | Show an explicit disclosure and consent toggle; keep it disabled by default in production; document it in `docs/Voice_Assistant.md`. |
| MEDIUM | **No per-user job quota / predict rate limit.** One account can fill the 100-slot queue. | `job_queue.py` `maxsize=100`, `predict.py` | Limit one active job per user and N per hour. |
| MEDIUM | **Upload body is fully received before size checks.** Starlette spools it to temp disk. | `predict.py` seek-based size check | Enforce the body limit at the proxy (nginx `client_max_body_size`, Render limits); keep the app check. |
| MEDIUM | **No security headers** (CSP, X-Frame-Options/frame-ancestors, HSTS, Referrer-Policy, Permissions-Policy). | `nginx.conf`, `vercel.json` | Add headers. A CSP must allow the Google Fonts and OpenAI Realtime origins. |
| LOW | `/model/info` publicly exposes device and GPU name. | `health.py` | Move to authenticated, or trim. |
| LOW | `--forwarded-allow-ips *` trusts any X-Forwarded-For. It's safe only if the container is reachable only through the proxy. | `Dockerfile.backend` | Set it to the proxy CIDR where known. |
| LOW | 75 MB checkpoint committed to git (two versions in history, `.git` = 140 MB). | `git log -- models/best_model.pth` | Move to Git LFS or a release artifact with a SHA-256 manifest. |
| INFO | Test fixture key `sk-test-permanent-key-must-never-leak` is intentionally fake (`tests/test_voice_session.py`). No real secret was found in the git history search. | — | None |

**Checked and found OK:**

* **SQL injection:** ORM only, no raw SQL except fixed DDL.
* **Path traversal:** `_assert_safe_identifier`, `_assert_inside` and the artifact allowlist, all tested.
* **Subprocess:** none.
* **XSS:** React escaping; no `dangerouslySetInnerHTML` in the app code (not exhaustively grepped in the landing page; low risk).
* **Error leakage:** safe messages; paths and tracebacks stay in logs.
* **Log allowlist:** prevents logging voxels, emails and tokens.
* **Job/case IDs:** UUID4, and ownership is now enforced.
* **CORS:** explicit allowlist; the overly broad `*.vercel.app` regex was fixed in the auth work.
* **CSRF:** header token + Origin check.
* **Passwords:** Argon2id.

---

## 9. Performance Findings

**Measured:**

* Real case: 240×240×155, cropped to 149×186×144 → 8 patches.
* On MPS: preprocess 0.38 s, **inference 276 s**, total 277 s.
* Notebook, Tesla T4: 0.506 s per 128³ patch forward pass; 2.16 GB allocated.

| Optimization | Evidence | Impact | Complexity |
|---|---|---|---|
| **Benchmark CPU vs MPS vs CUDA and pick the device from data.** 34 s per patch on MPS suggests slow or fallback kernels (InstanceNorm3d/ConvTranspose3d on MPS). Unverified, so profile it. | Measured timing | HIGH | LOW |
| Remove the per-patch `gc.collect()` on CPU (`sliding_window.py`); call it once after the loop. | Code | MEDIUM on CPU | LOW |
| Batch 2–4 patches per forward when memory allows. | Code: batch size 1 | MEDIUM | LOW |
| `torch.autocast` fp16/bf16 on CUDA (training used AMP) — **only after a parity check** of the Dice change on the validation set. | Notebook: AMP enabled | HIGH on GPU | MEDIUM (needs validation) |
| Set `torch.set_num_threads` explicitly for CPU containers. | Not set | MEDIUM on CPU | LOW |
| Move mesh generation to a Web Worker; replace string-keyed `Map` edge cache with integer keys. | `meshGeneration.ts` main thread, `Map<string,…>` | MEDIUM (UI jank) | MEDIUM |
| Cache loaded modality volumes in the viewer. | Re-downloads on each switch | MEDIUM | LOW |
| Serve NIfTI with HTTP caching (`ETag` = stored SHA-256; immutable inputs). | No cache headers | MEDIUM | LOW |
| Lazy-load the landing three.js bundle. | Vite chunk warning | LOW–MEDIUM | LOW |

**Don't optimize:**

* Preprocessing (0.4 s).
* Model load (0.35 s).
* Measurements/metrics (not measured as a bottleneck; the KD-tree is fine at BraTS size).
* Cold start is dominated by importing torch, which you can't fix.

---

## 10. Database / Storage Findings

* **Schema:** cases → case_files, jobs → results (1:1), users, auth_sessions, password_reset_tokens.
  * Indexes exist on FK/status/user_id.
  * `results.case_id` duplicates `jobs.case_id`; this is acceptable denormalisation.
* **Migrations:** none. `create_all` plus a hand-rolled additive step (`db/session.py`). Adopt **Alembic** before the next schema change, and baseline the current schema.
* **SQLite in production:** it's a single file on local disk. On Render without a persistent disk, **all accounts, cases and results vanish on each deploy**. Use a Render persistent disk at minimum; Postgres if you need more than one instance.
* **File storage:** local `UPLOAD_DIR`. Inputs are about 30–40 MB per case (4 × ~8 MB gz) plus outputs, **forever**. There is no retention, deletion or quota.
  * **Fix:** add DELETE endpoints, a retention policy (e.g. N days after last access), and disk-space checks in `/health`.
* **Orphans:**
  * A failed upload leaves `CREATED/UPLOADING` cases and their files.
  * A failed `complete` leaves `FAILED` cases.
  * Nothing sweeps either. Add a periodic cleanup of cases older than X without a completed job.
* **Job lifecycle:**
  * Stale QUEUED/RUNNING jobs are failed on restart (`recover_stale_jobs`) but never re-enqueued.
  * B2/B3 above.
* **Duplicate uploads:** there's no dedup. Content SHA-256 is computed per volume, so dedup is possible but **not recommended**; privacy and simplicity outweigh the savings.
* **Legacy rows:** rows created before auth have `user_id NULL` and are invisible until assigned (`scripts/assign_legacy_owner.py`).
* **Verdict:** suitable for a single-instance demo on a persistent disk. **Not suitable** for multi-instance or long-lived production data without Postgres, Alembic, object storage and a retention policy.

---

## 11. Testing Gaps

**Current state:**

* Backend: 361 collected (357 pass, 3 skipped `test_real_checkpoint` candidates needing `BRATS_CANDIDATE_CHECKPOINT`, 1 slow).
* Frontend: 277 passing.

**Strong coverage:**

* Checkpoint loading.
* Preprocessing/postprocessing.
* Sliding window.
* Notebook parity.
* Provenance.
* Auth and ownership (43 + 11 tests).
* Viewer orientation (`sliceExtraction.test.ts`, 27).
* Meshing (24).
* Voice tools.

**Weak or missing:**

| Gap | Why it matters | Priority |
|---|---|---|
| `MetricsService`: 4 tests; **no reference-value test** for HD95/Dice | Two HD95 implementations disagree (README) | P1 |
| `MeasurementService`: 3 tests; no anisotropic-spacing test | Volumes are the headline clinical output | P1 |
| Training-geometry rejection (after the B1 fix) | Prevents silent wrong output | P0 |
| Job timeout/cancellation behaviour (B2) | Current tests don't cover a timeout firing mid-inference | P1 |
| Queue-full path (B3) | Untested error path | P2 |
| Decompression-bomb header check | Security | P1 |
| Real browser E2E (Playwright): signup → upload → wait → view → logout | Every frontend page test mocks `lib/api`; nothing exercises the real browser + backend | P1 |
| Frontend empty-segmentation and failed-job rendering | Common edge cases | P2 |
| nginx/Docker smoke test (upload a 10 MB file through nginx) | Would have caught B4 | P2 |
| Golden-case regression: a fixed BraTS case must reproduce a stored mask SHA / Dice within tolerance | Guards the model and pipeline against drift | P1 (needs the checkpoint in CI, or a nightly job) |

Mock-only tests: `ResultsPage.test.tsx`, `ReportPage.test.tsx`, `ViewerPage*.test.tsx` and `UploadPage.test.tsx` mock the API layer. That's appropriate for unit tests, but they prove nothing about integration; hence the Playwright item.

---

## 12. Deployment / Production Gaps

**Reliability**

* **Problem:** zombie inference on timeout; queue-full orphans; single-process in-memory queue.
* **Evidence:** `job_queue.py`, `predict.py`.
* **Risk:** stuck or falsely failed jobs.
* **Fix:** B2/B3 fixes plus cooperative cancellation.
* **Priority:** P0/P1.

**Security**

* **Problem:** missing headers; decompression bomb; unsafe checkpoint-load fallback; no job quotas.
* **Evidence:** §8.
* **Fix:** §8.
* **Priority:** P1.

**Scalability**

* **Problem:** one worker, SQLite, local disk.
* **Risk:** one slow case blocks everyone.
* **Fix:** keep a single GPU worker (correct), but expose queue position. Move to Postgres + object storage only when more than one instance is needed.
* **Priority:** P3.

**Observability**

* **Problem:** structured JSON logs exist; there are no metrics, no error tracking, and `/health` lacks queue depth and disk space.
* **Fix:** add queue depth, last-job duration and free disk to `/health`; add Sentry (or similar) with PII scrubbing.
* **Priority:** P2.

**Performance**

* **Problem:** 276 s per case on MPS; Render CPU time is unknown.
* **Fix:** §9 benchmark, then choose the instance type from the data.
* **Priority:** P1.

**Data integrity**

* **Problem:** ephemeral disk on Render.
* **Fix:** persistent disk, and back up DB + uploads.
* **Priority:** P0 for any real deployment.

**ML correctness**

* **Problem:** B1; checkpoint evaluation not reproducible.
* **Fix:** §5.
* **Priority:** P0/P1.

**Deployment**

* No CI.
* No `render.yaml`.
* The Render URL is not in the repo.
* `vercel.json` has no API rewrite.
* nginx body limit (B4).
* The checkpoint ships via git.
* **Fix:** GitHub Actions (pytest non-slow, vitest, `tsc`, `vite build`), `render.yaml` with disk and env, the Vercel rewrite, an nginx `client_max_body_size 600m;`, and checkpoint delivery by LFS or a release artifact with SHA verification.
* **Priority:** P0–P1.

**Maintainability**

* Duplicate ingest surfaces (`/predict`, `/evaluate` vs the case flow).
* 20+ docs with overlapping PRDs.
* Hand-rolled migrations.
* Two HD95 implementations.
* **Priority:** P2.

---

## 13. Documentation Gaps

| Doc | Problem |
|---|---|
| `README.md` | "Held-out" heading contradicts its own caveat. The epoch-28 evaluation table has no committed script or output (cannot be verified). The health example shows `"inference_source": "mock"` while the default backend is pytorch. |
| `frontend/src/pages/HomePage.tsx` (user-facing copy) | Claims the model is not loaded and inference is unavailable (B6). |
| `docs/10_Security_Design.md` | "MVP ships without gated auth"; outdated once the auth work is committed. Point to `docs/Authentication.md`. |
| `docs/05_High_Level_Design.md` | "SQLite / PostgreSQL" and a "checkpoint registry": there is no Postgres support or registry table. |
| `docs/PRD.md` vs `docs/Complete_PRD.md` | Near-duplicate ~1,100-line files. Keep one. |
| Notebook narrative | Stale "64³ / base_channels=16" failure-mode text (§5.6). |
| Deployment | No Render runbook (disk, env, instance type, checkpoint delivery). `docs/Authentication.md` covers auth only. |
| Troubleshooting | Missing: 413 on upload, model unavailable, slow inference, cookie not persisting. |
| Limitations | Should state plainly: BraTS-geometry, skull-stripped, co-registered inputs only; validation split used for selection; not clinically validated. |

---

## 14. New Feature Recommendations

### Tier 1 — Essential

| Feature | Why | User benefit | Technical requirements | Deps | Complexity | Risk | Priority |
|---|---|---|---|---|---|---|---|
| Training-geometry guard (reject; later reorient/resample) | Prevents silent wrong output | Trustworthy results | Check `aff2axcodes` and spacing in validation; clear error code and UI message | — | LOW (reject) / MEDIUM (resample) | Low | P0 |
| Cooperative job cancellation + real timeout | Fixes B2; lets users stop jobs | No stuck queue | Cancel flag checked between patches; `POST /jobs/{id}/cancel`; `CANCELLED` state | — | MEDIUM | Medium | P1 |
| Real progress + queue position | 5-minute opaque wait | Confidence the job is alive | Progress callback from the sliding window; queue index in job response | — | LOW | Low | P1 |
| Case/result deletion + retention | Sensitive data kept forever | Control over data | DELETE endpoints (owner-scoped), file removal, scheduled sweep | Auth | MEDIUM | Medium (irreversible) | P1 |
| Exports: segmentation NIfTI + measurements CSV | Research workflow | Use results elsewhere | Buttons + CSV endpoint | — | LOW | Low | P1 |
| WT/TC/ET regions in measurements and metrics | BraTS/clinical convention; README already uses them | Interpretable volumes | Composite masks in both services; schema fields | — | LOW | Low | P1 |
| Single HD95 implementation + reference tests | Consistency with published numbers | Comparable metrics | Port notebook HD95 or vice versa; golden tests | — | LOW | Low | P1 |

### Tier 2 — High-value

| Feature | Why | User benefit | Technical requirements | Deps | Complexity | Risk | Priority |
|---|---|---|---|---|---|---|---|
| Preprocessing QC warnings (non-skull-stripped, intensity outliers vs training fingerprint) | Catch bad inputs the geometry check misses | Fewer silent failures | Foreground fraction + intensity stats vs `dataset_fingerprint.json` | Training stats committed | MEDIUM | Must be labelled heuristic | P2 |
| Case history / "my cases" list with status | Currently only recent jobs | Navigate past work | `GET /cases` owner-scoped; dashboard table | Auth | LOW | Low | P2 |
| Longitudinal comparison (two cases, volume deltas) | The real clinical question is "did it grow?" | Change tracking | Link cases to a subject; side-by-side volumes; **no automatic registration initially** | Case history | MEDIUM | Medium (misread as validated) | P2 |
| Maximal diameter per region | Closer to clinical measurement practice | Familiar number | 3D extent / Feret diameter from mask | — | LOW | Low; label as automated | P2 |
| Audit trail (who viewed/ran/deleted what) | Accountability for sensitive data | Traceability | `audit_events` table written in services | Auth | MEDIUM | Low | P2 |
| Structured PDF report (server-side or print CSS) | `window.print` is fragile | Shareable report | Print stylesheet first; server PDF later | Exports | LOW–MEDIUM | Low | P2 |

### Tier 3 — Advanced (only after Phases 0–2)

| Feature | Why | Complexity | Risk | Priority |
|---|---|---|---|---|
| Automatic reorientation + resampling to training space with exact inverse | Accept real clinical NIfTIs | MEDIUM–HIGH | Parity must be re-proven | P3 |
| Manual segmentation correction (brush/erase per label) | Expert-in-the-loop | HIGH | Versioning of edited masks, provenance "edited" state | P3 |
| Calibrated uncertainty map | Highlight doubtful regions | MEDIUM | Needs a calibration study; otherwise misleading | P3 |
| Postgres + object storage + multi-instance | Scale | MEDIUM | Migration | P3 |

### Tier 4 — Nice-to-have

* Keyboard-shortcut help overlay.
* Presets for window/level.
* Dark print theme.
* Landing-page performance polish.

---

## 15. Features NOT Worth Adding Yet

| Don't build yet | Why |
|---|---|
| "Confidence %" / accuracy badges per case | No calibration study. A number would imply validated certainty that doesn't exist. |
| Clinician diagnosis fields, tumor grading, survival prediction | Unsupported by the model and evaluation; creates medical-claim risk. |
| DICOM ingestion / PACS integration | Large surface (anonymisation, series selection, registration). Solve NIfTI geometry correctly first. |
| Automatic modality classification (ML) | Needs a separate validated model. Slot-based identity is honest. |
| Multi-model ensembles / model zoo UI | One validated checkpoint isn't even reproducibly evaluated yet. |
| Specificity, accuracy, IoU, dozens of metrics | Noise at BraTS class imbalance; Dice/HD95 plus volumes suffice. |
| Real-time collaboration / sharing between users | Conflicts with the just-added isolation model; needs a permission design first. |
| Kubernetes / microservices / Celery | A single GPU worker is the correct architecture for current load. |
| More voice-assistant capabilities | It already sends derived data to a third party; stabilise consent and privacy first. |
| Email verification | Useful later; not a blocker for a research deployment behind sign-up. Add when accounts gate anything valuable beyond one's own data. |

---

## 16. Technical Debt

1. Two HD95 implementations (app vs notebook).
2. Duplicate ingest APIs: `/predict` and `/evaluate` (unused by the UI) vs the case flow.
3. Hand-rolled schema migration (`_ADDITIVE_COLUMNS`) instead of Alembic.
4. `config.py` model-path validation contradicts the factory's never-crash design (B5).
5. `checkpoint.py` unsafe `weights_only=False` fallback.
6. Imports inside the function body in `job_queue._execute_job_sync` (nibabel, numpy, services); minor.
7. `response_model=dict` on `/measurements` and `/report`: untyped API contract.
8. Frontend NIfTI parser ignores `scl_slope/scl_inter` and several datatypes (INT8, UINT32, INT64 fall through to float32 reinterpretation) (`lib/nifti.ts`).
9. Viewer: per-slice normalization; no volume cache; slice reset.
10. Docs sprawl (22 files, duplicate PRDs, stale security design).
11. The checkpoint is versioned in git.
12. `ReportPage` visual language diverges from the workbench.

---

## 17. Master Prioritized Backlog

| Priority | Problem / Feature | Category | Impact | Effort | Risk | Dependencies |
|---|---|---|---|---|---|---|
| P0 | Commit the auth/ownership work (review first) | Security | High | Low | Low | — |
| P0 | Training-geometry guard (reject non-LPS / non-1 mm) + tests | ML correctness | Critical | Low | Low | — |
| P0 | Vercel `/api` rewrite (or cookie mode decision) | Deployment | High | Low | Low | Render URL |
| P0 | Persistent disk (Render) for DB + uploads, backups | Data integrity | High | Low | Low | — |
| P0 | nginx `client_max_body_size` + security headers | Deployment/Security | High | Low | Low | — |
| P1 | Cooperative cancellation; fix timeout zombie (B2) | Reliability | High | Medium | Medium | — |
| P1 | Enqueue failure → 503 + mark job failed (B3); one active job per user | Reliability/Security | Medium | Low | Low | — |
| P1 | Header-size check before loading voxels | Security | High | Low | Low | — |
| P1 | Remove `weights_only=False` fallback; full checkpoint SHA-256 check | Security/ML | Medium | Low | Low | Re-saved checkpoint |
| P1 | Commit ep28 evaluation script + per-case CSV; fix README wording | Medical reliability | High | Low | Low | Training data access |
| P1 | Unify HD95; add WT/TC/ET; reference tests | Medical correctness | High | Low–Med | Low | — |
| P1 | Device benchmark + sliding-window fixes (gc, batching, threads) | Performance | High | Low | Low | — |
| P1 | CI: pytest, vitest, tsc, build | Reliability | High | Low | Low | — |
| P1 | Fix dashboard copy + landing links | UX/trust | Medium | Low | Low | — |
| P1 | Viewer: keep slice on modality change, volume-level normalization, volume cache | UX | Medium | Low | Low | — |
| P1 | Real progress + queue position | UX | Medium | Low | Low | — |
| P1 | Case deletion + retention sweep | Data/Security | High | Medium | Medium | Auth |
| P1 | Exports (NIfTI, CSV) | User value | Medium | Low | Low | — |
| P2 | Playwright E2E; golden-case regression | Testing | High | Medium | Low | CI |
| P2 | `/health` queue depth + disk; error tracking | Observability | Medium | Low | Low | — |
| P2 | `MODEL_PATH` missing → Unavailable instead of crash (B5) | Reliability | Medium | Low | Low | — |
| P2 | Voice consent/disclosure; default-off in production | Privacy | Medium | Low | Low | — |
| P2 | Alembic baseline | Maintainability | Medium | Medium | Medium | — |
| P2 | QC warnings (skull-strip, intensity) | ML | Medium | Medium | Low | Training stats |
| P2 | Case history, max diameter, audit trail, report polish | Features/UX | Medium | Medium | Low | Auth |
| P3 | Reorient/resample pipeline with inverse | ML | High | High | Medium | P0 guard, parity tests |
| P3 | Longitudinal comparison | Feature | High | Medium | Medium | Case history |
| P3 | Web Worker meshing; landing lazy-load | Performance | Medium | Medium | Low | — |
| P3 | Postgres + object storage | Scalability | Medium | Medium | Medium | Alembic |
| P3 | Manual correction; calibrated uncertainty | Advanced | High | High | High | Everything above |

---

## 18. Recommended Development Roadmap

### Phase 0 — Critical fixes

1. Review and commit the auth/ownership work. Assign legacy rows (`scripts/assign_legacy_owner.py`).
2. Add `assert_training_geometry` in `validation/nifti.py`:
   * orientation must be `('L','P','S')`;
   * spacing must be 1.0 mm ± 1%;
   * return a new error code `UNSUPPORTED_GEOMETRY` with a message naming the found orientation and spacing.
   * Call it from `CaseService.complete_case` and `RealBraTSInferenceService._validate_inputs`.
   * Add backend tests for RAS input and anisotropic input.
3. Add the Vercel rewrite `/api/:path*` → Render. Set the Render env per `docs/Authentication.md`.
4. Attach a Render persistent disk; point `DATABASE_URL` and `UPLOAD_DIR` at it; set up a backup.
5. nginx: `client_max_body_size 600m;` plus security headers. Add Vercel headers.

### Phase 1 — Correctness

1. Commit the checkpoint evaluation script and per-case CSV; record the full checkpoint SHA-256. Fix the README "held-out" wording and the stale notebook narrative.
2. Unify HD95 with the notebook implementation. Add WT/TC/ET to metrics and measurements. Add reference tests (analytic spheres/cubes, anisotropic spacing).
3. Fix `centroid_mm` (use the affine) or rename it; label the bbox as voxel indices.
4. Re-save the checkpoint for a `weights_only=True` load; remove the fallback.

### Phase 2 — Reliability

1. Cooperative cancellation: a `cancel_event` checked per patch; enforce the timeout via that event. Add a `CANCELLED` status and `POST /jobs/{id}/cancel`.
2. Enqueue failure → mark the job FAILED and return 503 `QUEUE_FULL`. Allow one active job per user.
3. Header-size check before loading voxels.
4. Missing checkpoint → `UnavailableInferenceService` (no crash).
5. `/health`: queue depth, disk free, last job duration.
6. CI workflow: backend non-slow tests, frontend tests, `tsc -b`, `vite build`.
7. Alembic baseline.
8. Playwright E2E with the mock backend; nightly golden-case run with the real checkpoint.

### Phase 3 — Security

1. Case/result deletion endpoints and a retention sweep.
2. Voice: consent toggle, disclosure, default off in production.
3. Checkpoint via LFS or a release artifact with SHA verification at startup.
4. Restrict `--forwarded-allow-ips`; move `/model/info` details behind auth.
5. Error tracking with PII scrubbing.

### Phase 4 — UX

1. Correct the dashboard copy; fix the landing links.
2. Viewer: preserve slices across modality switches; cache volumes; volume-level normalization; true window/level with presets; spacing-aware aspect.
3. Real progress (patch k/N), queue position, ETA.
4. Export buttons (NIfTI, CSV). Restyle the report to the workbench system and add print CSS.
5. Explicit empty-segmentation and failed-job states, each with a test.

### Phase 5 — High-value features

1. "My cases" history.
2. Maximal diameter per region.
3. Audit trail.
4. QC warnings (skull-strip, intensity outliers), labelled heuristic.
5. Device benchmark → instance choice; sliding-window batching; AMP only after parity validation.

### Phase 6 — Advanced features

1. Reorientation/resampling with an exact inverse and re-proven parity.
2. Longitudinal comparison.
3. Manual correction with versioned masks.
4. Calibrated uncertainty.
5. Postgres + object storage for multi-instance deployments.

---

## 19. Top 10 Things To Fix First

1. **Training-geometry guard** (B1): silent wrong segmentations are the worst failure mode for this app.
2. **Commit auth + add the Vercel `/api` rewrite**: without the rewrite, the deployed login won't persist.
3. **Persistent storage on Render**: otherwise every deploy wipes accounts and cases.
4. **Job timeout/cancellation** (B2): zombie inference and cascading timeouts.
5. **nginx body limit + security headers** (B4): the Docker deploy can't upload real files.
6. **Decompression-bomb header check**: a cheap fix for a real DoS.
7. **Reproducible checkpoint evaluation + unified HD95 + WT/TC/ET**: make the medical numbers defensible.
8. **Inference device benchmark and sliding-window fixes**: 276 s per case is the dominant UX cost.
9. **Dashboard copy + landing links**: users are currently told inference is unavailable.
10. **CI pipeline**: 634 tests exist but nothing runs them automatically.

---

## 20. Definition of Done for Production Readiness

* [ ] All work committed; CI green on every PR (backend non-slow, frontend, `tsc`, build).
* [ ] Inputs outside training geometry are rejected (or correctly transformed), with tests.
* [ ] The deployed checkpoint's full SHA-256 matches a committed evaluation record, and the evaluation is reproducible from committed code.
* [ ] One HD95 implementation, tested against reference values; WT/TC/ET reported.
* [ ] Jobs can time out and be cancelled without zombie work; queue-full returns 503; per-user job limits.
* [ ] Uploads: header-size check, proxy body limit set, magic-byte check.
* [ ] Auth: cookie mode works in the deployed topology (verified in a real browser); ownership tests pass; sessions revocable.
* [ ] Data: persistent storage, backups, deletion endpoints, a documented retention policy.
* [ ] Security headers set; no unsafe checkpoint loading; voice data sharing disclosed and opt-in.
* [ ] `/health` reports model, queue and disk; errors tracked with PII scrubbing.
* [ ] Median case inference time measured on the production instance and shown to users as an ETA.
* [ ] Playwright E2E covering signup → upload → result → viewer → export → logout passes in CI.
* [ ] Docs match the code: README limitations, deployment runbook, troubleshooting; no stale UI copy.
* [ ] Every screen and report states: research prototype, not a medical device, not clinically validated.

---

## If I were continuing development tomorrow

1. Review the uncommitted auth/ownership diff, then commit it on a feature branch.
2. Add `assert_training_geometry` (LPS + 1 mm) to `validation/nifti.py`, called from `complete_case` and `_validate_inputs`, with RAS/anisotropic rejection tests.
3. Add the `/api/:path*` rewrite to `frontend/vercel.json`, and set Render env vars (`AUTH_SECRET`, `FRONTEND_ORIGIN`, `CORS_ORIGINS`, SMTP) plus a persistent disk.
4. Add `client_max_body_size 600m;` and security headers to `docker/nginx.conf`. Add matching headers to `vercel.json`.
5. Add a header-dimension/dtype size check in `inspect_nifti` before reading `dataobj`, with a test.
6. Implement cooperative cancellation in `sliding_window_infer` (a per-patch event check), use it for the timeout, and make enqueue failure mark the job FAILED and return 503.
7. Run a CPU vs MPS benchmark on one case; remove the per-patch `gc.collect()`; pick the default device from the result.
8. Replace the stale `HomePage.tsx` copy and fix the landing `ROUTES.analysis/results` links.
9. Add a GitHub Actions workflow running `pytest -m "not slow"`, `vitest run`, `tsc -b` and `vite build`.
10. Commit the epoch-28 evaluation script and per-case CSV, unify HD95 with the notebook, add WT/TC/ET, and correct the README "held-out" wording.
