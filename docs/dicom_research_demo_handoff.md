# DICOM → segmentation: research-demonstration handoff (ED-15)

**Research Demonstration — Not Clinically Validated.** This switch lets a DICOM study that passed the full
`clinical-dicom-v2` contract reach the existing 3D U-Net. It does not validate the conversion.
Gate E (external validation) is blocked and the Gate F bounds are PROPOSED.
Turning the switch on anywhere is owner decision OD-1 (`docs/dicom_item20_master_execution_log.md` §3).

## What happens

```
upload (.dcm files or one .zip)  →  ingest-dicom-v1 de-identification  →  series integrity
  →  modality identification (T1 / T1ce / T2 / FLAIR; a reader can assign)  →  volume assembly  →  LPS
  →  SRI24 rigid registration (Greedy, pinned CaPTk atlas)  →  HD-BET brain mask (on registered T1ce)
  →  contract validation (240×240×155, 1 mm, LPS, int16, zero outside mask)  →  input similarity
  →  [switch OFF]  refused: dicom_inference_handoff_not_enabled            (ED-7, the default)
  →  [switch ON ]  handoff: re-hash the 4 model inputs against the run record and the contract stage,
                   copy them into the case's input/ as t1/t1ce/t2/flair.nii.gz,
                   validate with the unchanged NIfTI path (inspect_nifti + complete_case → READY),
                   queue ONE ordinary PREDICT job  →  shared worker  →  same checkpoint, same postprocessing,
                   same result record, viewer, 3D view and measurements as a NIfTI upload.
```

- Fail-closed. A wrong path, a hash mismatch, a non-contract output, or a case that does not reach READY
  gives `dicom_inference_handoff_failed`. The attached files are removed and no job is queued.
- If no inference backend is available, the study is refused with `dicom_inference_unavailable`.
- Pipeline refusals keep their own reason. A `clinical-dicom-v1` study is never handed off.
- The study API gains `handoff` (label, channel order, input SHA-256s, model version, problems) and
  `prediction` (the PREDICT job id and status). The result API gains `research_demo`, which is absent
  for NIfTI results. No paths, UIDs or patient attributes appear in either.
- `result.json` records `dicom` provenance: the study row, run id, profile, input hashes and each
  stage's tool versions.
- Display space: the overlay is shown on the SRI24 model-input grid, not on the original scanner grid.
  Mapping back to native space is not implemented.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `DICOM_INFERENCE_ENABLED` (alias `ENABLE_DICOM_INFERENCE`) | `false` | The switch. |
| `DICOM_INFERENCE_MODE` | `research_demo` | The only accepted value. |
| `DICOM_REGISTRATION_PYTHON` | unset | Interpreter with `picsl-greedy` 1.4.0.3, SimpleITK, nibabel. |
| `DICOM_SKULLSTRIP_PYTHON` | unset | Interpreter with `hd-bet` 2.0.1 / nnU-Net v2 / torch. |
| `DICOM_SRI24_ATLAS_PATH` | unset | CaPTk `atlastImage.nii.gz` (SHA-256 pinned; CC BY-SA 3.0). |
| `DICOM_HDBET_PARAMS_DIR` | unset | HD-BET `release_2.0.0` weights (pinned; CC BY 4.0). |
| `DICOM_SKULLSTRIP_DEVICE` | `cpu` | `cpu`, `mps` or `cuda`. |
| `JOB_TIMEOUT_SECONDS` | 1800 | Covers the whole preprocessing job; the PREDICT job has its own. |

If any of the four toolchain paths is unset or fails its pin check, the study runs as `clinical-dicom-v1`
and is refused at SRI24. The switch then has no effect.

## Measured run (2026-11-18, MacBook, 8 GB, MPS)

Input: a synthetic 4-series study (496 instances, 31.9 MB zip) made from the public SRI24 template by
`backend/scripts/validate_preprocessing_template.py` (`template_dicom`). The "lesion" is a synthetic
bright 12 mm sphere on T1ce only. This proves the plumbing with the real tools and the real
checkpoint. **It is not evidence of tumour-segmentation quality.**

| Item | Value |
|---|---|
| Upload → preprocessed + handed off | 605 s (HD-BET on MPS dominates) |
| Handoff → segmentation COMPLETED | 139 s |
| Checkpoint | `unet3d-ep28-bba425f88b63` (pytorch, MPS); result provenance `verified_real` |
| All 9 v2 stages | passed; 4/4 series identified without a reader |
| Segmentation | 240×240×155, 1 mm, LPS, same grid as inputs; labels {0, 2: 112 vox, 4: 7327 vox} |
| Volumes | WT 7.44 cm³, TC 7.33 cm³, ET 7.33 cm³ (sphere: 7.24 cm³) |
| Same inputs via NIfTI `/predict` | identical voxels and affines; segmentation identical (Dice 1.0 WT/TC/ET) |
| Peak RSS | app process 1.35 GB; tool subprocesses 0.84 GB |

The NIfTI-path input files are not byte-identical. The ingest de-identification rewrites the NIfTI
header (`scl_slope`/`scl_inter`), while the voxel data and affine are unchanged.

The frontend was checked in a browser against that run:
- DICOM page: research label, stages, series and "Segmentation completed" with a link to the result.
- Result page: the research-demo banner.
- 2D viewer: axial, coronal and sagittal views with the overlay on the sphere.
- 3D view: volumes match the API.

The run report and screenshots are kept outside the repository, in `~/ojt5_dicom_demo/`.

## Real public DICOM cases (2026-11-20)

Three UPENN-GBM studies were taken from TCIA (CC BY 4.0, DOI 10.7937/TCIA.709X-DN49). Each passed
three checks: it maps through the TCIA crosswalk to exactly one BraTS 2021 ID, it is in the
checkpoint's legacy validation split (never trained on, but used for model selection), and the access
guard found it disjoint from the locked hold-out. Case identifiers are kept outside the repository.

**Compatibility fix.** TCIA ships each "Processed_CaPTk" series as its own study with its own Frame
of Reference. The copies were regrouped so that one Study UID and one Frame of Reference UID cover a
case. Pixels and geometry are unchanged, and v2 registers every series to the T1ce itself.

| | Case 1 | Case 2 | Case 3 |
|---|---|---|---|
| Series | T1 MPRAGE, T1 post, T2 SPACE (sagittal), FLAIR (3 mm) | same | same |
| Modality step | FLAIR carries a contrast-agent tag → reader confirms | same | same |
| T1ce→atlas NMI | 1.087 | 1.101 | 1.107 |
| Result at the 1.20 floor | refused | refused | refused |
| Result with override 1.08 (ED-16) | segmented | segmented | refused at skull strip: mask reaches the bottom of the SRI24 grid (brainstem) |
| Upload → result | 293 s | 173 s | — |
| Model output (cm³) | WT 40.1 (NCR 3.1, ED 30.9, ET 6.1) | WT 28.9 (NCR 0.5, ED 22.9, ET 5.6) | — |
| BraTS-preprocessed reference, legacy val Dice WT/TC/ET | 0.91 / 0.93 / 0.89 | 0.73 / 0.89 / 0.87 | 0.91 / 0.93 / 0.72 |

Visual checks of each case's checkerboards and overlays show:
- Registrations were correct despite the NMI refusal.
- Skull-strip masks were correct.
- Segmentations sit on the rim-enhancing lesion (ET and NCR) and on the FLAIR hyperintensity (ED).

The reference Dice is the model's score on BraTS's own preprocessing of the same subject. It is not a
score of the DICOM-path output: no ground truth was compared.

A bug was found by these runs and fixed. `case_blocks_inference` compared attempt numbers across
jobs. The confirmation job restarts at attempt 0, so every reader-confirmed study's PREDICT job failed
with `INVALID_CASE_STATE`. A regression test now covers this.

## Running the demonstration locally

1. Toolchain: the `~/ojt5_item20b` venvs, the pinned atlas, and `~/hd-bet_params/release_2.0.0`. These
   are what was used above.
2. Backend from `backend/`, all on one line or exported:
   `ENABLE_DICOM_INFERENCE=true DICOM_REGISTRATION_PYTHON=… DICOM_SKULLSTRIP_PYTHON=… DICOM_SRI24_ATLAS_PATH=…
   DICOM_HDBET_PARAMS_DIR=… DICOM_SKULLSTRIP_DEVICE=mps FRONTEND_ORIGIN=http://localhost:5173
   ../.venv/bin/uvicorn app.main:app --port 8000`
   For the real UPENN-GBM cases also set `DICOM_QA_NMI_T1CE_MIN=1.08` (ED-16; operator override,
   not approved).
3. Frontend: `cd frontend && npx vite --port 5173`. Sign in, open **DICOM**, choose the `.zip`, then
   **Upload study**. For the UPENN-GBM cases the study stops at "Waiting for modality assignment".
   Assign `t1 axial` → t1, `t1 axial stealth-post` → t1ce, `T2 SAG SPACE` → t2 and
   `t2_Flair_axial` → flair, then click **Record assignment**.
4. Wait about 10 minutes for preprocessing, then about 2–3 minutes for segmentation. The page polls on its own. Then click
   **Open segmentation result** → **viewer** → **Open 3D viewer**.
5. Run one heavy job at a time on an 8 GB machine.

## Deployment (Hugging Face Space): not ready (see the Gradio correction below)

Not done, and the switch stays off in production:
- The Docker image has neither Greedy nor HD-BET environments.
- The atlas and weights are not shipped. Hosting and attribution are OD-5.
- CPU runtime for HD-BET is unmeasured (OD-6). The free CPU Space may exceed the timeout.
- Real-scan calibration of the bounds is not authorised (OD-3).

A workable path is a GPU Space, or a separate preprocessing worker. That needs two extra venvs
(about 3 GB with CPU torch), the pinned atlas and weights with licence notices, and a
`JOB_TIMEOUT_SECONDS` sized from a measured CPU run.

**CPU measurement (2026-11-20, real case 1, 2 threads):**
- Ingest, de-identification and scan-type detection: seconds. SRI24 registration of all four series: about 40 s.
- **HD-BET on CPU was killed twice before finishing its first of 12 sliding-window patches.** Peak memory footprint was 24.3 GB the first time and 23.6 GB with oneDNN disabled; resident memory was 5.5 GB and 4.9 GB on an 8 GB machine.
- A free CPU Space (16 GB) is therefore not expected to run skull stripping.
- A crashed runner used to hang the job until the tool timeout, because an orphaned nnU-Net worker held the output pipe. Runners now write to files, lead their own process group, and the group is killed on exit or timeout (`backend/tests/test_dicom_tool_runner_orphans.py`).
- Viable hosts: a GPU Space (HD-BET is built for CUDA), or the local Mac (MPS), where real cases take 3–5 minutes.

**Deploying to the Hugging Face Space (prepared 2026-11-20, not deployed by this session):**
1. The root `Dockerfile` now builds two tool venvs (`/opt/dicom-reg`, `/opt/dicom-ss`).
   `docker/fetch_dicom_assets.py` downloads the atlas (CaPTk GitHub) and the HD-BET weights (Zenodo
   record 14445620) and verifies every SHA-256 pin. A mismatch fails the build. The fetch was tested
   locally: 129 MB, 145 s. Both venvs resolve for Linux x86_64 / Python 3.12.
2. The image sets only the tool paths, `DICOM_SKULLSTRIP_DEVICE=cpu` and `DICOM_TOOL_THREADS=2`. The
   switches are Space variables (Settings → Variables): `ENABLE_DICOM_INFERENCE=true`, plus
   `DICOM_QA_NMI_T1CE_MIN=1.08` for the real UPENN-GBM cases. Deleting the variables rolls back
   without a rebuild.
3. Expected on the free CPU tier: ingest, registration (about 40 s) and then skull stripping, which is
   refused with `skull_stripping_failure` or `preprocessing_resource_failure` when HD-BET runs out of
   memory. On GPU hardware, build with `--build-arg HDBET_TORCH_INDEX=https://download.pytorch.org/whl/cu121`
   and set `DICOM_SKULLSTRIP_DEVICE=cuda`.
4. The image grows by roughly 2–3 GB (a second torch plus nnU-Net) and the build takes a few minutes longer.

**Correction (2026-11-20): the live Space is a Gradio Space, not a Docker Space.** Its README says
`sdk: gradio` and `app_file: app.py` on `zero-a10g` hardware, so Hugging Face runs `python app.py` and
never builds the Dockerfile. The first deploy (549e0f9) therefore ran `clinical-dicom-v1`: the stage
list showed `resample_1mm` / `common_grid` and registration `not_run`. The Dockerfile block remains
for Docker hosts. For the Space:
1. `app.py` loads `docker/space_dicom_toolchain.py` before importing the backend. It sets the same
   DICOM_* paths (under `/tmp/dicom-toolchain`, `setdefault`, so Space variables win), then builds both
   interpreters and fetches the verified assets in a background thread. The API starts at once.
2. Fail-closed: the assets folder is moved into place only after both interpreters installed and every
   pin verified. Until then, or after any failure, studies run `clinical-dicom-v1` and refuse at
   registration. Progress is in the Space logs as `[dicom-toolchain] ...` lines. The last one is
   `ready: new DICOM studies run clinical-dicom-v2`.
3. A study uploaded before `ready` keeps its v1 refusal. Upload it again afterwards.
4. Each restart of the Space reinstalls (the container disk is ephemeral).
5. `DICOM_TOOLCHAIN_SETUP=off` skips the installer.
6. ZeroGPU gives CUDA only inside `@spaces.GPU` calls in the app process. The HD-BET subprocess
   therefore runs on CPU. The Space's status panel showed 104 GB RAM (2026-11-20), well above the
   ~24 GB peak measured on the Mac, so CPU skull stripping may finish there. That is untested.

Rollback: unset the switch. Studies then refuse as before, and existing results keep their `research_demo` label.

## Known gaps

- The 3D view does not repeat the research-demo label; the DICOM page, result page and 2D viewer show it.
- The viewer case card reads "No ingest profile recorded" for a handed-off case. DICOM de-identification
  is recorded on the study, not the NIfTI ingest profile.
- `GET /dicom/profile` still reports `clinical-dicom-v1` even when v2 is configured.
- Real cases need the ED-16 override. The NMI floor and the mask-edge check are uncalibrated on real scans (OD-2/OD-3).
