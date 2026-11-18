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

## Running the demonstration locally

1. Toolchain: the `~/ojt5_item20b` venvs, the pinned atlas, and `~/hd-bet_params/release_2.0.0`. These
   are what was used above.
2. Backend from `backend/`, all on one line or exported:
   `ENABLE_DICOM_INFERENCE=true DICOM_REGISTRATION_PYTHON=… DICOM_SKULLSTRIP_PYTHON=… DICOM_SRI24_ATLAS_PATH=…
   DICOM_HDBET_PARAMS_DIR=… DICOM_SKULLSTRIP_DEVICE=mps FRONTEND_ORIGIN=http://localhost:5173
   ../.venv/bin/uvicorn app.main:app --port 8000`
3. Frontend: `cd frontend && npx vite --port 5173`. Sign in, open **DICOM**, choose the `.zip`, then
   **Upload study**.
4. Wait about 10 minutes for preprocessing, then about 2–3 minutes for segmentation. The page polls on its own. Then click
   **Open segmentation result** → **viewer** → **Open 3D viewer**.
5. Run one heavy job at a time on an 8 GB machine.

## Deployment (Hugging Face Space): not ready

Not done, and the switch stays off in production:
- The Docker image has neither Greedy nor HD-BET environments.
- The atlas and weights are not shipped. Hosting and attribution are OD-5.
- CPU runtime for HD-BET is unmeasured (OD-6). The free CPU Space may exceed the timeout.
- Real-scan calibration of the bounds is not authorised (OD-3).

A workable path is a GPU Space, or a separate preprocessing worker. That needs two extra venvs
(about 3 GB with CPU torch), the pinned atlas and weights with licence notices, and a
`JOB_TIMEOUT_SECONDS` sized from a measured CPU run.

Rollback: unset the switch. Studies then refuse as before, and existing results keep their `research_demo` label.

## Known gaps

- The 3D view does not repeat the research-demo label; the DICOM page, result page and 2D viewer show it.
- The viewer case card reads "No ingest profile recorded" for a handed-off case. DICOM de-identification
  is recorded on the study, not the NIfTI ingest profile.
- `GET /dicom/profile` still reports `clinical-dicom-v1` even when v2 is configured.
- No real-patient DICOM case has been run. That needs a data-use decision first.
