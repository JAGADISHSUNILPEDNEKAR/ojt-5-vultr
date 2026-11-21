# DICOM preprocessing contract (`clinical-dicom-v1`, `clinical-dicom-v2`)

**`clinical-dicom-v2`** (Item 20) is described at the end of this document. Everything before that section is `clinical-dicom-v1`, which is still the path whenever the v2 toolchain is not configured or does not verify.

**v1 status:** partial. A study can be parsed, de-identified, assembled, reoriented to LPS, and resampled to 1 mm. It cannot be brought to the training contract, so it is refused before inference.

The segmentation network was trained on BraTS volumes that were already 1 mm isotropic, LPS, skull-stripped, and co-registered. The notebook transcribed in `backend/app/inference/brats/preprocessing.py` does not perform those steps. It z-scores non-zero voxels and crops four voxels around the union foreground. The dataset it measured was uniform 240×240×155, 1.0 mm, orientation L/P/S. Channel order is `t1`, `t1ce`, `t2`, `flair`.

## What was verified in this repository

| Step | Evidence |
|---|---|
| Channel order `t1`, `t1ce`, `t2`, `flair` | `MODALITY_ORDER` in `backend/app/inference/brats/config.py` |
| Foreground z-score of non-zero voxels, background left at 0 | `foreground_zscore_normalize` |
| 4-voxel union-foreground crop | `BratsPreprocessingConfig` |
| Inputs already 1 mm and L/P/S | notebook measurement recorded as `orientation_uniform` and canonical `L/P/S` |
| Inference preprocessing does not resample, reorient, clip, percentile-normalize, or skull-strip | docstring of `load_and_preprocess_case` |

Foreground z-score is **not** applied during DICOM ingest. The inference preprocessor applies it. Doing it here would apply it twice.

## What is a new decision of this ingest profile

These are not recovered organizer parameters. They are recorded as `clinical-dicom-v1` choices:

- Classic MR Image Storage only (`1.2.840.10008.5.1.4.1.1.4`). Enhanced MR and `NumberOfFrames != 1` are refused.
- Uncompressed transfer syntaxes only: Implicit VR Little Endian, Explicit VR Little Endian, Explicit VR Big Endian.
- DICOM patient coordinates (LPS) are converted into a nibabel RAS+ affine with `(-x, -y, z)` on the direction cosines. `PixelSpacing` is (row, column). The volume axis 0 is the DICOM column index.
- Slices are ordered by `ImagePositionPatient` projected onto the slice normal. `InstanceNumber` is not the order.
- Reorientation uses nibabel orientation transforms, not an axis-label swap.
- Resampling uses `scipy.ndimage.affine_transform` with linear interpolation (`order=1`) and `cval=0`, targeting 1.0 mm within `1e-3` mm.
- A common grid means equal shapes and affines within 0.05 mm. A matching grid is not evidence of SRI24 registration.
- Categorical masks are not resampled on this path.

## What is unresolved, and therefore refused

| Stage | Reason code | What is missing |
|---|---|---|
| SRI24 registration | `missing_required_training_contract_parameter` | Atlas file, transform type, similarity metric, optimizer, interpolation, and the organizer software version |
| Skull stripping | `missing_preprocessing_dependency` | Method and tool version. No substitute mask is applied |

`clinical-dicom-v1` records both stages as `unavailable`. It does not download an atlas, run HD-BET or BET, or write `input/*.nii`. `inference_eligible` stays false. The worker also forces that flag false.

Input similarity (`docs/input_domain_check.md`) is called only on `PreparedInputs` whose source is `preprocessed_model_inputs`, after a passed contract. The production pipeline never reaches that call. It records `not_run`. `not_run` and `not_available` are not passes. `below_reference` remains a caution and does not gate NIfTI jobs.

## Known difference from the published evaluation

The published evaluation used already-preprocessed research data. A study converted by this profile, even if a later version finishes SRI24 and skull stripping, would still need a separate measurement. This profile does not claim that measurement. The §7.14 sentence is filled from the run record and says the provenance is incomplete.

## `clinical-dicom-v2` (Item 20): the registered path

**Status:** implemented and tested on synthetic and non-patient template data; external validation pending. The Item 20 status is set only in the execution log. A study that meets the training input contract is recorded with its model inputs and checksums, and is still refused for inference (`dicom_inference_handoff_not_enabled`). Handing converted studies to segmentation is not implemented in this build; enabling it is an owner decision. Decisions and evidence: `docs/dicom_item20_master_execution_log.md`.

### When v2 runs

Only when all four settings are present and every pin verifies at job time: `DICOM_REGISTRATION_PYTHON`, `DICOM_SKULLSTRIP_PYTHON`, `DICOM_SRI24_ATLAS_PATH`, `DICOM_HDBET_PARAMS_DIR` (optional: `DICOM_SKULLSTRIP_DEVICE`, `DICOM_TOOL_THREADS`, `DICOM_PREPROCESS_TIMEOUT_S`). Otherwise the job runs v1 and the run record's `toolchain` field says whether a toolchain was configured and why it did not verify. The atlas (CC BY-SA 3.0) and HD-BET weights (CC BY 4.0) are not distributed with this repository.

| Pin | Value |
|---|---|
| SRI24 atlas | CaPTk `atlastImage.nii.gz`, SHA-256 `423fcd9a…0e10`, 240×240×155, 1 mm, LPS, int16 |
| Registration | `picsl-greedy` 1.4.0.3 |
| Skull stripping | HD-BET 2.0.1, `release_2.0.0` parameters (four files pinned by SHA-256) |

### Stages (`pipeline_order`)

`instance_validation` → `series_integrity` → `modality_identification` → `volume_assembly` → `orientation_lps` → `sri24_registration` → `skull_stripping` → `contract_validation` → `input_similarity`.

- `orientation_lps` reorients each series to LPS without resampling. Values that do not fit int16 are refused, not rescaled.
- `sri24_registration`: N4-corrected copies drive registration only. T1ce → atlas is rigid (6 DOF, NMI, `100x50x10`) initialised by moments of inertia; T1, T2 and FLAIR → T1ce are rigid, initialised by image centres. Each modality is resampled **once**, LINEAR, through the composed chain, onto the atlas grid. Matrices are RAS, fixed → moving.
- `skull_stripping`: one HD-BET mask (test-time augmentation off) on the registered T1ce, applied to all four modalities.
- `contract_validation`: shape 240×240×155, atlas affine, LPS, int16, channel order `t1`, `t1ce`, `t2`, `flair`, zero outside the mask. Intensities are not normalised here; the inference preprocessor z-scores the foreground.
- `input_similarity` runs on the prepared model inputs (`preprocessed_model_inputs`).

Every stage records software versions, parameters, input and output SHA-256 lists, and (for the three geometric stages) geometry. Eligibility (`app/dicom/eligibility.py`) checks the v2 stage list for the v2 profile.

### PROPOSED safety bounds (not validation criteria)

| Check | Bound | Basis |
|---|---|---|
| T1ce vs atlas NMI after registration | ≥ 1.20 | template data only (ED-11) |
| each modality vs T1ce NMI | ≥ 1.10 | template data only (ED-11) |
| transforms | rigid: orthonormal within 1e-3, det > 0 | |
| brain-mask volume | 800–2200 ml | |
| largest mask component | ≥ 98 % of the mask | |
| mask inside the head | ≥ 99 % | |
| mask touching the grid edge | refused | |

A failure refuses the study with `registration_failure`, `registration_quality_failure`, `skull_stripping_failure`, `preprocessing_timeout` or `preprocessing_resource_failure`.

### What v2 does not establish

- Segmentation accuracy on converted studies. That needs external validation (Item 20 Gate E), which is pending.
- That the NMI and mask bounds are right for patient scans. They were set on non-patient template data.
- Equivalence with the organisers' preprocessing beyond the shared atlas, rigid model and single interpolation.

The §7.14 and §7.17 sentences are unchanged.

## Export geometry (item 20H, 2026-11-21): `schema_version` 2

The provenance records, per **assigned** series, what a later structure-set
export needs to place a mask in the patient's coordinate system:

| Field | Why it is kept |
|---|---|
| `series_instance_uid` | which source series the object references |
| `frame_of_reference_uid` | a structure set without one cannot be placed in patient coordinates. Previously read for one compatibility check and then discarded |
| `sop_class_uid` | the referenced SOP class of the source instances |
| `sop_instance_uids` | **in the same order as the assembled volume's third axis**, so a segmentation frame can name the slice it came from. The pairing is written as one record and never re-derived |
| `shape`, `image_orientation`, `origin_lps`, `pixel_spacing`, `slice_spacing`, `positions_mm` | the source grid, as the pipeline assembled it |
| `assigned_modality` | the slot it filled, because the registration chain is expressed per modality |

It is recorded when the series are assembled, which is **before** the contract
gates. A study refused at SRI24 or skull stripping still carries its geometry;
whether that is enough to export from is the export's own gate to decide
(`app/dicom/export_eligibility.py`), not this stage's.

The SRI24 matrices are **not** duplicated here. They were already persisted in
the `sri24_registration` stage as `parameters.matrices`, together with the
`matrix_frame` and `transform_direction` declarations that
`preprocess_engine._check_registration` validated. The export reads them there,
so it cannot disagree with the run that produced the mask, and it requires that
stage to have passed and to declare RAS / fixed-to-moving.

A record at `schema_version` 1 has no `export_geometry`, so a structure export
from it is refused with `no_source_geometry_recorded` rather than guessed at.
See `docs/items_21_22_build_decisions.md`.
