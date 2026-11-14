# DICOM preprocessing contract (`clinical-dicom-v1`)

**Status:** partial. A study can be parsed, de-identified, assembled, reoriented to LPS, and resampled to 1 mm. It cannot be brought to the training contract, so it is refused before inference.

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
