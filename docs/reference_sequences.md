# Reference-sequence viewing

Item 15 of `target.md`. One optional reference volume per study, shown in the
item 4 grid. It is a derived map the reader already has. This application
displays it. It does not analyse it.

ADC, rCBV, and MRS as model features stay out of scope. That boundary is
`target.md` §6.4 and `roadmap.md` §8, and it is unchanged. Full 4D DSC/DCE
time series, pharmacokinetic modelling, and MRS spectral display stay deferred
(`target.md` §5).

## What can be stored

One file per study, in `cases/{case_id}/reference/volume.nii` or
`volume.nii.gz`. The original bytes are kept. The stored name is not the
upload name. The row is `reference_volumes`, one per case (`case_id` is unique).

The reader chooses the type. The choices are:

| `reference_type` | Label | What it is |
|---|---|---|
| `adc` | ADC | A single 3D apparent-diffusion-coefficient map |
| `rcbv` | rCBV | A single 3D relative-cerebral-blood-volume map |
| `mrs_map` | MRS map | A single 3D derived map the reader has already made |

The type is a form field. It is not read from the filename and it is not
inferred from voxel values. `t1`, `t1ce`, `t2`, and `flair` are rejected as
types. A second upload replaces the one stored volume. The four modality files
are not replaced.

Supported files are NIfTI-1, `.nii` and `.nii.gz`, the same parser the study
uses (`inspect_nifti`). The volume must be 3D after a singleton axis is
squeezed. DICOM is rejected. A 4D file is rejected, including a DSC/DCE time
series and an MRS spectrum. A 2D file is rejected. A file that is not NIfTI is
rejected. An all-zero map is rejected by the existing empty-volume check.

A 3D MRS map is accepted only because the reader named it `mrs_map` and the
file is one NIfTI volume. That is not MRS spectroscopy. Spectral parsing,
reconstruction, and metabolite fitting are not implemented.

The application does not read acquisition parameters, b-values, echo times,
post-processing software, or scanner calibration. It does not claim that an
uploaded ADC or rCBV map is quantitatively valid.

## Provenance

The row stores the user-selected type, the original filename (basename only;
path segments are stripped), size, SHA-256 of the file bytes, shape, spacing,
affine, whether the geometry matches the study, the geometry sentence, and
timestamps. The response does not include a filesystem path.

`content_sha256` is the hash of the file, not of a derived array. Activity
rows are `reference_volume.uploaded`, `reference_volume.replaced`, and
`reference_volume.deleted`. The detail is the type. The original filename is
not written to the log.

The case must be `READY`. An upload before that is `409 INVALID_CASE_STATE`.
Uploading, replacing, or deleting does not change the case status and does not
start a job.

## Geometry

Compatibility is a header comparison against every stored primary modality
(T1, T1ce, T2, FLAIR): shape, then spacing, then affine, then orientation.
Tolerances are the study tolerances (`SPACING_RTOL` / `SPACING_ATOL`,
`AFFINE_RTOL` / `AFFINE_ATOL`). Matching shape with a different affine is
recorded as incompatible. The message says that matching dimensions are not
anatomical registration.

A compatible header is not a registration and does not verify calibration.
The viewer still compares the parsed reference affine with the study MRI
before drawing. If that second check disagrees, the pixels are withheld.

An incompatible volume is stored. It is not resampled, registered, deformed,
or interpolated, and the primary MRI geometry is not changed. The grid pane
shows the geometry sentence and draws no pixels. There is no second viewer
that shows the map on its own grid, because that would still invite a
slice-by-slice comparison the headers do not support.

## How it is shown

The default viewer is still the three-plane layout. Opening **4 sequences**
still shows T1, T1ce, T2, and FLAIR. Nothing is replaced until the reader
clicks **Show in place of** one of those four. **Return to four sequences**
puts that pane back. Switching to **3 planes** clears the replacement.

The reference pane is labelled `Reference · ADC`, `Reference · rCBV`, or
`Reference · MRS map`, with an amber frame and the slot it stands in
(`In place of T2`, for example). It does not show the segmentation overlay.
It has no capture button, so the map cannot enter a PNG, the PDF, or the
tumor board packet. Brush and eraser are not attached to it. Measurement
tools stay on the three-plane layout and stay off while the reference pane
is the thing on screen.

Window and level for the map are stored by `reference_id`. ADC and rCBV do
not share a range. The presets are labelled `This map, N–M%`. The MRI window
controls stay on the primary sequence. Cursor values are labelled
`source-dependent`. They are the stored voxel values. They are not ADC in
mm²/s, not rCBV ratios, and not metabolite concentrations.

The §7.11 sentence is shown in the grid whenever the reference pane is on
screen, including when the pixels are withheld:

> This is a reference sequence, shown for viewing only. It is not part of the four-modality input contract: no model received it, no measurement is derived from it, and the input-similarity check does not cover it. Parametric maps such as ADC and rCBV depend on acquisition and post-processing parameters that this application does not read and cannot verify. Interpret it in your own reading environment.

The same sentence is `REFERENCE_SEQUENCE_DISCLAIMER` in
`backend/app/services/reference_volume.py` and
`frontend/src/lib/referenceSequence.ts`.

## What is not computed

No ADC or rCBV statistic, ratio, threshold, heatmap, or classification.
Nothing from the map is written into measurements, structured findings, the
CSV export, the PDF report, or the tumor board packet. RANO categories are
unchanged. The item 11 non-enhancing measurement is unchanged.

## Inference

The file lives outside `cases/{id}/input/`. Segmentation resolves T1, T1ce,
T2, and FLAIR from that directory. The grade model resolves the same four,
plus the segmentation. The tumour-type classifier resolves T1ce. Input
similarity loads those four. Preprocessing stacks those four on axis 0 and
ignores any extra key. A reference upload, replacement, or deletion does not
call those paths. Stored predictions and measurements are left as they were.

`GET /api/v1/cases/{case_id}/artifacts/adc` stays a 400. ADC is not an
artifact name.
