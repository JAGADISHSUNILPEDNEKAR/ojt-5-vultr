# Item 20A — SRI24 registration and skull-stripping feasibility

**Status:** investigation only. Written 2026-11-16 against commit `ec9faca`.
**Scope:** how a clinical DICOM study could be brought to the spatial input
conditions of the trained segmentation network, and what must be established
before that is built.
**This document does not change** the DICOM pipeline, eligibility rules, the
input-similarity check, model input construction, or the refusal reason
`missing_required_training_contract_parameter`. Item 20 stays **partial /
blocked**.

**Decision:** **BLOCKED BY MISSING TRAINING-PROCESSING EVIDENCE.** The organizer
pipeline can now be identified at the level of source code. That is a big step
past "not in this repository". The specific atlas file, software versions and
skull-stripping model that produced the released BraTS 2021 volumes are still
unrecorded. Section 11 names the evidence and the one bounded milestone that can
supply most of it.

**Update after 20B (same day, §15):** the atlas question is answered. The
training grid is the current CaPTk SRI24 file (header identical; mean of 7
cases aligns within one voxel). The pre-2020 CaPTk file is excluded. Licences
are resolved except for HD-BET/SynthStrip deployment details. Greedy needs
moments initialisation, subprocess isolation and tolerance-based provenance.
**The decision stays BLOCKED**, now on skull-stripping evidence only (§15.6).

**Update after the 20C-2 pilot (2026-11-17, §17):**

- **Scope:** 30 UPENN-GBM cases rebuilt from raw DICOM, with 0 hold-out
  overlap.
- **Same data, different pose:** the reconstruction carries the same
  intensities as the released volumes but sits about 1.9 mm / 1.6° (median)
  from the released pose. Undoing that rigid offset gives r ≥ 0.98 in every
  case.
- **Masks:** BrainMaGe and HD-BET reproduce the released masks at Dice ≈ 0.965.
  For the model the choice is immaterial (agreement changes by < 0.001).
- **Model agreement:** with the pose aligned, the network's predictions agree
  with those on released inputs at a median Dice of WT 0.963, TC 0.984 and ET
  0.967.

- **Delivered segmentation:** run as built, in its own pose, the pipeline's
  segmentation agrees with the prediction on released data at WT 0.961, TC
  0.969 and ET 0.944 (T3c).

**Decision now: FEASIBLE IN PRINCIPLE, PENDING MULTI-SITE VALIDATION.** Item 20
stays partial, and nothing in the application changed.

---

## 0. Evidence labels used in this document

| Label | Meaning |
|---|---|
| **V** — verified | Measured or read directly in this session, on this machine |
| **R** — repository | Stated in this repository's code or docs, not re-measured |
| **E** — external | Read in this session from primary external documentation or source code (URL given) |
| **A** — assumption | Reasoned inference, not yet tested |
| **U** — unknown | No evidence found |

Nothing was downloaded into the repository. No atlas, model weight or tool was
installed. External source code was read through the GitHub API; images were not.

---

## 1. Executive findings

1. **The training data's origin is identified.** The segmentation notebook trains
   on the Kaggle mirror `dschettler8845/brats-2021-task1`, file
   `BraTS2021_Training_Data.tar`, 1251 cases (R, notebook Stage A).
2. **The organizer pipeline is identifiable at the level of source code.** BraTS
   2021 says its preprocessing is DICOM→NIfTI, co-registration to SRI24, 1 mm
   resampling, then skull stripping, "publicly available through" CaPTk and FeTS
   (E, [Baid 2021]). FeTS 2021 says that pipeline is "identical" and rigid, using
   Greedy (E, [Pati 2021]). CaPTk's `BraTSPipeline.cxx` contains the exact Greedy
   commands (E, §4.3).
3. **The organizer pipeline is not pinned to a version.** No source gives the
   CaPTk version, Greedy version, atlas file revision or skull-stripping model
   used for the 1251 released cases. CaPTk replaced its SRI24 atlas file on
   2020-05-29, so **at least two CaPTk "SRI24" files exist** (E, §4.4).
4. **The BraTS headers cannot fingerprint the atlas.** The local BraTS 2021
   headers carry a synthetic origin `(0, 239, 0)`, mixed `sform`/`qform` codes and
   mixed dtypes (V, §2.3).
5. **New side finding, outside 20A's scope: the BraTS-SSA files used as the
   degradation domain are stored with the anterior/posterior axis reversed
   relative to BraTS 2021.** The segmentation path does not reorient, and training
   augmented left/right flips only (V, §2.4). This is reported, not fixed.
6. **The current DICOM pipeline would double-interpolate** if registration were
   bolted on after the existing `resample_1mm` stage (R, §3.2). Any implementation
   must resample native→atlas once.
7. **Recommended direction:** reconstruct the CaPTk BraTS semantics with
   **Greedy** (Apache-2.0) and the **CaPTk SRI24 atlas**. That means T1CE as the
   reference, rigid 6-DOF NMI, N4 used only for registration, composed transforms
   and a single linear resample, with skull stripping in atlas space and **one
   mask applied to all four modalities**. The skull-stripping tool is the least
   settled choice (§6, §11).

---

## 2. Phase A — Repository and training-data audit

### 2.1 What was read

`target.md` (item 20, §7.14), `roadmap.md`, `docs/dicom_preprocessing_contract.md`,
`docs/dicom_architecture.md`, `docs/dicom_ingest_operations.md`,
`docs/input_domain_check.md`, the segmentation notebook
`notebook/notebookd7ed0558bb (2).ipynb` (all cells),
`backend/app/dicom/{contract,pipeline,geometry}.py`,
`backend/app/inference/brats/{config,preprocessing}.py`,
`backend/app/validation/nifti.py`, `backend/app/worker.py`,
`docker-compose.yml`, `docker-compose.gpu.yml`, and the DICOM test files under
`backend/tests/`.

### 2.2 The seven audit questions

| # | Question | Answer | Label |
|---|---|---|---|
| 1 | Original SRI24 atlas files present locally? | **No.** A repository-wide search and a filesystem search for `sri24`, `spgr`, `atlas` and CaPTk files found nothing relevant | V |
| 2 | Registration transforms or scripts? | **No.** No Greedy, ANTs, elastix, FLIRT or CaPTk invocation anywhere in the repository | V |
| 3 | Skull-stripping masks or scripts? | **No.** `ANTIGRAVITY_HANDOFF.md` *suggests* `dcm2niix` + HD-BET. That is a proposal, not evidence of the training pipeline | V |
| 4 | Training data-preparation scripts outside the notebook? | **No.** The notebook extracts the Kaggle tarball and reads it as-is | V |
| 5 | Does training documentation identify the preprocessing source? | **Partly.** The notebook names the dataset. It says nothing about how the organizers produced it | V |
| 6 | Can the exact training reference grid be reconstructed? | **The voxel grid, yes; its atlas identity, not yet.** Every case is 240×240×155 at 1.0 mm, L/P/S (R, notebook §5.1/§8.1; V on 7 local cases). Which atlas file defined that grid is U | V / U |
| 7 | Original preprocessing software/version recorded? | **No**, nowhere in the repository or the dataset as used | V |

### 2.3 Local BraTS 2021 headers (V)

Read from the 7 studies behind `docs/input_domain_reference.json`. Headers only,
plus binary brain footprints.

| Property | Observed |
|---|---|
| Shape | 240 × 240 × 155, all 7 |
| Axis codes (`nib.aff2axcodes`) | L, P, S, all 7 |
| Affine (RAS+) | `diag(-1, -1, 1)`, translation `(0, 239, 0)` |
| `sform_code` / `qform_code` | 1/1 in 5 cases; 1/2 in one; **0/1** in one |
| dtype | `int16` in 6; **`float32`** in one |
| `descrip` | empty |
| Pairwise binary brain-footprint Dice (non-zero T1) | min 0.819, median 0.882, max 0.934 |

**Interpretation.** The footprints overlap the way they would if every case sits
in one template space (A, consistent with V). The affine origin is a corner
convention and not an anatomical atlas origin, so world coordinates in these
headers cannot be matched against an atlas header. The heterogeneous
codes and dtypes show the released files were written by more than one export
path (A). **Equivalence must be tested on voxel arrays, not headers.**

### 2.4 Side finding — BraTS-SSA array orientation (V)

The BraTS-SSA files used as the degradation domain declare axis codes **R, A, S**
with affine `diag(1, 1, 1)`, translation `(0, 239, 0)`, on the same 240×240×155
grid. Footprint overlap against the 7 BraTS 2021 cases (median Dice, 7 × 6 pairs):

| SSA array transformed by | median Dice |
|---|---|
| nothing | 0.712 |
| flip axis 0 (L/R) | 0.711 |
| **flip axis 1 (A/P)** | **0.892** |
| flip axes 0 and 1 | 0.890 |

Axis 1 of the SSA arrays runs anterior where BraTS 2021 runs posterior, and the
headers agree. L/R cannot be decided from footprints because the brain is nearly
symmetric; the header implies axis 0 is reversed too.

Why it matters: `BratsPreprocessingConfig.orientation_uniform_across_dataset =
True` means the segmentation path never reorients (R,
`backend/app/inference/brats/preprocessing.py:121`). Training augmented
sagittal (L/R) flips only, and the notebook explicitly forbids A/P flips (R,
notebook §2/§10.1). So an uploaded SSA study reaches the segmentation network
with anatomy reversed front-to-back, a condition it never saw in training.
`docs/input_domain_check.md` calls SSA "geometrically identical" on the basis of
shape and spacing alone. That statement holds for the grid and not for the
array orientation.

This is outside 20A's mandate and nothing was changed. It is listed in §11 as a
separate decision for the owner. It belongs here for one reason: it is a
measured example of the failure this item must guard against. **A study can
match the training shape and spacing exactly and still be the wrong array.**
The final contract check designed in §8.1 uses this same footprint test.

### 2.5 Training preprocessing in the notebook (R, confirmed by reading)

| Operation | In notebook? |
|---|---|
| DICOM conversion, reorientation, resampling, registration, skull stripping | **No.** Measured as already done |
| Geometry fingerprint (shape/spacing uniform, orientation uniform) | Yes, measured |
| Foreground (`!= 0`) z-score per modality per case | Yes |
| Union-foreground crop, 4-voxel margin | Yes |
| Spatial augmentation | L/R flip, rotation+scale. A/P and S/I flips forbidden |

### 2.6 Current DICOM pipeline (R, read)

Stages: `instance_validation → series_integrity → modality_identification →
volume_assembly → orientation_lps → resample_1mm → common_grid →
sri24_registration → skull_stripping → contract_validation → input_similarity`.
Each modality is reoriented and **independently** resampled to 1 mm with
`scipy.ndimage.affine_transform(order=1)`. `common_grid` requires equal shapes and
affines within 0.05 mm, which separately acquired clinical series will rarely
meet without registration. `inference_eligible()` also requires
`transform_sha256` on SRI24 and `mask_sha256` on skull stripping, plus an
advisory similarity status from `preprocessed_model_inputs`. These guards are
correct and must survive any implementation unchanged in intent.

The DICOM test fixtures (`backend/tests/dicom_factory.py`) are tiny synthetic
uint16 planes. They exercise parsing and geometry. They cannot exercise
registration or skull stripping, and no realistic test volume exists in the
repository.

### 2.7 Fact table

| Category | Item |
|---|---|
| **Verified (V)** | No atlas, transform, mask or registration script is on disk. Local BraTS 2021: 240×240×155, 1 mm, L/P/S, synthetic origin, mixed header codes. Common template footprint (Dice 0.82–0.93). BraTS-SSA arrays are A/P-reversed relative to BraTS 2021. CaPTk source parameters (§4.3). Atlas file history (§4.4). Tool licences and versions (§5, §6) |
| **Repository (R)** | Notebook dataset = Kaggle BraTS 2021 Task 1, 1251 cases. Inference does not resample, reorient or skull-strip. DICOM pipeline resamples per modality before the (absent) registration. Compose worker limit 4 GB; GPU compose 16 GB; DICOM jobs share the inference worker and GPU lease |
| **External (E)** | BraTS 2021 preprocessing description and skull-strip citation. FeTS "identical", rigid, Greedy. CaPTk BraTSPipeline steps, commands, DeepMedic models. SRI24 v2.0 (2012, "fixes L/R problem"), CC BY-SA 3.0 |
| **Assumptions (A)** | The released BraTS 2021 grid is the CaPTk atlas grid (CaPTk resamples with `-rf atlasImage`). The 1251 cases were processed by a CaPTk-equivalent pipeline, not necessarily one version. Headers were rewritten after registration |
| **Unknowns (U)** | CaPTk / Greedy versions for the release. Which atlas revision. Which skull-strip model (4-channel DeepMedic vs modality-agnostic). Whether legacy (2017–2020) cases were reprocessed. Whether skull-strip masks were manually corrected. Why outputs are `int16`, and how they were rounded |

---

## 3. Training preprocessing: what the reconstruction must reproduce

### 3.1 The contract the network actually consumes

The network reads **arrays**, not headers. For a DICOM-derived study to be
equivalent at the input it must provide:

1. Four arrays, channel order `t1, t1ce, t2, flair`, on one voxel grid.
2. Voxel size 1.0 mm in the SRI24 grid used for training, with **array axes
   running L, P, S** as BraTS 2021 stores them (V, §2.3).
3. The same anatomy-to-grid placement as training, i.e. registered to the same
   atlas, so the brain occupies the same region of the 240×240×155 box.
4. Non-brain voxels exactly 0 and brain voxels non-zero, because the z-score and
   the crop both define foreground as `!= 0`.
5. Intensities with no bias correction or normalization applied. CaPTk applies
   the transform to the reoriented **non-N4** input (E, §4.3).

The sliding-window inference does not require 240×240×155 to run. Matching that
grid is about matching the training distribution, not about making the code
execute.

### 3.2 Interpolation budget

| Path | Resamplings per modality before the model |
|---|---|
| BraTS (CaPTk) | **1** — native (reoriented) → atlas, linear, transforms composed (E) |
| Current `clinical-dicom-v1` + naive registration added after `resample_1mm` | **2** — native → 1 mm native, then → atlas |
| Proposed designs (§7) | **1** — native → atlas with composed transforms |

The existing `resample_1mm` output must therefore **not** feed the model in any
implementation. It can stay as a geometry gate and provenance record.

---

## 4. Phase B — SRI24 atlas investigation

### 4.1 The SRI24 atlas (E)

Rohlfing, Zahr, Sullivan, Pfefferbaum, "The SRI24 multichannel atlas of normal
adult human brain structure," *Hum Brain Mapp* 31(5):798–819, 2010,
doi:10.1002/hbm.20906. The atlas was built from 24 normal adults at 3 T and is
distributed on NITRC at 1 mm isotropic in Analyze, NIfTI and NRRD. Contents:
T1, T2, PD; GM/WM/CSF probability maps; ML tissue segmentation; DTI scalars; two
label maps. Atlas release **2.0** dates from March 2012, with a news item titled
"SRI24 atlas v2.0 fixes L/R problem". Licence **CC BY-SA 3.0**. A brain mask is
not listed among the NITRC packages. NITRC states that the dimensions,
orientation and origin are **not** listed on the project page, and these were not
verified here.

### 4.2 Which SRI24 the BraTS pipeline used (E)

`BraTSPipeline.cxx` (CaPTk master) uses `captkDataDir + "/sri24/atlastImage.nii.gz"`
(sic) as Greedy's fixed image and reference grid (`-rf`). It does not use the
NITRC distribution directly. The file carries no modality label in the
repository. Since the output grid is the `-rf` image's grid, and BraTS outputs
are 240×240×155, this file is expected to be 240×240×155 at 1 mm (A, testable).

### 4.3 CaPTk BraTSPipeline, as coded (E)

Source: `src/applications/BraTSPipeline.cxx`, CaPTk master (last changed
2022-05-06; the Greedy commands date from ≤ 2020-10).

| Step | Exact behaviour |
|---|---|
| Reorient | each modality to LPS (`GetImageOrientation(..., "RAI")`, ITK naming) |
| N4 | each reoriented modality, default parameters, no mask. **Used only for registration**; the code comment says final registration is applied to the non-bias-corrected image "to ensure maximum fidelity" |
| T1CE → atlas | `greedy -d 3 -a -m NMI -i <atlas> <T1CE_n4> -o <mat> -ia-image-centers -n 100x50x10 -dof 6` |
| T1/T2/FLAIR → T1CE | `greedy -d 3 -a -m NMI -i <T1CE_n4> <mod_n4> -o <mat> -ia-image-centers -n 100x50x10 -dof 6` |
| Apply | `greedy -d 3 -rf <atlas> -ri LINEAR -rm <mod_rai> <out> -r <T1CE→atlas> <mod→T1CE>`: **one** linear resample, composed rigid transforms |
| Skull strip | DeepMedic model `saved_models/skullStripping/` (`DMO-3path-new-4-CaPTk`, **4 input channels**: T1, T1CE, T2, FLAIR in atlas space) → `brainMask_SRI.nii.gz`, applied to every modality |
| Alternative model shipped | `skullStripping_modalityAgnostic/` (`vanilla-1-o4a`, **1 channel**). BraTS 2021 cites Thakur et al. 2020, whose contribution is modality-agnostic training. **Which of the two produced the released data is U** |
| QC | The program ends with "please perform manual quality-check of generated brain mask" |
| Runtime claimed | "~30 minutes … on an 8-core Intel i7 with 16GB of RAM" (CaPTk docs, whole pipeline) |

FeTS 2021 (E): "all input scans … are rigidly registered to the same anatomical
atlas (i.e., SRI-24) using the Greedy diffeomorphic registration algorithm,
ensuring a common spatial resolution of (1mm3). After completion of the
registration process, brain extraction is done … using a deep learning approach
specifically designed for brain MRI scans with apparent diffuse glioma."

### 4.4 Atlas candidates

CaPTk changed `data/sri24/atlastImage.nii.gz` in commit `d737d620c1`
(2020-05-29, "updated atlas"). Both are git blobs, so their SHA-1s are content
fingerprints:

| Candidate | Source | Version | Coord. system | Spacing | Dims | Licence | Brain mask | Suitability | Limitations | Evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| **C1** CaPTk `atlastImage.nii.gz`, current | github.com/CBICA/CaPTk `data/sri24/` | blob `124c8f7f…`, 9,274,577 B, since 2020-05-29 | ITK/LPS expected (A) | 1 mm (A) | 240×240×155 (A) | SRI24 CC BY-SA 3.0, per CaPTk LICENSE §6 (E); CaPTk's own terms for the packaging not yet read | `src/applications/Preprocessing/data/skullstripping/atlasMask.nii.gz` exists, pairing not verified | **Highest.** The file the published pipeline code names | Release used for BraTS 2021 unknown; modality unlabeled | E |
| **C2** CaPTk `atlastImage.nii.gz`, pre-2020-05-29 | same, commit `cb905e9478` | blob `5da0409a…`, 5,184,303 B | U | U | U | as C1 | `atlasMask.nii.gz` 106,604 B in that commit | **Plausible for legacy (2017–2020) cases** | Superseded; may differ in header or content | E |
| **C3** NITRC SRI24 v2.0 `spgr`/`late`/`erly` T1/PD/T2 | nitrc.org/projects/sri24 | 2.0 (2012) | U | 1 mm (E) | U | CC BY-SA 3.0 (E) | not listed (E) | **Reference only.** Lets C1/C2 be traced to an upstream channel | Not what the pipeline code loads | E |
| **C4** FeTS tool bundled atlas | github.com/FETS-AI/Front-End (release 1.0.3, 2023-10-13) | U | U | U | U | U | U | Possibly identical to C1. **Not checked** | — | E (existence only) |
| ✗ MNI152 / ICBM / other | — | — | — | — | — | — | — | **Excluded.** Not SRI24 and not the training space | — | — |

### 4.5 What would establish atlas equivalence

The grid must be shown to be identical, not merely similar in shape:

1. **Header test.** C1 and C2 dims, spacing and direction must match 240×240×155,
   1 mm, LPS storage.
2. **Template-identity test on arrays.** For the 7 local BraTS 2021 cases (and
   more later), register each case's T1CE to the candidate atlas with the CaPTk
   parameters. The recovered rigid transform must be identity within
   tolerance, i.e. translation ≪ 1 voxel and rotation ≪ 1°. A case that is
   already in the atlas grid should not move. Repeat for C2 if C1 fails.
3. **Footprint test.** The candidate atlas mask must overlap the BraTS brain
   footprints, with and without each axis flip, at the level the BraTS cases
   overlap each other (Dice ≈ 0.82–0.93, §2.3), with the no-flip orientation best.
4. **Laterality.** Header direction plus the DICOM-derived L/R must agree. The
   footprint cannot see L/R, and SRI24 has a documented L/R history (v2.0 note).

Tests 1–3 need only the atlas file (≈ 9 MB) and the 7 local studies. They require
the owner's approval to fetch C1 (and C2), which this investigation did not do.

---

## 5. Phase C — Registration software

### 5.1 Comparison

| | **Greedy** | **ANTs / ANTsPy** | **SimpleITK** | **elastix / itk-elastix** | **FSL FLIRT/FNIRT** |
|---|---|---|---|---|---|
| Licence | Apache-2.0 (E) | Apache-2.0 (E) | Apache-2.0 (E) | Apache-2.0 (E) | **Non-commercial only**; commercial use needs an OUI licence (E) |
| Current version | `picsl-greedy` 1.4.0.3 (PyPI 2026-09-09) | ANTs v2.6.5 (2026-01-14), `antspyx` 0.6.3 (2026-02-24) | 2.5.7 (2026-10-30) | 5.3.1 (2026-03-20), `itk-elastix` 0.25.4 | not checked |
| Rigid / affine / nonlinear | yes / yes / diffeomorphic (E) | yes / yes / SyN | yes / yes / B-spline, demons | yes / yes / B-spline | yes / yes / FNIRT |
| Multimodal metric | NMI, NCC, SSD (E) | Mattes MI, CC | Mattes MI | (A)MI, NMI | correlation ratio, NMI |
| Transform composition | yes, `-r t1 t2` applied in one resample (E, used by CaPTk) | yes, transform list | yes, `CompositeTransform` | yes, chained parameter files | via `convert_xfm` |
| Same as BraTS pipeline | **Yes.** The organizer code calls it with known flags | No | No | No | No |
| Python integration | wheel (`picsl_greedy`) or CLI | native | native | native | CLI only |
| Container | static binary or wheel (max wheel ≈ 35 MB) | wheel ≈ 22 MB | wheel ≈ 53 MB | wheel ≈ 22 MB | multi-GB install |
| CPU/GPU | CPU, multithreaded | CPU | CPU | CPU (OpenCL partial) | CPU |
| Reproducibility | deterministic for fixed inputs and threads (A, to verify) | deterministic with fixed seed and single thread (A) | seedable | seedable | deterministic (A) |

ANTs, SimpleITK and elastix are all credible engines. Greedy is preferred **only**
because it is the organizer's tool with the organizer's flags. That removes one
whole class of non-equivalence (optimizer, metric implementation, pyramid,
initialisation). FSL is excluded by its licence for anything that may become
commercial, and it has no compensating advantage here.

### 5.2 Strategy answers

1. **One reference modality or several?** One: **T1CE**, as in CaPTk. Using
   T1CE also matches what the annotators saw. Multi-channel registration would
   depart from the training pipeline.
2. **How the other three are aligned.** Each is registered rigidly to native
   T1CE (6 DOF, NMI, N4 copies). Within one study the four series normally share
   a frame of reference, so the header-implied alignment is the
   initialisation and the registration corrects motion between series.
3. **Applying the same transform.** Compose `mod→T1CE` with `T1CE→atlas` and
   resample once onto the atlas grid. Never resample a resampled image.
4. **Verifying transform direction.** Greedy's `-r` order and the
   fixed/moving convention are where errors occur. Gates: (a) a synthetic
   phantom with a known asymmetric offset is registered and the recovered
   transform must invert it; (b) `det(R) = +1` exactly, so a reflection is
   refused; (c) a forward–inverse round trip of the T1CE centroid returns within
   0.1 mm; (d) BraTS identity test (§4.5) returns identity.
5. **Evaluating quality.** See §8.2. Final NMI, atlas-mask overlap, inter-modality
   NMI inside the brain mask, and rigid-parameter plausibility, all calibrated.
6. **Detecting silent failure.** Optimizer termination is not evidence. A
   registration is refused if any calibrated QC metric falls outside its
   reference range, if rotation exceeds a calibrated bound, if the transform
   contains a reflection, or if the warped brain footprint fails the
   orientation-aware footprint test (§8.1).
7. **Nonlinear registration?** **No.** The training data were rigidly registered.
   A deformable warp would reshape tumour and oedema, push mass effect toward
   atlas anatomy, and create a distribution the network never saw. Nonlinear
   registration is neither needed nor justified for this contract.
8. **Compatibility with the original data.** Greedy with CaPTk's flags is
   compatible *by construction* with the published code. Compatibility with the
   released arrays still has to be shown empirically (§4.5, §8.4).

---

## 6. Phase D — Skull stripping

### 6.1 Comparison

| | **CaPTk DeepMedic (4-ch)** | **CaPTk modality-agnostic** / BrainMaGe | **HD-BET** | **SynthStrip** | ROBEX | FSL BET |
|---|---|---|---|---|---|---|
| Relation to training data | **Exact model in BraTSPipeline code** (E) | Matches the method BraTS 2021 cites (E) | none | none | none | none |
| Inputs | T1, T1CE, T2, FLAIR in SRI24 space | 1 channel, any of the four | single 3D volume; trained on T1, T1c, T2, FLAIR (E) | any contrast (E) | T1 only (from the ROBEX paper; not fetched here) | T1-oriented, contrast-sensitive |
| Geometry requirement | SRI24, 1 mm | SRI24 (A) | "must match the orientation of standard MNI152"; `fslreorient2std` upfront (E) | none stated (E) | none | none |
| Licence | CBICA Software License (not yet read) + DeepMedic BSD-3 (A) | BrainMaGe repo: no SPDX licence detected (E) | code Apache-2.0, weights CC BY 4.0 (E) | weights MIT or CC BY 4.0 (E); FreeSurfer licence for the wrapper | not checked | **non-commercial** (E) |
| Version | CaPTk 1.9.0 model `VERSION.yaml` 1.9.0 (E) | BrainMaGe 1.0.4 (2021-05-03) | `hd-bet` 2.0.1 (PyPI 2024-12-16) | weights `synthstrip.1.pt` "version 1" (E) | — | — |
| Runtime stack | DeepMedic on TensorFlow 1.x (A), old and hard to containerise | PyTorch | PyTorch | PyTorch | C++ binary | C binary |
| CPU | yes, slow (A) | yes | yes (`-device cpu`); TTA on by default; `--disable_tta` ≈ 8× faster (E) | yes, < 1 min near 1 mm (E) | yes | yes |
| Glioma-specific evidence | trained with glioma (E, Thakur 2020) | trained with glioma (E) | multi-centre, includes tumour cases (E, Isensee 2019) | general, synthetic training (E) | normal-oriented | normal-oriented |

ROBEX and BET are not viable. ROBEX is T1-only and normal-brain-oriented. BET
is licence-restricted and known to be contrast-sensitive. Both are excluded on
these grounds and were not evaluated further.

### 6.2 Order relative to registration

BraTS stripped **after** registration, in atlas space (E). Doing the same here
has three advantages. It reproduces the training order. It lets one mask be
produced on the common grid and applied to all four modalities by
multiplication, with no further interpolation. And it lets the atlas mask act as
a sanity prior. A brain mask in native space can still be useful **to improve
registration** (the 2022 study at arXiv 2212.07497 uses HD-BET that way), but
that would be an auxiliary step. It must not become the final mask unless it is
validated as equivalent.

### 6.3 One mask, applied to all four

Yes, as in CaPTk. Independent per-modality masks would give four different
foregrounds. The union crop and the per-modality z-score would then see
different brains, which never happened in training. The mask is produced once
in atlas space, from a declared input (T1CE for single-input tools, all four
for the CaPTk model) and applied to every channel.

### 6.4 Risks

| Risk | Mechanism | Consequence for this model |
|---|---|---|
| Missing brain tissue | under-segmentation at vertex, temporal poles, posterior fossa | Tumour at the edge is zeroed: false negative, wrong volumes |
| Retained skull/dura/fat | over-segmentation | Foreground z-score statistics shift; bright T1 fat can mimic enhancement |
| Tumour-adjacent tissue removed | extra-axial or cortical tumours, dural enhancement | Enhancing rim truncated, ET under-called |
| Large tumours | shape prior breaks under mass effect, midline shift | mask holes or truncation |
| Postoperative anatomy | resection cavity, craniotomy defect, air, blood products | mask leaks through the bone defect, or cavity excluded |
| Poor contrast | low-field, older sequences, the SSA-like domain | general failure; the input-similarity check is the only other signal |
| Motion / artifacts | ghosting, susceptibility near sinuses | leakage, frontal or temporal under-segmentation |

None of the candidates has evidence of clinical validation for this project's
use, and none is claimed.

---

## 7. Phase E — Candidate pipeline designs

Both designs keep the existing DICOM stages 1–4 unchanged: instance validation,
series integrity, header-based modality identification with reader
confirmation, and volume assembly. Both keep the four-modality contract and
channel order exactly. Both keep every existing refusal.

### Design A — "BraTS reconstruction" (recommended)

| # | Step | Space | Detail |
|---|---|---|---|
| 1 | DICOM input | — | classic MR, four required series, unchanged |
| 2 | Modality identification | — | headers + reader confirmation, unchanged |
| 3 | Series assembly | native | unchanged; keep slice-geometry refusals |
| 4 | Reference modality | — | **T1CE**. Missing or unusable T1CE → refuse |
| 5 | Reorientation | native | to LPS by axis permutation/flip only (no interpolation); existing `orientation_lps` |
| 6 | N4 copies | native | N4 on each reoriented modality, **for registration only**; never output |
| 7 | Inter-modality registration | native | T1, T2, FLAIR → T1CE: Greedy `-a -dof 6 -m NMI -ia-image-centers -n 100x50x10` |
| 8 | Atlas registration | native → atlas | T1CE → SRI24 (verified C1/C2): same flags |
| 9 | Resampling | → atlas | **once per modality**: `-rf atlas -ri LINEAR -r T1CE→atlas mod→T1CE` on the non-N4 reoriented image |
| 10 | Skull stripping | atlas | one mask from the chosen tool (§11); multiply into all four (no interpolation) |
| 11 | LPS handling | atlas | output arrays must run L, P, S like BraTS 2021; verified by array test, not header |
| 12 | Intensity processing | — | none; no N4, no normalization, no clipping. z-score stays in the inference preprocessor. Output dtype per §11 item 6 |
| 13 | Contract validation | atlas | §8.1 gates: grid, footprint/orientation, mask, finiteness, four channels |
| 14 | Input similarity | atlas | existing check on `preprocessed_model_inputs`; `below_reference` stays advisory |
| 15 | Provenance | — | §9; new run, never overwrite |
| 16 | Refusal conditions | — | existing codes: `registration_failure`, `registration_quality_failure`, `failed_coregistration`, `skull_stripping_failure`, `incompatible_reference_space_geometry`, `invalid_orientation`, `invalid_dimensions`, `non_finite_pixel_values`, `preprocessing_timeout`, `preprocessing_resource_failure`, `missing_preprocessing_dependency` (tool or atlas checksum mismatch) |

**Interpolations per modality:** 1 (step 9). Registration's internal resampling
is never output. The existing `resample_1mm` result would remain a QC and
provenance artifact only.

**Anisotropic FLAIR (e.g. 5 mm 2D):** linear upsampling to 1 mm is what CaPTk
does too, and BraTS includes many 2D clinical FLAIRs. It is therefore
compatible in kind. It is not equivalent in quality, and a slice-thickness ceiling must be
calibrated (§8.4), not invented.

### Design B — "Equivalent-engine" (fallback)

Identical order and spaces to A. The registration engine is ANTsPy (rigid,
Mattes MI, multi-resolution, centre-of-mass initialisation) instead of Greedy,
and skull stripping uses HD-BET or SynthStrip.

**Use only if** Greedy cannot be pinned or containerised. It adds a second
source of non-equivalence (engine and metric), so it requires the full §8.4
equivalence measurement to be repeated, and its provenance must say it is not
the organizer's engine.

### Rejected

- **Native-space skull strip as the final mask, registration afterwards.**
  Reverses the training order and needs the mask to be interpolated.
- **Nonlinear atlas registration.** See §5.2(7).
- **Registration to MNI152 / ICBM.** Not SRI24 and not the training space.
- **Bolting registration after the current `resample_1mm`.** Two interpolations.

---

## 8. Phase F — Validation and benchmarking plan

Three tiers, never conflated:

- **Technical verification** shows the code does what it says.
- **Research-data evaluation** shows the outputs match the training domain, and how
  segmentation behaves on them.
- **Clinical validation** is out of scope for this repository and is not claimed.

### 9.1 Geometry tests (technical verification)

| Test | Pass condition |
|---|---|
| Orientation | array axes L, P, S **and** footprint test favours no-flip on axis 1 (the §2.4 method) |
| Affine consistency | four outputs share one affine bit-for-bit (same `-rf`) |
| Spacing | 1.0 mm ± 1e-3 on all axes |
| Common grid | identical shape and affine across channels |
| Transform direction | synthetic phantom with known asymmetric shift and rotation recovered and inverted; `det(R) = +1`; centroid round trip < 0.1 mm |
| Physical correspondence | a DICOM-header landmark (e.g. T1CE volume centre) maps to the atlas position predicted by the stored composed transform |
| Dimensions | equal to the verified atlas dims (expected 240×240×155) |
| Determinism | same input twice gives an identical transform and output checksums (or a documented tolerance if threading makes this impossible) |

### 9.2 Registration quality

- **Objective:** final NMI of T1CE vs atlas, and of each modality vs T1CE inside
  the brain mask. Overlap of the skull-stripped mask with the registered atlas
  mask. Rigid-parameter magnitudes. For a rigid pipeline, Jacobian determinants
  are 1 by construction, so the check is `det(R) = +1` and orthonormality.
- **Landmarks:** where available (AC/PC, ventricles) on a small annotated subset;
  none exist in the repository.
- **Visual:** a fixed overlay sheet per run (atlas contour over T1CE; FLAIR over
  T1CE, three planes) stored as a QC artifact for reader review.
- **Thresholds:** **none are set here.** They are calibrated as reference ranges
  from the §8.4 cohort, reported the way `docs/input_domain_check.md` reports
  the similarity statistic (range, sample size, no probability). They are
  reviewed again whenever the cohort grows.

### 9.3 Skull-stripping quality

| Check | Method |
|---|---|
| Brain coverage | mask volume within calibrated range; overlap with registered atlas mask |
| Leakage | fraction of mask within N mm of the atlas mask boundary showing high T1 signal (fat/marrow pattern) |
| Missing regions | per-lobe overlap against atlas parcellation (SRI24 label maps) |
| Tumour-adjacent preservation | fraction of high-T1CE / high-FLAIR voxels touching the mask boundary; flagged for reader review rather than auto-passed |
| Consistency across modalities | single mask by design; additionally, inter-tool disagreement (e.g. HD-BET vs SynthStrip Dice) as a QC signal |
| Topology | one connected component, no internal holes above a calibrated size |

**Limitation:** no ground-truth brain masks exist in the repository. The only
masks available are BraTS's own outputs (implicit as `!= 0`). They are a
reference for "BraTS-like", not ground truth.

### 9.4 End-to-end validation (research-data evaluation)

**Step 1 — equivalence to the training data (the key experiment).** It needs
studies that exist **both** raw and as released BraTS volumes. Run the pipeline
on the raw study and compare with the released one: voxelwise correlation per
modality, mask Dice, rigid-transform difference, and segmentation Dice
between the model's outputs on the two. Candidate sources must be checked for
licence and overlap before use. **BraTS-Africa's unprocessed images are excluded:
that cohort is this project's gated hold-out, and using it for pipeline
development would contaminate it.** A non-held-out public collection that
publishes raw + BraTS-processed pairs has to be identified (U).

**Step 2 — representative cohort** for threshold calibration and failure
characterisation. It needs normal anatomy, large tumours, extensive oedema,
postoperative cases, anisotropic 2D FLAIR, motion artifacts, incomplete studies
(must be refused), and at least three scanner vendors. Size is set by the
calibration need, not by convenience. A single synthetic four-series study is
not validation.

**Step 3 — segmentation behaviour** on Step 2 studies with reference labels,
reported separately from the published evaluation, as §7.14 already says.

---

## 9. Phase G — Resource and deployment assessment

**All numbers below are unmeasured estimates unless marked E.**

| Item | Design A (Greedy + HD-BET/SynthStrip) | Design A with CaPTk DeepMedic | Design B (ANTsPy + HD-BET) |
|---|---|---|---|
| CPU | 4–8 cores | 8 cores | 4–8 cores |
| RAM | 2–4 GB registration; HD-BET on CPU likely 4–8 GB | CaPTk docs: 16 GB machine (E) | similar to A |
| GPU | optional (HD-BET) | optional | optional |
| Runtime / registration pair, 1 mm | ~0.5–3 min | same | ~1–5 min |
| Runtime / study | ~5–15 min CPU | CaPTk docs: ~30 min on 8-core i7 (E) | ~5–20 min |
| Disk / study (temp) | ~0.5–1 GB (N4 copies, transforms, intermediates) | ~1 GB | same |
| Dependency size | Greedy wheel ≈ 35 MB (E); PyTorch CPU ~0.7–1 GB; weights tens of MB (SynthStrip 29 MB, E) | TensorFlow 1.x + CaPTk: multi-GB | antspyx ≈ 22 MB (E) + PyTorch |
| Image size increase | ~1–1.5 GB | ~3+ GB | ~1–1.5 GB |
| Startup | model load seconds | tens of seconds | seconds |

**Worker placement.** The 4 GB Compose limit is very likely insufficient for CPU
skull stripping with test-time augmentation alongside the inference process.
`DICOM_PREPROCESS` is CPU-bound, yet today it holds the single GPU lease. A
30-minute CPU job holding that lease blocks all inference for its duration.
**Recommendation: a dedicated preprocessing worker role** (same Redis stream,
separate consumer group or job-type filter, no GPU lease, 8 GB, 4–8 CPUs,
`preprocessing_timeout` calibrated from measured p99 runtime with headroom).
Do not implement this until the runtime is measured. No architectural change was
made here.

---

## 10. Phase H — Provenance requirements

Each run is a new immutable `dicom_preprocessing_runs` row. Bump
`PROVENANCE_SCHEMA_VERSION` and the profile to a new id (e.g.
`clinical-dicom-v2`) so v1 records are never reinterpreted.

| Group | Fields |
|---|---|
| Atlas | name `SRI24`, source (CaPTk repo URL + commit), file name, SHA-256 (plus git blob SHA-1), dims, spacing, direction, origin, licence |
| Registration software | engine (`greedy`), exact version/build, wheel or binary SHA-256, thread count |
| Registration parameters | mode (`-a`), DOF 6, metric NMI, init `-ia-image-centers`, iterations `100x50x10`, N4 parameters (spline order, iterations, levels, filter noise, FWHM, Otsu bins), N4 used-for-registration-only flag |
| Transforms | per modality: file, SHA-256, direction stated in words ("maps atlas points to moving native points" or per Greedy convention, verified by §8.1), composition order, rotation/translation magnitudes, `det(R)` |
| Reference modality | `t1ce`, series UID |
| Source modalities | per channel: series UID, native spacing/shape, slice thickness |
| Resampling | grid source (`-rf` atlas), interpolation `LINEAR`, count = 1, background value 0 |
| Skull stripping | tool, version, model/checkpoint file name + SHA-256, input channels, device, TTA on/off, parameters, mask SHA-256, mask volume |
| Intensity | "none applied in preprocessing"; output dtype and rounding rule |
| Final geometry | shape, spacing, affine, array axis codes, footprint-test scores |
| QC | every §8 metric, its calibrated range and range version, pass/fail |
| Input similarity | existing record, `source = preprocessed_model_inputs` |
| Configuration hash | SHA-256 over the canonical JSON of all of the above parameters |
| Outputs | SHA-256 of each of the four model-input arrays and of the mask |
| Environment | container image digest, platform, CPU model |

The §7.14 disclaimer is filled from this record and must name the atlas
revision, both tools with versions, and the statement that equivalence to the
released BraTS volumes was or was not measured.

---

## 11. Phase I — Recommendation and decision gates

### Recommended atlas
**Confirmed in 20B (§15.2–15.3).** SHA-256
`423fcd9a077586d2a31d2834dd1d4aedd40ae1bda10ffbfeb8c059705a550e10`. The
alternative blob `5da0409a…` is excluded.

**CaPTk `data/sri24/atlastImage.nii.gz`, git blob `124c8f7f…` (9,274,577 B,
commit `d737d620c1` onward), CC BY-SA 3.0 (SRI24) under CaPTk's licence file.**
Reason: it is the file the organizer pipeline code loads. **Conditional** on
passing §4.5. If it fails, test blob `5da0409a…`. If both fail, the grid is not
recoverable from public code and the item stays blocked.

### Recommended registration tool
**Greedy, `picsl-greedy` pinned (currently 1.4.0.3), Apache-2.0.** Rigid 6-DOF,
NMI, `-ia-image-centers`, `-n 100x50x10`, N4 copies for registration only,
transforms composed, one LINEAR resample onto the atlas. Reason: it is the
organizer's engine with the organizer's flags. **Parameters still requiring
calibration:** QC ranges only. The registration flags are recovered, not tuned.
Unknown: the Greedy build used for BraTS 2021 (§11 list item 2).

### Recommended skull-stripping tool
**Not finally selected.** This is the weakest link. In order of preference:
1. **CaPTk DeepMedic `skullStripping` (4-channel, CaPTk 1.9.0)**, if its licence
   allows this use and it can be run reproducibly. It is closest to the training
   data, though not proven to be the model used for the release.
2. **HD-BET 2.0.1** (Apache-2.0 code, CC BY 4.0 weights) on atlas-space T1CE,
   reoriented to MNI152 storage order by permutation only, mask mapped back
   exactly, applied to all four. It is trained on all four contrasts and
   includes tumour cases.
3. **SynthStrip v1** as an independent second opinion for the inter-tool
   disagreement QC, not as the primary tool.

The deciding experiment is §8.4 Step 1: whichever mask best reproduces the
released BraTS masks is selected.

### Recommended processing order
Design A (§7): header modality identification → assembly → LPS reorientation
(no interpolation) → N4 copies → rigid T1/T2/FLAIR→T1CE → rigid T1CE→SRI24 →
one composed linear resample per modality → skull strip in atlas space → one
mask applied to all four → contract gates → input similarity → provenance.

### Main risks
1. **Silent non-equivalence.** Outputs look right (240×240×155, 1 mm, L/P/S) but
   differ from training in atlas revision, mask behaviour or array orientation.
   §2.4 shows this already happens in the project's own data.
2. **Skull-strip mismatch** with an unknown organizer model, worst in large or
   postoperative tumours, where it matters most.
3. **No ground truth** for registration or masks. Equivalence must be measured
   against released BraTS volumes from raw sources that are not yet identified.
4. **Licensing.** CaPTk's packaging (CBICA licence) is unread; BrainMaGe declares
   no SPDX licence; SRI24's CC BY-SA ShareAlike may bind redistribution of derived
   atlas files; FSL is non-commercial.
5. **Resource contention.** A CPU job holding the GPU lease for many minutes.
6. **Domain gap remains.** Even a perfect reconstruction leaves the clinical-
   acquisition gap that §7.14 already discloses.

### Missing evidence (must be established before implementation)
1. Atlas identity: §4.5 tests on C1 (then C2). **Needs approval to fetch ~9 MB.**
2. CaPTk and Greedy versions used for the BraTS 2021 release, and whether legacy
   2017–2020 cases were reprocessed (ask the organizers or find a data-paper
   statement; U).
3. Which skull-strip model produced the released masks, and whether masks were
   manually corrected (U).
4. Licence terms: CBICA Software License for the DeepMedic weights and atlas
   packaging; BrainMaGe; CC BY-SA obligations for any stored atlas copy.
5. A non-held-out public source of raw + BraTS-processed study pairs for §8.4
   Step 1.
6. Output dtype and rounding: why most released files are `int16`, and one
   `float32`.
7. Owner decision on the §2.4 BraTS-SSA orientation finding. It affects how the
   existing degradation-domain evidence and `docs/input_domain_check.md` read,
   and it is independent of this item.

### Implementation readiness
**BLOCKED BY MISSING TRAINING-PROCESSING EVIDENCE.**

Suitable tools exist, and the organizer code is now known. But the atlas file
behind the training grid is unconfirmed, the skull-strip model is unconfirmed,
and nothing has yet measured equivalence on arrays. Items 1 and 4 are cheap. Items 3
and 5 may not be resolvable, in which case the honest end state is **READY WITH
EXPLICIT LIMITATIONS**: an implementation whose provenance says the mask method
is a substitute and states its measured agreement with BraTS masks.

### Next milestone — 20B "reference-space verification spike"
No application code. With owner approval:
1. Fetch CaPTk atlas blobs `124c8f7f…` and `5da0409a…` (and `atlasMask.nii.gz`)
   to a location **outside** the repository; record SHA-256.
2. Install pinned `picsl-greedy` in an isolated environment.
3. Run §4.5 tests 1–4 against the 7 local BraTS 2021 studies.
4. Read the CBICA licence and BrainMaGe terms.
5. Write the result into this document. If identity holds, proceed to the §8.4
   Step 1 source search; otherwise item 20 stays blocked with the measured reason.

---

## 12. Licensing and dependency concerns (summary)

| Component | Licence | Concern |
|---|---|---|
| SRI24 (NITRC, CaPTk copy) | CC BY-SA 3.0 | attribution; ShareAlike on redistributed derivatives; keep out of git |
| CaPTk packaging, DeepMedic weights | SBIA/CBICA Software License v1.1 (read in 20B, §15.5) | royalty-free use, redistribution and derivatives; "research purposes only" design; clinical applications "neither recommended nor advised"; licence text must travel with copies |
| BrainMaGe | BSD-3-Clause (LICENSE file read in 20B; GitHub's detector shows NOASSERTION) | none significant |
| Greedy, ANTs, SimpleITK, elastix | Apache-2.0 | none significant |
| HD-BET | Apache-2.0 code, CC BY 4.0 weights | attribution; weights fetched at first run by default, so must be pre-staged and checksummed |
| SynthStrip | MIT or CC BY 4.0 weights; FreeSurfer wrapper | wrapper licence to check |
| FSL (BET, FLIRT) | non-commercial | excluded |

---

## 13. Unresolved questions

1. Was the BraTS 2021 release produced by one CaPTk version, or are legacy cases
   inherited from earlier pipelines?
2. Which DeepMedic or BrainMaGe model produced the released masks, and were masks
   hand-corrected?
3. Is the CaPTk atlas derived from NITRC SRI24 v2.0 `spgr` T1, from another
   channel, or from an earlier pre-2012 release with the documented L/R issue?
4. Which public collection offers raw + BraTS-processed pairs outside this
   project's hold-out?
5. What runtime and memory does Design A actually need on the deployment CPU?
6. Should preprocessing move to a dedicated worker (recommended, after measurement)?

---

## 14. References

- [Baid 2021] U. Baid et al., "The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification," arXiv:2107.02314v2. https://arxiv.org/abs/2107.02314 — preprocessing paragraph (Sec. 2) read in full.
- [Pati 2021] S. Pati et al., "The Federated Tumor Segmentation (FeTS) Challenge," arXiv:2105.05874v2, Sec. 2.1.2. https://arxiv.org/abs/2105.05874
- [Thakur 2020] S. Thakur et al., "Brain extraction on MRI scans in presence of diffuse glioma: Multi-institutional performance evaluation of deep learning methods and robust modality-agnostic training," *NeuroImage* 220:117081, 2020. (cited by Baid 2021; not read directly)
- [Rohlfing 2010] T. Rohlfing et al., "The SRI24 multichannel atlas of normal adult human brain structure," *Hum Brain Mapp* 31(5):798–819, 2010. doi:10.1002/hbm.20906
- SRI24 on NITRC: https://www.nitrc.org/projects/sri24
- CaPTk BraTS pipeline docs: https://cbica.github.io/CaPTk/preprocessing_brats.html ; registration docs: https://cbica.github.io/CaPTk/preprocessing_reg.html
- CaPTk source: https://github.com/CBICA/CaPTk — `src/applications/BraTSPipeline.cxx`, `data/sri24/`, `data/deepMedic/saved_models/`, `LICENSE`; commits `d737d620c1`, `cb905e9478`, `0d29a75eb2`
- Greedy: https://github.com/pyushkevich/greedy ; PyPI `picsl-greedy`
- ANTs: https://github.com/ANTsX/ANTs ; ANTsPy: https://github.com/ANTsX/ANTsPy
- elastix: https://github.com/SuperElastix/elastix
- SimpleITK: PyPI `SimpleITK`
- HD-BET: https://github.com/MIC-DKFZ/HD-BET ; F. Isensee et al., *Hum Brain Mapp* 40(17):4952–4964, 2019, doi:10.1002/hbm.24750
- SynthStrip: https://surfer.nmr.mgh.harvard.edu/docs/synthstrip ; A. Hoopes et al., *NeuroImage* 260:119474, 2022, arXiv:2203.09974
- FSL licence: https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html
- BrainMaGe: https://github.com/CBICA/BrainMaGe
- FeTS tool: https://github.com/FETS-AI/Front-End
- arXiv:2212.07497, "Towards fully automated deep-learning-based brain tumor segmentation: is brain extraction still necessary?" (search-result summary only; not read in full)

**Not verified in this session and flagged where used:** ROBEX's T1-only scope,
the SRI24 array dimensions and origin, the CaPTk atlas header, the CBICA licence
text, and all runtime and memory figures in §9.

---

## 15. Addendum — Item 20B reference-space verification (2026-11-16)

Run with owner approval. All artifacts are **outside the repository** in
`~/ojt5_item20b/`. Downloads are in `downloads/`, scripts in `scripts/`, JSON
results and a `SHA256SUMS` manifest in `results/`. No atlas file, weight or tool
entered the repository, and no application code changed. Tools: `picsl-greedy`
1.4.0.3, nibabel 5.5.0 and numpy 2.5.5 in an isolated Python 3.14 venv, on
macOS (Apple silicon), CPU.

### 15.1 Downloads (verified)

| File | Git blob (re-hashed locally, matches) | Bytes | SHA-256 |
|---|---|---|---|
| current `data/sri24/atlastImage.nii.gz` | `124c8f7f…` | 9,274,577 | `423fcd9a077586d2a31d2834dd1d4aedd40ae1bda10ffbfeb8c059705a550e10` |
| current `data/sri24/LICENSE` | `62feb42c…` | 22,148 | `35b6ea8b…` |
| pre-2020 `atlastImage.nii.gz` (commit `cb905e9478`) | `5da0409a…` | 5,184,303 | `61e3d00f1b665d288e6e79294bc32888100ad32e4caff60d7ac42e88d2ad2b14` |
| pre-2020 `atlasMask.nii.gz` | `bdd5c275…` | 106,604 | `b3601907…` |

### 15.2 Test 1 — headers (V)

| | current CaPTk atlas | pre-2020 CaPTk file | BraTS 2021 (§2.3) |
|---|---|---|---|
| Shape | **240×240×155** | 240×193×180 | 240×240×155 |
| Spacing | 1 mm | 1 mm | 1 mm |
| Axis codes | **L, P, S** | P, S, R (oblique, ~7°) | L, P, S |
| Affine | **`diag(-1,-1,1)`, translation `(0, 239, 0)`** | oblique, translation `(-88.6, 119.4, -88.9)` | identical to current atlas |
| sform / qform codes | **1 / 2** | 0 / 1 | 1/1, **1/2**, 0/1 |
| dtype | **int16** | float32 | int16 (6 of 7) |
| Content | whole head, 77% non-zero, max 3795 | 0–255, 52% non-zero, with a binary mask: a skull-stripping atlas, not a registration target | skull-stripped |

**Result.** The BraTS 2021 grid, its unusual synthetic origin and its header
codes are **inherited verbatim from the current CaPTk atlas**. The pre-2020
file cannot produce a 240×240×155 output and is **excluded** as the training
grid. This also explains the odd `(0, 239, 0)` origin noted in §2.3.

### 15.3 Test 2 — anatomy-on-grid (V)

**2a. Greedy, CaPTk flags, BraTS T1ce → atlas, per case: INVALID instrument.**
The positive control (a known 7.2° / 27 mm rigid applied to one case) was
**not** recovered (residual 4.3° / 16.8 mm). The per-case "recovered"
transforms were erratic (0.4°–14°, up to 93 mm). Registering a skull-stripped
volume to a whole-head atlas is a mismatched pairing the CaPTk flags were not
designed for. These numbers are **not** evidence against identity and are not
used.

**2b. Optimizer-free integer shift search, per case (T1 vs atlas, ±6 voxels).**
The positive control worked: the peak moved by exactly the applied roll.
Per-case peaks were scattered from (0, −1, −1) to the search boundary, with weak
correlation (0.14–0.49). A single tumour-bearing brain has no unique rigid fit to
an atlas built from 24 normal heads, so a per-case peak is not expected at zero.
This variant is inconclusive on its own.

**2c. Mean-template shift search (decisive).** The voxelwise mean of the 7
foreground-z-scored BraTS T1 volumes was searched against the atlas over ±10
voxels (9,261 shifts):

| | Peak shift (voxels) | r at peak | r at zero |
|---|---|---|---|
| Mean of 7 cases | **(−1, +1, −1)** | 0.500 | 0.494 |
| Positive control (mean rolled by (4, −3, 5)) | (−5, +4, −6) = own peak − roll ✔ | 0.500 | 0.241 |

The correlation profiles through zero are smooth and unimodal. **The averaged
BraTS anatomy sits on the atlas grid to within one voxel per axis.** With n = 7,
the residual (−1, +1, −1) cannot be distinguished from zero. Sub-voxel identity
is not claimed.

The footprint-vs-head-mask variant was **invalid**: the head mask is constant
over the brain, so the correlation is undefined. It was discarded.

### 15.4 Test 3/4 — orientation and laterality (V)

At zero shift, flipping the case array along A/P or S/I collapses the
correlation with the atlas (e.g. 0.47 → 0.07 and 0.05). A L/R flip does not
(0.47 → 0.48). **A/P and S/I storage order are confirmed against the atlas; L/R
is not decidable from intensity**, because the brain is nearly symmetric.
Laterality rests on the atlas header and on DICOM direction cosines. Whether
CaPTk's atlas includes the SRI24 v2.0 L/R fix remains **U**.

### 15.5 Registration engine behaviour (V) — implementation-relevant

Matched-content control: the atlas against a rigidly moved copy of itself,
CaPTk flags, 4 threads.

| Known offset | CaPTk flags as coded | `-moments 1` or `2` init, then CaPTk flags |
|---|---|---|
| ~19 mm max displacement (3–4°, ~5 mm) | **recovered, residual 0.05 mm**, 3.5 s | 0.05–0.07 mm, ~4.5 s |
| ~71 mm (10–12°, ~27 mm; 31% of head left in FOV) | **diverged by ~420 mm in 1.9 s, no error raised** | **recovered, 0.13 mm**, ~3.5 s |
| ~136 mm (15–25°, ~45 mm) | diverged (~300 mm), no error | **process killed by SIGBUS** (exit 138) inside native Greedy code |

Findings:

1. **Transform direction confirmed:** Greedy's output `T` maps fixed (atlas)
   physical points to moving physical points; `K @ T ≈ I` to 0.05 mm.
2. **The CaPTk flags fail silently** beyond moderate misalignment. An
   implementation needs moment-of-inertia initialisation, or a multi-start
   initialisation, plus the §8.2 quality gates. Optimizer completion alone
   says nothing about success.
3. **Greedy can crash the host process.** It must run in a **subprocess** with
   a timeout, never in-process in the worker.
4. **Not bit-deterministic**, even with `-threads 1`: three identical runs gave
   three different matrices, differing by up to 0.006 (1 thread) and 0.010
   (4 threads) in matrix entries. Provenance must compare transforms with a
   tolerance and record the thread count. Transform checksum equality cannot
   be a reproducibility criterion.
5. **Measured runtime:** one rigid 6-DOF registration at 1 mm takes 2–5 s on 4
   threads on this machine. That is far below the §9 estimate. Skull stripping
   and N4 were not measured.

Licences read in 20B:
- SRI24 is CC BY-SA 3.0, and citation of Rohlfing et al. 2010 is required.
- BrainMaGe is BSD-3-Clause.
- The SBIA/CBICA Software License v1.1 (CaPTk; "software, and data") is
  royalty-free and allows redistribution with its terms attached. It says the
  software is designed for research purposes only, and that "clinical
  applications are neither recommended nor advised".
- No licence blocks a research prototype. A stored atlas copy must carry the
  CC BY-SA notice and must not be committed to git.

### 15.6 Status after 20B

| §11 missing-evidence item | Status |
|---|---|
| 1 Atlas identity | **Resolved.** Current CaPTk blob `124c8f7f…`; pre-2020 excluded |
| 2 CaPTk/Greedy versions used for the release | Open. Grid identity makes this lower-risk for registration; the engine's behaviour is now characterised |
| 3 Skull-strip model behind released masks | **Open, and now the blocker** |
| 4 Licences | **Resolved** for atlas, CaPTk/DeepMedic, BrainMaGe |
| 5 Raw + processed public pairs | Open. Needed for item 3 and for end-to-end equivalence |
| 6 Output dtype/rounding | Partly explained: the atlas is int16, and Greedy `-rf` writes the reference image's pixel type (A). The one float32 case remains unexplained |
| 7 BraTS-SSA orientation decision | Open, owner |

**Readiness: still BLOCKED BY MISSING TRAINING-PROCESSING EVIDENCE**, now
narrowed to skull stripping. The registration half (atlas, engine, flags,
direction, initialisation and isolation requirements) is ready to be
specified, with the explicit limitations of n = 7, ±1-voxel resolution and
L/R unverified by image content.

**Next milestone — 20C.** First, identify a public, non-held-out collection
with raw and BraTS-processed versions of the same studies. Then compare
candidate brain masks (CaPTk DeepMedic 4-channel, BrainMaGe modality-agnostic,
HD-BET, SynthStrip) produced from the raw studies against the released masks.
This milestone does not touch the application.

---

## 16. Addendum — Item 20C step 1: raw + processed pairs (2026-11-16)

Owner-approved search. **No image data was downloaded.** Three metadata files
were fetched to `~/ojt5_item20b/downloads/` (checksums in
`results/SHA256SUMS`): the TCIA ID crosswalk (78 KB, CC BY 4.0), the UPenn-GBM
paper's full-text XML (Europe PMC API), and TCIA's public series listing for
UPENN-GBM (JSON). Case IDs were never printed; every figure below is a count.

### 16.1 Hold-out guard

The project's primary confirmatory hold-out is **250 BraTS 2021 training cases**
(`locked_test_list`, `ml.eval.runs.check_case_access`). Every source of
"processed" BraTS 2021 volumes is therefore partly hold-out.

- 20B's 7 local cases were checked retrospectively through `check_case_access`:
  `allowed_disjoint`, **0 overlap**. The check is logged in
  `~/ojt5_item20b/results/access_log.jsonl`.
- All 250 locked IDs resolve in the crosswalk, so the ID normalisation is sound.
- Any pilot selection must pass `check_case_access` before any read.

### 16.2 Where raw + processed pairs exist

BraTS 2021 built its added cases from five TCIA collections (E, [Baid 2021]
§2.1.3). TCIA publishes a crosswalk, `BraTS2021_MappingToTCIA.xlsx` (CC BY 4.0;
SHA-256 `223243c5…`), covering 1479 cases. Its Task 1 "Training" cohort is
exactly **1251**, matching the release this model trained on (V).

| Collection | Task 1 training cases | In hold-out | Usable | Raw DICOM access (V/E) | Skull on? |
|---|---|---|---|---|---|
| **UPENN-GBM** | 403 | 83 | **320** | **Public, CC BY 4.0.** NBIA lists 3680 series / 630 subjects anonymously (V) | yes, **defaced** (E) |
| UPENN-GBM_Additional | 108 | 23 | 85 | no TCIA DICOM | — |
| UCSF-PDGM (+ Additional) | 382 | 79 | 303 | NIfTI only, already skull-stripped, native FLAIR space (R) | no |
| TCGA-GBM | 102 | 19 | 83 | NIH Controlled Data Access; anonymous NBIA query returns nothing (V) | yes |
| TCGA-LGG | 65 | 13 | 52 | NIH Controlled Data Access (E) | yes |
| CPTAC-GBM | 33 | 6 | 27 | NIH Controlled Data Access (E) | yes |
| IvyGAP | 30 | 6 | 24 | NIH Controlled Data Access (E) | yes |
| ACRIN-FMISO-Brain | 4 | 0 | 4 | NIH Controlled Data Access (E) | yes |
| "Collection 1–9" (private) | 124 | 21 | 103 | none | — |

TCIA's BraTS 2021 page says DICOM-to-NIfTI transformation matrices are "not
available" (E). Pairs must therefore be compared by re-registration or on the
shared atlas grid, never by a stored transform.

**Result: UPENN-GBM is the only public source of skull-on raw data paired with
released BraTS 2021 volumes.** All 320 usable cases match a TCIA study on
patient ID (crosswalk timepoint suffix `_NN` stripped) and study date. 293
have all four structural series, at a median **52 MB** per case
(p90 158 MB; 22 GB for all 320).

### 16.3 What the UPenn-GBM paper establishes (E)

Source: Bakas et al., *Sci Data* 9:453, 2022, PMC9338035, read in full via the
Europe PMC API.

- **The pipeline is the BraTS one.** The paper describes the "well-accepted
  pre-processing protocol of the [BraTS] challenge":
  - reorient to LPS;
  - rigid 6-DOF T1-Gd→SRI24 at 1 mm;
  - T1, T2 and FLAIR→T1-Gd, with the matrices combined and one resampling;
  - N4 "temporarily to facilitate an improved registration".
- **Version pins** (contemporaneous with BraTS 2021): Greedy git `1a871c1`
  (accessed 27 May 2020), **CaPTk 1.8.1**, ITK-SNAP 3.8.0, dcm2niix
  1.0.20200331, **BrainMaGe 1.0.4**.
- **Brain extraction: BrainMaGe**, modality-agnostic with a shape prior. The
  mask is "generated, reviewed, and approved for a single sequence" and "applied
  to all co-registered scans". Masks were "visually checked … and manually
  refined as needed".
- **Registration was manually reviewed:** "all scans were manually reviewed for
  misalignment and corrected through ITK-SNAP when necessary". An automated
  pipeline therefore cannot be expected to reproduce every released case
  exactly.
- **DICOM on TCIA is defaced** (`mri_deface` mask, mapped back by the inverse
  Greedy transform, written by CaPTk). This matches the `…: Processed_CaPTk`
  series descriptions (V). Face removal may slightly change whole-head NMI
  registration. This is a known, bounded difference.
- The UPenn NIfTI release also has an "unstripped-structural" set: atlas space,
  defaced, not stripped, "for … evaluation of automatic brain extraction". It is
  available only in the 69 GB Aspera package, which is too large for this
  machine (26 GiB free).

**What this resolves.** For the UPENN-GBM subset (403 of 1251 training cases,
32%), §11 missing-evidence item 3 has a documented answer: BrainMaGe 1.0.4 with
manual review. Whether the released BraTS 2021 volumes for those cases are the
UPenn-processed volumes is **A, not yet measured**. The other 68% of the
training set remain U.

### 16.4 Limits of the UPENN-GBM pairs

- **One site, one vendor:** 100% Siemens (TrioTim 246, Verio 29, Espree 15,
  Avanto 12, Aera 6, SymphonyTim 3). The pairs test equivalence to the
  organizer pipeline. They do **not** cover the vendor and site diversity
  required by §8.4 Step 2.
- **Glioblastoma, pre-operative only.** There are no postoperative,
  low-grade or normal cases.
- **Training exposure.** These are segmentation training cases. A paired
  comparison of model outputs (released vs reconstructed input) is valid as a
  difference. Absolute Dice on them is optimistic and must not be reported as
  performance.
- **Defaced and manually corrected sources** cap reproducibility; disagreement
  is not automatically a pipeline error.

### 16.5 Proposed pilot — 20C-2 (needs a data-use decision before any download)

| Item | Proposal |
|---|---|
| Cohort | 30 cases drawn by seeded shuffle (seed declared before the draw) from the 293 usable UPENN-GBM cases with four structural series; `check_case_access` before any read; list stored outside git |
| Raw side | the 4 `Processed_CaPTk` structural series per case from TCIA NBIA (CC BY 4.0), ≈ 1.6 GB |
| Released side | Kaggle `BraTS2021_Training_Data.tar` (13.4 GB; the only file-level option). Download to scratch, extract the 30 cases, delete the tar. Peak disk ≈ 15 GB of 26 GiB free |
| T1 — registration equivalence | Design A on raw DICOM (atlas `124c8f7f`, Greedy, CaPTk flags, moments fallback, subprocess); compare unstripped outputs with released volumes inside the released mask: per-modality correlation, residual shift search, rigid re-registration residual |
| T2 — mask equivalence | BrainMaGe 1.0.4 (documented), HD-BET 2.0.1, SynthStrip v1 (and CaPTk DeepMedic if it runs on this platform) on the reconstructed atlas-space images; Dice / surface distance vs released mask (`!= 0`) |
| T3 — model sensitivity | segmentation on released vs reconstructed inputs; agreement between the two predictions only |
| Storage | `~/ojt5_item20b/`, never in a git repository; defaced DICOM still treated as identifiable (faces may be partly reconstructible, per TCIA) and deleted at the end |
| Resources | 8 GB RAM machine; PyTorch CPU/MPS for skull strippers; runtime unmeasured |

**Decision needed:** permission to download (a) about 1.6 GB of UPENN-GBM
structural DICOM for 30 cases and (b) the 13.4 GB Kaggle BraTS 2021 training
tar, under the storage and deletion terms above. Nothing is downloaded until
then.

*Approved 2026-11-16 and run. Results in §17.*

---

## 17. Addendum — Item 20C-2 pilot results (2026-11-17)

Owner-approved download and pilot. Everything ran in `~/ojt5_item20b/`,
outside every git repository, and the application was not changed. Its code
(checkpoint loader, preprocessing, sliding window, post-processing) was
imported read-only for T3. Results are keyed `case_NN`, and no case ID appears
here or in any output. Absolute Dice values against reference labels were
**not** computed. These are training cases, and only differences between
inputs are reported.

### 17.1 Cohort and data (V)

| Item | Value |
|---|---|
| Hold-out guard | `check_case_access` → `allowed_disjoint`, 30 requested, **0 overlap** (logged in `results/access_log.jsonl`) |
| Draw | seed 20261116, declared 2026-11-16T13:32:48Z before the draw |
| Deviation (recorded before any image download) | eligible pool **265**, not 293: exactly one `Processed_CaPTk` series per slot was required, which excluded 28 cases with duplicate or ambiguous series |
| Raw side | 120 UPENN-GBM structural series (4 × 30) from NBIA; 0 file-count mismatches; 1.8 GB |
| Released side | Kaggle `BraTS2021_Training_Data.tar`, 13 396 408 320 bytes, SHA-256 `d0ab6afb…142d`, 7508 members. Only the 30 cases were extracted (all complete), and the tar was then **deleted** |
| Raw geometry | 4–5 distinct voxel spacings per sequence; slice thickness up to 5 mm |

### 17.2 T1 — registration equivalence (V)

Design A was rebuilt from raw DICOM:
- reorient to LPS;
- N4 on a copy used only for registration;
- Greedy rigid (NMI) T1ce→atlas `124c8f7f`;
- T1/T2/FLAIR→T1ce;
- one composed LINEAR resample.

Two variants were run: `exact` (the CaPTk flags as coded) and `moments`
(`-moments 1` initialisation first). The outputs were compared with the
released volumes inside the released brain mask.

**Positive control.** A known rigid motion of 5.04 mm (maximum) was applied to
a released T1ce and recovered to a **0.05 mm** residual.

**Measurement correction.** Greedy matrix files are in **RAS** physical space.
This was verified with a pure +5 mm translation. A first pass that treated
them as LPS inflated every residual. The positive control could not detect
this, because K·T ≈ I holds in any frame. The corrected script is the one
reported here.

| Measure (n = 30) | `exact` median [range] | `moments` median [range] |
|---|---|---|
| Header (affine, shape) equal to released | 30/30 | 30/30 |
| Intensity scale, median recon/released ratio | 1.00 [0.99–1.01] | 1.00 [0.99–1.01] |
| T1ce Pearson r as produced | 0.67 [0.35–0.99] | 0.66 [0.35–0.99] |
| Residual rigid, mean displacement over brain | **1.86 mm** [0.25–9.6] | **1.93 mm** [0.23–9.9] |
| Residual rigid, max displacement | 3.5 mm [0.5–19.1] | 3.6 mm [0.45–19.8] |
| Residual rotation | 1.6° [0.2–11.3] | 1.7° [0.2–11.8] |
| Cases with mean residual ≤ 1 mm / ≤ 2 mm | 5 / 17 | 7 / 16 |
| **T1ce r after undoing the residual rigid** | 0.983 [0.980–0.996] | **0.984 [0.980–0.997]** |

Findings:

1. **Same scans, same intensities, different pose.** After one rigid transform
   per case, r rises to 0.98–0.997 in **all 30** cases. The released volumes
   are the same raw data with no intensity normalisation. They differ from the
   reconstruction only in rigid pose.
2. **The published flags do not reproduce the released pose to sub-voxel
   accuracy.** The median offset is about 1.9 mm and 1.6°. One case matches
   almost exactly (0.25 mm, r = 0.99) and one is off by 11°. The direction
   varies from case to case, so this is not a fixed convention or atlas
   offset.
   - Plausible causes (U, not separable here): the manual ITK-SNAP corrections
     reported in the UPenn paper (§16.3), Greedy version and initialisation
     differences (`1a871c1` vs 1.4.0.3), and defacing.
3. **`exact` and `moments` are equivalent on these cases.** `moments` was
   better in 16 of 30, with a median difference of −0.01 mm. The 20B
   divergence risk (§15.5) did not occur here, because all 30 raw heads start
   near the atlas pose. Moments initialisation remains the safe default.
4. Runtime per case: read + reorient + N4 8.7 s median (max 45 s); Greedy
   `moments` 8.8 s (max 16 s); `exact` 21 s (max 77 s).

### 17.3 T2 — brain-mask equivalence (V)

Each candidate ran on the `moments` reconstruction (atlas space, skull on).
Reference: the released brain mask, i.e. the union of non-zero voxels.
The table includes the T1 pose offset.

| Candidate | Dice median [range] | Volume ratio median | Excess (FP) ml median | Missed (FN) ml median | HD95 mm median |
|---|---|---|---|---|---|
| BrainMaGe 1.0.4, T1 | 0.967 [0.935–0.981] | 0.972 | 26 | 66 | 3.0 |
| BrainMaGe 1.0.4, T1ce | 0.966 [0.940–0.981] | 0.970 | 23 | 69 | 3.0 |
| BrainMaGe 1.0.4, T2 | 0.965 [0.812–0.982] | 0.977 | — | — | 3.5 |
| BrainMaGe 1.0.4, FLAIR | 0.961 [0.884–0.979] | 0.974 | — | — | 3.8 |
| HD-BET 2.0.1 (no TTA), T1 | 0.964 [0.935–0.982] | 1.014 | 64 | 39 | 3.5 |
| HD-BET 2.0.1 (no TTA), T1ce | 0.965 [0.935–0.982] | 1.008 | 63 | 43 | 3.6 |

- Neither tool reproduces the released masks exactly. Both reach Dice ≈ 0.965
  and differ from each other systematically:
  - BrainMaGe (the documented UPenn tool) **under-segments by about 3%**;
  - HD-BET **over-segments by about 1%**.

  HD-BET T1ce scored higher than BrainMaGe T1ce in 14 of 30 cases.
- Pose explains only part of the gap. Dice correlates with the T1 residual
  (rank r ≈ −0.5). The best-registered case (0.25 mm) still reaches only
  ≈ 0.96 with both tools.
  - The remainder is consistent with the paper's manual mask refinement
    (§16.3) and the release's exact BrainMaGe settings (sequence choice,
    threshold), which are unrecorded.
- **Deviations.** HD-BET was run **without test-time augmentation**. With TTA it
  took about 27 min per image on MPS, about 1 min without.
  **SynthStrip was dropped.**
  - The pinned docker image was killed for running out of memory (exit 137) in
    Docker's 2 GB VM under amd64 emulation.
  - The native run, using the script and weights extracted from the same image
    with two numpy-2 compatibility shims, exceeded memory on this 8 GB machine.
    That incident forced a hard restart.
  - CaPTk DeepMedic was not attempted.

### 17.4 T3 — model sensitivity (V)

Checkpoint `bba425f88b63` (`models/best_model.pth`), MPS, with the
application's inference path (Gaussian sliding window, connected-component
filter, label restore). Each row compares the prediction on the given input
set with the prediction on the released inputs (Dice of prediction against
prediction).

| Input set (n = 30) | WT median [range] | TC median [range] | ET median [range] |
|---|---|---|---|
| T3 — reconstruction in pipeline pose, released mask | 0.909 [0.689–0.986] | 0.908 [0.752–0.976] | 0.833 [0.446–0.952] |
| T3 — same, BrainMaGe T1ce mask | 0.909 [0.689–0.979] | 0.906 [0.752–0.976] | 0.833 [0.450–0.954] |
| T3 — same, HD-BET T1ce mask | 0.908 [0.688–0.984] | 0.907 [0.750–0.976] | 0.830 [0.429–0.954] |
| T3b — reconstruction moved into the released pose (residual undone), released mask | **0.963** [0.760–0.985] | **0.984** [0.894–0.990] | **0.967** [0.902–0.986] |
| **T3c — as-built pipeline (pipeline pose, BrainMaGe T1ce mask), prediction mapped into the released pose (NN)** | **0.961** [0.749–0.979] | **0.969** [0.920–0.981] | **0.944** [0.894–0.961] |

1. **The choice of skull-stripping tool barely matters to the model.**
   Replacing the released mask with BrainMaGe or HD-BET changes agreement by a
   median of < 0.001, with a worst single-case drop of 0.03 (ET). The about 3%
   mask-volume differences in T2 do not propagate into tumour segmentation.
2. **Pose is the dominant factor.** Agreement in pipeline pose tracks the T1
   residual (WT rank r = −0.76). Undoing the residual raises the median
   agreement by +0.04 (WT), +0.08 (TC) and +0.14 (ET).
3. **The non-geometric differences are small.** These include defacing,
   interpolation path and residual intensity differences. In T3b, 22/30 (WT),
   28/30 (TC) and 26/30 (ET) cases reach ≥ 0.95.
   - Predicted volumes are slightly larger on the reconstruction: WT +2.4%,
     ET +3.4% median.
   - The T3b input was resampled twice, which can only lower agreement.
4. **T3c answers the deployment question.** The pipeline as it would be built
   predicts in its own pose. Its label map, carried into the released pose
   through the residual rigid, segments the same anatomy as the prediction on
   the released inputs: median WT 0.961, TC 0.969, ET 0.944.
   - Cases ≥ 0.95: 19/30 (WT), 27/30 (TC), 11/30 (ET).
   - Cases < 0.9: 3 (WT), 0 (TC), 2 (ET).
   - Predicted volumes agree within −6.9% to +3.7%; the median is −0.5% (WT)
     and −0.2% (ET).
   - Agreement depends only weakly on the pose offset (WT rank r = −0.29). The
     11° case reaches WT 0.81 but TC 0.97 and ET 0.93.
   - The lowest WT case (0.75) has a modest 2.5 mm offset. Its disagreement
     comes from the model's sensitivity on that case, not from gross
     misregistration.
   - Nearest-neighbour label mapping costs a little at boundaries, most of all
     for ET, which is thin. The figures are therefore conservative.

   So the about 2 mm / 2° pose difference changes **where** the tumour sits on
   the atlas grid, not **what** the model segments.

   Note: T3c was first stopped at 1/30 under memory pressure. It was rerun in
   full alone, behind a memory guard that never triggered.

### 17.5 What this establishes for §11

| §11 missing-evidence item | Status after 20C-2 |
|---|---|
| 2 CaPTk/Greedy versions | Still open. A pipeline built from the published flags lands about 1.9 mm / 1.6° (median) from the released pose; the cause is not separable |
| 3 Skull-strip model behind released masks | **Narrowed for UPENN-GBM (32% of training):** BrainMaGe 1.0.4 is consistent but not reproduced exactly (Dice 0.966; masks were manually refined). For the model this is **immaterial** (T3 Δ < 0.001). The other 68% remain U |
| 5 Raw + processed public pairs | **Resolved for UPENN-GBM** (30-case pilot) |
| 6 Output dtype | int16 confirmed for the reconstruction (inherits the atlas type) |

**Readiness (honest reading).**

- **Supported by this pilot:** an automated SRI24 pipeline with BrainMaGe or
  HD-BET produces model inputs that the network segments almost identically
  *when the pose agrees* (T3b), and the skull-stripper choice is not a risk.
  The skull-stripping blocker in §15.6 is, for model behaviour, **largely
  removed**.
- **Not established:**
  1. *(resolved by T3c, below)*
  2. any of this beyond one site, one vendor (Siemens) and pre-operative
     glioblastoma (§16.4);
  3. the other 68% of the training set.
- T3c (§17.4 item 4) closes the first gap. The as-built pipeline delivers
  essentially the same segmentation: median Dice WT 0.961, TC 0.969, ET 0.944,
  with volumes within ±7%.
- The decision therefore moves from "BLOCKED BY MISSING TRAINING-PROCESSING
  EVIDENCE" to **"FEASIBLE IN PRINCIPLE, PENDING MULTI-SITE VALIDATION"**.
  - The remaining gaps are items 2 and 3 above: other sites and vendors,
    postoperative and non-glioblastoma cases, and the non-UPenn 68% of the
    training set.
  - Per §8, an implementation would also need explicit QA for poor
    registrations (3/30 had WT agreement < 0.9).
  - Item 20 stays partial. Nothing here changes eligibility or the refusal
    reason.

### 17.6 Limitations and incidents

- **Population.** n = 30, one site, one vendor, glioblastoma only, training
  cases, defaced raw data. Manual corrections in the release cap
  reproducibility.
- **Compute.** This machine has 8 GB of RAM.
  - It froze once when Docker emulation, BrainMaGe and a SynthStrip test ran
    together. The owner restarted it, and from then on heavy jobs ran one at a
    time.
  - One HD-BET run and one T3b run were killed mid-way. HD-BET resumed (results
    are per case). T3b was rerun in full.
  - T3c was stopped at 1/30 under memory pressure caused by other
    applications, then rerun in full alone, behind a memory guard.
- **Determinism.** Greedy is not bit-deterministic (§15.5), so the residuals
  carry about 0.01 mm of run-to-run noise.
- **Data handling.**
  - The raw DICOM (1.8 GB, defaced, treated as identifiable) and the
    reconstruction intermediates are still in `~/ojt5_item20b/pilot/`, pending
    the end of the pilot. They will then be deleted as agreed.
  - The Kaggle tar is deleted.
  - Deletion status is recorded in §17.7.

**Artifacts** (outside git, `~/ojt5_item20b/`):
- results:
  - `results/pilot_t1_registration.json`
  - `pilot_t1_realign_r.json`
  - `pilot_t2_masks_moments.json`
  - `pilot_t3_model_moments.json`
  - `pilot_t3_model_moments_realigned.json`
  - `pilot_t3c_model_moments_brainmage_t1ce.json`
  - `released_extraction.json`
- scripts:
  - `scripts/recon.py`
  - `compare_t1.py`
  - `frame_test.py`
  - `t1_realign_r.py`
  - `masks_t2.py`
  - `ss_native.py`
  - `ss_launch.py`
  - `model_t3.py`
  - `model_t3c.py`

### 17.7 Data deletion (2026-11-17)

Done under the agreed terms; logged in `~/ojt5_item20b/results/deletion_log.txt`.

**Deleted:**
- `pilot/raw/`: all defaced DICOM, 15 260 files, 1.8 GB.
- The 240 native-space reoriented and N4 intermediates (5.3 GB), which are
  direct conversions of that DICOM.
- All temporary image copies.
- The Kaggle tar, deleted earlier.

**Also deleted, on owner instruction:** the atlas-space reconstructions
(660 files, 2.3 GB, skull-on and defaced, with their transform matrices).
T1–T3 cannot be rerun without downloading the raw data again.

**Also deleted, on owner instruction:** the candidate brain masks (180 files)
and the 30 extracted released cases (150 files). No image data remains under
`~/ojt5_item20b/pilot/`. The cohort and series lists (CSV) and the 20B
`work/` directory (63 files: footprints, moved test images, transforms) were
deleted as well. What remains is logs, the seed declaration, result JSONs,
scripts, checksums and the public metadata downloads.

Case IDs in the three remaining result files that held them were rewritten as
`case_NN`, with no mapping kept:
- `pilot/recon_status.json` (30, in cohort order, matching the other pilot
  results);
- `results/shift_search.json` and `results/registration_identity.json` (7,
  with one mapping shared by the two files that is independent of the pilot
  numbering).

`SHA256SUMS` was refreshed and verifies (25/25).

The result JSONs, scripts and checksums remain in `~/ojt5_item20b/results/`
and `scripts/`.
