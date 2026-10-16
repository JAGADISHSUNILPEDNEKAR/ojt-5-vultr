# The University of Pennsylvania glioblastoma (UPenn-GBM) cohort: advanced MRI, clinical, genomics, & radiomics

| | |
|---|---|
| **Our reference no.** | [46] |
| **Authors** | Spyridon Bakas, Chiharu Sako, Hamed Akbari, Michel Bilello, Aristeidis Sotiras, … Donald M. O'Rourke, Christos Davatzikos (University of Pennsylvania CBICA and partners) |
| **Venue** | *Scientific Data*, 9:453, 2022 (Data Descriptor) |
| **DOI / link** | [10.1038/s41597-022-01560-7](https://doi.org/10.1038/s41597-022-01560-7) (open access) · data on TCIA |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full open-access PDF |

---

## 1. In one paragraph

UPenn-GBM is a public dataset of **630 patients with de novo glioblastoma** treated at the University of Pennsylvania Health System (2006–2018). It contains:
- **611 pre-operative baseline** structural mpMRI scans (T1, T1-Gd, T2, T2-FLAIR) and **60 follow-up scans** before a second resection.
- **DTI** for most cases (88%) and **DSC perfusion** for 80%.
- Clinical data (age, sex, resection extent, KPS, survival for 452 patients), **IDH1** and **MGMT** status, perfusion and diffusion derivative maps, **automatically generated and manually revised tumour sub-region segmentations** (ET, NCR, ED), and radiomic features.

Images were pre-processed with **the BraTS pipeline** (LPS → SRI24 atlas, 1 mm³, skull-stripped). **UPenn is a BraTS contributing site, and UPenn-GBM cases are part of BraTS 2021.**

## 2. Data details
| Item | Detail |
|---|---|
| Patients | 630 (60% male; ages 18–89, mostly 50–69) |
| Scans | 671 structural scan sets (611 pre-operative + 60 follow-up; 19 follow-up-only) |
| Resection (n = 611) | Gross total 362, partial 211, unknown 38 |
| Molecular | IDH wild-type 499, mutated 16, NOS/NEC 96; MGMT methylated 140, unmethylated 177, unknown 294 |
| Scanners | Several scanners and protocols at UPHS (details on TCIA). Single institution. |

## 3. Pre-processing (identical in spirit to BraTS)
- DICOM → NIfTI; reorient to **LPS**; **T1-Gd rigidly registered to the SRI atlas at 1 mm³**; other sequences rigidly registered to T1-Gd (Greedy tool).
- **N4 bias-field correction was used only temporarily to help registration. The released images are *not* bias-corrected**, because N4 "obliterates the T2-FLAIR signal" (as also reported in [2]).
- De-facing (mri_deface); **skull stripping with BrainMaGe**, a deep-learning method robust to glioma.

## 4. Segmentation
- Fully automatic **label fusion of top BraTS algorithms**, then **manual refinement** following the BraTS protocol:
  - Fix under- or over-segmentation.
  - Remove ED inside the core and NCR outside the core.
  - Fill holes.
  - Remove contralateral and periventricular hyper-intensities unless contiguous with the tumour.
- Labels: **ET, NCR, ED** (BraTS 2021 convention).

## 5. Usage notes (overlap with BraTS)
- The paper lists prior uses of subsets of the cohort, including "**173 cases used in the International Brain Tumor Segmentation (BraTS) challenge**" and in FeTS. This count refers to the BraTS edition cited there.
- **For BraTS 2021 specifically**, Öchsner et al. ([28]) excluded UPenn-GBM cases from the BraTS 2021 training set and kept **848 of 1,251**. That implies **403 BraTS 2021 training cases come from UPenn-GBM**.

## 6. Limitations
- **Single institution**, so limited diversity for generalisation studies.
- KPS is available for only 75 patients. MGMT status is unknown for about half.

## 7. How our paper uses it
- **Where it is cited:**
  - `draft.md` §IV-B (overlap hazard; to be excluded or de-duplicated).
  - `RRD.md` §25 ("overlap hazard (DR-06)").
  - `medical_research.md` §3.4 ("UPenn-GBM is from a BraTS contributing site … using either as 'external' without de-duplication would be leakage") and §6.2.
- **Verified:**
  - ✔ UPenn is a BraTS contributing site.
  - ✔ UPenn-GBM cases appear in BraTS.
  - ✔ Pre-processing is BraTS-compatible (SRI24, 1 mm³, skull-stripped).
- **Practical implications:**
  1. **Scale of overlap:** about **403 / 1,251 (32%)** of our BraTS 2021 pool is UPenn-GBM, based on [28]. Using UPenn-GBM as an external set means **removing those cases from training**, as [28] did. That would change our locked split.
  2. **Low value as a degradation domain:** single-institution, high-quality data. BraTS-Africa ([42], [43]) is the better external stress test.
  3. **Another source showing BraTS-style data are not bias-corrected** ([2] is the first). Residual intensity inhomogeneity is realistic, which supports including the **bias-field** family in our benchmark.
