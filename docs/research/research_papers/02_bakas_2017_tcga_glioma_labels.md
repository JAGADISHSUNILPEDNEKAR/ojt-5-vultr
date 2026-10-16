# Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features

| | |
|---|---|
| **Our reference no.** | [2] |
| **Authors** | Spyridon Bakas, Hamed Akbari, Aristeidis Sotiras, Michel Bilello, Martin Rozycki, Justin S. Kirby, John B. Freymann, Keyvan Farahani, Christos Davatzikos (UPenn CBICA; NCI) |
| **Venue** | *Scientific Data* 4:170117, published 5 Sep 2017 (Data Descriptor) |
| **DOI** | [10.1038/sdata.2017.117](https://doi.org/10.1038/sdata.2017.117) (open access) |
| **Status in our docs** | V-known |
| **What these notes are based on** | Full text of the open-access article |

---

## 1. In one paragraph

This is a **dataset paper**. It releases expert-revised tumour sub-region segmentation labels and more than 700 radiomic features for all **243 pre-operative** multimodal MRI scans in the public TCGA glioma collections on TCIA: 135 glioblastoma (TCGA-GBM) and 108 lower-grade glioma (TCGA-LGG). Labels were first produced automatically by GLISTRboost, the BraTS 2015 winner, then manually corrected under a board-certified neuroradiologist. These revised labels went **into the BraTS 2017 dataset**, so this paper is one of the origins of the BraTS training data and of the ET / NET / ED label definitions used through BraTS 2021.

## 2. Problem and motivation
- TCGA/TCIA contain multi-institutional MRI linked to genomic data (useful for radiogenomics) but had **no annotations**.
- Radiomic and radiogenomic studies need accurate sub-region labels. Producing them is costly and inconsistent across groups.
- Goal: give imaging researchers a benchmark, and give non-imaging researchers (bioinformaticians, clinicians) ready-made labels and features.

## 3. Data
| Item | Detail |
|---|---|
| Source | TCGA-GBM (262 scans, 8 institutions) and TCGA-LGG (199 scans, 5 institutions) on TCIA |
| Selected | 135 GBM + 108 LGG **pre-operative** baseline scans, identified by a neuroradiologist blinded to grade (no skull defect or operative cavity visible) |
| Sequences | T1, T1-Gd (post-contrast), T2, T2-FLAIR, all required |
| Heterogeneity | Retrospective "standard-of-care" scans: GE, Siemens, Philips, Hitachi; 0.5 T to 3 T; no uniform protocol |
| Pre-processing | Reorient to **LPS** → affine co-registration to the same T1 anatomical template (FSL FLIRT) → resample to **1 mm³** → skull strip (FSL BET, with multi-atlas MASS/MUSE as fallback) |
| Extra pre-processing for the automatic labels only | SUSAN denoising and histogram matching to a reference patient. **N4-style bias-field correction was deliberately not applied, because it "obliterated the T2-FLAIR signal".** |

## 4. Label definitions (the BraTS convention)
- **ET (enhancing tumour):** hyper-intense on T1-Gd compared with T1 and with healthy white matter. Represents contrast leakage through a disrupted blood–brain barrier.
- **NET (non-enhancing tumour core):** non-enhancing, transitional/pre-necrotic and **necrotic** regions of the core. Hypo-intense on T1-Gd. In BraTS 2017–2021 this becomes label 1, "NCR/NET".
- **ED (peritumoral edema):** hyper-intense on T2-FLAIR.
- **WT** = ET ∪ NET ∪ ED; **TC** = ET ∪ NET.

Manual correction rules:
- LGGs without enhancement get only NET (+ ED).
- Contralateral and periventricular FLAIR hyper-intensities are removed unless contiguous with the tumour (they are probably small-vessel disease).
- Ambiguous small regions were left as the algorithm produced them.

Corrections were made by 3 operators with 8–12 years' experience, iteratively approved by the neuroradiologist (14 years' experience).

## 5. Method used to create the automatic labels (GLISTRboost)
- **Generative part:** GLISTR, which jointly registers a healthy atlas to the patient using a **tumour growth model** (to account for mass effect) and segments tissue with EM. It is initialised with seed points placed in CaPTk.
- **Discriminative refinement:** gradient boosting (depth-3 trees, 100 iterations, subsample 0.6) on intensity, intensity differences between sequences, Laplacian-of-Gaussian and gradient features, geodesic distance to the tumour seed, GLCM texture, and GLISTR posteriors. Trained on BraTS 2015 with 54-fold cross-validation.
- **Final Bayesian refinement** using patient-specific intensity distributions.

## 6. Key results / technical validation
- GLISTRboost won **BraTS 2015**.
- Cross-validated on pre-operative BraTS 2015 GBM training cases, median Dice (IQR):
  - **WT 0.92 (0.88–0.94), TC 0.88 (0.81–0.93), ET 0.88 (0.81–0.91)**
  - Median HD95: **3.61 / 4.06 / 2.0 mm**
- Agreement between the automatic and manually revised labels (Jaccard, median; mean ± SD):
  - **WT 0.96 (0.93 ± 0.10), TC 0.87 (0.78 ± 0.23), ET 0.86 (0.73 ± 0.29)**
  - Core and enhancing regions needed the most correction.
- Released: images (NIfTI), automatic labels, manually revised labels, and more than 700 radiomic features (intensity, volume, morphology, histogram, GLCM/GLRLM/GLSZM/NGTDM texture, wavelets, spatial, growth-model parameters).
- A subset overlaps BraTS 2015, and **the revised labels were included in BraTS 2017**.

## 7. Limitations / caveats
- "Pre-operative" is a radiological judgement. Radiology reports were not available.
- Radiomic features were extracted from **denoised** images. Their biological meaning is not established.
- Boundaries between NET and ED are uncertain, even among experts.

## 8. Key terms
- **TCGA / TCIA:** The Cancer Genome Atlas (genomics) / The Cancer Imaging Archive (images).
- **Radiomics:** quantitative image features. **Radiogenomics:** linking those features to genomic markers.
- **GLISTRboost:** hybrid generative–discriminative segmenter, BraTS 2015 winner.
- **LPS:** left–posterior–superior orientation convention. Our BraTS volumes are LPS, 240×240×155, 1 mm.

## 9. How our paper uses it
- **Where it is cited:** only in the `medical_research.md` §30 reference list. **[2] is not cited anywhere in the body of any of our documents** (`draft.md`, `RRD.md`, `medical_research.md`, `implementation.md`). Either use it or drop it.
- **Where it could legitimately be cited:**
  - Data section (draft §IV-A): the origin of the BraTS sub-region label definitions and of part of the BraTS training data. BraTS 2021 incorporates TCGA cases.
  - Data section: our measured geometry (LPS, 1 mm³, skull-stripped) is the BraTS pre-processing pipeline described here.
  - **Degradation motivation:** the authors found that bias-field correction (N4) damaged the FLAIR signal, so BraTS images are **not bias-corrected**. That is useful context for our bias-field degradation family: residual intensity inhomogeneity is realistic in BraTS-style data.
- **Caution:** the Dice values here are cross-validated GLISTRboost results on BraTS 2015 GBM cases. Do not compare them with modern BraTS 2021 numbers.
