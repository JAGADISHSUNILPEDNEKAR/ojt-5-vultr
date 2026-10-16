# Brain tumour segmentation with incomplete imaging data

| | |
|---|---|
| **Our reference no.** | [27] |
| **Authors** | James K. Ruffle, Samia Mohinta, Robert Gray, Harpreet Hyare, Parashkev Nachev (UCL Queen Square Institute of Neurology) |
| **Venue** | *Brain Communications*, vol. 5, no. 2, fcad118, 2023 |
| **DOI / link** | [10.1093/braincomms/fcad118](https://doi.org/10.1093/braincomms/fcad118) · preprint [arXiv:2206.06120](https://arxiv.org/abs/2206.06120) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full text of the **arXiv preprint**. Numbers match those quoted in our docs, but check the final journal version before submission. |

---

## 1. In one paragraph

The study asks how well state-of-the-art segmentation (nnU-Net, 3D) works when **only some of the four MRI sequences are available**, as is common in real clinical data. The authors **trained a separate nnU-Net for every one of the 15 possible sequence combinations**, for both whole-tumour detection and tissue-class segmentation (**30 models**), using 5-fold CV on **BraTS 2021 (1,251 patients)**. They then validated on **50 real-world patients** from their own hospital (11 scanners, 1.5 T and 3 T, 2006–2021, mostly non-volumetric, 10 post-operative cases with recurrence). Main findings:

1. **Whole-tumour Dice barely changes**: 0.907 with a single sequence, 0.945 with all four.
2. Tissue classes vary more: 0.701–0.891.
3. **Models without contrast (no T1CE) still segment enhancing tumour reasonably well** (Dice 0.756–0.790) and estimate **ET volume with R² 0.95–0.97**.
4. Results reproduce on the external cohort (Dice correlation r = 0.97 between BraTS CV and external data).

## 2. Motivation (quotable)
- Real-world data is "inevitably degraded by the constraints of real-world clinical care", and the ability of ML "to cope with realistic, incomplete, low-quality data is yet to be determined."
- Causes of incomplete data include "patient contraindications to contrast, **corruption by image artefacts**, and image acquisition constraints."
- "**The prevalence of motion artefact has been reported as 7.5% of outpatient and 29.4% of inpatient MRI studies**", at an estimated cost of $115,000 per scanner per year (their ref. 21, Andre et al.). **This is a useful statistic for our Introduction.** Cite the original source, Andre et al., *JACR* 2015, as well.

## 3. Methods
| Item | Detail |
|---|---|
| Training data | BraTS 2021 training set: 1,251 patients, 5,004 images; 5-fold CV |
| External data | 50 glioblastoma patients from UCL/UCLH (2006–2021), 11 scanners (5 × 1.5 T, 6 × 3 T), multiple vendors. Mostly non-volumetric, so **super-resolution** was used to reach 1 mm isotropic. 10 post-operative cases with recurrence. Hand-labelled by a neuroradiology fellow with ITK-SNAP. |
| Model | **nnU-Net 3D full-res, default configuration**: SGD with poly lr from 0.01, Dice + CE loss, default augmentation including noise and blur, 1000 epochs, foreground oversampling |
| Experiments | **Separate model for every combination**: 15 combinations × 2 tasks (whole-tumour binary mask; tissue classes ED/NET/ET) = **30 models** |
| Metrics | Dice (main), plus accuracy, FDR, FNR, FOR, FPR, NPV, precision, recall with 95% CIs; R² of volumes; Dice gain per minute of acquisition time; t-SNE of ET morphology |
| Compute | DGX-1 with 8 × P100 16 GB; about 3.5 days per model, about 13 days on all cards |

## 4. Results
| Finding | Numbers |
|---|---|
| Whole-tumour Dice range | **0.907 (95% CI 0.904–0.910), single sequence** → **0.945 (0.943–0.947), all four** |
| Tissue-class Dice range | **0.701** (FLAIR alone, non-enhancing tumour) → **0.891** (all four, oedema) |
| Hardest component | **Non-enhancing tumour**, especially for single-sequence and contrast-free models |
| T1CE alone vs T1CE + FLAIR | WT 0.908 (3.1 min scan) → **0.943** (4.9 min) |
| FLAIR + T1CE + T2 (no T1) | ≈ the 4-sequence WT performance, with 33% less scan time (9.48 → 6.38 min) |
| WT without contrast | 0.907 (T1 only) → **0.942** (FLAIR + T1 + T2) |
| **ET Dice without T1CE** | **0.756** (T1 only) → **0.790** (FLAIR + T1 + T2) |
| **ET volume R² without contrast** | FLAIR 0.964; T1 0.953; T2 0.966; FLAIR + T1 0.973; FLAIR + T2 0.976; T1 + T2 0.962; FLAIR + T1 + T2 0.972 |
| ET performance vs lesion morphology | No systematic variation in t-SNE space, apart from lower Dice for small lesions |
| External validation (WT) | Dice of all models correlated with BraTS CV: **r = 0.97**, p < 0.0001 |
| External validation (tissue classes) | r = 0.95. The **4-sequence model's predictions, refined by hand, were used as ground truth**, because they looked better than the semi-automatic hand labels. |

## 5. Limitations the authors state
- A single architecture (nnU-Net). Others might do better.
- BraTS training data is pre-operative only, and post-operative evaluation was limited.
- **Our observations:**
  - The external tissue-class "ground truth" was derived from the model itself (circular).
  - **Absent sequences only**: no degraded-but-present sequences, no swaps, no uncertainty or failure detection.
  - n = 50 external cases.

## 6. Key terms
- **Sequence completeness:** which of T1, T1CE, T2 and FLAIR were acquired.
- **Stealth study:** a single volumetric T1CE acquired for neuronavigation before surgery.
- **Super-resolution:** reconstructing thin-slice isotropic images from thick-slice acquisitions.

## 7. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-A.
  - `RRD.md` §25 (absent-sequence reference; requirement DG-10).
  - `implementation.md` line 214.
  - `medical_research.md` §1, §4.3, §5, §6.1, **§6.2 (structured entry)**, §7, §8 and §9.
- **Numbers verified against the paper:**
  - ✔ WT Dice 0.907 (single) to 0.945 (full).
  - ✔ Tissue components 0.701–0.891.
  - ✔ ET volume R² 0.95–0.97 without contrast.
  - ✔ 50 real-world cases.
- **⚠ Two corrections needed in our documents:**
  1. **`draft.md` §II-A says "Ruffle et al. [27] evaluated a single nnU-Net-derived model across all 15 possible sequence subsets".** **This is wrong.** The paper states "We trained all possible combinations of the MRI sequences … as **separate models** … This approach comprised 30 different models in total." Suggested fix: "trained a separate nnU-Net for each of the 15 possible sequence subsets on BraTS 2021 …"
  2. **`medical_research.md` §1 says "absent sequences can be handled by sequence-dropout training [27][28]".** [27] did **not** use sequence dropout. It trained one dedicated model per subset. Only [28] uses (targeted) dropout. Suggested fix: "absent sequences can be handled by dedicated per-subset models [27] or sequence-dropout training [28]."
- **Arguments it supports:**
  - "Which sequences are necessary" is already answered, so do not repeat it (`medical_research.md` §6.2 ✔).
  - The prevalence of motion artefact (7.5% outpatient, 29.4% inpatient) motivates the **motion-ghosting degradation family**.
  - **ET can partly be inferred without contrast** (Dice about 0.76–0.79). This matters for interpreting our **"contrast absent" condition (T1ce replaced by T1)**. A model *trained* without contrast can still find ET, but our M0 was trained *with* contrast and is then fed T1 in place of T1ce, which is a different (silent) failure. State this distinction explicitly.
  - The authors' choice of **default nnU-Net** with **default augmentation (noise, blur)** fits with our point in [6]: nnU-Net's defaults already include mild degradation augmentation.
