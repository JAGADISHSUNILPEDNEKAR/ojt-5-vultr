# RFNet: Region-aware Fusion Network for Incomplete Multi-modal Brain Tumor Segmentation

| | |
|---|---|
| **Our reference no.** | [22] |
| **Authors** | Yuhang Ding, Xin Yu, Yi Yang (Baidu Research; ReLER, University of Technology Sydney) |
| **Venue** | IEEE/CVF ICCV 2021, pp. 3975–3984 |
| **Link** | [CVF Open Access](https://openaccess.thecvf.com/content/ICCV2021/html/Ding_RFNet_Region-Aware_Fusion_Network_for_Incomplete_Multi-Modal_Brain_Tumor_Segmentation_ICCV_2021_paper.html) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full CVF open-access PDF |

---

## 1. In one paragraph

RFNet tackles **incomplete multi-modal** brain-tumour segmentation: segmenting WT, TC and ET when any subset of {FLAIR, T1c, T1, T2} may be missing. It is a 3D U-Net with **four modality-specific encoders** (late fusion) and two decoders:

- **D_fuse** uses a **Region-aware Fusion Module (RFM)** that learns soft region masks and weights each modality's features **per tumour region**, because modalities are sensitive to different regions (FLAIR for edema, T1c for enhancing).
- **D_sep** is a weight-shared **segmentation-based regulariser** that segments from each modality alone, forcing every encoder to stay discriminative. This counters "insufficient and unbalanced training" caused by missing data.

RFNet beat HeMIS, U-HVED and RobustSeg on all 15 modality combinations on BraTS 2020, 2018 and 2015.

## 2. Method details
- **Missing-modality simulation in training:** missing modal **features are set to zero** (δ_m masks), sampled over the 15 combinations.
- **RFM:** for each decoder stage, predicts region probability maps from the available features, then fuses modality features with region-specific weights.
- **Post-processing:** removes ET false alarms (when predicted ET is small, it is relabelled), which boosts ET.
- **Training:** 80³ random crops; rotation, intensity-shift and mirror augmentation; Adam with lr 2e-4 and poly decay; 300 epochs; batch 2. Background cropped, per-modality z-score inside the brain. Sliding-window inference with 50% overlap.

## 3. Data
| Dataset | Split used (train / val / test) |
|---|---|
| **BraTS 2020** (main) | 369 training cases split randomly into **219 / 50 / 100** |
| BraTS 2018 | 199 / 29 / 57, plus 3-fold CV with U-HVED's split lists |
| BraTS 2015 | 242 / 12 / 20 |

## 4. Results

### BraTS 2020, average Dice over all 15 modality subsets (Table 1)
| Method | Complete | Core | Enhancing |
|---|---|---|---|
| HeMIS | 75.10 | 65.45 | 47.73 |
| U-HVED | 81.24 | 67.19 | 48.55 |
| RobustSeg | 84.17 | 73.45 | 55.49 |
| **RFNet** | **86.98** | **78.23** | **61.47** |

- **Full modalities (all 4):** RFNet 91.11 / 85.21 / 78.00. HeMIS 85.19 / 78.58 / 71.49.
- **Single-modality rows** show the expected pattern. Without T1c, enhancing Dice stays low for every method (RFNet roughly 38–50%). With T1c, ET is about 75–78%.
- **Ablation:** baseline 83.20 / 71.72 / 53.73 → +RFM +Reg 86.98 / 78.23 / 59.05 → +post-processing ET 61.47.
  - Region-aware fusion beats modality-wise or channel-wise attention.
  - A segmentation regulariser beats a reconstruction regulariser.
- **BraTS 2015 (average):** 86.13 / 71.93 / 64.13 (with post-processing).
- **BraTS 2018 (average):** 85.67 / 76.53 / 57.12 (with post-processing).

## 5. Limitations
- Small custom test splits (100 / 57 / 20 cases).
- **Absent** modalities only. Missingness is simulated by zeroing features, not by real acquisition failures or degraded images.
- ET post-processing inflates ET Dice (the same issue as in [7]).

## 6. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-A: "… through region-aware fusion [22] …".
  - `RRD.md` §25 (absent-modality landscape, saturated).
  - `medical_research.md` §5 (categories 8 and 9), §6.1 ("Absent-modality only") and §9 (fusion modules for missing data).
- **Arguments it supports:**
  1. Missing-modality methods are mature and **evaluated only on absent inputs**. This is part of why we treat that category as saturated.
  2. **"Different modalities are sensitive to different tumour regions"** is the core assumption behind RFNet, and our H1 (per-sequence sensitivity) tests it under *degradation* rather than absence.
- **Note:** these methods need modality-specific encoders. Our approach keeps a single early-fusion U-Net and changes only the **training data** (dropout + degradation augmentation), which is simpler and keeps the architecture fixed.
