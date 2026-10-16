# Extending nn-UNet for brain tumor segmentation

| | |
|---|---|
| **Our reference no.** | [8] |
| **Authors** | Huan Minh Luu, Sung-Hong Park (MRI Lab, KAIST) |
| **Venue** | BrainLes 2021 (MICCAI workshop), LNCS, 2022 |
| **Link** | [arXiv:2112.04653](https://arxiv.org/abs/2112.04653) · code: [github.com/rixez/Brats21](https://github.com/rixez/Brats21) (Springer DOI still to be confirmed, per our §30) |
| **Status in our docs** | V-web (Table 2 values read from the PDF) |
| **What these notes are based on** | Full arXiv v1 text |

---

## 1. In one paragraph

This is the **BraTS 2021 winning entry**. It starts from the BraTS 2020 winner (nnU-Net with region-based training, [7]) and tries three changes:

- A **larger, asymmetric encoder** (encoder filters doubled, cap raised to 512).
- **Group normalisation** instead of batch normalisation.
- **Axial attention** in the decoder.

The changes gave only a **"minor yet consistent improvement"** over the baseline. The best submission (large U-Net + GroupNorm) reached validation Dice **ET 84.51 / TC 87.81 / WT 92.75** and won the final test ranking. The paper's most useful content for us is its failure analysis. **Most poorly segmented cases had artifacts or quality problems in one of the input contrasts**, and the authors call for "more meaningful data augmentation to cover these edge cases".

## 2. Data
- BraTS 2021: 2,000 patients. **1,251 labelled training** cases, 219 validation (public leaderboard), and **530** test cases (private leaderboard).
  - Note: Baid et al. [3] give 570 test cases. The papers disagree.
- Four contrasts (T1, T1Gd, T2, T2-FLAIR), 240×240×155, 1 mm³, skull-stripped and co-registered.
- Pre-processing: crop to non-zero voxels, then z-score normalisation.

## 3. Models
| Model | Description |
|---|---|
| **BL** | nnU-Net baseline from [7]: 3D U-Net with 128³ patches, region-based sigmoid outputs (ET, TC, WT), deep supervision, filters 32 → 320, BatchNorm, batch size 5 |
| **BL + L** | Asymmetric larger encoder (encoder filters doubled, max 512), batch 2. **Trained on all training data, so its CV numbers are invalid.** |
| **BL + GN** | GroupNorm (32 groups) instead of BN, batch 2 |
| **BL + AA** | Axial attention on the upsampled features at the 4 lower decoder resolutions |
| **BL + L + GN** | Large encoder + GroupNorm (**final submission**) |

**Training (all models)** followed nnU-Net:
- 5-fold CV.
- Augmentation: rotation, scaling, **elastic deformation**, additive brightness, gamma.
- Loss: BCE + **batch Dice**, with deep supervision.
- SGD with Nesterov momentum 0.99, lr 0.01 with poly decay, **1000 epochs × 250 minibatches**.
- Hardware: RTX 3090 (24 GB).
- **Post-processing:** ET relabelled as necrosis **if fewer than 200 ET voxels** are predicted.

## 4. Results

### 5-fold CV Dice (Table 1)
| Model | ET | TC | WT | Avg |
|---|---|---|---|---|
| BL | 88.37 | 92.06 | 93.78 | 91.40 |
| BL + L* | 89.82 | 94.03 | 94.58 | 92.81 |
| BL + GN | 88.17 | 92.11 | 93.66 | 91.30 |
| BL + AA | 87.23 | 91.88 | 93.21 | 90.77 |
| BL + L + GN | 88.23 | 92.35 | 93.83 | 91.47 |

\*Invalid comparison: trained on the full training set.

### Validation leaderboard (online platform; 5-fold ensembles plus ET post-processing) (Table 2)
| Model | Dice ET | Dice TC | Dice WT | HD95 ET | HD95 TC | HD95 WT |
|---|---|---|---|---|---|---|
| BL | 83.73 | 87.45 | 92.63 | 22.44 | 10.56 | 3.55 |
| BL + GN | 84.09 | 87.85 | 92.77 | 22.41 | 9.20 | 3.42 |
| **BL + L + GN** | **84.51** | **87.81** | **92.75** | **20.73** | **7.62** | **3.47** |

- **Axial attention did not help**, despite much higher compute. GroupNorm alone did not help on CV. The gains are within about 1 Dice point.
- The model **won first place** on the unseen test data.
- The authors note that last year's pretrained nnU-Net models still did well on this year's validation data.

## 5. Failure analysis (the part most relevant to us)
- **Good case:** BraTS2021_00174, with ET 97.78 / TC 98.93 / WT 98.66. The authors attribute this to well-defined contrasts.
- **Bad case:** **BraTS2021_01784**, with **ET 0 / TC 2.76 / WT 92.77**. In the authors' words, "the T1 and T1-GD contrasts do not show clear delineation of the tumor and even have **visible artifacts and blurring**." So WT (which relies mostly on FLAIR and T2) survived, while ET and TC (which rely on T1/T1Gd) collapsed.
- "**Most of the cases with inaccurate segmentation are similar** to the case shown in Fig. 4, **with artifacts or quality issue in one of the contrasts**."
- The authors' conclusion: data integrity should be considered when developing networks, "either through more diverse data acquisition or **more meaningful data augmentation to cover these edge cases**."
- The other bad cases come from the ET-removal post-processing. On BraTS 2021 it improved ET Dice slightly but **worsened ET HD95 significantly**, because there are more scans with small ET.

## 6. Limitations
- A short challenge paper. The CV comparison is partly invalid (BL + L). No statistical tests.
- The failure analysis is qualitative (2 example cases).

## 7. How our paper uses it
- **Where it is cited:**
  - `draft.md` §I.
  - `RRD.md` §25 ("gain magnitudes; artifact failure case").
  - `medical_research.md` §4.1, §4.3, §6.1, §6.2 and **§7 Gap A evidence**.
- **Claims it supports (all verified against the PDF):**
  1. ✔ BraTS 2021 winner; validation Dice WT 92.75 / TC 87.81 / ET 84.51; HD95 3.47 / 7.62 / 20.73 (Table 2).
  2. ✔ The quote "minor yet consistent improvement across all metrics when compared to the baseline model" is in the paper.
  3. ✔ **Gap A evidence:** the authors attribute a failure to "artifacts and blurring" in T1/T1-Gd and call for "more meaningful data augmentation to cover these edge cases". This is the **strongest real-world motivation in the literature** for our per-sequence degradation benchmark (RQ1) and for degradation augmentation (M2/M3). Quote it in the Introduction.
  4. ✔ The ET→NCR post-processing threshold of **200 voxels** is the "hand-tuned trick" mentioned in `medical_research.md` §4.3.
- **Notes:**
  - The failure case is on the BraTS 2021 *validation* set, which we do not have labels for. It is anecdotal (one case), so phrase it as motivation, not evidence.
  - The **pattern** in the bad case (WT fine, ET/TC destroyed when T1/T1Gd are degraded) is exactly what our H1 per-sequence hypothesis should predict. If our results show T1ce degradation hurting ET most, cite this paper as consistent qualitative evidence.
  - The paper uses the BN-based baseline from [7], **not** InstanceNorm. When describing "the nnU-Net baseline" for BraTS, note that the BraTS-winning variants changed the normalisation.
