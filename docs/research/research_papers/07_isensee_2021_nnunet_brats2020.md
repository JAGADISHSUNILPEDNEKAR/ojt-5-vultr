# nnU-Net for Brain Tumor Segmentation

| | |
|---|---|
| **Our reference no.** | [7] |
| **Authors** | Fabian Isensee, Paul F. Jäger, Peter M. Full, Philipp Vollmuth (née Kickingereder), Klaus H. Maier-Hein (DKFZ; Heidelberg University Hospital) |
| **Venue** | BrainLes 2020 (MICCAI workshop), LNCS 12659, 2021 |
| **Link** | [arXiv:2011.00848](https://arxiv.org/abs/2011.00848) (Springer DOI still to be confirmed, per our §30) |
| **Status in our docs** | V-web (numbers from the abstract) |
| **What these notes are based on** | Full arXiv v1 text |

---

## 1. In one paragraph

The nnU-Net authors applied their framework to **BraTS 2020** (369 training and 125 validation cases) and then added BraTS-specific changes:

- **Region-based training:** sigmoid outputs for WT, TC and ET instead of a softmax over labels.
- **Post-processing that removes small ET**, tuned to the BraTS ranking scheme.
- **More aggressive augmentation**, including elastic deformation.
- **Batch normalisation** in place of instance normalisation.
- **Batch Dice.**
- Batch size 5.

They also re-implemented the BraTS "rank-then-aggregate" ranking for model selection. A 25-model ensemble **won BraTS 2020** with test Dice **WT 88.95 / TC 85.06 / ET 82.03** and HD95 **8.50 / 17.34 / 17.81 mm**.

## 2. Baseline nnU-Net configuration on BraTS
- Z-score inside the brain; non-brain voxels stay at 0.
- 3D U-Net, **patch 128³, batch 2**, 5 downsamplings giving a 4³ bottleneck, 32 → 320 features, LeakyReLU, InstanceNorm, deep supervision.
- Loss: Dice + CE on the three labels (edema, necrosis/non-enhancing, enhancing).
- SGD with Nesterov momentum 0.99, lr 0.01, poly decay, **1000 epochs × 250 iterations**.

Our M0 is very close to this, minus deep supervision and with far less training (see [6]).

## 3. BraTS-specific changes
| Change | What it is |
|---|---|
| **R: region-based training** | Softmax replaced by **sigmoid**. The targets are the overlapping regions WT, TC and ET, and CE becomes **binary** CE per region. Many earlier BraTS winners did this. |
| **Post-processing** | If predicted ET volume is below a threshold, **replace ET with necrosis**. The threshold is tuned on CV by mean Dice and by the BraTS ranking. |
| **DA: more aggressive augmentation** | Rotation/scaling probability 0.2 → 0.3; scale range (0.85, 1.25) → (0.65, 1.6); per-axis scaling; **elastic deformation p = 0.3**; additive brightness p = 0.3; stronger gamma. DA*: brightness applied per modality with p = 0.5. |
| **BN** | Batch normalisation instead of instance normalisation. In the M&Ms challenge, aggressive augmentation together with BN helped close a **domain gap** to other scanners. |
| **BD: batch Dice** | Dice computed over the whole batch rather than per sample. This regularises against large gradients from small, possibly mislabelled structures. |
| **BL\*** | Batch size 5 instead of 2. This turned out **worse** on every ranking. |

## 4. Why the BraTS evaluation of empty ET matters (key methodological point)
- If the reference has **no ET** and the model predicts any ET voxel, BraTS assigns **Dice 0 and HD95 373.13**. A correct empty prediction gets Dice 1 and HD95 0.
- So for cases without ET, the ET result is **binary**: every team ties for first or ties for last.
- These 373.13 outliers **dominate mean HD95**. On the final validation submission, the **90th percentile of ET HD95 was only 11.32 mm**, yet mean ET HD95 was 23.50 mm.
- The ranking is "rank then aggregate" (6 ranks per case: 3 regions × 2 metrics), so mean Dice and HD95 are **not a reliable surrogate** for rank. The authors therefore built an internal BraTS-like ranking for model selection.
- The authors **recommend omitting the ET-removal post-processing in clinical use**, because BraTS evaluation rewards deleting small ET lesions that might matter clinically.

## 5. Results

### Training-set 5-fold CV (Dice, n = 369)
| Model | WT | TC | ET | Mean |
|---|---|---|---|---|
| BL (baseline) | 91.60 | 87.23 | 80.83 | 86.55 |
| BL\*+R | 91.75 | 87.24 | 82.21 | 86.73 |
| BL\*+R+DA | 91.87 | 87.97 | 81.37 | **87.07** |

On CV, the **baseline is very close to all the modified versions** (the means span about 0.5 points).

### Validation set (5-fold ensemble, online platform)
| Model | WT | TC | ET | ET HD95 |
|---|---|---|---|---|
| BL | 90.60 | 84.26 | 77.67 | 35.10 |
| BL\*+R+DA\*+BN | 91.18 | **85.71** | 79.85 | 26.41 |
| Final 25-model ensemble | 91.24 | 85.06 | 79.89 | 23.50 |

**Model rankings changed sharply between training CV and validation.** The DA\* models ranked 6th and 7th on CV but 1st and 2nd on validation. The authors chose to trust the validation set.

### Test set (BraTS 2020, provided by the organisers)
| | ET | WT | TC |
|---|---|---|---|
| Mean Dice | **82.03** | **88.95** | **85.06** |
| Median Dice | 86.27 | 92.73 | 92.98 |
| Mean HD95 (mm) | 17.81 | 8.50 | 17.34 |
| Median HD95 (mm) | 1.41 | 2.64 | 2.00 |
| SD of Dice | 19.71 | 13.23 | 24.02 |

Mean and median differ hugely, so a few failed cases dominate the mean. This is the same lesson we draw for worst-decile reporting.

## 6. Limitations the authors state
- Only a few modifications were tested, without enough experimental validation, so they **cannot pinpoint which change helped**. Some may have hurt; batch size 5 clearly did.
- The **TC label is ambiguous** (the non-enhancing part of "necrosis/non-enhancing" is subjective, especially in LGG). The worst validation case had low TC Dice despite a visually plausible segmentation.
- **Test Dice is often lower than training and validation Dice in BraTS**, which suggests a **domain gap** between the test set and the training/validation sets.

## 7. Key terms
- **Region-based training:** predicting the overlapping regions WT, TC and ET with sigmoids instead of mutually exclusive classes.
- **"Rank then aggregate" vs "aggregate then rank":** BraTS ranks per case, then averages the ranks.
- **Batch Dice vs sample Dice.**
- **HD95 = 373.13:** the BraTS 2020 penalty for a false-positive ET when the reference is empty. BraTS 2023 lesion-wise metrics use **374** (see [51]).

## 8. How our paper uses it
- **Where it is cited:**
  - `draft.md` §I and §III-D: **B2 = region-based variant of M0** "isolating a known nnU-Net-recipe component [7]".
  - `RRD.md` §25.
  - `medical_research.md` §4.1 (winner's numbers), §6.1, §6.2, §9 and §15.
- **Claims it supports:**
  1. ✔ BraTS 2020 winner, test Dice 88.95 / 85.06 / 82.03 (Table 4).
  2. ✔ Region-based training is an established BraTS improvement. **Be precise about the size of the effect:** on CV, BL\*+R vs BL\* improves ET by +2.0 Dice (82.21 vs 80.18) and leaves WT and TC roughly unchanged. On validation the gain is about +1 ET Dice point. Do not overstate it.
  3. ✔ The aggressive augmentation in this paper **does** include elastic deformation (p = 0.3). So the `medical_research.md` §9 phrase "nnU-Net: elastic, …" is true for **[7]'s DA variant**, not for [6]'s defaults.
- **Methodological lessons that directly affect our paper:**
  - **HD95 and empty ET.** Our protocol (draft §IV-C) uses 374 for a false positive against an empty reference, following [51]. This paper documents the earlier **373.13** convention and shows how such outliers dominate mean HD95. Cite it to justify also reporting **median HD95** or percentiles.
  - **Our 33 no-ET cases** fall under exactly this binary regime. Our ET failure definition (any surviving ET prediction on a no-ET case counts as a failure) mirrors the BraTS logic.
  - **Do not use ET-removal post-processing** in our pipeline. The authors themselves advise against it clinically.
  - The authors' remark about a **test-set domain gap**, and their observation that augmentation plus BN helps close scanner gaps, is relevant background for M2 and M3 (degradation augmentation as a robustness intervention).
