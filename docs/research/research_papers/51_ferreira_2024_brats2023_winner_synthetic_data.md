# How we won BraTS 2023 Adult Glioma challenge? Just faking it! Enhanced Synthetic Data Augmentation and Model Ensemble for brain tumour segmentation

| | |
|---|---|
| **Our reference no.** | [51] |
| **Authors** | André Ferreira, Naida Solak, Jianning Li, Philipp Dammann, Jens Kleesiek, Victor Alves, Jan Egger (University of Minho; IKIM / University Hospital Essen and others) |
| **Venue** | *arXiv:2402.17317* (v2, Jul 2024); BraTS 2023 challenge paper. **Preprint.** |
| **Link** | [arXiv](https://arxiv.org/abs/2402.17317) |
| **Status in our docs** | V-web (preprint). Our docs use it "for the lesion-wise metric and FP-penalty description". |
| **What these notes are based on** | Full arXiv v2 text |

---

## 1. In one paragraph

This is the **BraTS 2023 Adult Glioma (Task 1) winner**. It tackles data scarcity with **unconventional data augmentation**:
1. **GliGAN**, a GAN with a Swin UNETR generator that **synthesises tumours and inserts them into healthy brain regions** (with random-label and real-label variants).
2. **Registration-based augmentation**, which creates new samples by registering cases.

Three architectures are trained on each augmented dataset: **standard nnU-Net**, **Swin UNETR**, and **the BraTS 2021 winner's extended nnU-Net** ([8]). The resulting 9 models × 5 folds = 45 checkpoints are **averaged** into an ensemble. The paper also explains **BraTS 2023's new lesion-wise evaluation** and the classic **false-positive penalty** for empty labels. Best validation scores (new lesion-wise metric): **WT 0.9005, TC 0.8673, ET 0.8509** Dice.

## 2. Data
- BraTS 2023 Task 1 (adult glioma): 1,470 patients, of which **1,251 labelled** (the same training cohort as BraTS 2021) and **219 validation** cases without public labels. The 2023 test set "contains many more routine clinical mpMRI scans".
- Hardware: 6 × RTX 6000 (48 GB).

## 3. Evaluation conventions explained in the paper (the reason we cite it)
- **Legacy BraTS convention (2017–2022):** "In situations where the baseline data does not have a specific label, false positives are strongly penalised by assigning the worst possible value for each metric (**DSC 0 and HD95 374**) and the best possible result when the model outputs an empty label (**DSC 1 and HD95 0**)." BraTS 2020 used 373.13 ([7]).
- **New BraTS 2023 metrics: lesion-wise Dice and lesion-wise HD95.** "The evaluation is done at the lesion level rather than at the scan level … for each case, the DSC and HD95 are calculated for each lesion and averaged per patient. Thus, the results are **heavily penalised by the segmentation of non-existent tumours (FP) and the lack of segmentation (FN).**"
- **Consequence:** threshold post-processing that removes small predicted components becomes important. The authors tuned per-region minimum-size thresholds and found that the **validation set needed larger thresholds** than the training set (final WT 250 / TC 150 / ET 100 voxels).
- **Model selection:** used a re-implementation of the BraTS "rank then aggregate" ranking, not raw mean Dice (as [7] did).

## 4. Results
### Training-set CV (legacy vs new metric, mean of WT/TC/ET)
| Solution | Legacy Dice mean | **Lesion-wise Dice mean** |
|---|---|---|
| nnU-Net + GliGAN data | 0.9142 | 0.8395 |
| Swin UNETR + GliGAN data | 0.9104 | 0.8133 |
| Ensemble of all 45 checkpoints | **0.9174** | **0.8598** |

**Lesion-wise scores are about 6–10 points lower than legacy scores** for the same predictions, because FP and FN lesions are penalised.

### Validation (legacy metric, final ensemble) vs previous winners
| Solution | ET | TC | WT | HD95 ET / TC / WT |
|---|---|---|---|---|
| **Ferreira (All)** | 0.8464 | 0.8769 | 0.9294 | 17.81 / 11.12 / 4.26 |
| 2022 winner | 0.8438 | 0.8753 | 0.9271 | 17.50 / 7.53 / 3.60 |
| 2021 winner ([8]) | 0.8451 | 0.8781 | 0.9275 | 20.73 / 7.62 / 3.47 |

The legacy scores are almost identical to the earlier winners.

### Validation (new lesion-wise metric)
**WT 0.9005, TC 0.8673, ET 0.8509** Dice; HD95 14.94 / 14.47 / 17.70 (thresholds 250 / 150 / 100).

### Qualitative
In the two worst validation cases, **ET was missed entirely** (ET Dice = 0), which the authors attribute to "**the quality of the acquired scans**". They propose generating more synthetic data based on such poor scans.

## 5. Limitations
- GliGAN can only generate 96³ tumours.
- Thresholds were tuned on the validation leaderboard.
- Heavy compute (45 checkpoints).
- **Our note:** the lesion-wise metric is described only briefly here. **The exact lesion-matching rules** (connected-component definition, any dilation used for matching, how unmatched lesions are scored) **are not specified in this paper.**

## 6. How our paper uses it
- **Where it is cited:**
  - `draft.md` §IV-C: "HD95 under the BraTS convention (a false positive against an empty reference is scored 374 mm rather than excluded, and both-empty is scored 0 mm) [51]; lesion-wise Dice and HD95 [51]".
  - `RRD.md` §25 ("HD95 374 convention; lesion-wise metrics").
  - `implementation.md` line 91 ("read that paper's methods section before implementing; implement what it actually says").
  - `medical_research.md` §3.3, §4.1, §4.3, §6.2 and §15.
- **Verified:**
  - ✔ FP against empty reference → DSC 0 and **HD95 374**; correct empty → DSC 1, HD95 0.
  - ✔ BraTS 2023 introduced lesion-wise Dice and HD95, which penalise FP and FN lesions.
- **⚠ Important for implementation (`implementation.md` line 91):** this paper **does not give an implementable specification** of lesion-wise metrics. It gives a one-paragraph description. To "implement what it actually says", **cite [51] for the convention but implement against the official BraTS 2023 evaluation definition** (the challenge's published metric description and evaluation code). The lesion-matching details (connectivity, dilation for matching, penalties for unmatched lesions) come from there. Otherwise our "lesion-wise" numbers may not match BraTS'. Add a unit test with multi-lesion synthetic volumes.
- **Other uses:**
  - **Legacy vs lesion-wise gap** (about 6–10 Dice points) shows why mixing the two conventions breaks comparability. Report both, clearly labelled.
  - Another failure attributed to **scan quality** (ET missed), to sit next to [8] and [29].
  - **The 33 no-ET cases in our test pool** fall under the FP-penalty rule. Our ET failure definition (any surviving ET prediction on a no-ET case counts as a failure) is consistent with this convention.
