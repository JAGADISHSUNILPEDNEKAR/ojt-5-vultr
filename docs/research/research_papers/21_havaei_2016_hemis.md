# HeMIS: Hetero-Modal Image Segmentation

| | |
|---|---|
| **Our reference no.** | [21] |
| **Authors** | Mohammad Havaei, Nicolas Guizard, Nicolas Chapados, Yoshua Bengio (Imagia; Université de Sherbrooke; Université de Montréal) |
| **Venue** | MICCAI 2016 (oral), LNCS 9901 |
| **DOI / link** | [10.1007/978-3-319-46723-8_54](https://doi.org/10.1007/978-3-319-46723-8_54) · [arXiv:1607.05194](https://arxiv.org/abs/1607.05194) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full arXiv v1 text |

---

## 1. In one paragraph

HeMIS is the **founding paper of the missing-modality line** in brain-tumour segmentation:

1. Each MRI modality goes through **its own small convolutional "back end"** into a shared latent space.
2. An **abstraction layer** fuses whatever modalities are present by taking the **mean and variance** of their feature maps. These statistics are defined for any number of inputs.
3. A shared "front end" produces the segmentation.

During training, modalities are **randomly dropped** (pseudo-curriculum). The model therefore works with **any subset** of the 4 BraTS sequences without imputation, and it degrades gracefully, unlike **mean-filling (zero-filling)** or MLP imputation.

## 2. Method
- **Back end (per modality):** 2 conv layers + ReLU, max-pool with stride 1. **2D slices** in this implementation.
- **Abstraction:** for each feature map, Ê = mean over the available modalities and Var = variance (0 if only one modality is present).
- **Front end:** concatenate [Ê, Var] → conv → softmax.
- **Training:** pixel-wise cross-entropy. **Pseudo-curriculum:** a few warm-up epochs with all modalities, then random modality dropping, with dropping 0 or 1 modality made most likely. Two-phase patch-balanced training (balanced patches first, then only the classifier with the true class distribution). SGD with Nesterov momentum, early stopping.
- **Pre-processing:** **bias-field correction**, z-score with 0.001-quantile truncation, co-registration to T1W, 1 mm isotropic.

## 3. Data
- **BRATS 2015:** 220 HGG + 54 LGG. Labels: necrosis, edema, non-enhancing, enhancing. Split 70/10/20.
- **BRATS 2013** Challenge and Leaderboard sets (online) for the full-modality comparison.
- **MS:** MSGC (20 training / 23 test cases) and a 300-patient multi-site RRMS cohort.

## 4. Results

### Full modalities (BRATS 2013, Dice %)
| Set | Method | Complete | Core | Enhancing |
|---|---|---|---|---|
| Leaderboard | Tustison (2013 winner) | 79 | 65 | 53 |
| Leaderboard | **HeMIS** | **83** | **67** | **57** |
| Challenge | Tustison | 87 | 78 | 74 |
| Challenge | **HeMIS** | **88** | 75 | 74 |

### Missing modalities (BRATS 2015 test split, Table 3; all 15 subsets)
Selected rows (Dice %, HeMIS / mean-fill / MLP imputation):
| Available | Complete | Core | Enhancing |
|---|---|---|---|
| All four | 83.15 / 82.43 / 82.43 | 72.5 / 71.46 / 71.46 | 75.37 / 72.08 / 72.08 |
| FLAIR + T1 + T1c (no T2) | 80.88 / 81.57 / 82.19 | 69.26 / 62.13 / 69.34 | 71.30 / 67.13 / 70.93 |
| **FLAIR + T1 + T2 (no T1c)** | 83.87 / 77.84 / 80.40 | 57.76 / 20.66 / 53.46 | **28.46 / 6.25 / 28.34** |
| T1 + T1c + T2 (no FLAIR) | 70.98 / 30.86 / 67.85 | 66.60 / 45.79 / 55.40 | 67.84 / 50.21 / 64.81 |
| T2 only | 58.48 / 2.70 / 61.50 | 40.18 / 4.00 / 37.32 | 20.31 / 6.25 / 18.62 |

- HeMIS wins most configurations: Core 14/15, Complete 10/15, Enhancing 9/15.
- **Mean-filling (zero-filling) a missing sequence into a network trained without dropout fails badly.** For example, with no T1c, ET Dice collapses to 6.25 and Core to 20.66.
- **FLAIR is the most important sequence for the complete tumour. T1c is the most important for core and enhancing.**
- Without T1c, ET is poor for every method (about 28%): **enhancement cannot be recovered without contrast**, at least by these models. Compare [29], which later predicts enhancement from non-contrast MRI.

## 5. Limitations
- 2D, a shallow network, and a pre-U-Net-era architecture. Absolute Dice values are low by modern standards.
- Absent modalities only. A **present but corrupted** modality is not considered.

## 6. Key terms
- **Hetero-modal:** the set of available modalities varies between instances.
- **Mean-filling / zero-filling:** replacing a missing modality with its mean, which is 0 after z-scoring. **This is exactly our "Absent = zero-filled" condition** (Table I in the draft).
- **Modality dropout:** randomly removing input modalities during training.

## 7. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-A: "Robustness to *absent* sequences has been studied since HeMIS's hetero-modal latent averaging [21]".
  - `RRD.md` §25 (the absent-modality landscape, "saturated").
  - `medical_research.md` §5 (category 9, foundation of the line), §6.1 and §7 (saturated).
- **Directly relevant findings for our paper:**
  1. **Zero-filling a missing sequence into a standard network is catastrophic** (mean-fill column). Our M0 under "Absent" conditions is exactly this set-up, so HeMIS **predicts the direction of our H1 result for absent sequences**. Cite it when reporting M0's absent-sequence collapse.
  2. **HeMIS's random modality dropping is the ancestor of sequence dropout** (our M1, following [28]).
  3. **The sequence-importance pattern** (FLAIR → complete tumour; T1c → core and enhancing) is the prior for H1's per-sequence sensitivity pattern.
- **Caution:** HeMIS applies **bias-field correction** in pre-processing. BraTS data is not N4-corrected (see [2]). This is not relevant to our pipeline beyond noting it.
