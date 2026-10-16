# Reliability analysis for BraTS-GoAT segmentation: a controlled robustness study of deep-ensemble uncertainty

| | |
|---|---|
| **Our reference no.** | [34] (**the closest prior work** to our detection question, with [28]) |
| **Authors** | Riya Deepak Shet, Chenxi Liang, Le Zhang (University of Birmingham; South-Central Minzu University, Wuhan) |
| **Venue** | *arXiv:2608.13223* (v2, 26 Aug 2026). **Preprint**, not peer-reviewed. |
| **Link** | [arXiv](https://arxiv.org/abs/2608.13223) · code: github.com/riyashet-hds/brats-goat-reliability |
| **Status in our docs** | V-web (preprint) |
| **What these notes are based on** | Full arXiv v2 text |

---

## 1. In one paragraph

On the **BraTS-GoAT 2026 generalisability task (1,351 training cases)**, the authors trained an **nnU-Net ResEnc-L** 5-fold baseline and a **3-seed deep ensemble**. They ask whether the model's uncertainty "**knows when it is wrong**":

- **In-distribution**, the ensemble improves on the single model only slightly, mostly in calibration (ECE about −0.01).
- **Under graded synthetic corruptions** (Gaussian noise, bias field, blur, gamma) **applied to all four sequences**, the **single model's confidence stays almost flat** while its accuracy and calibration worsen. They call this the "**silent-failure signature**". **Ensemble disagreement rises steeply**: about **+23% under severe bias field** and **+31% under severe blur**, several times the single model's response.
- On the official validation leaderboard, the 5-fold ensemble scored **WT 0.875 / TC 0.814 / ET 0.782**, a gap of 0.05–0.095 below internal CV.

## 2. Data
- **BraTS-GoAT Task 3** (generalisability across tumour populations): **1,351 labelled cases**, four sequences, 240×240×155, 1 mm³, distributed through MedPerf. **33 cases (2.4%) have no ET.**
- Official **validation set: 451 cases**, scored on the leaderboard.
- GoAT rules: training only on the provided data, from scratch, with no pre-trained weights. Per-case cohort labels are **anonymised**, so tumour-type subgroups cannot be analysed.

## 3. Models
| Model | Details |
|---|---|
| Cross-validated single model | nnU-Net v2.8.0 **ResEnc-L 3d_fullres**, 6 stages, 32 → 320 features, patch 160×192×160, batch 3, **1000 epochs/fold (≈ 29 h per fold on an A100)**, SGD with Nesterov momentum 0.99, poly lr from 1e-2, Dice + CE with deep supervision, z-score in the brain mask, **no post-processing**. Pooled held-out folds give one prediction per case. |
| 5-fold ensemble | Average of the 5 fold models (leaderboard submission only; members' training sets overlap) |
| **3-seed deep ensemble** | 3 nnU-Nets on **one fixed split** with different seeds, evaluated on that split's **271 held-out cases**. Compared with the split-0 single model. **3 members for compute reasons.** |

## 4. Uncertainty signals and metrics
- Region probabilities from the 4-class softmax: P(WT) = 1 − P(bg); P(TC) = P(NCR) + P(ET); P(ET).
- **Single-model confidence:** max-softmax c(v), with uncertainty 1 − c(v).
- **Ensemble disagreement:** **variance of the K = 3 members' probabilities** about their mean, D(v). It is small in absolute terms, so it is reported as a **relative change** from the clean condition.
- **Metrics:** Dice, HD95, NSD; **ECE** (15 bins); **AUROC of uncertainty vs per-voxel error**; **AURC**.
- All reliability metrics are computed on a **per-region "relevant mask"** (union of prediction and reference, dilated twice), **aggregated per case, then averaged**. This avoids background dilution and a Simpson's-paradox inversion of AUROC across cases.

## 5. Controlled robustness study (corruption parameters)
| Corruption | Severity levels |
|---|---|
| Additive Gaussian noise | σ = **0.05, 0.10, 0.20 × each channel's brain-intensity SD** |
| Multiplicative bias field | **Peak fractional swing 0.3, 0.5, 0.8** |
| Isotropic Gaussian blur | σ = **0.5, 0.75, 1.0 voxels** |
| Gamma remap | Exponents **0.8 and 1.25** (categorical, not ordinal) |

- 12 conditions in total, including clean.
- **Applied to all four modalities, inside the brain mask, before nnU-Net normalisation.**
- **One fixed random realisation per condition**, applied to every case.
- Run on the 271 held-out cases. Severity was capped by visual inspection.

## 6. Results

### Cross-validated single model (all 1,351 cases; mean, median in brackets)
| Region | Dice | HD95 (mm) | NSD |
|---|---|---|---|
| WT | 0.925 (0.958) | 6.45 (1.73) | 0.858 |
| TC | 0.909 (0.964) | 6.29 (1.17) | 0.865 |
| ET | 0.869 (0.936) | **10.73** (1.00) | 0.891 |
| ET, present-only (1,318 cases) | 0.880 | **5.62** | 0.903 |

**The 33 no-ET cases, where the model hallucinates small ET, drive most of the ET boundary error.**

### Calibration and error detection (single model)
- **Over-confident** in every region: per-case ECE 0.070 / 0.076 / 0.080 (WT / TC / ET).
- Voxel-error AUROC 0.875 / 0.872 / 0.857; AURC ≈ 0.03–0.04.

### 3-seed ensemble vs single model (271 cases; paired Wilcoxon)
- Dice +0.003 to +0.007; **ECE −0.010 to −0.011**; AUROC +0.004 to +0.009; AURC −0.002 to −0.004 (all p < 0.05).
- ET HD95 improved (13.59 → 12.14 mm), but **TC HD95 got worse** (3.14 → 4.27 mm).

### Under synthetic shift
- **Dice degrades gracefully**: severe bias field 0.900 → 0.882. Blur also hurts. Noise and gamma barely register.
- **Single model:** mean uncertainty rises only **≈ 5%** under severe bias field, while **ECE rises ≈ 25%** (0.077 → 0.096).
- **3-seed disagreement:** **+23% (bias field)** and **+31% (blur)**. Sensitivity order: disagreement ≫ 3-seed confidence > single confidence.
- **Voxel-error AUROC dips slightly** (≈ 0.87 → 0.86). Disagreement's voxel-level error localisation **weakens** with severity.

### External leaderboard (BraTS-GoAT validation, 450 scored cases)
- **Dice WT 0.875 [0.856–0.892], TC 0.814 [0.789–0.838], ET 0.782 [0.753–0.809].**
- Mean HD95 17.1 / 25.0 / 40.0 mm against **medians of 2.2 / 2.0 / 1.4 mm**. Mean HD95 is unstable under resampling; the median is not.
- **Gap to internal CV: 0.050 / 0.095 / 0.087** Dice (not a sampling artefact). It is driven by **missed small satellite lesions**.

### Failure profile
- Under-detection of multifocal disease in 16–19% of cases.
- **Errors are dominated by omission** (false negatives per case 1.6–2.5) rather than hallucination (false positives 0.3–1.1). The model "misses tumour quietly".

## 7. Limitations the authors state
- **Synthetic corruptions are a proxy for real cohort shift.** The leaderboard only *corroborates* the trends.
- The 3-seed comparison uses one split. The gains are small.
- Disagreement is useful only as a relative rise, with no absolute threshold.
- Severity was capped by judgement, with one realisation per condition.
- **Not tested:** MC-dropout, TTA, real external cohorts.
- **Our observations:**
  - **Corruptions are applied to all four sequences at once**, never to a single sequence.
  - No missing, swapped or contrast-absent sequences.
  - No training-time intervention.
  - **Error detection is per-voxel AUROC aggregated per case**, not **case-level failure detection** (flagging whole cases with poor Dice).

## 8. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-A, §II-B and the **positioning paragraph** ("closest prior work").
  - `RRD.md` §25 ("closest prior work; noise and bias-field levels").
  - `implementation.md` (the paper a reviewer will reach for first).
  - `medical_research.md` §1, §5, §6.1, **§6.2**, §7 and §8.
- **Verified:**
  - ✔ A single nnU-Net vs a 3-seed ensemble under graded synthetic corruptions (noise, bias field, blur, gamma).
  - ✔ Single-model confidence stays flat.
  - ✔ Corruptions are whole-image (all sequences), not per-sequence.
  - ✔ No missing or wrong sequences.
  - ✔ No external real shift for the uncertainty analysis.
- **⚠ Precision fixes for our text:**
  1. `draft.md` §II-B and `medical_research.md` §6.2 say ensemble disagreement "rose **25–33%**". The **abstract** says "about a quarter to a third above the clean condition", but **the measured values are +23% (bias field) and +31% (blur)**. Prefer: "rose by about 23% under severe bias field and 31% under severe blur, while single-model confidence rose only about 5% [34]."
  2. **The disagreement measure is the variance of member probabilities**, not pairwise Dice. Our signal (3) uses **pairwise Dice** (following [33]). Say so, to make clear we are not duplicating their measure.
  3. "As accuracy fell": the Dice drop was **small** (0.900 → 0.882 for severe bias). Say this; it strengthens our framing that *small average drops can hide silent failures*.
- **Our Table I reuses their severity levels:** noise σ = 0.05 / 0.10 / 0.20 × brain SD and bias-field peak swing 0.3 / 0.5 / 0.8 match **exactly**. That is good for comparability. **State explicitly in §III-B that these levels follow [34]**, so a reviewer does not see it as unacknowledged borrowing. Our blur family differs: ×2/×3/×4 slice-direction downsampling (anisotropic low-res, motivated by 2D FLAIR acquisitions, see [26]) against their isotropic Gaussian σ 0.5–1.0.
- **Methodological lessons to copy:**
  - Compute calibration and voxel metrics on a **relevant mask** and aggregate **per case**.
  - Report **medians alongside means for HD95**, because means are dominated by the catastrophic tail (as also seen in [7]).
  - **The 33 no-ET cases matter.** They have the same 33 no-ET cases as our data (2.4%), and those cases drive ET HD95. Our draft already plans for this.
- **How to position against them** (the draft's positioning paragraph already does this; keep it):
  1. **Per-sequence** degradation rather than all four sequences at once.
  2. **Swaps and contrast-absent conditions** in addition to graded corruption.
  3. A **training-time intervention** (M1–M3) evaluated *jointly* with detection.
  4. **Case-level failure detection** with AURC and failure labels, rather than voxel-error AUROC.
  5. A **real external cohort** (BraTS-Africa) for the detection evaluation, not only synthetic shift.
