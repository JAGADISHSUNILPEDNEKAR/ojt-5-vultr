# BMDS-Net: Deployment-aware multi-modal brain tumor segmentation with adaptive fusion, decoder regularization, and Bayesian calibration

| | |
|---|---|
| **Our reference no.** | [53] |
| **Authors** | Yan Zhou\*, Suncheng Xiang\*, Zhen Huang, Yue Ouyang, Yingqiu Li, Zehua Wang† (Changsha University of Science and Technology; Shanghai Jiao Tong University) |
| **Venue** | *arXiv:2601.17504* (v2, 10 Aug 2026). **Preprint**, under review at *ACM Transactions on Computing for Healthcare*. |
| **Link** | [arXiv](https://arxiv.org/abs/2601.17504) · code: [github.com/RyanZhou168/BMDS-Net](https://github.com/RyanZhou168/BMDS-Net) |
| **Status in our docs** | V-web (preprint); "split unclear" |
| **What these notes are based on** | Full arXiv v2 text |

---

## 1. In one paragraph

BMDS-Net is a **two-stage Swin UNETR** framework aimed at clinical deployment. It targets three issues: **missing sequences, boundary errors and over-confident predictions**.

- **Stage 1 (deterministic):**
  - **MMCF**, a zero-initialised multimodal contextual-fusion branch that modulates each sequence's contribution.
  - **Residual-gated deep decoder supervision (DDS)** with a BoundaryFocalDice loss, to regularise boundary reconstruction.
- **Stage 2:** only the **final convolution is replaced by a Bayesian layer** and fine-tuned, giving Monte Carlo uncertainty cheaply.

On BraTS 2021 it reports **Dice WT 0.9293 / TC 0.9098 / ET 0.8675** and **HD95 2.27 / 2.22 / 3.27 mm**. Its **ECE of 0.0037** is close to a 3-model ensemble (0.0035) at about 1.2× instead of 3× training cost.

## 2. Data and protocol
- **BraTS 2021 (1,251 cases)**, split **80% train (1,000) / 15% validation (188) / 5% held-out test (63)**, stratified by tumour volume.
- **"Unless otherwise stated, reported comparisons, configuration analyses, robustness tests, and calibration analyses refer to the BraTS 2021 validation cohort."** So **the headline numbers are on the 188-case validation split, not the 63-case held-out test split.**
- A BraTS 2020 cohort (294 train / 74 validation) was used to check that the ranking of internal configurations holds.
- **Training:** MONAI; 128³ crops; rotation, elastic and intensity augmentation; AdamW with cosine warm restarts (lr 1e-4); 150 epochs (stage 1) + 30 epochs (Bayesian stage 2); RTX 3090.
- **Calibration:** ECE (15 bins) **pooled over voxel–channel predictions across validation cases** (excluding background), and NLL.
- **Robustness tests:** single-modality removal at test time (models trained on complete inputs), and additive Gaussian noise (σ = 0.1).

## 3. Results
| Item | Value |
|---|---|
| Dice WT / TC / ET | **0.9293 / 0.9098 / 0.8675** (validation split) |
| HD95 WT / TC / ET | **2.27 / 2.22 / 3.27 mm** |
| Compared with Swin UNETR | Dice WT +0.14%, ET +0.46%; HD95 TC 2.39 → 2.22, ET 3.84 → 3.27 |
| Compared with nnU-Net | **nnU-Net had higher TC Dice (0.9193 vs 0.9098)**. Some baseline numbers were taken from other benchmarking papers. |
| Parameters | 63.27 M (vs 61.99 M for Swin UNETR) |
| **Calibration (Table 7)** | Deterministic Swin UNETR ECE 0.0152 / NLL 0.0421; **deep ensemble (N = 3): 0.0035 / 0.0210 at 3× cost**; **BMDS-Net Bayesian: 0.0037 / 0.0218 at ≈ 1.2× cost** |
| Missing modality | The full configuration was most robust under each single-modality removal. **Missing T2 was catastrophic for all models (Dice about 0.36–0.39).** |
| **Gaussian noise (σ = 0.1)** | "**produced no measurable degradation**" |

## 4. Limitations the authors state
- Post-operative cavities confused with necrotic core.
- **Missing T2 causes irrecoverable loss.**
- Only BraTS cohorts (shared annotation conventions). Transport to other institutions is untested.
- Bayesian inference needs 20 MC passes (20× latency).
- **Missing-modality robustness was tested only on models trained with complete inputs. "Explicit modality dropout augmentation could further improve robustness"** (not done).

## 5. Our critical notes
- The headline metrics come from the **validation split** (188 cases), which was probably also used for selection. A 63-case held-out test split exists, but the main tables do not use it. This is the same selection-contamination issue our own `medical_research.md` §3.4 warns about.
- **Pooled voxel-level ECE across cases** is the aggregation pitfall described in [38]. The very small ECE values (about 0.003–0.015) are dominated by easy voxels.
- **σ = 0.1 noise had no effect.** Our noise family goes up to 0.20 × brain SD, applied per sequence and before normalisation. Its milder levels may likewise show little effect, which is worth anticipating in the H1 discussion.

## 6. How our paper uses it
- **Where it is cited:** `medical_research.md` §6.1 (row: "Zhou [53] | arXiv | BraTS 2021 (1,251) | Swin UNETR + Bayesian | Fusion + calibration | 0.9293 / 0.9098 / 0.8675 | 2.27 / 2.22 / 3.27 | NR | Preprint; split unclear").
- **Not cited in `draft.md` or `RRD.md`.**
- **Verified:** ✔ all numbers in the §6.1 row match the abstract and Table 1.
- **Resolve "split unclear":** 80 / 15 / 5 split, with reported results on the **15% validation split**. Update the row to "internal 15% validation split (n = 188)".
- **Possible uses:**
  1. Another paper finding that **missing T2 (not only FLAIR) can be catastrophic** for a model trained on full inputs. This contrasts with [28], where FLAIR was the critical sequence for WT. **Which sequence matters can depend on the model and training**, which supports measuring per-sequence sensitivity rather than assuming it (our H1).
  2. **Calibration–cost comparison:** a 3-model ensemble calibrates well (ECE 0.0035). This supports our 3-seed ensemble choice ([32] recommends M ≥ 5).
  3. Its own limitation note ("explicit modality dropout augmentation could further improve robustness") is another paper pointing at the intervention we test (M1/M3).
