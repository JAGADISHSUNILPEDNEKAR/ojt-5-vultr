# SmaRT: Style-Modulated Robust Test-Time Adaptation for Cross-Domain Brain Tumor Segmentation in MRI

| | |
|---|---|
| **Our reference no.** | [54] |
| **Authors** | Yuanhan Wang\*, Yifei Chen\*, Shuo Jiang, Wenjing Yu, Mingxuan Liu, Beining Wu, Jinying Zong, Feiwei Qin†, Changmiao Wang, Qiyuan Tian† (Hangzhou Dianzi University; Tsinghua University; Shenzhen Research Institute of Big Data). Our §30 says "authors not verified"; **they are confirmed here from the PDF**. |
| **Venue** | *arXiv:2509.17925*, 2025 (**preprint**) |
| **Link** | [arXiv](https://arxiv.org/abs/2509.17925) · code: [github.com/baiyou1234/SmaRT](https://github.com/baiyou1234/SmaRT) |
| **Status in our docs** | V-web (title and abstract); authors unverified (**now verified**) |
| **What these notes are based on** | Full arXiv text |

---

## 1. In one paragraph

SmaRT is a **source-free test-time adaptation (TTA)** method for brain-tumour segmentation under strong domain shift. A model trained on **BraTS 2024 adult glioma** data is adapted, without the source data, to **Sub-Saharan African (BraTS-SSA)** and **paediatric (BraTS-PED)** cohorts. It combines:
1. **Style-aware augmentation** to reduce appearance gaps.
2. A **dual-branch momentum (EMA teacher–student)** strategy for stable pseudo-label refinement.
3. **Structural-prior losses** for **consistency, integrity** (avoiding collapse to empty predictions) and **connectivity** (lesion continuity).

It beats image-level (STDR, RSA, FSM), feature-alignment (DANN) and prediction-regularisation (TENT, SaTTCA, DG-TTA) adaptation methods on both target cohorts.

## 2. Data
| Dataset | Use | Notes |
|---|---|---|
| **BraTS 2024 adult glioma** | Source: 1,350 cases (60 held out as source test) | T1, T1Gd, T2, FLAIR; ET/TC/WT |
| **BraTS-SSA 2024** | Target 1: **60 cases** | The authors describe "**low-field MRI scanners, which are typically below 1.5T**", with "suboptimal image resolution and contrast", "**frequent motion artifacts and low signal-to-noise ratios**" |
| BraTS-PED 2024 | Target 2: 464 paediatric glioma cases | Different locations, subtypes and appearance |

**Pre-processing:** symmetric padding to a cube, **resampled to 128×128×128**, z-score in non-zero regions. This is a coarser grid than the native 1 mm volume.

## 3. Training
- Single A800 GPU, AdamW.
- **Source:** lr 1e-3, batch 4, 120 epochs, Gaussian smoothing and slight contrast augmentation.
- **Adaptation:** lr 5e-4, batch 1, about 10 epochs on target data (unlabelled). Loss = consistency + integrity + connectivity.

## 4. Results
### BraTS-SSA (Table I)
| Method | Dice ET | Dice TC | Dice WT | HD95 ET | HD95 TC | HD95 WT |
|---|---|---|---|---|---|---|
| **No adaptation** | 0.523 | 0.515 | 0.747 | 26.85 | 27.04 | 15.22 |
| TENT | 0.615 | 0.601 | 0.742 | 5.49 | 5.77 | 2.79 |
| SaTTCA | 0.593 | 0.579 | 0.720 | 7.35 | 7.60 | 4.48 |
| **SmaRT** | **0.636** | **0.625** | **0.791** | **4.80** | **4.93** | **2.61** |

### BraTS-PED (Table II)
- No adaptation: 0.423 / 0.232 / 0.555 Dice (ET / TC / WT).
- **SmaRT: 0.536 / 0.364 / 0.727.**
- **Some existing TTA methods made results worse than no adaptation** (e.g., SFDA-FSM WT Dice 0.475 vs 0.555; SaTTCA WT HD95 15.75 vs 8.40).

### Ablations (SSA)
Removing any structural head drops ET Dice to about 0.56–0.58. Removing style modulation raises ET HD95 from 4.80 to 21.08. When heads are removed, **HD95 values cluster around 37–39 because of empty predictions**, which shows how empty-prediction penalties can dominate distance metrics.

## 5. Limitations (our reading; the paper has no limitations section)
- **The absolute numbers are low.** The source model on SSA gives ET 0.52 / WT 0.75 without adaptation, far below what [43] reports (≈ 0.83 ET, 0.75 WT for a BraTS-trained OptiNet). This probably reflects the **coarse 128³ resampling** and a weak source model. Treat the absolute numbers with caution.
- Evaluation is on the same 60 SSA cases used for (unlabelled) adaptation, which is transductive.
- No statistical tests or CIs.

## 6. How our paper uses it
- **Where it is cited:** `medical_research.md` §5 (category 10, domain adaptation/generalisation: "test-time adaptation [54]").
- **Not cited in `draft.md`.**
- **Update for our docs:** the **authors are now verified** (Wang Y., Chen Y., … Qin F., Wang C., Tian Q.). Fill these into `medical_research.md` §30 [54] and close `RRD.md` A-07 for [54].
- **Uses:**
  1. **A description of BraTS-SSA's real degradations:** low-field (< 1.5 T), **motion artefacts, low SNR**, poor resolution and contrast. These are exactly the degradations our benchmark simulates (ghosting, noise, blur/low-res). It is a good citation for draft §IV-B, to explain *why* BraTS-Africa is the right external stress test. Prefer the BraTS-Africa dataset paper for authoritative scanner details if available.
  2. **TTA as an alternative intervention.** Test-time adaptation is the other family of fixes for domain shift (adapting at deployment instead of robust training). Our paper evaluates **training-time** robustness (M1–M3) plus **detection**. Mention TTA in the Related Work or Discussion as complementary.
  3. **Warning that adaptation can make things worse** (several TTA methods degraded PED results). This is an argument for **failure detection** as a safety layer, regardless of which robustness method is used.
- **Terminology clash:** in our paper, **"TTA" means test-time *augmentation*** (signal 2: flip and intensity passes). In this paper, **"TTA" means test-time *adaptation***. **Define the abbreviation explicitly in our paper** to avoid confusing reviewers.
