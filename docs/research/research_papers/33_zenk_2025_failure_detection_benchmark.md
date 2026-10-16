# Comparative benchmarking of failure detection methods in medical image segmentation: Unveiling the role of confidence aggregation

| | |
|---|---|
| **Our reference no.** | [33] |
| **Authors** | Maximilian Zenk, David Zimmerer, Fabian Isensee, Jeremias Traub, Tobias Norajitra, Paul F. Jäger, Klaus Maier-Hein (DKFZ Heidelberg) |
| **Venue** | *Medical Image Analysis*, vol. 101, 103392, 2025 |
| **Link** | [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1361841524003177) · [PubMed 39657400](https://pubmed.ncbi.nlm.nih.gov/39657400/) · preprint [arXiv:2406.03323](https://arxiv.org/abs/2406.03323) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full text of arXiv v2 (the preprint submitted to Elsevier) |

---

## 1. In one paragraph

This is the first broad **benchmark of image-level (case-level) segmentation failure detection**. The aim is to produce **one confidence score per segmented case** so that bad segmentations can be excluded or sent for correction before downstream use (volumetry, radiotherapy planning). The paper:

1. Sets out requirements for evaluating failure detection and argues for **risk–coverage analysis with AURC** (area under the risk–coverage curve), using a continuous risk such as 1 − Dice.
2. Compares many methods on **6 datasets** (2D and 3D brain tumour, heart, prostate, COVID CT, kidney tumour) with **realistic test-time distribution shifts**.

Main result: **the pairwise Dice between ensemble members' predictions (ensemble + pairwise DSC) is consistently the best method**, close to the optimal AURC, which makes it a simple, strong baseline. **MC-dropout + pairwise DSC** comes second. **Single-network mean predictive entropy** is usually among the worst.

## 2. Evaluation framework
- **Task:** image-level failure detection. Each case gets a scalar confidence-scoring function (CSF) value κ.
- **Risk:** r = 1 − DSC (mean over classes), kept **continuous**. NSD is also tested.
- **Risk–coverage curve:** sweep a threshold τ; coverage = fraction of cases with κ ≥ τ; **selective risk** = mean risk of the accepted cases. **AURC** = area under the curve (**lower is better**), interpretable as the average 1 − DSC over all thresholds. A random CSF's AURC equals the mean risk; the optimal CSF ranks cases by true risk.
- **Why AURC** (their Table 1):
  - **f-AUROC** (binary failure labels) ignores segmentation performance and needs an arbitrary failure threshold.
  - Correlation metrics ignore performance.
  - AURC captures both ranking and performance, and works with continuous risk.
- **Requirement R2:** compare CSFs on the **same underlying segmentation model**, or use AURC, which accounts for both.
- **Requirement R3:** avoid binarising the risk.
- Spearman correlation is reported in the appendix.

## 3. Datasets (Table 2)
| Dataset | Train | Test (ID, shifted…) | Shift |
|---|---|---|---|
| **Brain tumour 2D** (FeTS 2022 slice, 64×64) | 939 | 313 × 5 | **Artificial corruptions (torchIO): affine, bias field, spike, ghosting** |
| **Brain tumour 3D** (BraTS 2019) | 235 (167 HGG / 26 LGG …) | 50 HGG, 50 LGG | **Population shift: more LGG at test time** |
| Heart (M&Ms) | 190 | 60, 190, 100, 100 | Unseen scanner vendors |
| Prostate | 26 | 6, 30, 19, 13, 12, 12 | Unseen institutions |
| COVID CT | 160 | 39, 50, 20 | Unseen institutions |
| Kidney tumour (KiTS23) | 367 | 122 | No explicit shift (hard ID cases) |

## 4. Segmentation set-up
- **3D datasets:** nnU-Net pre-processing and data loading, MONAI dynamic U-Net, Dice + CE (BCE for region-based datasets), SGD with poly decay, one dropout layer (p = 0.5) around the bottleneck for test-time dropout, sliding-window inference.
- **2D brain:** MONAI residual U-Net, Dice loss, **mirroring only**, chosen so the network is *susceptible* to the test-time corruptions.
- **5 seeds × 5 CV folds = 25 models per dataset.**

## 5. Failure-detection methods compared
| Family | Methods |
|---|---|
| Pixel confidence | Single network (predictive entropy, PE); **MC-Dropout** (10 passes); **Deep ensemble (5 seeds)** |
| Aggregation (pixel → image) | **Mean**; **non-boundary** (mask a 4-pixel boundary band, because boundary uncertainty scales with object size, following [31]); **patch-based** (minimum patch confidence, Kahl et al.); **RF on radiomics** features (Jungo [31]); **RF on 5 simple features** (mean confidence in foreground, background and boundary; foreground fraction; number of connected components) |
| **Pairwise DSC** | Mean Dice over all M(M−1)/2 pairs of discrete predictions from the ensemble or MC samples (Roy et al. 2019) |
| Image-level | **Quality regression** (CNN predicts Dice); **Mahalanobis** OOD detector on bottleneck features; **VAE** on masks |

## 6. Results
1. **Ensemble + pairwise DSC is ranked 1st on every dataset**, close to optimal AURC, with low variance across folds. MC-Dropout + pairwise DSC is a close second.
2. **Mean PE (single network)** gives a clear benefit over random **only on Heart and Prostate**. The AURC gap between this naive baseline and the best method can **exceed 0.1** (Kidney, COVID), roughly +0.1 mean Dice among accepted cases.
3. **Aggregation matters.** Mean aggregation is usually among the worst. Non-boundary and patch-based aggregation give small gains. RF-based aggregation helps on most datasets but **fails badly on Prostate** (tiny training set). **Simple features ≥ radiomics features.**
4. **The ensemble's confidence ranking is better than a single network's** on almost all datasets (Spearman analysis), not just its segmentation.
5. Quality regression is often 3rd but degrades under strong shift or small data. **Mahalanobis is good at OOD detection but not at failure detection**: they are **different tasks**.
6. **ID vs OOD is not enough.** Some shifted cases are segmented well and some in-distribution cases fail.
7. Qualitative analysis: ensembles often disagree on failures (detected), but **"there are also cases where the ensemble is confident about a faulty segment, which could result in a silent failure."**

## 7. Limitations the authors state
- Not every published method could be included (no public code). Re-implementations used limited tuning.
- Possible annotation shifts in the COVID and Prostate datasets.
- Image-level only. Class- and pixel-level detection are left for future work.
- **Our observation:** the brain corruptions are **2D, 64×64, single-slice**, applied to the test image as a whole (torchIO transforms on the multi-channel input). There are no **per-sequence**, **wrong-sequence** or **3D BraTS** degradations, and the 3D brain shift is only the LGG proportion.

## 8. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-B and §III-E (signal (3): "following the pairwise-Dice baseline recommended in [33]").
  - `RRD.md` §25 ("detectors, AURC (FD-01, FD-04)").
  - `implementation.md` (positioning).
  - `medical_research.md` §1, §4.3, §5, §6.1, **§6.2**, §7 and §8.
- **Verified:**
  - ✔ Pairwise Dice between ensemble members is a strong, simple baseline.
  - ✔ The paper recommends risk–coverage (AURC).
  - ✔ Five public 3D sets plus one 2D set (our docs say "5 public 3D sets"; the paper has **5 3D datasets plus a 2D brain dataset**, 6 in total).
  - ✔ It does not study sequence-level MRI degradations.
- **⚠ Points to align our protocol with this paper:**
  1. **Use continuous risk for AURC.** Our draft defines failure as ET or TC Dice < 0.5 for AUROC. Zenk et al. argue (R3) **against binarising**. Compute **AURC with r = 1 − Dice** (mean of ET and TC, or per region) as the primary detection metric, and treat binary-label AUROC at 0.3 / 0.5 / 0.7 as secondary. Cite their Table 1 when justifying this.
  2. **Requirement R2:** comparing detectors across different models (M0 vs M3) mixes segmentation quality with ranking quality. AURC handles this, but **also report a ranking-only metric** (Spearman or an AURC normalised against random/optimal) when comparing detectors on different models.
  3. **Boundary handling:** their non-boundary aggregation masks a 4-pixel band. **Our signal (1) deliberately *includes* a boundary band**, the opposite choice. Either justify it or switch to non-boundary or volume-normalised aggregation. See also [31].
  4. **Ensemble size:** they use **5 seeds**; we plan 3. Note the difference as a compute constraint.
  5. **"Silent failure"** appears in their qualitative analysis for confident-but-wrong segments. **This supports our title term "silent failures"**; cite it when defining the term.
  6. Their **2D brain benchmark already includes bias-field and ghosting corruptions** applied to whole images. Our novelty claim must be **per-sequence (one sequence corrupted at a time), 3D BraTS, with swaps and contrast-absent conditions, combined with a training intervention and an external real cohort**, not "the first to apply bias field or ghosting".
