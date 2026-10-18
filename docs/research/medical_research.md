# Medical Image Segmentation Research Analysis

**Project:** BraTS 2021 3D U-Net brain tumor segmentation workbench (this repository)
**Prepared:** 2026-09-25
**Purpose:** A basis for the mentor discussion on what an IEEE conference paper from this project could defensibly claim.

> **How to read this document**
> - Every statement about *this project* comes from the code, the notebook outputs, or checkpoint metadata. The source file is cited inline.
> - Every statement about *the literature* is cited as `[n]`, and each `[n]` is in §30 with a link.
> - Verification status of each reference is recorded in §30:
>   - **V-web** means the title, venue and (where given) numbers were checked against the primary page during this analysis.
>   - **V-known** means a canonical, widely cited paper whose DOI was not re-fetched in this session. Spot-check these before submission.
>   - **UNVERIFIED** means the paper must not be used as primary evidence.
> - Where a metric could not be verified from a primary source it is written `NR`. No numbers have been estimated or filled in.

---

## 1. Executive Summary

**Bottom line: the project as it stands is not a publishable research contribution.** It is a carefully engineered re-implementation of a well-established recipe. That recipe is the nnU-Net-style 3D U-Net [6], with per-case z-score normalization, foreground oversampling, a Dice+CE loss, Gaussian sliding-window inference and connected-component cleanup. It was trained on BraTS 2021 [3] and evaluated on an internal 250-case split.

Several things stop the current work from supporting a paper:

1. **The architecture and training recipe are standard.** Nothing in `UNet3D` (`backend/app/inference/brats/model.py`) is new. The literature also shows that swapping in attention, transformers or Mamba blocks does not reliably beat a properly configured CNN U-Net [10]. In the Swin UNETR paper's own 5-fold BraTS 2021 benchmark, Swin UNETR and nnU-Net differ by about 0.5–1 Dice point on average, while nnU-Net's own folds vary by about 3 points on ET [14].
2. **The evaluation cannot support a comparative claim.** The same 250 cases were used for four things: checkpoint selection (proxy Dice), early stopping, the 20- vs 30-epoch decision, and the final reported metrics. There is no untouched test set and no external dataset. The deployed epoch-28 metrics (WT 0.929 / TC 0.887 / ET 0.843, from the README) have no committed evaluation script or per-case CSV (`remaining.md` §5 item 3).
3. **The model is probably below a tuned baseline.** It saw about 29,029 training patches (29 epochs × 1,001 patches, batch 1). By the nnU-Net defaults in [6] (1000 epochs × 250 iterations × batch 2) that is roughly 6% of the patch presentations. On a comparable in-distribution BraTS 2021 split, a 5-fold nnU-Net reaches ET ≈ 0.883 and TC ≈ 0.913 mean Dice, versus 0.843 and 0.887 here. These are *different splits, so this is not a like-for-like comparison* (fold values from [14], Table 2, averaged in this document).

**What could be a defensible contribution.** The strongest option is an **evaluation-centred robustness and reliability study**, not a new architecture. The best-supported candidate:

> **Silent failure under degraded, not just missing, MRI sequences.** Recent work has shown that absent sequences can be handled by sequence-dropout training [27][28]. Separate work shows that ensemble uncertainty can track synthetic image corruption [34] and that failure detection should be judged with risk–coverage analysis [33]. No study found here jointly answers three questions:
> - (a) How much does a standard 3D U-Net degrade when a *specific* sequence is present but corrupted: noise, blur or low resolution, bias field, motion-like ghosting, missing contrast, or a wrong or swapped sequence?
> - (b) Does training with sequence dropout plus degradation augmentation remove those failures?
> - (c) Can a cheap case-level signal (softmax entropy, test-time-augmentation disagreement, or a small-ensemble pairwise Dice) detect the resulting failures *before* a clinician sees the mask? This must be tested in-distribution and on an external cohort such as BraTS-Africa [42][43].

This is **potentially novel but incremental in method**. Its value would come from experimental rigour: a locked test set, an external set, paired statistics, and risk–coverage analysis. Its methods are not new. Two fallback directions, with lower novelty but high feasibility, are in §11: an evaluation-protocol sensitivity study, and compute-budgeted recipe ablations.

**What must not be claimed** (§26): state-of-the-art, clinical validation, generalization to hospitals, robustness, real-time performance, explainability. None has evidence behind it today.

---

## 2. Current Project Architecture

All values below were read from code or measured by instantiating the model. They were not taken from the documentation.

### 2.1 Data flow (traced)

```
BraTS2021_XXXXX_{t1,t1ce,t2,flair}.nii.gz
   │  nibabel load, float32, np.squeeze            (backend/app/inference/brats/preprocessing.py)
   │  order fixed by MODALITY_ORDER = (t1, t1ce, t2, flair)   (config.py)
   ▼
per-modality foreground (voxel != 0) z-score; background stays exactly 0
   ▼
union-of-4-modalities nonzero bounding box + 4-voxel margin → crop
   ▼
tensor (1, 4, D, H, W)  ── all four modalities are genuinely used as 4 input channels
   ▼
Gaussian-weighted sliding window: patch 128³, overlap 0.5 (stride 64), σ = 0.125·dim,
end-only padding                                        (sliding_window.py)
   ▼
softmax → argmax over {0 bg, 1 NCR, 2 ED, 3 ET}
   ▼
per-class connected-component filter, min 50 voxels     (postprocess.py)
   ▼
internal 3 → BraTS 4; un-crop into 240×240×155; save with input affine
```

**Modality usage is verified.** The code raises `ValueError` if any of the four is missing. There is no missing-modality pathway, and no modality dropout in training (notebook §10 augmenter, cell 76).

### 2.2 Network (`UNet3D`, notebook §12.3 = `backend/app/inference/brats/model.py`)

| Property | Value (verified) |
|---|---|
| Type | Plain 3D U-Net (no residuals, no attention, no deep supervision) |
| Input / output | 4 channels (T1, T1ce, T2, FLAIR) → 4 classes (bg, NCR, ED, ET), softmax (mutually exclusive labels, **not** region-based WT/TC/ET) |
| Encoder stages | 5 (the 5th is the bottleneck); channels [32, 64, 128, 256, 320] |
| Decoder stages | 4, with skip concatenation |
| Conv block | 2 × (Conv3d 3×3×3, bias=False → InstanceNorm3d(affine) → LeakyReLU 0.01) |
| Downsampling | Conv3d 2×2×2, stride 2 (4 layers, with bias) |
| Upsampling | ConvTranspose3d 2×2×2, stride 2 (4 layers) |
| Output head | Conv3d 1×1×1 |
| **Parameters** | **18,774,756** (counted in this analysis; matches notebook output) |
| **Conv3d layers** | **23** = 18 (3×3×3) + 4 (downsampling) + 1 (1×1×1 head) |
| ConvTranspose3d layers | 4 |
| InstanceNorm3d layers | 18 |
| LeakyReLU layers | 18 |
| Total downsampling | 16× (128³ patch → 8³ bottleneck) |

### 2.3 Training recipe (notebook cells 19, 22, 74, 92, 104, 112, 117)

| Item | Value |
|---|---|
| Loss | CE + mean over foreground classes of soft Dice (per-sample Dice, ε = 1e-6); no class weighting |
| Optimizer | AdamW, lr 1e-4, weight decay 1e-5 |
| Schedule | Polynomial decay, exponent 0.9, horizon `epochs = 30` |
| Epoch definition | 1 patch per training case → 1,001 patches/epoch |
| Batch / accumulation | batch 1, gradient accumulation 4 (effective batch 4) |
| Mixed precision | AMP fp16 (CUDA only), GradScaler; grad clip norm 12 |
| Patch size | 128³, foreground-anchored with probability 0.66 |
| Augmentation | Sagittal flip p 0.5; in-plane rotation ±15° p 0.2; scale 0.9–1.1 p 0.2; intensity shift σ 0.1 p 0.15; gamma 0.7–1.5 p 0.15; Gaussian noise σ 0.05 p 0.15. **No** elastic deformation, blur, low-resolution simulation, bias field, or modality dropout |
| Epochs actually run | 3 resumable cycles on Kaggle. The deployed checkpoint has `epoch = 28`, `global_step = 29,029` (29 epochs), `best_val_metric = 0.6885` (proxy soft Dice) (read from `models/best_model.pth`) |
| Early stopping | Patience 10 on proxy validation soft Dice |
| Hardware | Kaggle, NVIDIA Tesla T4 (14.56 GB), PyTorch 2.10.0+cu128, cuDNN 91002, Python 3.12.13, NumPy 2.0.2, nibabel 5.4.2, SciPy 1.16.3 (notebook cell 10) |

### 2.4 Inference

- Measured on the T4 in the notebook (cells 126, 133):
  - Single 128³ patch forward: 0.51 s (fp32).
  - Full case: ≈ 6.2–6.4 s.
  - HD95 for 3 classes: ≈ 2.5 s.
  - 2.16 GB allocated / 5.74 GB reserved.
- Inference runs in fp32 with no TTA and no ensembling, so it is deterministic.
- The production backend reproduces the notebook path bit-exactly (`backend/scripts/notebook_parity_check.py`, README).

---

## 3. Current Project Experimental Setup

### 3.1 Dataset (measured in notebook, cells 8–40)

- **BraTS 2021 Task 1 training release** (Kaggle mirror `dschettler8845/brats-2021-task1`): **1,251 cases**, all with 4 modalities and a segmentation. There are 0 discovery or integrity issues.
- **Geometry:** every case is 240×240×155 at 1.0 mm isotropic, orientation LPS. This was measured, not assumed, so there is no resampling or reorientation.
  - BraTS data are already co-registered and skull-stripped by the organisers [3].
- **Labels:** {0, 1 NCR, 2 ED, 4 ET}. NCR is absent in 43 cases, ED in 1, ET in 33.
- **Tumor volume:** mean 95.97 cm³ (median 89.3, range 2.8–361.8).

### 3.2 Split

- Patient-level random 80/20 split with seed 42 (`np.random.RandomState(42)` on sorted IDs): **1,001 train / 250 val**. The split is disjoint (asserted in the notebook).
- The mean tumor volume differs by 7.7% between train and val.
- **There is no test set.** The official BraTS 2021 validation and test sets (unlabeled / withheld) were not used.

### 3.3 Checkpoint selection and evaluation

- **Checkpoint selection:** each epoch picked the best **proxy** soft Dice, computed on one foreground-oversampled 128³ patch per validation case (notebook §18.2). This is the *same* 250 cases later used for reporting.
- **Reported evaluation:** full-volume Gaussian sliding window with CC filtering, on the same 250 cases.
  - **Notebook, 20-epoch checkpoint (epoch 19), per label** (notebook cell 136): NCR 0.751, ED 0.868, ET 0.826; mean 0.815.
  - **README, epoch-28 checkpoint, BraTS regions:** WT 0.9288, TC 0.8869, ET 0.8429; HD95 WT 6.64, TC 5.17, ET 4.49 mm. **These numbers cannot be reproduced from the repository:** there is no script and no per-case CSV.
- **HD95 empty-mask handling:** when one side is empty, HD95 = NaN and the case is excluded from the mean (notebook §14.2 and §22.1). In the 20-epoch evaluation this excluded 11 NCR and 10 ET cases.
  - The BraTS 2023 convention instead assigns the worst value (HD95 = 374) to false positives [51]. **The project's HD95 means are therefore optimistic and not comparable** to challenge numbers.
- **Two HD95 implementations** exist and disagree: the notebook's and the app's `MetricsService` (README example: NCR 4.12 vs 2.83 mm).
- **Statistics:** the notebook reports normal-approximation 95% CIs of case means. The README reports p = 0.051 for the TC difference between 20 and 30 epochs, but the test used is not in the repository.

### 3.4 Reproducibility and leakage audit

| Risk | Finding | Severity |
|---|---|---|
| Subject duplication / patient leakage | Split is by case ID and asserted disjoint. BraTS 2021 has one scan per patient in the training release [3]. **No leakage found.** | — |
| Preprocessing leakage | Normalization is per-case; the crop uses only image intensities, not labels. **No leakage.** | — |
| **Selection/evaluation contamination** | The same 250 cases drive checkpoint selection, early stopping, and the 20- vs 30-epoch decision, *and* are the reported evaluation. | **Critical** for any comparative claim |
| Checkpoint/evaluation mismatch | The notebook evaluates epoch 19. The deployed model is epoch 28, whose evaluation is not in the repository. | High |
| Metric-implementation divergence | Two different HD95 implementations; NaN exclusion is not the BraTS convention. | High |
| RNG determinism | `full_determinism=False`. The run was resumed across 3 Kaggle sessions. `worker_init_fn` reseeds each worker with `GLOBAL_SEED + worker_id`, and DataLoader workers are non-persistent, so **per-worker random streams (anchor decisions, augmentation parameters) repeat every epoch** (notebook cell 80). The shuffle order still changes, so the effect is reduced diversity, not a correctness bug. Training is not bit-reproducible. | Medium |
| Single training seed | No estimate of run-to-run variance. | Medium |
| Stale narrative | The notebook failure-analysis cell still refers to 64³ patches and 16 base channels, but the run used 128³ and 32. | Low |
| External-set overlap hazard | UCSF-PDGM segmentations were produced as part of BraTS 2021 [45]. UPenn-GBM is from a BraTS contributing site [46]. **Using either as "external" without de-duplication would be leakage.** | High (for future work) |

**Verdict:** the pipeline is internally consistent and well engineered. The *experiment* is not yet reproducible or unbiased enough for a paper.

---

## 4. State of the Art

### 4.1 What performs strongly

- **Self-configuring CNN U-Nets dominate BraTS.**
  - nnU-Net with BraTS-specific changes won BraTS 2020: test Dice WT 88.95 / TC 85.06 / ET 82.03 [7].
  - An extended nnU-Net (larger network, GroupNorm, axial attention) won BraTS 2021. On the validation leaderboard it reached WT 92.75 / TC 87.81 / ET 84.51 [8], and its authors describe the modifications as a "minor yet consistent improvement" over the baseline.
  - The BraTS 2023 adult-glioma winner used synthetic-data augmentation plus an ensemble of nnU-Net-family models [51].
- **Is a plain 3D U-Net still competitive?** Yes, *when it is trained with the nnU-Net recipe and budget.* Isensee et al. [10] show that, once validation pitfalls are avoided, CNN U-Nets (ResNet and ConvNeXt variants) in the nnU-Net framework are the recipe for state-of-the-art performance, and that many transformer and Mamba claims do not hold.
- **Transformers and hybrids** (TransBTS [12], UNETR [13], Swin UNETR [14]) are competitive but not clearly superior. In [14]'s own 5-fold BraTS 2021 table, the mean Dice across folds (computed here from Table 2) is:

  | Model | ET | WT | TC |
  |---|---|---|---|
  | Swin UNETR | 0.891 | 0.934 | 0.918 |
  | nnU-Net | 0.883 | 0.928 | 0.913 |

  These differences are smaller than fold-to-fold spread.
- **Mamba / state-space models** (U-Mamba [16], SegMamba [17]) report gains on selected benchmarks. [10] finds these gains do not hold against strong CNN baselines.
- **Foundation models:**
  - BrainSegFounder [18] uses self-supervised pretraining on about 41,400 UK Biobank subjects and reports gains on BraTS.
  - SAM-family models do well only with oracle-quality prompts. Putz et al. [20] report TC Dice 0.872 from stacked 2D point-prompted masks, and 0.919 combining three orientations; that is an interactive task, not automatic segmentation.

### 4.2 Are the improvements real?

Mostly they are **benchmark improvements within BraTS**, of about 0.5–2 Dice points, and often within fold variance [10][14]. The evidence that improvements *generalize* is much thinner:

- A model trained on public data improved by 33% (surgically targetable core) and 23% (whole extent) once trained on 71 sites through federated learning. Put the other way, the publicly trained model was substantially worse on real multi-site data [40].
- FeTS finds good average generalization across 32 institutions, but "data-specific modes of failure" in the worst case [41].
- A standard nnU-Net drops from mean regional Dice 0.906 (source out-of-fold) to 0.831 on a pooled multi-population validation (BraTS-GoAT 2026) [44].
- Models trained on high-quality BraTS data needed fine-tuning to do well on lower-quality Sub-Saharan African scans [43].

### 4.3 Beyond Dice

| Dimension | State of evidence |
|---|---|
| Subregion performance | ET and TC are hardest. Small or fragmented ET lowers Dice [44]. The winner's ET→NCR post-processing (ET < 200 voxels) is a hand-tuned trick [8]. |
| Boundary accuracy | HD95 is reported inconsistently, and empty-mask handling differs between papers (§3.3). BraTS 2023 moved to lesion-wise Dice/HD95 [51]. |
| Calibration | U-Nets are over-confident [32]. Segmentation quality and uncertainty quality are complementary: good segmenters are not necessarily good uncertainty estimators [30]. |
| Failure detection | Pairwise Dice between ensemble members is a strong, simple baseline. Evaluation should use risk–coverage analysis [33]. |
| Missing modalities | Well studied (see §5, category 9). Sequence-dropout nnU-Nets keep full-data performance and recover most of the loss when FLAIR is absent, on an external cohort [28]. |
| Compute | Often ignored in comparisons [10]. |
| Reproducibility | Weak baselines are common. For example, TransBTS's table reports a 3D U-Net at ET 70.86 on BraTS 2019 validation [12], far below tuned U-Nets. |

**Conclusion.** The best research system is not the highest-Dice model. It is one that shows (i) a fair, strong baseline, (ii) held-out and external evaluation, and (iii) behaviour under realistic failure conditions. The field's open space is in (ii) and (iii), not in architectures.

---

## 5. Literature Landscape

Each category lists the problem it addresses, representative work, typical setup, and what remains unresolved. The column `Sat.` gives saturation: **H** = heavily studied, **M** = medium, **L** = low.

| # | Category | Problem | Representative | Typical data / metrics | Strength | Weakness / unresolved | Sat. |
|---|---|---|---|---|---|---|---|
| 1 | Classical CNN / U-Net | Voxel-wise multi-class segmentation | 3D U-Net [4], DeepMedic [5] | BraTS; Dice, HD95 | Simple, strong | Hand-tuned configuration | H |
| 2 | Advanced U-Net variants | Recipe and configuration | nnU-Net [6][7], extended nnU-Net [8], SegResNet/VAE [9], MedNeXt [15] | BraTS CV / leaderboard | State-of-the-art when tuned [10] | Gains are small, and compute is heavy (ensembles) | H |
| 3 | Attention-based | Focus on relevant regions | Attention U-Net [11], axial attention [8] | BraTS | Cheap to add | Rarely a causal gain | H |
| 4 | Transformers | Long-range context | UNETR [13], TransBTS [12] | BraTS 2019/20/21 validation | Global context | Data-hungry; weak baselines in comparisons [10][12] | H |
| 5 | CNN–transformer hybrids | Local and global | Swin UNETR [14] | BraTS 2021 CV / validation / test | Competitive | ≈ nnU-Net within noise [14] | H |
| 6 | State-space / Mamba | Efficient long-range modelling | U-Mamba [16], SegMamba [17] | BraTS 2023, others | Efficiency claims | Not better than a strong CNN [10] | M→H |
| 7 | Foundation models | Label efficiency, generality | BrainSegFounder [18], MedSAM [19], SAM on BraTS [20] | BraTS, UK Biobank | Pretraining helps in low-data settings | Prompts needed (SAM); unclear benefit at full data | M |
| 8 | Multimodal fusion | Combining T1/T1ce/T2/FLAIR | Early fusion (most); modality-specific encoders [23]; region-aware fusion [22] | BraTS 2018/20 | — | Early fusion is already strong; fusion gains mainly appear under missing data | H |
| 9 | Missing-modality robustness | Absent sequences | HeMIS [21], RFNet [22], mmFormer [23], M3AE [24], ShaSpec [25], BraSyn [26], nnU-Net on all 15 combinations [27], sequence dropout plus external validation [28] | BraTS 2018/20/21; 15 combinations | Mature | Mostly *absent* sequences on BraTS 2018/2020. Almost never studies *degraded or wrong* sequences, or detection of them | H (absent) / **L (degraded)** |
| 10 | Domain adaptation / generalization | Scanner, site and population shift | Federated learning [40], FeTS [41], BraTS-Africa [42][43], GoAT [44], test-time adaptation [54] | Multi-institution | Large-scale evidence of a gap | Few standard cross-site protocols. BraTS 2021 split by institution is not public in standard releases | M |
| 11 | Uncertainty estimation | Voxel and case confidence | QU-BraTS [30], Jungo 2020 [31], Mehrtash 2020 [32] | BraTS; ECE, uncertainty-error overlap | Established metrics | Mostly in-distribution; validity under shift less studied [34][36] | M |
| 12 | Explainability | Trust and interpretation | Grad-CAM-style studies (mostly classification) | Qualitative | Easy to produce | Rarely validated. **Insufficient evidence** of a rigorous segmentation-XAI line on BraTS | L (rigorous) |
| 13 | Efficient / lightweight | Deployable compute | Lightweight TransBTS [12], resource-efficient SSA work | Params, FLOPs | — | Seldom reports accuracy–compute trade-offs fairly [10] | M |
| 14 | Clinical deployment | Workflow, response assessment | Kickingereder 2019 [49], AI-RANO recommendations [50] | Multicentre, longitudinal | Clinical endpoints | Prospective validation is rare | L |
| 15 | Human-in-the-loop | Interactive correction and QC | SAM prompting [20]; failure detection as triage [33] | — | Reduces effort | Few BraTS-specific user studies | L |

**Foundational → recent → gap**, for the areas this project could enter:

- **Missing / degraded sequences.**
  - Foundation: HeMIS 2016 [21].
  - Major developments: RFNet 2021 [22] and mmFormer 2022 [23].
  - Recent: M3AE and ShaSpec 2023 [24][25]; BraSyn 2023 [26]; Ruffle 2023 [27].
  - Latest: sequence dropout with external validation (2026) [28]; enhancement prediction without contrast (2025–26) [29].
  - **Gap:** degraded-but-present sequences, and detecting them.
- **Uncertainty and failure detection.**
  - Foundation: Mehrtash 2020 [32] and Jungo 2020 [31].
  - Major developments: QU-BraTS 2022 [30].
  - Recent: Zenk 2025 [33].
  - Latest: corruption robustness of ensemble uncertainty on BraTS-GoAT (2026) [34]; spatial aggregation (2026) [35].
  - **Gap:** failure detection specifically for *sequence-level* degradations, with external validation.
- **Generalization.**
  - Foundation: BraTS 2015 [1].
  - Major developments: federated learning at scale 2022 [40].
  - Recent: FeTS 2025 [41] and BraTS-Africa [42][43].
  - Latest: GoAT 2026 [44].
  - **Gap:** a cheap, reproducible external-validation protocol for academic-scale models.

---

## 6. Key Papers

### 6.1 Paper-level comparison table

- Values are copied from the primary source.
- The **Split** column shows where each number was measured. Numbers from different splits are *not* comparable.
- `NR` = not reported or not verified here.

| Year | Paper | Venue | Dataset (split) | Mod. | Architecture | Main contribution | Dice WT | Dice TC | Dice ET | HD95 (WT/TC/ET mm) | External val. | Main limitation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2015 | Menze [1] | IEEE TMI | BRATS 2012–13 | 4 | Benchmark | Established BraTS | NR | NR | NR | NR | — | Small early data |
| 2016 | Çiçek [4] | MICCAI | Non-tumor | — | 3D U-Net | Volumetric U-Net | NR | NR | NR | NR | No | Not BraTS |
| 2016 | Havaei [21] | MICCAI | BraTS 2015 / MS | 4 | HeMIS | Missing-modality latent averaging | NR | NR | NR | NR | No | Older baseline |
| 2017 | Kamnitsas [5] | MedIA | BraTS 2015, TBI, stroke | 4 | DeepMedic + CRF | Multi-scale 3D CNN | NR | NR | NR | NR | No | Pre-U-Net era |
| 2019 | Myronenko [9] | BrainLes 2018 | BraTS 2018 **test** | 4 | SegResNet + VAE | Autoencoder regularization, 1st in 2018 | 0.8839 | 0.8154 | 0.7664 | NR | No | Heavy compute, ensemble |
| 2021 | Isensee [6] | Nat. Methods | 23 datasets | — | nnU-Net | Self-configuring pipeline | NR | NR | NR | NR | — | General, not BraTS-specific |
| 2021 | Isensee [7] | BrainLes 2020 | BraTS 2020 **test** | 4 | nnU-Net + BraTS tweaks | Region-based training, 1st in 2020 | 88.95 | 85.06 | 82.03 | 8.50 / 17.34 / 17.81 | No | Ensemble, challenge-specific |
| 2021 | Wang [12] | MICCAI | BraTS 2020 **val** | 4 | TransBTS | CNN + transformer bottleneck | 90.09 | 81.73 | 78.73 | 4.96 / 9.77 / 17.95 | No | Weak 3D U-Net baseline in its table |
| 2021 | Ding [22] | ICCV | BraTS 2015/18/20 | 4 (subsets) | RFNet | Region-aware fusion for missing modalities | NR | NR | NR | NR | No | Absent-modality only |
| 2022 | Hatamizadeh [14] | BrainLes 2021 | BraTS 2021 **val** | 4 | Swin UNETR | Swin encoder | 0.926 | 0.885 | 0.858 | 5.83 / 3.77 / 6.02 | No | ≈ nnU-Net in own CV |
| 2022 | Hatamizadeh [14] | BrainLes 2021 | BraTS 2021 **test** | 4 | Swin UNETR | — | 0.927 | 0.876 | 0.853 | 4.74 / 15.31 / 16.33 | No | — |
| 2022 | nnU-Net *in* [14] | BrainLes 2021 | BraTS 2021 **5-fold CV** (fold mean computed here) | 4 | nnU-Net | Baseline | 0.928 | 0.913 | 0.883 | NR | No | Different split from ours |
| 2022 | Luu & Park [8] | BrainLes 2021 | BraTS 2021 **val** leaderboard | 4 | Extended nnU-Net | Larger + GroupNorm, 1st in 2021 | 92.75 | 87.81 | 84.51 | 3.47 / 7.62 / 20.73 | No | "Minor" gains over baseline |
| 2022 | Zhang [23] | MICCAI | BraTS 2018 | 4 (subsets) | mmFormer | Transformer for any modality subset | NR | NR | NR | NR | No | BraTS 2018 only |
| 2022 | Pati [40] | Nat. Commun. | 6,314 patients, 71 sites | 4 | Federated U-Net | Federated learning at scale | NR (relative +33% core, +23% whole vs public model) | | | NR | **Yes** | Infrastructure-heavy |
| 2022 | Mehta [30] | MELBA | BraTS 2020 | 4 | 14 teams | Uncertainty challenge score | NR | NR | NR | NR | No | In-distribution |
| 2023 | Liu [24] | AAAI | BraTS 2018/2020 | 4 (subsets) | M3AE | Masked multimodal pretraining | NR | NR | NR | NR | No | Absent-modality only |
| 2023 | Wang [25] | CVPR | BraTS 2018 | 4 (subsets) | ShaSpec | Shared/specific features | NR (reported +3 / +5 / +3% over SOTA for ET / TC / WT) | | | NR | No | Absent-modality only |
| 2023 | Ruffle [27] | Brain Commun. | BraTS 2021 (5-fold) + 50 real-world | all 15 combinations | nnU-Net | Sequence-combination study | 0.907 (single) – 0.945 (full) | NR | NR | NR | Small real-world n = 50 | No degraded inputs, no failure detection |
| 2023 | Roy [15] | MICCAI | Multiple incl. BraTS | 4 | MedNeXt | ConvNeXt U-Net | NR | NR | NR | NR | No | — |
| 2024 | Isensee [10] | MICCAI | Multi-dataset | — | CNN / Transformer / Mamba | Rigorous benchmark: CNN U-Nets win | NR | NR | NR | NR | — | BraTS inclusion not verified here |
| 2024 | Xing [17] | MICCAI | BraTS 2023 + others | 4 | SegMamba | Mamba U-Net | NR | NR | NR | NR | No | Contradicted by [10] |
| 2024 | Cox [18] | MedIA | UK Biobank → BraTS | 4 | SSL ViT | Two-stage neuro foundation model | NR | NR | NR | NR | No | Large compute |
| 2024 | Putz [20] | Strahlenther. Onkol. | BraTS 2020 (369) | T1ce | SAM (prompted) | Zero-shot, point-prompted | NR | 0.872 / 0.919 (oracle prompts) | NR | NR | No | Interactive, oracle prompts |
| 2024 | Maier-Hein [37] | Nat. Methods | — | — | — | Metric selection framework | — | — | — | — | — | — |
| 2025 | Zenk [33] | MedIA | 5 public 3D sets | — | nnU-Net + failure detection | Failure-detection benchmark | NR | NR | NR | NR | Shift sets | Not BraTS-sequence-specific |
| 2025 | Zenk [41] | Nat. Commun. | BraTS-derived, 32 test institutions | 4 | FeTS | Federated benchmarking | NR | NR | NR | NR | **Yes** | Worst-case failures unexplained |
| 2026 | Öchsner [28] | arXiv | Train BraTS 2021 (n = 848), test UPenn (n = 403) | 4 / no FLAIR | 3D nets + sequence dropout | Targeted FLAIR dropout | Overall median 94.8 (full); 93.4 vs 81.0 without FLAIR | | | NR | **Yes** | Preprint; FLAIR only |
| 2026 | Shet [34] | arXiv | BraTS-GoAT T3 | 4 | nnU-Net vs 3-seed ensemble | Corruption vs uncertainty | NR | NR | NR | NR | Synthetic shift | Preprint; not sequence-specific |
| 2026 | Kirscher [44] | arXiv | BraTS-GoAT 2026 | 4 | nnU-Net | Generalization gap | 0.906 → 0.831 (mean regional) | | | NR | Pooled validation | Preprint |
| 2026 | Zhou [53] | arXiv | BraTS 2021 (1,251) | 4 | Swin UNETR + Bayesian | Fusion + calibration | 0.9293 | 0.9098 | 0.8675 | 2.27 / 2.22 / 3.27 | NR | Preprint; split unclear |
| **2026** | **This project** | — | **BraTS 2021, 250-case internal split** | 4 | Plain 3D U-Net | — | **0.9288** | **0.8869** | **0.8429** | 6.64 / 5.17 / 4.49 (NaN-excluded) | **No** | **Selection-contaminated split; evaluation not reproducible from repository** |

### 6.2 Structured entries: the most relevant papers

Entries are ordered by relevance to the recommended direction. Titles, venues and DOIs are in §30.

**[27] Ruffle et al., 2023, *Brain Communications*: "Brain tumour segmentation with incomplete imaging data".** DOI 10.1093/braincomms/fcad118.
- *Data / modalities:* BraTS 2021 (1,251 cases), 5-fold CV, all 15 sequence combinations, plus 50 real-world cases.
- *Architecture:* nnU-Net-derived.
- *Result:* whole-tumor Dice 0.907 (single sequence) to 0.945 (full); tissue components 0.701–0.891; enhancing-tissue volume R² 0.95–0.97 without contrast.
- *Limitation:* absent sequences only; no degraded inputs, uncertainty, or failure detection.
- *Why it matters:* it already answers "which sequences are necessary." Do **not** repeat it. Use it as the missing-sequence reference point.

**[28] Öchsner et al., 2026, arXiv 2602.20218: "Robust Glioblastoma Segmentation and Volumetry Without T2-FLAIR: External Validation of Targeted Dropout Training".**
- *Data:* trained on BraTS 2021 (n = 848), externally tested on UPenn (n = 403).
- *Result:* median DSC 94.8% with full data either way. Without FLAIR, DSC was 81.0% without dropout training and 93.4% with it; WT volume bias improved from −45.6 mL to 0.83 mL.
- *Limitation:* preprint; FLAIR only; absent rather than degraded.
- *Why it matters:* it shows sequence dropout works and is being externally validated. Our contribution must go beyond "dropout helps."

**[34] Shet et al., 2026, arXiv 2608.13223: "Reliability analysis for BraTS-GoAT segmentation: a controlled robustness study of deep-ensemble uncertainty".**
- *Setup:* a single nnU-Net vs a 3-seed ensemble under graded synthetic corruptions (noise, bias field, blur, gamma).
- *Result:* the single model's confidence stays flat as accuracy degrades, while ensemble disagreement rises by about 25–33%.
- *Limitation:* preprint; corruptions are applied to the whole image rather than to individual sequences; no missing or wrong sequences; no external real shift.
- *Why it matters:* it is the closest prior work. Our direction differs in being **per-sequence**, in including **wrong or missing sequences**, in adding **dropout and degradation training as an intervention**, and in using **external real-world shift**. This distinction must be stated explicitly in the paper.

**[33] Zenk et al., 2025, *Medical Image Analysis* 101:103392: "Comparative benchmarking of failure detection methods in medical image segmentation".**
- *Result:* pairwise Dice between ensemble members is a strong baseline; recommends risk–coverage (AURC) evaluation.
- *Limitation:* does not study sequence-level MRI degradations.
- *Why it matters:* it defines our failure-detection baselines and metrics.

**[10] Isensee et al., 2024, MICCAI: "nnU-Net Revisited".**
- *Finding:* many architecture claims fail under proper baselines; CNN U-Nets in nnU-Net, scaled to hardware, are the recipe for top performance.
- *Why it matters:* it justifies *not* proposing an architecture, and requires an nnU-Net baseline.

**[14] Hatamizadeh et al., 2022, BrainLes 2021: "Swin UNETR".**
- *Result:* BraTS 2021 validation 0.926 / 0.885 / 0.858 (WT / TC / ET); in its own 5-fold CV it is ≈ nnU-Net.
- *Why it matters:* evidence that a transformer offers only marginal gains; a candidate "modern baseline."

**[7] Isensee et al., 2021, BrainLes 2020: "nnU-Net for Brain Tumor Segmentation".**
- *Result:* BraTS 2020 test 88.95 / 85.06 / 82.03.
- *Key ideas:* region-based training (WT/TC/ET sigmoid outputs), aggressive augmentation.
- *Why it matters:* region-based training is a known improvement our model lacks, which makes it a necessary baseline ablation.

**[8] Luu & Park, 2022, BrainLes 2021: "Extending nn-UNet for brain tumor segmentation".**
- *Result:* 1st in BraTS 2021; validation 92.75 / 87.81 / 84.51.
- *Why it matters:* even the winner's gains over nnU-Net are "minor."

**[30] Mehta et al., 2022, MELBA: "QU-BraTS".**
- *Finding:* segmentation quality and uncertainty quality are not aligned across teams.
- *Why it matters:* provides an uncertainty-evaluation protocol specific to brain tumors.

**[32] Mehrtash et al., 2020, IEEE TMI: "Confidence calibration and predictive uncertainty estimation for deep medical image segmentation".**
- *Finding:* U-Nets are over-confident; ensembles and Dice-loss calibration issues.
- *Why it matters:* motivates calibration measurement (ECE) rather than raw softmax.

**[31] Jungo, Balsiger & Reyes, 2020, *Frontiers in Neuroscience*.** Brain-tumor uncertainty analysis covering calibration, error localization, and failure detection. The baseline methodology for our uncertainty signals.

**[40] Pati et al., 2022, *Nature Communications*.** 71 sites, 6,314 patients. A publicly trained model is substantially worse than the federated model on real multi-site data. The strongest evidence for a generalization gap.

**[41] Zenk et al., 2025, *Nature Communications* (FeTS).** 32 institutions: good average generalization but data-specific worst-case failures. Supports reporting worst-case and per-site results, not just means.

**[44] Kirscher et al., 2026, arXiv.** nnU-Net Dice drops from 0.906 to 0.831 across the populations in BraTS-GoAT; small and fragmented ET is harder. Recent evidence of the gap.

**[42] Adewole et al., 2023, arXiv (BraTS-Africa)** and **[43] Amod et al., 2023, arXiv.** BraTS-Africa provides lower-quality scans. *(Corrected 2026-10-17: originally "low-field". The BraTS-Africa dataset paper (Radiology: AI 2025) reports that all scans were acquired at 1.5 T.)* [43] used 60 labeled SSA cases and found that fine-tuning is needed. This is the most realistic labeled external set in BraTS format.

**[37] Maier-Hein et al., 2024, *Nature Methods* ("Metrics Reloaded")** and **[38] Reinke et al., 2024, *Nature Methods*.** Metric selection and pitfalls, including empty references and HD95 edge cases. Needed to justify our metric choices.

**[39] Kofler et al., 2023, MELBA.** Experts often rate CNN outputs above the reference labels, especially for ET, so Dice alone is an imperfect target. Supports adding volume error and expert-relevant metrics.

**[51] Ferreira et al., 2024, arXiv (BraTS 2023 GLI winner).** Documents the lesion-wise metric and the FP penalty convention (HD95 374). Needed for comparable reporting.

**[21]–[26] HeMIS, RFNet, mmFormer, M3AE, ShaSpec, BraSyn.** The missing-modality method landscape (2016–2023). All are evaluated on *absent* modalities, mostly on BraTS 2018/2020. This establishes the category as saturated for absent inputs.

**[45] Calabrese et al., 2022 (UCSF-PDGM)** and **[46] Bakas et al., 2022 (UPenn-GBM).** Candidate external sets. Both overlap with BraTS 2021 or come from contributing sites, so they are **usable only after de-duplication**.

**[47] van der Voort et al., 2021 (EGD)** and **[48] Cepeda et al., 2023 (RHUH-GBM).**
- EGD: 774 patients, 4 vendors, 4 sequences, **whole-tumor segmentations only**. Usable for WT external validation, but access needs a data-use agreement.
- RHUH-GBM: 40 patients, subregion labels. Small, but has pre-operative, post-operative and recurrence scans.

---

## 7. Research Gap Analysis

Each gap below lists: what is missing, the evidence, why it matters, existing attempts, what remains unsolved, the experiment required, the dataset, the baseline, the expected contribution, and publication potential.

### Gap A: Silent failure under degraded-but-present sequences

- **Missing:** a controlled, per-sequence study of what happens when a sequence is present but degraded or wrong (noise, blur or low-resolution, bias field, ghosting, lack of contrast, swapped sequence), and whether this is detectable.
- **Evidence:**
  - [27] and [28] study only *absent* sequences.
  - [34] studies whole-image corruptions and ensemble uncertainty, but not per-sequence corruption or swaps.
  - [33] studies failure detection under shift, but not MRI-sequence degradations.
  - [8] explicitly attributes a failure case to T1/T1-Gd artifacts and blurring, and calls for "more meaningful data augmentation to cover these edge cases."
- **Why it matters:** in deployment a *missing* file is detected trivially. The code already raises an error in that case (`preprocessing.py`). A *bad* sequence produces a plausible-looking mask with no warning. Those silent failures are the clinically dangerous ones.
- **Existing attempts:** sequence dropout [27][28]; synthesis of missing sequences [26]; ensemble uncertainty under corruption [34].
- **Unsolved:**
  - (1) Per-sequence sensitivity profiles under realistic degradations.
  - (2) Whether dropout or degradation training moves failures from "silent" to "absent."
  - (3) Which cheap case-level signal detects them, with what risk–coverage, especially on external data.
- **Experiment:** §12.
- **Dataset:** BraTS 2021 with a locked test split, plus BraTS-Africa external set [42][43].
- **Baseline:**
  - Current U-Net.
  - nnU-Net 3d_fullres.
  - The same U-Net trained with sequence dropout only, following [28].
- **Expected contribution:** a per-sequence reliability map, a tested intervention, and a validated failure-detection gate.
- **Publication potential: MEDIUM.** The combination is new; the individual components are not.

### Gap B: Case-level failure detection for ET/TC under external shift

- **Missing:** evidence that uncertainty-based QC flags ET/TC failures on *external* glioma data, not only in-distribution.
- **Evidence:** QU-BraTS is in-distribution [30]; Jungo 2020 is in-distribution [31]; Zenk 2025 is not tumor-subregion-specific [33]; [36] (UNVERIFIED authors) reports that QA reliability under shift is unclear for rare tumors.
- **Why it matters:** ET is the hardest region [44] and drives treatment-response assessment [49][50].
- **Existing attempts:** [30][31][33][34].
- **Unsolved:** subregion-specific (ET/TC) failure-detection AUROC and AURC on external data.
- **Experiment:** subsumed in §12, Part C.
- **Publication potential: MEDIUM** if merged with Gap A. **LOW** alone, because it is close to [33].

### Gap C: Evaluation-protocol sensitivity on BraTS

- **Missing:** a quantification of how much reported conclusions change with protocol choices:
  - checkpoint selection on the evaluation set vs a locked test set;
  - HD95 empty-mask handling (NaN exclusion vs 374 penalty);
  - label vs region metrics;
  - case-wise vs lesion-wise scoring.
- **Evidence:** [10] (validation pitfalls in general); [37][38] (metric pitfalls); [51] (the BraTS 2023 change to lesion-wise metrics). In this project, HD95 NaN exclusion dropped 21 class-cases from the 20-epoch evaluation (§3.3).
- **Unsolved:** BraTS-specific magnitudes, for example whether rankings between a U-Net and nnU-Net flip.
- **Publication potential: LOW–MEDIUM.** Methodology papers are accepted, but novelty is modest.

### Gap D: Compute-constrained training of 3D U-Nets on BraTS

- **Missing:** a controlled account of which recipe components matter under a fixed single-GPU budget (such as a T4 on a free-tier notebook).
- **Evidence:** [10] stresses compute but at high budgets. Our model's roughly 6% patch budget, and its TC/ET gap to the nnU-Net CV results in [14], make this relevant.
- **Unsolved:** accuracy as a function of GPU-hours for region-based training, patch size, epochs, TTA, and ensembling.
- **Publication potential: LOW–MEDIUM.** Largely engineering, though useful for resource-limited settings [43].

### Gaps rejected after checking the literature

| Proposed gap | Why rejected |
|---|---|
| "Missing modalities are under-studied" | Saturated: [21]–[28]. |
| "Which MRI sequences matter?" | Answered by [27] (all 15 combinations, BraTS 2021). |
| "Transformers/Mamba will improve BraTS" | Contradicted by [10]; gains within noise [14]. |
| "Explainability of BraTS segmentation" | **Insufficient evidence to establish this as a research gap** from the peer-reviewed sources found here. Evaluation criteria for segmentation XAI are unclear, so this is not recommended. |
| "Real-time segmentation" | 6 s/case on a T4 is already fast enough for offline radiology workflows. There is no clinical evidence that sub-second latency is needed. |
| "Foundation-model fine-tuning for BraTS" | Needs compute we do not have; [18] already covers it. |

---

## 8. Real Gaps vs Saturated Gaps

| Candidate | Classification | Reason |
|---|---|---|
| New attention / transformer / Mamba block | **SATURATED** | [10][12][14][16][17] |
| Missing (absent) modality fusion | **SATURATED** | [21]–[28] |
| Sequence-combination necessity | **SATURATED** | [27] |
| Sequence dropout for absent FLAIR | **SATURATED / recently addressed** | [28] (2026) |
| Degraded or wrong sequence: sensitivity plus detection | **POTENTIALLY NOVEL** | No study found combining per-sequence degradation, swaps, intervention and detection; closest is [34] |
| ET/TC failure detection under external shift | **REAL GAP, INCREMENTAL** | [30][31][33] are in-distribution or generic |
| BraTS evaluation-protocol sensitivity | **REAL GAP, INCREMENTAL** | General pitfalls known [10][37][38]; BraTS-specific magnitudes not quantified |
| Compute-budgeted recipe ablation | **ENGINEERING / INCREMENTAL** | Useful; novelty weak |
| Loss function change (e.g., boundary loss) | **INCREMENTAL** | Many variants exist; small Dice changes |
| Explainability heatmaps | **UNSUPPORTED** | Insufficient evidence of a rigorous gap |
| Real-time inference | **UNSUPPORTED** | No clinical requirement shown |
| Web viewer, voice assistant, 3D mesh | **ENGINEERING** | A software feature, not research |
| Notebook-to-production parity | **ENGINEERING** (possibly a short reproducibility note) | Valuable practice; not a scientific result |

---

## 9. Comparison of My Project With Existing Research

| Research capability | Current literature | My project | Gap | Required change |
|---|---|---|---|---|
| Architecture | nnU-Net / ResEnc / MedNeXt tuned CNNs [7][10][15] | Plain 18.8M-parameter 3D U-Net, no deep supervision | Recipe, not architecture | Keep the architecture; add an nnU-Net baseline |
| Output formulation | Region-based WT/TC/ET sigmoid [7] | Mutually exclusive softmax | Known improvement missing | Ablate region-based training |
| Training budget | ~500k patch presentations by nnU-Net defaults [6] | 29,029 | ~17× less | Train longer, or report a budget-matched comparison |
| Multimodal fusion | Early fusion is standard; fusion modules for missing data [22][23] | Early fusion (4-channel) | None for the full-data case | None needed |
| Missing modalities | Dropout / fusion / synthesis [21]–[28] | Hard error if missing | No robustness | Sequence dropout (baseline for the study) |
| Degraded sequences | Whole-image corruptions [34] | Not studied | **Opportunity** | Per-sequence degradation benchmark |
| Augmentation | nnU-Net: elastic, blur, low-resolution, gamma, mirror [6][7] | Flip, rotation, scale, shift, gamma, noise | No blur, low-resolution or bias field | Add degradation augmentation (as an ablation arm) |
| Uncertainty | Ensembles, TTA, MC-dropout; QU-BraTS [30][31][33] | Softmax discarded | None | Entropy, TTA, and small-ensemble signals |
| Calibration | ECE / reliability diagrams [32] | None | None | Measure ECE on the test split |
| Failure detection | AURC, pairwise Dice [33] | None | None | Case-level detector with AURC |
| Domain generalization | Multi-site / external [40][41][44] | Internal random split only | **No external validation** | BraTS-Africa external test; de-duplicated UPenn / UCSF optional |
| Evaluation metrics | WT/TC/ET Dice, HD95 with BraTS penalties, lesion-wise [51] | NCR/ED/ET in notebook; WT/TC/ET in README only; HD95 NaN-excluded | Non-comparable | One metric implementation, BraTS convention, and a lesion-wise variant |
| Statistics | Paired tests, bootstrap, ranking stability [37] | Normal CI; one unreported p-value | Weak | Wilcoxon, bootstrap, Holm correction (§17) |
| Explainability | Mostly qualitative | None | — | Not recommended |
| Inference efficiency | Rarely reported fairly [10] | 6.4 s/case, 2.2 GB allocated on T4 (fp32) | Fine | Report it; do not claim "real-time" |
| Clinical workflow | Volumetry, RANO [49][50] | Web viewer, volumes, 3D mesh | Engineering only | Use volumetry for the volume-error metric |
| Visualization | — | Strong (multiplanar, overlays) | — | Use for qualitative figures |
| Reproducibility | Code + configuration + splits + seeds | Configuration, split CSV and fingerprint are good; evaluation script missing; not bit-reproducible | Partial | §18 checklist |

---

## 10. Potential Novel Contributions (in the current project)

| Candidate contribution | Classification | Why |
|---|---|---|
| Multimodal processing (4-channel early fusion) | Already common | Standard since BraTS 2015 [1] |
| Preprocessing (per-case foreground z-score, bounding-box crop) | Already common | Taken directly from nnU-Net [6] |
| Architecture (plain 3D U-Net) | Already common | [4][6] |
| Loss (CE + foreground soft Dice) | Already common | [6] |
| Inference (Gaussian sliding window) | Already common | [6] |
| Post-processing (per-class CC filtering) | Already common | [7][8] use similar |
| Quality control of the dataset (fingerprinting, label checks) | Engineering, not research | Good practice |
| Uncertainty | Absent | — |
| Efficient inference (6 s/case on T4) | Insufficient for publication | Not compared against anything |
| Clinical visualization, voice assistant | Engineering | A software feature |
| Model + application integration with bit-exact parity check | Genuinely interesting *engineering*; insufficient for a research paper | Could be a 1-paragraph reproducibility contribution or a demo-track paper. Not a scientific finding |
| Reproducibility (config fingerprint, strict checkpoint loading) | Engineering | Supports the paper; is not the paper |

**Explicit conclusion:** nothing in the current implementation is novel enough for a research paper. The contribution has to come from **new experiments** built on this pipeline.

---

## 11. Research Directions

Four directions are presented. Direction 1 is the most scientifically meaningful; Directions 2–3 are cheaper fallbacks; Direction 4 is not recommended but is included for completeness.

### Direction 1: Sequence-level reliability (degraded, wrong, or missing sequences), intervention, and detection

- **Research question:** When a single MRI sequence is present but degraded or wrong, how much does a standard 3D U-Net's WT/TC/ET segmentation degrade? Does sequence-dropout-plus-degradation training reduce this? Can a cheap case-level signal detect the remaining failures, in-distribution and on external data?
- **Hypotheses:**
  - H1: T1ce degradations and swaps disproportionately harm ET/TC; FLAIR and T2 degradations harm WT.
  - H2: Robust training reduces the worst-decile Dice loss without reducing clean-data Dice by more than a pre-registered margin (1 Dice point).
  - H3: Ensemble or TTA disagreement detects failures (Dice < 0.5 on ET or TC) with higher AUROC and lower AURC than max-softmax entropy, and this ordering holds on BraTS-Africa.
- **Novelty vs prior work:**
  - [27][28] study absent sequences only.
  - [34] studies whole-image corruptions without an intervention or per-sequence analysis.
  - [33] is generic failure detection.
  - This direction combines per-sequence degradations and swaps, an intervention, detection, and external validation.
- **Method changes:** a degradation module (inference-time and augmentation-time); a sequence-dropout option; TTA; small ensemble (3 seeds); case-level uncertainty aggregation. The architecture is unchanged.
- **Experiments, baselines, ablations, metrics, statistics:** §12–§17.
- **Expected result:** a clear sensitivity map, a significant reduction in worst-case loss for the robust model, and a failure detector with AUROC meaningfully above 0.5 that transfers externally.
- **Failure result:** any of the following falsifies the corresponding hypothesis.
  - No per-sequence differences.
  - Robust training costs more than 1 point of clean Dice with no worst-case gain.
  - Detector AUROC ≈ 0.5, or collapses on external data.
  - All of these are still reportable as negative results.
- **Publication strength:** moderate. It rests on careful design and external validation rather than on method novelty. The main reviewer risk is "incremental over [28][34]", which is why the paper must make the per-sequence and detection framing explicit.

### Direction 2: Evaluation-protocol sensitivity for BraTS segmentation

- **Research question:** How much do BraTS results and model rankings change with checkpoint-selection leakage, HD95 empty-mask convention, label vs region metrics, and case-wise vs lesion-wise scoring?
- **Hypothesis:** protocol choices shift absolute metrics by amounts comparable to or larger than typical architecture gains (about 0.5–2 Dice points [8][14]), and can flip pairwise rankings.
- **Novelty:** BraTS-specific quantification of the general pitfalls in [10][37][38].
- **Method:** 2–3 models (current U-Net, region-based U-Net, nnU-Net) scored under every protocol variant.
- **Experiments:** a grid of protocol variants, with selection done on (i) the test set itself vs (ii) a locked validation split.
- **Baselines:** the models themselves.
- **Ablation:** each protocol factor toggled independently.
- **Metrics:** Dice, HD95 (both conventions), lesion-wise Dice/HD95, Kendall τ of rankings.
- **Statistics:** bootstrap ranking stability; paired Wilcoxon.
- **Expected result:** measurable optimism from selection on the test set, and large HD95 shifts from the NaN-vs-374 convention.
- **Failure result:** protocol effects are much smaller than 0.5 Dice points. That would still be a useful null result.
- **Publication strength:** modest. Very feasible and hard to reject on validity grounds.

### Direction 3: Compute-budgeted recipe ablation on a single T4

- **Research question:** Under a fixed GPU-hour budget, which recipe components (region-based outputs, epochs, patch size, augmentation set, TTA, ensembling) account for the gap between our U-Net and nnU-Net?
- **Hypothesis:** most of the TC/ET gap comes from training budget and region-based training, not architecture.
- **Novelty:** low. The resource-limited framing is relevant to settings like BraTS-Africa [43].
- **Publication strength:** low–moderate. Best treated as a section within Direction 1 (the baseline-strengthening step), not a standalone paper.

### Direction 4 (not recommended): Attention / transformer variant of the U-Net

This is the "add a transformer" direction; the table below explains why it is not a contribution.

### Why "add a transformer" is not research

| Change | Would it be meaningful research? | Why |
|---|---|---|
| Add attention gates | No | [11] (2018) and axial attention in [8]; "minor" gains |
| Replace the encoder with Swin / ViT | No | ≈ nnU-Net within fold noise [14]; [10] |
| Add a Mamba block | No | [10] finds no reliable gain |
| Add another conv block or widen | No | Scaling a CNN is exactly what [10] recommends as a baseline, so it is not a contribution |
| Change the loss | Rarely | Many variants; small Dice changes; needs strong evidence of a specific failure being fixed |
| New activation | No | No literature basis |
| +0.5 Dice on the internal split | No | Within fold variance [14], and our split is selection-contaminated (§3.4) |

---

## 12. Recommended Experiments (full design for Direction 1)

### 12.1 Dataset and split

- **Development pool:** BraTS 2021 training release (1,251 cases).
- **Locked test set (new protocol):**
  - Keep the existing 250-case split as the **test set for all newly trained models**. *(Superseded 2026-10-17: those 250 cases selected the legacy checkpoint and their per-case results were inspected, so they are exploratory and selection-contaminated, not an untouched test set. The proposed locked test set is a fresh internal hold-out from the outcome-unseen legacy-training cases (no segmentation prediction or score in the records); see `prereg_v1.md` §4 and `confirmatory_cohort_proposal.md`.)*
  - All model selection for new models happens on a validation split drawn from the 1,001 training cases (for example 5-fold CV, or a fixed 850/151 train/val split with a published CSV).
  - **Caveat for the paper:** the *current* epoch-28 checkpoint was selected on these 250 cases, so its test numbers are optimistic. Either retrain it under the new protocol (recommended) or label it explicitly as selection-contaminated.
- **Institution-stratified analysis (optional, verify first):**
  - FeTS provides institution partitions for BraTS-derived data [41].
  - Whether these map to BraTS 2021 IDs must be verified before use. If they do not, report "institution information unavailable."
- **External test:** BraTS-Africa labeled cases [42][43] (60 labeled SSA cases were used in [43]; verify the current count on the challenge platform).
- **Optional second external set:** RHUH-GBM pre-operative scans (40 patients, subregion labels) [48]. Also UPenn-GBM, *only after* removing any case that is in BraTS 2021 [46].
- **Do not use UCSF-PDGM as external** unless overlap is resolved [45].

### 12.2 Models (training runs)

| ID | Model | Purpose |
|---|---|---|
| M0 | Current U-Net recipe, retrained under the new protocol (seed 0) | Reference |
| M1 | M0 + sequence dropout (each sequence dropped with p = 0.1–0.25, zero-filled) | Replicates [28]-style intervention |
| M2 | M0 + per-sequence degradation augmentation (noise, blur/low-resolution, bias field, ghosting) | Degradation intervention |
| M3 | M0 + dropout + degradation (full robust model) | Main intervention |
| B1 | nnU-Net 3d_fullres default (BraTS 2021 training fold) | Strong classical baseline [6] |
| B2 | Region-based variant of M0 (WT/TC/ET sigmoid) | Known-strong recipe component [7] |
| B3 (if compute allows) | Swin UNETR (MONAI) | Modern baseline [14] |
| E | M0 and M3 each × 3 seeds | Ensemble and seed variance |

**Budget estimate** (to be measured; the notebook does not log epoch time):
- Assume about 20 min/epoch on a T4 with AMP. That gives about 10 GPU-hours per 30-epoch run.
- Kaggle provides about 30 GPU-hours per week, so roughly 3 runs per week.
- The minimal set (M0, M3, B1, plus 2 extra seeds each for M0 and M3) is 7 runs, about 70 GPU-hours.

### 12.3 Part A: per-sequence degradation benchmark (inference only)

Apply each degradation to **one sequence at a time** (T1, T1ce, T2, FLAIR) on the test set.

| Degradation | Levels | Realism rationale |
|---|---|---|
| Absent (zero-filled) | 1 | Missing acquisition [27][28] |
| Gaussian / Rician noise | σ = 0.05 / 0.10 / 0.20 of brain SD (matching [34]) | Low SNR, lower-quality acquisitions [42] (BraTS-Africa is 1.5 T, not low-field; corrected 2026-10-17) |
| Blur / low-resolution (anisotropic downsample ×2, ×4 in slice direction, then upsample) | 3 | Thick-slice 2D clinical protocols |
| Multiplicative bias field | peak swing 0.3 / 0.5 / 0.8 [34] | Coil inhomogeneity |
| Motion-like k-space ghosting | 3 | Patient motion (cited in [26]) |
| Contrast absent: T1ce replaced by T1 | 1 | Contraindicated gadolinium [29] |
| Sequence swap (T2 ↔ FLAIR; T1 ↔ T1ce) | 2 | Mislabeled DICOM series |

- **Size:** 4 sequences × (1 + 3 + 3 + 3 + 3) + 1 + 2 ≈ 55 conditions.
- **Cost:** at about 6.4 s/case × 250 cases ≈ 27 min per condition, the full grid is about 25 GPU-hours per model.
- **To fit budget:** use AMP inference and/or a fixed, published 100-case stratified test subset for the full grid. Keep the full 250 for the clean and absent conditions.

### 12.4 Part B: intervention comparison

Compare M0 vs M1 vs M2 vs M3 on:
- clean test data;
- the degradation grid;
- the external set.

The primary comparisons are **M3 vs M0** (does robustness training help?) and **M3 vs M1** (does degradation augmentation add anything beyond dropout [28]?).

### 12.5 Part C: failure detection

- **Case-level signals:**
  1. Mean voxel entropy within the predicted tumor, plus a boundary band.
  2. TTA disagreement: sagittal flip plus mild intensity perturbation, 4–8 passes, pairwise Dice.
  3. 3-seed ensemble pairwise Dice (following [33]).
  4. Predicted-volume inconsistency across TTA.
- **Target:** case-level failure, defined as ET Dice < 0.5 or TC Dice < 0.5 (pre-registered; with a sensitivity analysis at 0.3 and 0.7).
- **Metrics:** AUROC, AURC (risk–coverage), and the selective Dice at 80% and 90% coverage.
- **Evaluation data:** test-clean, test-degraded, external.

### 12.6 Generalization

- Report all results **per dataset** and **per site** where available.
- Report worst-decile Dice and the fraction of cases with Dice < 0.5 alongside the mean, following [41].

---

## 13. Baseline Models

| Baseline | Why required | Feasibility |
|---|---|---|
| Current U-Net (M0), retrained | The subject of the study | Yes |
| nnU-Net 3d_fullres (B1) | Reviewers will require the de facto standard [6][10] | 1 fold is feasible on a T4 at reduced epochs. Report the budget honestly; a full 1000-epoch run is ~days |
| Sequence-dropout U-Net (M1) | Closest prior intervention [28] | Yes |
| Region-based U-Net (B2) | Isolates a known recipe gain [7] | Yes |
| Swin UNETR (B3) | Optional modern baseline [14] | Memory-heavy on a T4; optional |
| Missing-modality specialist (for example mmFormer [23]) | Only if claiming superiority on absent modalities, **which Direction 1 should not claim** | Not required |

---

## 14. Ablation Studies

```
M0  baseline recipe
 ├─ M0 + sequence dropout                 (M1)   → effect of dropout alone
 ├─ M0 + degradation augmentation         (M2)   → effect of degradation aug alone
 └─ M0 + dropout + degradation            (M3)   → combined
      ├─ M3 − swap-type augmentation              → is swap robustness learned or detected?
      └─ M3 region-based                           → interaction with output formulation
Failure detection:
 entropy  vs  TTA  vs  3-seed ensemble  vs  ensemble + TTA
Aggregation: mean-over-tumor  vs  boundary-band  vs  volume-variance
```

**What makes the results causal:**
- Every arm uses the same split, seed set, epoch budget and augmentation probabilities except the manipulated factor.
- Report ≥ 3 seeds for M0 and M3.

---

## 15. Evaluation Metrics

| Metric | Why necessary |
|---|---|
| Dice WT / TC / ET (BraTS regions) | Comparability with all BraTS literature [1][3][7] |
| HD95 WT / TC / ET, **with the BraTS convention** (FP on empty reference → 374 mm; both empty → 0) [51] | Boundary accuracy. NaN exclusion hides the worst failures |
| Lesion-wise Dice / HD95 (BraTS 2023) [51] | Multifocal disease; small-lesion misses |
| Volume error (mL, absolute and signed) for WT / ET | Clinically used volumetry [28][49]. Kofler shows Dice alone misses expert judgement [39] |
| Sensitivity and precision per region | Separates under- from over-segmentation, which is especially important under degradation |
| ET-presence detection (AUROC or sensitivity/specificity) | 33 cases have no ET; empty-reference behaviour [37][38] |
| Worst-decile Dice; % of cases with Dice < 0.5 | Robustness is about tails [41] |
| ECE (voxel-level within the brain) | Calibration [32] |
| Failure-detection AUROC, AURC, selective Dice | [33] |
| Inference time per case, peak GPU memory, parameters | Fair-compute reporting [10] |

**Do not report:** specificity (trivially about 1), or pooled-voxel Dice.

---

## 16. Robustness / Generalization Experiments

| Axis | Experiment | Data |
|---|---|---|
| Missing modality | Zero-fill each sequence; also all 15 subsets for M0 and M3 only (for comparison with [27]) | Test |
| Noisy modality | Noise at 3 levels, per sequence | Test |
| Degraded image | Blur and bias field at 3 levels, per sequence | Test |
| Reduced resolution | Slice-direction ×2 / ×4 | Test |
| Intensity perturbation | Gamma and scaling at test time (augmentation already covers this partly, so expect a small effect: a sanity check) | Test |
| Wrong sequence | T2 ↔ FLAIR, T1 ↔ T1ce swaps; T1ce → T1 (no contrast) | Test |
| Cross-population | Clean inference plus failure detection | BraTS-Africa [42][43] |
| Cross-center | Per-institution breakdown if FeTS mapping is verified [41] | BraTS 2021 |
| Extra external (optional) | Subregion labels | RHUH-GBM [48]; UPenn after de-duplication [46] |

---

## 17. Statistical Analysis

- **Unit of analysis:** the case (patient). Never pooled voxels.
- **Paired comparisons** (for example M3 vs M0 on the same cases): two-sided **Wilcoxon signed-rank** test per region and condition, with the **Hodges–Lehmann median difference** and a 95% bootstrap CI (10,000 case resamples).
- **Multiple comparisons:** Holm–Bonferroni within each family (for example across the 55 degradation conditions). Report both adjusted and unadjusted p-values.
- **Non-inferiority on clean data:** pre-register a 1.0 Dice-point margin. Test whether the lower 95% CI bound of (M3 − M0) is above −1.0.
- **Seeds:** report mean ± SD across ≥ 3 training seeds. Include seed variance when interpreting any effect below about 1 Dice point.
- **Failure detection:** bootstrap CIs for AUROC and AURC. Use a paired bootstrap for detector-vs-detector comparisons (DeLong is acceptable for AUROC).
- **Ranking stability (Direction 2):** bootstrap Kendall τ.
- **External set:** its small size (tens of cases) means CIs will be wide. Report them and do not over-interpret.
- **Never:** rely on a single mean Dice; use normal CIs on bounded, skewed Dice distributions; or test on the selection set.

---

## 18. Reproducibility Requirements

| Item | Present now | Missing / action |
|---|---|---|
| Code for training | Notebook (monolithic, Kaggle-specific) | Export to a scripted `ml/` package or a single `.py`; tag a release |
| Configuration | `config.json` per run; frozen `config.py` | Commit the per-run configs for every paper model |
| Seeds | 42 (split and global) | Fix the `worker_init_fn` reseeding (include the epoch); record seeds per run; state that training is not bit-deterministic |
| Dataset split | Stored on Kaggle, not in the repo | **Commit `train/val/test` CSVs** of case IDs |
| Preprocessing | Code plus parity script | OK |
| Checkpoints | `models/*.pth` with fingerprint `af663316e8bd` | Record the full SHA-256; publish weights if the licence allows |
| Environment | Versions printed in the notebook | Commit a lock file (`requirements.txt` with exact versions) plus the Kaggle image tag |
| Hardware | T4 (notebook) | Report GPU and GPU-hours per run |
| Inference settings | 128³, overlap 0.5, σ 0.125, CC ≥ 50 | Report them; add TTA settings for the uncertainty study |
| Evaluation scripts | Notebook metrics; app `MetricsService` (different HD95) | **Single committed evaluation script** implementing the BraTS convention, tested against hand-computed cases; commit per-case CSVs |
| Degradation module | — | Commit it with fixed seeds and parameter tables |
| External data provenance | — | Document versions, case IDs and overlap checks |

---

## 19. Threats to Validity

1. **Selection on the test set.** The current reported metrics come from the set used for selection. Mitigation: new locked protocol (§12.1).
2. **Insufficient external validation.** Mitigation: BraTS-Africa, plus an optional second set.
3. **Small external sample.** Mitigation: report CIs; frame external results as supporting evidence, not proof.
4. **Unfair baselines.** A budget-starved nnU-Net would inflate our results, and an over-tuned proposed model would do the same. Mitigation: equal GPU-hours or honest reporting of the budget.
5. **Inconsistent preprocessing across datasets.** BraTS-Africa is BraTS-preprocessed; RHUH and UPenn need the same pipeline (co-registration, skull-stripping, 1 mm). Mitigation: document the pipeline used for each.
6. **Metric implementation errors.** There are two HD95 implementations today. Mitigation: one tested script.
7. **Hyperparameter tuning leakage.** Degradation levels and failure thresholds must be fixed *before* looking at test results (pre-registration in the repo).
8. **Synthetic degradations may not match real artifacts.** Mitigation: the external real-world set; state this limitation.
9. **Cherry-picked qualitative examples.** Mitigation: show predefined percentiles (best, median, worst) per condition.
10. **Lack of ablation or seed variance.** Mitigation: §14, ≥ 3 seeds.
11. **Checkpoint inconsistency.** Mitigation: every reported number is tied to a checkpoint SHA.

---

## 20. IEEE Paper Positioning

- **Venue type:** IEEE conferences with medical-imaging or biomedical tracks. Examples include IEEE ISBI, IEEE EMBC, IEEE BIBM, and regional IEEE conferences.
- **Paper framing:** an *empirical reliability study with a tested intervention and failure-detection gate*. It is **not** a new-architecture paper.
- **Problem statement:** Brain-tumor segmentation networks are trained and evaluated on curated, complete, high-quality multi-sequence MRI. In practice, a single sequence may be noisy, low-resolution, motion-corrupted, acquired without contrast, or mislabeled. Unlike a missing file, these inputs produce plausible masks without warning.
- **Research question:** see Direction 1.
- **Hypotheses:** H1–H3 (§11).
- **Contributions:** see §22.
- **Methodology:** a standard 3D U-Net pipeline; per-sequence degradation benchmark; robust training arms; case-level uncertainty; failure detection with risk–coverage; locked test set plus external set.
- **Experiments:** §12–§16.
- **Results required:** the tables and figures in §24–§25. All hypotheses are tested with the §17 statistics.
- **Limitations:**
  - Synthetic degradations.
  - Small external set.
  - A single architecture family.
  - Training budget below nnU-Net defaults.
  - No prospective or clinical evaluation.
- **Future work:** real artifact cohorts; prospective QC deployment; post-treatment scans (BraTS 2024 [52]); other tumor types (GoAT [44]).

---

## 21. Candidate Paper Titles

1. *Silent Failures from Degraded MRI Sequences in 3D U-Net Brain Tumor Segmentation: Sensitivity, Robust Training, and Case-Level Detection*
2. *Beyond Missing Modalities: Per-Sequence Degradation Robustness and Failure Detection for Glioma Segmentation*
3. *Does Sequence-Dropout Training Make Glioma Segmentation Reliable? A Per-Sequence Degradation and External Validation Study*
4. *Detecting Unreliable Glioma Segmentations Caused by Corrupted or Mislabeled MRI Sequences*
5. *How Much Does Evaluation Protocol Change BraTS Results? A Controlled Study of Selection, Metric, and Empty-Mask Conventions* (Direction 2)

---

## 22. Proposed Contributions

Each contribution below is conditional on the corresponding experiment succeeding.

1. **A per-sequence degradation benchmark** for BraTS-format glioma segmentation: about 55 conditions covering absent, noisy, blurred, low-resolution, bias-field, ghosting, no-contrast, and swapped sequences. Released as code with fixed seeds.
2. **A controlled comparison of robustness interventions** (sequence dropout, degradation augmentation, and both), with seed variance and a pre-registered non-inferiority margin on clean data.
3. **A failure-detection evaluation** (entropy, TTA, and ensemble signals) for ET/TC failures, reported with AUROC, AURC and selective Dice, in-distribution and on an external population.
4. **A reproducible evaluation protocol:** locked test split, a single BraTS-convention metric implementation, and committed per-case results.

**Not claimed as contributions:** the architecture, the preprocessing, or the web application.

---

## 23. Implementation Roadmap

**Week 1: fix evaluation and protocol (no GPU needed)**
- Code:
  - Write a single evaluation script: WT/TC/ET, BraTS HD95 convention, lesion-wise metrics, volume error. Unit-test it on synthetic spheres.
  - Fix `worker_init_fn` to include the epoch.
  - Export the notebook training code to a script.
- Data: commit the split CSVs and define the train/val sub-split within the 1,001 training cases.
- Evaluation: re-score the existing 20- and 30-epoch checkpoints on the 250 cases with the new script, labelled "selection-contaminated."
- Pre-register: hypotheses, degradation levels, failure threshold, non-inferiority margin.

**Week 2: degradation module and baseline training**
- Implement the per-sequence degradations (inference plus augmentation). Visually QC each level.
- Start training M0 (seed 0) and B1 (nnU-Net, one fold at a budget matched to M0 or stated explicitly).

**Week 3: robust arms**
- Train M1 and M3. M2 if compute allows.
- Obtain BraTS-Africa access and verify the case count and labels.

**Week 4: seeds and TTA**
- Train M0 and M3 with seeds 1 and 2.
- Implement TTA, ensemble inference, and the case-level uncertainty signals.

**Week 5: Part A and B evaluation**
- Run the degradation grid on the test subset for M0, M1, M3 and B1.
- Run statistics.

**Week 6: Part C and external evaluation**
- Failure detection (AUROC, AURC) on clean, degraded and external data.
- External clean evaluation.

**Week 7: analysis and figures**
- Ablation table, sensitivity heatmaps, risk–coverage curves, qualitative panels (predefined percentiles).

**Week 8: writing and reproducibility package**
- Draft the paper. Commit per-case CSVs, configurations, checkpoint SHAs, and the environment lock.

**Directions 2 and 3:** Direction 2 can be done largely in Weeks 1 and 5 from the same runs. Direction 3 is Week 2's baseline work written up.

---

## 24. Figures Required

1. Pipeline and degradation overview schematic (one sequence degraded at a time).
2. Example degradations per sequence and level (a fixed case).
3. **Per-sequence × degradation heatmap** of ΔDice (WT / TC / ET) for M0 and for M3.
4. Distribution plots (violin or box) of per-case Dice: clean vs worst conditions, M0 vs M3.
5. **Risk–coverage curves** for each failure detector: in-distribution, degraded, external.
6. Uncertainty vs Dice scatter per region, with the failure threshold marked.
7. Qualitative panels at predefined percentiles (best, median, worst) for a clean case and a swapped-sequence case, showing prediction, ground truth and uncertainty map.
8. Clean-data calibration (reliability diagram) for M0 vs M3.

---

## 25. Tables Required

1. Dataset summary: n, source, split, preprocessing, and overlap checks.
2. Training configurations and GPU-hours per model.
3. Clean-test results: Dice, HD95 (BraTS convention), and volume error for all models, mean ± SD across seeds with 95% CI.
4. Missing-sequence results (single-sequence absent, and all 15 subsets for M0 and M3), compared with [27] qualitatively.
5. Degradation summary: worst-condition ΔDice per sequence; significance after Holm correction.
6. Ablation table (M0 / M1 / M2 / M3).
7. Failure detection: AUROC, AURC, and selective Dice at 80% and 90% coverage, per detector and dataset.
8. External-set results.
9. Compute: parameters, inference s/case, peak memory, TTA/ensemble cost.

---

## 26. Claims That Require Evidence

| Claim | Evidence required | Current status |
|---|---|---|
| "State-of-the-art" | Better than current top results on the *same official* test set, or a fair same-split nnU-Net comparison with significance | **Not supported** |
| "Clinically validated" | Prospective or clinical-reader study, clinical endpoint, regulatory-grade protocol [50] | **Not supported. Never claim this** |
| "Doctor-level performance" | Comparison against multiple expert readers on the same cases (inter-rater agreement) | **Not supported** |
| "Generalizes to hospitals / other centers" | Multi-site external test with per-site results [40][41] | **Not supported** (internal split only) |
| "Robust" | Robust *to what*, measured: specific degradations with CIs, and worst-case metrics | **Not supported** until §12 |
| "Real-time" | A latency requirement plus measured end-to-end latency meeting it | **Not supported**. Say "≈ 6 s per case on a T4 (fp32)" |
| "Explainable" | Validated explanation method with a faithfulness evaluation | **Not supported. Do not use** |
| "Accurate" | Always quantify: "Dice X (95% CI) on dataset Y, split Z" | Use only with numbers |
| "Held-out validation" | Data never used for selection | **Incorrect today.** README heading must change |
| "Outperforms nnU-Net / transformers" | Same split, equal or declared budget, paired test, ≥ 3 seeds | **Not supported** |
| "Detects failures" | AUROC and AURC with CIs, including external data | Not yet measured |

---

## 27. Research Risks

Risks are ranked by the harm they would do to the paper's validity.

| Rank | Risk | Mitigation |
|---|---|---|
| **CRITICAL** | Reporting metrics from the selection set as test performance | New locked protocol; retrain M0 |
| **CRITICAL** | Novelty rejected as incremental over [28] and [34] | Explicit per-sequence, swap, intervention and detection framing; cite them prominently; include swaps and external data, which neither has |
| **HIGH** | No external data access or too few cases | Apply to BraTS-Africa in Week 1; RHUH-GBM as backup |
| **HIGH** | Compute: nnU-Net baseline under-trained, looking like a strawman | Declare budgets; match GPU-hours; state the limitation |
| **HIGH** | Metric implementation errors (HD95) | Single tested script |
| **HIGH** | External-set overlap with BraTS 2021 (UCSF, UPenn) | Case-level de-duplication before use [45][46] |
| **MEDIUM** | Synthetic degradations unrealistic | Parameter choices grounded in [34]; real external data |
| **MEDIUM** | Test-set overfitting through repeated looks at the degradation grid | Pre-registration; fixed grid |
| **MEDIUM** | Seed variance swamps effects | ≥ 3 seeds; non-inferiority framing |
| **MEDIUM** | Missing statistics or ablation | §14 and §17 are mandatory |
| **LOW** | Cherry-picked figures | Predefined percentiles |
| **LOW** | Environment drift on Kaggle | Lock versions; record the image |

---

## 28. Final Research Gap Matrix

| Research gap | Evidence | Existing solutions | Remaining problem | My project fit | Experiment difficulty | Potential contribution |
|---|---|---|---|---|---|---|
| **A. Degraded or wrong sequence: silent failure** | [8][27][28][33][34] | Dropout for absent sequences [28]; whole-image corruption + ensemble [34] | Per-sequence degradation and swap sensitivity; intervention; detection; external | **High.** The pipeline is ready; the architecture is unchanged; T4-feasible | Medium (about 70–100 GPU-hours) | **Medium** (potentially novel combination) |
| B. ET/TC failure detection under external shift | [30][31][33][44] | Ensemble / TTA / entropy [31][33] | Subregion-specific, external | High (part of A) | Medium | Medium (merged with A); Low alone |
| C. BraTS evaluation-protocol sensitivity | [10][37][38][51] | General metric guidance | BraTS-specific magnitudes; ranking flips | Very high (uses existing checkpoints) | Low | Low–Medium |
| D. Compute-budgeted recipe | [6][10][43] | nnU-Net defaults | Single-GPU trade-off curve | High | Low–Medium | Low–Medium |
| Absent-modality fusion | [21]–[28] | Many | Little | Low | — | **Saturated** |
| New architecture | [10][14][17] | Many | — | Low | — | **Saturated** |
| Explainability | — | — | Insufficient evidence | Low | — | **Unsupported** |
| Real-time | — | — | No requirement shown | — | — | **Unsupported** |

---

## 29. Recommended Next Steps

These are the trade-offs to bring to the mentor, not a single verdict.

| Direction | Scientific relevance | Literature gap | Novelty | Feasibility | Reproducibility | Ablation strength | Compute | IEEE-conference suitability |
|---|---|---|---|---|---|---|---|---|
| 1. Sequence-level reliability | High (silent failures) | Real, narrow | Moderate (combination) | Medium | High if §18 is followed | Strong (clean factorial arms) | ~70–100 GPU-hours | Good fit for ISBI / EMBC-type venues **if** external data is obtained |
| 2. Protocol sensitivity | Medium | Real, general | Low–moderate | Very high | Very high | Strong | Low | Acceptable as a methodology paper; reviewers may call it "known in principle" |
| 3. Compute-budgeted recipe | Medium (resource-limited settings) | Weak | Low | High | High | Strong | Medium | Weakest standalone; best folded into 1 |

**What evidence each direction needs:**
- **Direction 1:** external data access, ≥ 3 seeds, a pre-registered grid, and a clear differentiation from [28][34].
- **Direction 2:** at least 2–3 genuinely different models, and at least one realistic ranking comparison.
- **Direction 3:** equal-budget nnU-Net runs.

**Immediate actions (independent of the chosen direction):**
1. Rename the README "Held-Out Validation" heading, and stop describing the 250 cases as a test set.
2. Commit a single evaluation script plus per-case CSVs for both checkpoints.
3. Commit the split CSVs; carve out an internal validation split; pre-register.
4. Request BraTS-Africa data access now. It is the long-lead item.
5. Decide Direction 1 vs 2 with the mentor. Most early work (items 1–3) is shared.

---

## 30. References

**Verification status key**
- **V-web:** title, venue and link confirmed against a primary page in this analysis.
- **V-known:** canonical paper; DOI not re-fetched in this session. Spot-check before submission.
- **UNVERIFIED:** incomplete metadata; do not use as primary evidence.
- Preprints are marked *arXiv*. They are not peer-reviewed; cite them as such.

[1] B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)," *IEEE Transactions on Medical Imaging*, vol. 34, no. 10, 2015. DOI: 10.1109/TMI.2014.2377694. [IEEE Xplore](https://ieeexplore.ieee.org/document/6975210) · [DOI](https://doi.org/10.1109/TMI.2014.2377694) — V-known

[2] S. Bakas et al., "Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features," *Scientific Data*, vol. 4, 170117, 2017. DOI: 10.1038/sdata.2017.117. [DOI](https://doi.org/10.1038/sdata.2017.117) — V-known

[3] U. Baid et al., "The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification," *arXiv:2107.02314*, 2021. [arXiv](https://arxiv.org/abs/2107.02314) — V-web

[4] Ö. Çiçek et al., "3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation," *MICCAI 2016*, LNCS 9901. DOI: 10.1007/978-3-319-46723-8_49. [DOI](https://doi.org/10.1007/978-3-319-46723-8_49) — V-known

[5] K. Kamnitsas et al., "Efficient multi-scale 3D CNN with fully connected CRF for accurate brain lesion segmentation," *Medical Image Analysis*, vol. 36, 2017. DOI: 10.1016/j.media.2016.10.004. [DOI](https://doi.org/10.1016/j.media.2016.10.004) — V-known

[6] F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, K. H. Maier-Hein, "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation," *Nature Methods*, vol. 18, 2021. DOI: 10.1038/s41592-020-01008-z. [Nature](https://www.nature.com/articles/s41592-020-01008-z) · [DOI](https://doi.org/10.1038/s41592-020-01008-z) — V-known

[7] F. Isensee, P. F. Jaeger, P. M. Full, P. Vollmuth, K. H. Maier-Hein, "nnU-Net for Brain Tumor Segmentation," *BrainLes 2020 (MICCAI workshop)*, LNCS 12659, 2021. [arXiv](https://arxiv.org/abs/2011.00848) — V-web (numbers from the abstract). Springer DOI to be confirmed.

[8] H. M. Luu, S.-H. Park, "Extending nn-UNet for brain tumor segmentation," *BrainLes 2021 (MICCAI workshop)*, 2022. [arXiv](https://arxiv.org/abs/2112.04653) — V-web (Table 2 values read from the PDF). Springer DOI to be confirmed.

[9] A. Myronenko, "3D MRI brain tumor segmentation using autoencoder regularization," *BrainLes 2018*, LNCS 11384, 2019. DOI: 10.1007/978-3-030-11726-9_28. [arXiv](https://arxiv.org/abs/1810.11654) · [DOI](https://doi.org/10.1007/978-3-030-11726-9_28) — V-web (test Dice from the PDF); DOI V-known

[10] F. Isensee et al., "nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation," *MICCAI 2024*, LNCS 15009. DOI: 10.1007/978-3-031-72114-4_47. [Springer](https://link.springer.com/chapter/10.1007/978-3-031-72114-4_47) · [MICCAI OA](https://papers.miccai.org/miccai-2024/562-Paper2847.html) · [DOI](https://doi.org/10.1007/978-3-031-72114-4_47) — V-web

[11] O. Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas," *MIDL 2018*. [arXiv](https://arxiv.org/abs/1804.03999) — V-known. Not a brain-tumor paper; cited only for the attention mechanism.

[12] W. Wang, C. Chen, M. Ding, H. Yu, S. Zha, J. Li, "TransBTS: Multimodal Brain Tumor Segmentation Using Transformer," *MICCAI 2021*, LNCS 12901, pp. 109–119. DOI: 10.1007/978-3-030-87193-2_11. [Springer](https://link.springer.com/chapter/10.1007/978-3-030-87193-2_11) · [arXiv](https://arxiv.org/abs/2103.04430) — V-web (numbers from the PDF)

[13] A. Hatamizadeh et al., "UNETR: Transformers for 3D Medical Image Segmentation," *IEEE/CVF WACV 2022*. DOI: 10.1109/WACV51458.2022.00181. [DOI](https://doi.org/10.1109/WACV51458.2022.00181) — V-known

[14] A. Hatamizadeh, V. Nath, Y. Tang, D. Yang, H. R. Roth, D. Xu, "Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images," *BrainLes 2021*, 2022. DOI: 10.1007/978-3-031-08999-2_22. [Springer](https://link.springer.com/chapter/10.1007/978-3-031-08999-2_22) · [arXiv](https://arxiv.org/abs/2201.01266) — V-web (Tables 2–4 read from the PDF)

[15] S. Roy et al., "MedNeXt: Transformer-Driven Scaling of ConvNets for Medical Image Segmentation," *MICCAI 2023*. DOI: 10.1007/978-3-031-43901-8_39. [Springer](https://link.springer.com/chapter/10.1007/978-3-031-43901-8_39) — V-web

[16] J. Ma, F. Li, B. Wang, "U-Mamba: Enhancing Long-range Dependency for Biomedical Image Segmentation," *arXiv:2401.04722*, 2024. [arXiv](https://arxiv.org/abs/2401.04722) — V-known

[17] Z. Xing et al., "SegMamba: Long-Range Sequential Modeling Mamba for 3D Medical Image Segmentation," *MICCAI 2024*. DOI: 10.1007/978-3-031-72111-3_54. [Springer](https://link.springer.com/chapter/10.1007/978-3-031-72111-3_54) — V-web (authors beyond the first not verified here)

[18] "BrainSegFounder: Towards 3D foundation models for neuroimage segmentation," *Medical Image Analysis*, 2024. DOI: 10.1016/j.media.2024.103301. [PubMed](https://pubmed.ncbi.nlm.nih.gov/39146701/) · [arXiv](https://arxiv.org/abs/2406.10395) — V-web (title and venue). **Author list not verified here** (first author believed to be J. Cox; confirm).

[19] J. Ma et al., "Segment anything in medical images," *Nature Communications*, vol. 15, 654, 2024. DOI: 10.1038/s41467-024-44824-z. [DOI](https://doi.org/10.1038/s41467-024-44824-z) — V-known

[20] F. Putz et al., "The Segment Anything foundation model achieves favorable brain tumor auto-segmentation accuracy in MRI to support radiotherapy treatment planning," *Strahlentherapie und Onkologie*, 2024. DOI: 10.1007/s00066-024-02313-8. [Springer](https://link.springer.com/article/10.1007/s00066-024-02313-8) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/39503868/) — V-web

[21] M. Havaei, N. Guizard, N. Chapados, Y. Bengio, "HeMIS: Hetero-Modal Image Segmentation," *MICCAI 2016*. DOI: 10.1007/978-3-319-46723-8_54. [Springer](https://link.springer.com/chapter/10.1007/978-3-319-46723-8_54) — V-web

[22] Y. Ding, X. Yu, Y. Yang, "RFNet: Region-aware Fusion Network for Incomplete Multi-modal Brain Tumor Segmentation," *IEEE/CVF ICCV 2021*, pp. 3975–3984. [CVF Open Access](https://openaccess.thecvf.com/content/ICCV2021/html/Ding_RFNet_Region-Aware_Fusion_Network_for_Incomplete_Multi-Modal_Brain_Tumor_Segmentation_ICCV_2021_paper.html) — V-web

[23] Y. Zhang et al., "mmFormer: Multimodal Medical Transformer for Incomplete Multimodal Learning of Brain Tumor Segmentation," *MICCAI 2022*, LNCS 13435. DOI: 10.1007/978-3-031-16443-9_11. [Springer](https://link.springer.com/chapter/10.1007/978-3-031-16443-9_11) — V-web

[24] H. Liu, D. Wei, D. Lu, J. Sun, L. Wang, Y. Zheng, "M3AE: Multimodal Representation Learning for Brain Tumor Segmentation with Missing Modalities," *AAAI 2023*. [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/25253) · [arXiv](https://arxiv.org/abs/2303.05302) — V-web

[25] H. Wang et al., "Multi-Modal Learning With Missing Modality via Shared-Specific Feature Modelling," *IEEE/CVF CVPR 2023*. [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2023/html/Wang_Multi-Modal_Learning_With_Missing_Modality_via_Shared-Specific_Feature_Modelling_CVPR_2023_paper.html) — V-web

[26] H. B. Li et al., "The Brain Tumor Segmentation (BraTS) Challenge 2023: Brain MR Image Synthesis for Tumor Segmentation (BraSyn)," *arXiv:2305.09011*, 2023. [arXiv](https://arxiv.org/abs/2305.09011) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/37608932/) — V-web

[27] J. K. Ruffle, S. Mohinta, R. Gray, H. Hyare, P. Nachev, "Brain tumour segmentation with incomplete imaging data," *Brain Communications*, vol. 5, no. 2, fcad118, 2023. DOI: 10.1093/braincomms/fcad118. [OUP](https://academic.oup.com/braincomms/article/5/2/fcad118/7145873) · [DOI](https://doi.org/10.1093/braincomms/fcad118) — V-web

[28] M. Öchsner et al., "Robust Glioblastoma Segmentation and Volumetry Without T2-FLAIR: External Validation of Targeted Dropout Training," *arXiv:2602.20218*, 2026 (preprint). [arXiv](https://arxiv.org/abs/2602.20218) — V-web

[29] J. K. Ruffle et al., "Predicting brain tumour enhancement from non-contrast MR imaging with artificial intelligence: a multi-cohort retrospective diagnostic accuracy study," *arXiv:2508.16650*, 2025 (preprint). [arXiv](https://arxiv.org/abs/2508.16650) — V-web

[30] R. Mehta et al., "QU-BraTS: MICCAI BraTS 2020 Challenge on Quantifying Uncertainty in Brain Tumor Segmentation — Analysis of Ranking Scores and Benchmarking Results," *Machine Learning for Biomedical Imaging (MELBA)*, 2022:026. [MELBA](https://www.melba-journal.org/papers/2022:026.html) · [arXiv](https://arxiv.org/abs/2112.10074) — V-web

[31] A. Jungo, F. Balsiger, M. Reyes, "Analyzing the Quality and Challenges of Uncertainty Estimations for Brain Tumor Segmentation," *Frontiers in Neuroscience*, vol. 14, 282, 2020. DOI: 10.3389/fnins.2020.00282. [Frontiers](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00282/full) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/32322186/) — V-web

[32] A. Mehrtash, W. M. Wells, C. M. Tempany, P. Abolmaesumi, T. Kapur, "Confidence Calibration and Predictive Uncertainty Estimation for Deep Medical Image Segmentation," *IEEE Transactions on Medical Imaging*, vol. 39, no. 12, pp. 3868–3878, 2020. DOI: 10.1109/TMI.2020.3006437. [DOI](https://doi.org/10.1109/TMI.2020.3006437) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/32746129/) — V-web

[33] M. Zenk, D. Zimmerer, F. Isensee, J. Traub, T. Norajitra, P. F. Jäger, K. H. Maier-Hein, "Comparative benchmarking of failure detection methods in medical image segmentation: Unveiling the role of confidence aggregation," *Medical Image Analysis*, vol. 101, 103392, 2025. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1361841524003177) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/39657400/) — V-web

[34] R. D. Shet, C. Liang, L. Zhang, "Reliability analysis for BraTS-GoAT segmentation: a controlled robustness study of deep-ensemble uncertainty," *arXiv:2608.13223*, 2026 (preprint). [arXiv](https://arxiv.org/abs/2608.13223) — V-web

[35] V. E. Guarino et al., "Better than Average: Spatially-Aware Aggregation of Segmentation Uncertainty Improves Downstream Performance," *CVPR 2026* (per arXiv metadata). [arXiv](https://arxiv.org/abs/2603.29941) — V-web. Does not verifiably use BraTS; cited only for the aggregation method.

[36] "Detecting Silent Failures in Rare Tumor Segmentation: The Impact of Distributional Shift on Uncertainty-Aware Quality Assessment," Springer LNCS chapter, 2026. [Springer](https://link.springer.com/chapter/10.1007/978-3-032-30710-1_16) — **UNVERIFIED — DO NOT USE AS PRIMARY EVIDENCE** (authors and venue not confirmed; soft-tissue tumors, not glioma)

[37] L. Maier-Hein et al., "Metrics reloaded: recommendations for image analysis validation," *Nature Methods*, vol. 21, pp. 195–212, 2024. DOI: 10.1038/s41592-023-02151-z. [Nature](https://www.nature.com/articles/s41592-023-02151-z) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/38347141/) — V-web

[38] A. Reinke et al., "Understanding metric-related pitfalls in image analysis validation," *Nature Methods*, vol. 21, pp. 182–194, 2024. DOI: 10.1038/s41592-023-02150-0. [Nature](https://www.nature.com/articles/s41592-023-02150-0) — V-web

[39] F. Kofler et al., "Are we using appropriate segmentation metrics? Identifying correlates of human expert perception for CNN training beyond rolling the DICE coefficient," *MELBA*, 2023:002. [MELBA](https://www.melba-journal.org/papers/2023:002.html) · [arXiv](https://arxiv.org/abs/2103.06205) — V-web

[40] S. Pati et al., "Federated learning enables big data for rare cancer boundary detection," *Nature Communications*, vol. 13, 2022. DOI: 10.1038/s41467-022-33407-5. [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9722782/) · [DOI](https://doi.org/10.1038/s41467-022-33407-5) · [arXiv](https://arxiv.org/abs/2204.10836) — V-web (DOI V-known)

[41] M. Zenk et al., "Towards fair decentralized benchmarking of healthcare AI algorithms with the Federated Tumor Segmentation (FeTS) challenge," *Nature Communications*, vol. 16, 6274, 2025. DOI: 10.1038/s41467-025-60466-1. [Nature](https://www.nature.com/articles/s41467-025-60466-1) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12238412) — V-web

[42] M. Adewole et al., "The Brain Tumor Segmentation (BraTS) Challenge 2023: Glioma Segmentation in Sub-Saharan Africa Patient Population (BraTS-Africa)," *arXiv:2305.19369*, 2023. [arXiv](https://arxiv.org/abs/2305.19369) · [PMC](https://ncbi.nlm.nih.gov/pmc/articles/PMC10312814) — V-web. Dataset paper: *Radiology: AI*, DOI: 10.1148/ryai.240528 ([RSNA](https://pubs.rsna.org/doi/abs/10.1148/ryai.240528)); challenge results: *Neuro-Oncology Advances* ([OUP](https://academic.oup.com/noa/article/8/1/vdag082/8667669)). Author lists not verified.

[43] A. R. Amod et al., "Bridging the Gap: Generalising State-of-the-Art U-Net Models to Sub-Saharan African Populations," *arXiv:2312.11770*, 2023. [arXiv](https://arxiv.org/abs/2312.11770) — V-web

[44] T. Kirscher, V. Metzger, P. Meyer, X. Coubez, "Assessing nnU-Net Generalization across Brain Tumor Populations in BraTS-GoAT 2026," *arXiv:2609.15524*, 2026 (preprint). [arXiv](https://arxiv.org/abs/2609.15524) — V-web

[45] E. Calabrese et al., "The University of California San Francisco Preoperative Diffuse Glioma MRI Dataset," *Radiology: Artificial Intelligence*, 2022. DOI: 10.1148/ryai.220058. [RSNA](https://pubs.rsna.org/doi/full/10.1148/ryai.220058) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/36523646/) — V-web

[46] S. Bakas et al., "The University of Pennsylvania glioblastoma (UPenn-GBM) cohort: advanced MRI, clinical, genomics, & radiomics," *Scientific Data*, 2022. DOI: 10.1038/s41597-022-01560-7. [Nature](https://www.nature.com/articles/s41597-022-01560-7) — V-web

[47] S. R. van der Voort et al., "The Erasmus Glioma Database (EGD): Structural MRI scans, WHO 2016 subtypes, and segmentations of 774 patients with glioma," *Data in Brief*, vol. 37, 107191, 2021. DOI: 10.1016/j.dib.2021.107191. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2352340921004753) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/34159239/) — V-web

[48] S. Cepeda et al., "The Río Hortega University Hospital Glioblastoma dataset (RHUH-GBM)," *Data in Brief*, vol. 50, 109617, 2023. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2352340923007023) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/37808543/) — V-web

[49] P. Kickingereder et al., "Automated quantitative tumour response assessment of MRI in neuro-oncology with artificial neural networks: a multicentre, retrospective study," *The Lancet Oncology*, 2019. DOI: 10.1016/S1470-2045(19)30098-1. [Lancet](https://www.thelancet.com/journals/lanonc/article/PIIS1470-2045(19)30098-1/abstract) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/30952559/) — V-web

[50] "Artificial Intelligence for Response Assessment in Neuro Oncology (AI-RANO), part 2: recommendations for standardisation, validation, and good clinical practice," *The Lancet Oncology*, 2024. [Lancet](https://www.thelancet.com/journals/lanonc/article/PIIS1470-2045(24)00315-2/abstract) — Title and venue V-web; **authors not verified** (the page returned 403)

[51] A. Ferreira et al., "How we won BraTS 2023 Adult Glioma challenge? Just faking it! Enhanced Synthetic Data Augmentation and Model Ensemble for brain tumour segmentation," *arXiv:2402.17317*, 2024. [arXiv](https://arxiv.org/abs/2402.17317) — V-web (used for the lesion-wise metric and FP-penalty description)

[52] "The 2024 Brain Tumor Segmentation (BraTS) Challenge: Glioma Segmentation on Post-treatment MRI," *arXiv:2405.18368*, 2024. [arXiv](https://arxiv.org/abs/2405.18368) — V-web (title); authors not verified

[53] Y. Zhou et al., "BMDS-Net: Deployment-aware multi-modal brain tumor segmentation with adaptive fusion, decoder regularization, and Bayesian calibration," *arXiv:2601.17504*, 2026 (preprint). [arXiv](https://arxiv.org/abs/2601.17504) — V-web

[54] "SmaRT: Style-Modulated Robust Test-Time Adaptation for Cross-Domain Brain Tumor Segmentation in MRI," *arXiv:2509.17925*, 2025 (preprint). [arXiv](https://arxiv.org/abs/2509.17925) — V-web (title and abstract); authors not verified

---

*Repository sources used in §2–§3:*
- `notebook/notebookd7ed0558bb (2).ipynb` (cells 4–152)
- `backend/app/inference/brats/{config,model,preprocessing,sliding_window,postprocess,checkpoint}.py`
- `models/*.pth` metadata
- `README.md` (evaluation table)
- `remaining.md` §5

No project code was modified.
