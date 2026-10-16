# nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation

| | |
|---|---|
| **Our reference no.** | [6] |
| **Authors** | Fabian Isensee, Paul F. Jaeger, Simon A. A. Kohl, Jens Petersen, Klaus H. Maier-Hein (DKFZ Heidelberg) |
| **Venue** | *Nature Methods*, vol. 18, pp. 203–211, 2021 |
| **DOI / link** | [10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z) · preprint [arXiv:1904.08128](https://arxiv.org/abs/1904.08128) ("Automated Design of Deep Learning Methods for Biomedical Image Segmentation") · code: [github.com/MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet) |
| **Status in our docs** | V-known |
| **What these notes are based on** | Full text of the arXiv v2 preprint (Apr 2020) of the Nature Methods paper, including the Online Methods and Supplementary D (augmentation). The published version may differ slightly in wording and in the count of datasets and tasks. |

---

## 1. In one paragraph

nnU-Net ("no new net") argues that **a plain U-Net is still hard to beat if its pipeline is configured well**, and that the configuration matters more than architectural novelty. It is a framework that automatically configures a full segmentation pipeline for any new dataset:

- From a **dataset fingerprint** (image sizes, spacings, modalities, intensity statistics) it sets pre-processing, network topology, patch size and batch size.
- It uses fixed **blueprint** defaults for the loss, optimiser, training schedule and augmentation.
- It picks the best configuration (2D, 3D full-resolution or 3D cascade, or an ensemble) by cross-validation.

Applied without manual tuning to 19 datasets and 49 tasks across 10 challenges, it set a new state of the art on 29 of 49 tasks and was near the top otherwise. **Our project's training recipe is essentially a reduced nnU-Net recipe.**

## 2. Key ideas
1. **Data fingerprint → pipeline fingerprint.** Design choices are split into:
   - **Blueprint parameters** (data-independent, robust defaults): architecture template, loss, optimiser, schedule, augmentation.
   - **Inferred parameters** (heuristic rules applied to the fingerprint): target spacing, normalisation, patch size, network depth, batch size.
   - **Empirical parameters** (picked by 5-fold CV): which configuration or ensemble to use, and whether to apply post-processing.
2. **KiTS 2019 analysis:**
   - All top-15 entries were 3D U-Net-like.
   - Entries with the *same* architecture were spread across the whole leaderboard.
   - None of residual connections, dense connections, attention or dilated convolutions was necessary for good performance.
   - Conclusion: **configuration and hyperparameters matter more than architectural add-ons.**
3. **Evaluate on many datasets.** Nine variants of the pipeline were tested on 10 Decathlon datasets: CE-only loss, TopK loss, residual encoder, 3 convolutions per stage, lower momentum, Adam, BatchNorm, and no augmentation. Five of the nine won on at least one dataset, but none improved consistently. The default ranked first in aggregate. "Caution is required when drawing methodological conclusions from evaluations that are based on an insufficient number of datasets."

## 3. The default recipe (the most-cited details)
| Item | nnU-Net default (paper's Online Methods) | Our M0 recipe |
|---|---|---|
| Cropping | Crop to the non-zero region (large effect on brain data) | Union non-zero bounding box + 4-voxel margin ✔ |
| Normalisation (MRI) | Per-image z-score; inside the non-zero mask if cropping shrank images by ≥ 25% | Per-modality foreground z-score ✔ |
| Architecture | Plain U-Net: 2 × (conv–InstanceNorm–LeakyReLU 0.01) per stage, **strided-conv downsampling**, transposed-conv upsampling, 32 base features doubling to a **cap of 320** (3D) | Same ✔ (channels [32, 64, 128, 256, 320]) |
| Deep supervision | Yes: auxiliary losses at all but the two lowest resolutions, weights halving | **No** ✘ |
| Loss | CE + Dice | CE + soft Dice ✔ |
| Optimiser | SGD, Nesterov momentum 0.99, initial lr 0.01, poly decay (1 − epoch/max)^0.9 | AdamW lr 1e-4, poly 0.9 (different) |
| Schedule | **1000 epochs × 250 minibatches**, batch size usually **2** (≈ 500,000 patch presentations) | 29 epochs × 1,001 patches, batch 1 (29,029 presentations, ≈ 6%) |
| Foreground oversampling | **33.3%** of patches forced to contain foreground (with batch 2, 1 random + 1 foreground) | 66% foreground-anchored |
| Inference | Sliding window, patch-sized window, **50% overlap**, **Gaussian importance weighting**, **mirroring TTA along all axes** | Same, **without TTA** |
| Post-processing | "Non-largest component suppression" chosen empirically by CV | Per-class CC filter (min 50 voxels) |
| Configurations | 2D, 3D full-res, 3D low-res → full-res cascade (cascade only if the patch covers < 12.5% of the median image) | 3D full-res only |

### Default augmentation (Supplementary D, applied in this order)
1. Rotation (±30° for isotropic 3D) and scaling (0.7–1.4), each with p = 0.2.
2. **Gaussian noise:** p = 0.15, variance ~ U(0, 0.1).
3. **Gaussian blur:** p = 0.2 per sample, then **p = 0.5 per modality**, σ ~ U(0.5, 1.5) voxels.
4. Brightness (×0.7–1.3, p = 0.15).
5. Contrast (×0.65–1.5, p = 0.15).
6. **Simulation of low resolution:** p = 0.25 per sample, then **p = 0.5 per modality**. Downsample by U(1, 2) with nearest-neighbour interpolation, then upsample with cubic interpolation.
7. **Gamma** (γ ~ U(0.7, 1.5), p = 0.15; also inverted with p = 0.15).
8. Mirroring along all axes, p = 0.5.

**Elastic deformation is not in this default list.**

## 4. Results
- **19 datasets, 49 tasks** (CT, MRI, electron microscopy), including the Medical Segmentation Decathlon, KiTS, ACDC, LiTS, CHAOS and others. **New state of the art on 29 of 49 tasks.**
- The heuristics were developed on the 10 Decathlon training sets. Every other dataset is an independent test with no further tuning.
- **Brain tumour (Decathlon D1)** is one of the datasets. The separate BraTS-specific study is [7].

## 5. Limitations the authors state
- Designed around Dice. Tasks with domain-specific metrics may need changes.
- Some dataset properties are not handled. On CREMI synaptic clefts it ranked 6/39, and EM-specific changes would be needed.
- Very long training (1000 epochs) and 5-fold ensembles are expensive.

## 6. Key terms
- **Dataset fingerprint / pipeline fingerprint**
- **3d_fullres / 3d_lowres / 3d_cascade_fullres / 2d:** the four nnU-Net configurations. Our B1 baseline is **3d_fullres**.
- **Deep supervision:** auxiliary losses at intermediate decoder resolutions.
- **Poly learning-rate schedule:** lr × (1 − epoch/max)^0.9.

## 7. How our paper uses it
- **Where it is cited:**
  - `draft.md` §I (Introduction) and §III-D: **B1 = nnU-Net 3d_fullres [6]**.
  - `RRD.md` §3 (the training-budget comparison: 29,029 against 1000 × 250 × 2 = 500,000) and §25.
  - `medical_research.md` §1, §5, §9 and §10 (most of our pipeline components are "taken directly from nnU-Net").
- **Claims it supports:**
  1. The recipe (z-score, crop, CE + Dice, Gaussian sliding window, InstanceNorm/LeakyReLU U-Net) is standard. ✔ Supported.
  2. The training budget of **≈ 500k patch presentations by default** ✔ matches "1000 epochs × 250 minibatches" with "batch size of only 2" (Online Methods).
  3. nnU-Net is the de facto baseline reviewers expect ✔. See also [10].
- **⚠ Things to fix or watch in our documents:**
  - `medical_research.md` §9 lists nnU-Net augmentation as "elastic, blur, low-resolution, gamma, mirror [6][7]". **This paper's default list has no elastic deformation**; it has rotation, scaling, noise, blur, brightness, contrast, low-resolution simulation, gamma and mirroring. Check [7] before claiming elastic deformation for the BraTS variant.
  - **Important for interpreting B1:** nnU-Net already applies **per-modality Gaussian blur (σ 0.5–1.5) and per-modality low-resolution simulation (×1–2)**, plus noise and gamma, by default. So **B1 is not a "clean-augmentation" baseline.** It already has a mild form of our M2 degradation augmentation, applied *per sequence*. When comparing B1 with M0 and M2 under degradation, say this explicitly. Our blur levels (×2/×3/×4 slice downsampling) go beyond nnU-Net's ×1–2 range, which is a clean way to frame the difference.
  - nnU-Net uses **mirroring TTA** by default and our M0 does not. Keep this in mind when comparing B1 and M0 accuracy, and when using TTA disagreement as a failure signal.
  - Our 33-case "no ET" subset and the empty-mask handling are not discussed here. nnU-Net's own post-processing is chosen on Dice, not on BraTS conventions. See [51].
