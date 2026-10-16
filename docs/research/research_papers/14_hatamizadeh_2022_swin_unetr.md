# Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images

| | |
|---|---|
| **Our reference no.** | [14] |
| **Authors** | Ali Hatamizadeh, Vishwesh Nath, Yucheng Tang, Dong Yang, Holger R. Roth, Daguang Xu (NVIDIA; Vanderbilt) |
| **Venue** | BrainLes 2021 (MICCAI workshop), LNCS 12962, 2022 |
| **DOI / link** | [10.1007/978-3-031-08999-2_22](https://doi.org/10.1007/978-3-031-08999-2_22) · [arXiv:2201.01266](https://arxiv.org/abs/2201.01266) |
| **Status in our docs** | V-web (Tables 2–4 read from the PDF) |
| **What these notes are based on** | Full arXiv text |

---

## 1. In one paragraph

Swin UNETR replaces UNETR's plain ViT encoder ([13]) with a **hierarchical Swin Transformer encoder** (shifted-window self-attention, 4 stages, patch merging), connected to a CNN decoder by skip connections at five resolutions. It was entered in **BraTS 2021** (team NVOptNet) and was among the top validation-phase entries. For our project, the most valuable part is **Table 2: a 5-fold cross-validation on BraTS 2021 comparing Swin UNETR, nnU-Net, SegResNet and TransBTS on the same splits.** Swin UNETR wins on every fold, but only by about 0.5 Dice point on average. That is smaller than the spread between folds of a single model.

## 2. Method
| Item | Detail |
|---|---|
| Encoder | Swin Transformer: patch size 2×2×2, embedding C = 48, **4 stages × 2 blocks**, window size 7×7×7, heads [3, 6, 12, 24], 3D cyclic-shift windows, patch merging (×2 downsampling per stage) |
| Decoder | At each resolution: residual block (2 × conv 3³ + InstanceNorm), deconvolution upsampling, concatenation |
| Output | 1×1×1 conv + **sigmoid** (region-based: WT, TC, ET) |
| Size | **61.98 M parameters, 394.84 G FLOPs** |
| Loss | Soft Dice |
| Training | PyTorch + MONAI, 8 × V100, lr 8e-4, **800 epochs**, linear warm-up + cosine annealing, batch 1 per GPU |
| Pre-processing / augmentation | Z-score over non-zero voxels; random 128³ crops; random flips (p = 0.5 per axis); per-channel intensity shift (±0.1) and scale (0.9–1.1) |
| Inference | Sliding window with **overlap 0.7**; ensemble of 10 models (two 5-fold runs) |

## 3. Data
BraTS 2021: 1,251 training cases (5-fold CV, 80:20) and 219 validation cases (online server). No extra data.

## 4. Results

### 5-fold CV on BraTS 2021 training, mean Dice (Table 2)
| Model | ET | WT | TC | Avg |
|---|---|---|---|---|
| **Swin UNETR** | **0.891** | **0.933** | **0.917** | **0.913** |
| nnU-Net | 0.883 | 0.927 | 0.913 | 0.908 |
| SegResNet | 0.883 | 0.927 | 0.913 | 0.907 |
| TransBTS | 0.868 | 0.911 | 0.898 | 0.891 |

Per-fold ET for nnU-Net: 0.866, 0.899, 0.886, 0.886, 0.880, a **range of 3.3 points** across folds. For Swin UNETR the ET range is 0.876–0.908 (3.2 points). The authors say Swin UNETR beats the next best method by 0.7 / 0.6 / 0.4 points (ET / WT / TC), 0.5 on average.

### BraTS 2021 validation (Table 3) and test (Table 4)
| Set | Dice ET | Dice WT | Dice TC | HD95 ET | HD95 WT | HD95 TC |
|---|---|---|---|---|---|---|
| Validation (219) | 0.858 | 0.926 | 0.885 | 6.016 | 5.831 | 3.770 |
| Test | 0.853 | 0.927 | 0.876 | 16.326 | 4.739 | 15.309 |

TC dropped by 0.9 points from validation to test. ET and TC HD95 jumped on the test set, probably because of BraTS empty-ET penalties and outliers (see [7]).

## 5. Limitations
- The CV advantage over nnU-Net is **within fold-to-fold variance**, and there are no statistical tests.
- **The nnU-Net in Table 2 was run by the authors**, and its configuration details are not given.
- Heavy compute (8 GPUs, 800 epochs, 10-model ensemble).
- Later independent benchmarking ([10]) found SwinUNETR at **90.68** mean regional DSC against **91.24** for the original nnU-Net on BraTS 2021, the **reverse** of this paper's ordering.

## 6. How our paper uses it
- **Where it is cited:**
  - `draft.md` §III-D: "**B3**, an optional Swin UNETR baseline [14] … prior 5-fold evidence puts it within roughly 0.5–1 Dice point of nnU-Net [14]."
  - `RRD.md` §25 ("modern baseline B3; fold-variance evidence").
  - `medical_research.md` §1, §4.1, §6.1, §6.2, §7 Gap D.
- **Verification of our numbers:**
  - `medical_research.md` §4.1 quotes Swin UNETR **0.891 / 0.934 / 0.918** and nnU-Net **0.883 / 0.928 / 0.913** (ET / WT / TC), "computed here from Table 2". The **paper's own "Avg." row reads 0.891 / 0.933 / 0.917 and 0.883 / 0.927 / 0.913.** Recomputing the fold means gives 0.9338 → 0.934, 0.9178 → 0.918 and 0.9278 → 0.928, so our numbers are correct means; the paper's row is rounded down. **In the paper, quote the paper's Avg row** (or say "computed from the per-fold values in Table 2") so a reviewer checking Table 2 is not confused.
  - ✔ The validation and test numbers in `medical_research.md` §6.1 match Tables 3 and 4.
  - ✔ "nnU-Net's own folds vary by about 3 points on ET" matches (0.866–0.899).
  - ✔ "Swin UNETR and nnU-Net differ by about 0.5–1 Dice point on average" matches (0.4–0.8 per region, 0.5 average).
- **Arguments it supports:**
  1. Transformers give only marginal gains on BraTS, within fold noise.
  2. **nnU-Net 5-fold CV on BraTS 2021 reaches ET 0.883 and TC 0.913**, a reference point for how far our M0 (ET 0.843, TC 0.887 on a *different* split) is below a tuned baseline. Always say "different split, not like-for-like".
  3. If B3 is run, this paper documents its standard training recipe (MONAI, 800 epochs, lr 8e-4, cosine schedule).
- **Caution:** given [10]'s contradicting result, phrase it as "reported within ≈ 0.5–1 point of nnU-Net in its own 5-fold CV [14], and below nnU-Net in an independent benchmark [10]".
