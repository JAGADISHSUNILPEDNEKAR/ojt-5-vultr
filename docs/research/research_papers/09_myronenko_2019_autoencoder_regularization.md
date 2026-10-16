# 3D MRI brain tumor segmentation using autoencoder regularization (SegResNet + VAE)

| | |
|---|---|
| **Our reference no.** | [9] |
| **Author** | Andriy Myronenko (NVIDIA) |
| **Venue** | BrainLes 2018 (MICCAI workshop), LNCS 11384, 2019 |
| **DOI / link** | [10.1007/978-3-030-11726-9_28](https://doi.org/10.1007/978-3-030-11726-9_28) · [arXiv:1810.11654](https://arxiv.org/abs/1810.11654) |
| **Status in our docs** | V-web (test Dice from the PDF); DOI V-known |
| **What these notes are based on** | Full arXiv v3 text |

---

## 1. In one paragraph

This is the **BraTS 2018 winner**. It uses an encoder–decoder CNN with an **asymmetrically large ResNet-style encoder** and a light decoder, plus an extra **variational autoencoder (VAE) branch** that reconstructs the input MRI from the bottleneck during training. The VAE branch regularises the shared encoder, which helps with the small training set (285 cases). The network outputs the three nested regions (WT, TC, ET) directly through sigmoids. A 10-model ensemble reached BraTS 2018 **test Dice ET 0.7664 / WT 0.8839 / TC 0.8154**. The segmentation part of this architecture is what MONAI later released as **SegResNet**.

## 2. Data
- BraTS 2018: **285 training** cases (210 HGG, 75 LGG) from **19 institutions**, plus 66 validation and 191 test cases. Four modalities, 1 mm³, skull-stripped, 240×240×155.
- No extra in-house data.

## 3. Method
| Component | Detail |
|---|---|
| Encoder | ResNet blocks (2 × [GroupNorm → ReLU → conv 3³] + identity), **GroupNorm** (batch size 1), strided-conv downsampling, 32 initial filters. Bottleneck 256×20×24×16, which is only **8× downsampled**. Spatial dropout 0.2 after the first convolution. |
| Decoder | One block per level, 1×1×1 conv + **trilinear upsampling**, additive skip connections. Final 1×1×1 conv to 3 channels with **sigmoid** (WT, TC, ET). |
| VAE branch | Bottleneck → 256-d (128 means, 128 SDs) → sample → reconstruct the 4-channel input. Used **only during training**. |
| Loss | L = L_dice + 0.1·L_L2 (reconstruction) + 0.1·L_KL |
| Optimisation | Adam, lr 1e-4, poly decay (exponent 0.9), **300 epochs**, batch 1, L2 weight decay 1e-5 |
| Input crop | **160×192×128**, the largest among competitors, chosen at the cost of batch size 1 |
| Pre-processing / augmentation | Z-score over non-zero voxels; random per-channel intensity shift (±0.1 SD) and scale (0.9–1.1); random flips on all axes |
| Inference | Mirror TTA (8 flips); ensemble of 10 models |
| Compute | V100 32 GB, about 9 min/epoch, about 2 days for 300 epochs. 0.4 s inference per model. |

## 4. Results
| Set | Model | ET Dice | WT Dice | TC Dice | ET HD | WT HD | TC HD |
|---|---|---|---|---|---|---|---|
| Validation (66) | Single model | 0.8145 | 0.9042 | 0.8596 | 3.80 | 4.48 | 8.28 |
| Validation | + TTA | 0.8173 | 0.9068 | 0.8602 | 3.82 | 4.41 | 6.84 |
| Validation | 10-model ensemble | 0.8233 | 0.9100 | 0.8668 | 3.93 | 4.52 | 6.85 |
| **Test (191)** | **10-model ensemble** | **0.7664** | **0.8839** | **0.8154** | 3.77 | 5.90 | 4.81 |

- **TTA helped only marginally.** The ensemble gave about 1% Dice.
- **Test Dice is noticeably lower than validation Dice** (ET −5.7, TC −5.1 points). This is another example of the validation-to-test gap in BraTS.

## 5. What did not work (from the Discussion)
- Batch size 8 with BatchNorm (which forced smaller crops): worse.
- Random histogram matching, affine transforms, random image filtering: **no additional improvement**.
- CRF post-processing: helped some images and hurt others.
- More depth: no gain. **More width: consistently better.**
- The VAE branch improved performance and also made training **more consistent across random initialisations**.

## 6. Limitations
- Heavy compute (32 GB GPU, 10-model ensemble).
- Results are on BraTS 2018 (285 training cases), so they are not comparable with BraTS 2021.

## 7. How our paper uses it
- **Where it is cited:** `medical_research.md` §5 (category 2, "SegResNet/VAE") and §6.1 (comparison table: BraTS 2018 test Dice 0.8839 / 0.8154 / 0.7664, "Heavy compute, ensemble").
- **Not cited in `draft.md` or `RRD.md`.**
- **Verified:** the test Dice values in `medical_research.md` §6.1 match Table 3 exactly (WT 0.8839, TC 0.8154, ET 0.7664).
- **Possible uses:**
  - Background on region-based sigmoid outputs (used here in 2018, before [7]).
  - Its report that **mirror TTA gives only marginal accuracy gains** is relevant to our use of TTA. We use TTA as a **disagreement signal for failure detection**, not to raise accuracy. That distinction is worth making explicit.
  - The validation-to-test drop is further anecdotal evidence of distribution shift inside BraTS.
- **Caution:** the asymmetric large encoder idea was reused by the 2021 winner [8].
