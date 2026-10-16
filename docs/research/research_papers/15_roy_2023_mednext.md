# MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation

| | |
|---|---|
| **Our reference no.** | [15] |
| **Authors** | Saikat Roy, Gregor Koehler, Constantin Ulrich, Michael Baumgartner, Jens Petersen, Fabian Isensee, Paul F. Jaeger, Klaus Maier-Hein (DKFZ Heidelberg) |
| **Venue** | MICCAI 2023 |
| **DOI / link** | [10.1007/978-3-031-43901-8_39](https://doi.org/10.1007/978-3-031-43901-8_39) · [arXiv:2303.09975](https://arxiv.org/abs/2303.09975) · code: [github.com/MIC-DKFZ/MedNeXt](https://github.com/MIC-DKFZ/MedNeXt) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full arXiv v5 text (Jun 2024) |

---

## 1. In one paragraph

MedNeXt is a **fully convolutional 3D encoder–decoder built from ConvNeXt blocks**: depthwise large-kernel convolution, then an inverted bottleneck with expansion, GELU and GroupNorm. It adds:

1. **Residual ConvNeXt up- and down-sampling blocks.**
2. **UpKern:** training large-kernel (5³) networks by initialising them from upsampled small-kernel (3³) trained weights, because large kernels trained from scratch saturate.
3. **Compound scaling** of depth, width and kernel size (variants S/B/M/L).

Implemented inside the nnU-Net framework, it beat nnU-Net and six transformer/hybrid baselines on BTCV, AMOS22, KiTS19 and **BraTS 2021**, although the gains on BraTS are tiny. In the later independent benchmark ([10]) it was the strongest method overall, at large training cost.

## 2. Set-up
- **Framework:** nnU-Net backbone, with nnU-Net's schedule (1000 epochs × 250 batches), augmentation and inference (50% overlap) **unchanged**. AdamW (lr 1e-3) for MedNeXt. AMP and gradient checkpointing.
- **Inputs:** 1.0 mm isotropic, 128³ patches, batch 2 (3D).
- **Baselines:** nnU-Net, UNETR, SwinUNETR, TransBTS, TransUNet, nnFormer, 3D-UX-Net, all in the **same framework** with the same patch size, spacing, augmentation and evaluation.
- **Metrics:** 5-fold CV (80:20), DSC and surface Dice (SDC, 1 mm tolerance). A test-set 5-fold ensemble for MedNeXt-L (kernel 5).

## 3. Results on BraTS 2021 (5-fold CV, Table 2)
| Network | DSC | SDC |
|---|---|---|
| nnU-Net | 91.23 | 90.46 |
| UNETR | 89.65 | 88.28 |
| TransBTS | 90.66 | 89.71 |
| SwinUNETR | 90.48 | 89.56 |
| MedNeXt-L, k3 | **91.57** | 90.81 |
| MedNeXt-L, k5 | 91.46 | 90.73 |

- **MedNeXt beats nnU-Net by only about 0.3 DSC on BraTS.** Larger kernels helped organ datasets more than tumour datasets.
- **BraTS 2021 test set (5-fold ensemble):** MedNeXt DSC 88.01, HD95 10.69. The paper says it surpasses nnU-Net on the test set.
- On the other datasets, average CV DSC: MedNeXt-L k5 89.22 vs nnU-Net 88.39. MedNeXt was ranked 1st on the AMOS22 leaderboard at the time.

## 4. Ablations (on BTCV and AMOS22)
- **Residual inverted-bottleneck resampling** is needed. A vanilla ConvNeXt cannot compete with nnU-Net.
- Large kernels trained from scratch do not help. **UpKern** makes them work, and the gain is **not** just from longer training.

## 5. Limitations
- Expensive to train (in [10], MedNeXt L k5 needed 233 GPU-hours against 9 for the original nnU-Net).
- [10] also found that part of MedNeXt's advantage comes from its target-spacing choice, not purely from the architecture.
- BraTS gains are marginal.

## 6. How our paper uses it
- **Where it is cited:** `medical_research.md` §5 (category 2, advanced U-Net variants), §6.1 (table row "Multiple incl. BraTS", Dice NR) and §9 ("nnU-Net / ResEnc / MedNeXt tuned CNNs [7][10][15]").
- **Not cited in `draft.md` or `RRD.md`.**
- **Update for `medical_research.md` §6.1:** the MedNeXt row says Dice "NR". The paper **does report BraTS 2021 5-fold CV DSC** (91.57 for MedNeXt-L k3 against 91.23 for nnU-Net, as a mean over regions) and a **test DSC of 88.01**.
- **Use:** further evidence that architecture gains on BraTS are about 0.3 Dice. The best CNNs today are tuned ConvNeXt- or ResNet-style U-Nets inside nnU-Net. This supports keeping our architecture fixed.
