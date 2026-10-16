# SegMamba: Long-range Sequential Modeling Mamba For 3D Medical Image Segmentation

| | |
|---|---|
| **Our reference no.** | [17] |
| **Authors** | Zhaohu Xing, Tian Ye, Yijun Yang, Guang Liu, Lei Zhu (HKUST Guangzhou; Beijing Academy of AI; HKUST). Our §30 notes that "authors beyond the first [were] not verified"; they are verified here from the PDF. |
| **Venue** | MICCAI 2024 |
| **DOI / link** | [10.1007/978-3-031-72111-3_54](https://doi.org/10.1007/978-3-031-72111-3_54) · [arXiv:2401.13560](https://arxiv.org/abs/2401.13560) · code: [github.com/ge-xing/SegMamba](https://github.com/ge-xing/SegMamba) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full arXiv text |

---

## 1. In one paragraph

SegMamba is a 3D segmentation network whose encoder uses a **tri-orientated Mamba (ToM)** module to model long-range dependencies over the *whole volume* at every scale. Features are flattened and scanned forward, backward and inter-slice. Two more parts complete the design:

- A **gated spatial convolution (GSC)** module for local features before Mamba.
- A **feature-level uncertainty estimation (FUE)** module.

The authors also release **CRC-500**, a colorectal-cancer CT dataset. Their BraTS 2023 results beat the transformer and CNN baselines they re-trained. **However, no nnU-Net baseline was included**, and the evaluation used a single random 70/10/20 split.

## 2. Method highlights
- **Stem:** depthwise conv with a 7³ kernel, patch size 2.
- **TSMamba blocks:** GSC → ToM (Mamba scans in 3 orientations) → MLP, in 4 stages.
- **Sequence length:** about 260k tokens at 64³ resolution remains tractable, where self-attention runs out of memory at a 128³ input.
- **Decoder:** CNN-based, with FUE to weight multi-scale features.
- **Memory (128³ input, Table 5):** SegMamba trains in about 18.0 GB against 34.0 GB for a Swin Transformer core. Plain self-attention runs out of memory.

## 3. Training
- PyTorch 2.0.1 + MONAI 1.2.0, 4 × A100, 128³ crops, batch 2 per GPU.
- **Cross-entropy loss only.** SGD, lr 1e-2 with poly decay, **1000 epochs**.
- Augmentation: brightness, gamma, rotation, scaling, mirroring, elastic deformation.
- **Split:** random 70% train / 10% validation / 20% test for each dataset. **No cross-validation.**

## 4. Data
- **"BraTS2023":** 1,251 volumes with T1, T1Gd, T2 and T2-FLAIR; targets WT, TC, ET. This is the same 1,251-case adult-glioma training cohort as BraTS 2021.
- **AIIB2023:** 120 airway CT scans.
- **CRC-500 (new):** 500 colorectal-cancer CT volumes.

## 5. Results (BraTS 2023, Table 2)
| Method | WT Dice | TC Dice | ET Dice | Avg Dice | Avg HD95 |
|---|---|---|---|---|---|
| SegResNet | 92.02 | 89.10 | 83.66 | 88.26 | 4.01 |
| UX-Net | 93.13 | 90.03 | 85.91 | 89.69 | 4.81 |
| MedNeXt | 92.41 | 87.75 | 83.96 | 88.04 | 4.72 |
| UNETR | 92.19 | 86.39 | 84.48 | 87.68 | 5.49 |
| SwinUNETR | 92.71 | 87.79 | 84.21 | 88.23 | 4.70 |
| SwinUNETR-V2 | 93.35 | 89.65 | 85.17 | 89.39 | 4.51 |
| **SegMamba** | **93.61** | **92.65** | **87.71** | **91.32** | **3.56** |

- On CRC-500, Dice was 48.46 against 46.10 for the best baseline (SegResNet). On AIIB2023 it led on IoU, DLR and DBR.
- Ablation on CRC-500: each module (GSC, ToM, FUE) adds about 0.4–1.3 Dice.

## 6. Limitations (our reading)
- **No nnU-Net baseline**, the standard reference ([10], pitfall P2).
- The baselines look under-tuned. MedNeXt scores *below* SegResNet here, the opposite of MedNeXt's own and [10]'s findings.
- One random split with no repeats or CI. Cross-entropy-only training for every model.
- [10] (from the nnU-Net group) concludes that Mamba-based gains do not hold against strong CNN baselines. [10] tested U-Mamba, not SegMamba itself.

## 7. How our paper uses it
- **Where it is cited:**
  - `medical_research.md` §4.1 (Mamba claims; [10] finds they do not hold).
  - §5 (category 6).
  - §6.1 (table row "BraTS 2023 + others … Contradicted by [10]").
  - §8 (saturated).
- **Not cited in `draft.md` or `RRD.md`.**
- **Correction:** `medical_research.md` §6.1 says SegMamba is "contradicted by [10]". Strictly, **[10] tested U-Mamba, not SegMamba**. Phrase it as "Mamba-based claims, e.g., U-Mamba, did not hold under rigorous re-evaluation [10]; SegMamba [17] did not compare against nnU-Net". That is more accurate.
- **Use:** only as an example of the architecture trend we deliberately avoid.
