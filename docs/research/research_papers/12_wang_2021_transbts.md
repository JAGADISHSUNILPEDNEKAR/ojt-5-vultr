# TransBTS: Multimodal Brain Tumor Segmentation Using Transformer

| | |
|---|---|
| **Our reference no.** | [12] |
| **Authors** | Wenxuan Wang, Chen Chen, Meng Ding, Hong Yu, Sen Zha, Jiangyun Li (USTB Beijing; UCF; Scoop Medical) |
| **Venue** | MICCAI 2021, LNCS 12901, pp. 109–119 |
| **DOI / link** | [10.1007/978-3-030-87193-2_11](https://doi.org/10.1007/978-3-030-87193-2_11) · [arXiv:2103.04430](https://arxiv.org/abs/2103.04430) · code: [github.com/Wenxuan-1119/TransBTS](https://github.com/Wenxuan-1119/TransBTS) |
| **Status in our docs** | V-web (numbers from the PDF) |
| **What these notes are based on** | Full arXiv v2 text |

---

## 1. In one paragraph

TransBTS was one of the first networks to put a **Transformer inside a 3D CNN encoder–decoder** for brain-tumour segmentation:

1. A 3D CNN encoder extracts local volumetric features and downsamples them (overall stride 8).
2. The feature map is turned into tokens (sequence length 4,096, embedding dimension 512).
3. 4 Transformer layers model global context.
4. A CNN decoder with skip connections upsamples to the segmentation.

It reported results "comparable or higher" than earlier 3D methods on the BraTS 2019 and 2020 **validation** sets. For us, the paper mostly matters as an **example of weak baselines**: its table lists a plain 3D U-Net at **ET 70.86 Dice** on BraTS 2019 validation, far below a properly tuned U-Net.

## 2. Data
- **BraTS 2019:** 335 training, 125 validation cases.
- **BraTS 2020:** 369 training, 125 validation, 166 test cases.
- Four modalities, 240×240×155, labels {0, 1, 2, 4}, evaluated as ET, TC and WT.

## 3. Method and training
| Item | Detail |
|---|---|
| Architecture | 3D CNN encoder → linear projection to tokens with learned position embeddings → **4 Transformer layers (d = 512)** → feature mapping → progressive CNN upsampling decoder with skip connections from the CNN encoder |
| Parameters / FLOPs | 32.99 M / 333 G. **Lightweight** version (1 Transformer layer, half-size FFN): 15.14 M / 208 G |
| Training | **8 × Titan RTX (24 GB), 8,000 epochs from scratch, batch size 16**; Adam lr 4e-4 with poly decay; softmax Dice loss; L2 weight decay 1e-5 |
| Augmentation | Random 128³ crop, random flips on 3 axes (p = 0.5), intensity shift (±0.1) and scale (0.9–1.1) |
| Inference | TTA |

## 4. Results

### BraTS 2019 validation (Table 1)
| Method | ET | WT | TC | HD95 ET / WT / TC |
|---|---|---|---|---|
| **3D U-Net** (as reported in their table) | **70.86** | 87.38 | 72.48 | 5.06 / 9.43 / 8.72 |
| Attention U-Net | 75.96 | 88.81 | 77.20 | 5.20 / 7.76 / 8.26 |
| Myronenko et al. | 80.0 | 89.4 | 83.4 | 3.92 / 5.89 / 6.56 |
| TransBTS without TTA | 78.36 | 88.89 | 81.41 | 5.91 / 7.60 / 7.58 |
| TransBTS with TTA | 78.93 | 90.00 | 81.94 | 3.74 / 5.64 / 6.05 |

### BraTS 2020 validation (Table 2)
| Method | ET | WT | TC | HD95 ET / WT / TC |
|---|---|---|---|---|
| 3D U-Net | 68.76 | 84.11 | 79.06 | 50.98 / 13.37 / 13.61 |
| TransBTS with TTA | **78.73** | **90.09** | **81.73** | 17.95 / 4.96 / 9.77 |

- 5-fold CV on BraTS 2019 training: 78.69 / 90.98 / 82.85 (ET / WT / TC).
- The lightweight TransBTS performs almost the same (BraTS 2019 validation: 78.94 / 90.36 / 81.76).
- Ablations:
  - A longer token sequence helps (overall stride 8 better than 16).
  - L = 4, d = 512 is the "sweet spot".
  - Skip connections from the CNN layers beat skip connections from the Transformer layers.
- **Note:** in Table 1, Myronenko's 2018 CNN beats TransBTS on ET, TC and every HD95. The paper describes its own results as "comparable or higher".

## 5. Limitations
- **The baselines are weak and not re-tuned.** Their 3D U-Net reaches ET 70.86 (2019) and 68.76 (2020). The BraTS 2020 winner, a tuned U-Net ([7]), reached 77.67 ET on validation as an untuned nnU-Net baseline and 79.89 with modifications.
- Huge training budget (8,000 epochs on 8 GPUs) compared with the baselines.
- Only validation-leaderboard results, with no statistical testing.

## 6. How our paper uses it
- **Where it is cited:**
  - `medical_research.md` §4.1 (transformers "competitive but not clearly superior").
  - §4.3 (**reproducibility row: "TransBTS's table reports a 3D U-Net at ET 70.86 on BraTS 2019 validation [12], far below tuned U-Nets"**).
  - §5 (categories 4 and 13).
  - §6.1 (BraTS 2020 validation 90.09 / 81.73 / 78.73, HD95 4.96 / 9.77 / 17.95).
  - §8 (saturated).
- **Verified:**
  - ✔ The ET 70.86 figure is in Table 1.
  - ✔ The BraTS 2020 validation figures in `medical_research.md` §6.1 match Table 2 (with TTA).
- **Use in our paper:** a concrete example of pitfall P2 in [10] (a poorly configured baseline). It supports including the nnU-Net B1 baseline and **reporting our own training budget honestly**.
- **Not cited in `draft.md` or `RRD.md`.** If the related work needs a sentence on "architecture papers often use weak baselines", this is the citation.
