# mmFormer: Multimodal Medical Transformer for Incomplete Multimodal Learning of Brain Tumor Segmentation

| | |
|---|---|
| **Our reference no.** | [23] |
| **Authors** | Yao Zhang\*, Nanjun He\*, Jiawei Yang, Yuexiang Li, Dong Wei, Yawen Huang, et al. (ICT-CAS; Tencent Jarvis Lab; UCLA; Lenovo Research). \*Equal contribution. |
| **Venue** | MICCAI 2022, LNCS 13435 |
| **DOI / link** | [10.1007/978-3-031-16443-9_11](https://doi.org/10.1007/978-3-031-16443-9_11) · [arXiv:2206.02425](https://arxiv.org/abs/2206.02425) · code: [github.com/YaoZhang93/mmFormer](https://github.com/YaoZhang93/mmFormer) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full arXiv text |

---

## 1. In one paragraph

mmFormer was the first **Transformer-based** model for brain-tumour segmentation that is robust to **any subset of missing MRI modalities**. It has three parts:

- **Hybrid modality-specific encoders:** a CNN plus an *intra*-modal Transformer for each modality.
- An **inter-modal Transformer** that aligns long-range correlations across the available modalities into modality-invariant features.
- A progressive upsampling decoder, with **auxiliary regularisers** in both encoder and decoder.

On BraTS 2018 it beat HeMIS and U-HVED on almost all 15 subsets. The improvement is largest when only one modality is available: **+19.07 Dice on enhancing tumour** on average.

## 2. Method and training
- Missing modalities are simulated by setting the modality indicator δᵢ to **zero** (dropping that modality's features).
- **Size:** 106 M parameters and 748 G FLOPs.
- **Training:** 4 × V100, 128³ input, batch 1, Adam (lr 2e-4), **1000 epochs**, about 25 hours.
- **Augmentation:** random flip, crop and intensity shift.
- **Data:** **BraTS 2018** (285 cases), using the same split as ACN (their ref. [21]), with baseline numbers quoted from that work.

## 3. Results
- **Average Dice over the 15 subsets:** ET **59.85**, TC **72.97**, WT **82.94**.
- **Average gain over HeMIS / U-HVED by number of missing modalities (Table 2):**

| Missing modalities | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Enhancing | +7.98 | +8.91 | +13.57 | **+19.07** |
| Core | +7.19 | +4.68 | +8.62 | +15.34 |
| Whole | +3.04 | +2.89 | +5.57 | +11.75 |

- **Compared with ACN** (knowledge distillation, 14 student models): ACN is slightly better on average (ET 61.21 / TC 77.62 / WT 85.92) but needed **672 GPU-hours against 25**.
- **Full modalities:** mmFormer reached ET 77.61 / TC 85.78 / WT 89.64. TransBTS, re-run by the authors, reached 72.66 / 72.69 / 79.99. Those are weak TransBTS numbers, another sign of how variable reproduced baselines can be.
- **Ablation:** removing the intra-modal Transformer, the inter-modal Transformer or the auxiliary regulariser each costs about 1–4 Dice.

## 4. Limitations
- BraTS 2018 only (285 cases), with baseline numbers copied from another paper.
- Absent modalities only. Large model.

## 5. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-A: "transformer-based fusion for arbitrary modality subsets [23]".
  - `RRD.md` §25 (saturated absent-modality landscape).
  - `medical_research.md` §5 (categories 8 and 9), §6.1 ("BraTS 2018 only") and §9.
- **Supports:** missing-modality robustness is a crowded, mature area (2016 → 2022 → 2023), all evaluated on *absent* sequences.
- **Note:** like RFNet ([22]), mmFormer needs modality-specific encoders. Our M1/M3 achieve absence-robustness with plain input-level sequence dropout on an early-fusion U-Net, following [27] and [28].
