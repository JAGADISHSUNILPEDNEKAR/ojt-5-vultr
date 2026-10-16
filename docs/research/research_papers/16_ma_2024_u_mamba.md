# U-Mamba: Enhancing Long-range Dependency for Biomedical Image Segmentation

| | |
|---|---|
| **Our reference no.** | [16] |
| **Authors** | Jun Ma, Feifei Li, Bo Wang (University Health Network; University of Toronto; Vector Institute) |
| **Venue** | *arXiv:2401.04722*, 2024 (preprint) |
| **Link** | [arXiv](https://arxiv.org/abs/2401.04722) · [project page](https://wanglab.ai/u-mamba.html) |
| **Status in our docs** | V-known |
| **What these notes are based on** | Full arXiv text |

---

## 1. In one paragraph

U-Mamba inserts **Mamba (selective state-space model, S6) blocks** into an nnU-Net-style U-Net to capture long-range dependencies with **linear** rather than quadratic cost in sequence length. Each U-Mamba block is two residual conv blocks followed by a Mamba layer applied to the flattened feature map. There are two variants:

- **U-Mamba_Bot:** Mamba only in the bottleneck.
- **U-Mamba_Enc:** Mamba in every encoder block.

It inherits nnU-Net's self-configuration. It was evaluated on abdominal CT and MRI organs, endoscopy instruments and microscopy cells, where it beat nnU-Net slightly and transformers by a lot. **It was not evaluated on BraTS.**

## 2. Data
| Dataset | Dim | Train | Test | Targets |
|---|---|---|---|---|
| Abdomen CT (FLARE 2022) | 3D | 50 | 50 | 13 organs |
| Abdomen MRI (AMOS 2022 + 50 newly annotated) | 3D | 60 | 50 | 13 organs |
| Endoscopy (EndoVis 2017) | 2D | 1,800 | 1,200 | 7 instruments |
| Microscopy (NeurIPS 2022 Cell Seg.) | 2D | 1,000 | 101 | cells (instance segmentation via boundaries) |

## 3. Results (3D, Table 3)
| Method | Abdomen CT DSC | Abdomen MRI DSC |
|---|---|---|
| nnU-Net | 0.8615 | 0.8309 |
| SegResNet | 0.7927 | 0.8146 |
| UNETR | 0.6824 | 0.6867 |
| SwinUNETR | 0.7594 | 0.7565 |
| **U-Mamba_Bot** | **0.8683** | 0.8453 |
| **U-Mamba_Enc** | 0.8638 | **0.8501** |

- Gains over nnU-Net: about +0.7 DSC (CT) and about +1.9 DSC (MRI). Transformers trail far behind.
- The authors report fewer segmentation outliers, and complementary per-organ strengths of nnU-Net and U-Mamba.

## 4. The key later finding against it ([10])
In "nnU-Net Revisited" ([10]), the authors added the missing ablation, **"No-Mamba Base"**: the same residual U-Net with the Mamba layers switched off. It performed **the same as U-Mamba** (e.g., BraTS 2021: 91.26 for both U-Mamba Bot and No-Mamba Base). **The reported gains came from the residual-encoder backbone, not from Mamba** (pitfall P1: confounding performance boosters).

## 5. Limitations
- Preprint; four datasets; no BraTS; no ablation without Mamba.
- The authors train transformers on one GPU from scratch, which they themselves note may disadvantage transformers.

## 6. How our paper uses it
- **Where it is cited:** `medical_research.md` §4.1 ("Mamba / state-space models … report gains on selected benchmarks. [10] finds these gains do not hold"), §5 (category 6) and §8 (saturated).
- **Not cited in `draft.md` or `RRD.md`.**
- **⚠ Correction for `medical_research.md` §5, category 6:** the "Typical data" column says "BraTS 2023, others" for U-Mamba [16] and SegMamba [17]. **U-Mamba used no BraTS data.** Only SegMamba ([17]) reports BraTS 2023. Adjust the wording.
- **Use:** with [10], U-Mamba is the textbook example of an architecture gain that disappears under a proper ablation. Useful for one sentence in the Introduction or Related Work explaining why we do not propose an architecture.
