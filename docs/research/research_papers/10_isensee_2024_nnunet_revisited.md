# nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation

| | |
|---|---|
| **Our reference no.** | [10] |
| **Authors** | Fabian Isensee\*, Tassilo Wald\*, Constantin Ulrich\*, Michael Baumgartner\*, Saikat Roy, Klaus Maier-Hein†, Paul F. Jäger† (DKFZ Heidelberg; \*equal contribution, †equal supervision) |
| **Venue** | MICCAI 2024, LNCS 15009 |
| **DOI / link** | [10.1007/978-3-031-72114-4_47](https://doi.org/10.1007/978-3-031-72114-4_47) · [arXiv:2404.09556](https://arxiv.org/abs/2404.09556) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full arXiv v2 text (Jul 2024) |

---

## 1. In one paragraph

The nnU-Net team re-benchmarked recent 3D segmentation architectures (CNN, Transformer and Mamba) under a careful protocol: the same framework, the same 5-fold splits, an equal VRAM budget, training from scratch, and six datasets. **Most claims of superiority over the original 2018 nnU-Net did not survive.** The recipe for state-of-the-art results is:

1. CNN U-Nets (including ResNet and ConvNeXt variants).
2. The nnU-Net framework.
3. Scaling the model to modern hardware.

The paper names four common **validation pitfalls** and also measures how suitable each dataset is for benchmarking. **BraTS 2021 turns out to be "saturated": methods barely differ on it, so it is a poor dataset for claiming architectural progress.**

## 2. The four validation pitfalls (and recommendations)
| Pitfall | Description | Recommendation |
|---|---|---|
| **P1: Confounding performance boosters** | The innovation is bundled with residual encoders, extra data, self-supervised pre-training, a larger compute budget or 20-fold ensembles that the baselines lack | R1: isolate the effect of the claimed innovation |
| **P2: Weak or unstandardised baselines** | Comparing against a hand-configured U-Net with opaque, possibly poor tuning instead of a self-configuring baseline such as nnU-Net | R2: use well-configured standardised baselines; ship adaptation instructions |
| **P3: Too few or unsuitable datasets** | The median study uses 3 datasets, often half BTCV (noisy) or **BraTS (low variance between methods)** | R3: use enough datasets that are suitable for benchmarking |
| **P4: Inconsistent reporting** | Leaderboards allow different ensembling, TTA and post-processing; custom small test splits are unstable; only selected classes are reported | R4: 5-fold CV with a rotating validation set; ideally separate pools of development and test datasets |

## 3. Benchmark set-up
- **Methods:**
  - CNN: nnU-Net original, nnU-Net **ResEnc M/L/XL** (new presets), MedNeXt L k3/k5, STU-Net S/B/L.
  - Transformer: SwinUNETR v1/v2, nnFormer, CoTr.
  - Mamba: U-Mamba Bot/Enc, plus the **"No-Mamba Base" ablation** that the original U-Mamba paper lacked.
  - Framework comparison: MONAI Auto3DSeg (SegResNet, DiNTS, SwinUNETR).
- **Datasets:** BTCV (n = 30), ACDC (200), LiTS (131), **BraTS 2021 (1,251)**, KiTS2023 (489), AMOS2022 (360).
- **Protocol:** 5-fold CV with nnU-Net's splits; DSC (primary) and NSD; **BraTS evaluated on its hierarchical regions** (WT, TC, ET); one A100 40 GB for every method; all trained from scratch.
- **Dataset suitability score** = SD between methods ÷ SD across folds within a method.

## 4. Key results

### DSC (%), selected rows from Table 1
| Method | BraTS 2021 | KiTS | AMOS | VRAM (GB) | GPU-h |
|---|---|---|---|---|---|
| **nnU-Net (original)** | **91.24** | 86.04 | 88.64 | 7.7 | 9 |
| nnU-Net ResEnc M | 91.26 | 86.79 | 88.77 | 9.1 | 12 |
| nnU-Net ResEnc L | 91.13 | 88.17 | 89.41 | 22.7 | 35 |
| MedNeXt L k5 | **91.50** | 87.74 | 89.73 | 18.0 | 233 |
| STU-Net L | 91.26 | 85.84 | 89.34 | 26.5 | 51 |
| SwinUNETR | 90.68 | 81.27 | 83.81 | 13.1 | 15 |
| SwinUNETR V2 | 90.74 | 84.14 | 86.24 | 13.4 | 15 |
| nnFormer | 90.22 | 75.85 | 81.55 | 5.7 | 8 |
| U-Mamba Bot | 91.26 | 86.22 | 89.13 | 12.4 | 24 |
| No-Mamba Base | 91.26 | 85.98 | 89.04 | 12.0 | 24 |
| Auto3DSeg SegResNet | 90.79 | 81.11 | 87.27 | 20.0 | 22 |

### Findings
1. **BraTS 2021 is saturated.** Almost every nnU-Net-framework method lands between 90.2 and 91.5 mean regional DSC, with minimal variation between and within methods. **BraTS, LiTS and BTCV are "less suitable" for benchmarking; KiTS, AMOS and ACDC are recommended.**
2. **CNN U-Nets win.** MedNeXt is best on most datasets, but at a large training cost (233 GPU-h for k5), and part of its gain comes from target-spacing choices.
3. **Transformers (SwinUNETR, nnFormer, CoTr) do not match even the original nnU-Net.**
4. **Mamba layers have no effect.** U-Mamba performs the same as the identical network with the Mamba layers removed. Its reported gains came from the residual U-Net backbone (pitfall P1).
5. **nnU-Net beats Auto3DSeg out of the box**, even with the same architecture (SwinUNETR wins 5 of 6 datasets under nnU-Net).
6. **Scaling helps on harder datasets** (KiTS, AMOS), not on "easy" ones such as BraTS and BTCV.
7. These conclusions are tied to **training from scratch on limited data**. Transformers may yet benefit from larger-scale pre-training.

## 5. Limitations
- Six datasets, Dice/NSD only (no robustness or calibration analysis).
- No separate development/test dataset pools ("since we do not develop new methods").

## 6. Key terms
- **ResEnc M/L/XL:** residual-encoder nnU-Net presets targeting about 9, 23 and 37 GB of VRAM.
- **NSD:** Normalized Surface Dice.
- **Intra- vs inter-method SD:** SD across folds of one method vs SD across methods. Their ratio measures how well a dataset discriminates between methods.

## 7. How our paper uses it
- **Where it is cited:**
  - `draft.md` §I, and §III-D (implicitly, via the choice of baselines).
  - `RRD.md` §25 ("rigorous baselines; no architecture claim").
  - `medical_research.md` §1, §4, §5, §6.2, §7, §8 and §11.
- **Claims it supports:**
  1. ✔ Adding attention, transformers or Mamba does not reliably beat a well-configured CNN U-Net. This is our reason for **not** proposing an architecture.
  2. ✔ Reviewers will expect an nnU-Net baseline (P2 → B1).
  3. ✔ Compute must be reported and matched (P1). Our training budget is about 6% of nnU-Net's, so state it openly.
- **⚠ Update needed in `medical_research.md`:** the §6.1 row for [10] says "BraTS inclusion not verified here". **BraTS 2021 is included** (n = 1,251, regional DSC). nnU-Net (org.) scores **91.24** mean regional DSC on 5-fold CV, and the paper explicitly calls BraTS **saturated / less suitable for benchmarking**.
- **A strong argument for our framing:** because BraTS clean-data Dice is saturated (methods within about 1 point), **clean Dice cannot separate approaches. Behaviour under degradation, failure detection and external shift is where differences show up.** This paper is the best citation for the claim that "the open space is in evaluation, not architectures" (`medical_research.md` §4.3 conclusion).
- **P4 applies to us.** Our locked 250-case test split is a "custom split". The paper warns that small custom test sets are unstable. We address this with paired tests, bootstrap CIs and three seeds. Cite R4 when justifying the locked split together with a 151-case validation split.
- **P1 applies to M3 vs M0.** Only the training data and augmentation change. The architecture, budget and optimiser are fixed, which isolates the intervention. Say this explicitly in Section III-C.
