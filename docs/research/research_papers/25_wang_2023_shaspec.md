# Multi-Modal Learning With Missing Modality via Shared-Specific Feature Modelling (ShaSpec)

| | |
|---|---|
| **Our reference no.** | [25] |
| **Authors** | Hu Wang, Yuanhong Chen, Congbo Ma, Jodie Avery, Louise Hull, Gustavo Carneiro (University of Adelaide; University of Surrey) |
| **Venue** | IEEE/CVF CVPR 2023 |
| **Link** | [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2023/html/Wang_Multi-Modal_Learning_With_Missing_Modality_via_Shared-Specific_Feature_Modelling_CVPR_2023_paper.html) · [arXiv:2307.14126](https://arxiv.org/abs/2307.14126) · code: [github.com/billhhh/ShaSpec](https://github.com/billhhh/ShaSpec) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full arXiv text |

---

## 1. In one paragraph

ShaSpec is a general (task-agnostic) missing-modality method. Each input modality is encoded into:

- a **shared** feature, from one encoder common to all modalities, aligned with a **distribution-alignment** auxiliary loss;
- a **specific** feature, from a per-modality encoder, kept distinct with a **domain-classification** auxiliary loss.

A missing modality's specific feature is replaced by the **mean of the available shared features**, and the features are combined by **residual fusion**. The design is simple and works for both segmentation (BraTS 2018) and classification (audio-visual MNIST). On BraTS 2018 it improved the state of the art by about **+3 ET, +5 TC and +3 WT Dice** (average over all modality subsets).

## 2. Set-up
- **Data:** BraTS 2018, 285 training cases (210 HGG, 75 LGG), plus 66 online validation cases. Also Audiovision-MNIST.
- **Two settings:**
  - **Non-dedicated:** one model for all 15 subsets.
  - **Dedicated:** one model per missing-modality setting.
- Missing modalities are simulated during training.

## 3. Results (BraTS 2018, non-dedicated, average over 15 subsets; Table 1)
| Method | ET | TC | WT |
|---|---|---|---|
| U-HeMIS | 46.10 | 62.57 | 74.05 |
| U-HVED | 46.76 | 64.84 | 79.16 |
| RobustSeg | 51.02 | 69.78 | 84.39 |
| mmFormer | 59.85 | 72.97 | 82.94 |
| **ShaSpec** | **61.58** | **77.45** | **85.92** |
| ShaSpec\* (smoothness enhancement) | 63.08 | 77.88 | 86.26 |

- With **all four modalities**, ShaSpec reaches ET 78.08 / TC 85.45 / WT 90.88.
- **T1c alone:** ET 73.29. **FLAIR alone:** WT 88.68 but ET 43.52. This is the same sequence-importance pattern as [21], [22] and [24].
- **Dedicated setting (single modality available, Table 2):** ShaSpec 52.41 / 73.92 / 83.67 average, against ACN 51.34 / 72.76 / 83.18.

## 4. Limitations
- BraTS 2018 only, for segmentation.
- **Absent** modalities only.
- Gains are reported as averages over subsets. The full-modality case is close to existing methods.

## 5. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-A: "shared/specific feature decomposition [25]".
  - `RRD.md` §25.
  - `medical_research.md` §5 (category 9) and §6.1 ("reported +3 / +5 / +3% over SOTA for ET / TC / WT").
- **Verified:** ✔ the abstract states "improves the SOTA by more than 3% for enhancing tumour, 5% for tumour core and 3% for whole tumour", which matches our §6.1 description.
- **Use:** one more entry in the saturated absent-modality landscape. Nothing in it addresses degraded inputs.
