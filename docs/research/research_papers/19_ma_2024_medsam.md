# Segment Anything in Medical Images (MedSAM)

| | |
|---|---|
| **Our reference no.** | [19] |
| **Authors** | Jun Ma, Yuting He, Feifei Li, Lin Han, Chenyu You, Bo Wang (University Health Network / University of Toronto / Vector Institute; Western; NYU; Yale) |
| **Venue** | *Nature Communications*, vol. 15, 654, 2024 |
| **DOI / link** | [10.1038/s41467-024-44824-z](https://doi.org/10.1038/s41467-024-44824-z) · [arXiv:2304.12306](https://arxiv.org/abs/2304.12306) |
| **Status in our docs** | V-known |
| **What these notes are based on** | Full arXiv v3 text (Apr 2024), the preprint of the Nature Communications article |

---

## 1. In one paragraph

MedSAM adapts Meta's **Segment Anything Model (SAM)** to medical images. It fine-tunes SAM's ViT-B image encoder, prompt encoder and mask decoder on **1,570,263 medical image–mask pairs** covering 10 modalities and more than 30 cancer types. It is a **promptable 2D model**: the user draws a **bounding box** around the target, and 3D volumes are processed slice by slice. On 86 internal and 60 external validation tasks it beat the original SAM by a wide margin and matched or beat modality-specific U-Net and DeepLabV3+ specialists.

## 2. Method
| Component | Detail |
|---|---|
| Image encoder | ViT-Base (12 layers, 16×16 patches) on a 1024×1024×3 input, giving a 64×64 embedding. Initialised from SAM (MAE pre-training, then SA-1B supervision). |
| Prompt encoder | Bounding box (top-left and bottom-right corners) → 256-d embeddings. Boxes were preferred over points because they are less ambiguous. |
| Mask decoder | 2 transformer layers (cross-attention between image and prompt) + 2 transposed convolutions → 256×256 mask → sigmoid → bilinear upsampling |
| Training data | Public datasets (TCIA, Kaggle, Grand-Challenge, MICCAI challenges). CT windowed per anatomy; all intensities rescaled to a common range; 3D volumes split into 2D slices. |

## 3. Results (summary)
- **Internal validation (86 tasks):** MedSAM had the highest median DSC on most tasks. SAM was last on almost all tasks, struggling with weak boundaries.
- **External validation (60 tasks):** MedSAM generalised better than the specialists on unseen datasets and targets.
- **Brain tumour MRI** is among the qualitative examples (median-DSC case). There is no BraTS-specific quantitative result in the main text.

## 4. Limitations the authors state
- **Modality imbalance** (CT, MRI and endoscopy dominate), so it may underperform on mammography and similar modalities.
- **Branching or vessel-like structures** are hard, because bounding boxes are ambiguous for them.
- **It needs a human-drawn box for every target.** It is not fully automatic.

## 5. Key terms
- **Promptable segmentation:** segmentation conditioned on user input (box, point, mask).
- **SAM:** Segment Anything Model (Kirillov et al., 2023), trained on the 1-billion-mask SA-1B dataset of natural images.

## 6. How our paper uses it
- **Where it is cited:** `medical_research.md` §5 (category 7, foundation models: "Prompts needed (SAM); unclear benefit at full data").
- **Not cited in `draft.md` or `RRD.md`.**
- **Use:** only as an example of the foundation-model category. It **requires a prompt per target**, so it is not comparable to our fully automatic multi-class 3D segmentation, and not a baseline.
- **Caution:** do not imply that MedSAM was evaluated on BraTS sub-regions. The paper shows a brain-tumour MRI example, but its tasks use box prompts on 2D slices.
