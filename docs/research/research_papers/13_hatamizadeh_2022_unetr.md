# UNETR: Transformers for 3D Medical Image Segmentation

| | |
|---|---|
| **Our reference no.** | [13] |
| **Authors** | Ali Hatamizadeh, Yucheng Tang, Vishwesh Nath, Dong Yang, Andriy Myronenko, Bennett Landman, Holger R. Roth, Daguang Xu (NVIDIA; Vanderbilt University) |
| **Venue** | IEEE/CVF WACV 2022 |
| **DOI / link** | [10.1109/WACV51458.2022.00181](https://doi.org/10.1109/WACV51458.2022.00181) · [arXiv:2103.10504](https://arxiv.org/abs/2103.10504) |
| **Status in our docs** | V-known |
| **What these notes are based on** | Full arXiv text |

---

## 1. In one paragraph

UNETR ("UNEt TRansformers") treats 3D segmentation as **sequence-to-sequence** prediction:

- The encoder is a **pure Vision Transformer** (ViT-B/16: 12 layers, embedding 768) applied to non-overlapping **16³ patches** of the input volume.
- Hidden states from layers 3, 6, 9 and 12 are reshaped back into 3D feature maps.
- These maps feed a CNN decoder through U-Net-style skip connections.

UNETR reported state-of-the-art results on the BTCV multi-organ CT leaderboard and on the **Medical Segmentation Decathlon (MSD)** brain-tumour and spleen tasks. It is the predecessor of Swin UNETR ([14]).

## 2. Method
| Item | Detail |
|---|---|
| Encoder | ViT-B/16 on 3D patches of 16×16×16 (sequence length = volume / 16³), 12 layers, K = 768, multi-head self-attention |
| Skips | z₃, z₆, z₉, z₁₂ reshaped to H/16 × W/16 × D/16 × 768, then deconvolution and conv blocks to reach decoder resolutions |
| Decoder | CNN: 3×3×3 conv + deconvolution upsampling, merged with the skips |
| Parameters / FLOPs | **92.58 M / 41.19 G**. For comparison, nnU-Net has 19.07 M / 412.65 G. |
| Brain input | 128³ crops, 4 channels, z-score; foreground/background patch sampling 1:1 |
| Inference | Sliding window, overlap 0.5 |

## 3. Data and results

### MSD brain tumour (Task 1, 484 multi-modal MRI, split 80:15:5 train/val/test)
| Method | WT Dice | ET Dice | TC Dice | Avg Dice | Avg HD95 |
|---|---|---|---|---|---|
| UNet | 0.766 | 0.561 | 0.665 | 0.664 | 10.19 |
| Attention U-Net | 0.767 | 0.543 | 0.683 | 0.665 | 9.97 |
| TransBTS | 0.779 | 0.574 | 0.735 | 0.696 | 9.65 |
| CoTr | 0.746 | 0.557 | 0.748 | 0.683 | 9.70 |
| **UNETR** | **0.789** | **0.585** | **0.761** | **0.711** | **8.82** |

**These brain-tumour Dice values are very low** next to BraTS-standard results (WT about 0.90+). The likely reasons are the MSD label/region set-up, a tiny test split (about 5% of 484 cases, roughly 24 cases) and weak baselines. They are **not comparable** with BraTS leaderboard numbers.

### BTCV (multi-organ CT)
UNETR average Dice was 0.856 (standard competition) and 0.891 (free competition), slightly above nnU-Net variants on the leaderboard (0.884–0.888).

## 4. Limitations
- A large model (93 M parameters) that needs a lot of data.
- The BTCV results use ensembles and the leaderboard, and the brain results use a small custom split.
- Later rigorous benchmarking ([10]) found that transformer encoders such as SwinUNETR, nnFormer and CoTr **do not match** a well-configured nnU-Net when trained from scratch.

## 5. Key terms
- **ViT (Vision Transformer):** splits the input into patches, linearly embeds them and applies Transformer layers.
- **Sequence length:** number of tokens. With 16³ patches on a 128³ crop there are 8³ = 512 tokens.
- **MSD:** Medical Segmentation Decathlon. Task 1 is brain tumour (BraTS 2016/2017-derived data).

## 6. How our paper uses it
- **Where it is cited:** `medical_research.md` §4.1 ("transformers and hybrids … competitive but not clearly superior") and §5 (category 4, transformers).
- **Not cited in `draft.md` or `RRD.md`.**
- **Use:** background for the "transformers are not the answer" argument, together with [10], [12] and [14].
- **Caution:**
  - Do not quote UNETR's MSD brain-tumour Dice next to BraTS 2021 results.
  - The parameter comparison (UNETR 92.6 M vs nnU-Net 19.1 M) is useful if we argue that our 18.8 M U-Net is a **compute-appropriate** choice.
