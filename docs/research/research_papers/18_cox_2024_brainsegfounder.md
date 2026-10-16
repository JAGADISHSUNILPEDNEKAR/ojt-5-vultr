# BrainSegFounder: Towards 3D Foundation Models for Neuroimage Segmentation

| | |
|---|---|
| **Our reference no.** | [18] |
| **Authors** | Joseph Cox, Peng Liu, Skylar E. Stolte, Yunchao Yang, Kang Liu, Kyle B. See, Huiwen Ju, Ruogu Fang (University of Florida; NVIDIA). Our §30 flagged the author list as unverified ("first author believed to be J. Cox"); **it is confirmed here from the arXiv PDF**. |
| **Venue** | *Medical Image Analysis*, 2024, DOI 10.1016/j.media.2024.103301 |
| **Link** | [PubMed 39146701](https://pubmed.ncbi.nlm.nih.gov/39146701/) · [arXiv:2406.10395](https://arxiv.org/abs/2406.10395) · code: [github.com/lab-smile/BrainSegFounder](https://github.com/lab-smile/BrainSegFounder) |
| **Status in our docs** | V-web (title and venue) |
| **What these notes are based on** | Full arXiv text |

---

## 1. In one paragraph

BrainSegFounder is a **3D neuroimaging foundation model** built on the SwinUNETR architecture with **two-stage self-supervised pre-training**:

1. **Stage 1:** learn normal brain anatomy from **41,400 generally healthy UK Biobank participants** (82,800 T1w and T2-FLAIR volumes).
2. **Stage 2:** learn disease-specific features from the target dataset (BraTS or ATLAS) without labels.

It is then fine-tuned with labels. On **BraTS (1,251 cases, 5-fold CV)** it reached a mean Dice of 0.9115, slightly above SwinUNETR (0.897), nnU-Net (0.908) and SegResNet (0.907). The gains are larger when labelled data or modalities are limited.

## 2. Data
| Dataset | Subjects | Modalities | Use |
|---|---|---|---|
| UK Biobank | 41,400 (82,800 volumes) | T1w, T2-FLAIR | Stage 1 SSL (healthy brains, MNI152 space) |
| BraTS | 1,251 (5,004 volumes) | T1, T1ce, T2, T2-FLAIR | Stage 2 SSL + supervised fine-tuning (5-fold CV) |
| ATLAS v2.0 | 655 | T1 | Stroke-lesion transfer |

## 3. Method
- **Backbone:** SwinUNETR (Swin Transformer encoder + CNN decoder). Sizes: Tiny 62 M, **Small 64 M (best)**, larger 69 M.
- **SSL tasks:** SwinUNETR-style self-supervised pre-training (masked-volume inpainting, rotation and contrastive objectives, per the SwinUNETR SSL recipe).
- **Compute:** pre-training took **3–6 days on 8–64 A100 80 GB GPUs**.
- Handles varying modality counts by keeping only the layers trained on the modalities present.

## 4. Results

### BraTS 5-fold CV, average Dice (Table 4)
| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | **Avg** |
|---|---|---|---|---|---|---|
| **BSF-S (64 M, two-stage)** | 0.9032 | 0.9182 | 0.9121 | 0.9100 | 0.9139 | **0.9115** |
| BSF-1-S (Stage 1 only) | 0.8994 | 0.9055 | 0.9125 | 0.9133 | 0.9114 | 0.9110 |
| SwinUNETR (supervised) | 0.8854 | 0.9059 | 0.8981 | 0.8924 | 0.9035 | 0.8971 |
| nnU-Net | 0.896 | 0.917 | 0.910 | 0.909 | 0.909 | 0.908 |
| SegResNet | 0.899 | 0.916 | 0.909 | 0.908 | 0.906 | 0.907 |
| TransBTS | 0.883 | 0.902 | 0.889 | 0.893 | 0.892 | 0.891 |
| MONAI Model-Zoo | 0.857 | 0.879 | 0.820 | 0.889 | 0.893 | 0.868 |

- **Stage 2 adds almost nothing** (0.9115 vs 0.9110). UK Biobank pre-training alone gives the gain.
- The gain over nnU-Net is about **+0.35 Dice points**, within fold variation (nnU-Net folds span 0.896–0.917).
- **Few-shot:** BSF beats SwinUNETR when only 5–40% of training data is used. The gap closes as data approaches 40%.
- **Modality restriction (T1w only, Table 5):** BSF 0.721 vs SwinUNETR 0.678 average Dice. **With T1 alone, Dice drops sharply from about 0.91 to about 0.72 for both models.** BraTS segmentation depends heavily on the other sequences.
- **ATLAS v2.0 (stroke):** Dice 0.712. Would place top 3 on the training-set leaderboard.

## 5. Limitations (stated or evident)
- Huge pre-training compute.
- Small improvement at full data.
- **The baseline numbers for nnU-Net, SegResNet and TransBTS in Table 4 are identical, fold by fold, to Table 2 of the Swin UNETR paper ([14])**, so they appear to reuse those published fold results rather than re-train. The paper describes them as "published results on our validation splits".
- No external validation set; no robustness to degraded inputs.

## 6. How our paper uses it
- **Where it is cited:**
  - `medical_research.md` §4.1 ("self-supervised pretraining on about 41,400 UK Biobank subjects and reports gains on BraTS" ✔).
  - §5 (category 7).
  - §6.1 (row "Cox [18] | MedIA | UK Biobank → BraTS … Large compute").
  - §7 (rejected gap: "Foundation-model fine-tuning … needs compute we do not have; [18] already covers it").
- **Not cited in `draft.md` or `RRD.md`.**
- **Updates for our docs:**
  - The authors are now verified (J. Cox et al.). Update the §30 note.
  - §6.1 lists Dice as NR. The paper reports **0.9115 mean Dice (5-fold CV, BraTS 1,251)**.
- **Possibly useful:** the **T1-only experiment** (Dice about 0.72) shows how much BraTS performance depends on having all sequences. It is related to our absent-sequence conditions. [27] is the stronger reference for this.
- **Use:** justification for **not** pursuing foundation-model pre-training. The compute is out of reach (64 A100s) and the gain at full data is about 0.35 points.
