# 3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation

| | |
|---|---|
| **Our reference no.** | [4] |
| **Authors** | Özgün Çiçek, Ahmed Abdulkadir, Soeren S. Lienkamp, Thomas Brox, Olaf Ronneberger (University of Freiburg; Google DeepMind) |
| **Venue** | MICCAI 2016, LNCS 9901, pp. 424–432 |
| **DOI / link** | [10.1007/978-3-319-46723-8_49](https://doi.org/10.1007/978-3-319-46723-8_49) · [arXiv:1606.06650](https://arxiv.org/abs/1606.06650) |
| **Status in our docs** | V-known |
| **What these notes are based on** | Full arXiv v1 text |

---

## 1. In one paragraph

This paper takes the 2D U-Net (Ronneberger et al., 2015) and replaces every 2D operation with its 3D counterpart: 3D convolutions, 3D max-pooling and 3D up-convolutions. That makes it the **3D U-Net**, the ancestor of our `UNet3D` and of nnU-Net. Its other contribution is training from **sparse annotations**. Only a few 2D slices per volume are labelled, and a **weighted softmax loss gives unlabelled voxels weight 0**. It is demonstrated on confocal microscopy of the *Xenopus* kidney, **not** on brain MRI.

## 2. Architecture
| Component | Detail |
|---|---|
| Paths | Analysis (encoder) and synthesis (decoder) paths, each with **4 resolution steps** |
| Encoder block | 2 × (3×3×3 conv + ReLU), then 2×2×2 max-pool with stride 2 |
| Decoder block | 2×2×2 up-convolution with stride 2, then 2 × (3×3×3 conv + ReLU) |
| Skip connections | Concatenate equal-resolution encoder features into the decoder |
| Output | 1×1×1 conv to the number of labels (3 here) |
| Normalisation | **Batch normalisation** before each ReLU. With batch size 1, batch statistics are also used at test time. |
| Bottleneck avoidance | Channels are doubled *before* pooling |
| Parameters | **19,069,955** |
| Input / output tile | 132×132×116 input (3 channels), giving a 44×44×28 output. Valid (unpadded) convolutions; overlapping tiles allow arbitrarily large volumes. |

## 3. Training
- **Loss:** softmax with weighted cross-entropy. Background is down-weighted and the inner tubule up-weighted to balance them. Unlabelled voxels get weight 0.
- **Augmentation:** rotation, scaling, grey-value augmentation, plus **smooth dense elastic deformation** (random vectors with σ = 4 on a 32-voxel grid, B-spline interpolated). Augmentation is applied on the fly.
- **Optimiser:** SGD (Caffe), 70,000 iterations on one TitanX, about 3 days.

## 4. Data
3 *Xenopus* kidney embryo volumes, confocal microscopy, 3 channels, downsampled to about 248×244×64. Only a handful of orthogonal slices were annotated: 77 slices in total across all samples.

## 5. Key results (IoU)
| Setting | 3D without BN | 3D with BN | 2D with BN |
|---|---|---|---|
| Semi-automatic (3-fold CV over annotated slices), average | 0.842 | **0.863** | 0.796 |
| Fully automatic (train on 2 volumes, test on the 3rd), average | **0.723** | 0.704 | 0.547 |

- More annotated slices help quickly. With 1 slice per axis (2.5% of voxels) IoU is about 0.33–0.48. With 5,5,3 slices (8.9% of voxels) it is about 0.85–0.87.
- **The 3D network clearly beats an equivalent 2D network.** Full 3D context matters.
- BN helped in most settings but hurt badly on one fully automatic fold (0.554 vs 0.779). The authors attribute this to large differences between datasets.

## 6. Limitations
- Tiny dataset (3 volumes). Not tested on medical MRI or on any segmentation benchmark.
- BN with batch size 1 is fragile. Later work, including nnU-Net and our model, uses **instance normalisation** instead.

## 7. How our model relates to it
| 3D U-Net (2016) | Our `UNet3D` |
|---|---|
| 4 resolution steps, max-pool downsampling | 5 encoder stages, **strided conv** downsampling |
| BatchNorm + ReLU | **InstanceNorm + LeakyReLU (0.01)** (nnU-Net style) |
| Valid convolutions, tiling | Same-padded convolutions; Gaussian-weighted sliding window with 128³ patches |
| Weighted CE (sparse labels) | CE + soft Dice on dense labels |
| 19.07 M parameters | 18.77 M parameters |

## 8. How our paper uses it
- **Where it is cited:** `medical_research.md` §5 (category 1, classical CNN/U-Net), §6.1 (comparison table, "Not BraTS"), and §10 (the plain 3D U-Net architecture is "already common", citing [4] and [6]).
- **In `draft.md`:** not in the reference list. The draft's §III-A says our architecture "is unchanged from our prior work and is not a contribution". Adding [4] there ("a plain 3D U-Net [4]") would be the natural citation for the architecture.
- **Supports:** the claim that our architecture is standard and not a contribution.
- **Caution:** it is not a brain-tumour paper, so do not cite it for BraTS performance.
