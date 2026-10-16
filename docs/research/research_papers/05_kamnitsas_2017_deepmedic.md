# Efficient Multi-Scale 3D CNN with Fully Connected CRF for Accurate Brain Lesion Segmentation (DeepMedic)

| | |
|---|---|
| **Our reference no.** | [5] |
| **Authors** | Konstantinos Kamnitsas, Christian Ledig, Virginia F. J. Newcombe, Joanna P. Simpson, Andrew D. Kane, David K. Menon, Daniel Rueckert, Ben Glocker (Imperial College London; University of Cambridge) |
| **Venue** | *Medical Image Analysis*, vol. 36, pp. 61–78, 2017 |
| **DOI / link** | [10.1016/j.media.2016.10.004](https://doi.org/10.1016/j.media.2016.10.004) · [arXiv:1603.05959](https://arxiv.org/abs/1603.05959) |
| **Status in our docs** | V-known |
| **What these notes are based on** | Full arXiv v3 text (Jan 2017) |

---

## 1. In one paragraph

DeepMedic is an **11-layer, dual-pathway 3D CNN** for brain lesion segmentation, followed by a **3D fully connected CRF** for post-processing. It was one of the first fully 3D CNNs to work well on brain MRI. It was evaluated on three tasks (traumatic brain injury, brain tumours on BRATS 2015, and ischemic stroke on ISLES 2015), placed at the top of BRATS 2015 and won ISLES 2015. It is the main "pre-U-Net-era" 3D CNN baseline and was later one of the three models whose fused outputs initialised the BraTS 2021 labels (see [3]).

## 2. Method
| Component | Detail |
|---|---|
| Dense training on image segments | Instead of classifying one patch → one voxel, the network is applied to larger segments (e.g., 25³) and predicts many voxels at once. This raises the effective batch size cheaply. |
| Class balance | Segments are sampled **50% centred on foreground, 50% on background**. Because segments around small lesions contain more background, the sampling adapts to the true class distribution. This is the ancestor of the foreground oversampling in nnU-Net and in our pipeline (p = 0.66). |
| Small kernels | Only 3³ kernels (about 4.6× fewer multiplications and parameters than 5³), so the network can be deeper. |
| Dual pathway (multi-scale) | Pathway 1 sees the image at normal resolution. Pathway 2 sees a copy **downsampled by a factor of 3**, giving a context of about 51³ voxels against 17³. Outputs are upsampled, concatenated, passed through 2 more hidden layers, then classified. |
| Other | Unary strides (no pooling, to keep positional precision), PReLU, batch normalisation, dropout |
| 3D fully connected CRF | Extends Krähenbühl & Koltun's dense CRF to 3D. Removes false positives and refines boundaries. For tumours it was applied in binary form (whole tumour vs background), because no single parameter set improved every sub-class. |
| Ensemble | 3 similar networks, with predictions averaged |

## 3. BRATS 2015 experiments
- **Data:** 274 training cases (220 HGG + 54 LGG) and 110 test cases. Four sequences. Organiser pre-processing: skull-stripped, registered, 1 mm³, 240×240×155. **Per-sequence z-score normalisation of brain-tissue intensities** was the only extra pre-processing.
- **Classes:** necrosis, edema, non-enhancing, enhancing (plus background). Evaluated as whole, core and enhancing regions.
- **Augmentation:** sagittal reflections only.

### Results (DSC, %)
| Setting | Whole | Core | Enhancing |
|---|---|---|---|
| Training 5-fold CV, DeepMedic | 89.7 | 75.0 | 72.0 |
| Training 5-fold CV, ensemble + CRF | **90.1** | 75.4 | 72.8 |
| **Test (110 cases)**, DeepMedic | 83.6 | 67.4 | 62.9 |
| **Test**, ensemble + CRF | **84.9** | 66.7 | 63.4 |

- On training CV it beat the BRATS 2014/15 entries visible at the time, including bakas1 (88 / 77 / 68), the semi-automatic BraTS 2015 winner.
- **The test set was clearly worse than CV (−5 to −8 points).** The authors attribute this to test images that "vary significantly from the training data, such as cases acquired in clinical centers that did not provide any of the training images", which the organisers confirmed. **This is an early, explicit example of a site / domain-shift drop.**
- The CRF gave larger gains on the shifted test data. The authors argue the CRF is more robust than the CNN to differences between sites.
- **The most common error was FLAIR hyper-intensities wrongly segmented as edema.** The authors note correct segmentation "regardless [of] motion artefacts in certain sequences" in some cases.
- Footnote: when ET is absent from the reference, the platform scores the case as 0, which lowers the ET upper bound. This is an early instance of the **empty-reference problem** that BraTS later handled with explicit conventions (see [51]).

### Other tasks
- **TBI:** 61 cases (private). Highest reported accuracy at the time.
- **ISLES 2015 (SISS):** ranked 1st of 14. Test DSC 59 ± 31.

## 4. Limitations / discussion points
- The CRF is laborious to configure for each task and hard to tune for multiple classes.
- Pathway sizes and the downsampling factor are hand-chosen. This is the kind of manual configuration nnU-Net later automates ([6]).

## 5. Key terms
- **Receptive field:** the input region that influences one output voxel.
- **Dense inference / dense training:** predicting many voxels in one forward pass of a fully convolutional network.
- **Fully connected CRF:** a conditional random field with pairwise terms between *all* voxel pairs, made efficient with Gaussian kernels.

## 6. How our paper uses it
- **Where it is cited:** `medical_research.md` §5 (category 1, classical CNN/U-Net, next to 3D U-Net [4]) and §6.1 (comparison table, "Pre-U-Net era").
- **Not cited in `draft.md` or `RRD.md`.**
- **Possible uses in our paper:**
  1. The drop from CV to the BRATS 2015 test set, which the authors attribute to **unseen acquisition centres**, is historical evidence that BraTS-style models degrade under site shift. It supports the external-validation motivation in draft §II-C, alongside [40], [41], [43] and [44].
  2. **Foreground-centred segment sampling** is the origin of the foreground oversampling in our training recipe.
  3. DeepMedic's outputs were part of the STAPLE fusion used to create BraTS 2021 initial labels ([3]). This is a small but interesting detail when discussing label noise.
- **Caution:** its numbers are BRATS 2015 numbers with a different label set (4 tumour classes including "non-enhancing"). Do not compare them with BraTS 2021 Dice.
