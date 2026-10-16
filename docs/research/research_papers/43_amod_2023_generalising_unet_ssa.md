# Bridging the Gap: Generalising State-of-the-Art U-Net Models to Sub-Saharan African Populations

| | |
|---|---|
| **Our reference no.** | [43] |
| **Authors** | Alyssa R. Amod, Alexandra Smith, Pearly Joubert, Confidence Raymond, Dong Zhang, Udunna C. Anazodo, Dodzi Motchon, Tinashe E. M. Mutsvangwa, Sébastien Quetin (University of Cape Town; Stellenbosch University; Medical Artificial Intelligence Lab, Lagos; Lawson Health Research Institute, Canada; McGill and partners; trained through the SPARK Academy / CAMERA programme) |
| **Venue** | *arXiv:2312.11770*, 2023 (BraTS-Africa 2023 challenge participant paper, preprint) |
| **Link** | [arXiv](https://arxiv.org/abs/2312.11770) · code: github.com/CAMERA-MRI/SPARK2023 (SPARK_UNN) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full arXiv text |

---

## 1. In one paragraph

This team took part in **BraTS-Africa 2023** and asked **how the composition of the training data affects performance on low-quality Sub-Saharan African (SSA) MRI**. They replicated **OptiNet** (NVIDIA's nnU-Net-based BraTS 2022 runner-up: 3D U-Net, region-based BCE + Dice, noise/blur/brightness augmentation, an extra one-hot foreground channel) and trained four ways:

1. **train_SSA:** BraTS-Africa only (n = 60).
2. **train_GLI:** BraTS adult glioma only (n = 1,251).
3. **train_ALL:** both together (n = 1,311).
4. **train_ftSSA:** train_GLI **fine-tuned** on BraTS-Africa.

Results:
- **SSA data alone was far too little.**
- **The BraTS-only model struggled with oedema / whole tumour on the low-quality SSA scans** (40% of validation cases had WT Dice below chance).
- **Pre-training on BraTS and fine-tuning on SSA worked best.** It **ranked 2nd** in the BraTS-Africa test phase.

## 2. Data
- **BraTS 2023 data:** 1,565 pre-operative adult glioma patients = **1,470 BraTS adult glioma + 95 BraTS-Africa**.
- **BraTS-Africa 2023:** **60 training** cases (labelled), **15 validation** cases (online evaluation, labels hidden), **20 test** cases (hidden).
- **Labels:** **NCR = 1, ED = 2, ET = 3**, background = 0. **ET uses 3, not 4 as in BraTS 2021.**
- **Figure 1:** the visible quality gap (low resolution, especially out-of-plane) between BraTS adult glioma and BraTS-Africa T1Gd images.

## 3. Method
- OptiNet pipeline: stack the 4 modalities plus a one-hot foreground channel (5 × 240 × 240 × 155), crop background, normalise non-zero voxels.
- 3D U-Net (128³ crops), region-based loss (BCE + Dice), augmentation (random crop and flip, **Gaussian noise, Gaussian blur, brightness**).
- **Compute:** one **NVIDIA T4 (16 GB) or V100** on Compute Canada. Models with BraTS adult data: **100 epochs on one fold** (compute-limited). SSA-only and fine-tuned models: up to 150 epochs, 5-fold CV, early stopping.

## 4. Results

### BraTS-Africa validation (n = 15; lesion-wise DSC from the online platform; mean (SD))
| Model | Avg DSC | WT DSC | TC DSC | ET DSC | Avg HD95 |
|---|---|---|---|---|---|
| train_SSA (60 cases) | 59.11 | 61.34 | 58.94 | 57.05 | 130.15 |
| train_ALL | 78.93 | 77.43 | 79.71 | 79.65 | 45.21 |
| **train_GLI (BraTS only)** | 80.04 | **74.68** | 82.18 | **83.27** | 39.75 |
| **train_ftSSA (fine-tuned)** | **82.18** | **90.81** | 79.58 | 76.14 | 38.65 |

- **train_GLI:** good ET, but **40% of cases had WT DSC below chance**. It struggled to separate oedema from normal tissue on low-resolution scans. WT HD95 was about 63 units worse than train_ftSSA.
- **train_ftSSA:** excellent WT, but **26% of cases had ET below chance**.
- Outliers: one case where every model failed on TC (oedema with ET/TC-like intensities); one case that failed on all labels (mean DSC about 35–37, HD95 about 229).
- **Test phase (20 SSA cases):** train_ftSSA **ranked 2nd globally**. Final scores were not public at the time of writing.
- For reference, train_GLI on BraTS adult glioma validation (219 cases): WT / TC / ET DSC 79.81 / 82.12 / 78.48 (lesion-wise, after only 100 epochs).

## 5. Limitations and future work the authors state
- Very small datasets (60 train / 15 val). Limited cross-validation (one fold for the large models).
- Results "need to be interpreted with caution".
- **Future work:** more African data, and "**implementing stronger data augmentations related to scanner artefacts when training on high quality MRI scans**."

## 6. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-C and §IV-B ("[43] already demonstrates that BraTS-trained models require adaptation to perform well on it").
  - `RRD.md` §25 ("external set (DR-05)").
  - `medical_research.md` §4.2, §5, §6.2 ("[43] used 60 labeled SSA cases and found that fine-tuning is needed").
- **Verified:**
  - ✔ 60 labelled SSA training cases.
  - ✔ BraTS-trained models needed fine-tuning to do well on SSA data.
  - ✔ The specific failure was **oedema / WT on low-resolution scans**.
- **⚠ Practical implications for our external evaluation:**
  1. **Size of the labelled external set:** in BraTS-Africa 2023, only the **60 training cases** have public labels; validation (15) and test (20) labels were withheld. **Our external set may be only about 60 cases** unless later releases (e.g., via the Radiology: AI dataset paper or later BraTS-Africa editions) added labelled cases. This drives the "wide CIs" caveat in draft §IV-D. Confirm the number on download.
  2. **Label integers:** this paper confirms **ET = 3** in BraTS 2023 / BraTS-Africa data. Map to our convention (ET = 4) before evaluation.
  3. **Expected failure mode:** BraTS-trained models fail on **WT/oedema** on low-resolution SSA scans. **This matches our blur/low-resolution degradation family**, which is applied per sequence and especially to FLAIR. If M2/M3 (degradation augmentation) improve WT on BraTS-Africa compared with M0, cite this paper; its authors explicitly call for "stronger data augmentations related to scanner artefacts".
  4. They used **lesion-wise** metrics (the BraTS 2023 platform). For comparability, report lesion-wise Dice on BraTS-Africa too ([51]).
- **Compute parallel:** they trained on a **T4**, as we did. This is useful for arguing that our compute-constrained setting is realistic for low-resource deployment.
