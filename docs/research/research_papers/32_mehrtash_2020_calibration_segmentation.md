# Confidence Calibration and Predictive Uncertainty Estimation for Deep Medical Image Segmentation

| | |
|---|---|
| **Our reference no.** | [32] |
| **Authors** | Alireza Mehrtash, William M. Wells III, Clare M. Tempany, Purang Abolmaesumi, Tina Kapur (University of British Columbia; Brigham and Women's Hospital / Harvard Medical School) |
| **Venue** | *IEEE Transactions on Medical Imaging*, vol. 39, no. 12, pp. 3868–3878, 2020 |
| **DOI / link** | [10.1109/TMI.2020.3006437](https://doi.org/10.1109/TMI.2020.3006437) · [arXiv:1911.13273](https://arxiv.org/abs/1911.13273) · [PubMed 32746129](https://pubmed.ncbi.nlm.nih.gov/32746129/) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full arXiv text |

---

## 1. In one paragraph

The paper shows that **U-Net-style FCNs are poorly calibrated (over-confident)**, especially when trained with **Dice loss** and batch normalisation. It compares cross-entropy and Dice loss for both segmentation quality and calibration, and proposes **deep ensembles (M models from random initialisation)** to calibrate them. Results across **brain tumour (BraTS 2017), heart (ACDC) and prostate (PROSTATEx/PROMISE12)**:

- **Dice loss gives better segmentation but worse calibration** than cross-entropy.
- **Ensembling (even M = 5) markedly improves calibration and also improves Dice.** It beats MC dropout.
- A **segment-level uncertainty, the average entropy over the predicted segment H(Ŝ), correlates strongly with Dice** (r ≈ −0.77 to −0.92), and can flag out-of-distribution cases.

## 2. Data
| Task | Train | Val | Test | Notes |
|---|---|---|---|---|
| **Brain tumour (BraTS 2017)** | 66 (CBICA) | 22 (CBICA) | **102 (TCIA)** | **Trained on the CBICA/UPenn subset, tested on TCIA multi-institution data**, a cross-site split. Classes: non-enhancing tumour, edema, enhancing tumour. Resampled to 1×1×2 mm; 224×224 axial slices (2D). |
| Heart (ACDC) | 40 | 10 | 50 | End-diastole only |
| Prostate | 16 (PROSTATEx) | 4 | 20 (PROSTATEx) + **35 PROMISE12** (OOD only) | PROMISE12 is multi-vendor, used for OOD detection |

## 3. Methods
- 2D FCN (U-Net) with batch normalisation, trained with **CE** or **Dice** loss.
- **Calibration methods:** **ensembles** (M up to 50, random init and shuffling, no adversarial training) and **MC dropout**.
- **Metrics:** NLL, Brier score, **ECE** (expected calibration error = weighted mean gap between confidence and accuracy over bins), and reliability diagrams. All computed inside bounding boxes around the segments, as well as over whole volumes.
- **Segment-level uncertainty:** H(Ŝ) = mean voxel entropy over the predicted segment. Correlated with logit(Dice).

## 4. Results (brain rows from Table II; bounding-box calibration)
| Model | NLL | Brier | **ECE %** | Dice NET | Dice ED | Dice ET |
|---|---|---|---|---|---|---|
| CE, single | 0.52 | 0.23 | 8.11 | 0.37 | 0.47 | 0.58 |
| CE, ensemble (M = 50) | 0.29 | 0.15 | **3.28** | 0.49 | 0.59 | 0.68 |
| **Dice loss, single** | 0.62 | 0.23 | **13.20** | 0.45 | 0.60 | 0.67 |
| Dice loss + MC dropout | 1.14 | 0.18 | 8.96 | 0.43 | 0.58 | 0.64 |
| **Dice loss, ensemble (M = 50)** | 0.31 | 0.14 | **3.71** | **0.51** | **0.66** | **0.74** |

- Single models: **CE is better calibrated** (NLL, ECE). **Dice loss segments better.**
- **Ensembles give significantly better calibration on every metric and task.** With **M = 5**, NLL for brain-tumour models dropped by about 62%.
- MC dropout always helped Dice-loss models, but did not help CE models for brain and heart.
- **Segment-level entropy vs Dice:** r = −0.78 for brain, −0.92 for prostate, −0.77 for heart. **For prostate, the worst cases were out-of-distribution** (endorectal-coil images in PROMISE12), and H(Ŝ) flagged them.
- **Note:** brain Dice values are low (0.37–0.74) because the 2D model was trained on only 66 cases and tested cross-site.

## 5. Key conclusions
- "U-Nets … tend to produce **overconfident predictions for both correct and erroneous classifications**."
- **Ensembling with M ≥ 5** is a practical recipe that improves both calibration and accuracy.
- Average segment entropy from a **calibrated ensemble** can predict segmentation quality and help with OOD detection.

## 6. Limitations
- 2D models, small training sets, a single brain split. Most calibration numbers come from 50-member ensembles, which are very expensive.
- The OOD analysis is preliminary (prostate).

## 7. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-B: "U-Net segmentation confidence is known to be poorly calibrated [32]".
  - `RRD.md` §25 ("ECE (FD-10)").
  - `medical_research.md` §4.3, §5, §6.2 and §9 ("Measure ECE on the test split").
- **Verified:** ✔ U-Nets are over-confident. ✔ Dice loss worsens calibration. ✔ Ensembles calibrate. All are stated explicitly.
- **Directly relevant to our design:**
  1. **Our M0 loss is CE + soft Dice.** This paper predicts that the Dice term **worsens calibration**, so expect over-confident softmax. That is one reason the entropy signal may be weak (see also [31], [29]).
  2. Our **3-seed ensemble** is in line with the M ≥ 5 recommendation, but smaller. **Three members is below their "M = 5" point.** Acknowledge it as a compute-limited choice and cite this paper.
  3. **Define ECE the same way** (binned confidence vs accuracy) and say where it is computed: whole volume or a bounding box/foreground region. Background voxels dominate whole-volume ECE.
  4. **Interesting contrast with [31]:** here, the average entropy over the predicted segment correlates well with Dice (r ≈ −0.78 for brain). Jungo et al. found mean aggregation near chance. The difference is likely (a) ensemble-calibrated probabilities vs a single model and (b) normalisation over the predicted segment vs the whole volume. **Our entropy signal should normalise over the predicted segment**, as H(Ŝ) does, and is likely to work better with ensemble probabilities. Mention both papers when justifying the signal design.
  5. **The cross-site brain split (CBICA → TCIA)** is an early example of evaluating calibration under institutional shift within BraTS-derived data.
