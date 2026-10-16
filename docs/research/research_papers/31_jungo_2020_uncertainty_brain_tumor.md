# Analyzing the Quality and Challenges of Uncertainty Estimations for Brain Tumor Segmentation

| | |
|---|---|
| **Our reference no.** | [31] |
| **Authors** | Alain Jungo, Fabian Balsiger, Mauricio Reyes (University of Bern) |
| **Venue** | *Frontiers in Neuroscience*, vol. 14, article 282, published 8 April 2020 |
| **DOI / link** | [10.3389/fnins.2020.00282](https://doi.org/10.3389/fnins.2020.00282) · [PubMed 32322186](https://pubmed.ncbi.nlm.nih.gov/32322186/) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full open-access PDF from Frontiers |

---

## 1. In one paragraph

The paper systematically compares common **uncertainty-estimation methods** for brain-tumour segmentation on BraTS 2018 along three axes:

1. **Calibration**, at the dataset level and the subject level.
2. **Error localisation:** do uncertain voxels match the wrong voxels?
3. **Segmentation failure detection:** can a per-subject summary of uncertainty flag bad segmentations?

Findings:
- Uncertainty looks **well calibrated at the dataset level but is miscalibrated for most individual subjects**.
- Voxel-wise error localisation is limited.
- **Subject-level aggregation of uncertainty can detect failed segmentations, but only with smarter aggregation.** Simple **mean** aggregation performed **about as well as chance (AUC ≈ 0.5), and below 0.5 for ET**.
- **Ensembles were best overall.**

## 2. Data and set-up
| Item | Detail |
|---|---|
| Data | BraTS 2018 training set (285 subjects), split **100 train / 25 val / 160 test**, stratified by grade |
| Pre-processing | Subject-wise z-score (on top of organiser pre-processing) |
| Network | U-Net-like with 2D + 1D convolutions on 5-slice sub-volumes (Nikolov-style); 4 pooling levels; dropout p = 0.05; BatchNorm; ReLU; **3 sigmoid outputs (WT, TC, ET)** |
| Training | 50 epochs, Adam (lr 1e-4), cross-entropy, batch 24, **no augmentation and no extensive tuning** (to isolate uncertainty effects) |

## 3. Uncertainty methods compared
- **Baseline:** softmax/sigmoid probability (entropy).
- **MC dropout** at several dropout strengths and placements, and **concrete dropout** (learned rate).
- **Ensemble** (several independently trained networks).
- **Aleatoric:** a learned noise/variance output.
- **Auxiliary networks:** a separate network trained to predict the baseline's errors, from segmentation or from features.

## 4. Metrics
- **ECE** (expected calibration error) at subject level; **reliability diagrams**.
- **U-E:** uncertainty–error overlap (Dice between thresholded uncertainty and the error map).
- **Subject-level failure detection:** voxel uncertainty aggregated into one number per subject by:
  - **mean** (negative mean uncertainty);
  - **prior-knowledge weighting** (down-weight boundary uncertainty, normalise by volume) with mean, sum or logsum, fed to a random-forest Dice regressor;
  - **automatically extracted features** (102 PyRadiomics features of the thresholded uncertainty map) with a random-forest regressor.
- Evaluated with **Spearman's ρ** against true Dice, **AUC-ROC** for failed vs successful cases, and **Youden accuracy**.
- **Failure definition:** Dice below the **average inter-rater Dice** reported for BraTS 2013 by Menze et al. ([1]).

## 5. Results
1. **Calibration:**
   - Dataset level: good for every region.
   - **Subject level: under- or over-confidence in 39% / 25% (WT), 30% / 32% (TC) and 21% / 41% (ET) of test subjects. Fewer than 40% of subjects are well calibrated.** ET leans towards **over-confidence**.
2. **Voxel-wise quality (ECE, U-E):** all methods are similar. **The ensemble is slightly best.** MC dropout is usually marginally better than no MC. Aleatoric is worst. **Plain softmax is competitive.**
3. **Failure detection:**
   - **Mean aggregation is near chance (AUC ≈ 0.5), and below 0.5 for ET** (uncertainty rises with segmentation quality, not against it).
   - Prior-knowledge aggregation and especially **automatically extracted features** give good separation and good correlation with Dice.
4. **Less training data gives worse uncertainty quality** (higher ECE).

## 6. Authors' recommendations
- "As a rule of thumb, **we suggest using ensembles when resources allow it.** Otherwise … MC dropout."
- Use voxel-wise uncertainty with care for corrections and user feedback, because subject-level calibration is poor.
- **Boundary uncertainty scales with tumour size**, which biases simple aggregates. Down-weight it or normalise it.

## 7. Limitations
- BraTS 2018 with a small training set (100) and no augmentation, so absolute Dice is low.
- In-distribution only: no shift or corruption.
- The failure threshold borrows BraTS 2013 inter-rater values.

## 8. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-B: "Jungo et al. [31] established the standard toolkit of calibration, error localization, and failure-detection analysis for brain tumor uncertainty."
  - `RRD.md` §25 ("uncertainty methodology").
  - `medical_research.md` §5, §6.2 and §7 Gap B ("in-distribution").
- **⚠ Direct consequence for our detector design (draft §III-E):** our signal (1) is "**mean softmax entropy within the predicted tumor plus a boundary band**". Jungo et al. found **mean aggregation near chance, and inverted for ET**, partly because **boundary uncertainty grows with tumour size**. A boundary band would emphasise exactly that confound. Options:
  - Normalise by predicted volume, or exclude a thin boundary shell (their prior-knowledge weighting).
  - Report entropy as the **weak baseline it is expected to be**, and pre-register that expectation.
  - Rely more on **pairwise-Dice disagreement** (TTA or ensemble), which [33] found strong.

  Whichever option is chosen, cite [31] when explaining it.
- **Also supports:**
  - Ensembles as the best uncertainty source, which motivates our 3-seed ensemble signal (3).
  - Subject-level miscalibration, which motivates reporting ECE ([32]) and not trusting raw softmax.
  - Failure thresholds defined relative to human agreement. We use a fixed Dice < 0.5, with 0.3 and 0.7 as sensitivity analyses. Jungo's inter-rater-based threshold is an alternative worth mentioning.
