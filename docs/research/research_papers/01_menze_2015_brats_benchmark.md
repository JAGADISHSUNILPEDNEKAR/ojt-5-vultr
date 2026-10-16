# The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)

| | |
|---|---|
| **Our reference no.** | [1] |
| **Authors** | Bjoern H. Menze, Andras Jakab, Stefan Bauer, Jayashree Kalpathy-Cramer, Keyvan Farahani, … Mauricio Reyes, Koen Van Leemput (60+ authors, including every participating team) |
| **Venue** | *IEEE Transactions on Medical Imaging*, vol. 34, no. 10, pp. 1993–2024, Oct 2015 (online Dec 2014) |
| **DOI** | [10.1109/TMI.2014.2377694](https://doi.org/10.1109/TMI.2014.2377694) · free author manuscript: [PMC4833122](https://pmc.ncbi.nlm.nih.gov/articles/PMC4833122/) |
| **Status in our docs** | V-known |
| **What these notes are based on** | Full text of the PMC author manuscript |

---

## 1. In one paragraph

This is the founding paper of the BraTS challenge. It reports the MICCAI 2012 and 2013 brain-tumour segmentation benchmarks. Twenty algorithms were run on 65 real multi-contrast MRI scans (T1, T1c, T2, FLAIR) of low- and high-grade glioma, plus 65 synthetic scans. The paper establishes the conventions every later BraTS paper uses: the four input sequences, co-registered and skull-stripped volumes at 1 mm isotropic resolution, the label definitions, and evaluation on three nested regions (whole tumour, tumour core, active/enhancing tumour) scored with Dice and Hausdorff distance. Its headline findings:

- Expert raters disagree substantially (Dice 74–85%).
- No algorithm was best on all three regions.
- Fusing several algorithms by hierarchical majority vote always beat the best single algorithm.

## 2. Problem and motivation

- Glioma assessment in clinic relied on qualitative reading or crude measures such as the largest axial diameter. Automated volumetry could be more accurate and reproducible.
- Before BraTS, every tumour-segmentation method was validated on a small private dataset, with its own metrics, sequence combination and sub-compartment definitions, so methods could not be compared.
- The segmentation problem is hard. Lesions are defined only by intensity *relative* to surrounding tissue, boundaries are smooth or obscured by partial voluming and **bias field**, tumours vary hugely in size and location (so strong shape priors fail), and mass effect displaces normal anatomy.

## 3. Data

| Item | Detail |
|---|---|
| Real (clinical) cases | 65 multi-contrast scans: 14 low-grade, 51 high-grade glioma. Mix of pre- and post-therapy scans. |
| Sites | 4: Bern, Debrecen, Heidelberg, Massachusetts General Hospital. Several vendors, 1.5 T and 3 T, 2D and 3D sequences. |
| Sequences | T1 (2D, 1–6 mm slices); T1c (3D, mostly 1 mm isotropic); T2 (2D axial, 2–6 mm); FLAIR (2D, 2–6 mm) |
| Pre-processing | Rigid co-registration to T1c (ITK, mutual information), resampling to **1 mm isotropic** with linear interpolation, **skull stripping** for anonymisation. No registration to a common atlas space. |
| Synthetic cases | 65 (35 HG, 30 LG) generated with TumorSim on BrainWeb anatomies, degraded with Gaussian noise and polynomial bias fields. |
| 2012 split | Training: 10 LG + 20 HG real cases (+ 50 synthetic). On-site test: 11 HG + 4 LG real (+ 15 synthetic). |
| Annotation | Training cases labelled by 4 raters, 2012 test cases by 3, extra 2013 test cases by 1. |

### Label definitions (the origin of the BraTS labels)

- **Edema:** segmented mainly on T2, cross-checked on FLAIR.
- **Gross tumour core:** enhancing and non-enhancing structures, using T1c hyper-intensities plus T1 appearance.
- **Enhancing core:** threshold of T1c intensity inside the gross core; the threshold was chosen visually, case by case.
- **Necrotic (or fluid-filled) core:** low-intensity structures inside the enhancing rim on T1c.
- **Non-enhancing (solid) core:** what remains of the gross core.

Multiple raters were fused with a **hierarchical majority vote**. Labels are ordered by "severity": edema < non-enhancing < necrotic < enhancing. A voxel gets the most severe label that at least half the raters agree on. STAPLE was rejected because it produced anatomically implausible fusions.

### Evaluation regions (still used today)

- **Whole tumour:** all tumour labels.
- **Tumour core:** all labels except edema.
- **Active tumour:** the enhancing core only, evaluated on high-grade cases.

Metrics were Dice (the main ranking metric), Hausdorff distance, sensitivity and specificity. Evaluation ran through online platforms (VSD in Bern, and MIDAS from Kitware), using the open-source COVALIC tool.

## 4. Key results

### Inter-rater agreement (the "human ceiling")
- Inter-rater Dice ranged from **74% to 85%**.
- Median inter-rater Dice: **whole 87%**, **core 94% (HG) / 82% (LG)**, **active 77%**.
- Dispersion is high, with standard deviations of 10% or more for the hard tasks (LG core, HG active). The authors therefore argue for comparing *distributions*, not just means or rankings.

### Algorithms (off-site evaluation across 2012 and 2013)
- Best whole-tumour Dice: about 82% (Zhao (I)).
- Best core Dice: about 70% (Subbanna).
- Best active-tumour Dice: about 61% (Festa).
- Best Hausdorff distances: about 5–10 mm for whole and active, about 20 mm for core.
- **No single algorithm ranked top-5 on all three regions.**
- Top methods were mostly discriminative (often random forests) with spatial regularisation such as MRFs. Low-ranked methods had basic features and no spatial regularisation, which produced small false-positive islands.
- **Metric choice changes rankings.** Festa's method had excellent mean Dice on the active region but missed the active region entirely in 3 volumes. Its mean Hausdorff distance was therefore poor, because a few failed cases dominate a mean distance metric.

### Fusion
- The oracle per-case "Best Combination" reached about 90 / 80 / 70% Dice (whole / core / active). It is a theoretical upper bound because it needs the ground truth.
- **Hierarchical majority vote over 4 or more algorithms always beat the best individual algorithm**, removed most of the poor-Dice outliers, and matched or exceeded inter-rater Dice. The authors' explanation is ensemble variance reduction.

### Synthetic vs real data
Synthetic cases were segmented much better than real ones. The authors conclude that algorithms handle variation in shape and location well **when intensities are calibrated reproducibly**. The bottleneck is intensity variation between scanners and protocols.

## 5. Limitations the authors state
- Linear interpolation was used even though resolution varied greatly between sequences and centres.
- The simple label-fusion rule can be criticised.
- Post-hoc benchmarks cannot explain *why* an algorithm works or fails.
- Ranking on mean Dice alone is fragile, because the choice of metric affects rankings.
- The dataset was still small given tumour variability.
- The 2012 vs 2013 off-site comparison was not fair: 2012 teams had months of access to the test images.
- **Lesson learned:** put multiple annotations on the *test* set, not the training set, and distribute maximally homogenised data.

## 6. Key terms
- **T1 / T1c (T1ce, T1-Gd) / T2 / FLAIR:** the four structural MRI sequences. T1c is acquired after gadolinium contrast. Enhancement on T1c marks blood–brain-barrier breakdown (active tumour).
- **Whole tumour (WT), tumour core (TC), enhancing tumour (ET):** the nested evaluation regions. In this paper ET is called "active tumour".
- **Hierarchical majority vote:** severity-ordered label fusion.
- **Inter-rater variability:** disagreement between human experts, used as an upper bound on meaningful accuracy.

## 7. How our paper uses it
- **Where it is cited:**
  - `medical_research.md` §5 calls it the foundation of the generalisation line.
  - §10 uses it as the origin of 4-channel early fusion ("standard since BraTS 2015").
  - §15 uses it to justify WT/TC/ET Dice for comparability.
- **In `draft.md`:** [1] appears in the reference list but is **not cited anywhere in the body text**. Either cite it (e.g., in the Introduction or §IV-A when defining WT/TC/ET) or drop it from the list.
- **Arguments it supports in our paper:**
  1. *Inter-rater Dice of 74–85%* puts any small Dice difference in context. A 1-point gain is far below human disagreement, which supports our non-inferiority framing.
  2. The authors explicitly name **bias field and partial voluming** as reasons segmentation is hard. That is historical motivation for including bias-field and blur/low-resolution degradations in our benchmark (Table I of the draft).
  3. Its observation that **a few failed cases dominate a mean distance metric** (the Festa example) motivates reporting worst-decile Dice and the fraction of failures, which we do.
  4. Its finding that **intensity calibration across scanners is the bottleneck** supports external validation on a different population (BraTS-Africa).
- **Caution:** do not quote this paper's Dice numbers next to modern results. Data, labels and methods (pre-deep-learning) are not comparable.
