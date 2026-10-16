# The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification

| | |
|---|---|
| **Our reference no.** | [3] |
| **Authors** | Ujjwal Baid, Satyam Ghodasara, Suyash Mohan, Michel Bilello, Evan Calabrese, … Christos Davatzikos, John Mongan, … Spyridon Bakas (very long consortium list, including about 60 volunteer neuroradiologist annotators) |
| **Venue** | *arXiv:2107.02314*, 2021 (challenge design / dataset paper, **not peer-reviewed**) |
| **Link** | [arXiv](https://arxiv.org/abs/2107.02314) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full arXiv text |

---

## 1. In one paragraph

This paper describes the 10th BraTS challenge (2021), organised by RSNA, ASNR and MICCAI. It has two tasks:

- **Task 1:** segmentation of glioma sub-regions.
- **Task 2:** prediction of MGMT promoter methylation status from MRI.

The dataset grew from 660 cases (BraTS 2020) to **2,040 patients** of pre-operative multi-parametric MRI (T1, T1Gd, T2, T2-FLAIR). Every case has standardised pre-processing: NIfTI conversion, co-registration to the SRI24 template, 1 mm³ isotropic resampling, and skull stripping. Labels are NCR = 1, ED = 2, ET = 4, and evaluation is on ET, TC and WT. **The BraTS 2021 Task 1 training set (1,251 cases) is exactly the data our project trains and tests on.** This paper is the formal definition of that dataset.

## 2. Data

### Size and splits (Table 1)
| Year | Total | Train | Val | Test |
|---|---|---|---|---|
| 2012 | 50 | 35 | – | 15 |
| 2017 | 477 | 285 | 46 | 146 |
| 2020 | 660 | 369 | 125 | 166 |
| **2021** | **2,040** | **1,251** | **219** | **570** |

- Only training labels are released. Validation labels are hidden (online leaderboard). The test set is never shared; teams submit containers.
- The test phase includes a cohort that is in neither training nor validation, described as "testing out of distribution".
- For ranked submissions, participants **may not use extra data or pretrained models**.

### Sources
The data are retrospective and multi-institutional, acquired under standard clinical conditions with different scanners and protocols, so image quality is "vastly heterogeneous". The added cases come from the TCIA collections (TCGA-GBM, TCGA-LGG, IvyGAP, CPTAC-GBM, ACRIN-FMISO-Brain) plus private institutional contributions.

### Pre-processing (applied by the organisers)
DICOM → NIfTI (strips PHI) → co-registration to the **SRI24 anatomical template** → resampling to **1 mm³** → **skull stripping** with a deep-learning method that uses a brain-shape prior and is agnostic to sequence. The pipeline is public in CaPTk and the FeTS tool.

### Annotation protocol
1. Automatic initial labels: **STAPLE fusion of nnU-Net, DeepScan and DeepMedic**, all trained on BraTS 2020.
2. Manual refinement by volunteer neuroradiology annotators in ITK-SNAP.
3. Iterative review and approval by two senior board-certified neuroradiologists, each with more than 15 years' experience.

### Labels
- **ET (label 4):** enhancing tumour, covering both avid and faint enhancement on T1Gd.
- **NCR (label 1):** necrotic core, hypo-intense on T1Gd. In 2017–2020 this label was "NCR/NET".
- **ED (label 2):** peritumoral edematous and infiltrated tissue, the FLAIR hyper-intense envelope. It *includes infiltrative non-enhancing tumour*.
- Evaluation regions: **ET**; **TC** = ET + NCR (what is typically resected); **WT** = TC + ED.
- The authors stress that sub-regions are **image-based, not strict biological entities**.

### Common errors of automatic segmentation (Section 2.1.5)
1. Choroid plexus and T1-bright blood products labelled as ED.
2. Vessels inside the edema labelled as ET.
3. Vessels inside the edema labelled as ED.
4. Periventricular white-matter hyper-intensities labelled as tumour.

## 3. Evaluation
- **Task 1 metrics:** Dice and **HD95**, plus sensitivity and specificity.
- **Ranking:** each team is ranked per test subject, per region and per metric (BraTS 2020: 166 × 3 × 2 = 996 rankings). These are averaged into a per-patient Cumulative Rank and then averaged over patients into a Final Ranking Score (FRS).
- **Significance of rank differences:** a permutation test (100,000 permutations) for every pair of teams.
- **Task 2:** ranked by AUC, with accuracy, F-score and MCC also reported. The paper notes that AUC "does not guarantee the model is calibrated".

## 4. Limitations the authors state
- **Each case was refined by a single annotator** plus approvers, so **inter-rater agreement cannot be assessed**.
- MGMT status was measured with different lab methods and thresholds across sites, so only a binary label is given.
- Scans contain other abnormalities, such as white-matter hyper-intensities from small-vessel disease, which were **not annotated**.
- Future directions: other brain abnormalities, post-operative scans with a resection-cavity label (realised in BraTS 2024, see [52]), and **federated** data collection for generalisability (see [40], [41]).

## 5. Key terms
- **mpMRI:** multi-parametric MRI.
- **SRI24:** a standard adult brain atlas; all BraTS volumes are 240 × 240 × 155 in this space.
- **STAPLE:** Simultaneous Truth and Performance Level Estimation, a label-fusion algorithm.
- **MGMT promoter methylation:** a DNA-repair gene marker that predicts response to temozolomide chemotherapy.
- **FRS:** Final Ranking Score.

## 6. How our paper uses it
- **Where it is cited:**
  - `draft.md` §IV-A: "co-registered, skull-stripped, and resampled to 240×240×155 at 1.0 mm isotropic by the challenge organizers [3]".
  - `RRD.md` §25: the dataset definition.
  - `medical_research.md` §1, §3.1, §3.4, §15.
- **What it supports:**
  1. The dataset definition: 1,251 training cases with four sequences and labels {1, 2, 4}.
  2. That **no resampling, registration or skull stripping is needed**, because the organisers did it.
  3. Our leakage audit assumes one pre-operative scan per patient (`medical_research.md` §3.4). The paper describes the data as pre-operative baseline scans from 2,040 patients, which fits that assumption. **It does not state "one scan per patient" in so many words**, so phrase this carefully.
  4. **The heterogeneity of BraTS image quality** ("vastly heterogeneous") is useful when arguing that degradations are realistic and that clean-data Dice already hides quality variation.
- **Points to be careful about:**
  - This is an arXiv challenge-design paper, not a peer-reviewed results paper. It contains **no** segmentation results.
  - **Single-annotator labels** mean the reference standard itself carries noise. This is worth one line in our Limitations when interpreting small Dice differences, together with Kofler et al. [39].
  - Our split is a random 80/20 split of the *training release*. We do not use the official validation or test sets (their labels are hidden).
  - Common error 2 ("vessels marked as ET") and a contrast-absent T1ce are related failure modes for ET. They are relevant when interpreting our "contrast absent" condition.
