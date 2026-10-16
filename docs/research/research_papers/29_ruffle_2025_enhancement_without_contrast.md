# Predicting brain tumour enhancement from non-contrast MR imaging with artificial intelligence: a multi-cohort retrospective diagnostic accuracy study

| | |
|---|---|
| **Our reference no.** | [29] |
| **Authors** | James K. Ruffle, Samia Mohinta, Guilherme Pombo, Asthik Biswas, Alan Campbell, Indran Davagnanam, David Doig, Ahmed Hammam, Harpreet Hyare, Farrah Jabeen, Emma Lim, Dermot Mallon, Stephanie Owen, Sophie Wilkinson, Sebastian Brandner, Parashkev Nachev (UCL Queen Square Institute of Neurology; NHNN; and other London hospitals) |
| **Venue** | *arXiv:2508.16650*, 2025. **Preprint**, not peer-reviewed. |
| **Link** | [arXiv](https://arxiv.org/abs/2508.16650) |
| **Status in our docs** | V-web (preprint) |
| **What these notes are based on** | Full text of the **current arXiv version**. Its literature search runs to 1 April 2026, so it is a revised version. **Numbers may differ from the first (2025) version**; quote the version you cite. |

---

## 1. In one paragraph

The authors trained 3D deep-learning models (nnU-Net v2, SegResNet, SwinUNETR) to **detect and segment enhancing brain tumour using only non-contrast MRI** (T1w, T2w, FLAIR). The training labels were derived *with* post-contrast T1. Data: **11,089 MRI studies from 8,548 patients** across **10 datasets**, 4 countries and 3 continents (including BraTS-SSA / Africa), covering glioma, meningioma, metastases, paediatric tumours and post-operative scans. **nnU-Net was best**: patient-level balanced accuracy **83.0%** (sensitivity 91.5%, specificity 74.4%), ET-volume R² = 0.859. It beat **11 expert radiologists** doing the same blinded non-contrast task (majority vote 71.7%).

## 2. Data and design
| Item | Detail |
|---|---|
| Cohort | 11,089 sessions / 8,548 patients, 2006–2024, 1.5 T and 3 T, multiple vendors. Sources: NHNN (in-house), UPENN-GBM, UCSF-PDGM, EGD, BraTS (GLI, post-treatment GLI, MEN, MET, PED, **SSA**), and others. Adults and children; pre- and post-operative. |
| QC | Cases with inter-sequence motion or registration failure removed; cross-dataset duplicates (r > 0.95) removed |
| Split | **Random 90/10 patient-level split**: 9,980 train / **1,109 test**, test set locked until development finished. No site harmonisation and no site IDs given to the model. |
| Input / labels | Input: T1w, T2w, FLAIR only. Labels: background, normal brain, non-enhancing abnormality, **enhancing disease** (derived from the full set including T1CE). |
| Endpoints | **Primary:** patient-level enhancement detection (any enhancing voxel after a 0.5 softmax threshold). **Secondary:** voxel-level Dice; detection tiers at Dice ≥ 0.3 / 0.5 / 0.7. |
| Reader study | 11 board-certified radiologists, 100 cases each (50 enhancing, 50 not), giving 564 unique cases |
| Statistics | Patient-wise bootstrap (1,000) CIs; paired Wilcoxon on Dice between architectures; paired bootstrap (10,000); McNemar's test vs radiologists; Bonferroni correction; TRIPOD-AI and CLAIM reporting |

## 3. Results
| Metric | nnU-Net |
|---|---|
| Patient-level balanced accuracy | **83.0%** (95% CI 79.1–87.2) |
| Sensitivity / specificity | **91.5%** / **74.4%** |
| Enhancement-volume R² | 0.859 |
| Enhancing cases reaching Dice ≥ 0.3 / ≥ 0.5 / ≥ 0.7 | 76.8% / 67.5% / 50.2% (of 992) |
| Radiologists (majority vote, 564 cases) | Balanced accuracy 71.7% (sensitivity 77.6%, specificity 65.8%); mean of individual readers 69.8% |

- **By pathology (Dice ≥ 0.3):** meningioma 93%, pre-surgical glioma 76%, metastases 74%, post-operative glioma 74%, **paediatric 45%**.
- **Failure analysis (260 failing cases):** small lesions < 0.5 cm³ 40.4%; atypical enhancement 38.5%; false positives 11.5%; post-operative change 6.5%; paediatric 3.1%. Failures also linked to "**marked imaging artefact or suboptimal image quality in older acquisitions**". The authors suggest models "potentially incorporate **image quality assessment to flag unreliable predictions**."
- **Uncertainty (entropy):** mean entropy 0.160 ± 0.089 in the ET channel, and **"There were 0 cases with high uncertainty (i.e. with entropy > 0.5)"**, although 260 test cases failed. Probabilities were **not calibrated**, and the authors present entropy only descriptively.

## 4. Limitations the authors state
- Adults over-represented relative to children, and large lesions over-represented relative to small ones.
- Specificity is lower than sensitivity.
- **Predicted probabilities are not calibrated.** "Post hoc calibration would be essential before any predicted probability is used to guide uncertainty-based deployment decisions."
- Small lesions are hard, partly because Dice loss is biased against small structures.

## 5. How our paper uses it
- **Where it is cited:**
  - `RRD.md` §25 ("contrast-absent condition").
  - `medical_research.md` §5 (latest work in the missing/degraded line) and §12.3 (the degradation table row "Contrast absent: T1ce replaced by T1 — contraindicated gadolinium [29]").
- **Not cited in `draft.md` yet.** The draft's Table I includes "Contrast absent: T1ce replaced by T1". Cite [29] (and [27]) there as the clinical motivation: **gadolinium may be contraindicated** (renal impairment, allergy, children, repeated follow-up).
- **Key distinction to state in our paper:** [29] trains a model **specifically** to predict enhancement from non-contrast input. Our "contrast absent" condition feeds T1 in the T1ce channel to a model trained with real T1ce. That is a **silent input error**, not a model designed for the task. [29] shows the information is partly present in non-contrast images; our benchmark measures whether a *standard* model fails silently when contrast is missing.
- **Evidence for our RQ3 (failure detection):** **softmax entropy flagged none of the 1,109 test cases as high-uncertainty** (entropy > 0.5) despite 260 detection failures. This is a large-scale example that **raw softmax entropy can miss failures**. It supports comparing entropy against TTA and ensemble disagreement ([33], [34]) and evaluating with risk–coverage rather than assuming entropy works.
- **External-set relevance:** BraTS-SSA (Africa) is among their cohorts, so this paper is also a data point that heterogeneous international data can be pooled. Be careful not to imply that they evaluated BraTS-Africa separately unless the subgroup table confirms it.
