# Tumour Grade — Task Definition

**Phase 2 / 4 / 5 / 6 / 7 / 13 / 14 deliverable. Research artefact. No grade
model exists, none has been trained, and the production API is unchanged.**

Companion to [`grade_dataset_comparison.md`](grade_dataset_comparison.md)
(why this dataset) and [`grade_training_plan.md`](grade_training_plan.md)
(how it would be trained). The released tumour-type classifier
([`classification_v1.md`](classification_v1.md)) is untouched and is not a
dependency of anything here.

---

## 1. The task, in one block

```text
Input:          One preoperative brain MRI case — T1, T1c (post-contrast),
                T2 and T2/FLAIR volumes, skull-stripped, 1 mm isotropic,
                plus a tumour segmentation (source declared per run, §6.3)

Target:         WHO CNS 2021 grade, as recorded in the UCSF-PDGM column
                `WHO CNS Grade`

Classes:        PRIMARY   binary  — grade 4  vs  grade 2-3
                           ("high-grade (WHO CNS 2021 grade 4)" vs
                            "lower-grade (WHO CNS 2021 grade 2-3)")
                SECONDARY 3-class — grade 2 / grade 3 / grade 4
                           EXPLORATORY ONLY, cross-validated, never released
                           as a headline (§5)

Primary metric:      Balanced accuracy (patient level)
Secondary metrics:   ROC-AUC, PR-AUC, sensitivity, specificity, precision,
                     recall, F1, confusion matrix, ECE — all with 95 % CIs

Patient-level
aggregation:    The unit of prediction is the PATIENT. If the model scores
                slices, slice probabilities are aggregated to one patient
                probability by a rule chosen on validation data and frozen
                before the test set is opened (§8)
```

**The name of the task is "WHO CNS 2021 grade 4 vs grade 2–3".** It is not
"stage", not "cancer stage", not "malignancy", and not "HGG vs LGG" — that last
one is a different label vocabulary belonging to a different dataset (§2.3).

---

## 2. Phase 2 — what "grade" actually means here

### 2.1 The label, verbatim from the dataset

`UCSF-PDGM-metadata_glossary.csv`, distributed by TCIA with the collection:

> **WHO CNS Grade** — *Grade per the 2021 World Health Organization
> Classification of Tumors of the Central Nervous System (WHO CNS 2021)
> (https://doi.org/10.1093/neuonc/noab106)* — values `2,3,4`

So the label is a genuine WHO grade, the edition is named by the data provider,
and the permitted values are exactly 2, 3 and 4.

### 2.2 Consequences that are binding on this project

1. **"WHO Grade 2/3/4" is legitimate terminology** for a model trained on this
   target — provided the edition is always printed with it (*WHO CNS 2021*),
   because the same tumour can carry a different numeral under WHO 2016.
2. **Grade 1 and grade 5 do not exist in this task.** The dataset is *diffuse
   glioma only*; WHO grade 1 entities (e.g. pilocytic astrocytoma) are outside
   the cohort, and there is no grade 5 in any WHO CNS edition. Neither will ever
   be produced, offered as an option, or shown in a UI.
3. **Grade 4 ≠ glioblastoma.** 28 of 402 grade-4 studies are *Astrocytoma,
   IDH-mutant*. The model predicts a grade, and the output must never be
   rendered as a diagnosis of glioblastoma.
4. **Grade is not IDH status.** Grade 4 contains 28 IDH-mutant cases; grade 2
   contains 10 IDH-wildtype cases. The two labels are not interchangeable and
   one may not be substituted for the other.
5. **The cohort is adult diffuse glioma, preoperative, single institution.**
   Meningioma and pituitary tumours — two of the three classes the released
   tumour-type classifier predicts — are **not in this dataset at all**. A grade
   prediction is therefore only meaningful for a case whose tumour is a diffuse
   glioma, which the system cannot itself establish. This is a first-order
   limitation, carried into the model card and into §9.

### 2.3 The mapping this project refuses to make

```text
HGG → WHO Grade 4      NOT PERFORMED
LGG → WHO Grade 2      NOT PERFORMED
```

BraTS distributes `HGG`/`LGG` — cohort membership ("glioblastoma" vs "lower
grade glioma"), pathologically confirmed but with **no numeral per case**. Under
WHO CNS 2021 the mapping fails in both directions: "lower grade" spans grade 2
*and* 3, and an IDH-wildtype grade 2/3 astrocytoma with molecular glioblastoma
features is grade 4 while sitting in an "LGG" folder. Any model trained on
BraTS labels would have to be described as **high-grade vs low-grade
classification** and nothing else.

---

## 3. Phase 4 — compatibility with the existing MRI pipeline

The production segmentation pipeline is **not modified, retrained, or
reconfigured** by anything in this document.

### 3.1 Training input vs deployment input

| | **Training input** (UCSF-PDGM) | **Deployment input** (this application) |
|---|---|---|
| Modalities | T1, T1c, T2, T2/FLAIR (+ SWI, DWI, ASL, HARDI, unused) | `t1`, `t1ce`, `t2`, `flair` — required by `POST /api/v1/predict` |
| Resolution | 1 mm isotropic | 1 mm isotropic (BraTS convention) |
| Spatial reference | each patient's **own T2/FLAIR space**, non-linear ANTs registration between sequences; matrix size varies per patient | **SRI24-style atlas grid, 240×240×155**, uniform across the dataset the U-Net was fingerprinted on (`resampling_required = False`) |
| Skull stripping | Yes — deep-learning brain mask (`github.com/ecalabr/brain_mask`) | Yes — assumed BraTS-style, pre-stripped by the uploader |
| Intensity scale | Raw NIfTI values, single 3 T GE scanner, two contrast agents | Arbitrary per uploader; the U-Net applies per-case foreground z-score |
| Segmentation | Provided: enhancing / non-enhancing-necrotic / FLAIR-abnormality, **expert-corrected** | Produced: the 3D U-Net's 4-class output (background/NCR/ED/ET) |
| N4 bias correction | **Not stated by the source — to be verified on download** | Not applied in the app |

### 3.2 The differences that matter, and what is done about each

| Difference | Consequence | Handling |
|---|---|---|
| **Spatial grid** (native FLAIR space vs 240×240×155 atlas) | A model that reads whole volumes would learn grid geometry | The model never sees a whole volume. It sees a **tumour ROI crop** resampled to a fixed size — the same device the released classifier uses to bridge two unrelated domains. Grid differences are cropped away |
| **Segmentation source** (expert masks in training, U-Net masks in deployment) | Silent train/serve skew | Both are measured. The frozen test set is scored **twice** — once with dataset masks, once with production-U-Net masks — and both numbers are published (§6.3) |
| **Scanner diversity** (one 3 T GE scanner vs anything a user uploads) | Optimistic internal test performance | This is the entire reason for the external validation set. The internal test number is never quoted alone |
| **Intensity scale** | Domain shift | Reuse the released ROI normalisation: percentile-clip (0.5/99.5) then min–max on the crop. It assumes neither dataset's intensity range |
| **Modalities present** | UCSF has more than four; deployment has exactly four | Only T1, T1c, T2, FLAIR are read. SWI/DWI/ASL/HARDI are **not used**, because the deployment input cannot supply them. A model that needed them could never be served |

### 3.3 Is the existing segmentation output usable as the ROI source?

```text
MRI → existing 3D U-Net → tumour ROI → grade classifier
```

Architecturally: yes — this is exactly how the released tumour-type classifier
is wired, and the ROI machinery already exists and is frozen.

Scientifically, with one hard constraint: **the U-Net was trained on BraTS 2021,
which contains 260 of the 495 UCSF patients, and all 260 are grade 4**
([`grade_dataset_comparison.md`](grade_dataset_comparison.md) §2.3).
Segmentation-model exposure is perfectly confounded with the positive class, so
U-Net masks may **not** be the training-time ROI source. Dataset masks are used
for training; U-Net masks are used for the deployment-faithful measurement, and
that measurement is reported separately for exposed and unexposed patients.

---

## 4. Phase 6 — patient-level splitting

### 4.1 Rules

1. **Patients are split, never studies and never slices.** The unit is the
   patient, after collapsing the 6 follow-up studies onto their base patient
   (`UCSF-PDGM-0429_FU003d` → the same patient as `UCSF-PDGM-0429`).
2. **Stratify on the 3-class grade (2/3/4), even for the binary task.** If you
   stratify on the binary label, the grade-2 : grade-3 ratio drifts between
   splits (measured: 28/31 in train vs 15/5 in validation), so the "lower-grade"
   class means something slightly different in each split. Stratifying on the
   finer label and deriving the binary target fixes this at no cost.
3. `train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`, and the union is
   every patient. Enforced by `verify_splits()`, which raises rather than warns.
4. **The split is a function of the seed alone** — patients are sorted before
   shuffling, so dict ordering cannot change it.

The released classifier's `training/classification/splitting.py` already
implements all of this and is reused unchanged (60/20/20, seed `20240517`).

### 4.2 The split, as it will actually fall

Computed by running that function on the 495 real patients:

| Split | Patients | Grade 2 | Grade 3 | Grade 4 | Binary: lower / high |
|---|---:|---:|---:|---:|---:|
| train | 298 | 34 | 26 | 238 | 60 / 238 |
| validation | 99 | 11 | 9 | 79 | 20 / 79 |
| **test (frozen)** | **98** | **11** | **8** | **79** | **19 / 79** |

### 4.3 Independent leakage audit — what must be checked, beyond patient IDs

Patient-ID disjointness is necessary and not sufficient. Before any training
run, all of the following are asserted and written to a machine-readable audit
file (the same pattern as `classification_v1_leakage_audit.json`):

| Check | Why it is not redundant |
|---|---|
| Patient IDs across the three splits | The baseline guarantee |
| **Follow-up collapsing** | `UCSF-PDGM-0429_FU003d` and `UCSF-PDGM-0429` are the same person under two IDs — the single most likely way to leak here |
| **Volume hashes** (SHA-256 of the voxel array of every modality) | Catches an accidental duplicate delivery or a re-download landing twice |
| **Near-duplicate detection** (correlation of downsampled volumes across splits) | Catches the same patient under an ID pair the metadata does not link |
| **Derived crops / cached tensors** | The ROI cache is keyed by patient and split; a stale cache entry from a previous split is a silent leak |
| **Augmented samples** | Augmentation runs on-the-fly inside the training loop only. No augmented sample is ever written to a cache that evaluation reads |
| **Cached features** (baseline model) | Segmentation-derived features are computed per patient and stored with the patient's split label; the fit uses train rows only |
| **Segmentation-model exposure** | Recorded per patient (`seg_exposed: true/false`) from the `BraTS21 ID` join, and reported per split. Not a leak of grade labels, but a leak of mask quality |

### 4.4 The test set is closed

The 98 test patients are written once, committed, and not read again until the
model, the preprocessing, the aggregation rule and the calibration are all
frozen. Every decision before that point is made on train/validation only —
see [`grade_training_plan.md`](grade_training_plan.md) §6.

---

## 5. Phase 7 — dataset scale analysis, and what it permits

### 5.1 Counts

| | Grade 2 | Grade 3 | Grade 4 | Total |
|---|---:|---:|---:|---:|
| Patients | 56 | 43 | 396 | **495** |
| Share | 11.3 % | 8.7 % | 80.0 % | 100 % |
| Studies | 56 | 43 | 402 | 501 |
| Studies per patient | 1 | 1 | 1 (6 patients have 2) | — |
| Missing grade | 0 | 0 | 0 | **0** |
| Missing modality (T1/T1c/T2/FLAIR) | to verify on download — the protocol is standardised, so none is expected | | | |
| Duplicate cases | 6 follow-up studies, identified and collapsed | | | |
| Resolution distribution | uniform 1 mm isotropic; matrix size varies (patient-native FLAIR space) | | | |
| Tumour volume distribution | to be computed from the provided masks during preprocessing, and reported per class | | | |

Imbalance: **9.0 : 1** for binary (396 grade-4 vs 99 lower-grade);
**9.2 : 1** between the largest and smallest of the three grades.

### 5.2 What the dataset can and cannot support

| Task | Test-set support | Verdict |
|---|---|---|
| **Binary — grade 4 vs grade 2-3** | 79 vs 19 patients | **Supportable.** Reportable with honest CIs; the lower-grade CI will be wide and will be printed |
| **3-class — grade 2 / 3 / 4** | 11 / 8 / 79 patients | **Not supportable as a released claim** |
| 4-class WHO | grade 1 does not exist in this cohort | **Impossible, and would be fabrication** |

95 % Wilson confidence intervals at the projected test supports — the reason for
the verdicts, not a rhetorical flourish:

| Quantity | Test n | Illustrative observation | 95 % CI | Width |
|---|---:|---:|---|---:|
| High-grade recall (sensitivity) | 79 | 71/79 = 0.90 | [0.81, 0.95] | 0.14 |
| Lower-grade recall (specificity) | 19 | 15/19 = 0.79 | [0.57, 0.91] | 0.35 |
| Grade-2 recall, 3-class | 11 | 8/11 = 0.73 | [0.43, 0.90] | 0.47 |
| **Grade-3 recall, 3-class** | **8** | **5/8 = 0.62** | **[0.31, 0.86]** | **0.56** |

A per-class recall whose 95 % interval spans more than half the unit interval carries no
information about whether the model works. Hence:

> **3-class WHO grading is not statistically supportable with this dataset as a
> released claim.** It may be run as an exploratory analysis using repeated
> stratified cross-validation **on the train+validation patients only**
> (43 grade-3 patients evaluated out-of-fold instead of 8), reported with CIs
> and explicitly labelled exploratory. The frozen test set is not used for it,
> and no 3-class output is ever surfaced to a user.

### 5.3 Class imbalance handling

Decided on validation data, not assumed: class-weighted loss and/or balanced
sampling are *candidates* compared on validation balanced accuracy. Since the
primary metric is already balance-aware and the operating threshold will be
tuned on validation, it is entirely possible that neither is needed. No
technique is added because it is conventional.

---

## 6. Phase 13 — required metrics

### 6.1 Primary task (binary), patient level

Accuracy · **Balanced accuracy (primary)** · Sensitivity (grade-4 recall) ·
Specificity (grade-2-3 recall) · Precision · Recall · F1 · **ROC-AUC** ·
**PR-AUC** (with the positive-class prevalence printed next to it) ·
Confusion matrix.

**95 % confidence intervals** on every proportion (Wilson) and on AUC
(2000-sample patient-level bootstrap, percentile interval). Accuracy is never
reported alone — at 80 % prevalence, "always grade 4" scores 0.80 accuracy,
0.50 balanced accuracy, and is the number every headline must be compared
against.

### 6.2 Exploratory 3-class (cross-validated, never on test)

Accuracy · Balanced accuracy · Macro F1 · Weighted F1 · per-grade
precision/recall/F1 · one-vs-rest ROC-AUC · confusion matrix, each with CIs
across folds, each labelled exploratory.

### 6.3 Reported twice, because deployment differs from training

| Measurement | Mask source | What it answers |
|---|---|---|
| **A — reference** | Dataset's expert-corrected segmentation | How well the model grades, given a correct ROI |
| **B — deployment-faithful** | This repository's production 3D U-Net, run on the same cases | What a user would actually get |
| **B split by exposure** | As B, separated into the 260 U-Net-exposed and 235 unexposed patients | Whether B is flattered by the U-Net having trained on those cases |

Publishing A alone would describe a pipeline the product does not ship — the
same mistake the v1 evaluation avoided by measuring both aggregation rules.

### 6.4 Also reported

Prevalence · number of patients contributing no usable slice · latency and peak
memory on the target device · ECE and reliability diagram (§7) · internal vs
external gap (§8).

---

## 7. Phase 15 — calibration plan

* **ECE** (15 equal-width bins) on the patient-level positive-class probability,
  on validation and on test, plus a **reliability diagram** and the confidence
  distribution.
* The released tumour-type classifier has **ECE 0.1111**. That is the number to
  beat and the reason calibration is a gate here, not an afterthought:
  **target ECE ≤ 0.05** on validation before the test set is opened.
* If validation ECE exceeds the target, fit **temperature scaling on the
  validation split only**, freeze the temperature into the checkpoint, and
  re-measure. The test set is never used to fit or select a calibration.
* Both the raw and the calibrated ECE are published, so the effect of the
  calibration step is visible rather than assumed.

---

## 8. Phase 14 — patient-level aggregation

If the selected model scores 2-D slices (Option B in
[`grade_training_plan.md`](grade_training_plan.md)), the rule is:

```text
slice probabilities  →  aggregation rule  →  one patient probability  →  label
```

Candidate rules, all compared **on validation only**:

| Rule | Note |
|---|---|
| Mean probability over the top-k tumour slices by cross-sectional area (k ∈ {1, 3, 5, 7}) | The rule the released classifier ships (k=5) |
| Mean probability over all slices above the tumour-area floor | Dilutes with marginal slices |
| Max probability | Sensitive to a single confident false positive |
| Majority vote over slice labels | Discards confidence; no usable probability for calibration or AUC |

The winner on validation balanced accuracy is **frozen into the config before
the test set is opened**, and it is the same rule in training evaluation, in the
released metrics, and in any future service code. A different aggregation in
production than in the published metrics is a silent lie about the model, and
this repository already treats it that way (v1 publishes both rules side by
side).

If the feature-based baseline (Option D) wins, aggregation is not applicable:
its features are already patient level, which is a point in its favour.

---

## 9. Limitations that are known before a single epoch is run

1. **Cohort restriction.** Adult, preoperative, diffuse glioma, one institution,
   one 3 T scanner. Nothing about a meningioma, a pituitary tumour, a
   paediatric tumour, a metastasis, or a postoperative scan is learnable here,
   and a prediction on such a case is meaningless.
2. **The system cannot verify the tumour is a glioma.** The released classifier
   predicts glioma / meningioma / pituitary on an unrelated 2-D dataset. Chaining
   it to gate a grade prediction would compound two error rates and has not been
   evaluated. Any future integration must state which gate it uses.
3. **19 lower-grade test patients.** The 95 % specificity interval will be
   roughly 0.35 wide, and it will always be printed with the estimate.
4. **Grade-3 is the hardest and rarest class** and is excluded from the released
   task for that reason. A binary model that says "lower-grade" says nothing
   about whether it is 2 or 3.
5. **Label edition drift.** Any external set graded under WHO 2016/2007 is not
   measuring the same target; the gap will contain both domain shift and
   re-grading, and cannot be attributed to either without the molecular data.
6. **Segmentation dependence.** The model's input depends on a mask. Mask quality
   varies with the source, and the exposure confound (§3.3) is structural.
7. **Not a diagnostic device.** Output is `AI model prediction: WHO CNS 2021
   Grade N / Confidence XX% / For research and decision-support purposes;
   requires review by a qualified medical professional.` Never "the patient has
   grade 4 cancer", never a stage, never a treatment implication.

---

## 10. Reproducing the numbers in this document

Everything counted here comes from `UCSF-PDGM-metadata_v5.csv` as published by
TCIA, and from the run artefacts of the deployed segmentation checkpoint:

```bash
python training/grade/audit_grade_labels.py \
    --metadata /path/to/UCSF-PDGM-metadata_v5.csv \
    --seg-train-cases /path/to/train_cases.csv \
    --seg-val-cases   /path/to/val_cases.csv \
    --out docs/grade_dataset_label_audit.json
```

The script downloads nothing, imports no model, and writes one JSON file. It is
the independent verification step that the training plan is gated on.
