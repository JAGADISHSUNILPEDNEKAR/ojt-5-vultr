# Model Card — Tumour Grade Classifier (PRE-TRAINING)

> **STATUS: NO MODEL EXISTS.**
> No grade model has been trained, no checkpoint exists in this repository, and
> the production API predicts no grade. This card is a **pre-registration**: it
> fixes the task, the label semantics, the intended use and the reporting
> obligations *before* any number exists, so that the metrics cannot later be
> chosen to suit a story. Every performance field below reads
> **"not measured — no model trained"** and must be filled by
> `training/grade/release_evaluation.py`, never by hand.

> **The task is WHO grade prediction (WHO CNS 2021 grade 4 vs grade 2–3).**
> It is **not** HGG/LGG classification, **not** cancer staging, **not** a
> benign/malignant call, and **not** a diagnosis.
>
> That third exclusion is about the *task*, and it still holds: no model here
> is trained to predict malignancy, and none could be — neither dataset
> carries the label. The result page does show a benign/malignant line, which
> is the WHO CNS 2021 definition applied to the predicted grade group rather
> than a prediction, carrying no probability of its own. See
> [`grade_benign_malignant.md`](grade_benign_malignant.md).

---

## 1. Model

| | |
|---|---|
| Model name | Tumour Grade Classifier (binary) |
| Model version | *none — not trained* |
| Checkpoint file | *none* |
| Checkpoint SHA-256 | *none* |
| Compatibility fingerprint | *none — defined by `training/grade/config.py`, which does not exist yet* |
| Task | Single-label binary classification of **WHO CNS 2021 grade** from a preoperative diffuse-glioma MRI case |
| Classes | `grade_4` (high-grade) · `grade_2_3` (lower-grade) |
| Planned architecture | Decided by the escalation rule in [`grade_training_plan.md`](grade_training_plan.md) §6 — candidates are a segmentation-derived-feature classical model (baseline, and a genuine candidate to win) and a 2-D ROI ResNet-18 |
| Relationship to the released tumour-type classifier | **None.** Separate dataset, separate label space, separate checkpoint, separate config, no shared code path. [`classification_v1.md`](classification_v1.md) is unaffected |
| Relationship to the segmentation U-Net | Consumer only. The U-Net is never retrained or modified |
| Owner | This repository. Research / coursework project |

---

## 2. Dataset

| | |
|---|---|
| Dataset | **UCSF-PDGM** — University of California San Francisco Preoperative Diffuse Glioma MRI |
| Source | TCIA, [10.7937/tcia.bdgf-8v37](https://doi.org/10.7937/tcia.bdgf-8v37), Version 5 (2025-05-30) |
| Publication | Calabrese E. et al., *Radiology: Artificial Intelligence* 2022;4(6):e220058 |
| Licence | **CC BY 4.0** + TCIA Data Usage Policy. Attribution required; redistribution and modification permitted |
| Patient count | **495 patients / 501 studies** (6 follow-up studies collapsed onto their base patient) |
| Cohort | Adults, histopathologically confirmed WHO grade 2–4 **diffuse glioma**, imaged preoperatively 2015–2021 at one institution on one 3 T GE scanner |
| Download status | **Not downloaded.** Metadata verified; imaging acquisition plan in [`grade_training_plan.md`](grade_training_plan.md) §2 |
| External validation set | BraTS-TCGA-GBM ([10.7937/K9/TCIA.2017.KLXWJJ1Q](https://doi.org/10.7937/K9/TCIA.2017.KLXWJJ1Q), 102 subjects) + BraTS-TCGA-LGG ([10.7937/K9/TCIA.2017.GJQ7R0EF](https://doi.org/10.7937/K9/TCIA.2017.GJQ7R0EF), 65 subjects), CC BY 3.0 — **not downloaded** |

---

## 3. Grade definition — the part that must not be blurred

The label is the dataset column `WHO CNS Grade`, defined by the collection's own
glossary as:

> *"Grade per the 2021 World Health Organization Classification of Tumors of the
> Central Nervous System (WHO CNS 2021)"* — values `2, 3, 4`

| | |
|---|---|
| Grading edition | **WHO CNS 2021** — always printed with the grade |
| Values present | 2, 3, 4. **Grade 1 and grade 5 do not exist in this task** and are never emitted |
| Released target | `grade_4` vs `grade_2_3` |
| 3-class (2 / 3 / 4) | **Not released.** 43 grade-3 patients ⇒ ~8 in the frozen test split; a per-class recall CI ~0.53 wide carries no information. Exploratory cross-validated analysis only ([`grade_task_definition.md`](grade_task_definition.md) §5) |
| Grade 4 ≠ glioblastoma | 28 of 402 grade-4 studies are *Astrocytoma, IDH-mutant*. The output is a grade, never a GBM diagnosis |
| Grade ≠ IDH status | Grade 4 includes 28 IDH-mutant cases; grade 2 includes 10 IDH-wildtype cases |
| HGG/LGG mapping | **Never performed.** A BraTS-trained model would have to be called high-grade vs low-grade classification; this one is not that model |

### Patient counts per class (verified from the official metadata, not quoted)

| | Grade 2 | Grade 3 | Grade 4 | Total |
|---|---:|---:|---:|---:|
| Patients | 56 | 43 | 396 | 495 |
| Binary target | \|— lower-grade: **99** —\| | | high-grade: **396** | 495 |

---

## 4. Input modalities

| | |
|---|---|
| Used | **T1, T1c (post-contrast), T2, T2/FLAIR** — the four sequences this application already requires |
| Not used | SWI, DWI, ASL, HARDI and derived diffusion maps. They exist in UCSF-PDGM but cannot be supplied at deployment, and a model that needs them could never be served |
| Required auxiliary input | A tumour segmentation. Training uses the dataset's expert-corrected mask; deployment would use the production 3D U-Net's mask, and both are measured ([`grade_training_plan.md`](grade_training_plan.md) §7.1) |

---

## 5. Preprocessing

| | |
|---|---|
| Source geometry | 1 mm isotropic, skull-stripped, each patient's own T2/FLAIR space (variable matrix size) |
| Deployment geometry | 1 mm isotropic, skull-stripped, BraTS-style 240×240×155 |
| Bridging device | **Tumour ROI crop.** The model never sees a whole volume, so the grid difference is cropped away rather than learned |
| Normalisation | Percentile clip (0.5 / 99.5) then min–max to [0, 1], computed on the crop, per modality — assumes neither dataset's intensity range |
| ROI context factor | To be selected on validation data for *this* task. The released classifier's 2.8 is not inherited |
| Preprocessing version | *not yet defined* |

---

## 6. Training configuration

**Not trained.** The planned configuration, the escalation rule that selects the
architecture, and the justification for each choice are in
[`grade_training_plan.md`](grade_training_plan.md) §§4–7. Nothing there is
settled by convention: every element is either a measured validation decision or
is omitted.

---

## 7. Patient split

| | |
|---|---|
| Unit | **Patient**, after collapsing the 6 follow-up studies. Never slices, never studies |
| Fractions / seed | 60 / 20 / 20, seed `20240517`, reusing `training/classification/splitting.py` unchanged |
| Stratification | On the 3-class grade (2/3/4), with the binary target derived — stratifying on the binary label lets the grade-2 : grade-3 ratio drift between splits |
| Projected sizes | train 298 (34 / 26 / 238) · validation 99 (11 / 9 / 79) · **test 98 (11 / 8 / 79)** |
| Disjointness | `train ∩ val = train ∩ test = val ∩ test = ∅`, enforced by `verify_splits()`, which raises |
| Additional audits | Follow-up collapsing · volume hashes · near-duplicate detection · derived crops · augmented samples · cached features · segmentation-model exposure ([`grade_task_definition.md`](grade_task_definition.md) §4.3) |
| Test-set status | **Frozen and unopened.** It does not exist yet, and when it does it is read exactly once |

---

## 8. Metrics

**Not measured — no model trained.** To be filled by
`training/grade/release_evaluation.py`.

| Metric (patient level, frozen test) | Value |
|---|---|
| Prevalence (grade 4) | *pending* |
| Majority-class baseline (balanced accuracy) | 0.500 by construction |
| Accuracy | *pending* |
| **Balanced accuracy (primary)** | *pending* |
| Sensitivity (grade-4 recall) | *pending* |
| Specificity (lower-grade recall) | *pending* |
| Precision · Recall · F1 | *pending* |
| ROC-AUC | *pending* |
| PR-AUC | *pending* |
| Confusion matrix | *pending* |
| 95 % CIs (Wilson for proportions, bootstrap for AUC) | *pending* |
| Measurement A — dataset masks | *pending* |
| Measurement B — production U-Net masks | *pending* |
| Measurement B, U-Net-exposed vs unexposed patients | *pending* |

Accuracy will never be quoted alone: at 80 % prevalence a constant "grade 4"
predictor scores 0.80 accuracy and 0.50 balanced accuracy.

---

## 9. Patient-level aggregation

If the selected model scores slices, the aggregation rule (mean probability over
top-k tumour slices, all-slice mean, max, or majority vote) is chosen on
**validation data** and frozen into the config before the test set is opened;
the published metrics and any future service code then use that same rule. A
feature-based model needs no aggregation — its inputs are patient level by
construction.

Selected rule: *pending*.

---

## 10. Confidence calibration

| | |
|---|---|
| ECE (15 bins), validation | *pending* |
| ECE (15 bins), frozen test | *pending* |
| Reliability diagram | *pending* |
| Temperature scaling | Applied only if validation ECE > 0.05; fit **on validation only**; both raw and calibrated ECE published |
| Reference | The released tumour-type classifier has **ECE 0.1111**. That is the number this model is expected to improve on, and the reason calibration is a gate rather than a footnote |

---

## 10a. Observed behaviour on BraTS input (2026-10-02)

Ten BraTS studies (7 × BraTS 2021, 3 × BraTS-SSA) were graded locally, with
both the production U-Net mask and, where shipped, the dataset's expert mask.

| Cohort | p(grade 4) |
|---|---|
| BraTS 2021 (7) | 0.795 – 0.999 |
| **BraTS-SSA (3)** | **0.518, 0.594, 0.782** |

Three findings:

1. **The mask is not a driver.** U-Net mask vs expert mask moves p(4) by at
   most 0.05 (max |Δ| 0.0486). The model agrees with itself whichever mask it
   is handed, so segmentation quality does not explain the near-threshold
   values.
2. **BraTS-SSA is where it degrades.** All three Africa studies fall below the
   BraTS 2021 range, two of them essentially on the threshold. The tumour-type
   classifier fails on the same three studies, so treat BraTS-Africa as a
   distinct domain, not as "BraTS input".
3. **The ensemble splits on the near-threshold cases.** `BraTS-SSA-00040`
   (mean 0.5176) comes from seeds 0.4106 / 0.7762 / 0.3660 — **two of three
   models predict grade 2-3**. `BraTS-SSA-00018` (mean 0.5944) comes from
   0.2292 / 0.8662 / 0.6879.

All ten rendered as "WHO CNS Grade 4" because the threshold is 0.5. The model
output is unchanged; the result panel now reports a split ensemble as
unresolved and shows the calibration bin and operating point beside every
grade (`app/inference/grade/reliability.py`).

The bin is reported with **how many evaluation patients populate it**, because
the count is what makes the rate readable: 0.9–1.0 holds 49 patients, 0.7–0.8
holds six, and 0.5–0.6 — where `BraTS-SSA-00040` and `BraTS-SSA-00018` both
land — holds none. A band of fewer than ten patients is marked thin and
reported as a count rather than as an accuracy; an empty band is stated as "no
evaluation patients in this probability band" and never as a percentage, and it
is raised above the grade rather than left in a panel below it. A probability
near the threshold with no evaluation support behind it is not a borderline
case; it is a case this model was not evaluated on.

This is ten studies with no grade ground truth — an observation of the
model's behaviour, not an evaluation of its accuracy. It does not substitute
for §11.

---

## 11. External validation

| | |
|---|---|
| Planned set | BraTS-TCGA-GBM + BraTS-TCGA-LGG (167 subjects, CC BY 3.0, multi-institution) |
| Label source | GDC clinical data joined on the TCGA barcode — **WHO 2007 histological grade**, not WHO CNS 2021 |
| Protocol | Used once, after the internal test evaluation. **Never merged into training** |
| Internal test performance | *pending* |
| External performance | *pending* |
| Difference | *pending* |
| Known confounds | Label-edition mismatch (part of any drop is re-grading, not domain shift) · these cases sit inside BraTS 2021, which the production U-Net trained on, so U-Net-mask measurements are flattered |
| If unobtainable | The card will state plainly that no external validation was performed and that generalisation is unmeasured. No substitute will be invented |

---

## 12. Limitations

1. **No model exists.** Everything above is a plan; nothing is evidence of
   performance.
2. **Cohort restriction.** Adult, preoperative, diffuse glioma, one institution,
   one 3 T GE scanner. Nothing is learnable here about meningioma, pituitary
   tumours, metastases, paediatric tumours, or postoperative scans — and two of
   those are classes the released tumour-type classifier does predict.
3. **The system cannot establish that a tumour is a diffuse glioma**, which is
   the precondition for the label to mean anything. Any future integration must
   state what gates the prediction.
4. **19 lower-grade patients in the frozen test split** ⇒ a 95 % specificity
   interval roughly 0.35 wide (e.g. 15/19 = 0.79, CI [0.57, 0.91]). The interval
   will always be printed with the point estimate.
5. **Grade 3 is excluded from the released task.** A "lower-grade" prediction
   says nothing about whether the tumour is grade 2 or grade 3.
6. **Severe class imbalance** (9:1). Accuracy is not interpretable; balanced
   accuracy is primary.
7. **Segmentation dependence.** Performance depends on mask quality, and
   segmentation-model exposure is perfectly confounded with the positive class
   (260 exposed patients, all grade 4) — hence the two-measurement protocol.
8. **Label-edition drift** against any external set graded under WHO 2016/2007.
9. **Single-rater ground truth per patient** — the grade is the clinical
   integrated diagnosis; no inter-observer variability is available to estimate a
   ceiling.
10. **Grade 1 and grade 5 are not predictable** and are not part of any WHO
    grading of this cohort.

---

## 13. Intended use

* Research and engineering evaluation of MRI-based glioma grading within this
  project.
* Decision-support **experimentation only**, alongside a human expert, under the
  wording fixed in [`grade_training_plan.md`](grade_training_plan.md) §12:

```text
AI model prediction:  WHO CNS 2021 Grade 4
Confidence:           XX %
Research / decision-support only. Not a diagnosis.
Requires review by a qualified medical professional.
```

## 14. Non-intended use

* **Any clinical or diagnostic use.** This is not a medical device, is not
  regulator-cleared, and is not clinically validated.
* Treatment planning, triage, prognosis, or any decision affecting a patient.
* Any statement of the form *"the patient has grade 4 cancer"*, any cancer
  **stage**, any benign/malignant claim, or any grade shown without its
  confidence and its disclaimer.
* Application to non-glioma tumours, postoperative scans, paediatric patients,
  or cases missing any of the four required modalities.
* Reporting a grade produced by a placeholder, a fixture, or an untrained model.
  Until a checkpoint exists and is evaluated, the API returns
  `who_grade: not_implemented` — and a placeholder that renders like a
  prediction is a release blocker.

---

## 15. Provenance of every number in this card

All counts come from `UCSF-PDGM-metadata_v5.csv` as published by TCIA, joined
against the run artefacts of the deployed segmentation checkpoint, and are
reproduced by:

```bash
python training/grade/audit_grade_labels.py --metadata <path to CSV> --out docs/grade_dataset_label_audit.json
```

No performance number appears in this card, because none has been measured.
