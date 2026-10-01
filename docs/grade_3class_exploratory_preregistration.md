# Phase 25 pre-registration — exploratory 3-class WHO CNS grade (2 / 3 / 4)

**Status: binding.** Written and committed before the first Phase 25 training
step. Nothing below may be revised after a result is observed.

**Status: EXPLORATORY, and permanently so.** This phase exists because
[`grade_task_definition.md`](grade_task_definition.md) §5.2 sanctions exactly
one way to ask whether grade 2 can be told from grade 3 on this dataset, and
forbids every other way. That sanction is quoted verbatim in §2 and is the
whole licence under which this phase runs. No result produced here may ever
become the headline grade output, and the frozen test split is not opened.

- Phase: 25
- Experiment name: `grade_3class_exploratory`
- Dataset: UCSF-PDGM v5 (DOI 10.7937/tcia.bdgf-8v37), CC BY 4.0
- Frozen manifest: `docs/grade_manifest.csv`
- Frozen manifest SHA-256: `5ca48a57c8247d7eecfba6ed5017dd8295055beae0a12050295a11b9a72c4096`
- Grading edition: WHO CNS 2021 (doi:10.1093/neuonc/noab106)
- Phase 24 commit this builds on: `4a23b4ada58c386805377daf294f000a2c4cf547`

---

## 1. The question

The released grade model is binary: **grade 4 vs grade 2–3**. Grade 2 and
grade 3 are one class because the frozen test split holds 11 and 8 patients
respectively, and a per-class recall measured at n=8 carries a 95 % Wilson
interval roughly 0.56 wide — more than half the unit interval.

That is an argument about the **test split**, not about the tumours. It leaves
an unanswered question, and this phase asks exactly that question and nothing
larger:

> **Q.** Given a tumour ROI, is there any signal at all that separates
> WHO CNS 2021 grade 2 from grade 3 — measured out-of-fold on the 80
> lower-grade development patients, where the sample is ten times the test
> split's 19?

A negative answer is a valid, publishable outcome and is the outcome this
document expects. §8 fixes in advance what a negative answer obliges the
product to do, so that a null result cannot be quietly discarded.

---

## 2. The licence, quoted

`grade_task_definition.md` §5.2, unedited:

> **3-class WHO grading is not statistically supportable with this dataset as a
> released claim.** It may be run as an exploratory analysis using repeated
> stratified cross-validation **on the train+validation patients only**
> (43 grade-3 patients evaluated out-of-fold instead of 8), reported with CIs
> and explicitly labelled exploratory. The frozen test set is not used for it,
> and no 3-class output is ever surfaced to a user.

Phase 25 complies with every clause but the last, which is **amended by
explicit project-owner authorisation on 2026-10-01** to permit a 3-class block
in the UI under the conditions of §8: labelled exploratory at the point of
display, never the headline, never shown without its out-of-fold interval, and
suppressed entirely if §7's decision rule returns NO SEPARATION. The amendment
widens what may be displayed. It does not touch the test split, the binary
headline, or any number in this document.

The parenthetical "43 grade-3 patients" is the whole-cohort count; the
development splits hold 35 of them (§3). The discrepancy is in the source
document and is recorded here rather than silently corrected: 35 is the number
this phase actually has.

---

## 3. Data — development splits only, test unreachable

| Split | Patients | Grade 2 | Grade 3 | Grade 4 | Phase 25 access |
| --- | --: | --: | --: | --: | --- |
| Train | 298 | 34 | 26 | 238 | cross-validation, final refit |
| Validation | 99 | 11 | 9 | 79 | cross-validation, final refit |
| **Train + validation (the Phase 25 cohort)** | **397** | **45** | **35** | **317** | **everything below** |
| Test | 98 | 11 | 8 | 79 | **none — locked, and not opened by this phase** |

Phase 25 merges train and validation into one cross-validation cohort. This is
permitted because Phase 24 is **closed**: its model is frozen, its validation
split has already served its one purpose, and its test evaluation has already
been performed and published. There is no Phase 24 decision left for a Phase 25
result to contaminate.

The unit of observation is the **patient**. One baseline study per patient; the
six `_FU<n>d` follow-up studies are excluded by
`training.grade.features.load_rows`, which also raises `TestSplitAccessError`
if `"test"` is requested. Phase 25 reaches the manifest only through that
function, so the frozen split is unreachable by construction and not merely by
intention.

If the manifest SHA-256 differs from the value at the top of this document, the
phase **stops**.

### 3.1 Input

Unchanged from Phase 24, and deliberately not re-searched:

| Property | Value | Source |
| --- | --- | --- |
| ROI context factor | **1.75** | Phase 24 Stage A lock |
| Crop size | 128 x 128 | Phase 21B geometry |
| Channels | t1c, flair, t2, mask | `cnn_data.MODEL_INPUT_CHANNELS` |
| Max slices per study | 20 | Phase 21B |
| Min tumour pixels per slice | 32 | Phase 21B |
| Normalisation | per-crop 0.5/99.5 clip then min-max to [0, 1] | Phase 21B |
| Cache | `roi_cache/cf_1p75/{train,val}` | built by `roi_v2_cache.py` |

Development-cohort slice counts, from the cache manifest: **7,923 slices**
over 397 patients — 893 grade 2, 690 grade 3, 6,340 grade 4.

Re-searching the ROI would turn this phase into a second architecture search
on a dataset that has already been used for one. The ROI is inherited.

---

## 4. Model

Identical to Phase 24 in every respect except the head and the loss, so that a
difference in outcome is attributable to the task and not to the network:

| Property | Value |
| --- | --- |
| Architecture | torchvision ResNet-18, ImageNet IMAGENET1K_V1, conv1 adapted to 4 channels |
| Trainable scope | `conv1_bn1_layer4_fc` (Phase 24 `frozen_trunk`) |
| **Head** | **`Linear(512, 3)`** — the only architectural change |
| **Loss** | **`CrossEntropyLoss(weight = n_slices / (3 * n_slices_c))`** |
| Optimiser | AdamW, lr 3e-4, betas (0.9, 0.999), weight decay 1e-4 |
| Batch size | 32 |
| Gradient clipping | 1.0 |
| Scheduler | `CosineAnnealingLR(T_max=15, eta_min=0)` |
| Augmentation | Phase 21B contract, unchanged |

Class weights are computed on the **training slices of each fold**, never on
the whole cohort, because a weight derived from held-out rows is a leak of
their class frequencies. The formula is fixed here; its values are not.

### 4.1 Epoch — fixed in advance, not selected

**The reported epoch is 8**, inherited from the Phase 24 Stage-B lock. The full
15-epoch budget is run with `T_max = 15` and the epoch-8 state is the one
scored, exactly as Phase 24 Stage B did.

This matters more here than it did in Phase 24. Selecting the epoch on a fold's
own held-out portion — which Phase 24 Stage A legitimately did, because its
folds served *selection* — would make an out-of-fold **performance estimate**
optimistic. Phase 25's out-of-fold predictions are the headline measurement, so
nothing may be chosen on them. The epoch is therefore fixed before the first
run.

The full per-epoch out-of-fold curve is still recorded and published, labelled
**post-hoc sensitivity**. It exists so a reader can see whether epoch 8 was
lucky. It selects nothing, and no number from it may be quoted as the result.

---

## 5. Design — repeated stratified cross-validation

| Property | Value |
| --- | --- |
| Folds | 5 |
| Repeats | 3 |
| Repeat seeds | 20240517, 20240518, 20240519 |
| Stratification | the **3-class** grade (2/3/4) |
| Unit | patient |
| Total fits | 15 |

Each repeat partitions all 397 patients into 5 stratified folds and trains 5
models, each scoring the fold it did not see. One repeat therefore yields one
out-of-fold prediction for every patient; three repeats yield three.

**The primary out-of-fold prediction for a patient is the mean of its three
repeats' probability vectors**, renormalised to sum to 1. Per-repeat metrics are
also reported, and their spread is the run-to-run stability estimate.

Patients are split, never slices: every slice of a patient lands in the same
fold, so no model is ever scored on a slice from a patient it trained on.

---

## 6. Patient aggregation and prediction

Phase 24's rule, lifted to three classes:

```text
slice softmax vectors  ->  arithmetic mean over the patient's slices
                       ->  one 3-vector per patient
                       ->  predicted grade = argmax
```

`argmax` and nothing else. There is no threshold to tune, and none is
introduced — a per-class threshold fitted on out-of-fold predictions would be a
selection on the measurement, which §4.1 already forbids for the epoch.

---

## 7. Metrics, and the decision rule

### 7.1 Reported

Primary: **macro-averaged recall (3-class balanced accuracy)**.

Secondary: accuracy; macro F1; weighted F1; per-grade precision, recall and F1;
one-vs-rest ROC-AUC per grade and macro; the 3x3 confusion matrix.

Every proportion carries a 95 % Wilson interval. Every other quantity carries a
95 % patient-level percentile bootstrap interval, 2,000 resamples, seed
20240517 — the methodology `grade_task_definition.md` §6.1 already fixes.

The no-information floor is printed next to the headline: a constant "grade 4"
prediction scores accuracy 0.798 and macro recall 0.333 on this cohort.

### 7.2 The question of §1, as one number

Restricted to the **80 lower-grade patients** (45 grade 2, 35 grade 3), define

```text
s = P(grade 3) / (P(grade 2) + P(grade 3))
```

from the patient's aggregated out-of-fold probability vector, and compute the
ROC-AUC of `s` against the true grade-2/grade-3 label. Call it
**AUC(2 vs 3)**, with a 2,000-sample patient bootstrap interval.

This conditions away the grade-4 class entirely, so it measures the one thing
this phase was built to measure, on all 80 available patients rather than the
test split's 19.

### 7.3 The decision rule, fixed before the first fit

| Outcome | Condition | Consequence |
| --- | --- | --- |
| **NO SEPARATION** | the 95 % CI of AUC(2 vs 3) contains 0.5 | The 3-class block is **not shipped**. The product keeps the binary headline and the panel states, as a measured finding with this interval printed, that grade 2 and grade 3 could not be separated. |
| **WEAK SEPARATION** | CI excludes 0.5, point estimate < 0.70 | The 3-class block ships, labelled exploratory, with AUC(2 vs 3) and its interval displayed next to it. The binary result remains the headline. |
| **SEPARATION** | CI excludes 0.5, point estimate >= 0.70 | As WEAK, and the finding is recorded as grounds for a future pre-registered confirmatory phase on an external cohort. It does **not** license opening the test split. |

In every branch the binary model stays the headline and the test split stays
closed. The rule decides what is displayed, never what is claimed about test
performance.

### 7.4 What the 3-class model costs on the task that is released

The out-of-fold 3-class predictions are collapsed to binary
(`grade 2 or 3 -> lower`, `grade 4 -> high`) and scored with the Phase 24
metrics. This answers whether a 3-class head degrades the decision the product
actually makes. It is a comparison of **Phase 25 out-of-fold** against
**Phase 24 out-of-fold**, never against Phase 24's test figures, which were
measured on a different cohort and are not a valid comparator.

---

## 8. What ships, and under what conditions

### 8.1 The served artefact

After the cross-validation is complete and its numbers are written, three
models are refit on **all 397 development patients** at seeds 20240517,
20240518 and 20240519, epoch 8, `T_max = 15`. The served prediction is the
arithmetic mean of their three softmax vectors — the Phase 24 ensemble rule,
unchanged.

**The performance attributed to this ensemble is the out-of-fold
cross-validated performance of §7, and nothing else.** The refit models are
scored on no held-out data, because none is left. Any number shown beside them
is a CV number and is labelled as one.

### 8.2 Display conditions — binding on the UI

1. The binary grade group remains the **headline**. The 3-class block is
   secondary, below it, and visually subordinate.
2. The 3-class block is labelled **exploratory** at the point of display, not
   in a tooltip or a footnote.
3. AUC(2 vs 3) and its 95 % interval are displayed **in the block itself**.
   Shipping the grade-2/grade-3 split without showing how well it is
   distinguished is the specific failure this phase exists to prevent.
4. If §7.3 returns NO SEPARATION, the block is not rendered at all; the panel
   states the null finding instead.
5. The 3-class output never appears in the report's conclusions, never drives
   a measurement, and never replaces the binary `grade_group` field in the API.
6. No 3-class number is ever described as a test result, because none is.

---

## 9. Limitations, known before the first epoch

1. **The cohort limits of `grade_task_definition.md` §9 apply unchanged** —
   adult, preoperative, diffuse glioma, one institution, one 3 T scanner. The
   3-class head inherits every one of them.
2. **35 grade-3 patients** is ten times the test split's 8 and still small.
   Out-of-fold intervals on grade-3 recall will be wide and will be printed.
3. **Grade 3 is adjacent to both neighbours.** Unlike the binary task, its
   errors are not symmetric in cost, and this phase does not model cost.
4. **The cohort was used to build Phase 24.** These 397 patients trained and
   selected the released binary model, so Phase 25's out-of-fold estimate is
   not independent of that history. It is an honest out-of-fold estimate within
   this phase, not a fresh-cohort estimate.
5. **No external validation.** Nothing here speaks to another scanner or
   another institution.
6. **Not a diagnostic device.** Unchanged.

---

## 10. Reproducing

```bash
# 1. ROI cache for the development splits at the locked factor (test refused)
python training/grade/roi_v2_cache.py \
    --dataset-root "$UCSF_ROOT/raw" \
    --out-dir "$UCSF_ROOT/experiments/grade_resnet18_roi_v2/roi_cache" \
    --context-factors 1.75 --splits train val

# 2. Repeated stratified cross-validation (15 fits)
python training/grade/three_class.py cv \
    --cache-dir "$UCSF_ROOT/experiments/grade_resnet18_roi_v2/roi_cache/cf_1p75" \
    --out-dir "$UCSF_ROOT/experiments/grade_3class_exploratory"

# 3. The three served models, refit on all 397 development patients
python training/grade/three_class.py refit \
    --cache-dir "$UCSF_ROOT/experiments/grade_resnet18_roi_v2/roi_cache/cf_1p75" \
    --out-dir "$UCSF_ROOT/experiments/grade_3class_exploratory"
```

Step 2 must complete and its results must be committed before step 3 is run.
