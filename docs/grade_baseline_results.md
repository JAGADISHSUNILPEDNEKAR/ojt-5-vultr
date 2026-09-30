# WHO CNS 2021 grade — baseline results (majority, logistic, gradient boosting)

> **No test-set performance was calculated during this phase.** The 98 test
> patients were not loaded, not inspected, not measured and not predicted on.
> Every number below comes from the 298 training and 99 validation patients.

Phase 22 implements steps 0–2 of the escalation ladder fixed in
[`grade_training_plan.md`](grade_training_plan.md) §6. The CNN is step 3 and
belongs to a separate phase; nothing here builds or trains it.

The phase asks one question:

> Can simple, interpretable, patient-level features derived from the UCSF-PDGM
> expert segmentations provide measurable predictive signal for Grade 4 vs
> Grade 2/3?

**The short answer is yes, and the more useful answer is that most of the
signal is close to a restatement of the grading criterion itself.** Two binary
indicators — *does the segmentation contain an enhancing compartment*, *does it
contain a necrotic one* — score 0.987 validation balanced accuracy on their
own, matching the full 22-feature model. WHO CNS 2021 assigns grade 4 to an
adult-type diffuse glioma partly *because* it shows necrosis or microvascular
proliferation. §11 below is the part of this document that matters most.

Machine-readable companions:
[`grade_baseline_results.json`](grade_baseline_results.json) ·
[`grade_baseline_validation_metrics.json`](grade_baseline_validation_metrics.json) ·
[`grade_feature_definition.json`](grade_feature_definition.json) ·
[`grade_baseline_config.json`](grade_baseline_config.json)

---

## 1. Dataset

| | |
|---|---|
| Collection | UCSF-PDGM, TCIA DOI [10.7937/tcia.bdgf-8v37](https://doi.org/10.7937/tcia.bdgf-8v37), Version 5 |
| Licence | CC BY 4.0 |
| Grading edition | WHO CNS 2021 |
| Delivered | 501 studies / 495 patients, all with T1, T1c, T2, FLAIR and an expert-corrected segmentation |
| Imaging root | `/Volumes/Extreme SSD/UCSF-PDGM/raw` (not in Git) |
| Geometry | 240 × 240 × 155 at 1 mm isotropic, one common affine, skull-stripped, co-registered |
| Frozen manifest | [`grade_manifest.csv`](grade_manifest.csv), SHA-256 `5ca48a57c8247d7eecfba6ed5017dd8295055beae0a12050295a11b9a72c4096` |

The manifest was not modified by this phase. Its hash is verified before any
file is opened and is recorded inside every artefact produced here.

Acquisition and verification are documented in
[`grade_data_acquisition.md`](grade_data_acquisition.md); the geometry claims
above were **re-checked per study** by this phase's own code rather than
inherited.

### 1.1 Unit of observation

One row per **patient**, never per slice, never per study.

Six patients have two studies each — a baseline and a follow-up (`_FU<n>d`).
Only the baseline study is measured. The grade label is the diagnosis made at
presentation; a follow-up scan is the same patient days to months later and
after intervention, and putting both in one split is precisely the follow-up
leakage §17 asks to rule out. Every patient in this collection has exactly one
non-follow-up study, so the rule is total and mechanical.

Excluded on that rule, all recorded: `UCSF-PDGM-0396_FU175d`,
`UCSF-PDGM-0409_FU001d`, `UCSF-PDGM-0429_FU003d`, `UCSF-PDGM-0431_FU001d`,
`UCSF-PDGM-0433_FU007d`. (The sixth, `UCSF-PDGM-0391_FU016d`, belongs to a test
patient and was never reached.)

---

## 2. Frozen split

Patient-level 60/20/20, seed 20240517, stratified on the three-class WHO grade,
taken unchanged from the manifest.

| split | patients | grade 2 | grade 3 | grade 4 | grade 2/3 | exposed | used here |
|---|---:|---:|---:|---:|---:|---:|:--|
| train | 298 | 34 | 26 | 238 | 60 | 158 | **yes** |
| val | 99 | 11 | 9 | 79 | 20 | 54 | **yes** |
| test | 98 | 11 | 8 | 79 | 19 | 48 | **no — frozen** |

397 patients were measured. 397 feature rows were produced. No failures.

The test split is unreachable from this phase's code, not merely unused:
`features.load_rows` raises on being asked for it and drops its rows before any
NIfTI is opened; `baseline.load_table` refuses a feature table containing a
test row. Both guards are tested.

---

## 3. Binary task

```text
WHO CNS 2021 Grade 2  ->  0
WHO CNS 2021 Grade 3  ->  0
WHO CNS 2021 Grade 4  ->  1   (positive class)
```

The original three-class grade travels in every record as
`original_who_grade` and is never discarded. The mapping is implemented in
exactly one place, `training/grade/manifest.py::binary_grade`, and is asserted
in the tests.

Positive prevalence: 0.799 in train, 0.798 in validation.

---

## 4. Feature definitions

22 model features and 5 context columns. Each is defined, sourced, given
units, and given a clinical reading in
[`grade_feature_definition.json`](grade_feature_definition.json); the table
below is the summary.

### 4.1 Compartment semantics, taken from verification rather than convention

From [`grade_data_acquisition.md`](grade_data_acquisition.md) §5, where the
label set `{0, 1, 2, 4}` was **measured** across all 501 delivered volumes
(label 3 never appears) and then corroborated against TCIA's own description of
the BraTS 2021 segmentation of this collection:

| value | compartment |
|---|---|
| 1 | necrotic / non-enhancing tumour core (NCR/NET) |
| 2 | peritumoral oedema / FLAIR abnormality (ED) |
| 4 | enhancing tumour (ET) |

The extractor re-asserts this per study and refuses any volume carrying a label
outside that set.

### 4.2 Model features

| # | feature | group | units | reading |
|---:|---|---|---|---|
| 1 | `log_wt_volume_ml` | volume | log1p(mL) | overall tumour burden |
| 2 | `log_ncr_volume_ml` | volume | log1p(mL) | necrotic core size |
| 3 | `log_ed_volume_ml` | volume | log1p(mL) | FLAIR-abnormality size |
| 4 | `log_et_volume_ml` | volume | log1p(mL) | enhancing tumour size |
| 5 | `et_fraction_wt` | ratio | [0,1] | share of the lesion that enhances |
| 6 | `ncr_fraction_wt` | ratio | [0,1] | share that is necrotic |
| 7 | `et_fraction_tc` | ratio | [0,1] | enhancing-vs-necrotic balance in the core |
| 8 | `wt_fraction_brain` | ratio | [0,1] | burden relative to head size |
| 9 | `has_enhancing` | presence | indicator | any enhancing compartment at all |
| 10 | `has_necrosis` | presence | indicator | any necrotic compartment at all |
| 11–13 | `bbox_dim_lr_mm`, `bbox_dim_ap_mm`, `bbox_dim_si_mm` | shape | mm | extent per anatomical axis |
| 14 | `wt_sphericity` | shape | (0,1] | compact mass vs diffuse infiltration |
| 15 | `wt_bilateral_fraction` | spatial | [0,0.5] | midline crossing (butterfly pattern) |
| 16–18 | `centroid_lateral_offset_mm`, `centroid_ap_offset_mm`, `centroid_si_offset_mm` | spatial | mm | position relative to the brain centroid |
| 19 | `enhancement_ratio_wt` | intensity | – | post- vs pre-contrast brightness of the lesion |
| 20 | `enhancement_p95_wt` | intensity | – | the same at the 95th percentile (focal enhancement) |
| 21 | `flair_ed_ratio` | intensity | – | conspicuity of the FLAIR abnormality |
| 22 | `t1c_heterogeneity_wt` | intensity | – | internal T1c spread, (p90 − p10) / median |

**Deliberate omissions.** `ed_fraction_wt` is absent because the three
compartment fractions sum to exactly 1 and including all three would be
perfectly collinear. Volumes are log-transformed both for skew and because
`WT = NCR + ED + ET` exactly, which would otherwise make the four volume
columns linearly dependent.

### 4.3 Context columns — measured, written, not model inputs

Each carries the reason it is excluded, because "we measured it and left it
out" is a claim that has to be defensible.

| column | excluded because |
|---|---|
| `brain_volume_ml` | a patient covariate, not a tumour property; including it would let the model learn an age/atrophy proxy |
| `t2_wt_ratio` | near-duplicate of `flair_ed_ratio`; FLAIR defines the label-2 compartment, and 60 training negatives cannot spare the degree of freedom |
| `wt_surface_area_mm2` | determined by `wt_sphericity` and `log_wt_volume_ml` together |
| `tc_volume_ml` | the exact sum of the label-1 and label-4 volumes |
| `nab_voxels` | a measurement-quality diagnostic |

---

## 5. Preprocessing

Features are measured on the **resolved raw NIfTI tree**, not on the 2-D ROI
cache from Phase 21B. The cache is right for a CNN and wrong here: its mask
channel is `segmentation > 0`, which discards compartment identity, and its
intensities are per-crop min-max normalised, which destroys comparability with
the same subject's normal brain. Nothing in this phase reads or invalidates
that cache.

```text
NIfTI (T1, T1c, T2, FLAIR, tumour segmentation)
  -> reorient to canonical RAS                       (nibabel)
  -> verify: RAS axcodes, 1 mm isotropic, one shared affine, one shared
             skull-strip mask, label set within {0,1,2,4}     [per study]
  -> compartment masks: NCR = 1, ED = 2, ET = 4; WT = union
  -> brain mask = (T1 > 0)
  -> normal-appearing brain = brain AND NOT dilate(WT, 5 mm)
  -> per contrast: reference = median intensity over normal-appearing brain
  -> geometry features from the masks; intensity features as ratios against
     that subject's own reference
```

**Why the normalisation is within-subject.** MR intensity has no absolute
units. Every intensity feature here is a ratio against the same patient's
normal-appearing brain, so each feature is computable from one patient alone.
That is what makes the extraction step structurally incapable of leaking
between splits: there is no population statistic to leak. The 5 mm margin
exists because the segmentation boundary is not the biological boundary —
infiltrative and partial-volume voxels just outside the mask would contaminate
the reference.

**Determinism.** No RNG is used anywhere in extraction. The full 397-patient
run was repeated end to end from a cold start; both feature tables matched
**byte for byte** (`train` SHA-256 `d872db20…`, `val` `91a97579…`).

### 5.1 What is fitted on what

| object | fitted on |
|---|---|
| feature values | one patient each — no population statistic |
| standardiser (mean, scale) | **train only**, 298 patients |
| class weights | **train only** |
| model coefficients / trees | **train only** |
| regularisation `C`, boosting depth | validation balanced accuracy |
| decision threshold | validation balanced accuracy |
| anything at all | **never test** |

The standardiser sits inside the scikit-learn pipeline, so it can only ever see
what is passed to `.fit()`. A test asserts its fitted mean equals the training
mean and does not move when validation data is scored.

---

## 6. Baseline 0 — majority class

Predict the training-majority class (grade 4) for every patient. Deterministic,
no parameters, no inputs. Its constant probability output is the training
positive prevalence, 0.799, which carries no per-patient information.

| metric | value | 95 % CI |
|---|---:|---|
| accuracy | 0.798 | 0.709 – 0.865 |
| **balanced accuracy** | **0.500** | 0.500 – 0.500 |
| sensitivity | 1.000 | 0.954 – 1.000 |
| specificity | 0.000 | 0.000 – 0.161 |
| precision | 0.798 | 0.709 – 0.865 |
| NPV | undefined | no patient is predicted negative |
| F1 | 0.888 | 0.835 – 0.935 |
| ROC-AUC | 0.500 | 0.500 – 0.500 |
| PR-AUC | 0.798 | 0.717 – 0.879 |

Confusion matrix: TN 0, FP 20, FN 0, TP 79.

**This is not a model capable of grading tumours.** It is the floor every other
number is measured against, and it is the whole argument for balanced accuracy
as the primary metric: the same rule that scores 0.798 accuracy and 0.888 F1
scores 0.500 balanced accuracy.

---

## 7. Baseline 1 — logistic regression

L2-penalised, lbfgs, `max_iter=10000`, seed 20240517, standardiser fitted on
train only. The entire search space was `C ∈ {0.01, 0.1, 1.0, 10.0}` ×
`class_weight ∈ {None, balanced}` — 8 fits.

**Selected:** `C = 0.01`, `class_weight = "balanced"`, threshold 0.50.

| | |
|---|---|
| Selection metric | validation balanced accuracy at the validation-selected threshold |
| Grid spread | 0.925 – 0.987 (range **0.062**) — the most the choice could have bought |
| Train-internal 5-fold CV would pick | `C = 1.0, balanced` (0.919 ± 0.056); **does not agree** |
| Class weighting effect | **0.000** balanced accuracy — weighting changed the best achievable number not at all |
| Threshold | 0.50, selected on validation from a 0.05–0.95 grid at step 0.01; ties resolved towards 0.5 |

Class weights, from the training labels only, `w_c = n / (2 · n_c)`:
`w(grade 2/3) = 298/(2·60) = 2.483`, `w(grade 4) = 298/(2·238) = 0.626`.

Saved: `logistic_model.joblib`, `scaler.joblib` — each carrying the feature
order, the threshold, the seed, the manifest hash and `test_split_seen: false`.

---

## 8. Baseline 2 — gradient boosting

`GradientBoostingClassifier`, conservative and mostly fixed:
`n_estimators=200`, `learning_rate=0.05`, `subsample=0.8`,
`min_samples_leaf=10`, seed 20240517. Searched only
`max_depth ∈ {1, 2}` × `class_weight ∈ {None, balanced}` — 4 fits. No
standardiser, because trees are scale-invariant and adding one would imply a
train-fitted statistic this model does not need.

**Selected:** `max_depth = 1`, balanced sample weights, threshold 0.87.

| | |
|---|---|
| Grid spread | 0.900 – 0.949 (range 0.049) |
| Train-internal 5-fold CV would pick | `max_depth = 2, balanced` (0.938 ± 0.017); **does not agree** |
| Class weighting effect | +0.018 balanced accuracy |

**The 0.87 threshold is a warning sign, and is reported as one.** The boosted
model's probabilities are bunched near the top of the range; at the default
0.5 it scores 0.894 balanced accuracy, and the selected threshold buys 0.055 by
sitting just above a cluster of validation patients at p ≈ 0.76–0.86. That is
a choice made by a handful of patients on a 99-patient set, and it is the least
trustworthy number in this document.

Saved: `gbm_model.joblib`, with the same contract block.

---

## 9. Validation metrics

All at the selected threshold, on the 99 validation patients (79 grade 4, 20
grade 2/3). Confidence intervals in §10.

| model | thr | acc | **bal acc** | sens | spec | prec | NPV | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority | – | 0.798 | **0.500** | 1.000 | 0.000 | 0.798 | n/a | 0.888 | 0.500 | 0.798 |
| Logistic regression | 0.50 | 0.980 | **0.987** | 0.975 | 1.000 | 1.000 | 0.909 | 0.987 | 0.999 | 1.000 |
| Gradient boosting | 0.87 | 0.919 | **0.949** | 0.899 | 1.000 | 1.000 | 0.714 | 0.947 | 0.991 | 0.998 |

Confusion matrices:

| model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Majority | 0 | 20 | 0 | 79 |
| Logistic regression | 20 | 0 | 2 | 77 |
| Gradient boosting | 20 | 0 | 8 | 71 |

At the default 0.5 threshold instead: logistic regression is unchanged
(its selected threshold *is* 0.5); gradient boosting moves to balanced accuracy
0.894, sensitivity 0.987, specificity 0.800.

The logistic model's two errors are both grade-4 patients scored just under the
line — `UCSF-PDGM-P0088` at p = 0.479 and `UCSF-PDGM-P0108` at p = 0.477. There
are no false positives.

### 9.1 Model comparison (§15)

| model | balanced accuracy | sensitivity | specificity | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Majority | 0.500 [0.500–0.500] | 1.000 [0.954–1.000] | 0.000 [0.000–0.161] | 0.888 [0.835–0.935] | 0.500 [0.500–0.500] | 0.798 [0.717–0.879] |
| Logistic regression | 0.987 [0.968–1.000] | 0.975 [0.912–0.993] | 1.000 [0.839–1.000] | 0.987 [0.966–1.000] | 0.999 [0.994–1.000] | 1.000 [0.998–1.000] |
| Gradient boosting | 0.949 [0.914–0.981] | 0.899 [0.813–0.948] | 1.000 [0.839–1.000] | 0.947 [0.905–0.980] | 0.991 [0.973–1.000] | 0.998 [0.993–1.000] |

**Read as differences, not as a ranking.** Both models clear the majority floor
by a very wide margin, and that is the finding. Between the two:

* Their balanced-accuracy intervals overlap substantially (0.968–1.000 against
  0.914–0.981).
* Their specificity intervals are *identical* — both models classify all 20
  validation negatives correctly, and 20 patients cannot distinguish them.
* The ordering **reverses** under train-internal cross-validation, where
  gradient boosting scores 0.938 ± 0.017 and logistic regression 0.919 ± 0.056.

So "logistic regression is better" is not supported. What is supported is that
the two perform comparably, and that the pre-committed escalation rule (§13)
therefore keeps the simpler one.

---

## 10. Confidence intervals

Methods were fixed in [`grade_task_definition.md`](grade_task_definition.md)
§6.1 before any grade model existed, and are applied unchanged.

| kind | method | why |
|---|---|---|
| Proportions — accuracy, sensitivity, specificity, precision, NPV | **Wilson score, 95 %** | exact enough, needs no resampling, and stays inside [0,1] at 0/n and n/n. With 20 validation negatives a Wald interval on specificity would be actively misleading |
| Balanced accuracy, F1, ROC-AUC, PR-AUC | **percentile bootstrap, 2000 samples, seed 20240517** | not proportions of a single denominator |

**The resampling unit is the patient**, never the slice. These baselines are
patient-level by construction; a slice-level bootstrap would invent independent
observations that do not exist and shrink every interval by roughly the square
root of the slices per patient.

Bootstrap replicates that draw a single class cannot yield an AUC. Those are
skipped **and counted**, and the count is reported next to each interval, since
silently dropping them narrows an interval without saying so. For the
validation set at n = 99 with 20 negatives, no degenerate replicates occurred.

Per-metric point estimates, bounds, method, sample count and seed are recorded
for every model in
[`grade_baseline_validation_metrics.json`](grade_baseline_validation_metrics.json).

### 10.1 Two intervals that should be read carefully

* **Specificity 1.000 [0.839 – 1.000].** Twenty negatives, all correct. The
  interval's lower bound is the honest content: this is consistent with a true
  specificity as low as 0.84.
* **Balanced accuracy 0.987 [0.968 – 1.000].** The upper bound is 1.000 because
  the point estimate is two patients from perfect. An interval that touches the
  ceiling is a sign the validation set is too small to resolve the model, not a
  sign the model is nearly perfect.

---

## 11. Feature interpretation — and the circularity that dominates it

### 11.1 Logistic regression coefficients

Standardised (the coefficient *is* the log-odds change per one training-set
standard deviation, because the standardiser precedes the model). `C = 0.01` is
strong regularisation, so all coefficients are small and the ordering matters
more than the magnitudes.

| feature | β (standardised) | odds ratio / train SD | direction |
|---|---:|---:|---|
| `has_enhancing` | +0.303 | 1.353 | towards grade 4 |
| `log_et_volume_ml` | +0.288 | 1.334 | towards grade 4 |
| `has_necrosis` | +0.266 | 1.304 | towards grade 4 |
| `et_fraction_tc` | +0.226 | 1.254 | towards grade 4 |
| `enhancement_p95_wt` | +0.225 | 1.252 | towards grade 4 |
| `log_ncr_volume_ml` | +0.200 | 1.222 | towards grade 4 |
| `et_fraction_wt` | +0.156 | 1.169 | towards grade 4 |
| `t1c_heterogeneity_wt` | +0.153 | 1.165 | towards grade 4 |
| `ncr_fraction_wt` | +0.121 | 1.129 | towards grade 4 |
| `centroid_ap_offset_mm` | −0.104 | 0.901 | towards grade 2/3 |
| `wt_sphericity` | −0.104 | 0.901 | towards grade 2/3 |
| `log_wt_volume_ml` | +0.092 | 1.096 | towards grade 4 |

(The remaining ten features all have \|β\| < 0.06; the full list is in the JSON.)

The model assigned greater predictive contribution to the presence and size of
the enhancing and necrotic compartments, and to focal T1c enhancement, than to
overall tumour size, shape or location. **This is an association in 298
patients, not a causal statement:** these features do not cause a tumour to be
grade 4.

### 11.2 Gradient boosting importance

| feature | impurity | permutation on val (ROC-AUC) |
|---|---:|---:|
| `log_et_volume_ml` | 0.719 | +0.068 ± 0.017 |
| `ncr_fraction_wt` | 0.095 | +0.031 ± 0.010 |
| `enhancement_p95_wt` | 0.091 | +0.027 ± 0.011 |
| `log_ncr_volume_ml` | 0.023 | +0.010 ± 0.004 |
| `bbox_dim_ap_mm` | — | +0.007 ± 0.004 |
| `bbox_dim_si_mm` | 0.018 | +0.001 ± 0.002 |

Permutation importance was computed on validation (50 repeats, seed 20240517)
because impurity importance is measured on the data the trees were grown on.
**Caveat, stated rather than buried:** validation is also the split that chose
the depth and the threshold, so these numbers describe this fitted model rather
than estimating importance out of sample. Under balanced-accuracy scoring,
`log_et_volume_ml` is the only feature whose permutation moves the metric at
all (+0.085); every other feature scores exactly 0.000, because a depth-1
ensemble dominated by one feature is insensitive to the rest.

### 11.3 The finding that matters: the compartments encode the grading criterion

The strongest single feature, `log_et_volume_ml`, reaches ROC-AUC **0.963 on
train and 0.992 on validation by itself**, and a logistic regression on that
one column scores 0.956 validation balanced accuracy.

The reason is visible directly in the data:

| | grade 2 | grade 3 | grade 4 |
|---|---:|---:|---:|
| **train**, no enhancing compartment | 33 | 14 | **0** |
| **train**, has enhancing compartment | 1 | 12 | 238 |
| **train**, no necrotic compartment | 30 | 19 | 10 |
| **train**, has necrotic compartment | 4 | 7 | 228 |
| **val**, no enhancing compartment | 9 | 6 | **0** |
| **val**, no necrotic compartment | 11 | 9 | 2 |
| **val**, has necrotic compartment | **0** | **0** | 77 |

Every one of the 317 grade-4 patients in train and validation has an enhancing
compartment. Not one of the 20 validation grade-2/3 patients has a single voxel
of necrosis.

**WHO CNS 2021 grades an adult-type diffuse glioma 4 partly because it shows
necrosis or microvascular proliferation.** The segmentation's necrotic and
enhancing compartments are the imaging expression of exactly those two
criteria, drawn by neuroradiologists who knew the diagnosis. A model given
those compartments is not independently discovering grade; it is being handed a
transcription of part of the grading rule.

The ablation quantifies it. One fixed configuration (L2, `C = 1.0`, balanced
weights, fitted on train) across five feature subsets:

| subset | features | val balanced accuracy | val ROC-AUC |
|---|---:|---:|---:|
| `presence_flags_only` — `has_enhancing`, `has_necrosis` | 2 | **0.987** | 0.997 |
| `compartment_only` | 9 | 0.981 | 0.998 |
| `all` | 22 | 0.931 | 0.983 |
| **`compartment_free`** — no compartment identity | **13** | **0.930** | **0.940** |
| `shape_only` — geometry, no intensity, no compartments | 10 | 0.735 | 0.761 |

Three readings:

1. **Two binary flags reproduce the headline.** Everything else is, at this
   sample size, decoration.
2. **Removing compartment identity costs 0.057 balanced accuracy and 0.058
   ROC-AUC** — and still leaves 0.930 / 0.940. Real, non-circular imaging
   signal exists: whole-tumour size, T1c enhancement measured against the
   subject's own normal brain, and T1c heterogeneity.
3. **Geometry alone is much weaker** (0.735). The signal is in the contrast
   behaviour of the tissue, not in how big or what shape the lesion is.

`compartment_free` is the number that should be carried into the next phase,
because the ROI cache a CNN would read stores `segmentation > 0` — the union,
with compartment identity discarded. **0.930 balanced accuracy / 0.940 ROC-AUC
is the bar a CNN has to beat**, not 0.987.

---

## 12. Sanity checks

Every alternative explanation in §17 of the phase brief, measured before the
result was accepted. Full detail in
[`grade_baseline_results.json`](grade_baseline_results.json) →
`sanity_checks`.

| # | could it explain the result? | finding | verdict |
|---|---|---|---|
| 1 | **A single dominant feature** | `log_et_volume_ml` alone reaches 0.956 validation balanced accuracy | **Yes — largely.** See §11.3. This is the main caveat of the phase |
| 2 | **Segmentation size** | `log_wt_volume_ml` alone: 0.667 balanced accuracy, 0.686 ROC-AUC | **No.** "Bigger tumours are grade 4" does not account for it |
| 3 | **A patient covariate (age proxy)** | `brain_volume_ml` alone: train ROC-AUC 0.530 | **No.** Near chance; also excluded from the model by design |
| 4 | **Duplicate studies** | 0 identical feature vectors among all 397 patients | **No** |
| 5 | **Follow-up leakage** | one baseline study per patient; 298/298 and 99/99 unique | **No** — structurally prevented |
| 6 | **Class imbalance** | the majority rule scores 0.500 balanced accuracy | **No** — the primary metric is chosen so this cannot happen |
| 7 | **U-Net exposure** | exposure is perfectly collinear with grade | **Not estimable.** See §13 |
| 8 | **Acquisition / site effects** | single institution; the delivered metadata carries no scanner, field-strength or site column | **Not estimable.** No variable exists to stratify on. Mitigated by construction: every intensity feature is a within-subject ratio, which removes between-scan gain differences |
| 9 | **Preprocessing artefacts** | one code path for all 397 studies with no per-split branch; geometry re-verified per study; extraction re-run and compared byte for byte; no population statistic used | **No** |
| 10 | **Selection optimism** | grid range 0.062 (logistic), 0.049 (boosting); train-internal CV gives 0.919 and 0.938 against validation-selected 0.987 and 0.949 | **Partly.** See below |

On (10): selecting the hyperparameter *and* the threshold on the same 99
patients makes the headline optimistic, and the cross-check says by roughly
0.05–0.07 balanced accuracy. **The honest non-selected estimate is ~0.92–0.94,
not 0.987.** The train-internal cross-validation disagreed with the validation
choice for both models, which is itself evidence that the validation set is too
small to resolve these configurations.

---

## 13. Exposure caveat

260 of the 495 audited patients are exposed to the deployed BraTS21
segmentation U-Net (their `BraTS21 ID` appears in that model's own train or
validation split); 235 are unexposed. In validation: 54 exposed, 45 unexposed.

| stratum | n | grade 4 | grade 2/3 | accuracy | sensitivity | specificity | balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|---|
| exposed | 54 | 54 | **0** | 0.963 | 0.963 | n/a | **not estimable** |
| unexposed | 45 | 25 | 20 | 1.000 | 1.000 | 1.000 | 1.000 |

(Logistic regression. The boosted model shows the same structure: exposed
0.870 accuracy, unexposed 0.978 accuracy and 0.980 balanced accuracy.)

**All 260 exposed patients are grade 4, and no grade-2 or grade-3 patient is
exposed.** Exposure and label are therefore perfectly collinear, and the
exposed validation stratum contains zero negatives — a balance-aware metric has
no second class to average over, which is why the cell reads "not estimable"
rather than carrying a number.

**This comparison neither demonstrates nor rules out segmentation-model bias,
and U-Net exposure must not be read as an independent causal factor.** Any
difference between the strata is fully attributable to their different class
composition. The stratification is reported because the brief requires the
exposure variable to stay visible, not because it supports an inference.

The measurement that *can* address this is the one already planned:
[`grade_training_plan.md`](grade_training_plan.md) §7.1's measurement B, where
the production U-Net produces the masks instead of the expert, reported
separately for exposed and unexposed test patients. That happens in the frozen
test evaluation, not here.

---

## 14. Calibration — preliminary, and not a claim

Validation probabilities were collected and expected calibration error measured
with 10 equal-width bins. **No temperature scaling was fitted and no
calibration claim is made.**

| model | preliminary ECE |
|---|---:|
| Logistic regression | 0.165 |
| Gradient boosting | 0.046 |

The logistic model's 0.165 is expected rather than surprising: strong L2 plus
balanced class weighting deliberately distorts the probability scale in
exchange for a balanced decision boundary. It means this model's outputs are
**not** usable as probabilities without recalibration.

> **The WHO-grade classifier has no measured calibration performance.** The ECE
> of **0.1111** recorded elsewhere in this repository belongs to the released
> **tumour-type** classifier. It is a different model, on a different task, with
> a different label set, and it is not evidence about anything here. The two
> numbers must not be conflated.

---

## 15. Limitations

1. **The result is substantially circular.** Two binary compartment-presence
   flags reproduce the full model's validation score, and those flags are the
   imaging expression of two WHO CNS 2021 grade-4 defining criteria, annotated
   by readers who knew the diagnosis. §11.3.
2. **Twenty validation negatives.** Every specificity, NPV and balanced-accuracy
   interval is governed by 20 patients. Specificity 1.000 has a lower bound of
   0.839.
3. **Optimistic by construction.** Hyperparameter and threshold both chosen on
   the same validation set. Train-internal CV puts the honest figure near
   0.92–0.94.
4. **Thin events per variable.** 22 features against 60 training negatives is
   ~2.7 negatives per feature, far below the conventional 10. This is why strong
   regularisation won on validation, and why the ablation matters more than the
   coefficient table.
5. **The boosted model's 0.87 threshold is fragile** — it sits just above a
   cluster of validation patients and would move with a different 99-patient
   sample.
6. **The masks here are expert masks.** At deployment the mask comes from the
   production 3-D U-Net. Nothing in this phase measures that gap; it is
   measurement B of the plan and it is the single largest unknown remaining.
7. **Cohort composition.** UCSF-PDGM is a single-institution preoperative
   diffuse-glioma cohort in which grade 2/3 is dominated by non-enhancing
   IDH-mutant lower-grade glioma. The hard cases — non-enhancing grade 4,
   avidly enhancing grade 3 — number roughly five patients in validation. An
   unselected clinical population would be considerably harder.
8. **Site and scanner effects are not estimable** from the delivered metadata.
9. **No external validation.** TCGA-GBM/LGG is planned for a later phase and
   carries a WHO 2007 label edition, which is a separate confound.
10. **Probabilities are not calibrated.** §14.

---

## 16. Decision: proceed to the CNN?

### 16.1 The pre-committed rule, applied unchanged

From [`grade_training_plan.md`](grade_training_plan.md) §6, written before any
number existed: *a more complex model replaces a simpler one only if its
validation balanced accuracy exceeds the simpler model's by more than the 95 %
CI half-width of the simpler model's estimate; ties go to the simpler model.*

| step | incumbent | challenger | margin | bar | outcome |
|---|---|---|---:|---:|---|
| 0 → 1 | majority (0.500) | logistic (0.987) | +0.487 | 0.000 | **replaces** |
| 1 → 2 | logistic (0.987) | boosting (0.949) | −0.038 | 0.016 | **does not replace** |

Surviving model: **logistic regression**.

### 16.2 Is the pipeline technically valid?

Yes, on the evidence gathered:

* 397/397 patients measured, zero failures, counts matching the frozen manifest
  exactly.
* Extraction bit-for-bit reproducible across independent runs.
* No population statistic used during extraction; the only train-fitted object
  is the standardiser, and it is fitted on train alone (asserted by test).
* Patient-level throughout; no slice ever treated as an observation; no patient
  in two splits; no duplicate feature vectors.
* Test split not loaded, not inspected, not measured — enforced by guards in
  two modules, both tested.
* 64 new tests, full suite green.

### 16.3 Recommendation

**Yes, proceed to the ResNet-18 experiment — but with the bar set at 0.930
balanced accuracy / 0.940 ROC-AUC, not 0.987, and with the comparison made
against `compartment_free`.**

The reasoning:

* There is real, non-circular imaging signal. The compartment-free subset
  reaches 0.930 / 0.940 from 13 features that require nothing but a
  whole-tumour mask and the four contrasts — well clear of the 0.500 floor and
  of the 0.735 that geometry alone achieves.
* That is precisely the information a CNN would have. The Phase 21B ROI cache
  stores `segmentation > 0`, so a CNN is structurally *unable* to exploit the
  compartment annotation that makes the 0.987 figure circular. **A CNN is
  therefore a less circular experiment than the baseline it follows, not a
  more expensive version of it.**
* The remaining headroom is plausible. `compartment_free` compresses each
  contrast to three summary statistics; a CNN sees the voxels, and the
  difference between 0.940 and 0.998 ROC-AUC is exactly the enhancement and
  necrosis texture those three numbers throw away.

Conditions that should be written into the CNN phase before it starts:

1. The comparison is against `compartment_free` (0.930 / 0.940), and the same
   pre-committed escalation rule applies.
2. Validation only. The test split stays frozen until model selection is
   finalised.
3. The CNN does not get compartment labels as input. If it is ever given them,
   its result inherits the circularity documented in §11.3.
4. Report measurement A and measurement B (production U-Net masks) side by
   side, per plan §7.1. The expert-mask result is the ceiling, not the estimate.

**The CNN remains a separate phase.** Nothing was built or trained for it here,
and this decision was reached without opening the test set.

---

## 17. Artefacts

Experiment directory `/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_baselines/`
(not in Git):

| file | content |
|---|---|
| `feature_table_train.parquet` / `.csv` | 298 patients × 33 columns |
| `feature_table_val.parquet` / `.csv` | 99 patients × 33 columns |
| `feature_definition.json` | the feature contract |
| `baseline_results.json` | grids, coefficients, importances, sanity checks, ablation, escalation |
| `validation_metrics.json` | the full metric set with intervals, per model |
| `experiment_config.json` | seeds, grids, versions, manifest hash |
| `logistic_model.joblib`, `gbm_model.joblib`, `scaler.joblib` | fitted estimators with their contracts |

Committed mirrors in `docs/`: `grade_feature_definition.json`,
`grade_baseline_results.json`, `grade_baseline_validation_metrics.json`,
`grade_baseline_config.json`. The feature tables and the fitted estimators stay
out of Git — they are data and binaries.

Code: `training/grade/features.py`, `training/grade/metrics.py`,
`training/grade/baseline.py`. Tests:
`backend/tests/test_grade_features.py`, `backend/tests/test_grade_baseline.py`.

**Dependencies.** Writing the parquet tables needs `pyarrow`, which is a
research-side requirement only and is therefore **not** added to
`requirements.txt` — that file is the served application's dependency list and
the API does not read a parquet file. Install it into the development
environment (`pip install pyarrow`) before running `features.py`. The exact
version used, alongside numpy, scipy, nibabel and scikit-learn, is recorded in
[`grade_feature_definition.json`](grade_feature_definition.json) and
[`grade_baseline_config.json`](grade_baseline_config.json). The test suite does
not require it: every test runs on synthetic in-memory data or the CSV mirror.

**Production was not touched.** No change to `backend/app/inference/`,
`frontend/`, `models/best_model.pth`, the tumour-type classifier, or the
segmentation U-Net. No baseline model is integrated anywhere; the `who_grade`
endpoint remains `not_implemented`.
