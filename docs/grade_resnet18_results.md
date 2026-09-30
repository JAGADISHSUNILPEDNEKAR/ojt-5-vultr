# Phase 23 results — 2-D ResNet-18 for WHO CNS 2021 grade

Protocol: [`grade_resnet18_preregistration.md`](grade_resnet18_preregistration.md),
written before the first validation forward pass. Nothing in that document was
revised after a number appeared, and nothing in this one departs from it.

**Headline, stated before the detail:**

> The ResNet-18 reached **0.918 patient-level validation balanced accuracy**
> (95 % CI 0.851–0.970) and **0.947 ROC-AUC** (0.899–0.984) against the
> non-circular baseline's **0.930** (0.891–0.966) and **0.940** (0.890–0.976).
> The pre-committed escalation criterion required the CNN to exceed 0.930 by
> more than 0.0375. It came in **0.0124 below** it.
>
> **Escalation criterion: NOT satisfied. The CNN is not declared superior to
> the compartment-free classical baseline.**
>
> The more informative result is *why*. Across the 33 validation evaluations
> this phase performed, balanced accuracy had a median of 0.775 and a standard
> deviation of 0.069, while ROC-AUC sat at 0.923 ± 0.019. The reported 0.918 is
> the **maximum of those 33 draws**, 0.143 above their median. The network
> learned a ranking comparable to the baseline's; it did not learn a stable
> decision at a fixed threshold, and the headline number that
> validation-selection produces is inflated by the selection itself.

Test set: **not loaded, not listed, not inspected, no predictions, no metrics.**

---

## 1. Objective

Determine whether a 2-D ResNet-18 that sees MRI voxels and a **binary**
whole-tumour ROI — and is structurally unable to see the grade-defining
compartment annotation — provides reproducible patient-level grading signal
beyond the non-circular classical baseline, for

```text
WHO CNS 2021 Grade 4   vs   WHO CNS 2021 Grade 2/3
```

Research experiment. Not integrated into production, not exposed through the
API, `who_grade` not implemented.

### Why the bar is 0.930 and not 0.987

Phase 22's headline was 0.987 balanced accuracy, and Phase 22 itself established
that two binary flags — `has_enhancing`, `has_necrosis` — reproduce that figure
on their own. WHO CNS 2021 grades an adult-type diffuse glioma 4 on necrosis or
microvascular proliferation, so those flags are the imaging expression of the
grading criteria. A model given them is partly handed the answer.

The comparison here is against the `compartment_free` subset, and the CNN could
not have been given the compartment annotation even by accident: the ROI cache
stores `segmentation > 0`, a single binary channel that is identical whether the
tumour was labelled `{1}`, `{2}`, `{1,2,4}` or anything else.

---

## 2. Input representation

Four channels, in this order, from the frozen Phase 21B ROI cache:

```text
channel 0  T1c
channel 1  FLAIR
channel 2  T2
channel 3  tumour mask  (binary: segmentation > 0)
```

The cache holds five channels; the model input is `array[:, :4]`, a prefix, so
no gather can silently reorder it. Channel 4 (`T1`) is cached for analysis and
**was not given to the network** — that is the specification in
`grade_task_definition.md`, not a dropped modality. T1c, FLAIR and T2 are all
present; none was duplicated to fill the fourth slot.

**Not provided, at any point:**

| withheld | reason |
|---|---|
| `has_enhancing`, `has_necrosis` | the circularity Phase 22 documented |
| `mask_label_1` / `mask_label_2` / `mask_label_4` | per-compartment masks are the grade-defining annotation |
| enhancing / necrotic / oedema channels | same |
| any Phase 22 scalar feature | the CNN is tested on voxels, not on the baseline's summary statistics |

Enforced by `cnn_data.assert_no_compartment_channels`, which rejects a
non-binary mask channel and any channel count other than four, and by tests that
feed it the raw `{0,1,2,4}` label set and require the refusal.

Normalisation: the cache is already per-crop, per-modality, subject-relative
(0.5/99.5 percentile clip then min–max to [0, 1]) — **no population statistic at
extraction time**. One train-fitted statistic was added, per-channel
standardisation over the 5 943 training slices only:

| channel | mean | std |
|---|---:|---:|
| T1c | 0.2003 | 0.2924 |
| FLAIR | 0.1869 | 0.2816 |
| T2 | 0.1353 | 0.2160 |

Fitted on 97 370 112 training pixels per channel, applied unchanged to
validation. `channel_statistics` raises if handed a non-train record, so this
cannot be fitted on validation by mistake. The mask channel is **not**
standardised: it is a label, and standardising it would give "no tumour here" a
nonzero value.

---

## 3. ROI method

Inherited verbatim from Phase 21B. No cropping methodology was invented, and no
preprocessing parameter was re-swept against validation performance.

| choice | value |
|---|---|
| orientation | canonical RAS (`nibabel.as_closest_canonical`) |
| voxel spacing | native 1 mm³ isotropic UCSF-PDGM grid, not resampled |
| slice plane | axial (third RAS axis) |
| tumour centring | one box per **study**, centred on the in-plane bounding box of `mask.any(axis=2)` |
| box shape | squared to the longer side, scaled by `context_factor = 2.8`, floored at 32 px, clamped to the slice |
| padding | none — the box is slid inward rather than zero-padded |
| resize | 128 × 128; bilinear for intensities, nearest for the mask, re-binarised at 0.5 |
| crop consistency | the same box for every slice of a patient, so aggregation is over one fixed geometry |

`context_factor = 2.8` is the released tumour-type classifier's swept value. It
was **not** re-swept here. See §15 — this is the single most likely explanation
for the result, and the fact that it was left alone is deliberate.

---

## 4. Slice selection

Frozen by Phase 21B and reused unchanged:

* axial slices intersecting the tumour, ≥ **32 tumour voxels** at native
  resolution
* at most **20 slices per study**, chosen by `np.linspace` over the qualifying
  indices, then sorted — deterministic, no RNG
* the Phase 23 secondary guard (mask channel non-empty after resampling to
  128 × 128) fired **0 times**, as expected

Result: **5 943 training slices** from 298 patients, **1 980 validation slices**
from 99. 19.95 slices per patient on average; every validation patient
contributed exactly 20.

No patient contributed slices to both splits, and every slice carries its
patient's label — asserted by test.

---

## 5. Patient aggregation

Pre-registered primary, fixed before training: the **arithmetic mean of the
sigmoid outputs over the patient's cached slices**. Every headline metric below
is computed on that. The bootstrap resampling unit is the patient; slices were
never bootstrapped.

Diagnostics that selected nothing:

| aggregation | validation balanced accuracy |
|---|---:|
| **mean (primary, pre-registered)** | **0.9180** |
| median | 0.9180 |
| max | 0.6623 |
| *slice-level, not a headline number* | *0.8092* |

Slice-level accuracy is reported only to be dismissed: slices of one patient are
not independent observations, and quoting a slice-level metric would silently
multiply the apparent sample size by twenty.

---

## 6. Architecture

`torchvision.models.resnet18`, ImageNet `IMAGENET1K_V1` initialisation
(confirmed loaded, not silently skipped).

| quantity | value |
|---|---:|
| parameters, total | 11,180,161 |
| parameters, trainable | 8,406,913 |
| parameters, frozen | 2,773,248 |

Two modifications:

1. `fc` → `Linear(512, 1)`: one logit, `BCEWithLogitsLoss`, sigmoid at inference.
2. `conv1` → four input channels, by this exact pre-registered rule:

   ```text
   W_new[:, 0:3] = W_pretrained           # T1c <- R, FLAIR <- G, T2 <- B
   W_new[:, 3]   = W_pretrained.mean(1)   # mask <- mean of the RGB kernels
   W_new        *= 3 / 4
   ```

   The mean-kernel initialisation gives the new mask channel the pretrained
   filters' spatial structure rather than noise. The `3/4` rescale keeps the
   total weight magnitude entering `bn1` equal to what its pretrained running
   statistics were estimated under, so the first batch-norm is not handed
   activations 4/3 too large. Both halves are pinned by test, including that the
   sum of the adapted kernel equals the sum of the pretrained one.

---

## 7. Training configuration

| item | value |
|---|---|
| optimiser | AdamW, betas (0.9, 0.999) |
| learning rate | 3e-4 (selected configuration) |
| weight decay | 1e-4 |
| batch size | 32 slices |
| max epochs | 25 |
| epochs actually run | 11 (early stopped, patience 6) |
| scheduler | CosineAnnealingLR, `T_max=25`, `eta_min=0` |
| gradient clipping | global norm 1.0 |
| loss | `BCEWithLogitsLoss(pos_weight = 0.2485)` |
| class imbalance | that `pos_weight` alone = 1 183 negative / 4 760 positive training slices; no resampling |
| threshold | **0.5, fixed, never tuned** |
| seed | 20240517 |
| device | Apple MPS, float32 |
| dataloader workers | 0 |
| PyTorch | 2.14.0 · torchvision 0.29.0 · Python 3.14.4 · numpy 2.5.3 · scipy 1.18.1 · scikit-learn 1.9.1 |

### The entire search space — three configurations, and their results

| # | configuration | trainable | lr | best epoch | best val BA |
|---|---|---|---:|---:|---:|
| 1 | **`frozen_trunk`** ← selected | conv1, bn1, layer4, fc | 3e-4 | 5 | **0.9180** |
| 2 | `full_lr1e-4` | all | 1e-4 | 5 | 0.8307 |
| 3 | `full_lr3e-4` | all | 3e-4 | 5 | 0.9057 |

No fourth configuration was added after seeing a result. No learning-rate
finder, no second pass, no threshold search.

**Checkpoint selection rule, applied as written:** `frozen_trunk` led on raw
score and no other configuration came within the 0.010 tie tolerance, so the
tie-break towards the simpler model was not needed. Selected: `frozen_trunk`,
epoch 5. Validation only; the test split was not consulted.

### Augmentation (training split only)

Rotation ± 10°, translation ± 8 % of the ROI side, scale × [0.90, 1.10],
intensity gain × [0.95, 1.05] and offset ± 0.05 on the MRI channels only. One
affine map per sample, applied identically to all four channels — bilinear for
MRI, nearest for the mask, re-binarised at 0.5. Generator seeded by
`(seed, epoch, sample index)`.

**No left–right flip.** A mirrored brain is not a physically realisable
acquisition and laterality is real anatomy in this cohort. No elastic
deformation, no cutout, no noise injection, no gamma shift large enough to alter
apparent enhancement — that would corrupt the exact cue being tested for.

Validation preprocessing is deterministic; a test asserts two validation batches
built at different epochs are bit-identical.

---

## 8. Validation metrics

**Patient level, 99 patients (79 grade 4, 20 grade 2/3), threshold 0.5, mean
aggregation, uncalibrated probabilities.**

Confusion matrix (rows = true, cols = predicted):

|  | pred 2/3 | pred 4 |
|---|---:|---:|
| **true 2/3** | 19 | 1 |
| **true 4** | 9 | 70 |

| metric | point | 95 % CI | method |
|---|---:|---|---|
| **balanced accuracy (primary)** | **0.9180** | 0.8508 – 0.9695 | bootstrap |
| ROC-AUC | 0.9475 | 0.8985 – 0.9841 | bootstrap |
| PR-AUC | 0.9873 | 0.9731 – 0.9967 | bootstrap |
| F1 | 0.9333 | 0.8889 – 0.9730 | bootstrap |
| accuracy | 0.8990 | 0.8240 – 0.9442 | Wilson |
| sensitivity (grade-4 recall) | 0.8861 | 0.7975 – 0.9389 | Wilson |
| specificity (grade-2/3 recall) | 0.9500 | 0.7639 – 0.9911 | Wilson |
| precision | 0.9859 | 0.9244 – 0.9975 | Wilson |
| NPV | 0.6786 | 0.4934 – 0.8207 | Wilson |

### The result that matters more than the headline

Every epoch of every configuration was evaluated at patient level. That is 33
validation evaluations, and their spread is the finding:

| statistic over all 33 evaluations | balanced accuracy | ROC-AUC |
|---|---:|---:|
| median | 0.7747 | 0.9228 |
| mean | 0.7816 | 0.9226 |
| standard deviation | 0.0690 | 0.0185 |
| minimum | 0.6250 | 0.8880 |
| maximum | **0.9180** | 0.9570 |

The reported 0.9180 **is** that maximum — the 97th percentile of the 33 draws,
0.143 above their median. The selected configuration's own epoch-by-epoch
balanced accuracy reads:

```text
epoch    1     2     3     4     5     6     7     8     9    10    11
BA     .806  .825  .731  .750  .918  .681  .837  .837  .768  .725  .756
AUC    .899  .947  .899  .916  .947  .930  .947  .942  .922  .923  .914
```

0.918 is an isolated spike between 0.750 and 0.681, while ROC-AUC on the same
epochs barely moves. **The ranking is stable and good; the decision at a fixed
threshold is not.** The probability scale drifts from epoch to epoch, and
balanced accuracy at 0.5 reads that drift as performance. Selecting the best of
33 such readings on the same 99 patients the result is reported on produces an
estimate that is optimistic by roughly the amount seen here.

A threshold tuned on validation would have selected 0.49 and given the identical
0.9180, so this is not a threshold-placement artefact — it is epoch-to-epoch
instability of the probability scale.

---

## 9. Confidence intervals

Phase 22's methodology, unchanged (`training/grade/metrics.py`):

* **Proportions** (accuracy, sensitivity, specificity, precision, NPV) →
  **Wilson score interval**, 95 %. Chosen because it stays inside [0, 1] and
  stays sensible at 0/n and n/n — which matters with 20 validation negatives,
  where a Wald interval on specificity would be actively misleading.
* **Balanced accuracy, F1, ROC-AUC, PR-AUC** → **patient-level percentile
  bootstrap**, 2 000 samples, seed 20240517, 95 %.

**Resampling unit: the patient.** 2 000 of 2 000 resamples were usable; none was
degenerate. Slices were never bootstrapped — doing so would invent ~20×
independent observations that do not exist and shrink every interval by roughly
√20.

The reference baseline's interval half-width, **0.03748**, is the escalation bar.
Phase 22 reported the `compartment_free` ablation as point estimates only, so
this phase refitted that exact configuration — same 13 features, same `C = 1.0`,
same balanced weights, same 0.5 threshold, nothing re-selected — purely to attach
an interval. It reproduced 0.9304 / 0.9399, matching Phase 22's 0.930 / 0.940.

---

## 10. Calibration

Measured **after** the checkpoint was frozen. Reported probabilities are
**uncalibrated**.

| | ECE (10 equal-width bins) | Brier |
|---|---:|---:|
| **uncalibrated (headline)** | **0.1288** | **0.0890** |
| temperature-scaled (secondary) | 0.0966 | 0.0967 |

Reliability, uncalibrated patient probabilities:

| bin | n | mean predicted | observed grade-4 rate |
|---|---:|---:|---:|
| (0.0, 0.1] | 10 | 0.028 | 0.200 |
| (0.1, 0.2] | 2 | 0.128 | 0.500 |
| (0.2, 0.3] | 2 | 0.219 | 0.000 |
| (0.3, 0.4] | 10 | 0.349 | 0.500 |
| (0.4, 0.5] | 4 | 0.446 | 0.250 |
| (0.5, 0.6] | 4 | 0.567 | 1.000 |
| (0.6, 0.7] | 5 | 0.651 | 1.000 |
| (0.7, 0.8] | 7 | 0.750 | 0.857 |
| (0.8, 0.9] | 13 | 0.855 | 1.000 |
| (0.9, 1.0] | 42 | 0.966 | 1.000 |

The model is **under-confident in the middle and at the bottom**: every bin from
0.5 upward observes a higher grade-4 rate than it predicts, and the lowest bin
contains 2 grade-4 patients it called 0.03. That is the same finding as §8 from a
different direction — the ordering is good, the probability scale is off.

**The pre-registered temperature procedure did not work, and it is reported as
run rather than replaced.** Temperature was fitted on *train* patient
probabilities, per §14 of the pre-registration, to keep validation out of the
fit. But the frozen checkpoint nearly memorises train (train NLL 0.0592), so the
fit drove `T = 0.147` — a **sharpening**, not a softening. Applied to validation
it improved ECE (0.129 → 0.097) but **worsened** Brier (0.089 → 0.097).

Fitting temperature on train is the wrong procedure for a model that fits train
this closely. The correct fix is a held-out calibration split, which this phase
does not have. Switching to a validation-fitted temperature now would make the
calibration a measurement of its own training data, so it was not done. This is
recorded as a pre-registration defect to correct in the next phase, not
retrofitted here.

---

## 11. Exposure analysis

Audited population: 260 exposed / 235 unexposed, and **all 260 exposed patients
are grade 4**. Exposure is perfectly collinear with the target.

| stratum | n | grade 4 | grade 2/3 | accuracy | sensitivity | specificity | balanced accuracy | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exposed | 54 | 54 | 0 | 0.9074 | 0.9074 | — | **not estimable** | **not estimable** |
| unexposed | 45 | 25 | 20 | 0.8889 | 0.8400 | 0.9500 | 0.8950 | 0.9500 |

The exposed stratum holds only grade-4 patients, so a balance-aware metric has no
second class to average over. **No balanced accuracy is reported for it**, and
the 0.9074 shown is sensitivity alone.

The unexposed stratum's 0.8950 is described, not claimed: **it does not
demonstrate generalisation.** It is 45 patients, its negative class is the same
20 patients that carry the whole specificity estimate for the full split, and
exposure cannot be separated from grade in this cohort. Nothing here is causal,
and this comparison neither demonstrates nor rules out segmentation-model bias.

---

## 12. Failure analysis

Produced after the checkpoint was frozen and after §8 was computed. **No model
change was made on the basis of it** — per pre-registration §17, an error-driven
change starts a new experiment with a new pre-registration rather than revising
this evaluation.

10 of 99 validation patients misclassified: **9 false negatives, 1 false
positive.**

| patient | true | WHO | pred | p | slices | tumour voxels | mask frac | exposure |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| UCSF-PDGM-P0124 | 4 | 4 | 2/3 | 0.0602 | 20 | 8,224 | 0.045 | exposed |
| UCSF-PDGM-P0345 | 4 | 4 | 2/3 | 0.0648 | 20 | 11,479 | 0.026 | exposed |
| UCSF-PDGM-P0429 | 4 | 4 | 2/3 | 0.1395 | 20 | 44,969 | 0.046 | exposed |
| UCSF-PDGM-P0341 | 4 | 4 | 2/3 | 0.3033 | 20 | 12,422 | 0.029 | unexposed |
| UCSF-PDGM-P0538 | 4 | 4 | 2/3 | 0.3392 | 20 | 43,251 | 0.028 | unexposed |
| UCSF-PDGM-P0502 | 4 | 4 | 2/3 | 0.3670 | 20 | 57,774 | 0.038 | unexposed |
| UCSF-PDGM-P0162 | 4 | 4 | 2/3 | 0.3674 | 20 | 120,390 | 0.030 | exposed |
| UCSF-PDGM-P0108 | 4 | 4 | 2/3 | 0.3726 | 20 | 163,810 | 0.041 | exposed |
| UCSF-PDGM-P0407 | 4 | 4 | 2/3 | 0.4764 | 20 | 84,284 | 0.031 | unexposed |
| UCSF-PDGM-P0485 | 2/3 | 2 | 4 | 0.7210 | 20 | 32,122 | 0.018 | unexposed |

### Patterns

* **The errors are confident, not borderline.** Only **1 of 10** sits within
  ±0.10 of the threshold. **All nine** false negatives scored below 0.48, and
  three below 0.15. This is not a threshold that is slightly misplaced; the model
  is positively wrong about these patients.
* **Smaller tumours, but not only small tumours.** Median tumour volume among
  errors is 44,110 voxels against 72,702 among correct calls — a real shift. But
  two errors exceed 120,000 voxels, so volume does not explain the set. The
  correctly classified patients also span 1,605–205,647 voxels, so the
  distributions overlap heavily.
* **ROI fill is not the discriminator.** Mean mask fraction is 0.0305 among
  errors and 0.0296 among correct calls — indistinguishable. The tumour occupies
  about **3 % of the input pixels** for *every* patient, which is a finding about
  the ROI rather than about the errors (§15).
* **Slice count is not a factor.** All 99 validation patients contributed exactly
  20 slices, so no patient had a thinner average to work from.
* **Exposure is balanced across errors:** 5 exposed, 5 unexposed. Given the
  collinearity in §11 this is not evidence of anything, but it is not evidence of
  segmentation bias either.
* **Direction is strongly asymmetric.** 9 of 10 errors are grade-4 patients
  called low-grade. Sensitivity 0.886 against specificity 0.950. For a grading
  model the false-negative direction is the clinically worse one, and a
  `pos_weight` of 0.2485 in the loss did not correct it.

No preprocessing failure, motion artefact or segmentation defect was implicated:
the resample guard fired zero times, all ten studies produced the full 20 slices,
and all ten passed the binary-mask assertion.

---

## 13. Comparison with the non-circular baseline

**All figures are validation on the same 99 patients unless the row says
train-CV. Empty cells are empty because the number does not exist — nothing is
manufactured.**

| Model | Features | Patient-level balanced accuracy | ROC-AUC | Sensitivity | Specificity | 95 % CI (balanced accuracy) |
|---|---|---:|---:|---:|---:|---|
| Majority (validation) | — | 0.500 | 0.500 | 1.000 | 0.000 | 0.500 – 0.500 |
| **Logistic — non-circular (validation)** | 13, compartment-free | **0.9304** | **0.9399** | 0.8608 | 1.0000 | 0.8908 – 0.9658 |
| **ResNet-18 (validation)** | voxels + binary ROI | **0.9180** | **0.9475** | 0.8861 | 0.9500 | 0.8508 – 0.9695 |
| ResNet-18 (train-CV, 5-fold) | voxels + binary ROI | 0.6915 ± 0.0502 | 0.8337 ± 0.0566 | — | — | — |
| Gradient boosting — non-circular | 13, compartment-free | **not run in Phase 22** | — | — | — | — |
| *Logistic — all 22 features (validation, circular)* | 22 | *0.9873* | *0.9987* | *0.9747* | *1.0000* | *0.9675 – 1.0000* |
| *Gradient boosting — all 22 features (validation, circular)* | 22 | *0.9494* | *0.9905* | *0.8987* | *1.0000* | *0.9136 – 0.9808* |
| *Logistic — all 22 features (train-CV)* | 22 | *0.9186 ± 0.0558* | — | — | — | — |
| *Gradient boosting — all 22 features (train-CV)* | 22 | *0.9375 ± 0.0174* | — | — | — | — |

Notes on what is and is not in this table:

* **Gradient boosting was never fitted on the compartment-free subset.** Phase 22's
  ablation ran L2 logistic regression only. That cell is therefore blank rather
  than filled with the 22-feature figure, which measures a different and circular
  model.
* The four *italicised* rows use all 22 features, including `has_enhancing` and
  `has_necrosis`. They are the **circular** measurements and are shown only so the
  0.987 figure is visible in context. They are not a bar for anything.
* The ResNet-18 train-CV row is a **train-only** estimate and is deliberately not
  comparable to the validation rows — see §14.3.

### The one place the CNN is ahead

ROC-AUC: 0.9475 (0.8985–0.9841) against the baseline's 0.9399 (0.8895–0.9764).
A difference of +0.0076 with intervals that overlap across almost their entire
length. This is consistent with "the CNN ranks patients about as well as 13
hand-built features do" and with nothing stronger. It is not evidence of an
advantage.

---

## 14. Escalation decision

### 14.1 The rule, unchanged

From `grade_training_plan.md` §6, written before any number existed: *a more
complex model replaces a simpler one only if its validation balanced accuracy
exceeds the simpler model's by more than the 95 % CI half-width of the simpler
model's estimate; ties go to the simpler model.*

| quantity | value |
|---|---:|
| reference (compartment-free logistic) balanced accuracy | 0.9304 |
| reference 95 % CI half-width — **the bar** | 0.0375 |
| required CNN balanced accuracy | **> 0.9679** |
| CNN balanced accuracy | 0.9180 |
| difference | **−0.0124** |

### 14.2 **Criterion satisfied: NO**

The CNN did not merely fail to clear the bar — it landed **below the reference
point estimate**. On the pre-committed rule, the compartment-free logistic
regression survives and the ResNet-18 does not replace it.

This is reported as the result. The CNN was not assumed to win because it "should
have the same information available", and no configuration, threshold,
aggregation or preprocessing choice was revisited to change the number.

### 14.3 The train-only cross-validation makes the same point harder

Run **after** the primary experiment was frozen, on the 298 training patients
only, with validation and test untouched. Five patient-level stratified folds,
the selected configuration, epochs fixed at 5, threshold fixed at 0.5, channel
statistics refitted inside every fold.

| fold | fit / score patients | balanced accuracy | ROC-AUC |
|---|---|---:|---:|
| 1 | 238 / 60 | 0.6875 | 0.8316 |
| 2 | 238 / 60 | 0.7292 | 0.8368 |
| 3 | 238 / 60 | 0.7500 | 0.9149 |
| 4 | 239 / 59 | 0.6037 | 0.7376 |
| 5 | 239 / 59 | 0.6871 | 0.8475 |
| **mean ± sd** | | **0.6915 ± 0.0502** | **0.8337 ± 0.0566** |

**This is not an apples-to-apples comparison with 0.918, and the asymmetry runs
one way.** The CV number takes epoch 5 unconditionally on each fold; the 0.918
was the best of 11 epochs chosen by looking at the validation set. The CV number
also trains on 238 patients instead of 298. Both differences depress it.

But the gap is 0.23 balanced accuracy, and the direction is the same as §8's:
when nothing is allowed to select on the scored data, this model's patient-level
balanced accuracy lands near 0.69, and its ROC-AUC near 0.83. The 0.918 is not
reproduced by any procedure that does not get to pick its own epoch.

Phase 22 warned that validation and CV rankings diverged for the classical
models. They diverge here too, and by more.

### 14.4 Conclusion

The central question of this phase was:

> Does an image-based ResNet-18 provide reproducible patient-level grading signal
> beyond the non-circular classical baseline, without receiving explicit
> grade-defining compartment annotations?

**Signal: yes. Beyond the baseline: no. Reproducible: not at the reported
level.**

The network clearly learned something real — ROC-AUC of 0.92–0.96 across every
epoch of every configuration, from voxels and a binary outline alone, with no
compartment annotation available to it. That is a genuine, non-circular imaging
result and it is worth having.

But it does not exceed what 13 hand-built compartment-free features achieve, its
balanced accuracy at a fixed threshold is unstable enough that the headline
figure is an artefact of selecting the best of 33 evaluations, and a train-only
cross-check puts it 0.23 lower.

---

## 15. Limitations

1. **The escalation criterion was not met, and the CNN is not superior.** Stated
   first because everything below explains rather than softens it.

2. **The reported 0.918 is the maximum of 33 validation evaluations** whose
   median is 0.775 (sd 0.069). Treat 0.918 as an upper bound on an unstable
   quantity, not as an estimate of performance.

3. **`context_factor = 2.8` was inherited, not re-swept — and the tumour occupies
   only ~3 % of the input pixels.** This is the strongest candidate explanation
   for the whole result. That factor was swept for the *tumour-type* task, where
   location and surrounding anatomy carry the signal. Grading depends on texture
   *inside* the tumour — enhancement pattern and necrosis. A 128 × 128 crop that
   is 97 % context devotes about 500 of its 16 384 pixels per slice — the
   equivalent of a 22 × 22 patch — to the tissue that actually determines the
   grade. Phase brief §6 forbids re-sweeping a
   preprocessing parameter against validation performance, so it was left alone.
   That was the right call for *this* experiment and is the first thing a *new*
   pre-registered experiment should change.

4. **99 validation patients, 20 of them negative.** Every specificity, NPV and
   balanced-accuracy figure on both sides of the comparison rests on those 20.
   One patient moves specificity by 0.05.

5. **The reference is reference validation performance, not proven achievable
   performance.** Phase 22's caveats carry forward in full: its hyperparameter
   and threshold were both selected on these same 99 patients, its validation and
   CV rankings reversed, and its own train-CV figure was 0.9186 rather than its
   reported 0.987.

6. **Both sides of the comparison were measured on the same validation set**, so
   the difference of −0.0124 is itself an estimate with uncertainty that this
   phase did not quantify. A paired test on patient-level predictions would be the
   right instrument and was not pre-registered.

7. **Probabilities are uncalibrated, and the pre-registered calibration procedure
   was defective.** Fitting temperature on train fails when the checkpoint nearly
   memorises train. A held-out calibration split is needed; §10 records this as a
   defect rather than fixing it after the fact.

8. **Errors are asymmetric in the clinically worse direction:** 9 false negatives
   to 1 false positive, sensitivity 0.886 against specificity 0.950, despite
   `pos_weight` in the loss.

9. **Exposure is perfectly collinear with grade** (all 260 exposed patients are
   grade 4). No exposure-stratified result is causal, and the exposed stratum's
   balanced accuracy is not estimable at all.

10. **Expert masks, not production U-Net masks.** Every result here uses the
    dataset's expert segmentation to define the ROI. Plan §7.1's measurement B
    (production U-Net masks) was **not** run in this phase; the expert-mask result
    is a ceiling, not an estimate of deployed behaviour.

11. **MPS is not bit-reproducible.** Data selection, slice order, augmentation,
    folds and bootstrap are exactly reproducible from seed 20240517; the last
    decimals of a re-run on Apple GPU may differ.

12. **Grade 4 is 80 % of every split**, and the WHO CNS 2021 relabelling of this
    cohort carries its own edition confound, documented in Phase 21B.

13. **Single seed.** One training run per configuration. Given the epoch-to-epoch
    variance in §8, a multi-seed estimate is the obvious missing measurement —
    and it was not pre-registered, so it is not reported.

14. **No external validation.** BraTS-TCGA was not touched, per §23 of the phase
    brief.

---

## 16. Test set

| | |
|---|---|
| Test loaded | **NO** |
| Test listed | **NO** |
| Test inspected | **NO** |
| Test predictions | **NONE** |
| Test metrics | **NONE** |
| Test used for any selection | **NO** |

Enforced in two places, both tested:

* `cnn_data.load_patient_index` refuses the string `"test"` and delegates patient
  selection to `features.load_rows`, which raises `TestSplitAccessError`.
* `baseline.load_table` refuses a feature table containing a test row, so the
  reference-baseline recomputation cannot reach it either.

The ROI cache contains a populated `test/` directory, so the opportunity existed.
A test instruments `np.load` across a full development load and asserts no path
under `test/` — and no `_FU` follow-up study — was ever opened.

Reading the frozen manifest's row *count* to confirm `TEST = 98` is metadata
already published in Phase 21B, not an inspection of test imaging.

---

## 17. Production

| component | changed |
|---|---|
| `backend/` | **NO** |
| `frontend/` | **NO** |
| `models/best_model.pth` | **NO** |
| tumour-type classifier | **NO** |
| BraTS segmentation inference | **NO** |
| `who_grade` implemented | **NO** |
| grade predictions exposed through the API | **NO** |

Research only. The checkpoint's own contract records `research_only: true` and
`not_for_production`, so a later reader loading the file cannot mistake it for a
deployable artefact.

---

## 18. Artefacts

Experiment directory
`/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_resnet18/` (not in Git):

| file | bytes | content |
|---|---:|---|
| `experiment_config.json` | 7,319 | seeds, configurations, channel statistics, ROI contract, versions |
| `training_history.json` | 13,558 | per-epoch loss and patient-level validation metrics, all 3 configurations |
| `best_checkpoint.pth` | 44,798,219 | selected checkpoint with its input contract |
| `validation_predictions.csv` | 86,195 | 1,980 slice-level probabilities |
| `patient_predictions.csv` | 6,673 | 99 patient-level aggregated probabilities |
| `metrics.json` | 18,410 | full metric set with intervals, reference baseline, escalation |
| `calibration.json` | 4,137 | ECE, Brier, reliability, temperature |
| `failure_analysis.json` | 6,352 | the 10 misclassified validation patients |
| `cross_validation.json` | 1,747 | train-only 5-fold sanity check |

Committed JSON mirrors in `docs/`: `grade_resnet18_config.json`,
`grade_resnet18_training_history.json`, `grade_resnet18_metrics.json`,
`grade_resnet18_calibration.json`, `grade_resnet18_failure_analysis.json`. The
45 MB checkpoint and the prediction CSVs stay out of Git — they are binaries and
data.

Code: `training/grade/cnn_data.py`, `training/grade/cnn_model.py`,
`training/grade/resnet18.py`.
Tests: `backend/tests/test_grade_resnet18.py` (69 tests).
Full suite: **743 passed, 3 skipped.**

---

## 19. Recommendation for the next phase

**Do not open the test set on this checkpoint.**

The pre-committed rule says the compartment-free logistic regression survives.
Spending the one-shot test evaluation on a model that lost on validation, and
whose headline number is the maximum of 33 unstable draws, would consume the
frozen split for no information gain.

Two defensible paths, in order of preference:

1. **A new pre-registered CNN experiment** that changes the things §15 identifies
   — a tighter ROI (`context_factor` swept on *train-internal CV*, never on
   validation), multi-seed runs, a held-out calibration split, and checkpoint
   selection on ROC-AUC rather than on a threshold-dependent metric. This is a
   *new* experiment with a *new* pre-registration; it does not revise this one.
2. **Take the compartment-free logistic regression to the test set** as the
   surviving model of the escalation ladder, and treat the CNN as a documented
   negative result.

Path 1 is the better use of the next phase: the 0.92–0.96 ROC-AUC from voxels
and a binary outline says the image contains non-circular grading signal that
this ROI geometry is not letting the network reach.
