# Phase 23 pre-registration — 2-D ResNet-18 for WHO CNS 2021 grade

**Status: written before the first CNN forward pass on validation data.**
Every choice below is fixed by this document. Results are reported in
[`grade_resnet18_results.md`](grade_resnet18_results.md); nothing in this file
is revised after a validation number has been seen. If a choice here turns out
to be wrong, the correct response is a *new* experiment with a new
pre-registration, not an edit to this one.

The purpose of separating this file from the results file is narrow and
specific: Phase 22 established that the headline 0.987 baseline was inflated by
compartment annotations, and that validation-based selection of both a
hyperparameter and a threshold on 99 patients is optimistic. The defence
against repeating that is to write the protocol down first.

---

## 1. Question

> Does an image-based 2-D ResNet-18, given the MRI ROI and a **binary**
> whole-tumour mask but **no grade-defining compartment annotation**, provide
> reproducible patient-level grading signal beyond the non-circular classical
> baseline?

This is a research experiment. Nothing from it is integrated into the served
application, and `who_grade` is not implemented in this phase.

---

## 2. Reference baseline (the escalation bar)

The comparison reference is **not** the 0.987 logistic result. Phase 22
§11.3 showed that two binary compartment-presence flags (`has_enhancing`,
`has_necrosis`) reproduce 0.987 on their own, and that those flags are the
imaging expression of the WHO CNS 2021 grade-4 criteria themselves. A model
given them is partly handed the answer.

The reference is the `compartment_free` ablation:

| quantity | value |
|---|---|
| features | 13, none compartment-dependent |
| model | L2 logistic regression, `C=1.0`, balanced class weights, fitted on train |
| threshold | 0.5 (the value Phase 22's own threshold search selected) |
| validation balanced accuracy | ≈ 0.930 |
| validation ROC-AUC | ≈ 0.940 |

Phase 23 recomputes this configuration from the existing Phase 22 feature
tables **with no re-selection of anything**, purely to obtain the 95 % CI
half-width that the escalation rule needs — Phase 22 reported the ablation as
point estimates only. The configuration is copied, not re-tuned.

This is **reference validation performance on 99 patients**, not proven
achievable performance. Phase 22's own caveats carry forward: selection
optimism, validation/CV rank reversal, small negative class (20 validation
patients), Grade 4 dominance (79/99), and exposure perfectly confounded with
grade.

---

## 3. Escalation rule (unchanged from `grade_training_plan.md` §6)

> A more complex model replaces a simpler one only if its validation balanced
> accuracy exceeds the simpler model's by more than the 95 % CI half-width of
> the simpler model's estimate. **Ties go to the simpler model.**

Applied as: `CNN_BA − compartment_free_BA > half_width(compartment_free_BA)`.

The rule is applied exactly as written, including when it says no. The CNN is
not assumed to win because it "should have the same information available".

---

## 4. Data

Frozen split, unchanged, not regenerated:

* `docs/grade_manifest.csv`, hash
  `5ca48a57c8247d7eecfba6ed5017dd8295055beae0a12050295a11b9a72c4096`
* one **non-follow-up** study per patient (the six `_FU*` studies are never
  read), selected by the already-tested `features.baseline_study_id`
* **train 298 · validation 99 · test 98**

### Test set

Locked. Not loaded, not listed, not inspected, not predicted, not measured.
The ROI cache contains a `test/` directory; the Phase 23 loader refuses the
string `"test"` and reaches it through `features.load_rows`, which raises
`TestSplitAccessError` when asked for it. Reading the frozen manifest's row
*count* to confirm `TEST = 98` is metadata already published in Phase 21B and
is not an inspection of test imaging.

---

## 5. Input representation

The Phase 21B ROI cache is used as-is. No new preprocessing is invented, and
no cropping methodology is changed to improve a validation number.

Cached array per study: `(n_slices, 5, 128, 128)`, `float16`, channels
`[t1c, flair, t2, mask, t1]`.

**Model input is `array[:, :4]` — `[T1c, FLAIR, T2, tumour mask]`, four
channels, in that order.** Channel 4 (`t1`) exists in the cache for analysis
and is **not** given to the network. No MRI modality is silently dropped: T1c,
FLAIR and T2 are all present, and T1's exclusion is the specification from
`grade_task_definition.md`, not an omission.

### Mask rule (the non-circularity guarantee)

The mask channel is `segmentation > 0` — the **union** of every delineated
compartment, a single binary whole-tumour ROI. The cache was written this way
in Phase 21B, before this phase existed.

The network therefore **cannot** receive:

* `has_enhancing`, `has_necrosis`, or any compartment-presence flag
* separate `mask_label_1` / `mask_label_2` / `mask_label_4` channels
* enhancing, necrotic or oedema compartments as distinct inputs
* any scalar feature from the Phase 22 feature table

It receives voxels and one binary ROI. This is what makes the experiment less
circular than the baseline that precedes it, and it is enforced by test.

### ROI geometry (inherited verbatim from Phase 21B)

| choice | value |
|---|---|
| orientation | canonical RAS (`nibabel.as_closest_canonical`) |
| voxel spacing | native 1 mm³ isotropic UCSF-PDGM grid; not resampled |
| slice plane | axial — `mask[:, :, k]`, third axis superior–inferior in RAS |
| tumour centring | one box per **study**: in-plane bounding box of the whole-tumour projection `mask.any(axis=2)`, centred on its centre |
| box shape | squared to `max(height, width)`, scaled by `context_factor = 2.8`, floored at 32 px, clamped to the slice, slid inside the image |
| padding | none: the box is slid inward rather than zero-padded |
| resizing | to 128 × 128; bilinear (`order=1`) for intensities, nearest (`order=0`) for the mask, re-binarised at 0.5 |
| crop consistency | the **same** box for every slice of a patient, so aggregation is over one fixed geometry |

`context_factor = 2.8` is inherited from the released tumour-type classifier's
sweep. It is **not** re-swept here — re-sweeping a preprocessing parameter
against validation performance is precisely what §6 of the phase brief
forbids, and the cache is frozen.

---

## 6. Slice selection

Fixed by Phase 21B and reused unchanged:

* axial slices intersecting the tumour, requiring **≥ 32 tumour voxels** at
  native resolution
* at most **20 slices per study**, chosen by `np.linspace` over the qualifying
  indices and sorted — deterministic, no RNG, no dependence on sort stability
* observed: 499/501 studies yield 20 slices, one yields 13, one yields 10

This threshold was set before Phase 22 and is not tuned against Phase 23
validation performance. A secondary guard rejects any cached slice whose
128 × 128 mask channel is empty; it is expected to be inert and its trigger
count is reported.

Every slice of a patient stays in that patient's split. The unit of model
development is the **patient**, never the slice.

---

## 7. Normalisation

Per-crop, per-modality, subject-relative, already baked into the cache:
percentile clip at 0.5 / 99.5 then min–max to [0, 1]. **No population
statistic is used at extraction time**, so no train/val/test pooling is
possible there.

One train-fitted statistic is added for the network: per-channel mean and
standard deviation over **all training slices only**, applied unchanged to
validation.

* channels 0–2 (T1c, FLAIR, T2): `x ← (x − mean_c) / std_c`
* channel 3 (mask): left as `{0, 1}`. It is a label, not an intensity;
  standardising it would give "no tumour here" a nonzero value.

The statistics are computed once, written into `experiment_config.json`, and
never recomputed from validation data.

---

## 8. 2-D representation and patient aggregation

Slices are training samples; **patients are observations**.

* **Aggregation (fixed now, primary):** the patient's probability is the
  **arithmetic mean of the sigmoid outputs over that patient's cached
  tumour-containing slices**.
* Median and max aggregation are computed as *diagnostics only*. They are
  reported, and they are used for **no** selection, no checkpoint choice and no
  headline number. The primary is the mean, chosen before any result existed.
* Every headline metric is patient-level. Slice-level accuracy is reported only
  as a labelled diagnostic.
* Bootstrap resampling unit is the **patient**. Slices are never bootstrapped.

---

## 9. Architecture

`torchvision.models.resnet18`, ImageNet `IMAGENET1K_V1` initialisation,
11,689,512 parameters in the stock 1000-class form.

Two modifications:

1. **`fc` → `Linear(512, 1)`** — one logit, `BCEWithLogitsLoss`, sigmoid at
   inference.
2. **`conv1` → 4 input channels.** The pretrained kernel is `(64, 3, 7, 7)`.
   The exact, pre-registered adaptation rule:

   ```text
   W_new[:, 0:3] = W_pretrained          # T1c ← R, FLAIR ← G, T2 ← B
   W_new[:, 3]   = W_pretrained.mean(1)  # mask ← mean of the RGB kernels
   W_new        *= 3 / 4                 # rescale all four channels
   ```

   The mean-kernel initialisation gives the new mask channel the pretrained
   filters' spatial structure (edges, blobs) rather than noise. The `3/4`
   rescale keeps the total weight magnitude entering `bn1` equal to what the
   pretrained `bn1` running statistics were estimated under, so the first
   batch-norm is not handed activations 4/3 too large.

   No modality is duplicated; no modality is discarded.

---

## 10. Training configuration

Deterministic seed **20240517** (the project-wide grade seed) for weight
initialisation, shuffling and augmentation.

Fixed for every configuration:

| item | value |
|---|---|
| optimiser | AdamW, `betas=(0.9, 0.999)` |
| weight decay | 1e-4 |
| batch size | 32 slices |
| max epochs | 25 |
| scheduler | cosine annealing, `T_max = 25`, `eta_min = 0` |
| gradient clipping | global norm 1.0 |
| loss | `BCEWithLogitsLoss(pos_weight = n_neg_train_slices / n_pos_train_slices)` |
| class imbalance | handled by that `pos_weight` alone; no resampling |
| early stopping | patience 6 epochs on patient-level validation balanced accuracy at threshold 0.5 |
| device | Apple MPS, float32, no autocast |
| dataloader workers | 0 (determinism over speed) |

### The entire search space — three configurations, no more

Ordered by increasing capacity. This order is the tie-break order.

| # | name | trainable | learning rate |
|---|---|---|---|
| 1 | `frozen_trunk` | `conv1`, `bn1`, `layer4`, `fc` | 3e-4 |
| 2 | `full_lr1e-4` | all | 1e-4 |
| 3 | `full_lr3e-4` | all | 3e-4 |

`conv1` is trainable in every configuration because its mask kernel is newly
initialised and has no pretrained value to preserve.

No other hyperparameter is searched. There is no second pass, no
learning-rate finder, and no configuration added after seeing a result.

### Decision threshold

**Fixed at 0.5. Not tuned.**

Phase 22 tuned its threshold on validation and documented that as a source of
optimism. The CNN does not get that advantage. 0.5 is also the threshold
Phase 22's own search selected for `compartment_free`, so the comparison is
like-for-like. A validation-tuned threshold is reported as a clearly labelled
secondary sensitivity analysis and is used for nothing.

---

## 11. Augmentation — training split only

Validation preprocessing is deterministic: no augmentation, no randomness, no
test-time averaging beyond the fixed slice set.

Applied per training sample, from a generator seeded by
`(seed, epoch, sample_index)`:

| transform | range |
|---|---|
| rotation | ± 10° |
| translation | ± 8 % of the ROI side, each axis |
| scale | × [0.90, 1.10] |
| intensity gain | × [0.95, 1.05], MRI channels only |
| intensity offset | + [−0.05, 0.05], MRI channels only |

One affine transform is sampled per sample and applied identically to all four
channels — bilinear for the MRI channels, nearest for the mask, which is then
re-binarised at 0.5. Regions outside the source are zero.

**Deliberately excluded: left–right flipping.** A mirrored brain is not a
physically realisable acquisition, and laterality is genuine anatomical
information in this cohort. No elastic deformation, no cutout, no noise
injection, no gamma shifts large enough to change apparent enhancement — an
augmentation that alters how enhancing tissue *looks* would corrupt the very
cue this experiment is testing for.

---

## 12. Metrics

Primary: **patient-level balanced accuracy.**

Also reported, all patient-level: sensitivity (grade-4 recall), specificity
(grade-2/3 recall), precision, NPV, F1, ROC-AUC, PR-AUC, accuracy, confusion
matrix.

Confidence intervals use Phase 22's methodology unchanged
(`training/grade/metrics.py`):

* proportions (accuracy, sensitivity, specificity, precision, NPV) → **Wilson**
  score interval, 95 %
* balanced accuracy, F1, ROC-AUC, PR-AUC → **patient-level percentile
  bootstrap**, 2000 samples, seed 20240517, 95 %; single-class resamples are
  skipped **and counted**

---

## 13. Checkpoint selection rule

Validation only. The test set is not consulted, directly or indirectly.

1. **Within a configuration:** the epoch with the highest patient-level
   validation balanced accuracy at threshold 0.5. Ties → the **earliest**
   epoch.
2. **Across configurations:** the highest such value. If two configurations
   are within **0.010** balanced accuracy of each other, the **earlier**
   configuration in §10's order wins — the simpler model, not the more
   favourable fluctuation.
3. The applied comparison is written into the artefacts, so the rule can be
   checked against what actually happened.

---

## 14. Calibration — measured after the checkpoint is frozen

* Uncalibrated patient-level probabilities: **ECE** (10 equal-width bins),
  **Brier score**, reliability bins.
* Temperature scaling: a single scalar `T` fitted by NLL minimisation on
  **train** patient-level aggregated probabilities produced by the frozen
  checkpoint, then applied unchanged to validation. Validation is never used to
  fit `T`. The test set is never used to fit anything.
* Headline probabilities are reported as **uncalibrated**; the temperature-scaled
  version is a labelled secondary.

---

## 15. Train-only cross-validation sanity check

Run **after** the train/validation experiment is frozen, and kept strictly
separate from it.

* 5-fold `StratifiedKFold` over the **298 training patients only**, seed
  20240517, split at patient level.
* The selected configuration, trained for the **fixed** number of epochs chosen
  in the primary experiment. No early stopping inside folds — that would tune on
  the held-out fold.
* Threshold fixed at 0.5. Aggregation mean, as pre-registered.
* Purpose: stability. Results **cannot** and do not feed back into the primary
  experiment.

---

## 16. Exposure analysis

Audited state: 260 exposed / 235 unexposed, and **all 260 exposed patients are
grade 4**. Exposure is perfectly collinear with the target.

Validation: 54 exposed, 45 unexposed. The exposed stratum contains only grade-4
patients, so a balanced accuracy for it has no second class to average over and
is **not** reported as if it were meaningful. The unexposed stratum is described
separately and **does not** demonstrate generalisation. No exposure-stratified
result is interpreted causally.

---

## 17. Failure analysis

After the checkpoint is frozen, every misclassified validation patient is
recorded with: `patient_id`, `study_id`, true grade (original WHO and binary),
predicted grade, patient probability, number of slices, ROI size (tumour voxels
and box side), mean mask fraction, exposure status.

Patterns examined: small tumours, low enhancement, borderline probability,
unusual geometry, segmentation or preprocessing problems.

**If any error-driven change is made to the model, it starts a new experiment
with a new pre-registration.** The frozen evaluation is not re-run and called
unbiased after the errors have been read.

---

## 18. Out of scope for this phase

* **External validation.** BraTS-TCGA is not touched. It comes after the
  architecture, preprocessing and checkpoint are frozen and the internal test
  evaluation is complete.
* **Test evaluation.** A separate, later step.
* **Production.** `backend/`, `frontend/`, `models/best_model.pth`, the
  tumour-type classifier and the BraTS segmentation path are not modified. No
  `who_grade` field, no API exposure.

---

## 19. Artefacts

Experiment directory (outside Git):
`/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_resnet18/`

```text
experiment_config.json      seeds, configurations, channel statistics, versions
training_history.json       per-epoch loss and patient-level validation metrics
best_checkpoint.pth         the selected checkpoint and its contract
validation_predictions.csv  slice-level probabilities
patient_predictions.csv     patient-level aggregated probabilities
metrics.json                the full metric set with intervals
calibration.json            ECE, Brier, reliability, temperature
failure_analysis.json       misclassified validation patients
cross_validation.json       train-only 5-fold sanity check
```

Small JSON mirrors are committed under `docs/grade_resnet18_*.json`. The
checkpoint, the prediction CSVs and the ROI cache stay out of Git.
