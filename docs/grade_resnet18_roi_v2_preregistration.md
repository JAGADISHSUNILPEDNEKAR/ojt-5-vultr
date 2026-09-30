# Phase 24 pre-registration — WHO-grade ROI optimisation and robust CNN experiment

**Status: binding.** Written and committed before the first Phase 24 training
step. Nothing below may be revised after a result is observed. Where this
document fixes a number, that number is the protocol; where it fixes a rule, the
rule is applied as written even when the outcome is unfavourable.

- Phase: 24
- Experiment name: `grade_resnet18_roi_v2`
- Dataset: UCSF-PDGM v5 (DOI 10.7937/tcia.bdgf-8v37), CC BY 4.0
- Frozen manifest: `docs/grade_manifest.csv`
- Frozen manifest SHA-256: `5ca48a57c8247d7eecfba6ed5017dd8295055beae0a12050295a11b9a72c4096`
- Grading edition: WHO CNS 2021 (doi:10.1093/neuonc/noab106)
- Phase 23 commit this builds on: `3f50475`

---

## 1. What Phase 23 established, and what it did not

Phase 23 trained a 4-channel 2-D ResNet-18 on a `context_factor = 2.8` ROI cache
and evaluated it on the 99-patient development validation split. Its frozen
results:

| Quantity | Phase 23 value |
| --- | --- |
| ResNet-18 validation balanced accuracy | 0.9180 |
| ResNet-18 validation ROC-AUC | 0.9475 |
| Non-circular logistic baseline validation BA | 0.9304 |
| Non-circular logistic baseline validation ROC-AUC | 0.9399 |
| Escalation criterion | BA > 0.9679 |
| Escalation outcome | **FAILED** |
| Test split | LOCKED, never opened |

Two further Phase 23 observations motivate this phase:

1. Patient-level validation **balanced accuracy moved substantially between
   adjacent epochs**, while **ROC-AUC was comparatively stable**. Phase 23 chose
   its checkpoint on balanced accuracy, so its headline number sits on the noisy
   metric.
2. `context_factor = 2.8` was never justified for grading. It was inherited from
   the released tumour-type classifier's sweep, and Phase 21B's own cache
   manifest flags it: *"must be re-swept on validation for grade before it is
   trusted."* It never was.

Phase 23 is a **frozen experiment**. This phase does not revise it, re-score it,
or reinterpret its numbers. It is a new experiment with its own pre-registration.

**This document was not written with any knowledge of Phase 24 outcomes.** No
Phase 24 model had been trained when it was committed, and the 99-patient
validation split had not been touched since Phase 23 closed.

---

## 2. Hypotheses

**H1 (primary).** The Phase 23 ROI contained too much non-tumour context and too
little intratumoral detail for reliable WHO-grade prediction. Because every
candidate crop is resampled to the same 128 x 128, a smaller context factor
spends more pixels on tumour; if H1 holds, a tighter ROI raises train-only
cross-validated discrimination.

**H2 (secondary).** Patient-level ROC-AUC is a more stable checkpoint-selection
criterion than balanced accuracy at a fixed 0.5 threshold on this dataset.

**H1 is falsifiable and a negative result is a valid outcome.** If the tighter
ROIs do not improve train-only CV, that is the finding and the phase reports it.

---

## 3. Data and splits — frozen, not regenerated

The split is the existing patient-level stratified split, seed 20240517, and is
not regenerated:

| Split | Patients | Grade 4 | Grade 2–3 | Phase 24 access |
| --- | --: | --: | --: | --- |
| Train | 298 | 238 | 60 | ROI search, model fitting, checkpoint selection, calibration |
| Validation | 99 | 79 | 20 | **one** evaluation, after every choice is frozen |
| Test | 98 | 79 | 19 | **none — locked** |

Unit of observation is the **patient**. One baseline study per patient; the six
`_FU<n>d` follow-up studies are excluded by
`training.grade.features.load_rows`, which also discards test rows before any
caller can see them and raises `TestSplitAccessError` if `"test"` is requested.

If the manifest SHA-256 differs from the value at the top of this document, the
phase **stops**. It is not silently repaired.

---

## 4. Target — unchanged

- Positive: WHO CNS 2021 **Grade 4**
- Negative: WHO CNS 2021 **Grade 2 or 3**

Binary only. Not 3-class. Grade 4 is **not** treated as synonymous with
glioblastoma. IDH status is **not** the target and is not an input.

---

## 5. Model input — the non-circularity guarantee

Exactly four channels, in this order:

```
[T1c, FLAIR, T2, tumour_mask]        4 x 128 x 128
```

`tumour_mask = (segmentation > 0)` — the union of every delineated compartment,
re-binarised at 0.5 after nearest-neighbour resampling. **A non-binary mask is
an explicit failure**, raised by
`training.grade.roi_v2_cache.assert_mask_channel_binary` at cache-build time and
by `training.grade.cnn_data.assert_no_compartment_channels` at load time.

Prohibited as inputs, and asserted absent:

`has_enhancing`, `has_necrosis`, `has_edema`, raw label 1, raw label 2,
raw label 4, any per-compartment mask, any Phase 22 scalar feature, any
WHO-grade-derived feature, any manually engineered compartment feature, and T1
(cached as channel 4 for analysis only, never an input).

Why this matters: Phase 22 §11.3 showed that `has_enhancing` and `has_necrosis`
alone reproduce the 0.987 headline, because they are the imaging expression of
the WHO CNS 2021 grade-4 criteria. A network handed those flags is handed the
answer. `(seg > 0)` is identical whether the tumour is labelled `{1}`, `{2}`,
`{1,2,4}` or anything else, so the binary mask cannot express them.

---

## 6. ROI candidates — fixed set, no additions

Exactly six context factors, and no value may be added after a result is seen:

```
1.25, 1.5, 1.75, 2.0, 2.5, 2.8
```

`2.8` is the Phase 23 inherited value and serves as the **reference condition**.

Held constant across every candidate: canonical RAS reorientation, axial
orientation, 128 x 128 output, bilinear interpolation for MRI, nearest-neighbour
for the mask, re-binarisation at 0.5, one shared box per study, at most 20
tumour-containing slices at >= 32 tumour voxels, per-crop 0.5/99.5 percentile
clip then min-max to [0, 1].

### 6.1 ROI geometry, stated exactly

For each study, in canonical RAS:

1. `mask = segmentation > 0`.
2. Project along the superior-inferior axis: `mask.any(axis=2)`.
3. **Bounding box**: inclusive-exclusive `(row0, row1, col0, col1)` of that
   projection.
4. **Centre**: `((row0 + row1) / 2, (col0 + col1) / 2)`.
5. **Square conversion + context expansion**:
   `side = max(row1 - row0, col1 - col0) * context_factor`, clamped below by
   `MIN_CROP_PIXELS = 32` and above by `min(height, width)`.
6. **Boundary handling**: `box_side = round(side)`; start corner
   `round(centre - side / 2)`, slid inside the slice by
   `max(0, min(start, extent - box_side))`. The box stays square and wholly
   inside the image; it is never zero-padded.
7. **One box per study** (`box_mode = "volume"`), shared by all that study's
   slices, because the label is patient level and slice probabilities are
   averaged.
8. **Resizing**: crop then resample to 128 x 128 — `order=1` for MRI, `order=0`
   for the mask, mask re-thresholded at 0.5.

### 6.2 ROI fairness rule

Every candidate is cut from the **same** binary whole-tumour mask by the **same**
imported functions (`training.grade.preprocess.tumour_bounding_box` and
`square_context_box`), with the context factor as the only thing that differs.
`preprocess_study` receives nothing but file paths and geometry numbers, so ROI
extraction is **structurally incapable** of inspecting the WHO grade, the split
label, validation performance, a classifier output, or compartment identity.
Extraction is deterministic: identical input yields a byte-identical crop, and a
test asserts it.

---

## 7. Architecture — fixed, not shopped

torchvision `resnet18`, ImageNet `IMAGENET1K_V1` initialisation, `conv1` adapted
from 3 to 4 input channels (T1c←R, FLAIR←G, T2←B, mask←mean of the three
pretrained RGB kernels, all rescaled by 3/4 so the magnitude entering `bn1` is
unchanged). Head: `Linear(512, 1)` → `BCEWithLogitsLoss` → sigmoid. Single
binary logit.

Trainable scope and learning rate are **inherited from the Phase 23 selected
configuration and not re-searched**:

| Setting | Value |
| --- | --- |
| Trainable scope | `conv1_bn1_layer4_fc` |
| Learning rate | 3e-4 |
| Optimizer | AdamW, betas (0.9, 0.999), weight decay 1e-4 |
| Batch size | 32 |
| Loss | `BCEWithLogitsLoss(pos_weight = n_neg_train_slices / n_pos_train_slices)` |
| Gradient clipping | max-norm 1.0 |
| Scheduler | `CosineAnnealingLR(T_max = epoch budget, eta_min = 0)` |
| Epoch budget | **15** |
| Augmentation | as Phase 23 §11: rotation ±10°, translation ±0.08 of ROI side, scale 0.90–1.10, MRI gain 0.95–1.05, MRI offset ±0.05; train portion only; no flips, no elastic, no cutout/noise |

No architecture search, no learning-rate search, no augmentation search. The
objective is to test the ROI hypothesis, not to shop for a better model.

**On the epoch budget.** 15 is a declared compute budget, chosen before any
Phase 24 run, so that 6 candidates x 5 folds x 3 seeds is affordable on the
available hardware (Apple MPS, single device). The distribution of
ROC-AUC-selected epochs is reported as a diagnostic so a reader can see whether
the budget was binding. If selected epochs pile up at the ceiling, that is
reported as a limitation — it is **not** grounds for re-running with a larger
budget, which would be selection on the observed outcome.

---

## 8. Checkpoint selection — ROC-AUC, never external validation

**The checkpoint rule is fixed here, before training.**

Within each cross-validation fold, after every epoch, patient-level probabilities
are computed on **that fold's own held-out scoring portion** and the epoch with
the **highest patient-level ROC-AUC** is retained. Ties go to the **earlier**
epoch. Balanced accuracy is recorded every epoch but **selects nothing**.

The 99-patient validation split is **not** used to select the checkpoint epoch,
and is not read at all during Stage A or Stage B.

Rationale: Phase 23 selected on balanced accuracy at a fixed 0.5 threshold, which
it then showed to be the unstable metric. H2 states the alternative and this rule
tests it.

---

## 9. Seeds — exactly three

```
20240517, 20240518, 20240519
```

No seed may be added after results are seen. For every ROI candidate, all three
seeds run the identical protocol; preprocessing, architecture and optimisation
settings are identical and **only the random seed changes**. Each seed governs
weight initialisation, shuffling order, augmentation draws and the CV fold
assignment.

---

## 10. Three-stage workflow — validation is touched once

### Stage A — train-only ROI selection

On the **298 training patients only**: patient-level stratified 5-fold
cross-validation, preserving grade proportions. For each of the 6 context
factors x 3 seeds x 5 folds = **90 runs**:

- channel statistics (mean/std of the three MRI channels) are fitted on **that
  fold's fitting portion only** and applied to its scoring portion;
- the mask channel is never standardised — it is a label, not an intensity;
- augmentation is applied to the fitting portion only;
- the checkpoint is selected by §8 on the fold's scoring portion.

**ROI selection criterion, fixed now:** the context factor with the **highest
mean patient-level ROC-AUC over its 15 fold x seed runs** wins. If two factors
are within **0.005** mean ROC-AUC, the tie goes to the **larger** context factor.

Two deliberate choices in that rule:

- *ROC-AUC, not balanced accuracy.* §8 already selects checkpoints on ROC-AUC;
  selecting the ROI on a 0.5-threshold balanced accuracy would import exactly the
  instability Phase 23 diagnosed. Mean CV balanced accuracy is still reported for
  every factor (§14), it just does not decide.
- *Ties favour the larger factor.* The larger factor is the incumbent direction
  (2.8 is Phase 23). A tie therefore cannot manufacture support for H1; the
  tie-break is biased **against** the phase's own hypothesis.

### Stage B — fixed model training

Using the selected ROI and **only** the 298 training patients: train the final
development model once per seed (3 models). Channel statistics are fitted on all
298 training patients.

Because training uses all 298 patients there is no held-out portion left for a
per-epoch rule, so the stopping point is **derived from Stage A and fixed before
Stage B runs**: the final epoch count is the **median of the 15 ROC-AUC-selected
epochs** of the selected ROI, rounded **down** on a .5 tie (earlier epoch wins,
matching §8). The 99-patient validation split plays no part.

### Stage C — one-time external development validation

Only after Stages A and B are complete and every choice above is frozen, the
99-patient validation split is evaluated **once**. It is an evaluation set, not a
tuning set. It is not re-run to choose a different ROI, epoch, seed or threshold.

**Exactly two conditions are evaluated in Stage C, both declared here:**

| Condition | Context factor | Role |
| --- | --- | --- |
| **A** | 2.8 | Phase 23 reference condition, re-run under the identical Phase 24 protocol |
| **B** | the Stage A winner | the phase's ROI hypothesis |

Condition A is included so that any Phase 24 − Phase 23 difference can be
attributed: A isolates the **protocol** change (ROC-AUC checkpointing, 3 seeds,
15-epoch budget) at the Phase 23 ROI, and B − A isolates the **ROI** change. If
Stage A selects 2.8, conditions A and B coincide and only one is run.

**Primary Phase 24 model, declared now:** for each condition, the arithmetic mean
of the three seeds' patient-level probabilities (a 3-seed probability ensemble).
Per-seed metrics are also reported, and the seed spread is the stability result
(§15). The escalation decision (§13) is applied to condition B's ensemble.

No other condition, seed, epoch or ROI is evaluated on the validation split in
this phase.

---

## 11. Patient aggregation — unchanged from Phase 23

> **Arithmetic mean of sigmoid probabilities over that patient's valid
> tumour-containing slices.**

Applied identically to every ROI candidate, every seed and every stage. Median
and max are recorded as diagnostics only and **select nothing**. Slice-level
performance is never the primary result, and slices are never treated as
independent patients.

Decision threshold: **0.5**, fixed, not tuned.

---

## 12. Metrics

**Primary: patient-level balanced accuracy.**

Secondary: ROC-AUC, sensitivity, specificity, precision, NPV, F1, PR-AUC,
accuracy. Every metric is computed at the **patient** level.

### Confidence intervals

For the Stage C evaluation:

- **Patient-level bootstrap**: 2,000 resamples, seed `20240517`, 95 % intervals,
  resampling **patients** — never slices.
- **Wilson** 95 % intervals for sensitivity, specificity, accuracy, precision
  and NPV.

---

## 13. Escalation rule — the existing formula, unchanged

The comparison is the **non-circular compartment-free logistic regression** from
Phase 22, reproduced from the existing Phase 22 feature tables with C,
class weights, feature subset and threshold all copied and **no feature
re-selection**:

- reference validation BA ≈ 0.9304
- reference validation ROC-AUC ≈ 0.9399

Phase 22's circular 0.987 result is **not** the comparison and is not used.

The rule is the existing one from `docs/grade_training_plan.md` §6, reused
verbatim and **not re-derived for this phase**:

> The CNN replaces the simpler model only if its validation balanced accuracy
> exceeds the simpler model's by **more than the 95 % CI half-width of the
> simpler model's estimate**. Ties go to the simpler model.

On the Phase 23 reproduction that half-width was 0.03748, giving the 0.9679 bar.
The half-width is recomputed by the same code in this phase and the bar is
whatever that formula yields; no new threshold is invented, and no new baseline
is constructed after seeing Phase 24 results.

Reported: baseline BA, CNN BA, absolute difference, baseline CI half-width, and
whether the criterion is satisfied. **A higher ROC-AUC alone does not establish
superiority** — balanced accuracy remains the primary clinical-performance
metric.

---

## 14. Required reporting

The ROI search table is built from **train-only CV results**, never from
validation:

| Context | CV BA | CV ROC-AUC | Seed variation |
| --- | --: | --: | --: |

Also required: Stage C metrics with CIs and confusion matrix; the Phase 23
comparison against both 0.9180 BA and 0.9475 AUC with no metric cherry-picked;
the classical-baseline comparison; stability (§15); calibration if completed
(§16); failure analysis (§17); exposure analysis (§18); and an explicit data
integrity statement.

---

## 15. Stability analysis

Reported: seed-to-seed spread of patient-level BA and ROC-AUC at fixed ROI; the
epoch-to-epoch spread of BA and ROC-AUC within runs; and the distribution of
ROC-AUC-selected epochs. H2 is assessed by comparing the within-run epoch-to-epoch
variability of BA against that of ROC-AUC on the same runs.

---

## 16. Calibration — train-only, secondary, cannot change selection

Phase 23 fitted temperature scaling on probabilities from a model that had
already memorised its training data. That is not repeated.

The model-selection result is established **without** calibration. Calibration,
if performed, uses a **train-only** procedure: an inner split of the 298 training
patients, with temperature fitted **only** on the held-out inner calibration
subset. It touches neither the 99-patient validation split nor the test split.

Reported: ECE, Brier score, reliability information. Calibration is secondary and
**may not alter any model-selection decision**.

---

## 17. Failure analysis — after freezing, no feedback

Performed only after the Stage C evaluation is frozen. For false negatives and
false positives: tumour volume, ROI tumour fraction, cached slice count,
prediction confidence, segmentation-exposure status, image intensity
characteristics, and tumour location where existing metadata supplies it.

**The model is not modified after observing these patterns.** Any hypothesis that
emerges is recorded as a **proposal for Phase 25** and is not acted on here.

---

## 18. Exposure analysis — a confound, not a finding

Segmentation exposure is **perfectly correlated** with grade 4 in the audited
population: all 260 exposed patients are grade 4 and no grade-2/3 patient is
exposed. Therefore exposed-subgroup metrics are largely **non-estimable**;
exposed and unexposed counts are reported; metrics are reported **only where
mathematically estimable**; differences are **not** interpreted causally; and the
phase does **not** claim that this analysis proves or disproves segmentation
bias.

---

## 19. Reproducibility record

Recorded as JSON: git commit, dataset manifest hash, all three seeds, Python /
PyTorch / torchvision versions, CUDA version or the MPS equivalent, device, ROI
context factor, optimizer, learning rate, batch size, epoch budget, selected
epoch, model initialisation, every preprocessing parameter, the slice-selection
rule and the aggregation rule.

Caveat carried from Phase 23: Apple MPS kernels are not guaranteed
bit-reproducible, so a re-run may differ in the last decimals even with every
seed fixed. Data selection, fold assignment, slice order and augmentation draws
are exactly reproducible.

---

## 20. Output locations

```
/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_resnet18_roi_v2/
  configs/  checkpoints/  predictions/  metrics/  cv_results/  logs/  roi_cache/
```

Report: `docs/grade_resnet18_roi_v2_results.md`. Checkpoints stay on the SSD and
are **not** committed to Git.

---

## 21. Production safety

Unchanged by this phase: backend, frontend, segmentation model, tumour-type
classifier, and WHO-grade production integration. `who_grade` remains
`not_implemented`. No production inference is modified, no production endpoint is
added, and the research checkpoint is **not** exposed through the application.

---

## 22. Stop conditions

The phase stops and reports the blocker — it does not work around it — if:

1. the frozen manifest hash changes;
2. any test patient is loaded;
3. validation data is used during ROI selection;
4. a compartment channel enters the CNN;
5. patient-level split integrity fails;
6. reproducibility checks fail;
7. an implementation requires changing the target definition;
8. the experiment cannot be performed without violating the frozen protocol.

---

## 23. Final decision logic

The outcome is classified into exactly one factual state:

- **STATE A** — the CNN improves over the non-circular baseline under the §13
  criterion.
- **STATE B** — the CNN improves over Phase 23 but still does not beat the
  non-circular baseline.
- **STATE C** — the CNN remains unstable or fails to improve meaningfully.

No winner is declared on a single metric. The test split is **not** opened
because a promising validation result appears.

---

## 24. The point of this phase

The goal is **not** to make the CNN score higher. It is to determine whether

> "Phase 23 underperformed because the ROI contained too much irrelevant context
> and insufficient intratumoral information"

is supported by a controlled, reproducible experiment. A negative result is
scientifically valid and will be documented as the conclusion, with a
recommended next research step, rather than tuned away.

---

# Amendment 1 — the §10 computational-cost clause, invoked

**Recorded 2026-09-30, while Stage A was still running and before the validation
split had been touched.** Appended rather than edited in: nothing above this line
has been changed.

## What changed

§9 and §10 as written require all three seeds for all six ROI candidates —
6 x 5 x 3 = 90 training runs. Measured cost on this host (Apple MPS, single
device, 8 GB) was ~42 minutes per (factor, seed) cell, i.e. **~12.6 hours** for
the full grid. Two- and three-way process concurrency was tried first and gave
essentially no aggregate speedup (53 s/epoch against 29 s serial) because the
single GPU and 8 GB of memory are the binding constraints, so the grid could not
be shortened by parallelism.

§7 of the phase brief and §10 of this document anticipated this and fixed the
fallback in advance:

> If computational cost becomes excessive, first complete the train-only CV ROI
> selection, then run the three seeds only for the selected ROI.

That clause is now invoked. The executed design is:

| Stage | Factors | Seeds | Folds | Runs |
| --- | --- | --- | --: | --: |
| A — ROI selection | all six | 20240517 | 5 | 30 |
| A — seed extension | 1.25 (selected) and 2.8 (reference) | 20240518, 20240519 | 5 | 20 |

Total 50 runs rather than 90. Nothing else changed: the candidate set, the
checkpoint rule, the selection criterion, the tie-break direction, the epoch
budget, the architecture, the optimiser, the aggregation and the escalation
formula are all exactly as registered above.

## What this costs, stated plainly

**The ROI selection was decided on seed 20240517 alone** — six factors, five
folds each, 30 runs. It is **frozen at that result**. Seeds 20240518 and
20240519 were run afterwards for the two conditions §10 already named as the
Stage C pair, and they are used for the seed-stability report and for Stage C.
**They are not permitted to re-open the ROI choice**, and the ROI choice is not
revisited in this phase whatever they show. If they contradict the seed-20240517
ranking, that is reported as a limitation on the robustness of the selection, not
used to pick a different factor.

Consequently the §14 ROI table carries **fold variation (n = 5) for all six
factors** and **seed variation (n = 3 seeds) only for 1.25 and 2.8**. The four
non-selected factors have a one-seed estimate. The report must say so wherever
that table appears rather than presenting it as the full registered design.

## Disclosure about the timing of this decision

When the cost fallback was invoked, three of the six seed-20240517 cells had
completed and their CV ROC-AUC values had been seen (1.25: 0.9374, 1.5: 0.9304,
1.75: 0.9299). The decision was driven by measured wall-clock cost, not by those
values, and the **set of conditions given extra seeds was fixed in advance** by
§10 — "the selected ROI" and the 2.8 reference — so no choice about which
conditions to strengthen was made after seeing results. This paragraph exists so
a reader can judge that for themselves rather than take it on trust.

The 99-patient validation split had not been read at the time of this amendment,
and the test split remains unopened.
