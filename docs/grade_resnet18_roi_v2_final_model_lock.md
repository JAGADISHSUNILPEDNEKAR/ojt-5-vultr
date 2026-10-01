# Phase 24 — FINAL MODEL LOCK

**Status: frozen. The test split has NOT been opened.**

This document fixes the single model that the one-time Phase 24 test evaluation
will score. Every value below is an output of the completed Stage A train-only
cross-validation or a clause of the pre-registration. Nothing here was chosen to
improve a result, and nothing here may be changed after the test split is read.

- Phase: 24, experiment `grade_resnet18_roi_v2`
- Dataset: UCSF-PDGM v5 (DOI 10.7937/tcia.bdgf-8v37), CC BY 4.0
- Grading edition: WHO CNS 2021 (doi:10.1093/neuonc/noab106)
- Locked: 2026-10-01

---

## 1. ROI

| Quantity | Value |
| --- | --- |
| `context_factor` | **1.75** |
| Mean train-only CV ROC-AUC | **0.9367** (15 fold x seed runs) |
| Selection rule | highest mean patient-level ROC-AUC over the 15 fold x seed runs of each candidate (pre-registration §10) |
| Tie tolerance | 0.005, ties to the **larger** factor |
| Selected by tie-break? | **No** — selected outright |
| Decided using | the 298 training patients only |

The margin to the runner-up is 0.0057 (1.75 at 0.9367 against 1.25 at 0.9310),
which is outside the 0.005 tie tolerance, so the tie-break never engaged.

## 2. Checkpoint epoch

| Quantity | Value |
| --- | --- |
| Final `epoch` | **8** |
| Rule | median of the selected ROI's 15 ROC-AUC-selected Stage A epochs, rounded **down** on a .5 tie (pre-registration §10, Stage B) |
| The 15 selected epochs | 1, 1, 2, 2, 3, 5, 6, 8, 8, 9, 10, 10, 10, 13, 13 |
| Median | 8.0 |

**The learning-rate schedule keeps `T_max = 15`, not 8.** Stage B stops early on
the Stage A schedule rather than annealing to zero across 8 epochs, per commit
`a7185cc`; otherwise "train for the epoch Stage A chose" would not reproduce
what Stage A chose.

## 3. Model architecture

torchvision `resnet18`, ImageNet `IMAGENET1K_V1` initialisation. `conv1` adapted
from 3 to 4 input channels (T1c←R, FLAIR←G, T2←B, mask←mean of the three
pretrained RGB kernels, all rescaled by 3/4 so the magnitude entering `bn1` is
unchanged). Head `Linear(512, 1)` → `BCEWithLogitsLoss` → sigmoid; one binary
logit. Trainable scope `conv1_bn1_layer4_fc`. No architecture search was
performed in this phase.

## 4. Input channels

```
[T1c, FLAIR, T2, tumour_mask]        4 x 128 x 128
```

`tumour_mask = (segmentation > 0)` — the union of every delineated compartment,
re-binarised at 0.5 after nearest-neighbour resampling. T1 is cached as a fifth
channel for analysis and is **never** a model input.

Prohibited and asserted absent: `has_enhancing`, `has_necrosis`, `has_edema`,
raw labels 1/2/4, any per-compartment mask, any Phase 22 scalar feature, any
WHO-grade-derived feature. A non-binary mask is an explicit failure at both
cache-build and load time.

## 5. Preprocessing

| Parameter | Value |
| --- | --- |
| Reorientation | `nibabel.as_closest_canonical` (RAS), axial |
| Bounding box | inclusive-exclusive box of `mask.any(axis=2)` |
| Box | square, `side = max(rows, cols) * 1.75`, clamped to `[32, min(H, W)]`, slid wholly inside the slice, never zero-padded |
| Box mode | `volume` — one box per study, shared by all its slices |
| Output size | 128 x 128 |
| MRI interpolation | bilinear (`scipy.ndimage.zoom`, order 1) |
| Mask interpolation | nearest (order 0), re-binarised at 0.5 |
| Slice selection | tumour-containing slices with >= 32 tumour voxels, at most 20 per study |
| Normalisation | per-crop clip to the 0.5 / 99.5 percentiles, then min-max to [0, 1], per modality |
| Mask channel | never standardised — it is a label, not an intensity |
| Channel statistics | mean/std fitted on the **298 training patients only** |

## 6. Training configuration

| Setting | Value |
| --- | --- |
| Optimizer | AdamW, betas (0.9, 0.999), weight decay 1e-4 |
| Learning rate | 3e-4 |
| Batch size | 32 |
| Loss | `BCEWithLogitsLoss(pos_weight = n_neg_train_slices / n_pos_train_slices)` |
| Gradient clipping | max-norm 1.0 |
| Scheduler | `CosineAnnealingLR(T_max = 15, eta_min = 0)`, stopped early at epoch 8 |
| Epochs | 8 |
| Seeds | 20240517, 20240518, 20240519 |
| Augmentation | rotation ±10°, translation ±0.08 of ROI side, scale 0.90–1.10, MRI gain 0.95–1.05, MRI offset ±0.05; fitting portion only; no flips, elastic, cutout or noise |
| Fitting data | all 298 training patients |
| Primary model | arithmetic mean of the three seeds' patient probabilities |
| Patient aggregation | mean of sigmoid probabilities over the patient's valid slices |
| Decision threshold | **0.5**, fixed, not tuned |

## 7. Checkpoint-selection rule

Within each Stage A cross-validation fold, patient-level probabilities were
computed on that fold's own held-out portion after every epoch and the epoch
with the **highest patient-level ROC-AUC** was retained; ties to the **earlier**
epoch. Balanced accuracy was recorded every epoch and selected nothing.

The 99-patient validation split was **not** used to select the checkpoint epoch,
the ROI, the threshold or the seed policy. The test split was not used for
anything.

## 8. Cross-validation results

Complete 18-cell design: 6 factors x 3 seeds x 5 folds = 90 runs, 1,350
epoch-fold jobs. Train-only, patient-level, stratified 5-fold.

| ROI | Mean CV ROC-AUC | SD | Mean CV BA | SD | Median epoch | Epoch IQR |
| --- | --: | --: | --: | --: | --: | --: |
| 1.25 | 0.9310 | 0.0324 | 0.7678 | 0.0664 | 3 | [1.5, 3.5] |
| 1.5 | 0.9259 | 0.0384 | 0.7367 | 0.0654 | 4 | [3.0, 7.5] |
| **1.75** | **0.9367** | 0.0287 | 0.7430 | 0.0586 | 8 | [2.5, 10.0] |
| 2.0 | 0.9194 | 0.0383 | 0.7339 | 0.0690 | 4 | [2.0, 9.5] |
| 2.5 | 0.9085 | 0.0423 | 0.7234 | 0.0584 | 4 | [2.5, 7.5] |
| 2.8 | 0.9033 | 0.0432 | 0.7401 | 0.0899 | 6 | [3.0, 9.5] |

Seed stability of the selected ROI, and of every other candidate:

| ROI | seed 20240517 | seed 20240518 | seed 20240519 | SD | Range |
| --- | --: | --: | --: | --: | --: |
| 1.25 | 0.9374 | 0.9271 | 0.9287 | 0.0045 | 0.0103 |
| 1.5 | 0.9304 | 0.9327 | 0.9147 | 0.0080 | 0.0180 |
| **1.75** | 0.9299 | 0.9426 | 0.9377 | 0.0052 | 0.0127 |
| 2.0 | 0.9068 | 0.9253 | 0.9262 | 0.0089 | 0.0194 |
| 2.5 | 0.9013 | 0.9165 | 0.9077 | 0.0062 | 0.0152 |
| 2.8 | 0.9000 | 0.9032 | 0.9066 | 0.0027 | 0.0066 |

Per-fold detail for the locked ROI:

| Seed | Fold | Selected epoch | Peak ROC-AUC | Peak BA | Final ROC-AUC | Final BA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20240517 | 1 | 1 | 0.9323 | 0.7708 | 0.8628 | 0.6562 |
| 20240517 | 2 | 2 | 0.8941 | 0.7292 | 0.8837 | 0.7188 |
| 20240517 | 3 | 9 | 0.9757 | 0.7083 | 0.9427 | 0.6667 |
| 20240517 | 4 | 1 | 0.9273 | 0.7287 | 0.8918 | 0.6250 |
| 20240517 | 5 | 8 | 0.9202 | 0.7500 | 0.8759 | 0.6667 |
| 20240518 | 1 | 10 | 0.9219 | 0.6458 | 0.9045 | 0.6979 |
| 20240518 | 2 | 2 | 0.9149 | 0.6458 | 0.8698 | 0.5938 |
| 20240518 | 3 | 6 | 0.9861 | 0.8229 | 0.9618 | 0.7083 |
| 20240518 | 4 | 10 | 0.9433 | 0.7810 | 0.9238 | 0.7083 |
| 20240518 | 5 | 13 | 0.9468 | 0.7917 | 0.9397 | 0.7500 |
| 20240519 | 1 | 13 | 0.9201 | 0.6667 | 0.9115 | 0.6667 |
| 20240519 | 2 | 10 | 0.9878 | 0.8333 | 0.9878 | 0.8333 |
| 20240519 | 3 | 5 | 0.8924 | 0.7500 | 0.7830 | 0.6354 |
| 20240519 | 4 | 3 | 0.9574 | 0.8121 | 0.9291 | 0.6764 |
| 20240519 | 5 | 8 | 0.9309 | 0.7083 | 0.8848 | 0.6560 |

### What this does and does not show

- **2.8, the Phase 23 inherited ROI, is the worst candidate on all three
  seeds.** That part of the result is robust.
- **The relationship is non-monotonic.** The tightest ROI does not win; the
  optimum is interior at 1.75. On seed 20240517 alone the ordering looked
  perfectly monotone in the tighter-is-better direction; across three seeds it
  does not. The conclusion is **not** "tighter ROI is better".
- **Early overfitting is present across the whole experiment**, not isolated to
  one fold, ROI or seed: 39 of 90 runs (43 %) peak at epoch <= 3 and 11 at epoch
  1, while only 7 reach epoch >= 13. Per seed the counts are 14 / 13 / 12. Mean
  peak-to-final ROC-AUC drop is 0.033–0.050 for every ROI while training loss
  collapses to 0.002–0.008. The 15-epoch budget was binding in 1 of 90 runs.
- **H2 is supported**: patient-level ROC-AUC is steadier across epochs than
  balanced accuracy on all six factors, by both epoch-wise SD and mean absolute
  successive change.

## 9. Validation protocol deviation — disclosed, not repaired

**The 99-patient development validation split was evaluated before Stage A was
complete, and not for the ROI locked here.**

| Fact | Detail |
| --- | --- |
| What was evaluated | `context_factor` 1.25 at 2 epochs, and 2.8 at 6 epochs, three-seed ensembles |
| When | 2026-09-30 22:00–22:29 local, at commit `253f8c5` |
| Stage A state at that time | **incomplete** — 10 of 18 cells existed; factors 1.5, 1.75, 2.0 and 2.5 had one seed each and the remaining eight cells were still training |
| Why 1.25 | Amendment 1 (`a0adb5e`) invoked a cost clause and froze the ROI choice on seed 20240517 alone, where 1.25 led |
| Why that is superseded | Amendment 1's premise was that the full 6 x 3 grid was unaffordable. The full grid was subsequently completed, and on the complete balanced design the pre-registered §10 rule selects **1.75**, not 1.25 |

Consequences, stated plainly:

- The existing validation artifacts are **preserved and not deleted or
  overwritten**: `predictions/stage_c_cf_1p25.json`,
  `predictions/stage_c_cf_2p8.json`, and six Stage B checkpoints.
- They **must not be presented as unbiased validation performance for the
  locked ROI 1.75**. They measure a different model.
- **No further validation inference will be run.** ROI 1.75 is deliberately
  *not* being evaluated on the 99 patients; doing so would be a second look at a
  split the pre-registration allows once.
- The locked model therefore goes to test **without** a validation estimate of
  its own. That is a real cost of the deviation and it is recorded here rather
  than concealed.
- One further discrepancy: Amendment 1 states that three of the six seed-20240517
  cells had completed when it was recorded. The filesystem shows all six were on
  disk (`cf_2p8_seed20240517.json` at 18:52, amendment at 18:54:29). Whether the
  author read the other three cannot be determined from timestamps alone, but
  the full seed-1 ranking, including 2.8 last, was available.

## 10. Test-split status

**The test split has not been opened. It remains untouched.**

Verified four independent ways:

1. The ROI cache index records `test_split_written: false`.
2. No `test` directory exists under any of the six factor directories.
3. No test patient appears in any cache manifest, checked study-by-study against
   the frozen manifest.
4. Both existing Stage C artifacts record `test_split_used: false`.

The guards that produce this are unchanged by the final-evaluation work:
`features.load_rows`, `cnn_data.load_patient_index` and
`roi_v2_cache.ALLOWED_SPLITS` all still refuse the test split for every caller.
`training/grade/final_test.py` carries the only authorised path; it requires an
explicit `--i-have-authorised-the-final-test-evaluation` flag, verifies this
document, and refuses to overwrite a completed evaluation.

The 98 test patients will be read **once**, after explicit approval, and never
for calibration, threshold selection, model selection or error-driven revision.

## 11. Commit and configuration hashes

| Item | Value |
| --- | --- |
| Git commit at lock time | `58c2bfcef2a517af5e4fa7e850bc2c5003efbbde` |
| Frozen manifest | `docs/grade_manifest.csv` |
| Manifest SHA-256 | `5ca48a57c8247d7eecfba6ed5017dd8295055beae0a12050295a11b9a72c4096` |
| Pre-registration | `8ff9a75` (original), `a0adb5e` (Amendment 1, superseded for selection) |
| Stage B schedule fix | `a7185cc` |

Source SHA-256 at lock time:

| File | SHA-256 |
| --- | --- |
| `training/grade/roi_v2.py` | `4dc3604c19fb052970bf58693ae898275e0b25a9ca7b48b81ef42cbdd10e9dc8` |
| `training/grade/roi_v2_cache.py` | `2c1357fc68b0cd5b835621bff4871b13e639495a5f3f30d8db0ed71e9e5e14e6` |
| `training/grade/cnn_data.py` | `61ad0da14a91697c4092ee8a5f0d6bc722eb1f7d6b011f479219f9b4c3fe5666` |
| `training/grade/cnn_model.py` | `fbabc7c472ccfef01aa04d00f98ce1e5b83bdb411d11bfb74eb6cd181383cdce` |
| `training/grade/preprocess.py` | `ec128cbdf8988befcde9c91570ada28b1313ebe201c8f28b401e21be5d026385` |
| `training/grade/metrics.py` | `67ea3d98e02f1a3ce7811b16137e0d91948b20046f537bb6d5b35d496e827053` |
| `training/grade/final_test.py` | `26fa4eabb32e690d04dec505f196012ce9dbbb21f193c38881d7ad6f45a39987` |

Stage A cells for the locked ROI:

| File | SHA-256 |
| --- | --- |
| `cf_1p75_seed20240517.json` | `467afb187594cbb1feb70c30e14056be2d8c9db601222db59850941b41da4ab0` |
| `cf_1p75_seed20240518.json` | `b2b0295c1e93866a6703fef2185995b052ebd4d04fa497c337e585d4c8cfd592` |
| `cf_1p75_seed20240519.json` | `6bfd4f670811f905860d4ac366fc04ddab5c9c1395b991ad2b5ae3769c53a408` |
| `cf_1p75/cache_manifest.json` | `78193c2e57aac4c97a47dd0c9e25a7d449f6df3efe6cce75256982c6a62d7b89` |

Environment: Python 3.14.4, numpy 2.5.3, torch 2.14.0, torchvision 0.29.0,
device `mps`, macOS 26.6.2 arm64. Per pre-registration §19, Apple MPS kernels
are not guaranteed bit-reproducible, so a re-run may differ in the last
decimals; data selection, fold assignment, slice order and augmentation draws
are exactly reproducible.

---

## What must happen before the test evaluation runs

Neither prerequisite reads a test or validation patient:

1. **Build the cf=1.75 test ROI cache.** Only `train` is cached for this factor.
   Step `cache` builds it through `roi_v2_cache.build_one_factor`, so the test
   crops are cut by the same code and the same geometry as the training crops.
2. **Fit the Stage B model for cf=1.75.** No checkpoint exists for this ROI; the
   six on disk are for 1.25 and 2.8. Three seeds, 8 epochs, `T_max = 15`, on the
   298 training patients.

### Status addendum — 2026-10-01

Nothing above is revised. This records only which of the two prerequisites is
now met; no selection, result or disclosure in this document changes.

- Prerequisite 1 (test ROI cache): **still outstanding**. No test cache exists
  and none was created. Building it is gated behind
  `--i-have-authorised-the-final-test-evaluation`.
- Prerequisite 2 (Stage B fit): **complete**, train-only, at commit
  `97512a996dc8f7a60ee4b522c56d5a17700b05ca`, configuration
  `1016b2fb544d188ce8a00442ec20bc05fb4a6ea04a4c6a9c5901da191ec9ff6d`, against
  the same manifest hash recorded in §11. All three seeds reached epoch 8 on
  `T_max = 15`. Nothing was scored and no held-out split was read.

| Seed | Checkpoint | SHA-256 |
| ---: | --- | --- |
| 20240517 | `checkpoints/stage_b_cf_1p75_seed20240517.pth` | `7a66ec5a208f5075219bb99dfbf9f0ea9f9c1212d9e439c1f78d7bd1b191a775` |
| 20240518 | `checkpoints/stage_b_cf_1p75_seed20240518.pth` | `3e8eafda31b6d063a5c6119598fb8ff74d0e31f23415660fb2ea5717a743f82a` |
| 20240519 | `checkpoints/stage_b_cf_1p75_seed20240519.pth` | `c7d45c9dff5bfd65c425dc60233ff59f2f5bcdeb5f4fa126b45bff358e551f58` |

Full detail, including the per-epoch training loss and the ten data-integrity
checks, is in
[`grade_resnet18_roi_v2_stage_b_record.md`](grade_resnet18_roi_v2_stage_b_record.md).

### Status addendum — 2026-10-01, second entry

Nothing in the locked selection changes here either. This records a correction
to the **evaluation plumbing only**.

The evaluation step in `final_test.py` previously called `roi_v2.train_run` and
refitted the three seeds while the test split was open, so the weights it would
have scored were never the weights frozen above. It now **loads** the three
Stage B checkpoints listed in the previous entry, verifies each against its
SHA-256, and refuses to score anything whose bytes differ. The module contains
no training call at all.

The locked specification is untouched by this: ROI 1.75, epoch 8, seeds
20240517 / 20240518 / 20240519, threshold 0.5, and the pre-registered §10
primary model — the arithmetic mean of the three seeds' patient-level
probabilities — are exactly as recorded above. Only the provenance of the
weights is corrected, from "refitted at evaluation time" to "the frozen
artifacts".

The remaining prerequisite is unchanged: the `cf=1.75` **test** ROI cache still
does not exist, and building it remains behind
`--i-have-authorised-the-final-test-evaluation`. The test split has still not
been opened.

### Status addendum — 2026-10-01, third and final entry

**The test split has now been opened, once, under explicit authorisation.**
Section 10 above described the pre-test state and is left as written; this
entry supersedes its status, not its content. No selection, result or
disclosure recorded earlier in this document changes.

- Test ROI cache built for `cf=1.75`: 98 studies, 1,960 slices, locked geometry.
- Final evaluation executed once against the three frozen Stage B checkpoints,
  hash-verified, in `eval()` mode with no gradients and no refitting.
- Headline, patient-level, 98 patients: **balanced accuracy 0.7242**
  [0.6115, 0.8409], **ROC-AUC 0.9487** [0.9038, 0.9827].
- **Escalation criterion FAILED.** The bar is 0.9679 (baseline BA 0.9304 plus
  its own 0.0375 CI half-width). The CNN falls short by 0.2437 on the primary
  metric. The classical baseline is not replaced and `who_grade` stays
  `not_implemented`.
- The comparison is cross-split — the baseline figure is a validation number
  and the CNN's is a test number — because the locked model has no validation
  estimate of its own. That is the documented §9 deviation, and it is not
  repaired.

Full result, intervals, confusion matrix, limitations and artifact hashes:
[`grade_resnet18_roi_v2_final_test_result.md`](grade_resnet18_roi_v2_final_test_result.md).
Result artifact `predictions/final_test_cf_1p75.json`, SHA-256
`9f59bf78497b10debfe71a38479109ae51e47500503a97df91ee729b1c1903bb`. The runner
now refuses to evaluate again.

Then, and only on explicit approval, step `evaluate` reads the 98 test patients
once and reports balanced accuracy, ROC-AUC, sensitivity, specificity,
precision, NPV, F1, PR-AUC and accuracy at the patient level, with 2,000-sample
patient-level bootstrap 95 % intervals (seed 20240517) and Wilson intervals,
against the frozen non-circular baseline (BA 0.9304, ROC-AUC 0.9399) and the
pre-registered escalation criterion.

## Production safety

Unchanged: backend, frontend, segmentation model, tumour-type classifier and the
WHO-grade integration. `who_grade` remains `not_implemented`. No research
checkpoint is exposed through the application.
