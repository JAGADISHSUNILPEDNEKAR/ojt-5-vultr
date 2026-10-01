# Phase 24 — Stage B record (train-only final model preparation)

**Status: complete. The test split has NOT been opened. The validation split was
NOT re-read.**

This document records the fit of the locked Phase 24 model on the 298 training
patients. It adds no decision to the experiment. Every quantity that could have
been chosen — the ROI, the epoch, the schedule, the threshold, the aggregation,
the seeds — was already fixed in
[`grade_resnet18_roi_v2_final_model_lock.md`](grade_resnet18_roi_v2_final_model_lock.md)
before this fit ran, and that document is unchanged by this one except for a
dated status line recording that its second prerequisite is now met.

- Phase: 24, experiment `grade_resnet18_roi_v2`
- Stage: B (fit on train, hold nothing out, score nothing)
- Run: 2026-10-01

---

## 1. The selection this fit realises

```text
Phase 24 selection:
ROI = 1.75
Stage-A epoch = 8
Mean train-only CV ROC-AUC = 0.9367
```

| Quantity | Value |
| --- | --- |
| `context_factor` | **1.75** |
| Stage-A-selected epoch | **8** |
| Selection criterion | mean train-only 5-fold patient-level ROC-AUC |
| Complete Stage-A result for ROI 1.75 | **0.9367** |
| Runner-up, ROI 1.25 | 0.9310 |
| Selection margin | 0.0057 |
| Tie tolerance | 0.005 |
| Tie-break invoked? | **No** — 1.75 wins outright |

Before any weight was initialised, the ROI and the epoch were **re-derived from
the 18 Stage A cells on disk** rather than read from the lock. Both agreed:
`select_roi` returned 1.75 and `stage_b_epoch` returned 8. A Stage B model
cannot be fitted against a lock the data no longer supports.

## 2. The three Stage B models

Three independent realisations of one locked specification. They are **not**
ranked, and no held-out metric was computed for any of them.

| Seed | Training patients | Target epoch | Epochs reached | Checkpoint | SHA-256 | Status |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 20240517 | 298 | 8 | 8 | `checkpoints/stage_b_cf_1p75_seed20240517.pth` | `7a66ec5a208f5075219bb99dfbf9f0ea9f9c1212d9e439c1f78d7bd1b191a775` | frozen |
| 20240518 | 298 | 8 | 8 | `checkpoints/stage_b_cf_1p75_seed20240518.pth` | `3e8eafda31b6d063a5c6119598fb8ff74d0e31f23415660fb2ea5717a743f82a` | frozen |
| 20240519 | 298 | 8 | 8 | `checkpoints/stage_b_cf_1p75_seed20240519.pth` | `c7d45c9dff5bfd65c425dc60233ff59f2f5bcdeb5f4fa126b45bff358e551f58` | frozen |

Paths are relative to the experiment root
`/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_resnet18_roi_v2`. Per-seed
provenance records sit beside them in `stage_b/`, with the run summary in
`stage_b/stage_b_summary.json`.

Training loss per epoch, the only metric these runs produce:

| Epoch | 20240517 | 20240518 | 20240519 | Learning rate |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.1670 | 0.1674 | 0.1719 | 0.0002967 |
| 2 | 0.0944 | 0.0957 | 0.0925 | 0.0002870 |
| 3 | 0.0639 | 0.0676 | 0.0693 | 0.0002714 |
| 4 | 0.0545 | 0.0608 | 0.0508 | 0.0002504 |
| 5 | 0.0447 | 0.0368 | 0.0442 | 0.0002250 |
| 6 | 0.0297 | 0.0314 | 0.0297 | 0.0001964 |
| 7 | 0.0270 | 0.0243 | 0.0238 | 0.0001657 |
| 8 | 0.0178 | 0.0169 | 0.0179 | 0.0001343 |

The collapse of training loss to ~0.018 is consistent with the early
overfitting the Stage A analysis documented across all 90 runs; it is reported,
not acted on.

### The schedule, verified rather than asserted

Stage B trains 8 epochs while keeping `T_max = 15`. That is the whole point of
commit `a7185cc`, and it is checkable from the recorded learning rate:

| | Epoch-8 learning rate |
| --- | --- |
| Observed in all three runs | **0.0001343** |
| `CosineAnnealingLR(T_max=15)` at epoch 8 | 0.0001343 |
| `CosineAnnealingLR(T_max=8)` at epoch 8 | 0.0000000 |

Had the implementation been "simplified" to anneal over 8 epochs, the final
learning rate would have been exactly zero and the trajectory would not have
been the one Stage A selected on. It was not.

## 3. Configuration

Unchanged from the lock. No hyperparameter was introduced, removed or retuned.

| Setting | Value |
| --- | --- |
| Architecture | torchvision `resnet18`, `IMAGENET1K_V1`, 4-channel `conv1`, `Linear(512, 1)` |
| Trainable scope | `conv1_bn1_layer4_fc` |
| Optimizer | AdamW, lr 3e-4, betas (0.9, 0.999), weight decay 1e-4 |
| Batch size | 32 |
| Loss | `BCEWithLogitsLoss(pos_weight = 0.248529)` |
| Gradient clipping | max-norm 1.0 |
| Scheduler | `CosineAnnealingLR(T_max = 15, eta_min = 0)`, stopped after epoch 8 |
| Early stopping | none — the frozen implementation runs the fixed epoch count |
| Augmentation | as locked; rotation ±10°, translation ±0.08, scale 0.90–1.10, gain 0.95–1.05, offset ±0.05 |
| Channel statistics | fitted on the 298 training patients only |
| Input channels | `[T1c, FLAIR, T2, tumour_mask]`, 4 × 128 × 128 |
| Training slices | 5,943 (0 dropped) |

## 4. Hashes

| Item | Value |
| --- | --- |
| Git commit at Stage B | `97512a996dc8f7a60ee4b522c56d5a17700b05ca` |
| Configuration SHA-256 | `1016b2fb544d188ce8a00442ec20bc05fb4a6ea04a4c6a9c5901da191ec9ff6d` |
| Manifest SHA-256 | `5ca48a57c8247d7eecfba6ed5017dd8295055beae0a12050295a11b9a72c4096` |
| Channel-statistics SHA-256 | `d64458f8f983e79aed65077e7887a3cdaf6467766d1211d46e19c77f8c84ad64` |
| ROI cache manifest (`cf_1p75`) | `78193c2e57aac4c97a47dd0c9e25a7d449f6df3efe6cce75256982c6a62d7b89` |
| Preprocessing identifier | `roi_v2_cf1.75_volume_box_128_clip0.5-99.5_minmax_mask_unstandardised` |
| Architecture identifier | `resnet18_4ch_imagenet1k_v1_conv1_bn1_layer4_fc` |

The configuration hash is a digest of every frozen knob the fit depends on, so
a later run that differs in any of them cannot silently claim to be this one.

Environment: Python 3.14.4, numpy 2.5.3, torch 2.14.0, torchvision 0.29.0,
device `mps`, macOS 26.6.2 arm64. Apple MPS kernels are not guaranteed
bit-reproducible (pre-registration §19), so a re-run may differ in the last
decimals; data selection, slice order and augmentation draws are exact.

## 5. Data integrity, checked before fitting

Ten checks, all passed, none repaired:

| # | Check | Result |
| ---: | --- | --- |
| 1 | Frozen manifest unchanged | pass |
| 2 | Manifest hash matches the lock | pass |
| 3 | Training cohort is exactly 298 patients | pass |
| 4 | No validation patient in the training cohort | pass (99 val patients, 0 overlap) |
| 5 | No test patient in the training cohort | pass (98 test patients, 0 overlap) |
| 6 | Patient-level splitting unchanged | pass (298 / 99 / 98 disjoint, 495 patients, 501 rows) |
| 7 | ROI-1.75 cache matches the locked preprocessing | pass (manifest hash matches; all 298 arrays byte-identical to their recorded SHA-256) |
| 8 | No `_FU` study introduced | pass |
| 9 | No duplicate patient introduced | pass |
| 10 | No test data opened | pass (no `test` directory under any factor; 0 test studies in the cache) |

The seven frozen source files also still hash to the values recorded in the
lock document, so the code that cut the crops and trained the model is the code
the lock describes.

## 6. What Stage B deliberately did not do

- **No validation access.** The 99 development patients were not loaded,
  cropped, scored, inspected or used to choose anything. The existing ROI 1.25
  and ROI 2.8 validation artifacts — two prediction files and six checkpoints —
  were verified byte-unchanged before and after this run.
- **No test access.** No test image, mask, crop, cache, prediction or metric
  exists. The final-test script was not run.
- **No seed selection.** The three models are co-equal realisations. Per the
  lock, the primary model is the arithmetic mean of the three seeds' patient
  probabilities; nothing here ranks them, and nothing may.
- **No scoring at all.** Stage B holds nothing out, so `train_run` was called
  with `eval_table=None`. The records contain no ROC-AUC and no balanced
  accuracy, by construction.

## 7. Validation deviation — restated, not softened

Validation was previously evaluated for ROI 1.25 and ROI 2.8 before Stage A was
complete. Those artifacts remain preserved and are **not** used as an unbiased
validation estimate for the locked ROI 1.75 model.

The locked model goes to test **without a validation estimate of its own**.
Stage B does not change that and does not repair it. Section 9 of the lock
document records the deviation in full and is unaltered.

## 8. Test status

```text
FINAL TEST: NOT EXECUTED
AUTHORIZATION FLAG: NOT PROVIDED
TEST DATA ACCESSED: NO
TEST CACHE CREATED: NO
TEST RESULT EXISTS: NO
```

`training/grade/final_test.py` is unchanged (SHA-256
`26fa4eabb32e690d04dec505f196012ce9dbbb21f193c38881d7ad6f45a39987`) and still
refuses to run without `--i-have-authorised-the-final-test-evaluation`.

## 9. Checkpoint wiring — resolved 2026-10-01

**The final-test pipeline now scores these exact checkpoints.**

When Stage B completed, `final_test.final_test_evaluation` still called
`roi_v2.train_run` and refitted the three seeds inline. The weights frozen here
would therefore never have been the weights scored: the refit is a fresh
optimisation, and on MPS it is not bit-reproducible. Freezing a model before a
one-time test only means something if the test scores that model.

Resolution 1 was taken. The evaluation now:

- loads `stage_b_cf_1p75_seed{20240517,20240518,20240519}.pth`;
- verifies each file's SHA-256 against the locked values in §2, and **stops**
  on any mismatch rather than regenerating, retraining or overwriting;
- verifies the contract inside each checkpoint names the locked role, ROI,
  seed and epoch;
- re-derives the channel statistics from the 298 training patients and checks
  their digest against `d64458f8…`, so the frozen weights cannot be scored
  under a normalisation that drifted;
- holds every parameter with `requires_grad = False` in `eval()` mode.

`training/grade/final_test.py` now contains no call to `train_run`, no
optimizer, no scheduler and no backward pass; a regression test parses the
module and fails if one reappears. The locked specification — ROI 1.75, epoch
8, three seeds, threshold 0.5, and the pre-registered §10 ensemble — is
unchanged. Only the provenance of the weights moved, from "refitted at
evaluation time" to "the frozen artifacts".

The seed-combination rule was **not** invented for this change. Phase 24
pre-registration §10 declares it in advance: *"for each condition, the
arithmetic mean of the three seeds' patient-level probabilities (a 3-seed
probability ensemble)"*, over patient probabilities that §11 defines as the mean
of sigmoid outputs across the patient's valid slices.

The other outstanding prerequisite is unchanged from the lock: the `cf=1.75`
**test** ROI cache does not exist. Building it is gated behind the same
authorisation flag, so authorising the final test means two flagged
invocations — `--step cache`, then `--step evaluate`.

---

## Production safety

Unchanged: backend, frontend, segmentation model, tumour-type classifier and the
WHO-grade integration. `who_grade` remains `not_implemented`. No research
checkpoint is exposed through the application.
