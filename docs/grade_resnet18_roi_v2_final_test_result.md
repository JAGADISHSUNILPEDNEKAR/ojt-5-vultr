# Phase 24 — FINAL HELD-OUT TEST RESULT

**The test split was opened once, on 2026-10-01, under explicit authorisation.
It is not evaluated again in this phase.**

This document reports the one-time evaluation of the frozen Phase 24 model on
the 98 held-out test patients. Every parameter was fixed before the split was
read. Nothing here was tuned, re-run, filtered or selected after a number was
seen.

- Phase: 24, experiment `grade_resnet18_roi_v2`
- Dataset: UCSF-PDGM v5 (DOI 10.7937/tcia.bdgf-8v37), CC BY 4.0
- Grading edition: WHO CNS 2021 (doi:10.1093/neuonc/noab106)
- Evaluated: 2026-10-01, commit `97512a996dc8f7a60ee4b522c56d5a17700b05ca`

---

## 1. Locked model selection result (decided before the test was opened)

| Quantity | Value |
| --- | --- |
| ROI `context_factor` | **1.75** |
| Stage-B epoch | **8** (schedule `T_max = 15`) |
| Selection metric | mean train-only 5-fold patient-level ROC-AUC |
| Stage-A CV ROC-AUC | **0.9367** |
| Seeds | 20240517, 20240518, 20240519 |
| Primary model | arithmetic mean of the three seeds' patient probabilities (pre-registration §10) |
| Patient aggregation | mean of sigmoid probabilities over the patient's valid slices (§11) |
| Decision threshold | **0.5**, fixed, never tuned |

Re-derived from the 18 Stage A cells on disk immediately before the evaluation:
`select_roi` → 1.75, `stage_b_epoch` → 8. Both agree with the lock.

## 2. Final held-out test result

98 patients, scored once. **Balanced accuracy is the primary metric**;
ROC-AUC is reported alongside it and does not substitute for it.

| Metric | Point | 95 % CI | Method |
| --- | ---: | --- | --- |
| **Balanced accuracy** (primary) | **0.7242** | [0.6115, 0.8409] | patient bootstrap, 2000, seed 20240517 |
| **ROC-AUC** | **0.9487** | [0.9038, 0.9827] | patient bootstrap |
| PR-AUC | 0.9883 | [0.9753, 0.9967] | patient bootstrap |
| F1 | 0.9277 | [0.8800, 0.9659] | patient bootstrap |
| Accuracy | 0.8776 | [0.7981, 0.9285] | Wilson |
| Sensitivity (grade 4) | 0.9747 | [0.9123, 0.9930] | Wilson |
| **Specificity (grade 2/3)** | **0.4737** | [0.2733, 0.6829] | Wilson |
| Precision (PPV) | 0.8851 | [0.8012, 0.9364] | Wilson |
| NPV | 0.8182 | [0.5230, 0.9486] | Wilson |
| Brier score | 0.0783 | — | patient-level, no fitting |
| ECE (15 equal-width bins) | 0.0621 | — | task definition §7, raw, uncalibrated |

Interval methodology is the pre-specified one (`docs/grade_task_definition.md`
§6.1): Wilson for proportions, patient-level percentile bootstrap with 2,000
samples at seed 20240517 for the rest. No CI method was introduced after the
results were seen. No calibration was fitted on test.

### Confusion matrix

```text
                         Predicted
                   Grade 2/3   Grade 4
Actual Grade 2/3        9         10
       Grade 4          2         77
```

Prevalence: 79 of 98 test patients are grade 4 (80.6 %).

### Per seed, and seed spread

The three seeds are co-equal realisations; none was selected.

| Seed | Balanced accuracy | ROC-AUC |
| ---: | ---: | ---: |
| 20240517 | 0.7705 | 0.9540 |
| 20240518 | 0.7442 | 0.9467 |
| 20240519 | 0.6915 | 0.9034 |
| **mean ± SD** | 0.7354 ± 0.0328 | 0.9347 ± 0.0223 |

The three-seed ensemble (0.7242 BA / 0.9487 ROC-AUC) is the pre-registered
primary model. Its balanced accuracy sits *below* the mean of the individual
seeds, which is possible because averaging probabilities moves patients across
the fixed 0.5 threshold; the ensemble's ROC-AUC is above the seed mean.

## 3. What this result means, stated plainly

**The model discriminates well and classifies badly at the locked threshold.**

ROC-AUC 0.9487 says the probabilities rank grade 4 above grade 2/3 reliably.
Balanced accuracy 0.7242 says that at the fixed 0.5 threshold the model is
heavily biased toward the majority class: it finds 77 of 79 grade-4 patients
but only 9 of 19 grade-2/3 patients. **Specificity is 0.4737** — barely better
than a coin flip on the minority class, with a CI that reaches down to 0.27.

The gap between a high ROC-AUC and a poor balanced accuracy is a threshold
placement problem, not a ranking problem. The pre-registration fixed the
threshold at 0.5 before any result existed and forbids tuning it here. A
threshold chosen on training data would very likely improve balanced accuracy,
and that is a legitimate **future** experiment — it is not a change that may be
made to this locked evaluation.

### Comparison with the non-circular baseline, and its caveat

| | Balanced accuracy | ROC-AUC |
| --- | ---: | ---: |
| Non-circular logistic baseline (**validation**) | 0.9304 | 0.9399 |
| Phase 24 CNN, ROI 1.75 (**test**) | 0.7242 | 0.9487 |

The pre-registered escalation rule (§13) is: the CNN replaces the simpler model
only if its balanced accuracy exceeds the baseline's by more than the
baseline's own 95 % CI half-width (0.0375), giving a bar of **0.9679**; ties go
to the simpler model.

**The CNN does not meet the bar. It falls short by 0.2437 on balanced
accuracy.**

The caveat, stated rather than buried: the rule was written to compare two
*validation* numbers, and the locked CNN has no validation estimate of its own
(see §4). This comparison therefore puts a test number against a validation
number, which is not the comparison the pre-registration specified. The
direction is nonetheless unambiguous — the shortfall is 0.24, roughly six times
the 0.0375 half-width, and far larger than any plausible split-to-split
variation. A higher ROC-AUC does not establish superiority; balanced accuracy
is the primary clinical-performance metric and the CNN loses on it decisively.

**Conclusion: the classical baseline is not replaced.** `who_grade` remains
`not_implemented` in production.

## 4. Validation deviation — unchanged and not repaired

> Validation was previously evaluated for ROI 1.25 and ROI 2.8 before Stage A
> was complete. Those artifacts remain preserved and are not used as an
> unbiased validation estimate for the locked ROI 1.75 model.

The locked model went to test **without a validation estimate of its own**.
That is a real cost of the deviation, recorded in §9 of the lock document and
not softened here. Its practical consequence is the caveat in §3: the
escalation comparison is cross-split.

The six deviation checkpoints and two validation prediction files were verified
byte-unchanged before and after this evaluation. No validation data was read at
any point during the final test.

## 5. Test cohort and integrity

| Check | Result |
| --- | --- |
| Train / validation / test | 298 / 99 / 98 (495 patients, 501 manifest rows) |
| Test ∩ train | **0** |
| Test ∩ validation | **0** |
| Patients scored | 98, all unique |
| Patients excluded | **0** — none dropped, none filtered |
| Dropped slices (test) | 0 |
| `_FU` follow-up studies | 0 |
| Duplicates | 0 |
| Test crop shape | (5, 128, 128) float16, all 98 |
| Mask channel | strictly binary {0.0, 1.0} |
| Slices per study | 20 (the locked cap) — 1,960 test slices |
| MRI channel range | [0, 1] after the locked per-crop normalisation |
| Cache arrays vs recorded hashes | 396/396 match, 0 mismatches |
| Train arrays after test cache build | unchanged, 5,943 slices, statistics digest identical |

The test cohort was never used for Stage A, Stage B, model selection,
checkpoint selection, threshold selection or calibration. The test ROI cache
was built by `roi_v2_cache.build_one_factor` — the same code and the same
geometry that cut the training crops — and no separate test preprocessing path
exists.

## 6. Limitations

- **Single dataset, single centre.** UCSF-PDGM only. Nothing here measures
  transfer to another scanner, protocol or population.
- **Small and imbalanced minority class.** 19 grade-2/3 patients. Specificity,
  NPV and balanced accuracy all rest on that count, which is why their
  intervals are wide. Specificity's CI spans 0.27–0.68.
- **Threshold is unoptimised by design.** 0.5 was fixed before any result. The
  balanced-accuracy figure reflects that choice, not the ceiling of the
  representation.
- **No calibration was applied.** ECE 0.0621 is the raw, uncalibrated value.
  The task definition's ≤ 0.05 target was a validation gate that this model
  never passed through, because it has no validation estimate.
- **Segmentation masks are an input.** The model receives the delineated
  tumour mask, so performance presumes a segmentation of the quality present
  in this dataset.
- **MPS non-determinism.** Apple MPS kernels are not guaranteed
  bit-reproducible, so a re-run may differ in the last decimals. The scored
  weights are byte-pinned, which removes that variance from the model itself.
- **This is not clinical validation.** No claim of clinical effectiveness,
  safety or generalisability is made or supported by this single held-out
  evaluation.

## 7. Artifacts and hashes

| Artifact | SHA-256 |
| --- | --- |
| `predictions/final_test_cf_1p75.json` | `9f59bf78497b10debfe71a38479109ae51e47500503a97df91ee729b1c1903bb` |
| `checkpoints/stage_b_cf_1p75_seed20240517.pth` | `7a66ec5a208f5075219bb99dfbf9f0ea9f9c1212d9e439c1f78d7bd1b191a775` |
| `checkpoints/stage_b_cf_1p75_seed20240518.pth` | `3e8eafda31b6d063a5c6119598fb8ff74d0e31f23415660fb2ea5717a743f82a` |
| `checkpoints/stage_b_cf_1p75_seed20240519.pth` | `c7d45c9dff5bfd65c425dc60233ff59f2f5bcdeb5f4fa126b45bff358e551f58` |
| `roi_cache/cf_1p75/cache_manifest.json` (train + test) | `a8951ccb7d535ee538e55f77e16c50f8536cc9a65af1669a59fe62bb6cbf526c` |
| Frozen manifest `docs/grade_manifest.csv` | `5ca48a57c8247d7eecfba6ed5017dd8295055beae0a12050295a11b9a72c4096` |
| Channel statistics digest | `d64458f8f983e79aed65077e7887a3cdaf6467766d1211d46e19c77f8c84ad64` |
| Configuration digest | `1016b2fb544d188ce8a00442ec20bc05fb4a6ea04a4c6a9c5901da191ec9ff6d` |
| Lock document at evaluation | `a893ab8e85954458bbcf4b2ed91ec6c56c761d2d6c2913e0c126b3141aa32db3` |

The ROI cache manifest hash changed from the train-only
`78193c2e57aac4c97a47dd0c9e25a7d449f6df3efe6cce75256982c6a62d7b89` recorded in
lock §11 because it now also indexes the 98 test studies. The 298 training
entries inside it are unchanged and every one still matches its recorded array
hash.

The result file preserves: patient IDs, ground-truth labels, ensemble
probabilities, predicted labels, per-seed balanced accuracy and ROC-AUC, all
metrics with intervals, the confusion matrix, the three checkpoint hashes, the
channel-statistics digest, manifest hash, lock-document hash, commit, device,
wall time, timestamp and library versions.

**One gap in artifact preservation, disclosed:** the implementation stores
per-seed *metrics* but not per-seed per-patient probability vectors — only the
ensemble vector is persisted. Recovering them would require re-reading the test
cache, which the stop condition forbids and which has not been done. The
reported metrics are unaffected.

Environment: Python 3.14.4, numpy 2.5.3, torch 2.14.0, torchvision 0.29.0,
device `mps`, macOS 26.6.2 arm64. Evaluation wall time 20.4 s.

## 8. Execution record

```text
FINAL TEST: EXECUTED ONCE, under explicit authorisation
TEST DATA ACCESSED: YES — 98 patients, one pass
TEST CACHE CREATED: YES — 98 studies, locked geometry
TEST INFERENCE: YES — frozen checkpoints, eval mode, no gradients
MODELS REFITTED: NO
THRESHOLD TUNED: NO
CALIBRATION FITTED ON TEST: NO
MODEL SELECTION USED TEST: NO
VALIDATION USED FOR THIS RESULT: NO
POST-TEST TUNING: NO
```

The runner now refuses to re-run: a second `--step evaluate` raises
`FinalTestError` rather than overwriting the completed result.

## Production safety

Unchanged: backend, frontend, segmentation model and tumour-type classifier.
`who_grade` remains `not_implemented`. No research checkpoint is exposed
through the application. This result does not authorise deployment.
