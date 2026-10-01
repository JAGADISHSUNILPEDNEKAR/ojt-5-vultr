# Phase 25 results — exploratory 3-class WHO CNS grade (2 / 3 / 4)

**EXPLORATORY. Not a released claim. The frozen test split was not opened.**

**Outcome: `NO_SEPARATION`.** The model cannot distinguish WHO CNS 2021 grade 2
from grade 3. Measured out-of-fold on 80 lower-grade patients,
**AUC(2 vs 3) = 0.489, 95 % CI [0.363, 0.629]** — the interval contains 0.5.
Under the decision rule fixed in
[`grade_3class_exploratory_preregistration.md`](grade_3class_exploratory_preregistration.md)
§7.3 before the first fit, **the 3-class block is not shipped**, and the
product keeps its binary headline.

- Phase: 25, experiment `grade_3class_exploratory`
- Dataset: UCSF-PDGM v5 (DOI 10.7937/tcia.bdgf-8v37), CC BY 4.0
- Grading edition: WHO CNS 2021 (doi:10.1093/neuonc/noab106)
- Manifest SHA-256: `5ca48a57c8247d7eecfba6ed5017dd8295055beae0a12050295a11b9a72c4096`
- Run: 2026-10-01, commit `4a23b4ada58c386805377daf294f000a2c4cf547`,
  MPS, 5,172 s for 15 fits
- Machine-readable: [`grade_3class_exploratory_cv_results.json`](grade_3class_exploratory_cv_results.json),
  [`grade_3class_exploratory_out_of_fold.json`](grade_3class_exploratory_out_of_fold.json)

---

## 1. The question this phase existed to answer

The released model is binary — grade 4 vs grade 2–3 — and that grouping was
justified in `grade_task_definition.md` §5.2 by a **sample-size** argument: the
frozen test split holds 8 grade-3 patients, and a recall measured at n=8 has a
95 % interval roughly 0.56 wide.

That argument says the test split cannot *measure* a 3-class model. It does not
say a 3-class model would fail. Phase 25 asked the remaining question on the 80
lower-grade development patients — ten times the test split's 19:

> Is there any signal at all that separates grade 2 from grade 3?

**The answer is no**, and it is not a close call.

---

## 2. Protocol, as run

| Property | Value |
| --- | --- |
| Cohort | 397 train+validation patients (45 grade 2, 35 grade 3, 317 grade 4) |
| Test split | **not opened** |
| Design | 5-fold stratified CV x 3 repeats, seeds 20240517/18/19 — 15 fits |
| Stratification | the 3-class grade |
| Model | ResNet-18, 4-channel stem, `Linear(512, 3)`, `CrossEntropyLoss` with per-fold inverse-frequency weights |
| ROI | context factor 1.75, 128x128, <=20 slices — inherited from Phase 24, not re-searched |
| Epoch | **8, fixed before the first fit**; nothing was selected on the data being measured |
| Aggregation | mean of slice softmax vectors, then `argmax` |
| Primary prediction | mean of the three repeats' patient probability vectors |
| Slices | 7,923, none dropped |

Everything above is the pre-registration applied unchanged. No parameter was
revised after a number was seen.

---

## 3. The headline

| Metric | Value | 95 % CI |
| --- | ---: | --- |
| **Macro recall (balanced accuracy, primary)** | **0.4201** | [0.3777, 0.4635] |
| Macro F1 | 0.4343 | [0.3765, 0.4859] |
| Accuracy | 0.8237 | [0.7831, 0.8580] |
| Weighted F1 | 0.7751 | — |
| Macro ROC-AUC (one-vs-rest) | 0.8352 | — |

**Read accuracy against the floor.** Always predicting grade 4 scores
**0.7985** accuracy and **0.3333** macro recall on this cohort. The model's
0.8237 accuracy is 2.5 points above a constant, and its 0.4201 macro recall is
8.7 points above one. Accuracy here is almost entirely the prevalence.

---

## 4. Per grade — where it actually fails

| Grade | Patients | Times predicted | Recall | 95 % CI | Precision | F1 | OvR AUC |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 2 | 45 | 17 | 0.2667 | [0.160, 0.410] | 0.7059 | 0.3871 | 0.8540 |
| **3** | **35** | **9** | **0.0000** | **[0.000, 0.099]** | **0.0000** | **0.0000** | 0.7524 |
| 4 | 317 | 371 | 0.9937 | [0.977, 0.998] | 0.8491 | 0.9157 | 0.8991 |

### Confusion matrix (out-of-fold, 397 patients)

```text
                      Predicted
                 Grade 2  Grade 3  Grade 4
Actual Grade 2      12       8       25
       Grade 3       4       0       31
       Grade 4       1       1      315
```

**The model got zero of 35 grade-3 patients right.** It emitted "grade 3" nine
times across 397 patients, and all nine were wrong. Of the 35 true grade-3
patients, 31 were called grade 4 and 4 were called grade 2.

This is not a threshold artefact — there is no threshold here, only `argmax` —
and it is not one unlucky fold. All three repeats produce it independently
(§6).

---

## 5. AUC(2 vs 3) — the pre-registered test, §7.2

Restricted to the 80 lower-grade patients, scoring
`s = P(3) / (P(2) + P(3))` against the true grade-2/grade-3 label. This
conditions grade 4 away entirely, so it measures the 2-vs-3 distinction rather
than distance from grade 4. No patient was degenerate; all 80 contributed.

| Quantity | Value |
| --- | --- |
| Patients | 80 (45 grade 2, 35 grade 3) |
| **AUC(2 vs 3)** | **0.4889** |
| 95 % CI (2,000-sample patient bootstrap, seed 20240517) | **[0.3626, 0.6294]** |
| CI excludes 0.5 | **No** |
| **Verdict (§7.3)** | **`NO_SEPARATION`** |

The point estimate is on the wrong side of chance, and the interval is wide
enough to contain both chance and a modest reversal. On this cohort, with this
input, the model's preference between grade 2 and grade 3 carries no
information.

---

## 6. Stability — three repeats agree

| Repeat seed | Macro recall | Macro F1 | Accuracy | Macro OvR AUC | AUC(2 vs 3) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20240517 | 0.4223 | 0.4313 | 0.8136 | 0.8296 | 0.5016 |
| 20240518 | 0.4328 | 0.4474 | 0.8237 | 0.7904 | 0.4590 |
| 20240519 | 0.4381 | 0.4629 | 0.8312 | 0.8059 | 0.4863 |

Each repeat is a different patient partition *and* a different initialisation.
All three land AUC(2 vs 3) within 0.043 of chance. The null result is the
model's behaviour, not one partition's bad luck.

---

## 7. What the 3-class head costs on the task that is released — §7.4

The same out-of-fold predictions, collapsed to the binary target:

| Metric | Phase 25 3-class, collapsed (out-of-fold, 397 dev patients) |
| --- | ---: |
| Balanced accuracy | 0.6468 |
| ROC-AUC | 0.8991 |
| Sensitivity (grade 4) | 0.9937 [0.977, 0.998] |
| **Specificity (grade 2–3)** | **0.3000** [0.211, 0.408] |

**The 3-class head is worse at the released task than the binary model it would
replace.** It identifies 30 % of lower-grade patients where the shipped binary
ensemble reaches 0.474 on its test split.

These two numbers describe different cohorts and are **not** a like-for-like
comparison — the pre-registration says so in §7.4 and it is repeated here
because the gap is large enough to invite the mistake. What the collapsed
figure does establish on its own terms is that splitting the lower-grade class
in training did not help the model find lower-grade patients. It made a rare
class rarer.

---

## 8. Why this is the expected answer, not a failure of the run

Three things were already known, and this result is consistent with all of
them:

1. **The binary model is already weak on the lower-grade side.** Its held-out
   test specificity is 0.474 [0.273, 0.683] — it finds fewer than half of
   grade 2–3 patients. Phase 25 subdivided a class the pipeline locates
   poorly to begin with.
2. **Grade 3 is adjacent to both neighbours.** `grade_task_definition.md` §9.4
   named it "the hardest and rarest class" before any of this was run.
3. **35 patients, 690 slices.** Grade 3 is 8.7 % of the cohort and the
   inverse-frequency weight (3.78) was not enough to make a class with no
   distinctive signal findable.

The honest reading is that the 2-vs-3 distinction is **not recoverable from a
T1c/FLAIR/T2 tumour ROI at this scale**, not that it is unrecoverable in
principle. Grade 3 vs grade 2 under WHO CNS 2021 is substantially a molecular
and mitotic-index call, and two of the four UCSF-PDGM modalities this model
reads carry no direct evidence of either.

---

## 9. Consequences, as fixed in advance by §7.3

1. **The 3-class block is not shipped.** No 3-class probability, label or
   confidence reaches the API or the UI.
2. **The binary `grade_group` field is unchanged.** `"4"` and `"2-3"` remain
   the only values, and `backend/app/schemas/grade.py` still refuses `"2"` and
   `"3"` structurally.
3. **No refit was run.** Pre-registration §8.1 provides for three models refit
   on all 397 development patients as the served artefact. Under
   `NO_SEPARATION` there is nothing to serve, so the compute was not spent and
   no 3-class checkpoint exists in this repository.
4. **The null finding is displayed.** The WHO CNS grade panel now states, with
   this measurement and its interval, *why* grade 2 and grade 3 are reported as
   one group — replacing an assertion the panel previously made without
   evidence.

The grouping of grade 2 and grade 3 was originally a decision about what the
**test split could measure**. It is now also a measured finding about what the
**model can do**, and the second is the stronger justification.

---

## 10. Limitations of this result

1. **It is exploratory**, as labelled throughout, and was never eligible to be
   a released claim.
2. **One architecture, one ROI, one input representation.** Phase 25 tested the
   Phase 24 pipeline with a 3-class head. It did not search for an
   architecture that *could* separate grade 2 from grade 3, and a negative
   result for this model is not a negative result for every model.
3. **No molecular input.** IDH status and 1p/19q codeletion are in the
   UCSF-PDGM metadata and were deliberately not used — the deployment input
   cannot supply them (`grade_task_definition.md` §3.1). A model that could
   read them would be solving a different, easier problem than the one this
   product can serve.
4. **The cohort trained and selected Phase 24.** These 397 patients have a
   history, so this is an honest out-of-fold estimate *within this phase*, not
   a fresh-cohort estimate.
5. **Single centre, one 3 T scanner, adult diffuse glioma, preoperative.**
   Unchanged from every other phase.

---

## 11. Reproducing

```bash
python training/grade/roi_v2_cache.py \
    --dataset-root "$UCSF_ROOT/raw" \
    --out-dir "$UCSF_ROOT/experiments/grade_resnet18_roi_v2/roi_cache" \
    --context-factors 1.75 --splits train val

python training/grade/three_class.py cv \
    --cache-dir "$UCSF_ROOT/experiments/grade_resnet18_roi_v2/roi_cache/cf_1p75" \
    --out-dir "$UCSF_ROOT/experiments/grade_3class_exploratory"
```

The `refit` stage exists in `training/grade/three_class.py` and was not run, for
the reason in §9.3. It prints the `NO_SEPARATION` verdict and a refusal notice
before doing anything, so running it does not quietly produce a shippable model.
