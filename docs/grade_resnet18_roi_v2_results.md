# Phase 24 results — WHO-grade ROI optimisation and robust CNN experiment

- Experiment: `grade_resnet18_roi_v2`
- Pre-registration: [`docs/grade_resnet18_roi_v2_preregistration.md`](grade_resnet18_roi_v2_preregistration.md) (committed `8ff9a75`, before the first training step)
- Amendment: Amendment 1 — §10 computational-cost clause invoked (committed `a0adb5e`, before the validation split was read)
- Frozen manifest SHA-256: `5ca48a57c8247d7eecfba6ed5017dd8295055beae0a12050295a11b9a72c4096` — **verified unchanged**
- Dataset: UCSF-PDGM v5, WHO CNS 2021 grading
- Test split: **never opened**
- Production: **unchanged**; `who_grade` remains `not_implemented`
- Outcome: **STATE C**

---

## 1. Executive summary

**Did the tighter ROI improve train-only cross-validated performance? Yes — monotonically, across all six candidates.** On the 298 training patients, with the ROI as the only variable, mean patient-level CV ROC-AUC rose steadily as the context factor tightened, from 0.9000 at Phase 23's inherited 2.8 to 0.9374 at 1.25, and CV balanced accuracy rose with it, 0.6999 → 0.7810. The ranking is monotone in both metrics over six points. That is the clearest support H1 could get from train-only data.

**Selected ROI: `context_factor = 1.25`** (train-only, equal-footing comparison at seed 20240517; the rule's 0.005 tie tolerance was not triggered — 1.25 led 1.5 by 0.0070).

**Final validation (99 patients, evaluated once, 3-seed ensemble):**

| | Selected ROI 1.25 | Phase 23 reference ROI 2.8 |
| --- | --: | --: |
| Balanced accuracy | **0.7623** [0.6481, 0.8745] | 0.7560 [0.6410, 0.8730] |
| ROC-AUC | **0.9532** [0.9097, 0.9855] | 0.9348 [0.8776, 0.9793] |

**Comparison with Phase 23** (BA 0.9180, ROC-AUC 0.9475): ROC-AUC is slightly **higher** (+0.0057); balanced accuracy is far **lower** (−0.1557).

**Comparison with the non-circular logistic baseline** (BA 0.9304, ROC-AUC 0.9399): the CNN's ROC-AUC is **higher** (+0.0133) but its balanced accuracy is **much lower** (−0.1680).

**Escalation criterion: FAILED.** The pre-committed bar is baseline BA + the baseline's own 95 % CI half-width = 0.9304 + 0.0375 = **0.9679**. The CNN scored 0.7623, a shortfall of 0.1680. Balanced accuracy remains the primary clinical-performance metric, and a higher ROC-AUC does not substitute for it.

### The one thing a reader should take from this phase

Phase 24 did not make the CNN worse. It measured the same CNN honestly, and in doing so showed that **most of Phase 23's headline balanced accuracy was an artefact of choosing the checkpoint on the metric it then reported, on the split it then reported it on.**

The evidence is the pair of metrics. Phase 23 chose its epoch by maximising patient-level balanced accuracy on these 99 patients and reported 0.9180. Phase 24's checkpoint rule never saw these patients, and the same architecture on the same data reports 0.7623 — while **ROC-AUC barely moved** (0.9475 → 0.9532). A model that had genuinely got worse would have lost discrimination too. It did not. What changed is that the 0.5 operating point is no longer being chosen to flatter the result.

So the CNN's weakness is now localised, and it is not the ROI and not the representation. Discrimination is good and is the best in the programme so far (ROC-AUC 0.9532, PR-AUC 0.9885, both above the classical baseline). The failure is entirely at the **operating point**: at a fixed 0.5 threshold, sensitivity is 0.9747 but **specificity is 0.5500** — 9 of the 20 grade-2/3 patients are called grade 4. That is what balanced accuracy is punishing.

H1 is supported; the CNN still loses. Those are compatible, and both are reported.

---

## 2. What was run

| Stage | Data | Factors | Seeds | Folds | Runs |
| --- | --- | --- | --- | --: | --: |
| A — ROI selection | 298 train patients | all six | 20240517 | 5 | 30 |
| A — seed extension | 298 train patients | 1.25, 2.8 | 20240518, 20240519 | 5 | 20 |
| B — final fit | 298 train patients | 1.25, 2.8 | all three | — | 6 |
| C — evaluation | 99 val patients | 1.25, 2.8 | all three | — | one pass |

Amendment 1 reduced Stage A from the registered 90 runs to 50. Measured cost was ~42 min per (factor, seed) cell on a single Apple MPS device with 8 GB; the full grid was ~12.6 h, and two- and three-way concurrency was tried first and gave no aggregate speedup (53 s/epoch against 29 s serial), so the grid could not be shortened by parallelism. §10 had fixed this fallback in advance.

**What that costs, stated plainly.** The ROI decision rests on **one seed per candidate** (five folds each). The seed extension covers only the two conditions §10 had already named as the Stage C pair, and it is barred from re-opening the ROI choice. Consequently the table in §3 carries **fold variation (n = 5) for all six factors** but **seed variation (n = 3) only for 1.25 and 2.8**.

---

## 3. ROI search — train-only cross-validation

**These are train-only numbers.** The 99 validation patients contributed nothing to this table, to the ROI choice, or to any checkpoint.

| Context | CV BA | CV ROC-AUC | Fold sd (AUC) | Seed variation (AUC sd) | Median box side | Tumour share of crop |
| ------- | ----: | ---------: | ------------: | ----------------------: | --------------: | -------------------: |
| **1.25** | **0.7810** | **0.9374** | 0.0310 | 0.0045 (3 seeds) | 104 px | 13.6 % |
| 1.5 | 0.7477 | 0.9304 | 0.0365 | not measured (1 seed) | 124 px | 9.4 % |
| 1.75 | 0.7374 | 0.9299 | 0.0264 | not measured (1 seed) | 145 px | 6.9 % |
| 2.0 | 0.7394 | 0.9068 | 0.0433 | not measured (1 seed) | 166 px | 5.3 % |
| 2.5 | 0.7123 | 0.9013 | 0.0396 | not measured (1 seed) | 208 px | 3.6 % |
| 2.8 *(Phase 23)* | 0.6999 | 0.9000 | 0.0255 | 0.0027 (3 seeds) | 232 px | 3.1 % |

Selection rule as registered: highest mean patient-level CV ROC-AUC; factors within 0.005 are a tie, and a tie goes to the **larger** factor. 1.25 led 1.5 by 0.0070, so the tie-break was **not** invoked — the tighter ROI won outright on the rule's own terms.

The manipulation is real and large: every crop is resampled to the same 128 × 128, so tightening the context factor from 2.8 to 1.25 raises the tumour's share of the input from 3.1 % to 13.6 %, a 4.4× change, while the cached slice count is identical (5,943) across all six candidates. Only the ROI differed.

### 3.1 An honest limit on the selection

The seed extension undercuts the precision of the *winner*, though not the trend. At cf = 1.25 the three seeds gave CV ROC-AUC 0.9374 / 0.9271 / 0.9287 — a spread of 0.0103, **wider than the 0.0070 margin by which 1.25 beat 1.5**. So:

- **Robust:** tight ROIs (1.25–1.75, ~0.930) beat wide ROIs (2.0–2.8, ~0.900–0.907). The ~0.03 gap is far outside seed noise, and the ordering is monotone over six points.
- **Not robust:** the specific choice of 1.25 over 1.5 or 1.75. Those three are within seed noise of each other.

This was not used to re-select. Amendment 1 froze the ROI on the one seed every candidate ran, before the extension cells existed, precisely so that this could not become a post-hoc choice. For the record: had the rule been recomputed over every cell on disk — a mean comparing a three-seed estimate against four one-seed estimates — it would have returned **1.75** instead. That number is recorded in `grade_resnet18_roi_v2_cv_results.json` under `unbalanced_recomputation_not_the_decision`, and it does not govern, because selecting on it would be selecting on which candidates happened to receive more compute.

### 3.2 Epoch budget

The 15-epoch budget was **not binding**: 1 of 30 selection-seed runs chose the final epoch. Selected epochs were very early — at cf = 1.25 they were [1, 1, 2, 3, 4] — so the model reaches peak held-out discrimination almost immediately and then degrades while training loss keeps falling (0.164 → 0.002 by epoch 10). Stage B epoch counts follow the registered median rule: **2 epochs** for cf = 1.25, **6** for cf = 2.8.

---

## 4. Final validation — one pass, two pre-registered conditions

Patient-level, mean-aggregated, threshold 0.5. Intervals: 2,000-sample patient-level bootstrap, seed 20240517; Wilson for proportions.

### 4.1 Selected ROI, `context_factor = 1.25` (2 epochs, 3-seed ensemble)

| Metric | Point | 95 % CI |
| --- | --: | --- |
| **Balanced accuracy** | **0.7623** | [0.6481, 0.8745] |
| ROC-AUC | 0.9532 | [0.9097, 0.9855] |
| Sensitivity | 0.9747 | [0.9123, 0.9930] |
| **Specificity** | **0.5500** | [0.3421, 0.7418] |
| Precision | 0.8953 | [0.8129, 0.9440] |
| NPV | 0.8462 | [0.5777, 0.9567] |
| F1 | 0.9333 | [0.8903, 0.9708] |
| PR-AUC | 0.9885 | [0.9750, 0.9967] |
| Accuracy | 0.8889 | [0.8119, 0.9368] |

Confusion matrix (rows = true [grade 2/3, grade 4], cols = predicted):

|  | pred 2/3 | pred 4 |
| --- | --: | --: |
| **true 2/3** | 11 | 9 |
| **true 4** | 2 | 77 |

### 4.2 Phase 23 reference ROI, `context_factor = 2.8` (6 epochs, 3-seed ensemble)

| Metric | Point | 95 % CI |
| --- | --: | --- |
| Balanced accuracy | 0.7560 | [0.6410, 0.8730] |
| ROC-AUC | 0.9348 | [0.8776, 0.9793] |
| Sensitivity | 0.9620 | [0.8942, 0.9870] |
| Specificity | 0.5500 | [0.3421, 0.7418] |
| Precision | 0.8941 | [0.8109, 0.9433] |
| NPV | 0.7857 | [0.5241, 0.9243] |
| F1 | 0.9268 | [0.8831, 0.9659] |
| PR-AUC | 0.9838 | [0.9666, 0.9957] |
| Accuracy | 0.8788 | [0.8000, 0.9293] |

Confusion matrix: TN 11, FP 9, FN 3, TP 76.

### 4.3 Attributing the difference

Condition A holds the ROI at Phase 23's value and changes only the protocol; B changes the ROI as well. So:

| Effect | ΔBA | ΔROC-AUC |
| --- | --: | --: |
| **Protocol** (Phase 23 → condition A, ROI fixed at 2.8) | −0.1620 | −0.0127 |
| **ROI** (condition A → condition B) | +0.0063 | +0.0184 |
| Net (Phase 23 → condition B) | −0.1557 | +0.0057 |

The protocol change dominates the balanced-accuracy movement by a factor of ~26. The ROI change is what it claimed to be — a modest, consistent gain, clearest on ROC-AUC (+0.0184) — but it is nowhere near large enough to close a 0.168 gap to the escalation bar, because that gap is not an ROI problem.

---

## 5. Comparison with Phase 23

| | Phase 23 | Phase 24 (selected ROI) |
| --- | --: | --: |
| Balanced accuracy | 0.9180 | 0.7623 |
| ROC-AUC | 0.9475 | 0.9532 |
| Context factor | 2.8 | 1.25 |
| Selected epoch | 5 | 2 |
| Checkpoint chosen on | **validation balanced accuracy** | train-only CV ROC-AUC |
| Seeds | 1 | 3 |

Both metrics are reported and neither is cherry-picked. The two numbers move in opposite directions and the reason is structural: Phase 23's epoch was the argmax of patient-level balanced accuracy over 25 epochs **on these same 99 patients**, so 0.9180 is the maximum of 25 draws of a noisy statistic, reported as if it were one draw. Phase 24 never let the validation split near the checkpoint rule, so 0.7623 is an out-of-selection estimate.

Section 7 quantifies how much room that selection had: within a single run, patient-level balanced accuracy has an epoch-to-epoch standard deviation of ~0.036 and a mean absolute change of ~0.029 between adjacent epochs. Taking the best of 25 such values buys a large amount, and none of it generalises.

**Phase 23's results are not revised.** They stand as recorded. What this phase adds is a measurement of how much of that particular number was selection.

---

## 6. Comparison with the classical baseline, and the escalation decision

The comparison is the **non-circular compartment-free logistic regression** — 13 features, C = 1.0, balanced class weights, threshold 0.5 — rebuilt from the existing Phase 22 feature tables with **no feature re-selection**. Phase 22's circular 0.987 result is not used: `has_enhancing` and `has_necrosis` alone reproduce it, and they are the imaging expression of the WHO CNS 2021 grade-4 criteria, so a model given them is handed the answer.

| | Baseline (logistic, 13 compartment-free features) | CNN (cf 1.25) |
| --- | --: | --: |
| Balanced accuracy | **0.9304** | 0.7623 |
| ROC-AUC | 0.9399 | **0.9532** |

| Escalation | Value |
| --- | --- |
| Rule | CNN BA must exceed baseline BA by more than the baseline's own 95 % CI half-width; ties go to the simpler model (`docs/grade_training_plan.md` §6, reused verbatim) |
| Baseline BA | 0.9304 |
| Baseline 95 % CI half-width | 0.0375 |
| Criterion | CNN BA > **0.9679** |
| CNN BA | 0.7623 |
| Difference | **−0.1680** |
| **Satisfied** | **No** |

No new threshold was invented and no new baseline was constructed after seeing Phase 24 results: the formula and the baseline configuration both predate this phase, and the reproduction returns Phase 23's recorded numbers exactly (0.9304 / 0.9399 / 0.0375).

The CNN's ROC-AUC exceeds the baseline's by 0.0133 and its PR-AUC is 0.9885. **This does not establish superiority.** Balanced accuracy is the primary clinical-performance metric, the CNN loses on it by a wide margin, and the pre-registration is explicit that a ROC-AUC win is not a substitute.

---

## 7. Stability — and the secondary hypothesis

**H2: ROC-AUC is a more stable checkpoint-selection criterion than balanced accuracy. Supported.**

Epoch-to-epoch variability within Stage A runs, measured on the same runs so the comparison is paired:

| Context | BA epoch sd | AUC epoch sd | BA mean abs change | AUC mean abs change | AUC steadier |
| --- | --: | --: | --: | --: | :--: |
| 1.25 | 0.0363 | 0.0275 | 0.0291 | 0.0284 | yes |
| 1.5 | 0.0408 | 0.0253 | 0.0412 | 0.0244 | yes |
| 1.75 | 0.0400 | 0.0221 | 0.0451 | 0.0252 | yes |
| 2.0 | 0.0399 | 0.0256 | 0.0479 | 0.0271 | yes |
| 2.5 | 0.0304 | 0.0307 | 0.0240 | 0.0292 | no |
| 2.8 | 0.0357 | 0.0275 | 0.0330 | 0.0286 | yes |

ROC-AUC is steadier in **5 of 6** candidates, including at cf = 2.8, Phase 23's own ROI (BA sd 0.0357 vs AUC sd 0.0275). Phase 23's observation therefore reproduces independently, on train-only data, without reusing its validation split.

**Seed-to-seed spread on the final validation evaluation** — and this is the sharpest single result in the phase:

| Condition | BA per seed | BA sd | BA range | AUC per seed | AUC sd | AUC range |
| --- | --- | --: | --: | --- | --: | --: |
| cf 1.25 | 0.7623 / 0.6937 / 0.8057 | 0.0461 | **0.1120** | 0.9506 / 0.9380 / 0.9342 | 0.0070 | **0.0164** |
| cf 2.8 | 0.7247 / 0.7747 / 0.7497 | 0.0204 | 0.0500 | 0.9285 / 0.9468 / 0.8968 | 0.0207 | 0.0500 |

At the selected ROI, changing nothing but the random seed moves balanced accuracy by 0.112 while moving ROC-AUC by 0.016 — a factor of seven. **Was the Phase 23 instability reduced? No.** It was measured, and it is worse than Phase 23 could see with one run. Balanced accuracy at a fixed 0.5 threshold is simply not a stable quantity on a 99-patient split with 20 negatives, where one patient crossing the threshold moves specificity by 0.05 and balanced accuracy by 0.025.

The 3-seed ensemble is the pre-registered primary model, which damps this, but the spread is the honest description of what a single run of this pipeline would report.

---

## 8. Calibration — train-only, and it did not help

The Phase 23 procedure is not repeated. Phase 23 fitted temperature scaling on probabilities from a model that had already memorised the patients it was being calibrated on, so its temperature measured nothing. Here the 298 training patients were split 223 / 75 (stratified, seed 20240517), a model was fitted on the 223 under the identical frozen protocol, and the temperature was estimated on the 75 patients that model had never seen. Neither the validation split nor the test split was used to fit anything.

| | Before | After |
| --- | --: | --: |
| Temperature | — | 1.4267 |
| Validation Brier | 0.0744 | 0.0807 |
| Validation ECE | 0.0479 | 0.0854 |
| Validation balanced accuracy | 0.7623 | 0.7623 |

Two findings, both negative and both worth recording:

1. **The honestly-fitted temperature made validation calibration worse** (Brier +0.006, ECE +0.038). A temperature > 1 softens probabilities; it was estimated on a model trained on 223 patients and applied to an ensemble trained on 298, and it does not transfer. This is the opposite of what Phase 23's in-sample temperature appeared to show, which is the point of doing it properly.
2. **Calibration cannot rescue balanced accuracy, in principle.** Temperature scaling is monotone, so it preserves the sign of every logit and cannot move a single prediction at a fixed 0.5 threshold. Balanced accuracy is identical to four decimal places, as the table shows. Any fix for the operating point has to change the *threshold*, not the calibration curve.

Calibration is secondary and altered no selection decision.

---

## 9. Failure analysis

Performed after the Stage C evaluation was frozen. Observational only; the model was not modified.

| Group | n | WHO grades | Median tumour voxels | Median ROI tumour share | Median probability | Exposure |
| --- | --: | --- | --: | --: | --: | --- |
| True positive | 77 | 4 | 76,259 | 0.131 | 0.954 | 53 exposed / 24 unexposed |
| True negative | 11 | 2, 3 | 26,009 | 0.204 | 0.193 | 11 unexposed |
| **False positive** | **9** | 2, 3 | 43,872 | 0.107 | 0.671 | 9 unexposed |
| False negative | 2 | 4 | 47,882 | 0.150 | 0.383 | 1 exposed / 1 unexposed |

Patterns, described and not acted on:

- **Tumour volume separates the errors.** True negatives have a median of 26,009 tumour voxels; the nine false positives have 43,872 — about 1.7× larger — and true positives 76,259. The model's errors on grade-2/3 patients are concentrated in the **largest** low-grade tumours, sitting between the two class medians. Absolute size tracks grade in this cohort and the network appears to use it.
- **ROI tumour share runs the other way.** False positives have the *lowest* median share of the crop that is tumour (0.107) and true negatives the highest (0.204). Because the crop is tumour-relative, a large tumour with diffuse margins can fill less of its own ROI; share and absolute volume are not redundant here, and share alone does not identify the failures.
- **The false negatives are borderline, not confident errors** — median probability 0.383, just under the threshold. Only 2 of 79 grade-4 patients were missed.
- **The errors are a specificity problem, not a ranking problem.** ROC-AUC 0.9532 with specificity 0.5500 means the nine false positives are ranked correctly relative to the true positives but fall on the wrong side of 0.5. Nine patients are the entire difference between BA 0.7623 and something near the baseline.

### Proposals for Phase 25 — recorded, not acted on

1. **Train-only operating-point selection.** The single largest identified deficit is the threshold, not the representation. Choose the decision threshold by patient-level cross-validation inside the 298 training patients (for example maximising CV balanced accuracy, or fixing specificity at a clinically chosen level), pre-register it, and evaluate once. This is the direct, pre-registerable test of whether ROC-AUC 0.9532 can be converted into competitive balanced accuracy. **It must not be tuned on the 99-patient split**, which has now been used for its one evaluation.
2. **Class-balance handling.** `pos_weight = n_neg/n_pos` with 60 negatives against 238 positives, combined with a 2-epoch fit, leaves probabilities compressed toward the positive prior. Balanced sampling or a different loss weighting is worth a pre-registered comparison.
3. **Do not pursue further ROI tightening below 1.25 on this evidence.** 1.25, 1.5 and 1.75 are within seed noise of one another; the gain is in moving away from 2.8, and it appears to have saturated.
4. **The development validation split is exhausted.** It has now had its one evaluation across two conditions. Phase 25 needs either a train-only protocol throughout, or a pre-registered decision to open the test split — which this phase does **not** recommend and did not do.

---

## 10. Exposure analysis

The deployed BraTS21 segmentation model's exposure is **perfectly correlated with grade 4** in the audited population: every exposed patient is grade 4 and no grade-2/3 patient is exposed.

| Group | Patients | Positives | Negatives | Sensitivity | Specificity |
| --- | --: | --: | --: | --: | --- |
| Exposed | 54 | 54 | 0 | 0.9815 | **not estimable** |
| Unexposed | 45 | 25 | 20 | 0.9600 | 0.5500 |

Specificity in the exposed subgroup is reported as non-estimable rather than as a number, because the subgroup contains no negatives — an undefined quantity, not a small one.

**No causal reading is available.** Because exposure and the target coincide, any difference between the groups is equally explained by grade, and nothing here either proves or disproves segmentation bias. The confound is a property of the cohort, and this phase does not claim to resolve it.

---

## 11. Data integrity

| Check | Status |
| --- | --- |
| Frozen manifest hash | `5ca48a57…c4096`, **verified unchanged** at every stage entry |
| Test split | **never opened** — no test directory exists anywhere in the Phase 24 cache tree |
| Test metrics | none calculated |
| Test split used for any selection | no |
| Patient split | 298 / 99 / 98, not regenerated; Stage C refuses a cohort of any other size |
| Follow-up `_FU` studies | excluded; never cached, never in a fold |
| Patient in two splits | none |
| Validation used for ROI selection | no — Stages A and B load `splits=("train",)` only |
| Validation used for checkpoint selection | no |
| Validation evaluations | exactly one pass, two pre-registered conditions |
| Compartment channels | none; input is `[T1c, FLAIR, T2, binary mask]`, asserted at build and load |
| Mask binary | enforced; a non-binary mask raises |
| ROI determinism | byte-identical crops on repeat extraction; label-blindness tested functionally |
| Production | backend, frontend, segmentation and tumour-type classifier unchanged |
| `who_grade` | `not_implemented` |
| Research checkpoint exposed to the application | no |
| Test suite | **786 passed, 3 skipped, 0 failed** |

The structural guarantee is worth naming, because it produced a visible effect: Phase 24 built ROI caches for the **train split only**, and deferred the validation caches until Stage A and B had frozen the two Stage C conditions. The first Stage C attempt therefore *failed with a missing-file error* rather than silently reading validation data. No cache directory for the test split was ever created.

---

## 12. Final decision

**STATE C — the CNN remains unstable and does not improve meaningfully on the primary metric.**

Against the three registered states:

- **Not STATE A.** The escalation criterion failed by 0.1680. The CNN is not declared superior to the compartment-free classical baseline.
- **Not STATE B.** STATE B requires improvement over Phase 23, and on the primary metric there is none: balanced accuracy fell 0.9180 → 0.7623. That the fall is explained by removing Phase 23's circular checkpoint selection makes it interpretable, not an improvement.
- **STATE C.** Balanced accuracy varies by 0.112 across three seeds that differ in nothing else, and it falls far short of the baseline.

No winner is declared on a single metric, and the test split was not opened because ROC-AUC looked promising.

### What was actually learned

The phase's own hypothesis was **supported**, and the CNN **still lost**. Both halves matter:

- **H1 supported.** A tighter ROI does carry more grading signal: train-only CV ROC-AUC is monotone across six candidates, 0.9000 at 2.8 to 0.9374 at 1.25, and the effect survives on validation ROC-AUC (+0.0184 over the 2.8 reference under an identical protocol). Phase 23's inherited 2.8 was, as its own cache manifest warned, the wrong ROI for grading.
- **H2 supported.** ROC-AUC is the steadier criterion, in 5 of 6 candidates across epochs and by a factor of seven across seeds on the final evaluation.
- **And the ROI was never the binding constraint.** Fixing it moved balanced accuracy by +0.006. The binding constraint is the operating point: ROC-AUC 0.9532 with specificity 0.5500. Nine patients out of 99 account for the whole gap to the baseline.

The recommended next step is therefore **not** more ROI search and **not** more architecture: it is a pre-registered, train-only choice of decision threshold, which is the one intervention this evidence identifies and the one that has never been tried. Whether that closes the gap is an open question, and this phase deliberately does not pre-judge it.

---

## 13. Artefacts

Repository (machine-readable):

- `docs/grade_resnet18_roi_v2_preregistration.md` — the protocol, plus Amendment 1
- `docs/grade_resnet18_roi_v2_config.json` — full reproducibility record (§19)
- `docs/grade_resnet18_roi_v2_cv_results.json` — Stage A, per factor and per fold, including the unbalanced recomputation that does not govern
- `docs/grade_resnet18_roi_v2_metrics.json` — Stage C metrics, intervals, escalation, exposure
- `docs/grade_resnet18_roi_v2_failure_analysis.json` — per-patient error analysis
- `docs/grade_resnet18_roi_v2_calibration.json` — train-only calibration
- `docs/grade_resnet18_roi_v2_training_history.json` — per-epoch curves for all 50 Stage A runs and the Stage C fits

On the research volume, `/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_resnet18_roi_v2/`:

`roi_cache/` (six train caches, two with validation), `cv_results/` (10 cells), `predictions/`, `checkpoints/` (6 checkpoints, not in Git), `metrics/`, `configs/`, `logs/`.

Code: `training/grade/roi_v2_cache.py`, `training/grade/roi_v2.py`, `training/grade/roi_v2_report.py`, `backend/tests/test_grade_roi_v2.py`.
