# Tumour Grade — Training Plan

**Phase 8–12 and 16–17 deliverable. Research artefact. Nothing here has been
executed: no grade data has been downloaded, no grade model has been trained,
and the production API is unchanged.**

Read [`grade_dataset_comparison.md`](grade_dataset_comparison.md) (dataset) and
[`grade_task_definition.md`](grade_task_definition.md) (task, splits, metrics)
first. This document is the execution plan and the order it must run in.

---

## 1. The gate before anything runs

```text
1. label audit reproduced independently        →  training/grade/audit_grade_labels.py
2. imaging downloaded and inventoried          →  §2
3. per-case modality + mask presence verified  →  §3.1
4. patient split written and committed         →  task definition §4
5. leakage audit PASS                          →  task definition §4.3
   ─────────────────────────────────────────────────────────────
6. ONLY THEN: baseline                         →  §6
```

Steps 1–5 produce files and assertions, not models. If step 5 fails, nothing
downstream runs.

---

## 2. Data acquisition — the one open logistics item

| | |
|---|---|
| Package | UCSF-PDGM v5, TCIA, **142 GB**, IBM Aspera Connect / Faspex |
| Free disk on this host | **21 GB** (`/System/Volumes/Data`, 90 % used) |
| What the pipeline actually needs | 5 files per patient: `T1`, `T1c`, `T2`, `FLAIR`, tumour segmentation — roughly 25–35 GB, still above the free space |
| What the pipeline needs *after* preprocessing | A ROI cache of **1–4 GB** (§3.2) |

Three viable routes; pick one before starting, and record which one was used:

| Route | How | Cost |
|---|---|---|
| **A — external volume (recommended)** | Download the package to an external SSD, run the preprocessing script against it, keep only the ROI cache (1–4 GB) on the internal disk | Needs ~150 GB of external storage; fully local; no third party |
| **B — selective fetch** | If Faspex permits per-file selection, fetch only the 5 needed files per patient in batches of ~50 patients, preprocess, delete the raw volumes, repeat | Lowest storage; **depends on a Faspex capability that has not been verified** |
| **C — cloud preprocessing** | Download and preprocess on a Colab/Kaggle VM, then bring back only the ROI cache | Moves the disk problem off the laptop; adds a data-transfer step to justify |

The Hugging Face 2-D mirror (1.6 GB) is **not** one of the routes for the real
run — it has no FLAIR and no compartment labels
([`grade_dataset_comparison.md`](grade_dataset_comparison.md) §2.1). It is
permitted for a single purpose: a smoke test of the training loop before the
large download, and only after its per-volume `who_grade` has been checked
against the official CSV for all 501 volumes.

**Free-disk guard:** the preprocessing script refuses to start if free space is
below the cache estimate plus 5 GB, rather than dying halfway through case 300.

---

## 3. Dataset adapter

### 3.1 Inventory and verification (before preprocessing)

Per patient, assert and record: the four modality files exist and open; the
segmentation file exists; all five share one shape and affine; the segmentation
is non-empty; label values are within the declared set. Anything that fails is
**excluded and listed** in the inventory JSON with the reason — never silently
dropped, never imputed.

Two specifics are deliberately left unstated because they have not been verified
from a primary source, and both are checked on download rather than assumed:

* the exact per-sequence filename pattern (TCIA confirms only
  `*tumor_segmentation.nii.gz`);
* the integer label values used inside the segmentation (BraTS-style `1/2/4`
  vs `1/2/3`). The adapter reads the actual unique values and maps them
  explicitly; it does not assume the BraTS convention.

### 3.2 Preprocessing (identical at train and inference time)

```text
NIfTI (4 modalities + mask)
  → reorient to canonical RAS                    (in memory; nibabel)
  → tumour bounding box from the mask
  → square the box, scale by context_factor, clamp to the volume
  → crop each modality; resample to a fixed ROI size
  → per-crop percentile clip (0.5 / 99.5) → min-max to [0,1], per modality
  → stack [T1c, FLAIR, T2, T1, mask channels] as configured
  → write to the ROI cache, keyed by patient + split
```

This reuses the released classifier's ROI approach on purpose: it is the device
that makes a model trained in one spatial domain applicable in another, it is
already tested, and it keeps grid geometry out of the model's input. The context
factor is re-swept for **this** task on validation data — 2.8 was selected for
tumour *type*, where location is the cue; grade is cued by enhancement and
necrosis inside the tumour, so the optimum may well be tighter. It is a
validation decision, not an inherited constant.

Cache size estimate: 2-D, ~20 slices/patient, 128×128, 4 channels, float16
≈ **1.3 GB**; 3-D, 96³ crops, 4 channels, float16 ≈ **3.5 GB**.

---

## 4. Phase 8 — model design, compared honestly

| | **A — whole-slice 2D** | **B — ROI 2D, multi-modal** | **C — 3D multi-modal CNN** | **D — segmentation-derived features + classical model** |
|---|---|---|---|---|
| Input | Whole axial slice | Tumour ROI crop, 4 modalities + mask | 4-modality 3D ROI or whole volume | ~30 scalar features per patient |
| Fit to dataset size (495 patients) | Poor — most capacity spent on anatomy | **Good** — thousands of ROI samples, small input | **Poor** — 495 3-D samples is very few for a 3-D CNN trained from scratch | **Best** — n ≫ p is achievable |
| Available modalities | uses 4 | uses 4 | uses 4 | uses 4 + compartment volumes |
| GPU requirement | Low | **Low — trains on MPS** | High — Colab/Kaggle; hours per run | **Negligible — seconds on CPU** |
| Leakage risk | **High** — learns scanner / field-of-view / site | Low — grid and skull cropped away | Medium | Low |
| Reproducibility | Medium | High | Low locally | **Highest** — deterministic, inspectable |
| Expected generalisation | Poor | Medium | Unknown at this n | Medium — features are physically meaningful (enhancement, necrosis, oedema) |
| Interpretability | Low | Low | Low | **High** — coefficients are readable |
| Verdict | **Rejected** | **Primary candidate** | **Deferred** — only if B beats D by a margin that justifies it | **Mandatory baseline, and a genuine candidate to win** |

### Why D is first and not an afterthought

Radiological grading of diffuse glioma leans on exactly what the provided
segmentation already delineates: contrast enhancement, necrotic core, and the
extent of FLAIR abnormality. A model over features such as

```text
enhancing volume · necrotic volume · FLAIR-abnormality volume
enhancing / total-tumour ratio · necrotic / enhancing ratio
T1c intensity statistics inside the enhancing compartment
FLAIR-abnormality / tumour-core ratio · surface-to-volume · largest cross-section
```

is patient level by construction (no aggregation rule to choose), needs no GPU,
has confidence intervals that mean something at n=495, and is trivially
auditable. If a ResNet cannot beat it, the ResNet does not ship. Age is
available and is a known grading correlate — it is therefore evaluated **both
with and without**, and if it is included the model card says so plainly, since
a model that is partly an age model must not be described as an imaging model.

### If B is selected

ResNet-18 (ImageNet-initialised, first conv adapted to the channel count) on
128×128 ROI crops, channels `[T1c, FLAIR, T2, tumour mask]`, per-slice
prediction, patient aggregation per task-definition §8. This reuses the released
classifier's proven configuration **without touching it** — a separate config
module, a separate checkpoint, a separate fingerprint, and no import from
`app/inference/classification/`.

---

## 5. Phase 9 — hardware

| Model | Local Apple Silicon MPS? | Notes |
|---|---|---|
| **D — feature baseline** | **Yes** — CPU, seconds | scikit-learn 1.9.1 already present |
| **B — ROI 2D ResNet-18** | **Yes** | ~10k ROI samples/epoch at 128×128; torch 2.14.0 with `mps` available and verified on this host. Minutes per epoch; a full run with early stopping is well under an hour |
| **C — 3D multi-modal** | **No** — plan for Colab/Kaggle | 4×96³ inputs, 495 samples; MPS lacks efficient 3-D throughput. A complete, seed-pinned notebook is the deliverable so the run is reproducible off-host |
| Preprocessing | Yes, but I/O-bound | The 142 GB read is the slow part, not the compute |

**The task is not downgraded to fit the hardware.** The choice of a binary
target is driven by the grade-3 patient count (task definition §5), not by the
laptop; the choice of B over C is driven by n=495, not by MPS. If C were the
scientifically right answer, the deliverable would be the Colab notebook.

---

## 6. Phase 10 — baseline first, and the escalation rule

```text
Step 0   Majority-class constant           balanced accuracy = 0.500 by construction
Step 1   D : logistic regression on segmentation-derived features (L2, class-weighted)
Step 2   D': gradient boosting on the same features
Step 3   B : ROI 2D CNN
Step 4   C : 3D CNN — only if step 3 clears the bar below
```

Recorded for every step, on validation: accuracy, balanced accuracy, macro F1,
per-class recall, confusion matrix, ROC-AUC, PR-AUC, ECE, plus wall-clock and
parameter count.

**Escalation rule, fixed now so it cannot be rationalised later:** a more complex
model replaces a simpler one only if its **validation balanced accuracy exceeds
the simpler model's by more than the 95 % CI half-width of the simpler model's
estimate**, computed by bootstrap over validation patients. Ties go to the
simpler model. This is written down before any number exists precisely so that
it cannot be adjusted once they do.

---

## 7. Phase 11 — training pipeline

Layout, mirroring the released classifier so the two are structurally familiar
but share no code path:

```text
training/grade/
  config.py              frozen train↔inference contract + compat fingerprint
  audit_grade_labels.py  the label/leakage audit (exists; no model, no download)
  inventory.py           per-case verification, exclusion list
  prepare_dataset.py     download-side preprocessing → ROI cache
  splitting.py           re-exports the released patient-split functions
  features.py            segmentation-derived features (baseline D)
  baseline.py            steps 0–2
  dataset.py             torch Dataset over the ROI cache
  train.py               step 3
  evaluate.py            validation metrics; the only thing run during development
  release_evaluation.py  the single frozen test-set evaluation
  external_validation.py TCGA external set
  calibration.py         ECE, reliability diagram, temperature scaling
  error_analysis.py      per-patient error table
```

Training configuration, with its justification:

| Element | Choice | Why |
|---|---|---|
| Optimiser | AdamW | Default that works; not tuned before a baseline exists |
| LR schedule | Cosine with warm-up **or** plateau-based — chosen on validation | Not both, and not "because everyone does it" |
| Early stopping | On validation balanced accuracy, patience 8, best-checkpoint restore | Matches the released pipeline; prevents test-driven epoch choice |
| Class balancing | Weighted loss **or** balanced sampler, compared on validation; possibly neither | The primary metric is already balance-aware |
| Augmentation | Flips, small rotations, intensity jitter — each kept only if it improves validation | Never a fixed recipe |
| Mixed precision | Only if it measurably helps on the target device | MPS autocast behaviour is not assumed |
| Seeds | Every run seeded; the seed is written into the checkpoint | |
| Checkpoint selection | Best validation balanced accuracy, ties → earlier epoch | |
| Checkpoint contract | A `grade_compat_fingerprint` over class ordering, label mapping, preprocessing geometry, channel order and network shape — the loader refuses a mismatch | Exactly the mechanism that protects the released classifier |

### 7.1 Mask-source policy (non-negotiable)

| Stage | Mask source |
|---|---|
| Training, validation, model selection | **Dataset's expert-corrected segmentation** |
| Frozen test — measurement A | Dataset's segmentation |
| Frozen test — measurement B | **Production 3D U-Net**, run unmodified, on the same test patients |
| Reporting | A and B side by side; B additionally split into U-Net-exposed vs unexposed patients |

The U-Net is used for inference only. It is not retrained, not fine-tuned, and
its checkpoint is not touched.

---

## 8. Phase 16 — external validation

### 8.1 Primary external set — BraTS-TCGA-GBM + BraTS-TCGA-LGG

| | |
|---|---|
| Source | TCIA analysis results, CC BY 3.0, DOIs [10.7937/K9/TCIA.2017.KLXWJJ1Q](https://doi.org/10.7937/K9/TCIA.2017.KLXWJJ1Q) and [10.7937/K9/TCIA.2017.GJQ7R0EF](https://doi.org/10.7937/K9/TCIA.2017.GJQ7R0EF) |
| Size | 102 + 65 = **167 subjects**, 767 MB + 536 MB — fits local disk comfortably |
| Content | Skull-stripped, co-registered T1/T1Gd/T2/FLAIR NIfTI + expert-corrected segmentation labels |
| Label | **Joined from GDC clinical data** on the TCGA barcode: TCGA-GBM → glioblastoma; TCGA-LGG → `neoplasm_histologic_grade` G2/G3 |
| Label edition | **WHO 2007 histological.** Not WHO CNS 2021 |
| Domain shift | Multi-institution, multi-scanner, 2000s-era acquisitions — a genuine shift from single-scanner 2015–2021 UCSF data |

It is used **once**, after the internal test evaluation, and **never merged into
training**. Reported: internal test performance, external performance, and the
difference, each with CIs.

Two honest caveats that will be printed with the result, not discovered
afterwards:

1. **Label-edition mismatch.** Part of any performance drop is re-grading, not
   domain shift: a TCGA "G2/G3" IDH-wildtype astrocytoma would be grade 4 under
   WHO CNS 2021. A sensitivity analysis re-labels the subset for which IDH
   status is available in GDC under CNS 2021-approximate rules and reports both
   numbers. Neither is presented as the "corrected" one.
2. **Segmentation-stage contamination.** These TCGA cases are inside BraTS
   2021, which the production U-Net trained on. Grade labels do not leak — the
   grade model has never seen these patients — but measurement B's masks are
   flattered. The exposure flag is recorded per case and reported.

### 8.2 Optional second external set — BraTS 2020

Only if access is granted (CBICA IPP, manual approval). If used:

* it is reported as **high-grade vs low-grade (HGG/LGG)**, in its own
  vocabulary, never as WHO grades;
* before use, an overlap audit runs: match each BraTS 2020 case to its BraTS
  2021 counterpart by correlation of downsampled volumes (both live on the same
  atlas grid), then assert that no matched case is one of the 298 UCSF BraTS21
  IDs. A non-empty intersection means training-set patients would be scored as
  "external", and the set is dropped rather than caveated.

### 8.3 If external validation becomes impossible

If neither external set can be obtained, the limitation is stated in the model
card in exactly these terms: *no external validation was performed; all reported
performance comes from one institution and one scanner, and generalisation is
unmeasured.* No substitute is invented — an internal split held out "extra hard"
is not external validation.

---

## 9. Phase 12 — the test-set rule

Prohibited, without exception:

```text
test-driven hyperparameter selection      test-driven augmentation selection
test-driven architecture selection        test-driven preprocessing selection
test-driven aggregation selection         test-driven threshold selection
test-driven calibration fitting           test-driven early stopping
```

Enforcement, mechanical rather than aspirational:

* `evaluate.py` accepts `train`/`val` only; it raises on `test`.
* `release_evaluation.py` is the only reader of the test split; it loads a
  frozen checkpoint plus a frozen config and writes a timestamped artefact.
* Its output records the checkpoint SHA-256, the config fingerprint, the split
  file hash and the aggregation rule, so a second run on a changed pipeline is
  visibly a different evaluation.
* If the test evaluation runs more than once, **every** run is published, in
  order, with what changed between them. A quietly re-run test set is worse
  than a bad number.

---

## 10. Phase 17 — error analysis

For every misclassified **patient** in the frozen test set, record what is
measurable:

```text
patient id · true grade · predicted grade · predicted probability · margin
tumour volume (total, enhancing, necrotic, FLAIR-abnormality)
enhancing fraction · necrotic fraction
number of usable slices · ROI crop size before resampling
mask source (A / B) and, for B, Dice between the U-Net mask and the dataset mask
U-Net exposure flag · IDH status · age · sex
```

Then report **only measured associations** — e.g. "of the 4 lower-grade patients
predicted grade 4, 3 had an enhancing volume above the lower-grade 90th
percentile" — with the count and the denominator. No radiological narrative is
invented to explain an individual case; the dataset does not contain the clinical
context that would justify one, and this repository's v1 error analysis already
sets that precedent.

---

## 11. Reproducibility requirements

A release is not complete until: the checkpoint is committed with an embedded
config fingerprint and its own metrics; `release_evaluation.py` re-derives the
published numbers from the committed checkpoint with max |Δ| = 0; the split file
and the exclusion list are committed; the leakage audit JSON is committed; and
the environment (torch version, device, seeds) is recorded in the artefact.
This is the bar the tumour-type classifier already meets, and the grade model
does not get a lower one.

---

## 12. Phase 19 — integration is out of scope until all ten conditions hold

No production code changes in this phase. The API today returns

```json
"who_grade": { "status": "not_implemented", "reason": "..." }
```

and it keeps returning that. When (and only when) dataset, labels, split,
training, validation, test, calibration, limitations, reproducibility and a
demonstrated real-MRI inference are all done, the field may become

```json
"who_grade": { "status": "research_not_available" }
```

as a placeholder, and later a real payload whose display is fixed as:

```text
AI model prediction:  WHO CNS 2021 Grade 4
Confidence:           XX %
Research / decision-support only. Not a diagnosis.
Requires review by a qualified medical professional.
```

A fabricated grade, a placeholder that renders like a prediction, or a grade
shown for a non-glioma case are all release blockers, not polish items.

---

## 13. Effort estimate

| Step | Wall-clock | Blocking on |
|---|---|---|
| Independent label-audit reproduction | minutes | nothing |
| Download + inventory | hours to a day | storage route (§2) |
| Preprocessing → ROI cache | 1–3 hours | I/O |
| Split + leakage audit | minutes | preprocessing |
| Baseline D | minutes | cache |
| Model B | 1–2 hours per run | cache |
| Aggregation + calibration selection | ~1 hour | B |
| Frozen test evaluation | minutes | everything above |
| External validation (TCGA + GDC join) | half a day | download + barcode join |
| Docs, model card, error analysis | half a day | results |
