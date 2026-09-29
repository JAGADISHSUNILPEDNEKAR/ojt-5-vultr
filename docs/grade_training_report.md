# Tumour Grade — Training Report (Phase 21)

> **STATUS: BLOCKED AT DATA ACQUISITION. NO GRADE MODEL WAS TRAINED.**
>
> The label/split/exposure layer of the pipeline is complete, verified and
> frozen. Everything that consumes voxels — preprocessing, the three baselines,
> the ResNet-18, calibration, the frozen test evaluation, external validation
> and the production-U-Net comparison — **did not run**, because the UCSF-PDGM
> imaging package cannot be placed on this host.
>
> This report contains **no performance numbers**, because none were measured.
> No plot was generated, because there is nothing to plot. Sections 5–10 and 12
> state what is missing rather than filling it with placeholders.

| | |
|---|---|
| Phase | 21 — implement binary WHO CNS 2021 grade classification |
| Date | 2026-09-30 |
| Outcome | Stop condition hit: `docs/grade_training_plan.md` §1 step 2 (imaging downloaded and inventoried) |
| What is new and verified | Reproduced label audit; frozen patient-level manifest; 44 automated tests |
| What is unchanged | Segmentation U-Net, `models/best_model.pth`, the tumour-type classifier, `backend/app/inference/` — all untouched |
| Production integration | **None.** `who_grade` still returns `status: not_implemented` |

---

## 1. Dataset — and why the imaging is not here

### 1.1 The dataset is correct and its licence is clear

| | |
|---|---|
| Dataset | **UCSF-PDGM** v5 (2025-05-30) |
| Source | TCIA, DOI [10.7937/tcia.bdgf-8v37](https://doi.org/10.7937/tcia.bdgf-8v37) |
| Licence | **CC BY 4.0** + TCIA Data Usage Policy — no application, no DUA, no embargo |
| Label column | `WHO CNS Grade` ∈ {2, 3, 4} |
| Grading edition | WHO CNS 2021 ([doi:10.1093/neuonc/noab106](https://doi.org/10.1093/neuonc/noab106)) |
| Labels obtained | **Yes** — `UCSF-PDGM-metadata_v5.csv`, 58,149 bytes, ordinary HTTPS download |
| Metadata SHA-256 | `afc1c23a0eb0597b56e603741e72f2308b4860281187cd3808e05b7a0116fd78` |
| Imaging obtained | **No** — see §1.2 |

### 1.2 Storage: measured, not quoted

Measured on this host on 2026-09-30:

```text
/System/Volumes/Data   228Gi total   183Gi used   17Gi available   92% capacity
/Volumes/              contains only "Macintosh HD -> /"  (no external volume attached)
ascp / ascli           not installed
/Applications/Aspera*  does not exist
```

Verified against TCIA's two published pages for this collection:

| Fact | Value | Source |
|---|---|---|
| Imaging package size | **142 GB** (collection page, v5) / **156 GB** (wiki page) | TCIA |
| Download mechanism | Single IBM Aspera Faspex package; *"Download and apply the IBM-Aspera-Connect plugin to your browser to retrieve this faspex package"* | TCIA |
| Per-subject or per-file selection | **Not offered** | TCIA (both pages) |
| AWS S3 bucket | **Not offered** | TCIA |
| Direct HTTPS for imaging | **Not offered** | TCIA |
| Direct HTTPS for metadata CSVs | **Yes** (55 KB / 2 KB) | TCIA — used, see §1.1 |

**The deficit.** The pipeline needs five files per patient (`T1`, `T1c`, `T2`,
`FLAIR`, tumour segmentation) — an estimated 25–35 GB of the package. It cannot
fetch only those, because the collection is distributed as one indivisible
package. So the requirement is the **whole package**:

```text
required (external / cloud) :  ~160 GB   (142–156 GB package + working headroom)
available on this host      :    17 GB
deficit                     :  ~143 GB
retained locally afterwards :   1–4 GB   (the ROI cache — this part does fit)
```

### 1.3 The three documented routes, re-evaluated against measurement

`docs/grade_training_plan.md` §2 pre-registered three routes. Their status is now:

| Route | Plan's status | Status now | Why |
|---|---|---|---|
| **A — external volume** | Recommended | **Available, needs hardware** | Requires an external SSD/HDD of ≥160 GB. `/Volumes/` is empty — none is attached. This is the route the plan recommends and nothing contradicts it. |
| **B — selective fetch** | *"depends on a Faspex capability that has not been verified"* | **RULED OUT — capability verified absent** | TCIA offers no per-file or per-subject selection for this collection. The batching strategy the plan hoped for is not possible. |
| **C — cloud preprocessing** | Viable | **Available, needs an off-host runtime** | A Colab/Kaggle/VM session with ≥160 GB of working disk plus Aspera Connect. Cannot be provisioned from this session. |

Route B was the only route that would have fit in 17 GB. Verifying it as
unavailable is the substantive finding of this phase.

### 1.4 The one accessible imaging mirror, and why it cannot substitute

The Hugging Face mirror [`chehablab/UCSF_PDGM`](https://huggingface.co/datasets/chehablab/UCSF_PDGM)
is 1.59 GB and would fit. Its feature schema was read from the Hub API and
confirms `docs/grade_dataset_comparison.md` §2.1 exactly:

```text
volume_id · slice_id · t1 · t1c · t2 · tumor_mask · is_tumorous
tumor_type · who_grade · sex · age          (77,655 slices from 501 volumes)
```

It cannot carry this phase's primary experiment, for reasons that are structural
rather than preferences:

* **No FLAIR.** §8 of the phase brief fixes the input channels as
  `[T1c, FLAIR, T2, tumor_mask]`. One of the four is absent.
* **The mask is binary.** The three compartments (enhancing tumour,
  non-enhancing/necrotic core, FLAIR abnormality) are collapsed. Baselines 1
  and 2 are defined over enhancing / necrotic / oedema volumes and their ratios
  (§9) — those features cannot be computed at all.
* **2-D 240×240 slices.** §7 requires the native FLAIR-space geometry and
  voxel spacing; both are gone.
* **Third-party provenance**, not the collection's investigators.

Using it anyway would mean silently changing the task definition, the feature
set and the storage strategy at once. It is not used. It remains permitted for
one narrow purpose the plan already allows — a training-loop smoke test — and
only after its per-volume `who_grade` is checked against the official CSV for
all 501 volumes.

---

## 2. Label definition — locked and verified

```text
Positive class (1):  WHO CNS 2021 Grade 4
Negative class (0):  WHO CNS 2021 Grade 2 OR Grade 3

Mapping:  2 -> 0     3 -> 0     4 -> 1
```

The three-class grade is preserved in `original_who_grade`, so the original
ground truth is never lost. The mapping exists in exactly one place,
`training/grade/manifest.py::binary_grade`, and is asserted in both directions
by the test suite.

No 3-class production classifier was implemented. The frozen test set holds
only 8 grade-3 patients, which is the pre-registered reason (task definition
§5), unchanged.

**Nothing was inferred.** Verified by the audit's own cross-tabs: grade 4
contains 28 IDH-mutant astrocytomas (not glioblastoma) and grade 2 contains 10
IDH-wildtype cases, so the label is recoverable from neither tumour type nor IDH
status. No HGG→4 or LGG→2 mapping appears anywhere in this phase.

### 2.1 Audit reproduction

`training/grade/audit_grade_labels.py` was re-run from the freshly downloaded
official CSV and the deployed U-Net's own split files. The output is
**byte-identical to the committed `docs/grade_dataset_label_audit.json`**
(compared field by field, ignoring only the timestamp):

| Quantity | Expected (§3 of the brief) | Reproduced | |
|---|---:|---:|:--|
| Studies | 501 | **501** | ✅ |
| Unique patients | 495 | **495** | ✅ |
| Grade 2 patients | 56 | **56** | ✅ |
| Grade 3 patients | 43 | **43** | ✅ |
| Grade 4 patients | 396 | **396** | ✅ |
| Binary negative | 99 | **99** | ✅ |
| Binary positive | 396 | **396** | ✅ |
| Missing grades | 0 | **0** | ✅ |

No material difference. The audit's stop conditions did not fire.

---

## 3. Patient split — frozen

Produced by `training/classification/splitting.py`, **reused unchanged** — there
is no second split implementation for the grade task.

```text
unit        = patient (never study, never slice)
seed        = 20240517
fractions   = 60 / 20 / 20
stratified  = on the 3-class WHO grade, so the 2:3 ratio cannot drift
```

| Split | Expected | Actual | Grade 2 | Grade 3 | Grade 4 | Negative | Positive |
|---|---:|---:|---:|---:|---:|---:|---:|
| TRAIN | 298 | **298** | 34 ✅ | 26 ✅ | 238 ✅ | 60 | 238 |
| VAL | 99 | **99** | 11 ✅ | 9 ✅ | 79 ✅ | 20 | 79 |
| TEST | 98 | **98** | 11 ✅ | 8 ✅ | 79 ✅ | 19 | 79 |

Every expected count matches exactly.

### 3.1 The frozen manifest

| | |
|---|---|
| File | [`grade_manifest.csv`](grade_manifest.csv) — 501 rows, one per study, keyed by patient |
| Lock | [`grade_manifest.lock.json`](grade_manifest.lock.json) |
| Content SHA-256 | `5ca48a57c8247d7eecfba6ed5017dd8295055beae0a12050295a11b9a72c4096` |
| Generator | `training/grade/manifest.py` |
| Determinism | Re-running with the same inputs reproduces the same hash |

Columns: `patient_id`, `study_id`, `original_who_grade`, `binary_grade`,
`t1_path`, `t1c_path`, `t2_path`, `flair_path`, `segmentation_path`,
`dataset_split`, `segmentation_exposure_status`.

**LOCKED.** The lock file records the content hash, and `manifest.py` refuses to
overwrite a manifest whose content changed unless `--approve-change '<reason>'`
is passed, which is recorded in an `amendments` list. A manifest edited after
locking is detected on load.

It lives in `docs/` rather than `data/` deliberately: `/data/` is gitignored in
this repository, and a manifest that is not committed is not frozen.

### 3.2 Duplicate handling

The six documented follow-up studies collapse onto their base patient
(501 studies → 495 patients), and **both studies of each follow-up patient land
in the same partition**, verified per patient:

| Patient | Studies | Split |
|---|---|---|
| `UCSF-PDGM-P0391` | `UCSF-PDGM-391`, `UCSF-PDGM-0391_FU016d` | test |
| `UCSF-PDGM-P0396` | `UCSF-PDGM-396`, `UCSF-PDGM-0396_FU175d` | train |
| `UCSF-PDGM-P0409` | `UCSF-PDGM-409`, `UCSF-PDGM-0409_FU001d` | train |
| `UCSF-PDGM-P0429` | `UCSF-PDGM-429`, `UCSF-PDGM-0429_FU003d` | val |
| `UCSF-PDGM-P0431` | `UCSF-PDGM-431`, `UCSF-PDGM-0431_FU001d` | val |
| `UCSF-PDGM-P0433` | `UCSF-PDGM-433`, `UCSF-PDGM-0433_FU007d` | train |

Patients appearing in more than one split: **0**.

### 3.3 The path columns are empty on purpose

`paths_resolved: false`. The five imaging paths per patient are blank, not
guessed, for two independent reasons:

1. The imaging is not on this host (§1.2).
2. The per-sequence filename pattern inside the package is **not verified from a
   primary source** — TCIA documents only `*tumor_segmentation.nii.gz`.
   `grade_training_plan.md` §3.1 requires reading that pattern off the delivered
   package; §20 of the brief makes an undocumented preprocessing assumption a
   stop condition.

Resolving them later is a recorded amendment that bumps the lock, not a silent
edit.

---

## 4. Preprocessing — specified, not implemented

**Not implemented and not run.** Writing a preprocessing module now would mean
committing, untested against a single real volume, to: the filename pattern, the
segmentation's integer label values (BraTS-style `1/2/4` vs `1/2/3` — the plan
explicitly refuses to assume either), the native FLAIR-space affine, and the
per-case voxel spacing. Each is a §20 stop condition on its own.

The specification it will implement is unchanged from
`grade_training_plan.md` §3.2, and the context factor remains a
validation-set decision rather than an inherited constant (2.8 was selected for
tumour *type*, where location is the cue; grade is cued by enhancement and
necrosis inside the tumour).

---

## 5. Baselines — not run

| Baseline | Status | Blocked on |
|---|---|---|
| **0 — majority class** | **Not run** | Nothing conceptually — but it is reported only beside the others, never alone, since its balanced accuracy is 0.500 by construction and quoting it in isolation is noise |
| **1 — logistic regression on segmentation-derived features** | **Not run** | Tumour / enhancing / necrotic / oedema volumes and their ratios all require the three-compartment expert mask |
| **2 — gradient boosting, same features** | **Not run** | Same |

No feature was computed, so no coefficient, no importance and no metric is
reported. Baseline 1 is not a formality here: the plan rates it a genuine
candidate to win, because the compartment volumes are physically what
radiological grading leans on, and n≫p is achievable at 495 patients.

---

## 6. CNN — not run

ResNet-18, 2-D tumour ROI, channels `[T1c, FLAIR, T2, mask]`, ImageNet
initialisation — **not built, not trained, no checkpoint exists.**

Recorded for when it does run, because it is a claim that is easy to inflate:
ImageNet initialisation is **natural-image** pretraining. It is not
medical-image pretraining and will not be described as such.

No 3-D CNN was introduced in this phase, per §8 of the brief.

---

## 7. Metrics — none measured

No balanced accuracy, sensitivity, specificity, PPV, NPV, F1, ROC-AUC, PR-AUC,
accuracy or confusion matrix is reported, because no model produced a
prediction. The primary metric remains **balanced accuracy**, fixed by the
class prior (396 positive / 99 negative).

---

## 8. Confidence intervals — none computed

The pre-registered method is unchanged: Wilson intervals for single
proportions, patient-level bootstrap for composite metrics. The prohibition
stands — no interval may ever be computed treating slices as independent
patients, since ~20 slices per patient would shrink every interval by roughly
4× for free.

---

## 9. Calibration — not evaluated

The number to beat is the released tumour-type classifier's **ECE = 0.1111**,
with a target of **ECE ≤ 0.05**. No ECE, Brier score or reliability curve was
computed. If temperature scaling is used it will be fitted on **validation data
only**.

---

## 10. External validation — not performed

BraTS-TCGA-GBM + BraTS-TCGA-LGG (~167 subjects, 1.3 GB, CC BY 3.0) was **not
downloaded, not inspected and not evaluated**. It is deliberately left untouched
rather than explored early: repeatedly inspecting an external set while
developing turns it into a second validation set.

The label caveat is restated now so it is not discovered later: TCGA provides
**WHO 2007 histological** grade via a GDC clinical join (TCGA-GBM =
glioblastoma; TCGA-LGG = `neoplasm_histologic_grade` G2/G3). That is **not** WHO
CNS 2021. `HGG → grade 4` and `LGG → grade 2` will not be performed. Any
external result will be labelled with the grading edition the external dataset
actually provides.

---

## 11. Segmentation-exposure analysis — computed, and it is a confound

This is the one analysis in §5 of the brief that **did** complete, because it
needs only metadata and the deployed model's own split files.

### 11.1 Provenance of the exposure join

The BraTS 2021 case lists used are from the run directory
`run_20260922_100527` (1001 train / 250 val, split seed 42). That run's
`unet3d_brats_weights.pth` was loaded and its 72 weight tensors compared
element-wise against the deployed `models/best_model.pth`:

```text
deployed best_model.pth weights identical to run artefact:  True
```

So the exposure flag is joined against the split of the model that is actually
deployed, not a similar one.

### 11.2 The result

A patient is `exposed` if any of their studies carries a `BraTS21 ID` that was
in the deployed U-Net's train or validation split.

| | Patients | Grade 2 | Grade 3 | Grade 4 |
|---|---:|---:|---:|---:|
| **Exposed** | **260** | 0 | 0 | **260** |
| **Unexposed** | 235 | 56 | 43 | 136 |

### 11.3 Why this is not an experiment

**Exposure is perfectly correlated with the positive class.** Every exposed
patient is grade 4; no grade-2 or grade-3 patient is exposed. Consequences,
recorded before any number exists:

* An exposure-stratified comparison **cannot** be read as an independent
  measurement of a segmentation-exposure effect. The exposed stratum is a
  pure-positive set, so it has no specificity to measure, and any difference
  between strata is inseparable from the difference between grade 4 and
  grade 2–3.
* This is why §6 of the brief is non-negotiable: the primary experiment trains
  on the dataset's **expert-corrected** masks, so exposure never enters the
  primary ground truth. The production-U-Net mask is a separate, secondary
  measurement.
* The variable is carried in the frozen manifest as a first-class column, not
  a footnote.

### 11.4 Production-U-Net comparison — not run

The expert-mask vs production-U-Net-mask comparison (§16 of the brief) requires
both mask sources on the same test patients. Neither exists locally. **Not run.**

---

## 12. Failure cases — none to analyse

No prediction was made, so there is no misclassified patient. The per-patient
error table specified in `grade_training_plan.md` §10 is not populated. No
radiological narrative is invented in its place.

---

## 13. Limitations

Limitations established by this phase, as opposed to inherited:

1. **The imaging is inaccessible from this host, and the cheap route is gone.**
   Route B (selective fetch) is now verified impossible, not merely unverified.
   The remaining routes both need hardware or a runtime this session does not
   have.
2. **The only accessible mirror cannot carry the task.** No FLAIR and a binary
   mask remove one required input channel and every compartment feature.
3. **The exposure confound is structural, not fixable by analysis.** 260/495
   patients were seen by the deployed U-Net and all are grade 4. No
   stratification recovers an unconfounded estimate from this dataset.
4. **Filename and label-value conventions inside the package remain
   unverified**, so preprocessing cannot be written honestly yet.
5. **Test coverage is partial by necessity.** The label/split/exposure layer is
   tested (44 tests). Preprocessing determinism, mask handling, checkpoint
   loading, inference output schema, calibration and metric calculation are
   **not** tested, because the modules do not exist. Tests asserting on absent
   code would be theatre; the gap is recorded here instead of being papered over.

Inherited limitations are unchanged and still apply: 80 % of patients are grade
4; 43 grade-3 patients is too few for a released 3-class grader; single
institution and single scanner mean internal test performance will overstate
deployment performance.

---

## 14. Final model-selection decision

**No model was selected, because no model was trained.**

The model-selection gate (§11 of the brief) is untouched and still binding: the
CNN replaces the classical baseline only if its validation balanced accuracy
exceeds the baseline's by more than the 95 % CI half-width of the baseline's
estimate, computed by patient-level bootstrap; ties go to the simpler model.
That rule was fixed before any number existed and no number exists yet, so there
was nothing to rationalise.

**Production integration: none.** `who_grade` still returns
`status: not_implemented`. The segmentation U-Net, `models/best_model.pth`, the
tumour-type classifier and `backend/app/inference/` are unmodified — confirmed
by the full existing test suite passing (556 passed, 3 skipped; the 3 skips are
pre-existing and require an optional candidate checkpoint).

### What is required to unblock

One of:

* **Route A** — attach an external volume of **≥160 GB**, install IBM Aspera
  Connect, retrieve the Faspex package to that volume, run inventory and
  preprocessing against it, and keep only the 1–4 GB ROI cache on the internal
  disk. This is the plan's recommended route and the only fully local one.
* **Route C** — run acquisition and preprocessing on a cloud runtime with
  ≥160 GB of working disk and Aspera Connect, then transfer back only the ROI
  cache.

Freeing ~143 GB on the internal disk is not proposed: the space is occupied by
unrelated user files, and deleting them is out of scope.

Once imaging is present, the pipeline resumes at
`grade_training_plan.md` §1 step 3 (per-case modality and mask verification).
Steps 1, 4 and 5 — audit, split and the leakage check — are **already done and
frozen** by this phase and do not need to be repeated.

---

## 15. Artefacts

| Artefact | Status |
|---|---|
| [`grade_manifest.csv`](grade_manifest.csv) | **Written and locked** |
| [`grade_manifest.lock.json`](grade_manifest.lock.json) | **Written** |
| [`grade_dataset_label_audit.json`](grade_dataset_label_audit.json) | **Reproduced byte-identically** (unchanged) |
| [`grade_experiment_results.json`](grade_experiment_results.json) | **Written** — machine-readable blocked status + reproducibility metadata |
| [`grade_model_card_update.md`](grade_model_card_update.md) | **Written** |
| `training/grade/manifest.py` | **New** |
| `backend/tests/test_grade_manifest.py` | **New** — 44 tests, all passing |
| `grade_confusion_matrix.png` | **Not generated — no predictions exist** |
| `grade_roc_curve.png` | **Not generated — no predictions exist** |
| `grade_pr_curve.png` | **Not generated — no predictions exist** |
| `grade_calibration.png` | **Not generated — no predictions exist** |

The four plots are absent rather than empty. An axes-only figure titled "ROC
curve" in a results directory reads as a result that underperformed, which would
be a more misleading artefact than no file at all.

---

## 16. Reproducing this report

```bash
# 1. Labels (58 kB, ordinary HTTPS — no Aspera needed)
curl -O https://www.cancerimagingarchive.net/wp-content/uploads/UCSF-PDGM-metadata_v5.csv

# 2. Reproduce the label + exposure audit
python training/grade/audit_grade_labels.py \
    --metadata UCSF-PDGM-metadata_v5.csv \
    --seg-train-cases <seg-run-dir>/train_cases.csv \
    --seg-val-cases   <seg-run-dir>/val_cases.csv \
    --out docs/grade_dataset_label_audit.json

# 3. Rebuild the frozen manifest (refuses to change it silently)
python training/grade/manifest.py \
    --metadata UCSF-PDGM-metadata_v5.csv \
    --seg-train-cases <seg-run-dir>/train_cases.csv \
    --seg-val-cases   <seg-run-dir>/val_cases.csv

# 4. Tests
python -m pytest backend/tests/test_grade_manifest.py -q     # 44 passed
python -m pytest backend/tests -q                            # 556 passed, 3 skipped
```

`<seg-run-dir>` is the deployed segmentation run's artefact directory — the one
whose `unet3d_brats_weights.pth` is bit-identical to `models/best_model.pth`.

Environment recorded for this run: Python 3.14, torch 2.14.0, numpy 2.5.3,
scikit-learn 1.9.1, nibabel 5.4.2, macOS 15 (Darwin 25.6.0), arm64, MPS
available, no CUDA. Neither torch nor a GPU was exercised — this phase ran
pure-CPU CSV work.

---

## 17. Terminology

The output of this task, when it eventually exists, is

```text
AI-assisted WHO CNS 2021 grade classification
```

It is **not** a diagnosis, not a stage, and not a treatment recommendation. It
is a research and decision-support output that requires review by a qualified
medical professional.
