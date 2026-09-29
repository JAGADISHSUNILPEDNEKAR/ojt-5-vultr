# Model Card Update — Tumour Grade Classifier (Phase 21)

**Applies to:** [`grade_model_card.md`](grade_model_card.md)
**Date:** 2026-09-30
**Phase:** 21 — implement binary WHO CNS 2021 grade classification

---

## 1. The card's headline status is unchanged, and still correct

> **STATUS: NO MODEL EXISTS.**

Phase 21 did not change this. No grade model was trained, no checkpoint was
written, and every performance field in the card still reads *"not measured — no
model trained"*. **No field in the card was filled by this phase**, and none
should be: `training/grade/release_evaluation.py` still does not exist.

The card remains a **pre-registration**. Its value is that it was written before
any number existed; Phase 21 produced no number, so there was nothing to
reconcile and nothing to rationalise.

---

## 2. What Phase 21 adds to the card's evidence base

Three things moved from *planned* to *verified*, and the card's dataset and
split sections can now cite artefacts instead of projections.

### 2.1 The label audit is reproduced, not merely quoted

Re-run from a freshly downloaded `UCSF-PDGM-metadata_v5.csv`
(SHA-256 `afc1c23a0eb0597b56e603741e72f2308b4860281187cd3808e05b7a0116fd78`),
the audit output is **byte-identical** to the committed
[`grade_dataset_label_audit.json`](grade_dataset_label_audit.json).

501 studies → 495 patients; grade 2 = 56, grade 3 = 43, grade 4 = 396;
binary 396 positive / 99 negative; 0 missing grades.

### 2.2 The patient split is no longer "projected" — it is frozen

| Artefact | Value |
|---|---|
| [`grade_manifest.csv`](grade_manifest.csv) | 501 rows, 495 patients |
| [`grade_manifest.lock.json`](grade_manifest.lock.json) | lock file |
| Content SHA-256 | `5ca48a57c8247d7eecfba6ed5017dd8295055beae0a12050295a11b9a72c4096` |
| TRAIN / VAL / TEST | 298 / 99 / 98 patients |
| Patients spanning >1 split | **0** |

The manifest cannot change silently: `training/grade/manifest.py` refuses to
overwrite a locked manifest whose content differs unless an explicit
`--approve-change '<reason>'` is supplied, and the reason is recorded in an
`amendments` list.

### 2.3 The segmentation-exposure confound is now a first-class, provenance-checked column

| | Patients | Grade 2 | Grade 3 | Grade 4 |
|---|---:|---:|---:|---:|
| Exposed to the deployed U-Net | **260** | 0 | 0 | **260** |
| Unexposed | 235 | 56 | 43 | 136 |

The join was made against the deployed model's *own* split files, and that
provenance was verified rather than assumed: the run artefact's 72 weight
tensors are element-wise identical to `models/best_model.pth`.

**Wording obligation added to the card's limitations.** Because every exposed
patient is grade 4 and no lower-grade patient is exposed, exposure is perfectly
correlated with the positive class. Any future exposure-stratified result must
be described as *confounded with the target*, never as an independent
measurement of a segmentation-exposure effect.

---

## 3. A limitation Phase 21 established that the card should carry

The card's dataset section lists the 142 GB download as a logistics item. It is
now sharper than that, and one mitigation is gone:

* The collection is distributed as a **single, indivisible IBM Aspera Faspex
  package**. TCIA offers no per-subject or per-file selection, no S3 bucket and
  no direct HTTPS for the imaging (metadata CSVs excepted).
* The plan's **Route B (selective fetch)** — the only route that would have fit
  in this host's 17 GiB of free space — is therefore **ruled out**, not merely
  unverified as the plan recorded it.
* Remaining routes both require resources this host does not have: an external
  volume of ≥160 GB, or a cloud runtime with ≥160 GB of working disk.

Full measurements are in [`grade_training_report.md`](grade_training_report.md) §1.

---

## 4. The accessible mirror does not become a fallback

The card names UCSF-PDGM as the dataset. That does not change. The Hugging Face
mirror `chehablab/UCSF_PDGM` (1.59 GB) would fit on disk, and its schema was
confirmed from the Hub API: `t1`, `t1c`, `t2`, binary `tumor_mask`, `who_grade`,
`tumor_type`, `sex`, `age`.

It carries **no FLAIR** and **no compartment labels**, so it can support neither
the card's stated input channels `[T1c, FLAIR, T2, mask]` nor the
compartment-volume features the baseline is defined over. Substituting it would
change the model's inputs and the dataset of record at once, so it was not used.

---

## 5. Fields that must still be filled by code, never by hand

Unchanged from the card, and restated because Phase 21 is where the temptation
would first arise:

```text
Model version · Checkpoint file · Checkpoint SHA-256 · Compatibility fingerprint
Balanced accuracy · Sensitivity · Specificity · PPV · NPV · F1
ROC-AUC · PR-AUC · Accuracy · Confusion matrix · Confidence intervals
Uncalibrated ECE · Calibrated ECE · Brier score · Reliability data
External validation results · Failure cases
```

All still read *"not measured — no model trained"*. The ECE target (**≤ 0.05**,
against the released tumour-type classifier's **0.1111**) is unchanged and
unmet, because it was never tested.

---

## 6. Intended-use wording — unchanged and reaffirmed

```text
AI-assisted WHO CNS 2021 grade classification
```

Not a diagnosis. Not a stage. Not a treatment recommendation. Requires review by
a qualified medical professional. The API continues to return
`who_grade: { status: "not_implemented" }`, and no production integration
occurred in this phase.
