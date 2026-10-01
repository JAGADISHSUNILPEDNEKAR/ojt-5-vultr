# Tumour-Type Classification v1 — Release Audit

**AI-assisted research/project tumour-type classification with real-model
inference, integrated with the existing brain MRI segmentation pipeline.**

Not a diagnostic device. Not clinically validated. No WHO grade, no
benign/malignant call, no cancer stage.

| | |
|---|---|
| Checkpoint | `models/classifier.pth` · `bbbcfdbde6fe` · `tumour-type-resnet18-ep13-f10.953` |
| Compatibility fingerprint | `e2afe213d4d7` — verified against the service at load |
| Held-out test, patient level | accuracy **0.9583** · balanced accuracy **0.9608** · macro F1 **0.9578** · ROC-AUC (OvR, macro) **0.9912** |
| Metrics reproduced | **Yes** — max \|Δ\| = 0 against both the checkpoint's embedded metrics and the stored run artefact |
| Leakage audit | **PASS** — 233 patients, 0 cross-split patients, 0 duplicate images |
| Training/inference parity | **PASS** — bitwise identical (tolerance 0.0), 29 assertions |
| Real MRI end-to-end | **PASS** — 2 BraTS cases, real segmentation → real ROI → real classifier |
| Mock classification | **None exists.** A fixture checkpoint is refused on the production path |
| Segmentation pipeline | **Untouched** |

**Companion documents**

| Document | Contents |
|---|---|
| [`classification_v1_model_card.md`](classification_v1_model_card.md) | The model card |
| [`classification_v1_evaluation.md`](classification_v1_evaluation.md) | Full metrics, both aggregation rules, calibration |
| [`classification_v1_error_analysis.md`](classification_v1_error_analysis.md) | Every held-out test error, measured |
| [`classification_v1_evaluation.json`](classification_v1_evaluation.json) | Machine-readable evaluation |
| [`classification_v1_leakage_audit.json`](classification_v1_leakage_audit.json) | Machine-readable leakage audit |
| [`classification_v1_benchmark.json`](classification_v1_benchmark.json) | Machine-readable latency/memory benchmark |
| [`Classification_Feature.md`](Classification_Feature.md) | Design rationale, dataset selection |

---

## 1. Architecture

Two independent pipelines behind one job. The classifier imports nothing from
`app/inference/brats/`, holds its own checkpoint, its own protocol
(`ClassificationService`) and its own factory, and cannot destabilise the
trained 3-D U-Net.

```text
POST /api/v1/predict | /api/v1/evaluate          (api/v1/predict.py)
        │ auth, CSRF, ownership, NIfTI validation
        ▼
CaseStorage writes case_dir/{t1,t1ce,t2,flair}.nii.gz   (storage/filesystem.py)
        │
        ▼
JobService: job QUEUED                            (services/job_service.py)
        │
        ▼
JobQueue worker, single-threaded FIFO             (services/job_queue.py)
        │ holds _inference_lock
        ▼
┌───────────────────────────────────────────────────────────────┐
│ SEGMENTATION — RealBraTSInferenceService  (UNTOUCHED)         │
│   preprocess → 3D U-Net sliding window → postprocess          │
│   models/best_model.pth · unet3d-ep28-bba425f88b63            │
│   writes jobs/<job_id>/segmentation.nii.gz                    │
└───────────────────────────────────────────────────────────────┘
        │ measurements, Dice/HD95 when ground truth present
        ▼
progress 90%
        │
        ▼
JobQueue._classify_case()   ← error boundary; NEVER raises
        │ classification is additive: a failure here cannot
        │ reduce anything the user can already see
        ▼
┌───────────────────────────────────────────────────────────────┐
│ CLASSIFICATION — TumourTypeClassificationService              │
│   read case_dir/t1ce.nii.gz + THIS job's segmentation         │
│   reorient both to canonical RAS (in memory only)             │
│   rank axial slices by tumour area, keep ≥30 tumour voxels    │
│   top 5 → build_roi_input() → ResNet-18 → softmax             │
│   mean over slices → label + confidence                       │
│   models/classifier.pth · bbbcfdbde6fe                        │
└───────────────────────────────────────────────────────────────┘
        │ payload written to inference_result.metadata["classification"]
        ▼
ResultService.create_result()                    (services/result_service.py)
        │ build_classification_info() re-validates on read
        ▼
GET /api/v1/results/{id}            → ResultResponse.classification
GET /api/v1/results/{id}/classification → the block alone
GET /api/v1/health                  → classifier_loaded
GET /api/v1/model/info              → describe_classifier()
        ▼
ClassificationPanel.tsx  (ResultsPage, ReportPage)
```

### Module map

| Concern | Segmentation | Classification |
|---|---|---|
| Frozen contract | `app/inference/brats/config.py` | `app/inference/classification/config.py` |
| Network | `app/inference/brats/model.py` | `app/inference/classification/model.py` |
| Checkpoint loader | `app/inference/brats/checkpoint.py` | `app/inference/classification/checkpoint.py` |
| Preprocessing | `app/inference/brats/preprocessing.py` | `app/inference/classification/preprocessing.py` |
| Service | `app/inference/pytorch_service.py` | `app/inference/classification/service.py` |
| Protocol | `app/inference/base.py` | `app/inference/classification/base.py` |
| Factory | `app/inference/factory.py` | `app/inference/classification/factory.py` |
| Absent state | `app/inference/unavailable.py` | `app/inference/classification/unavailable.py` |
| Mock backend | `app/inference/mock.py` (explicit opt-in) | **none — by design** |

`config.py` is the *single* source of truth shared by both sides of the
classification boundary: `training/classification/` imports it directly rather
than transcribing it, so training and serving cannot drift.

### Isolation properties

1. The classifier runs **after** segmentation has already succeeded and
   persisted; nothing in the classification path can change a segmentation
   result.
2. `_classify_case()` catches every exception and returns a status payload.
   A raising classifier produces `status: "failed"`, not a failed job.
3. Both models take the same `_inference_lock`, so they are never resident on
   the accelerator at peak simultaneously; the classifier releases its device
   cache immediately after each call.
4. A server with no classifier is a fully functional segmentation server.

---

## 2. Audit results

### Phase 2 — Checkpoint

| Check | Result |
|---|---|
| Checkpoint exists, loads through the production loader | **PASS** |
| Architecture matches (`strict=True`, never relaxed) | **PASS** |
| Number of classes = 3 | **PASS** (`fc.out_features == 3`) |
| Input channels = 2 | **PASS** |
| Parameters | **11,174,915** |
| Label mapping matches training | **PASS** (`("meningioma", "glioma", "pituitary")`) |
| Preprocessing version | **PASS** (`roi-t1ce-2ch-v1`) |
| Dataset version recorded | **PASS** (`figshare-1512427-v8`, DOI + licence) |
| Compatibility fingerprint | **PASS** (`e2afe213d4d7`, recomputed and matched) |
| Not a fixture | **PASS** — no `synthetic_fixture` flag; BN running statistics are non-trivial and `num_batches_tracked = 702` |
| Metadata complete | **PASS** — all 19 required fields present |

No metadata had to be added: the training script already writes a fully
self-describing payload, and `weights_only=True` loading is possible because
every metadata value is a plain type.

Regression-tested by `backend/tests/test_classification_release_checkpoint.py`
(32 assertions), which also **pins the published documents to the checkpoint**:
if the checkpoint is retrained and the docs are not regenerated, the suite
fails.

### Phase 3 — Data leakage

Re-derived independently from the written artefacts.
`training/classification/splitting.py` is deliberately *not* imported — an
audit that reuses the code under audit only proves the code agrees with
itself. All 3064 image and 3064 mask digests were recomputed from
`images.npy` / `masks.npy` rather than read from the manifest.

```text
Leakage audit:
Patients checked:        233
Records checked:         3064
Records rejected:        0
Duplicate images:        0
Cross-split patients:    0
Cross-split duplicates:  0
Patients in >1 split:    0
Mixed-class patients:    0
splits.json ↔ records:   consistent
Result:                  PASS
```

| Split | Patients | Slices | Meningioma | Glioma | Pituitary |
|---|---:|---:|---:|---:|---:|
| Train | 139 | 1753 | 413 | 790 | 550 |
| Validation | 46 | 621 | 125 | 332 | 164 |
| Test | 48 | 690 | 170 | 304 | 216 |

**Test set untouched by model selection.** Verified against the artefacts, not
asserted:

- All three ROI context-factor sweep runs recorded `skip_test: true` and
  `test_metrics: null` / `test_metrics_by_patient: null`. `sweep.json` records
  `"test_split_touched": false` and `"selection_metric": "validation macro F1"`.
- The single final run (`data/classification/runs/final/`) is the only run that
  computed a test number. Early stopping and best-epoch restoration both used
  validation macro F1.
- There is no second final run, so no test number could have been used to pick
  between runs.

Machine-readable: [`classification_v1_leakage_audit.json`](classification_v1_leakage_audit.json).

### Phase 4 — Metrics reproduced

Re-run on this host from the committed checkpoint, through the same evaluation
pipeline that produced the published figures.

| Metric (held-out test, patient level, n=48) | Published | Reproduced | Δ |
|---|---:|---:|---:|
| Accuracy | 0.9583 | **0.9583** | 0 |
| Balanced accuracy | 0.9608 | **0.9608** | 0 |
| Macro F1 | 0.9578 | **0.9578** | 0 |
| Weighted F1 | 0.9577 | **0.9577** | 0 |
| ROC-AUC (OvR, macro) | 0.9912 | **0.9912** | 0 |
| ROC-AUC (OvR, weighted) | 0.9905 | **0.9905** | 0 |

Confusion matrices identical. Reproduction verified against **both** the
metrics embedded in the checkpoint file and
`data/classification/runs/final/test_metrics.json`.

**ROC-AUC definition:** one-vs-rest, via
`sklearn.metrics.roc_auc_score(..., multi_class="ovr")`. Both the macro and
weighted averages are reported; the single figure quoted as "0.9912" is the
**macro** one. Per-class one-vs-rest AUCs are reported individually and are
`null`, never `0.0`, when a split contains only one class for that label.

### Phase 5 — Per class

| Class | Precision | Recall | F1 | ROC-AUC (OvR) | PR-AUC | Test patients |
|---|---:|---:|---:|---:|---:|---:|
| Meningioma | 1.0000 | 0.8824 | 0.9375 | 0.9829 | 0.9796 | 17 |
| Glioma | 0.9474 | 1.0000 | 0.9730 | 0.9907 | 0.9835 | 18 |
| Pituitary tumour | 0.9286 | 1.0000 | 0.9630 | 1.0000 | 1.0000 | 13 |

| true \ predicted | Meningioma | Glioma | Pituitary |
|---|---:|---:|---:|
| **Meningioma** | 15 | 1 | 1 |
| **Glioma** | 0 | 18 | 0 |
| **Pituitary** | 0 | 0 | 13 |

Confusion matrix figure:
[`figures/classification_v1_confusion_matrix.png`](figures/classification_v1_confusion_matrix.png).

Stated as counts, without calling any class clinically easy or hard:

- **Every patient-level error was a true meningioma.** The classifier produced
  2 errors for meningioma (one predicted as glioma, one as pituitary tumour)
  and 0 errors for glioma and pituitary tumour.
- Meningioma therefore has the lowest recall (0.8824) and, because nothing
  else was predicted as meningioma, perfect precision (1.0000).
- Glioma and pituitary tumour each have recall 1.0000; both lose precision
  only to the single meningioma misrouted into each.
- At slice level the largest confusion is meningioma → glioma (17 slices),
  then pituitary → meningioma (12), meningioma → pituitary (10), glioma →
  meningioma (7), pituitary → glioma (6).

**Class imbalance and how much it should change the reading.** The test split
holds 17 / 18 / 13 patients. One additional error moves a per-class recall by
5.6 %–7.7 %, so per-class figures are indicative rather than precise, and
gaps of a few percent between classes are inside the resolution of this split.
Balanced accuracy (0.9608) and macro F1 (0.9578) sit close to plain accuracy
(0.9583), so the headline is not being carried by the majority class. Class
weighting (inverse frequency) was used in training for the same reason.

### Phase 6 — Patient level vs slice level

**Primary: patient level.** The product classifies a *case*, and the
per-patient figures are the headline throughout.
**Secondary: slice level**, retained and reported, never substituted.

The classifier **does** operate at patient level, and the aggregation is:

> Rank the case's axial slices by tumour cross-sectional area; discard any
> slice carrying fewer than 30 tumour voxels; take the top 5; build the ROI
> input for each; run them as one batch; **average the softmax vectors**; take
> the argmax. The reported confidence is the winning class's mean probability.

Averaging rather than voting is deliberate: the confidence then reflects
agreement across slices rather than a hard majority.

**One discrepancy found and quantified.** The evaluation pipeline
(`metrics.aggregate_by_patient`) averages over *every* slice a patient
contributes; the deployed service averages over the *top 5 by area*. Those are
not the same rule, and the published headline was computed under the first.
The held-out test split was therefore scored under both:

| Rule | Accuracy | Balanced acc. | Macro F1 | ROC-AUC (OvR, macro) |
|---|---:|---:|---:|---:|
| A — all slices (headline) | 0.9583 | 0.9608 | 0.9578 | 0.9912 |
| B — top-5 by area (deployed) | 0.9583 | 0.9608 | 0.9578 | 0.9981 |

**Identical confusion matrices.** The published headline is not an artefact of
aggregating more slices than the product ships. (Mean slices aggregated under
rule B: 4.67; no test patient fell below the 30-pixel floor on every slice.)

### Phase 7 — Training/inference parity

`training/classification/dataset.py` imports the production primitives, so
parity is a design property. It is now also a tested one — the import could be
replaced with a local copy by a well-meaning edit and nothing else would
notice.

**Tolerance: 0.0, asserted as bitwise equality.** Both paths run the same
operations on the same float32 values in the same order, so any difference is
a real divergence, not floating-point drift. A non-zero tolerance would pass
exactly the change that invalidates a checkpoint without breaking it — a small
shift applied to every pixel.

`backend/tests/test_classification_parity.py` — **29 assertions, all PASS**:

| Covered | How |
|---|---|
| Image normalisation | crop-local percentile window; an out-of-ROI hot spot must not move the input |
| Resizing | 3 source resolutions (128/256/512), exact 128×128 output |
| Channel ordering | channel 0 continuous in [0,1], channel 1 binary, on both sides |
| ROI generation | 7 hand-picked geometries + 6 randomised lesion boxes |
| Context expansion | 4 context factors (1.4 / 2.0 / 2.8 / 3.5) |
| Mask handling | nearest-neighbour resample, `>0.5` binarisation |
| Intensity preprocessing | 4 dtypes (uint16 / int16 / float32 / float64) |
| Tensor shape | `(2, 128, 128)`, float32, C-contiguous |
| Class mapping | training `CLASS_KEYS` ≡ service `CLASS_KEYS`; cached class indices ≡ service label mapping |
| Real data | ≥60 cached slices sampled across all three splits |
| 3-D service path | service `_build_slice_inputs` output ≡ `build_roi_input` on the reoriented slice |
| Augmentation isolation | `augment=False` is deterministic and equals the production path; `augment=True` actually perturbs |

### Phase 8 — Real MRI end to end

Driven through the real API in-process — signup, upload of four modalities
plus ground truth, the real job queue, the real endpoints. No synthetic
classification, no hardcoded label, no demo JSON, no fixture, no sample or
landing-page asset.

| | Case 1 | Case 1, re-run | Case 2 |
|---|---|---|---|
| Case ID | BraTS2021_00495 | BraTS2021_00495 | BraTS2021_00002 |
| Endpoint | `/api/v1/evaluate` | `/api/v1/evaluate` | `/api/v1/evaluate` |
| Segmentation status | `verified_real`, COMPLETED | `verified_real`, COMPLETED | `verified_real`, COMPLETED |
| Segmentation model | `unet3d-ep28-bba425f88b63` | same | same |
| Whole tumour | 93.54 cm³ (93,541 voxels) | 93.54 cm³ | 115.42 cm³ (115,416 voxels) |
| Mean Dice / HD95 | 0.9372 / 1.67 mm | 0.9372 / 1.67 mm | 0.7998 / 7.26 mm |
| Classification status | `completed` | `completed` | `completed` |
| Predicted class | **Glioma** | **Glioma** | **Glioma** |
| Confidence | **96.6 %** | **96.6 %** | **97.7 %** |
| Meningioma / Glioma / Pituitary | 2.7 / 96.6 / 0.7 % | 2.7 / 96.6 / 0.7 % | 1.8 / 97.7 / 0.5 % |
| ROI source | this job's 3-D U-Net segmentation | same | same |
| Modality read | T1CE | T1CE | T1CE |
| Slices aggregated | 5 — [86, 87, 88, 85, 84] | 5 — [86, 87, 88, 85, 84] | 5 — [80, 81, 79, 78, 82] |
| WHO grade / benign-malignant | `not_implemented` | `not_implemented` | `not_implemented` |
| Classification latency | 0.906 s | 0.905 s | 1.013 s |
| Total job latency | 327.3 s | 314.1 s | 404.0 s |
| Checkpoint | `bbbcfdbde6fe` | `bbbcfdbde6fe` | `bbbcfdbde6fe` |

**Reproducible:** the re-run of case 1 in a clean database and upload
directory produced bit-identical probabilities, the same five slice indices,
and the same segmentation volumes and Dice.

> These runs are an **integration / inference demonstration**. They are *not*
> an independent classification benchmark: BraTS carries no tumour-type
> ground truth, n = 2, and BraTS cases are gliomas by construction so "Glioma"
> is the only answer consistent with the cohort. See §3.

### Phase 9 — Mock data

Searched the repository for `mock`, `synthetic`, `fixture`, `demo`, `fake`,
`hardcoded` and sample classification data.

| Finding | Can it affect production classification? |
|---|---|
| `app/inference/mock.py` — `MockInferenceService` | **No.** Segmentation only, explicit `INFERENCE_BACKEND=mock` opt-in, refused when `ENVIRONMENT` is a production environment, and the UI labels the result "Synthetic demo". |
| `backend/scripts/make_synthetic_classifier_checkpoint.py` | **No.** It writes `synthetic_fixture: True`, which the loader refuses unless the caller opts in. The factory never opts in — asserted by test. |
| `frontend/src/test/classificationFixtures.ts` | **No.** Imported only by `*.test.tsx`. |
| Landing-page / GLB / sample assets | **No.** No classification path reads them. |
| A mock *classification* service | **Does not exist**, deliberately. |

A synthetic segmentation is a visibly geometric shape a viewer recognises as
fake. A synthetic "Glioma — 94 %" is indistinguishable from a real prediction
on screen. So the classifier has exactly two states: a trained model produced
this, or nothing was produced.

`backend/tests/test_classification_no_mock.py` — **11 assertions, all PASS** —
covers: a fixture checkpoint yields an unavailable service through the
factory; the refusal reason carries no filesystem path while the operator
detail does; no configuration can select a synthetic classifier; no
`Mock*Classifier` symbol exists in the package; the factory never references
the escape hatch; only `service.py` can emit `status: "completed"`; no served
module assigns a literal confidence; an unavailable response contains no class
name followed by a percentage.

Failure is safe and explicit:

```json
{ "classification": { "status": "not_available",
                      "prediction": null,
                      "provenance": null,
                      "message": "…" } }
```

### Phase 10 — API contract

```json
{
  "classification": {
    "status": "completed",
    "prediction": {
      "class_key": "glioma",
      "label": "Glioma",
      "confidence": 0.9661,
      "description": "Intra-axial tumour of glial origin. …",
      "probabilities": [
        { "class_key": "meningioma", "label": "Meningioma",       "probability": 0.0269 },
        { "class_key": "glioma",     "label": "Glioma",           "probability": 0.9661 },
        { "class_key": "pituitary",  "label": "Pituitary tumour", "probability": 0.0070 }
      ]
    },
    "provenance": { "model_version": "…", "checkpoint_id": "bbbcfdbde6fe",
                    "source_modality": "t1ce", "slices_used": 5,
                    "roi_source": "segmentation produced by this job's 3D U-Net inference",
                    "held_out_test_macro_f1": 0.9578,
                    "held_out_test_macro_f1_level": "patient", "…": "…" },
    "who_grade":        { "status": "not_implemented", "reason": "…" },
    "benign_malignant": { "status": "not_implemented", "reason": "…" },
    "disclaimer": "AI-assisted analysis. …not a diagnosis…",
    "warnings": ["…domain gap…", "…BraTS cases are gliomas by construction…"]
  }
}
```

| Requirement | Status |
|---|---|
| `status` always present and explicit | **PASS** — required field, four values |
| `prediction` non-null only when `completed` | **PASS** — enforced by `ResultService.build_classification_info`, which demotes a `completed` block carrying no parsable prediction to `failed` |
| Unavailable carries a reason, no prediction | **PASS** |
| `who_grade` = `not_implemented` on every response | **PASS** — restated from config on read, so a stale stored record cannot resurrect it |
| `benign_malignant` = `not_implemented` on every response | **PASS** |
| Grade never inferred | **PASS** — no grade field exists to populate |
| Disclaimer on every response | **PASS** |
| Dedicated endpoint | `GET /api/v1/results/{id}/classification` → 200 with a status for any result that exists |

**One defect found and fixed.** `provenance.held_out_test_macro_f1` carried
the **slice-level** macro F1 (0.9158) while the UI rendered it as
"Checkpoint held-out test macro F1" with no level stated — a secondary metric
standing in for the primary one on screen, which is exactly what Phase 6
forbids. It now carries the **patient-level** figure (0.9578), names the level
in `held_out_test_macro_f1_level`, and carries the slice figure separately in
`held_out_test_macro_f1_slice_level`. The UI renders the level. Regression
test: `test_provenance_quotes_the_patient_level_metric_and_names_the_level`.

### Phase 11 — Frontend

`ClassificationPanel.tsx` renders:

```text
AI analysis — tumour type

Model prediction          Model confidence
Glioma                    96.6 %
```

| Requirement | Status |
|---|---|
| "Diagnosis: Glioma" | **Absent.** The heading is "Model prediction". |
| "You have Glioma" | **Absent** — asserted by test. |
| Certainty implied | **No.** Labelled "Model confidence", always beside the full distribution, with "This is the model's confidence, not a probability that the finding is correct." |
| A prediction can render without one | **No.** Renders only when `status === "completed"` **and** a prediction object exists. No placeholder, no "—%", no default label. |
| `completed` | prediction, distribution bars, provenance, warnings |
| `not_available` | neutral status block with the backend's reason |
| `failed` | amber alert block, `role="alert"` |
| `not_applicable` | neutral status block ("No tumour region to classify") |
| loading | the panel mounts only once a result exists; while the job is QUEUED/RUNNING the page shows the job-progress state |
| Segmentation unaffected | **PASS.** The panel sits in its own `ErrorBoundary`; every non-completed state repeats "Segmentation, tumour measurements and the 3D visualisation are unaffected." |
| WHO grade / benign-malignant | rendered as **"Not implemented"** with the backend's reason on *every* result, including successful ones — an empty field would read as "unknown grade" |

Frontend suite: **340 tests, 21 files, all passing.** TypeScript: clean.
Production build: succeeds.

### Phase 12 — Domain shift

See the model card, [§9](classification_v1_model_card.md#9-domain-limitations),
for the full table. In short:

| | Training (figshare) | Deployment (BraTS-style) |
|---|---|---|
| Acquisition | 2 Chinese hospitals, 2005–2010 | multi-institutional BraTS cohort |
| Skull stripping | **no** | **yes** |
| In-plane resolution | 0.49 mm | 1.0 mm |
| Slice thickness | 6 mm + 1 mm gap | 1.0 mm isotropic |
| Form | single 2-D slices | 3-D volume, 4 modalities |
| Intensity distribution | raw clinical uint16 | co-registered, resampled, normalised |
| Patient population | two hospitals, one country | multi-institutional |
| Modality availability | T1ce only | T1, T1ce, T2, FLAIR |
| Mask at inference | human annotation | 3-D U-Net output |
| Class composition | 3 classes | **glioma only, by construction** |

Cropping to the tumour ROI removes the skull from both domains, which is what
makes the transfer tenable. It does not remove the rest of the gap.

- **The 95.83 % test accuracy is a figshare number and is not a measurement of
  clinical performance, nor of performance on BraTS.**
- **No BraTS tumour-type ground truth has been created.** None exists.
- The real BraTS runs in Phase 8 are an **integration / inference
  demonstration**, not an independent classification benchmark.

Both domain warnings are attached to **every** successful classification in
`classification.warnings` and are rendered by the UI.

**Updated 2026-10-01.** A BraTS accuracy *has* now been observed, without
manufacturing labels: BraTS cohorts are glioma by construction, so any other
prediction is wrong by definition. Hand-checked over ten deployed cases the
classifier returned glioma on six — BraTS 2021 six of seven, BraTS-Africa
nought of three. Ten studies is an indication, not a benchmark, but it is
enough to have changed the product: the tumour type is no longer asserted on
BraTS input. See `docs/classification_v1_model_card.md` §9.1–9.2.

### Phase 13 — Confidence calibration

Measured, not corrected. The API returns raw softmax.

| Split | Level | n | Accuracy | Mean confidence | ECE (15 bins) | MCE |
|---|---|---:|---:|---:|---:|---:|
| Validation | slice | 621 | 0.9597 | 0.9499 | 0.0216 | 0.4452 |
| Validation | patient | 46 | 0.9783 | 0.9127 | 0.0656 | 0.3769 |
| Test | slice | 690 | 0.9246 | 0.9275 | 0.0239 | 0.4219 |
| Test | patient | 48 | 0.9583 | 0.8697 | **0.1111** | 0.5231 |

**Slice level is close to calibrated. Patient level is not, and this is not
hidden.** At patient level the model is *under*-confident: mean confidence
0.8697 against accuracy 0.9583. The cause is the aggregation rule, not the
network — averaging softmax vectors pulls the winning probability down
whenever any slice disagrees, while the argmax usually survives. The
conservative direction, but a displayed 87 % should not be read as "13 %
chance of being wrong".

The MCE figures are dominated by bins holding 2–4 samples and are not a stable
property of the model; bin occupancy is published alongside.

**Temperature scaling: fitted on validation only, T = 0.8799, and NOT
applied.** It improves validation slice-level ECE 0.0216 → 0.0155 and cannot
change any argmax (so accuracy, F1 and ROC-AUC are unchanged by construction).
It is not written into the checkpoint and not applied at inference: adopting
it would change every confidence the product has been evaluated with, which is
a release decision, not an audit's to make. **The held-out test split played
no part in fitting it.**

Reliability diagram:
[`figures/classification_v1_reliability.png`](figures/classification_v1_reliability.png).

### Phase 14 — Error analysis

Full detail in
[`classification_v1_error_analysis.md`](classification_v1_error_analysis.md).
No radiological interpretation is offered: the dataset ships no report, no
grade, no location annotation and no reader agreement, so there is no evidence
in it from which to attribute an error to a clinical cause. Everything
recorded is a measurement of the input or the output. No patient imagery is
written.

**2 patient-level errors of 48; 52 slice-level errors of 690.** Both patient
errors were true meningiomas.

| Patient | True → Predicted | Confidence | P(true) | Slices | Slices voting true |
|---|---|---:|---:|---:|---|
| `101127` | Meningioma → Pituitary tumour | 0.5231 | 0.4371 | 12 | 5 / 12 |
| `88510` | Meningioma → Glioma | 0.9040 | 0.0871 | **1** | 0 / 1 |

- `101127` is a **near-miss**: the margin is 0.0860 and the slice vote split
  5–7. Aggregation decided it, not conviction.
- `88510` contributes a **single slice**, so there was no aggregation to
  recover from one bad slice. This is the limitation in the model card's
  item 9, realised.

Neither error shows degraded ROI quality: 0 / 13 slices had a crop clamped by
the image border, 0 / 13 had a lesion touching the image edge, 0 / 13 had a
degenerate intensity window.

**Errors vs correct predictions** (median over slices):

| Property | Misclassified (n=52) | Correct (n=638) |
|---|---:|---:|
| Tumour pixels | 1812 | 3548 |
| Crop side, source pixels | 170 | 224 |
| Mask fraction of crop | 7.4 % | 7.8 % |
| Crop intensity dynamic range | 1870 | 1982 |
| Crop clamped by image border | 0.0 % | 1.2 % |
| Mean confidence | 0.7847 | 0.9391 |

Two things separate the cohorts, both stated as measurements:

1. **Errors are made at measurably lower confidence** (0.7847 vs 0.9391), so
   the confidence number does carry signal about when the model is wrong.
2. **Errors concentrate on smaller lesions** (median 1812 vs 3548 tumour
   pixels, 0.51×), drawn from smaller crops (170 vs 224 px a side). Both
   cohorts are still downsampled onto the 128×128 input, so this is a
   difference in how much anatomy the crop covered, not in interpolation.

Nothing else measured here separates them.

### Phase 15 — Performance

Apple MPS, torch 2.14.0, BraTS2021_00495 (240×240×155, 93,541 tumour voxels),
5 slices selected, 3 warm-up runs then 20 measured runs.

| Stage | Median | Mean | p95 | Max |
|---|---:|---:|---:|---:|
| Model load *(once per process)* | **484.7 ms** | — | — | — |
| Volume read (2 × NIfTI, gz) | 16.2 ms | 17.6 ms | 17.3 ms | 41.8 ms |
| Slice selection + ROI extraction | 87.1 ms | 88.0 ms | 93.0 ms | 93.6 ms |
| Forward pass (batch of 5) | 51.1 ms | 55.4 ms | 53.8 ms | 135.9 ms |
| ROI build, single slice | 0.771 ms | — | — | — |
| **End-to-end `classify()`** | **129.7 ms** | **132.6 ms** | **135.9 ms** | **188.7 ms** |

| Memory | |
|---|---:|
| Baseline RSS (interpreter + torch, before load) | 228.0 MB |
| RSS after model load | 303.1 MB |
| RSS delta attributable to model load | **75.1 MB** |
| Peak RSS | 489.8 MB |
| Peak RSS delta over baseline | **261.8 MB** |
| `tracemalloc` peak (Python allocator) | 82.2 MB |
| MPS allocated | 44.7 MB |
| MPS driver-reserved | 84.5 MB |
| MPS peak allocated | *not reported — `torch.mps` exposes no peak counter* |

RSS is a whole-process high-water mark, so the absolute figures include the
interpreter and torch; the deltas over baseline are what is attributable to
the classifier.

**Warm vs cold.** The 129.7 ms above is warm steady state (3 warm-up runs
discarded). The *first* classification in a fresh process — which is what the
Phase 8 runs measured — took **0.906 s**, because it pays MPS kernel warm-up
and page-cache misses. Both are reported; neither replaces the other. In the
deployed application the model is loaded once at startup and stays warm, so
only the first case of a process pays the cold cost.

**In context:** classification adds roughly **0.13–1.0 s** to a job whose
segmentation takes **314–404 s** — well under 0.5 % of total job latency.

Deterministic across all 20 runs: identical label, confidence spread < 1e-6.

Machine-readable, with the full per-run series:
[`classification_v1_benchmark.json`](classification_v1_benchmark.json). It
records file **names** only, never host paths.

### Phase 16 — Test suite

```text
backend:   512 passed, 3 skipped          (baseline before this work: 440 passed, 3 skipped)
frontend:  340 passed, 21 files
```

| Suite | Result | Detail |
|---|---|---|
| Existing backend tests | **PASS** | all 440 pre-existing tests still pass, none modified |
| Frontend tests | **PASS** | 340 tests, 21 files, `vitest run` |
| Segmentation tests | **PASS** | `test_brats_checkpoint/model/postprocess/preprocessing/sliding_window`, `test_pytorch_inference_service`, `test_real_checkpoint`, `test_notebook_parity`, `test_mock_regression` — **unchanged** |
| Classification tests | **PASS** | `test_classification_api` (22), `test_classification_model` (30), `test_classification_dataset` (29) |
| Checkpoint tests | **PASS** | `test_classification_release_checkpoint` — **32 new**, against the shipped `models/classifier.pth` |
| Preprocessing / parity tests | **PASS** | `test_classification_parity` — **29 new**, bitwise, tolerance 0.0 |
| No-mock guard tests | **PASS** | `test_classification_no_mock` — **11 new** |
| API tests | **PASS** | `tests/api/test_phase7_*` (robustness, concurrency, config, observability, reliability, security) |
| E2E test | **PASS** | `scripts/e2e_classification_check.py`, real MRI, 3 runs, 2 cases |
| TypeScript (`tsc -b`) | **PASS** | exit 0, no diagnostics |
| Production build (`vite build`) | **PASS** | 2562 modules, built in 24.3 s |

**72 tests added. Nothing was deleted, weakened or marked xfail.**

**Skipped tests — reported, not counted as passes.** 3 backend tests skip:

```text
tests/test_real_checkpoint.py:173  Candidate checkpoint not present (set BRATS_CANDIDATE_CHECKPOINT)
tests/test_real_checkpoint.py:191  Candidate checkpoint not present (set BRATS_CANDIDATE_CHECKPOINT)
tests/test_real_checkpoint.py:208  Candidate checkpoint not present (set BRATS_CANDIDATE_CHECKPOINT)
```

These are pre-existing, belong to the **segmentation** suite, and are
environment-gated on an optional candidate-checkpoint path. They skipped
identically before this work and are unrelated to classification.

The new classification tests are also environment-gated where they must be —
the checkpoint tests skip without `models/classifier.pth`, and the real-data
parity tests skip without the prepared cache — but **on this host all of them
ran**, so none of the numbers above rest on a skip.

### Phase 17 — Security and data handling

| Check | Result |
|---|---|
| API keys / passwords / SMTP credentials / HF tokens / OpenAI keys in tracked files | **None found.** Scanned for `sk-`, `ghp_`, `hf_`, `AKIA`, `xox[baprs]-`, PEM private-key headers, and assignment-shaped secrets. |
| `.env` committed | **No.** Only `.env.example`, which contains no real value. |
| `.env` in git history | **No.** Only `.env.example` was ever added. |
| Patient-identifying metadata | **None.** The figshare PIDs are the dataset's own pseudonymous identifiers, already public under CC BY 4.0; no name, date of birth, institution or accession number exists anywhere in the pipeline. |
| Raw MRI data committed | **No.** No `.nii`, `.nii.gz`, `.mat` or `.npy` file has ever been added in any commit. |
| Uploaded patient data | Ignored: `/data/`, `backend/data/`, `/uploads/`, `/results/`, `*.db`. |
| Temporary medical files | `CaseStorage.cleanup_temp_files` runs in the job's `finally` block. |
| Error messages | Client-facing reasons are path-free; filesystem detail goes to the operator log only — asserted by test. |

`.gitignore` already covers every artefact this work produced; no change was
needed. Nothing was deleted.

The new documents contain **no patient imagery**. The error analysis quotes
figshare `.mat` filenames and the dataset's own pseudonymous PIDs, which are
the only way to look an error up again and are already public in the CC BY 4.0
release; the two published figures are a confusion matrix and a reliability
diagram, both derived statistics.

### Phase 18 — Model artefact management

**Decision: keep `models/classifier.pth` in the repository, tracked by
Git LFS. Unchanged from the current arrangement, now documented.**

Current state, verified:

```text
.gitattributes   *.pth filter=lfs diff=lfs merge=lfs -text
HEAD blob        133 bytes (an LFS pointer, not the weights)
pointer oid      sha256:bbbcfdbde6…0789517   size 44782155
working tree     sha256 matches the pointer exactly
```

| Option | Assessment |
|---|---|
| **Git LFS** *(chosen)* | 44.8 MB. A fresh clone plus `git lfs pull` yields a working classifier; the Docker build gets one without a separate fetch step; the checkpoint is versioned with the code that must match its fingerprint. LFS bandwidth quotas are the cost, acceptable at this size and clone volume. |
| Release artefact | Decouples the binary from clone size, but breaks the fingerprint↔code coupling: a checkout would no longer pin the exact weights its config hashes. Rejected. |
| External model registry | Appropriate at a larger scale or with several checkpoints in rotation. Adds an external dependency and credentials to a coursework project with one checkpoint. Rejected for now. |

**Licensing and redistribution.** The weights are derived from the
Cheng/figshare dataset (**CC BY 4.0** — redistribution and derivative works
permitted with attribution) and from ImageNet-pretrained torchvision
ResNet-18 (BSD-3-Clause). Attribution is carried in the checkpoint metadata,
in `config.py`, in the model card, and in every API response. **The checkpoint
has not been uploaded to any public model host**; it lives only in this
repository's LFS store, which inherits the repository's own visibility.

`models/best_model.pth` (the segmentation U-Net, 75.1 MB) is tracked the same
way and is **not modified by this work**.

If the checkpoint is absent (a clone without `git lfs pull`), the application
starts normally and reports `classification.status = "not_available"`; the
checkpoint tests skip rather than fail.

---

## 3. Limitations that constrain how this may be read

1. **The headline metrics describe the figshare dataset, not BraTS and not
   clinical practice.** §Phase 12.
2. **The BraTS end-to-end runs are an integration demonstration**, n = 2, with
   no tumour-type ground truth. They demonstrate that the plumbing is real;
   they measure nothing.
3. **48 test patients.** Small. §Phase 5.
4. **Patient-level confidence is under-calibrated** (ECE 0.1111). §Phase 13.
5. **Single training run, single seed.** No variance estimate around 0.9583.
6. **Three classes and no abstention.** Given any tumour ROI the model returns
   one of three labels.
7. **No external validation** on any dataset other than the held-out split of
   the one it was trained on.
8. **No subgroup fairness analysis** — the dataset carries no demographic or
   scanner metadata.

---

## 4. Commands

### Prepare the dataset

```bash
# figshare 1512427 v8 → data/classification/mat/*.mat (3064 files), then:
python training/classification/prepare_dataset.py \
    --mat-dir data/classification/mat \
    --out-dir data/classification/prepared
```

### Train

```bash
# Context-factor selection — validation only, --skip-test on every run
python training/classification/sweep_context.py \
    --prepared-dir data/classification/prepared \
    --out-dir data/classification/runs/sweep \
    --epochs 12 --factors 1.4 2.0 2.8

# The final run (the one that produced models/classifier.pth)
python training/classification/train.py \
    --prepared-dir data/classification/prepared \
    --out-dir data/classification/runs/final \
    --epochs 40 --batch-size 32 --lr 3e-4 --head-lr 1e-3 \
    --freeze-epochs 2 --patience 8 --label-smoothing 0.05 --seed 1337

cp data/classification/runs/final/classifier.pth models/classifier.pth
```

### Evaluate

```bash
# Held-out test metrics, through the PRODUCTION checkpoint loader
python training/classification/evaluate.py \
    --checkpoint models/classifier.pth \
    --prepared-dir data/classification/prepared \
    --split test \
    --out data/classification/runs/final/test_metrics.json

# Leakage audit
python training/classification/audit_leakage.py \
    --prepared-dir data/classification/prepared \
    --out-json docs/classification_v1_leakage_audit.json

# Full release evaluation: both aggregations, calibration, figures
python training/classification/release_evaluation.py \
    --checkpoint models/classifier.pth \
    --prepared-dir data/classification/prepared \
    --out-json docs/classification_v1_evaluation.json \
    --out-md   docs/classification_v1_evaluation.md \
    --figures-dir docs/figures

# Error analysis
python training/classification/error_analysis.py \
    --checkpoint models/classifier.pth \
    --prepared-dir data/classification/prepared \
    --split test \
    --out-md   docs/classification_v1_error_analysis.md \
    --out-json docs/classification_v1_error_analysis.json
```

### Inference on one case, outside the API

```bash
python backend/scripts/classify_case.py \
    --case-dir /path/to/case \
    --segmentation /path/to/segmentation.nii.gz \
    --checkpoint models/classifier.pth
```

### Backend

```bash
cd backend
export INFERENCE_BACKEND=pytorch
export MODEL_PATH=../models/best_model.pth
export CLASSIFIER_ENABLED=true
export CLASSIFIER_MODEL_PATH=../models/classifier.pth
export CLASSIFIER_DEVICE=auto            # cpu | cuda | mps | auto
export CLASSIFIER_STRICT_FINGERPRINT=true
uvicorn app.main:create_app --factory --reload --port 8000

curl -s localhost:8000/api/v1/health      | jq .classifier_loaded
curl -s localhost:8000/api/v1/model/info  | jq .classification
```

### Frontend

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
npm test             # vitest, 340 tests
npx tsc -b           # type check
npm run build        # production build
```

### Complete end-to-end test

```bash
# A real MRI through the real application: segmentation + classification.
# The case directory needs t1.nii.gz, t1ce.nii.gz, t2.nii.gz, flair.nii.gz
# (and optionally seg.nii.gz, which switches it to /api/v1/evaluate).
python backend/scripts/e2e_classification_check.py \
    --case-dir      /path/to/BraTS2021_00495 \
    --model-path    models/best_model.pth \
    --classifier-path models/classifier.pth \
    --data-dir      /tmp/e2e_run

# Latency and memory benchmark, against a real segmentation
python backend/scripts/benchmark_classification.py \
    --case-dir     /path/to/BraTS2021_00495 \
    --segmentation /tmp/e2e_run/uploads/cases/*/jobs/*/segmentation.nii.gz \
    --checkpoint   models/classifier.pth \
    --repeats 20 --warmup 3 \
    --out-json docs/classification_v1_benchmark.json
```

### Tests

```bash
cd backend && python -m pytest -q                      # everything
python -m pytest -q tests/test_classification_parity.py            # Phase 7
python -m pytest -q tests/test_classification_release_checkpoint.py # Phase 2
python -m pytest -q tests/test_classification_no_mock.py           # Phase 9
python -m pytest -q tests/test_classification_dataset.py           # Phase 3
python -m pytest -q tests/test_classification_api.py               # Phase 10
python -m pytest -q -k "brats or segmentation or notebook"         # unchanged
```

---

## 5. Release readiness

| | Item | Status |
|---|---|---|
| ☑ | Dataset documented | figshare 1512427 v8, DOI, size, patients, geometry |
| ☑ | Licence documented | CC BY 4.0; attribution in config, checkpoint, docs and every API response |
| ☑ | Patient-level split verified | 139 / 46 / 48, re-derived from the artefacts |
| ☑ | No leakage | 0 cross-split patients, 0 duplicate images, PASS |
| ☑ | Test set untouched | every sweep run `--skip-test`; one final run |
| ☑ | Training/inference parity verified | bitwise, tolerance 0.0, 29 assertions |
| ☑ | Checkpoint fingerprint verified | `e2afe213d4d7`, recomputed and matched |
| ☑ | Metrics reproduced | max \|Δ\| = 0 against two independent references |
| ☑ | Confusion matrix generated | table + PNG |
| ☑ | Per-class metrics generated | precision / recall / F1 / OvR AUC / PR-AUC |
| ☑ | Error analysis completed | both patient errors, 52 slice errors, cohort comparison |
| ☑ | Confidence behaviour documented | ECE, MCE, reliability bins, distribution; patient-level miscalibration stated |
| ☑ | Domain shift documented | full table; no BraTS accuracy claimed or computed |
| ☑ | Real MRI E2E completed | 3 runs, 2 cases, reproducible |
| ☑ | No mock classification | none exists; fixture refused; 11 assertions |
| ☑ | API contract verified | one defect found and fixed |
| ☑ | Frontend verified | 340 tests, TypeScript clean, build succeeds |
| ☑ | Existing segmentation untouched | no file under `app/inference/brats/`, `pytorch_service.py` or `models/best_model.pth` modified |
| ☑ | Existing tests pass | 440 → see §Phase 16 |
| ☑ | New tests pass | 71 added |
| ☑ | Secrets audit passed | nothing found in tree or history |
| ☑ | Medical data handling reviewed | no patient MRI committed, no imagery in docs |
| ☑ | Model artefact strategy documented | Git LFS, with the alternatives assessed |
| ☑ | Model card created | [`classification_v1_model_card.md`](classification_v1_model_card.md) |

**Assessment.** The feature is reproducible, auditable and honestly reported,
and is ready to ship as a **research/project v1**. The reported figshare
metrics reproduce exactly; the splits are clean; training and serving
preprocessing are provably identical; the pipeline runs end to end on real
MRI; and no path exists by which a fabricated prediction reaches a user.

**It is not clinically validated and must not be described as such.** The
outstanding items are stated rather than closed: patient-level confidence is
under-calibrated, the test split is 48 patients from a single dataset, there
is no external validation, and the deployment domain differs from the training
domain in ways that the figshare metrics do not measure.
