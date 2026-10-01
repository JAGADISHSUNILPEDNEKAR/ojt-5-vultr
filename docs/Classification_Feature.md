# Tumour-Type Classification

Research / decision-support prototype. **Not a diagnostic device. Not clinically validated.**

A second, independent ML pipeline alongside the existing BraTS segmentation.
It outputs a **tumour type** distribution — meningioma, glioma, or pituitary
tumour — over the tumour region of the uploaded case's T1ce volume.

> **The product does not assert that output as the study's tumour type
> (2026-10-01).** This application accepts only BraTS-format studies and the
> classifier was trained on clinical T1ce, so it is out of domain on every
> case it receives; hand-checked over ten studies of known glioma it was right
> six times. The panel shows "Not predicted" with no confidence figure and
> renders the distribution below as a measurement of the model rather than a
> finding about the patient. See
> [model card §9.1–9.2](classification_v1_model_card.md) and ARCHITECTURE.md,
> *The tumour type is not asserted on the input this app accepts*. Everything
> below describes the model and the pipeline, which are unchanged.

It does **not** predict WHO grade and does **not** predict benign/malignant.
Those are not omissions to fill in later from something else; the dataset that
supports this feature carries neither label, so predicting them would mean
manufacturing them. See [Tasks not implemented](#tasks-not-implemented).

> **This document is the design rationale.** The v1 release audit — reproduced
> metrics, leakage audit, training/inference parity, calibration, error
> analysis, benchmark and model card — lives in
> [`classification_v1.md`](classification_v1.md) and its companions:
> [model card](classification_v1_model_card.md) ·
> [evaluation](classification_v1_evaluation.md) ·
> [error analysis](classification_v1_error_analysis.md).

```text
                 USER UPLOADS MRI (T1, T1ce, T2, FLAIR)
                                │
                                ▼
                    Validate modalities (Phase 2)
                                │
                                ▼
                     SEGMENTATION — 3D U-Net
                    (unchanged; models/best_model.pth)
                                │
                    ┌───────────┴────────────┐
                    ▼                        ▼
             WT / TC / ET             tumour mask ──┐
             volumes, bbox                          │
             Dice / HD95                            ▼
                    │                    CLASSIFICATION — ResNet-18
                    │                    ├ pick top-5 axial slices by
                    │                    │   tumour cross-section
                    │                    ├ crop ROI from T1ce (2.8x context)
                    │                    ├ per-slice probabilities
                    │                    └ mean over slices
                    │                               │
                    │                    Tumour type + confidence
                    │                    WHO grade → NOT IMPLEMENTED
                    │                    Benign/malignant → NOT IMPLEMENTED
                    └───────────┬────────────┘
                                ▼
                        UNIFIED RESULT
              GET /api/v1/results/{result_id}
```

---

## 1. Dataset, and why this one

**Cheng, Jun (2017). "brain tumor dataset". figshare.**
DOI [10.6084/m9.figshare.1512427.v8](https://doi.org/10.6084/m9.figshare.1512427.v8) — **CC BY 4.0**

| | |
|---|---|
| Images | 3064 T1-weighted contrast-enhanced (T1ce) slices |
| Patients | 233, with a per-slice patient ID (`cjdata.PID`) |
| Classes | meningioma (708), glioma (1426), pituitary (930) |
| Geometry | 512×512, 0.49 × 0.49 mm in-plane, 6 mm slice thickness, 1 mm gap |
| Annotations | tumour mask (`cjdata.tumorMask`) **and** border polygon per slice |
| Grade labels | **none** |
| Benign/malignant labels | **none** |
| Acquisition | Nanfang Hospital (Guangzhou) and General Hospital, Tianjin Medical University, 2005-09 → 2010-10 |
| Format | MATLAB v7.3 (HDF5), 4 zip archives + `cvind.mat` |
| Download | direct from figshare, no registration |
| Citation | Cheng et al., *PLoS ONE* 10(10), 2015; *PLoS ONE* 11(6), 2016 |

### Candidates considered

| Dataset | Type | Grade | Domain match | Verdict |
|---|---|---|---|---|
| **figshare 1512427** (Cheng et al.) | ✅ 3-class | ❌ | 2D clinical T1ce, not skull-stripped | **Selected** |
| BraTS 2020 (HGG/LGG) | ❌ all glioma | ✅ HGG vs LGG | ✅ identical to this app's input | Rejected — needs Synapse/CBICA or Kaggle registration; not obtainable on the build host. **The best option if you can supply the data**; see [Future work](#9-future-work). |
| UPENN-GBM (TCIA) | ❌ all GBM | ❌ single grade | ✅ | Rejected — no grade variation |
| Kaggle "Brain Tumor MRI Dataset" (Nickparvar) | ✅ 4-class | ❌ | 2D, mixed | **Rejected — no patient IDs**, so patient-level splitting is impossible and the widely-quoted 99% accuracies on it are inflated by slice leakage. It also merges three sources with documented label noise. |
| HF mirrors of BraTS 2020 | varies | varies | ✅ | Rejected — opaque re-uploads, licences restated incorrectly (one claims Apache-2.0 for data that is not) |

Why figshare won: it is the only candidate that is **simultaneously** properly
licensed, directly downloadable, carries **patient IDs** (so leakage can
actually be prevented rather than hoped away), and ships **tumour masks** (so
the ROI architecture below is possible at all).

### Tasks not implemented

| Task | Status | Why |
|---|---|---|
| Tumour type | **implemented** | `cjdata.label` ∈ {1, 2, 3} |
| WHO grade | **NOT IMPLEMENTED** | the dataset has no grade annotation |
| Benign / malignant | **NOT IMPLEMENTED** | the dataset has no malignancy annotation |

These are stated explicitly in the API on **every** result — including
successful ones — as `classification.who_grade.status = "not_implemented"`
with a reason string, and rendered in the UI as a "Not implemented" badge with
that reason. A merely-absent field would read as "grade unknown"; the truth is
"this dataset cannot support a grade", and the difference matters clinically.

No cancer "stage" appears anywhere in this feature. Staging (TNM) is not the
framework used for primary brain tumours, and there is no Grade 5 in the WHO
CNS classification.

---

## 2. Label mapping

Frozen in `backend/app/inference/classification/config.py`, imported by both
the training pipeline and the production service — not transcribed, so the two
cannot drift.

| `cjdata.label` | model index | class key | UI label |
|---|---|---|---|
| 1 | 0 | `meningioma` | Meningioma |
| 2 | 1 | `glioma` | Glioma |
| 3 | 2 | `pituitary` | Pituitary tumour |

The ordering is hashed into the checkpoint compatibility fingerprint. A
checkpoint whose `class_keys` differ is **refused at load**, because loading it
would mislabel every prediction with no error anywhere.

---

## 3. Splits — patient-level, verified

233 patients → train / val / test at 60 / 20 / 20, **stratified by each
patient's majority class**, split over **patients** and never over slices.

| split | patients | slices | meningioma | glioma | pituitary |
|---|---|---|---|---|---|
| train | 139 | 1753 | 413 | 790 | 550 |
| val | 46 | 621 | 125 | 332 | 164 |
| test | 48 | 690 | 170 | 304 | 216 |

Seed `20240517`. Patients are sorted before shuffling, so the seed alone
determines the split — dict iteration order cannot change it.

**Leakage controls, each of them enforced rather than assumed:**

- every slice of a patient goes to exactly one split (`splitting.py`)
- `verify_splits()` refuses to write a split that overlaps, drops a patient, or
  leaves a partition empty
- duplicate image content is detected by SHA-256 over the pixel data and the
  later copy is rejected during preparation
- augmentation happens **inside** the Dataset, after the split, so an augmented
  copy cannot cross a split boundary
- `backend/tests/test_classification_dataset.py` re-checks the **written**
  manifest for patient overlap, duplicate digests and class coverage, so a bad
  split cannot survive by the generator having been tested in isolation
- the ROI context factor was selected on **validation** only, with
  `--skip-test`, so no held-out test number influenced any design decision

15 slices are 256×256 rather than the 512×512 the dataset README describes.
They are resampled onto the cache grid rather than discarded, and the manifest
records `resampled_to_cache: true` for each.

---

## 4. Architecture — why ROI, not whole-slice

The prompt's three options, decided on evidence rather than sophistication:

| Option | Decision |
|---|---|
| A — MRI straight into a network | **Rejected.** The training slices include the skull; BraTS volumes are skull-stripped. A whole-slice model would key on that difference. |
| B — **crop to the tumour ROI** | **Selected.** The skull is outside the crop in *both* domains, which is what makes the transfer tenable at all. The dataset ships tumour masks, so it is directly supported. |
| C — hybrid with segmentation-derived scalar features | Rejected. Volume/shape scalars from a BraTS-trained 3D U-Net are not comparable to anything measurable on a 6 mm-thick clinical slice, so the features would not transfer. |

### The location problem, and the context factor

Among these three classes the discriminative signal is substantially
**location**: pituitary tumours are sellar, meningiomas extra-axial, gliomas
intra-axial. A crop tight to the lesion throws that away. A crop too wide
re-admits the skull.

So the context factor was **measured**, not asserted —
`training/classification/sweep_context.py`, validation macro F1, `--skip-test`:

| context factor | val macro F1 | val balanced acc | val accuracy |
|---|---|---|---|
| 1.4 | 0.9282 | 0.9242 | 0.9436 |
| 2.0 | 0.9381 | 0.9395 | 0.9485 |
| **2.8** | **0.9597** | **0.9646** | **0.9662** |

More context wins, which is what the location hypothesis predicts.
`context_factor = 2.8` is the frozen default.

### Network

`backend/app/inference/classification/model.py` — ResNet-18 written out
in-repo, with parameter names matching torchvision's exactly so ImageNet
weights are a drop-in. Two deviations, both hashed into the fingerprint:

- `conv1` takes **2 channels**, not 3: `[normalised T1ce ROI crop, binary tumour mask]`
- `fc` is `Dropout(0.3) → Linear(512, 3)`, not `Linear(512, 1000)`

11,174,915 trainable parameters.

Defining it in-repo means the **served backend gains no new dependency** —
torchvision is not installed anywhere, not even for training: `train.py`
fetches the ImageNet `state_dict` straight from `download.pytorch.org` and
loads it through `load_imagenet_weights()`, which returns a copied/skipped
count so the transfer is *verified* (100 copied, 2 skipped — `fc.weight` and
`fc.bias`) rather than trusted to a silent `strict=False`.

### Preprocessing — identical at training and inference

`backend/app/inference/classification/preprocessing.py`, NumPy + SciPy only:

1. tumour mask bounding box
2. squared, scaled by **2.8×**, clamped to the image (slid, not shrunk, at a border)
3. cropped; floor of 32 source pixels so a tiny lesion is not pure interpolation
4. resampled to **128×128** — `map_coordinates`, bilinear for the image, nearest
   for the mask (`zoom` can land a pixel off, and the input shape is fixed)
5. intensities clipped to the 0.5–99.5 percentile **of the crop** and min-max
   scaled to [0, 1] — derived from the crop itself, so a uint16 clinical slice
   and a BraTS volume land on the same scale

Both sides call the same functions. If this file changes,
`PREPROCESSING_VERSION` must change, which changes the fingerprint, which makes
every existing checkpoint refuse to load.

### Augmentation — modelled on the real train/serve gap

At inference the tumour mask comes from the **3D U-Net**, not an annotator. So
the augmentations perturb the box and the mask specifically:

| augmentation | simulates |
|---|---|
| box scale ×U(0.85, 1.20), shift ±8% | a slightly-too-large or off-centre segmentation |
| mask dilate/erode 1–2 px (p=0.4) | an over/under-segmenting U-Net |
| rotation ±12°, horizontal flip (p=0.5) | anatomical variation |
| gamma U(0.80, 1.25), brightness ±0.08, noise σ 0.02 | scanner/protocol variation |

Applied **only** when `augment=True`. Validation and test build their inputs by
exactly the production path, so reported metrics are metrics of the production
preprocessing.

---

## 5. Inference — 3D case to a 2D-trained model

The training data is 2D; a case is a 3D volume. `service.py` adapts:

1. read the case's **t1ce** volume and **this job's** segmentation, both
   reoriented to closest-canonical RAS
2. whole tumour = every non-zero segmentation label
3. the axial axis is read from the **affine** (`aff2axcodes`), never assumed —
   the application does not reorient uploads
4. rank axial slices by tumour cross-sectional area; keep the top **5** with at
   least **30** tumour pixels
5. build the ROI input for each, batch them, softmax
6. **mean** probability across slices (not a vote), so confidence reflects
   agreement between slices

Every prediction therefore traces to the uploaded patient's own T1ce voxels,
through the segmentation produced for that same job. There is no path in this
module that produces a label without reading them.

---

## 6. Metrics

Checkpoint `tumour-type-resnet18-ep13-f10.953`, best epoch **13** of
40 (stopped early: early stopping: no val macro-F1 gain for 8 epochs), 9.1 min
on mps.

**Validation and held-out test are reported separately and never mixed.**
Validation selected the epoch and the ROI context factor. The test split was
touched exactly once, after every design decision was frozen.

Both levels are given because they answer different questions. **Slice level**
is what the network does per input. **Patient level** is what the *application*
does — it aggregates several slices into one answer per case, which is exactly
what the patient-level aggregation reproduces, so it is the honest headline.

### Held-out test — slice level (n=690)

| metric | value |
|---|---|
| accuracy | 0.9246 |
| balanced accuracy | 0.9116 |
| macro F1 | 0.9158 |
| weighted F1 | 0.9240 |
| macro ROC-AUC (one-vs-rest) | 0.9857 |

| class | precision | recall | F1 | ROC-AUC (ovr) | support |
|---|---|---|---|---|---|
| meningioma | 0.8827 | 0.8412 | 0.8614 | 0.9758 | 170 |
| glioma | 0.9281 | 0.9770 | 0.9519 | 0.9908 | 304 |
| pituitary | 0.9519 | 0.9167 | 0.9340 | 0.9904 | 216 |

| true \ predicted | meningioma | glioma | pituitary |
|---|---|---|---|
| **meningioma** | 143 | 17 | 10 |
| **glioma** | 7 | 297 | 0 |
| **pituitary** | 12 | 6 | 198 |

### Held-out test — patient level (n=48) — the headline

| metric | value |
|---|---|
| accuracy | 0.9583 |
| balanced accuracy | 0.9608 |
| macro F1 | 0.9578 |
| weighted F1 | 0.9577 |
| macro ROC-AUC (one-vs-rest) | 0.9912 |

| class | precision | recall | F1 | ROC-AUC (ovr) | support |
|---|---|---|---|---|---|
| meningioma | 1.0000 | 0.8824 | 0.9375 | 0.9829 | 17 |
| glioma | 0.9474 | 1.0000 | 0.9730 | 0.9907 | 18 |
| pituitary | 0.9286 | 1.0000 | 0.9630 | 1.0000 | 13 |

| true \ predicted | meningioma | glioma | pituitary |
|---|---|---|---|
| **meningioma** | 15 | 1 | 1 |
| **glioma** | 0 | 18 | 0 |
| **pituitary** | 0 | 0 | 13 |

### Validation — used for model selection (n=621 slices, 46 patients)

| metric | slice level | patient level |
|---|---|---|
| accuracy | 0.9597 | 0.9783 |
| balanced accuracy | 0.9625 | 0.9815 |
| macro F1 | 0.9526 | 0.9804 |
| weighted F1 | 0.9602 | 0.9783 |

### Reading these numbers honestly

- Meningioma is the weakest class (0.841 slice-level recall),
  and its errors go to glioma. That is the clinically expected confusion: both
  are supratentorial enhancing masses, and the discriminator is the extra-axial
  location a single 2D crop shows only partially.
- Patient-level numbers are higher than slice-level because averaging over a
  patient's slices cancels individual bad slices. This is not a better model;
  it is the same model measured the way the product uses it.
- **These are figshare-domain numbers.** They do not measure performance on
  BraTS-format input, which is what the application actually receives. No
  tumour-type ground truth exists for BraTS in this project, so that number is
  unmeasured. See [Known limitations](#9-known-limitations).

### Training configuration

| | |
|---|---|
| optimiser | AdamW, weight decay 0.0001 |
| learning rate | trunk 0.0003, head 0.001, cosine annealed over 40 epochs |
| batch size | 32 |
| loss | cross-entropy, inverse-frequency class weights [1.3194, 0.6898, 0.9908], label smoothing 0.05 |
| frozen-trunk warmup | 2 epochs (head only) |
| gradient clipping | max-norm 5.0 |
| early stopping | validation macro F1, patience 8, best weights restored |
| mixed precision | **not used** — the training device was Apple MPS, where autocast coverage is partial. Pass `--amp` on CUDA. |
| ImageNet transfer | 100 tensors copied, 2 skipped (`fc.weight`, `fc.bias`) |
| seed | 1337 |
| torch | 2.14.0 |

Class weighting, label smoothing and the frozen warmup are each justified
above rather than applied by habit; `--no-class-weights` and `--no-pretrained`
exist so the contribution of the first two can be re-measured.

### Runtime

| stage | measured |
|---|---|
| classifier checkpoint load | ~0.3 s, once at startup |
| classification per case | **~0.15 s** (5 slices, CPU) |
| classifier checkpoint size | 44.8 MB |
| classifier parameters | 11,174,915 |

Classification adds well under a second to a job that spends minutes in the
3D U-Net. The two models never hold the accelerator simultaneously: the
classifier takes the same `_inference_lock` the segmentation used, and calls
`_release_device_memory()` when it finishes.

---

## 7. Failure isolation

Classification is **additive**. No state of the classifier reduces what a user
sees of their segmentation.

| segmentation | classifier | job | `classification.status` | user still sees |
|---|---|---|---|---|
| success | none registered | COMPLETED | `not_available` | everything |
| success | raises | COMPLETED | `failed` | everything |
| success | no tumour voxels | COMPLETED | `not_applicable` | everything |
| success | malformed payload | COMPLETED | `failed` (demoted) | everything |
| success | predicts | COMPLETED | `completed` | everything + prediction |
| **failed** | not run | FAILED | no result exists | the failure, and a rerun button |

`JobQueue._classify_case()` never raises. Failure messages are safe: no
filesystem path, no traceback, no exception class name.

A payload claiming `status: "completed"` with no parsable prediction is
**demoted to `failed`** in `ResultService.build_classification_info()`, so the
UI can never receive a success status with nothing to render.

### There is no mock classifier — deliberately

`MockInferenceService` exists for segmentation because a synthetic mask is a
visibly geometric blob a viewer recognises as fake. A synthetic
"Glioma — 94%" is indistinguishable from a real prediction on screen. So the
only two states are *a trained model classified this* and *no classification
was produced*.

A checkpoint carrying `synthetic_fixture: true` is **refused** by
`load_classifier_checkpoint()` unless the caller passes
`allow_synthetic_fixture=True`. The factory never does; only tests do.

---

## 8. Production checkpoint contract

Format `tumour-type-classifier-v1`. Self-describing; a bare `state_dict` is
refused because it carries no label mapping.

| version field | value |
|---|---|
| `classification_model_version` | recorded in the checkpoint (`model_version`) |
| `classification_dataset_version` | `figshare-1512427-v8` |
| `preprocessing_version` | `roi-t1ce-2ch-v1` |
| `label_mapping_version` | `cheng2015-3class-v1` |
| `compat_fingerprint` | 12-char SHA-256 over class ordering + label/preprocessing versions + model config + ROI config |

Checks before any weight loads, each fatal:

1. `format` must be `tumour-type-classifier-v1`
2. `class_keys` must equal the service's ordering **exactly**
3. `compat_fingerprint` must match (downgrade to a warning with
   `CLASSIFIER_STRICT_FINGERPRINT=false`; this does **not** relax the state_dict)
4. `synthetic_fixture` must be absent/false
5. `load_state_dict(strict=True)`, never relaxed

---

## 9. Known limitations

1. **Acquisition-domain gap.** Trained on non-skull-stripped clinical T1ce at
   0.49 mm in-plane / 6 mm slices; applied to skull-stripped BraTS data at
   1.0 mm isotropic. The ROI crop removes the skull from both, which is the
   main mitigation, but the domains still differ. Reported in `warnings` on
   every result and shown in the UI.
2. **BraTS cases are gliomas by construction.** A meningioma or pituitary
   prediction on BraTS-format input more likely reflects the domain gap than a
   genuine finding. Also reported in `warnings`.
3. **The test metrics are figshare-domain metrics.** They describe the model on
   held-out figshare patients. **No BraTS-domain ground truth for tumour type
   exists in this project, so the model's accuracy on the application's actual
   input distribution is unmeasured.** This is the single most important
   limitation.
4. **No grade, no malignancy.** Structural, not temporary — see §1.
5. **Slice-orientation mismatch.** The figshare set mixes axial, coronal and
   sagittal views; inference always takes axial slices.
6. **233 patients** is small. Per-class test support is 15–20 patients, so
   patient-level confidence intervals are wide.
7. **Classification depends on segmentation.** An empty or wrong mask yields
   `not_applicable` or a wrong ROI. The classifier cannot detect this.
8. **Single-worker queue**, unchanged from Phase 3. Classification adds a
   second model to the same serialised worker; the two never hold the device
   simultaneously (`_release_device_memory()` runs after each classification).

### Future work

That next step has now been investigated, and the answer changed. See
[`grade_dataset_comparison.md`](grade_dataset_comparison.md): **UCSF-PDGM**
(TCIA, CC BY 4.0, 495 patients) carries genuine per-case **WHO CNS 2021 grades
(2/3/4)** — verified from the official metadata file — while BraTS 2020 carries
only HGG/LGG and needs manual approval to obtain. The recommended research task
is therefore *WHO CNS 2021 grade 4 vs grade 2–3* on UCSF-PDGM, with
BraTS-TCGA-GBM/LGG as an external validation set; BraTS 2020, if obtained, would
be reported in its own HGG/LGG vocabulary and never mapped onto WHO numerals.

**No grade model exists**, none has been trained, and `who_grade` remains
`not_implemented` in the API. The task definition, training plan and
pre-registration model card are
[`grade_task_definition.md`](grade_task_definition.md),
[`grade_training_plan.md`](grade_training_plan.md) and
[`grade_model_card.md`](grade_model_card.md). The classification module is
structured to take a second head — the config, checkpoint contract, service
protocol and API schema are all task-agnostic — but the grade pipeline is
deliberately kept separate from this released classifier.

---

## 10. Commands

### Prepare the dataset

```bash
python -m venv .venv
.venv/bin/pip install -r training/requirements.txt

mkdir -p data/classification/raw && cd data/classification/raw
for id in 3381290 3381293 3381296 3381302; do
  curl -sSL -o "figshare_$id.zip" "https://ndownloader.figshare.com/files/$id"
done
curl -sSL -o cvind.mat "https://ndownloader.figshare.com/files/7005344"
mkdir -p ../mat && for f in *.zip; do unzip -q -o "$f" -d ../mat/; done
cd -

.venv/bin/python training/classification/prepare_dataset.py \
    --mat-dir data/classification/mat \
    --out-dir data/classification/prepared
```

### Train

```bash
.venv/bin/python training/classification/train.py \
    --prepared-dir data/classification/prepared \
    --out-dir     data/classification/runs/final \
    --epochs 40 --patience 8

cp data/classification/runs/final/classifier.pth models/classifier.pth
```

Re-run the ROI context sweep (validation only, test untouched):

```bash
.venv/bin/python training/classification/sweep_context.py \
    --prepared-dir data/classification/prepared \
    --out-dir data/classification/runs/sweep \
    --epochs 12 --factors 1.4 2.0 2.8
```

### Evaluate a checkpoint

```bash
.venv/bin/python training/classification/evaluate.py \
    --checkpoint models/classifier.pth \
    --prepared-dir data/classification/prepared \
    --split test \
    --out data/classification/runs/final/test_metrics.json
```

### Classify one case, outside the API

```bash
.venv/bin/python backend/scripts/classify_case.py \
    --checkpoint   models/classifier.pth \
    --case-dir     /path/to/case/input \
    --segmentation /path/to/case/output/segmentation.nii.gz
```

### Run the application with classification enabled

```bash
export MODEL_PATH=models/best_model.pth            # segmentation, unchanged
export CLASSIFIER_MODEL_PATH=models/classifier.pth # classification, new
export INFERENCE_BACKEND=pytorch

.venv/bin/uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000
cd frontend && npm install && npm run dev
```

Without `CLASSIFIER_MODEL_PATH` the application runs exactly as before and
every result reports `classification.status = "not_available"`.

### Tests

```bash
cd backend && ../.venv/bin/python -m pytest       # backend, incl. classification
cd frontend && npx vitest run                     # frontend
```

---

## 10b. End-to-end verification on a real MRI

`backend/scripts/e2e_classification_check.py` drives the actual API in-process
— signup, upload, the real job queue, the real 3D U-Net, the real classifier —
and asserts the result rather than printing it.

```bash
.venv/bin/python backend/scripts/e2e_classification_check.py \
    --case-dir /path/to/BraTS2021_00495 \
    --data-dir /tmp/e2e
```

Run against **BraTS2021_00495** (240×240×155, 1 mm isotropic, orientation
L/P/S, with ground truth):

```text
health        {'status': 'ok', 'model_loaded': True,
               'inference_source': 'pytorch', 'classifier_loaded': True}

── SEGMENTATION ─────────────────────────────────────────────
  inference_source   pytorch
  model_version      unet3d-ep28-bba425f88b63
  provenance status  verified_real
  whole tumour       93.54 cm³ (93,541 voxels)
    NCR (Necrotic Core)          20.31 cm³
    ED (Peritumoral Edema)       42.69 cm³
    ET (Enhancing Tumor)         30.54 cm³
  mean Dice          0.9372
  mean HD95          1.67 mm

── CLASSIFICATION ───────────────────────────────────────────
  status             completed
  Model prediction   Glioma
  Model confidence   96.6%
    Meningioma             2.7%
    Glioma                96.6%
    Pituitary tumour       0.7%
  WHO grade          not_implemented
  Benign/malignant   not_implemented
  classifier         tumour-type-resnet18-ep13-f10.953
  checkpoint         bbbcfdbde6fe
  modality read      T1CE
  slices aggregated  5 [86, 87, 88, 85, 84]
  ROI source         segmentation produced by this job's 3D U-Net inference
  classify time      1.329s

  PASS  segmentation and classification both produced real, traceable output.
  Total wall clock: 356.5s
```

Glioma is the correct answer — every BraTS case is a glioma — and the five
slices agreed closely (0.963–0.978 individually), so the confidence reflects
genuine agreement rather than one lucky slice.

**The ROI came from the model's own segmentation, not the uploaded ground
truth.** Running `classify_case.py` on the same case with the *ground-truth*
mask gives Glioma **97.0%** against the pipeline's **96.6%** — a small,
expected difference that confirms the served path consumed the U-Net's
prediction.

Timing: classification is **1.3 s** of a **356 s** job. Segmentation
dominates; the classifier is not a meaningful cost.

---

## 11. API

`GET /api/v1/results/{result_id}` gains a **required** `classification` block.
`GET /api/v1/results/{result_id}/report` carries the same block.
`GET /api/v1/results/{result_id}/classification` returns it alone — always
**200** for a result that exists, because an absent classification is a
*status*, not a missing resource.

```jsonc
{
  "result_id": "...",
  "segmentation": { "available": true },
  "measurements": { "...": "unchanged" },
  "evaluation":   { "...": "unchanged" },
  "classification": {
    "status": "completed",              // read this FIRST
    "prediction": {
      "class_key": "glioma",
      "label": "Glioma",
      "confidence": 0.8123,
      "description": "Intra-axial tumour of glial origin. The dataset does not distinguish low-grade from high-grade glioma, so no grade is predicted.",
      "probabilities": [
        { "class_key": "meningioma", "label": "Meningioma",       "probability": 0.1000 },
        { "class_key": "glioma",     "label": "Glioma",           "probability": 0.8123 },
        { "class_key": "pituitary",  "label": "Pituitary tumour", "probability": 0.0877 }
      ]
    },
    "who_grade":        { "status": "not_implemented", "reason": "NOT IMPLEMENTED — ..." },
    "benign_malignant": { "status": "not_implemented", "reason": "NOT IMPLEMENTED — ..." },
    "provenance": {
      "model_version": "...", "checkpoint_id": "...",
      "dataset_version": "figshare-1512427-v8",
      "dataset_doi": "10.6084/m9.figshare.1512427.v8",
      "dataset_license": "CC BY 4.0",
      "preprocessing_version": "roi-t1ce-2ch-v1",
      "label_mapping_version": "cheng2015-3class-v1",
      "source_modality": "t1ce",
      "slices_used": 5, "slice_indices": [70, 71, 72, 73, 74],
      "roi_source": "segmentation produced by this job's 3D U-Net inference",
      "inference_seconds": 0.42, "device": "cpu",
      // DATASET-level, PATIENT-level. Never this case's confidence.
      "held_out_test_macro_f1": 0.9578,
      "held_out_test_macro_f1_level": "patient",
      // Secondary analysis, carried so the two can be compared.
      "held_out_test_macro_f1_slice_level": 0.9158
    },
    "message": null,
    "disclaimer": "AI-assisted analysis. ... not a diagnosis ...",
    "warnings": ["..."]
  }
}
```

`prediction` is non-null **only** when `status == "completed"`.

`GET /api/v1/health` gains `classifier_loaded` (false never degrades `status`).
`GET /api/v1/model/info` gains a `classification` block describing the
classifier, its task, and its held-out metrics.

---

## 12. UI

`frontend/src/components/results/ClassificationPanel.tsx`, rendered on the
results page and as section 6 of the report. It enforces three rules
structurally:

1. a prediction renders **only** for `status === "completed"` with a prediction
   object — no placeholder, no "—%", no default label
2. WHO grade and benign/malignant always render as a "Not implemented" badge
   plus the backend's reason
3. confidence is always shown beside the **full distribution** and labelled
   "Model confidence", never as certainty

```text
AI ANALYSIS — TUMOUR TYPE
─────────────────────────────────────────────
Model prediction          Model confidence
Glioma                    81.2%
                          Mean probability across 5 analysed slices.
                          This is the model's confidence, not a
                          probability that the finding is correct.

All class probabilities
  Meningioma        10.0%  ████
  Glioma            81.2%  ████████████████████████████████
  Pituitary tumour   8.8%  ███

WHO grade           [NOT IMPLEMENTED]
  the figshare dataset carries no WHO grade annotation …
Benign / malignant  [NOT IMPLEMENTED]
  the figshare dataset carries no benign/malignant annotation …

AI-assisted analysis. This is a model prediction with an associated
confidence, not a diagnosis, and it has not been clinically validated.
It must be reviewed by a qualified medical professional.
```

No existing page was redesigned. The viewer, 2D slices, 3D visualisation,
measurements and Dice/HD95 panels are untouched.
