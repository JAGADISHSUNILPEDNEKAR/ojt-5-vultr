# Model Card — Tumour-Type Classifier v1

> **This model predicts tumour type.**
> **It does not predict WHO grade.**
> **It does not predict cancer stage.**
> **It does not establish a medical diagnosis.**

---

## 1. Model details

| | |
|---|---|
| **Model name** | Tumour-Type Classifier (3-class) |
| **Model version** | `tumour-type-resnet18-ep13-f10.953` |
| **Checkpoint file** | `models/classifier.pth` (44,782,155 bytes) |
| **Checkpoint SHA-256** | `bbbcfdbde6fe40cb78c0638f11c92bf0d71f4f3cb5e3cb88e5c6a5d2c0789517` |
| **Checkpoint ID (short)** | `bbbcfdbde6fe` |
| **Checkpoint format** | `tumour-type-classifier-v1` |
| **Compatibility fingerprint** | `e2afe213d4d7` |
| **Dataset version** | `figshare-1512427-v8` |
| **Preprocessing version** | `roi-t1ce-2ch-v1` |
| **Label mapping version** | `cheng2015-3class-v1` |
| **Trained** | 2026-09-29, best epoch 13 of 21 run (early stopping, patience 8) |
| **Framework** | PyTorch 2.14.0, Python 3.14 |
| **Owner** | This repository. Research / coursework project. |
| **Licence (code)** | as the repository |
| **Task** | Single-label 3-way classification of tumour type from a tumour ROI |

### Checkpoint fingerprint — what it covers

`classifier_compat_fingerprint` is a 12-character SHA-256 over the class
ordering, the label-mapping version, the preprocessing version, the network
configuration and the ROI geometry. Anything that would silently invalidate
the weights is inside it; training hyperparameters are deliberately outside
it, because they may differ between runs without making a checkpoint wrong.

The service recomputes the fingerprint at startup and **refuses to load a
checkpoint whose fingerprint does not match** (`CLASSIFIER_STRICT_FINGERPRINT`,
default `true`). The class ordering is checked separately and is fatal
regardless — a permuted class list would mislabel every prediction with no
other symptom.

---

## 2. Dataset

**Cheng, Jun (2017). "brain tumor dataset". figshare.**
DOI [10.6084/m9.figshare.1512427.v8](https://doi.org/10.6084/m9.figshare.1512427.v8)

| | |
|---|---|
| **Licence** | **CC BY 4.0** (attribution required, redistribution and modification permitted) |
| **Size** | 3064 slices, all retained after validation (0 rejected) |
| **Patients** | 233, identified by `cjdata.PID` |
| **Modality** | T1-weighted contrast-enhanced (T1ce), 2-D axial/sagittal/coronal slices |
| **Geometry** | 512×512, 0.49 × 0.49 mm in-plane, 6 mm slice thickness, 1 mm gap |
| **Annotations** | per-slice tumour mask (`cjdata.tumorMask`) and border polygon |
| **Acquisition** | Nanfang Hospital (Guangzhou) and General Hospital, Tianjin Medical University, 2005-09 → 2010-10 |
| **Skull stripping** | **No** — these are ordinary clinical slices |
| **Grade labels** | **None** |
| **Benign/malignant labels** | **None** |
| **Citation** | Cheng et al., *PLoS ONE* 10(10) e0140381, 2015; *PLoS ONE* 11(6) e0157112, 2016 |

**Attribution required by CC BY 4.0 is given here, in
`backend/app/inference/classification/config.py`, in the checkpoint's own
metadata (`dataset_doi`, `dataset_license`), and in every API response's
`classification.provenance`.**

### Class distribution

| Class | Slices | Patients |
|---|---:|---:|
| Meningioma | 708 | 82 |
| Glioma | 1426 | 89 |
| Pituitary tumour | 930 | 62 |
| **Total** | **3064** | **233** |

No patient contributes slices of more than one class (verified, 0 mixed-label
patients).

---

## 3. Class definitions and label mapping

The dataset carries exactly one label per image, `cjdata.label`. The mapping
below is fixed by the dataset, not chosen:

| `cjdata.label` | Class key | Model output index | Display name |
|---:|---|---:|---|
| 1 | `meningioma` | 0 | Meningioma |
| 2 | `glioma` | 1 | Glioma |
| 3 | `pituitary` | 2 | Pituitary tumour |

**The model output index ordering is part of the compatibility contract** and
is hashed into the fingerprint. A checkpoint whose `class_keys` differ from
`("meningioma", "glioma", "pituitary")` is refused at load time.

| Class | What the label means |
|---|---|
| **Meningioma** | Extra-axial tumour arising from the meninges. The dataset provides no WHO grade, so no grade is predicted. |
| **Glioma** | Intra-axial tumour of glial origin. The dataset does not distinguish low-grade from high-grade glioma, so no grade is predicted. |
| **Pituitary tumour** | Tumour of the pituitary region (sella turcica). The dataset provides no WHO grade, so no grade is predicted. |

---

## 4. Architecture

ResNet-18, defined in-repo at `backend/app/inference/classification/model.py`
with torchvision-compatible parameter names, with two deviations from stock:

| | Stock ResNet-18 | This model |
|---|---|---|
| `conv1` input channels | 3 (RGB) | **2** (normalised T1ce crop, binary tumour mask) |
| `fc` | `Linear(512, 1000)` | **`Dropout(0.3)` + `Linear(512, 3)`** |

| | |
|---|---|
| **Trainable parameters** | **11,174,915** |
| **Initialisation** | ImageNet `resnet18-f37072fd` — 100 of 102 source tensors copied; `conv1.weight` adapted by averaging the RGB filters and rescaling by 3/2 to preserve output magnitude; `fc` left random |
| **Initialisation at inference** | none — the service builds the network with random weights and loads the trained `state_dict` with `strict=True`, so serving needs no torchvision and no network access |

---

## 5. Input and preprocessing

**Input to the network:** `float32` tensor of shape `(2, 128, 128)`.

| Channel | Contents |
|---:|---|
| 0 | T1ce ROI crop, percentile-clipped and min-max scaled to [0, 1] |
| 1 | Binary tumour mask over the same crop |

**Preprocessing (`roi-t1ce-2ch-v1`), identical at training and inference:**

1. Compute the tumour mask's bounding box.
2. Square it and scale by **`context_factor = 2.8`**, floored at 32 source
   pixels, clamped to the image, kept centred on the lesion.
3. Crop image and mask to that box.
4. Resample to 128×128 — bilinear for the image, nearest for the mask.
5. Clip image intensities to the **0.5–99.5 percentile range of the crop** and
   min-max scale to [0, 1].

Normalisation statistics come from the crop itself, not from the dataset, so
a uint16 clinical slice and a skull-stripped BraTS slice land on the same
scale without assuming either domain's intensity range.

The 2.8× context factor was **selected on validation macro F1** over
{1.4, 2.0, 2.8} → {0.9282, 0.9381, 0.9597}. Every sweep run was executed with
`--skip-test`; no held-out test number was computed for any of them.

**Parity is enforced by test, not by convention.**
`backend/tests/test_classification_parity.py` asserts that the training path
and the production path produce **bitwise identical** tensors (tolerance
`0.0`) across seven ROI geometries, four dtypes, three source resolutions,
four context factors, randomised lesion boxes, ≥60 real cached slices from all
three splits, and the 3-D service slice builder.

### From a 3-D case to a 2-D-trained model

The training data is 2-D; an uploaded case is a 3-D four-modality volume. The
service:

1. reads the case's **T1ce** volume and **this job's** segmentation output;
2. reorients both to closest-canonical (RAS) — in memory only; the stored
   segmentation artefact is untouched;
3. ranks axial slices by tumour cross-sectional area, keeping those with
   **≥ 30 tumour voxels**;
4. builds the ROI input for the **top 5** and runs them as one batch;
5. **averages the softmax vectors** and takes the argmax.

The reported confidence is the winning class's mean probability across those
slices.

---

## 6. Training configuration

| | |
|---|---|
| Epochs run / best | 21 run, **epoch 13** restored (early stopping, patience 8 on validation macro F1) |
| Batch size | 32 |
| Optimiser | AdamW, weight decay 1e-4 |
| Learning rate | trunk 3e-4, head 1e-3, cosine annealing over 40 |
| Frozen-stem warmup | first 2 epochs train the head only |
| Loss | cross-entropy, label smoothing 0.05 |
| Class weights | inverse frequency, mean-normalised: meningioma 1.3194, glioma 0.6898, pituitary 0.9908 |
| Gradient clipping | max-norm 5.0 |
| Mixed precision | **off** (trained on Apple MPS, where autocast coverage is partial) |
| Seed | 1337 |
| Device | Apple MPS |
| Wall clock | 548.6 s (9.1 min) |
| Selection metric | **validation** slice-level macro F1 |

**Augmentation — training split only.** Never applied at validation or test,
so the reported metrics are metrics of the production preprocessing path.

| | |
|---|---|
| ROI box scale jitter | ×0.85 – ×1.20 of the context factor |
| ROI box shift | ±8 % of the box side |
| Rotation | ±12° |
| Horizontal flip | p = 0.5 |
| Mask dilate/erode | p = 0.4, 1–2 pixels |
| Gamma | 0.80 – 1.25 |
| Brightness | ±0.08 |
| Gaussian noise | σ = 0.02 |

The geometric augmentations perturb the **box** and the **mask** specifically,
because at inference the mask comes from the 3-D U-Net rather than a human
annotator: the realistic train/serve gap is an imprecise mask and a slightly
wrong ROI, not generic photometric noise.

---

## 7. Patient split

Split over **patients** (`cjdata.PID`), never over slices, stratified by
class, seed `20240517`, fractions 0.60 / 0.20 / 0.20.

| Split | Patients | Slices | Meningioma | Glioma | Pituitary |
|---|---:|---:|---:|---:|---:|
| Train | **139** | 1753 | 413 | 790 | 550 |
| Validation | **46** | 621 | 125 | 332 | 164 |
| Test | **48** | 690 | 170 | 304 | 216 |

**Leakage audit result: PASS.** Independently re-derived from the cached
arrays (not from the splitting code's own assertions):

```text
Patients checked:        233
Cross-split patients:    0
Duplicate images:        0
Cross-split duplicates:  0
Patients in >1 split:    0
Mixed-class patients:    0
Result:                  PASS
```

SHA-256 was recomputed for all 3064 cached images and all 3064 cached masks;
all 3064 image digests are distinct and no digest spans two splits.

---

## 8. Test metrics

**Held-out test split, patient level (n = 48) — the primary result.**

| Metric | Value |
|---|---:|
| Accuracy | **0.9583** |
| Balanced accuracy | **0.9608** |
| Macro F1 | **0.9578** |
| Weighted F1 | 0.9577 |
| ROC-AUC (one-vs-rest, macro) | **0.9912** |
| ROC-AUC (one-vs-rest, weighted) | 0.9905 |

| Class | Precision | Recall | F1 | ROC-AUC (OvR) | Support |
|---|---:|---:|---:|---:|---:|
| Meningioma | 1.0000 | 0.8824 | 0.9375 | 0.9829 | 17 |
| Glioma | 0.9474 | 1.0000 | 0.9730 | 0.9907 | 18 |
| Pituitary tumour | 0.9286 | 1.0000 | 0.9630 | 1.0000 | 13 |

| true \ predicted | Meningioma | Glioma | Pituitary |
|---|---:|---:|---:|
| **Meningioma** | 15 | 1 | 1 |
| **Glioma** | 0 | 18 | 0 |
| **Pituitary** | 0 | 0 | 13 |

**Secondary — slice level (n = 690):** accuracy 0.9246, balanced accuracy
0.9116, macro F1 0.9158, macro ROC-AUC (OvR) 0.9857.

**Validation (n = 46 patients), used for model selection:** accuracy 0.9783,
macro F1 0.9804.

These numbers were re-derived from the committed checkpoint on an independent
run and match the checkpoint's own embedded metrics and
`data/classification/runs/final/test_metrics.json` **exactly** (max |Δ| = 0,
confusion matrices identical). Full detail, including both patient-aggregation
rules and calibration, is in
[`classification_v1_evaluation.md`](classification_v1_evaluation.md).

### Calibration

| Split | Level | ECE (15 bins) | Mean confidence | Accuracy |
|---|---|---:|---:|---:|
| Validation | slice | 0.0216 | 0.9499 | 0.9597 |
| Test | slice | 0.0239 | 0.9275 | 0.9246 |
| Test | patient | **0.1111** | 0.8697 | 0.9583 |

Slice level is close to calibrated. **Patient level is not**: the model is
*under*-confident, because averaging softmax vectors across slices pulls the
winning probability down whenever any slice disagrees while the argmax
usually survives. The displayed confidence is therefore systematically lower
than the observed hit rate on this dataset. This is the conservative
direction, but a displayed 87 % should not be read as "13 % chance of being
wrong". Temperature scaling fitted on validation (T = 0.8799) is **recorded
and not applied**; the API returns raw softmax.

---

## 9. Domain limitations

**The deployed pipeline's input is not the domain this model was trained on.**

| | Training data (figshare) | Deployment input (BraTS-style) |
|---|---|---|
| Acquisition | clinical scanners, 2 Chinese hospitals, 2005–2010 | multi-institutional BraTS cohort |
| Skull stripping | **no** | **yes** |
| In-plane resolution | 0.49 × 0.49 mm | 1.0 × 1.0 mm |
| Slice thickness | 6 mm + 1 mm gap | 1.0 mm, isotropic |
| Data form | single 2-D slices | 3-D volume, 4 modalities |
| Intensity | raw clinical uint16 | co-registered, resampled, normalised |
| Tumour mask at inference | human annotation | **3-D U-Net output** |
| Class composition | meningioma / glioma / pituitary | **glioma only, by construction** |
| Patient population | two hospitals, one country | multi-institutional |

Cropping to the tumour ROI removes the skull from both domains, which is what
makes the transfer tenable at all. It does not remove the rest of the gap.

**The 95.83 % held-out test accuracy is a figshare number. It is not a
measurement of performance on BraTS-format input and must not be quoted as
one.** No BraTS tumour-type ground truth exists in this project and none has
been manufactured.

Every successful classification carries both of these in its `warnings`
array, and the UI renders them.

### 9.1 What the gap costs, measured

BraTS cohorts are glioma by construction, which gives a usable label without
manufacturing one: every study in them is a glioma, so any other prediction is
wrong. Hand-checked on **2026-10-01** over ten deployed cases:

| Cohort | Studies | Correct (glioma) | Returned instead |
|---|---|---|---|
| BraTS 2021 | 7 | 6 | 1 meningioma, low confidence |
| **BraTS-Africa** | 3 | **0** | 3 meningioma |
| **Total** | **10** | **6** | |

**Six of ten**, against **0.958** held-out macro F1 on the figshare test
split. BraTS-Africa is nought for three, consistent with a wider acquisition
gap there — different scanners, frequently lower field strength.

Ten studies is an indication of the gap, not an evaluation, and it is recorded
as such in `app/inference/classification/domain.py`. It is quoted anyway,
because an unquantified "unreliable" invites a reader to supply their own
discount and most will pick a gentler one than six in ten.

### 9.2 Consequence: the prediction is not asserted in the product

Because `REQUIRED_MODALITIES` is `(t1, t1ce, t2, flair)`, **no upload path
exists on which this model is in domain**. The application therefore does not
state its output as the study's tumour type. `ClassificationInfo.call` carries
`status: "withheld"`, the panel shows "Not predicted" with no confidence
figure, and the class distribution is rendered below as what it is — a
measurement of this model on out-of-domain input.

The decisive case is clinical rather than statistical: WHO CNS 2021 grades
meningioma 1–3, so a meningioma headline beside the separate grade model's
"WHO CNS Grade 4" asserted a combination that does not exist. A caveat
underneath does not reach a reader who takes the headline. See ARCHITECTURE.md,
*The tumour type is not asserted on the input this app accepts*.

---

## 10. Known limitations

1. **Small test split.** 48 patients; 13 in the smallest class. One extra
   error moves a per-class recall by 5.6–7.7 %. Per-class figures are
   indicative, not precise.
2. **Patient-level confidence is under-calibrated** (ECE 0.1111) — §8.
3. **Three classes only.** There is no "none of these", no "normal", and no
   "other tumour type". Given any tumour ROI the model returns one of three
   labels, however far the input is from all three.
4. **A tumour mask is required.** With no segmented region the service
   returns `not_applicable` rather than a guess.
5. **2-D model on 3-D data.** Only 5 axial slices of the volume are read;
   sagittal and coronal information is discarded. Training slices came in all
   three orientations, deployment uses axial only.
6. **T1ce only.** The other three uploaded modalities are not read by the
   classifier.
7. **Mask provenance differs between training and serving** — human
   annotation vs 3-D U-Net output. Augmentation models this, but a
   systematically wrong segmentation produces a systematically wrong ROI, and
   the classifier has no way to detect that.
8. **Single training run, single seed.** No cross-validation, no seed
   ensemble, so there is no variance estimate around the headline figures.
9. **Slice count per patient varies** (test: 1–29). A patient contributing one
   slice gets a prediction from one slice; one of the two patient-level errors
   is such a case.
10. **No external validation.** The model has never been evaluated against any
    dataset other than the held-out split of the one it was trained on.
11. **Not evaluated for subgroup fairness.** The dataset carries no age, sex,
    ethnicity or scanner metadata, so no subgroup analysis was possible.

---

## 11. Intended use

- A **research / coursework demonstration** of a second ML pipeline running
  alongside, and isolated from, a brain-tumour segmentation system.
- Producing an **AI-assisted tumour-type suggestion with an explicit
  probability distribution and provenance** for a segmented case, for review
  by a qualified person.
- Reproducing and auditing the reported figshare metrics.

## 12. Non-intended use

- **Any clinical use.** Diagnosis, triage, treatment planning, screening, or
  any decision affecting a patient.
- Use as a medical device. This has no regulatory clearance of any kind.
- Deriving **WHO grade**, **benign/malignant status**, **cancer stage**,
  prognosis, or survival — none of which this dataset supports and none of
  which this model outputs.
- Quoting the figshare test metrics as performance on BraTS or on any other
  data distribution.
- Use on non-brain imaging, on modalities other than T1ce, or on images
  without a tumour region.
- Any use where a fabricated or unavailable prediction would be harmful and
  the `status` field is not checked first.

---

## 13. Medical disclaimer

> **This software is a research prototype. It is not a medical device, it has
> not been clinically validated, and it has no regulatory approval.**
>
> Its output is a machine-learning prediction with an associated confidence.
> It is not a diagnosis, and it must not be used to make or support any
> clinical decision. Any output must be reviewed by a qualified medical
> professional. The authors accept no liability for any use of this software.
>
> The model predicts a tumour **type** among three options. It does not
> predict WHO grade, it does not predict cancer stage, it does not distinguish
> benign from malignant, and it does not establish a medical diagnosis.

This disclaimer is returned on **every** classification response
(`classification.disclaimer`), regardless of status, and is rendered by the UI
on every result.

---

## 14. Failure behaviour

Classification is **additive**. No state of the classifier reduces what a user
can see of their segmentation.

| Status | Meaning | Prediction field |
|---|---|---|
| `completed` | a trained model classified this case's MRI | the prediction |
| `not_available` | no classifier registered or loadable on this server | **`null`** |
| `failed` | a classifier is loaded but this case could not be classified | **`null`** |
| `not_applicable` | the segmentation holds no tumour region | **`null`** |

There is **no mock classifier**, by design. A synthetic segmentation is a
visibly geometric shape; a synthetic "Glioma — 94 %" is indistinguishable from
a real prediction on screen. A checkpoint that self-identifies as a synthetic
fixture is **refused** on the production path
(`backend/tests/test_classification_no_mock.py` asserts this end to end).

`who_grade` and `benign_malignant` are stated as explicit `not_implemented`
statuses with a reason on **every** response, including successful ones, so a
client can never read an absent field as "grade unknown".

---

## 15. Reproduce

```bash
# 1. Prepare the dataset (needs the figshare .mat files)
python training/classification/prepare_dataset.py \
    --mat-dir data/classification/mat \
    --out-dir data/classification/prepared

# 2. Train
python training/classification/train.py \
    --prepared-dir data/classification/prepared \
    --out-dir data/classification/runs/final

# 3. Evaluate the committed checkpoint on the held-out test split
python training/classification/evaluate.py \
    --checkpoint models/classifier.pth \
    --prepared-dir data/classification/prepared \
    --split test

# 4. Regenerate this card's evidence
python training/classification/audit_leakage.py    --out-json docs/classification_v1_leakage_audit.json
python training/classification/release_evaluation.py \
    --out-json docs/classification_v1_evaluation.json \
    --out-md   docs/classification_v1_evaluation.md \
    --figures-dir docs/figures
python training/classification/error_analysis.py \
    --out-md   docs/classification_v1_error_analysis.md \
    --out-json docs/classification_v1_error_analysis.json
```

## 16. Related documents

| Document | Contents |
|---|---|
| [`classification_v1.md`](classification_v1.md) | Release overview, audit results, operations |
| [`classification_v1_evaluation.md`](classification_v1_evaluation.md) | Full metrics, both aggregation rules, calibration |
| [`classification_v1_error_analysis.md`](classification_v1_error_analysis.md) | Every test error, measured |
| [`classification_v1_leakage_audit.json`](classification_v1_leakage_audit.json) | Machine-readable leakage audit |
| [`Classification_Feature.md`](Classification_Feature.md) | Design rationale and dataset selection |
