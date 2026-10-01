# WHO CNS grade — production integration

**Status: integrated. Research artefacts unchanged; the test split stays
closed.**

This document records the engineering integration of the frozen Phase 24
WHO CNS grade ensemble into the production application. It adds no experiment
and changes no research result. Every quantity it serves was fixed in
[`grade_resnet18_roi_v2_final_model_lock.md`](grade_resnet18_roi_v2_final_model_lock.md)
before the model was fitted, and the one-time held-out evaluation is reported
in [`grade_resnet18_roi_v2_final_test_result.md`](grade_resnet18_roi_v2_final_test_result.md).

---

## 1. The decision this document records, and the one it overrides

Section 3 of the final-test document ends:

> **Conclusion: the classical baseline is not replaced.** `who_grade` remains
> `not_implemented` in production.

That recommendation stands as a *research* conclusion and is not retracted:
at the locked 0.5 threshold the CNN's balanced accuracy (0.7242) falls well
short of the pre-registered escalation bar (0.9679), and the comparison is
unambiguous.

The model is nonetheless served, as an explicit product decision taken after
that result and with it in view. The reasoning, stated so a later reader is
not left to infer it:

- The grade is presented as **one labelled research output among several**,
  never as the application's answer, and the panel carries the model's own
  limitations — including the 0.474 specificity on grade 2-3 — next to every
  prediction it makes.
- It is **off by default.** No checkpoint path is configured in the
  repository, in `.env.example`, or in the container, so an unconfigured
  deployment reports `who_grade: not_available` and behaves exactly as it did
  before. Serving the grade is an explicit per-deployment act.
- Nothing about the model changed to make it deployable. The ROI, the epoch,
  the seeds, the threshold, the aggregation and the weights are the frozen
  ones, byte for byte.

What this decision does **not** license: reporting the grade as a diagnosis,
quoting the probability as a calibrated per-patient figure, tuning the
threshold now that the shortfall is known, or re-opening the test split to
improve the number. §25 of the integration brief and §22 of the
pre-registration both still apply.

## 2. The served model

| Quantity | Value | Source |
| --- | --- | --- |
| Architecture | ResNet-18, 4-channel stem, `Linear(512, 1)` | pre-registration §9 |
| Input channels | `[T1c, FLAIR, T2, whole-tumour mask]` | task definition |
| ROI context factor | **1.75** | Stage A, 18-cell train-only design |
| ROI size | 128 × 128 | pre-registration |
| Axial slices | ≤ 20, ≥ 32 tumour voxels, `np.linspace`, sorted | Phase 21B |
| Epoch | **8** (schedule `T_max = 15`) | Stage A median |
| Seeds | 20240517, 20240518, 20240519 | pre-registration §9 |
| Slice → patient | mean sigmoid probability | pre-registration §11 |
| Model → ensemble | arithmetic mean of the three patient probabilities | pre-registration §10 |
| Threshold | **0.5**, never tuned | pre-registration §11 |
| Target | binary: WHO CNS Grade 4 vs Grade 2-3 | task definition |
| Model version string | `who-grade-resnet18-roi-v2` | this integration |

The target is **binary**. The application never presents grade 2 and grade 3
as separate predictions, because the model was trained on them as one class.

## 3. Where the mask comes from

```text
uploaded .nii / .nii.gz  (t1, t1ce, t2, flair)
        ↓
case validation (unchanged)
        ↓
trained 3D U-Net, sliding window      ← unchanged
        ↓
segmentation.nii.gz, BraTS labels {0,1,2,4}, this job's own directory
        ↓
whole-tumour mask = (segmentation > 0)       ← binary; compartment identity
        ↓                                       is deliberately discarded
1.75× tumour box, 128×128, ≤ 20 axial slices
        ↓
[T1c, FLAIR, T2, mask], training-fitted standardisation
        ↓
3 frozen ResNet-18s → mean over slices → mean over models → ≥ 0.5
        ↓
who_grade block on the result, API, frontend panel
```

The mask is the artifact *this job* wrote, handed to the grade service by the
job queue. It is never searched for by glob, never taken from a bundled
fixture, and never synthesised. If segmentation fails, the job fails and no
grade is claimed.

The mask reaching the network is binary on purpose. WHO CNS 2021 grades an
adult-type diffuse glioma 4 on necrosis or microvascular proliferation, and
BraTS labels 1 and 4 mark close analogues; `(segmentation > 0)` is identical
whether a tumour is labelled `{1}`, `{2}` or `{1, 2, 4}`, so the network
cannot read the grade-defining compartment annotation off its own input.

## 4. Preprocessing parity

`training/` is not shipped — the container copies `backend/app`,
`backend/scripts` and `models` only — so the production pipeline restates the
ROI geometry rather than importing it, exactly as
`training/grade/preprocess.py` restates the classifier's geometry rather than
importing `app/inference/classification/`.

Restatement without a check is how two implementations drift, so the drift is
tested. `backend/tests/test_grade_production_parity.py` imports **both**
implementations, runs them on the same synthetic NIfTI study, and asserts:

- the five-channel study array is **bitwise identical** (tolerance 0.0);
- the four-channel model input matches `cnn_data.load_model_input`;
- the standardised tensor matches `cnn_data.apply_channel_statistics`;
- each ROI primitive agrees individually — bounding box, square context box,
  `scipy.ndimage.zoom` at `order=0` and `order=1`, percentile normalisation,
  slice selection;
- every locked constant equals the value read from `training/grade/`, not a
  value retyped in the test.

## 5. Channel statistics

The frozen weights were fitted under per-channel statistics computed on the
298 training patients of the cf=1.75 ROI cache. Production cannot re-derive
them — the cache is not shipped — and must never estimate them from the
uploaded study, which would normalise every upload by its own distribution
and silently change what the weights see.

They are therefore **recovered and pinned**. The values in
`app/inference/grade/config.py::CHANNEL_STATISTICS` were read back from the
training cache with `cnn_data.channel_statistics` and verified against the
digest Stage B recorded:

```text
d64458f8f983e79aed65077e7887a3cdaf6467766d1211d46e19c77f8c84ad64
```

`verify_channel_statistics()` reproduces that digest at startup, with the
research code's own encoder, and **fails closed** if it does not match. There
is no fallback path that computes a substitute.

## 6. Checkpoint integrity

| Seed | SHA-256 |
| --- | --- |
| 20240517 | `7a66ec5a208f5075219bb99dfbf9f0ea9f9c1212d9e439c1f78d7bd1b191a775` |
| 20240518 | `3e8eafda31b6d063a5c6119598fb8ff74d0e31f23415660fb2ea5717a743f82a` |
| 20240519 | `c7d45c9dff5bfd65c425dc60233ff59f2f5bcdeb5f4fa126b45bff358e551f58` |

At startup, for each seed: the file must exist; its bytes must hash to the
value above; the contract travelling inside it must be the Phase 24 lock
(role `stage_b_final_model`, ROI 1.75, epoch 8, channel order
`[t1c, flair, t2, mask]`, the locked manifest hash); and its `state_dict`
must load with `strict=True`. The hash gate runs **before** `torch.load`, and
the load uses `weights_only=True`.

Any failure, including a single missing seed, yields
`UnavailableWhoGradeService`: the server starts, segmentation and tumour-type
classification are unaffected, and every result reports
`who_grade: not_available`. There is no setting that relaxes the hash check
and no partial ensemble — two of three is a different model from the one that
was evaluated.

## 7. Configuration

```bash
WHO_GRADE_ENABLED=true
WHO_GRADE_CHECKPOINT_20240517=<path>
WHO_GRADE_CHECKPOINT_20240518=<path>
WHO_GRADE_CHECKPOINT_20240519=<path>
WHO_GRADE_DEVICE=auto      # CUDA, then Apple MPS, then CPU
```

No host path is hardcoded; a test asserts that `/Volumes/`, `Extreme SSD` and
`/Users/` appear nowhere in the production package.

## 8. API

`who_grade` is a top-level block on `GET /api/v1/results/{id}` and on the
report, always present, alongside the existing `classification` block.
`GET /api/v1/results/{id}/who-grade` returns the same object and answers 200
even when no grade was produced — a 404 would be indistinguishable from an
unknown result id.

```json
{
  "who_grade": {
    "status": "completed",
    "classification": "WHO CNS Grade 4",
    "grade_group": "4",
    "probability_grade_4": 0.9127,
    "probability_grade_2_3": 0.0873,
    "threshold": 0.5,
    "provenance": {
      "model_version": "who-grade-resnet18-roi-v2",
      "roi_context_factor": 1.75,
      "roi_size": 128,
      "epoch": 8,
      "ensemble_size": 3,
      "seeds": [20240517, 20240518, 20240519],
      "valid_slices": 20,
      "threshold": 0.5,
      "mask_source": "whole-tumour mask derived from the segmentation this job's 3D U-Net produced for the uploaded study"
    },
    "limitations": ["..."],
    "disclaimer": "Research decision-support output — not a clinical diagnosis. ..."
  }
}
```

Statuses are `completed`, `not_available`, `failed` and `not_applicable`.
Every status other than `completed` carries a message and **no** grade group,
no probability and no provenance. Checkpoint identity is exposed as a 12-char
prefix; full digests stay in the operator log.

`classification.who_grade` is unchanged and still reports `not_implemented`.
It is a statement about the *tumour-type* model's dataset, which carries no
grade labels; the new block is a different model's answer. The frontend panel
says so explicitly so the two do not read as a contradiction.

## 9. Frontend

A `WhoGradePanel` renders below the tumour-type panel on the results page and
in the report. It shows the grade group, the model probability for each
group, the decision threshold, the model provenance and the model's
limitations, and it enforces in code:

- a grade renders only when the backend sent both a group and a finite
  probability;
- "Grade 2–3" is one answer and is never split;
- the number is labelled **Model probability**, never confidence, accuracy or
  "chance the patient has cancer", and is marked uncalibrated;
- held-out test figures are labelled dataset-level, not this study;
- no accuracy badge, and a research-use disclaimer on every state.

## 10. What was deliberately not touched

The 3D U-Net, its checkpoint, preprocessing, patch size, sliding-window
inference, overlap, post-processing, label mapping and API behaviour; the
tumour-type classifier, its checkpoint, preprocessing, config and schema; the
segmentation and classification metrics; every existing test; and the whole
of `training/grade/` apart from one test whose §21 clause this decision
supersedes (see `backend/tests/test_grade_roi_v2.py`, which now asserts the
stronger property that production cannot import the research pipeline).

## 11. Real end-to-end smoke test

Run on 2026-10-01 against the production code path, with nothing mocked.

**Study.** `UCSF-PDGM-004`, chosen from the **train** split and asserted
against `docs/grade_manifest.csv` before the run. The 98-patient held-out test
cohort was not read, no label was loaded and no metric was computed. The
dataset's own `tumor_segmentation.nii.gz` was deliberately **not** staged: the
mask had to come from the application's U-Net.

**Upload.** The four real modalities (`T1`, `T1c`, `T2`, `FLAIR`;
240 × 240 × 155, 1 mm isotropic) posted to `POST /api/v1/predict` as an
authenticated user.

**Startup.**

```text
health: {"status":"ok","model_loaded":true,"inference_source":"pytorch",
         "classifier_loaded":true,"who_grade_loaded":true}
checkpoint ids: 20240517 -> 7a66ec5a208f
                20240518 -> 3e8eafda31b6
                20240519 -> c7d45c9dff5b
channel statistics id: d64458f8f983
```

All three SHA-256 digests matched the locked values and the channel-statistics
digest matched `d64458f8…` before any weight was used.

**Result.** Job `COMPLETED` in 202 s (segmentation on Apple MPS, grade on CPU).

| | |
| --- | --- |
| Segmentation provenance | `verified_real`, `pytorch`, checkpoint `bba425f88b63` |
| Whole-tumour voxels | 38,694 — identical to the grade's `tumour_voxels` |
| Tumour type | Glioma (unchanged pipeline) |
| Axial slices scored | 20 of 20, indices 85–126, 0 dropped |
| ROI box | `[35, 123, 38, 126]` — square, side 88, scaled to 128 × 128 |
| Per-seed probability | 0.999987 / 0.999962 / 0.996754 |
| **Ensemble probability** | **0.998901** (mean of the three) |
| **Grade group** | **WHO CNS Grade 4** (≥ 0.5) |

`GET /api/v1/results/{id}/who-grade` returned a byte-identical object. A
second, independent run through a separately started `uvicorn` process
reproduced 0.9989, so the figure is not an artefact of one process.

**Fail-closed, checked against the real artifacts.** With the genuine three
files the ensemble loads; with one byte appended to the seed-20240518
checkpoint, with one file absent, and with one seed left unconfigured, the
factory returns `UnavailableWhoGradeService` and the server reports
`who_grade: not_available`. No partial ensemble and no grade in any of the
three failure cases.

**Frontend.** The `who_grade` block that run produced is committed verbatim as
`frontend/src/test/whoGradeRealPayload.ts` and rendered through the real
`WhoGradePanel` in `WhoGradePanel.real.test.tsx`, which asserts that the panel
shows "WHO CNS Grade 4" at 99.9 %, the locked parameters that run used, the
limitations and the disclaimer, and that no checkpoint path or full digest
reaches the browser. The production bundle builds (`npm run build`).

A browser-level visual check was **not** performed: the Claude in Chrome
extension was not connected in this session. What is verified is the real API
payload rendering through the real component, not a screenshot of the page.

## 12. Limitations carried into production

Quoted from §6 of the final-test document and rendered with every grade:

- Single-centre development and evaluation (UCSF-PDGM).
- Binary target; grade 2 and grade 3 are not separable by this model.
- 19 grade-2/3 patients in the test cohort; specificity 0.474 at the locked
  threshold.
- The segmentation mask is a model input.
- Uncalibrated output (Brier 0.0783, ECE 0.0621); no post-hoc calibration.
- No clinical validation and no claim of clinical effectiveness.
