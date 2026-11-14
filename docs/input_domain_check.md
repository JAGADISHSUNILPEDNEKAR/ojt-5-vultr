# Input similarity check

**Status:** shipped, advisory. Built 2026-10-02.
**What it is:** an indicative comparison of a study's intensity distribution
against a small reference set.
**What it is not:** a validated out-of-distribution detector. It has no measured
detection rate, it never gates a job, and it never alters a segmentation, a
measurement or a prediction.

---

## 1. Why a geometry check cannot do this job

Both shipped models degrade on BraTS-SSA. The grade ensemble's probability lands
in the 0.5–0.6 calibration bin, which holds **zero** calibration patients, and
the tumour-type classifier returned 0 of 3 correct there against a held-out
macro F1 of 0.958 on its own test split.

Measured on the studies available locally, BraTS-SSA is **geometrically
identical** to the training domain:

| | shape | spacing | skull-stripped |
|---|---|---|---|
| BraTS 2021 (n=7) | 240 × 240 × 155 | 1.0 × 1.0 × 1.0 mm | yes |
| BraTS-SSA (n=5) | 240 × 240 × 155 | 1.0 × 1.0 × 1.0 mm | yes |

A training-geometry guard — the natural first instinct, and what
`remaining.md` §5.1 proposed — would pass every one of these studies. It is
still worth adding for *other* malformed input, but it cannot see the domain
that actually degrades. What differs is acquisition quality, and that shows up
as tissue contrast.

## 2. The statistic

Per modality, over the non-zero foreground:

```
bulk_fraction = IQR / (p95 − p5)
```

the share of the distribution's spread held in its middle half. The reported
figure is the mean over T1, T1ce, T2 and FLAIR.

Three properties earn it its place:

1. **Invariant to intensity rescaling.** It is a ratio of two spreads, so any
   affine rescaling cancels (verified to float precision, ~3 × 10⁻⁸). A
   scanner's gain cannot move it, a header rescale factor cannot move it, and
   the per-case foreground z-score the model's own preprocessing applies cannot
   move it. It measures distribution *shape* and nothing else.
2. **It falls when tissue contrast falls.** Weaker separation between tissue
   classes moves mass out of the central bulk and into the tails.
3. **It is cheap.** Four percentile passes over the input volumes, inside its
   own error boundary, after inference has already succeeded.

## 3. What was measured

Reference: the 7 BraTS 2021 studies available locally — the segmentation
checkpoint's training distribution. Comparison: the 5 BraTS-SSA studies, the
measured degradation domain.

| | mean bulk fraction | range |
|---|---|---|
| BraTS 2021 (n=7) | 0.3170 ± 0.0268 | 0.2883 – 0.3565 |
| BraTS-SSA (n=5) | 0.2300 ± 0.0265 | 0.1970 – 0.2697 |

**The ranges are disjoint**, with a margin of 0.0199. All 5 BraTS-SSA studies
fall below the reference range.

Under leave-one-out — each reference study scored against the range of the other
6, because scoring it against a range it helped define is circular — **1 of 7**
reference studies (`BraTS2021_00005`) also falls below. So on this evidence the
check flags the degradation domain 5/5 and misfires on roughly 1 in 7 in-domain
studies.

`docs/input_domain_reference.json` holds every per-study number, and
`backend/scripts/build_input_domain_reference.py` rebuilds it with the same code
the application calls at runtime, so the reference cannot drift from the
statistic.

## 4. What was tried and rejected

Two aggregations were tested first and **did not separate the domains**. They
are recorded because the negative result is the reason the shipped design
reports a range rather than a score.

**Max |z| over nine features** (per-modality IQR and p5–p95 spread, plus brain
fraction):

| | range |
|---|---|
| BraTS 2021, leave-one-out | 1.54 – 3.83 |
| BraTS-SSA | 2.96 – 7.00 |

Overlapping, and badly: `BraTS2021_01630` scores 3.83, above two SSA studies.
With nine features and n = 7, the maximum of several z-scores is large by
construction — a multiple-comparisons artefact, not a signal.

**RMS z over the same nine features:** in-domain LOO 0.89 – 1.96, SSA
1.36 – 2.93. Also overlapping (`BraTS-SSA-00018` at 1.36 sits below
`BraTS2021_00005` at 1.96).

The feature set was chosen on mechanism — contrast and conformance — rather than
by picking the best-separating features, because selecting from 48
modality × feature combinations against 5 shift studies would fit the sample and
make any reported separation meaningless. Of the top individually separating
features, three did separate perfectly (`t1.p95`, `t1.p25`, `flair.iqr`), and
they are *not* what shipped, for exactly that reason.

## 5. Why no threshold

The reference range separates all 12 studies, so a threshold at the midpoint of
the gap would score 12/12 here. That number would be meaningless: the threshold
would be fitted to the same 12 studies it was evaluated on, with n = 7 and
n = 5.

So the check reports **which side of the reference range** a study falls on, with
the measured evidence for what that has meant so far, and no probability and no
detection rate. This follows the same rule the project already applies to the
grade calibration bins: report the measured bins, label them indicative, and
refuse to turn them into a confidence number.

## 6. The four statuses

| status | meaning |
|---|---|
| `below_reference` | Narrower than every reference study — the direction the degradation domain sits in. A caution, not a verdict. |
| `within_reference` | Inside the range. **Not a clean bill of health:** small reference set, distribution shape only. |
| `above_reference` | Wider than every reference study. Unmeasured territory; the degradation domain sat below, not above. |
| `not_available` | No reference, fewer than four measurable modalities, or the check could not run. **Never a pass.** |

`not_available` is load-bearing. A record that cannot be read, a reference file
that is missing, and a study whose statistic cannot be formed all report it
rather than the reassuring `within_reference`, and the panel never styles it as
reassurance.

## DICOM studies

`clinical-dicom-v1` calls this check only after the four preprocessed model
inputs exist (`source = preprocessed_model_inputs`). Until SRI24 registration
and skull stripping can be reproduced from this repository, the DICOM
provenance records `not_run`. `not_run` is not a pass and does not make a study
eligible for inference. `below_reference` stays a caution and does not gate
NIfTI jobs.

## 7. Limits worth stating plainly

- The reference is **7 studies**, not the 1251-case training set. The spread is
  weakly estimated.
- 5 shift studies cannot establish sensitivity. "5 of 5" is an observation, not
  a rate.
- It compares distribution shape only. It does not inspect anatomy, it is not an
  image-quality score, and it cannot tell anyone whether the segmentation is
  correct.
- The reference describes the **segmentation** checkpoint's training domain. The
  grade ensemble was trained on UCSF-PDGM and the type classifier on figshare
  T1ce slices, so for those two models a below-range result is a weaker signal
  than for the segmentation.
- A study can be shifted in ways this statistic cannot see.

## 8. What would strengthen it

1. Rebuild the reference over the full BraTS 2021 training set — the single
   biggest improvement, and only an I/O cost.
2. Measure against more BraTS-SSA studies to turn "5 of 5" into something with a
   confidence interval.
3. Correlate the statistic with per-case Dice where ground truth exists, which
   would move it from "less similar" to "expect this much less accuracy".

Until (1) and (2) are done, the wording in the panel and in
`InputSimilarityInfo` must keep saying indicative.
