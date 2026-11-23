# Research Requirements Document (RRD)

**Project:** BraTS 2021 3D U-Net brain tumor segmentation workbench — IEEE conference paper track
**Prepared:** 2026-09-28
**Basis:** `PRD_Research.md` (Medical Image Segmentation Research Analysis, prepared 2026-09-25)
**Purpose:** Convert the recommended research direction into testable requirements: what must be built, measured and frozen before the project can defensibly claim anything in a paper. Written for sign-off in the mentor discussion.

> **How to read this document**
> - Every statement about *this project* is taken from `PRD_Research.md`, which in turn cites the code, notebook outputs and checkpoint metadata. It is cited here as `(PRD §n)`. **I did not re-inspect the repository for this document.**
> - Every statement about *the literature* is cited as `[n]`. The numbering is the same as `PRD_Research.md` §30, and each reference **inherits its verification status from that document** (V-web, V-known, UNVERIFIED). Nothing was re-verified for this RRD. §25 lists the references that carry a requirement.
> - Each requirement has an ID, a priority, a source, and a verification method:
>   - **Pri:** **M** = must (the paper's claims fail without it). **S** = should (the paper is weaker without it). **C** = could (improves the paper if time allows).
>   - **Src:** `PRD §n` = taken from that section. **NEW** = added by this RRD because I found a gap or ambiguity while converting the analysis into requirements. NEW items need mentor confirmation.
> - "Shall" marks a requirement. "Verified by" says how you would show it is met.
> - Numbers that are not in the source are written `NR`, `TO MEASURE` or `ASSUMPTION`. Arithmetic done on PRD numbers is labelled *derived*. No values have been estimated or filled in.

**ID prefixes:** RQ research question · H hypothesis · D decision · DR data · MR model/training · DG degradation benchmark · FD failure detection · EV evaluation/metrics · ST statistics · RP reproducibility · CP compute · PR pre-registration · DL deliverable · CL claim · G gate · R risk · PP paper positioning

---

## 1. Executive Summary

**Bottom line:** this RRD makes **Direction 1** of the PRD (§11) the primary research track: an empirical, evaluation-centred study of what happens when one MRI sequence is present but degraded, wrong, or missing; whether robust training fixes it; and whether a cheap case-level signal detects what remains. Directions 2 (evaluation-protocol sensitivity) and 3 (compute-budgeted recipe) are kept as fallbacks that reuse Weeks 1–3 of work. The architecture is not a contribution and is frozen.

**Six things must be true before any result can be claimed** (each maps to requirements below):

1. A **locked test set** that no training, selection, or threshold decision touches (DR-02, DR-03).
2. **One committed evaluation script** with the BraTS conventions and unit tests (EV-01 to EV-06).
3. The baseline **retrained under the new protocol**; the existing epoch-28 checkpoint stays labelled selection-contaminated (MR-02, DR-04).
4. The **degradation benchmark and hypotheses frozen before** the first test-set run (DG-*, PR-01).
5. **≥ 3 seeds** for the baseline and the robust model, plus a strong nnU-Net baseline (MR-09, MR-06).
6. **External data** — BraTS-Africa is the long-lead item; request it in Week 1 (DR-05).

**What this RRD adds beyond the PRD** (all marked NEW; confirm with the mentor):

| # | Finding | Where handled |
|---|---|---|
| 1 | The PRD's "minimal set" of 7 training runs omits **M1**, yet **M3 vs M1** is a primary comparison (PRD §12.4). Minimal set is 8 runs. | MR-03, CP-02 |
| 2 | Summing the derived costs (§13) gives roughly 120–125 GPU-hours before Part C, B1 inference and external runs, against the PRD's "about 70–100" (PRD §28). | CP-02, R-05 |
| 3 | The blur / low-resolution family has "3" levels but only two downsampling factors (×2, ×4); ghosting levels have no parameters (PRD §12.3). | DG-03 |
| 4 | It is ambiguous whether M3 includes swap augmentation (PRD §14 implies yes; §12.2 lists only noise, blur, bias field, ghosting). This decides which conditions count as "unseen". | D-09, MR-11 |
| 5 | 33 cases have no ET (PRD §3.1), so "ET Dice < 0.5" is undefined for them. A failure rule for empty references is needed. | FD-03, EV-03 |
| 6 | Degradations must be confined to the brain foreground and applied before z-score normalization, or the pipeline's `voxel != 0` foreground definition breaks. | DG-04, DG-05 |
| 7 | 55 conditions × 3 regions = 165 tests per comparison (*derived*); a primary/exploratory split is needed for Holm to keep power. | ST-04 |
| 8 | With a strong model, clean-data failures (Dice < 0.5) will be rare, so AUROC on clean data may rest on very few positives. | FD-07 |
| 9 | Seed handling in paired tests, detector threshold selection, and AMP-vs-fp32 inference for the grid are unspecified. | ST-07, FD-08, CP-03 |

---

## 2. Scope

### 2.1 In scope

- Per-sequence degradation, swap and absence benchmark for BraTS-format glioma segmentation with a 3D U-Net.
- Robust-training interventions: sequence dropout, degradation augmentation, and both.
- Case-level failure detection (entropy, TTA disagreement, 3-seed ensemble disagreement), in-distribution and on an external cohort.
- A reproducible evaluation protocol: locked test set, single metric implementation, per-case CSVs.

### 2.2 Out of scope

| Item | Why | Src |
|---|---|---|
| New architecture (attention, transformer, Mamba, wider U-Net) | Saturated; contradicted by [10]; gains within fold noise [14] | PRD §7, §8, §11 |
| Absent-modality fusion methods and "which sequences matter" | Saturated [21]–[28] | PRD §7 |
| Explainability heatmaps | Insufficient evidence of a rigorous gap | PRD §7 |
| Real-time inference claims | No clinical latency requirement shown | PRD §7 |
| Foundation-model fine-tuning | Compute; already covered by [18] | PRD §7 |
| Web viewer, voice assistant, 3D mesh | Engineering, not research | PRD §8, §10 |
| Clinical validation, reader studies, prospective evaluation | Not possible with this design | PRD §26 |

---

## 3. Current Baseline (as-is)

All rows are from `PRD_Research.md`; the last column says which requirement they drive.

| Item | Current state | Src | Drives |
|---|---|---|---|
| Architecture | Plain 3D U-Net, **18,774,756** parameters; 4 channels in (T1, T1ce, T2, FLAIR); 4-class softmax out (mutually exclusive labels) | PRD §2.2 | MR-01 |
| Training budget | 29 epochs × 1,001 patches = **29,029** patch presentations, batch 1, accumulation 4; about 6% of the nnU-Net default of 1000 × 250 × 2 = 500,000 [6] | PRD §1, §2.3 | MR-10, CP-04 |
| Data | BraTS 2021 Task 1 training release, **1,251** cases, 240×240×155, 1.0 mm isotropic; NCR absent in 43 cases, ED in 1, **ET in 33** | PRD §3.1 | DR-01, FD-03 |
| Split | Patient-level random 80/20, seed 42: **1,001 / 250**. No test set | PRD §3.2 | DR-02 |
| Selection | Best proxy soft Dice on one foreground-oversampled 128³ patch per val case; early-stopping patience 10; same 250 cases later used for reporting | PRD §3.3 | DR-02, DR-04 |
| Reported metrics | Epoch 28 (README): WT 0.9288 / TC 0.8869 / ET 0.8429; HD95 6.64 / 5.17 / 4.49 mm. Epoch 19 (notebook): NCR 0.751 / ED 0.868 / ET 0.826. **No script or per-case CSV for the epoch-28 numbers** | PRD §3.3 | EV-01, EV-06 |
| HD95 | Empty side → NaN, case excluded (11 NCR and 10 ET cases in the 20-epoch run). Two implementations disagree | PRD §3.3 | EV-02, EV-07 |
| Missing sequences | Hard `ValueError`. No dropout in training | PRD §2.1, §2.3 | MR-03 |
| Augmentation | Flip, rotation ±15°, scale, intensity shift, gamma, noise. **No** elastic, blur, low-resolution, bias field, or modality dropout | PRD §2.3 | MR-04 |
| RNG | Per-worker streams repeat every epoch; not bit-reproducible; run resumed across 3 Kaggle sessions | PRD §3.4 | RP-03, RP-11 |
| Seeds | Single training seed | PRD §3.4 | MR-09 |
| Inference | 128³ patches, overlap 0.5, σ = 0.125·dim, CC ≥ 50 voxels; ≈ 6.2–6.4 s/case on a T4 (fp32); 2.16 GB allocated / 5.74 GB reserved; deterministic; no TTA | PRD §2.4 | CP-03, FD-01 |
| Uncertainty | Softmax discarded after argmax | PRD §9 | FD-01 |
| Hardware | Kaggle T4 (14.56 GB), PyTorch 2.10.0+cu128 | PRD §2.3 | CP-01 |

---

## 4. Research Objective, Questions and Hypotheses

**Objective.** Establish, with a locked test set and external validation, how a standard 3D U-Net's glioma segmentation fails when a single MRI sequence is degraded, wrong or missing; whether sequence-dropout plus degradation training reduces those failures at acceptable clean-data cost; and whether a cheap case-level signal can flag the failures that remain.

### 4.1 Research questions

| ID | Question | Track |
|---|---|---|
| RQ1 | How much does WT/TC/ET segmentation degrade when **one specific sequence** is absent, noisy, blurred or low-resolution, bias-field corrupted, ghosted, lacking contrast, or swapped? | Primary (PRD §11) |
| RQ2 | Does sequence dropout, degradation augmentation, or both reduce the worst-case loss without costing clean-data accuracy beyond a pre-set margin? | Primary |
| RQ3 | Can entropy, TTA disagreement, or ensemble disagreement detect ET/TC failures before a clinician sees the mask, in-distribution and on external data? | Primary |
| RQ4 | How much do BraTS results and model rankings change with checkpoint-selection leakage, HD95 empty-mask convention, label vs region metrics, and case- vs lesion-wise scoring? | Fallback (Direction 2) |

### 4.2 Hypothesis register

Falsification thresholds that the PRD does not give are to be fixed in the pre-registration file (PR-01), before test-set runs.

| ID | Hypothesis | Falsified if | If falsified |
|---|---|---|---|
| H1 | T1ce degradations and swaps harm ET/TC disproportionately; FLAIR and T2 degradations harm WT (PRD §11). *(Amended 2026-10-17, S2, approved by Jagadish Sunil Pednekar, 2026-10-17: H1 covers single-sequence degradations; swaps and contrast-absent are analysed separately.)* | T1ce ΔDice on ET/TC is not larger than for the other sequences on the primary conditions (threshold: PR-01), or the pattern reverses | Report the actual sensitivity map. If there are **no per-sequence differences**, switch to Direction 2 (G3) |
| H2 | Robust training (M3) reduces worst-decile Dice loss without lowering clean Dice by more than **1.0 Dice point** vs M0 (PRD §11, §17) | Lower 95% CI bound of (M3 − M0) on clean test is ≤ −1.0, **or** no worst-decile improvement | Report as a negative result; keep the sensitivity map and detection study |
| H3 | Ensemble or TTA disagreement detects failures (ET or TC Dice < 0.5) with higher AUROC and lower AURC than softmax entropy, and the ordering holds on BraTS-Africa (PRD §11) | AUROC ≈ 0.5, entropy is not worse, or the ordering collapses externally | Report as a negative result. Do not claim "detects failures" |
| H4 | Protocol choices shift absolute metrics by amounts comparable to or larger than typical architecture gains (about 0.5–2 Dice points [8][14]) and can flip rankings (PRD §11, Direction 2) | Effects are much smaller than 0.5 Dice points | Null result, still reportable |

---

## 5. Decisions Required

Owner for all: jb with the mentor. "Proposed default" is what this RRD assumes until decided.

| ID | Decision | Options | Proposed default | Needed by |
|---|---|---|---|---|
| D-01 | Primary direction | Direction 1 / Direction 2 | Direction 1, conditional on G2 (external data). Otherwise Direction 2 | Week 1 |
| D-02 | Validation scheme inside the 1,001 training cases | 5-fold CV / fixed 850/151 split (PRD §12.1) | Fixed 850/151 for compute reasons (5-fold multiplies training cost); decide against seed-variance needs | Week 1 |
| D-03 | Degradation order of operations | Degrade raw image then run the normal pipeline / degrade after normalization | Raw image, inside the brain mask, then per-modality z-score and crop (DG-04, DG-05) | Week 2 |
| D-04 | Failure rule for cases with empty ET reference | Predicted-ET-present = failure / exclude from ET analysis / other | Any ET voxels surviving the CC filter counts as an ET failure (FD-03) | Week 1 |
| D-05 | Size of the degradation-grid subset | 100 (PRD) / 150 / full 250 | 100, stratified; full 250 for clean and absent conditions (PRD §12.3) | Week 1 |
| D-06 | External set(s) | BraTS-Africa only / plus RHUH-GBM / plus de-duplicated UPenn | BraTS-Africa primary, RHUH-GBM backup (PRD §12.1) | Week 1 |
| D-07 | nnU-Net B1 budget | Matched to M0 GPU-hours / nnU-Net default (days on a T4) | Matched GPU-hours, declared explicitly (PRD §13) | Week 2 |
| D-08 | Target venue and page limit | ISBI / EMBC / BIBM / regional IEEE (PRD §20) | NR. Page limit decides which figures and tables are main vs supplementary (DL-03) | Week 4 |
| D-09 | Does M3 include swap and T1ce→T1 augmentation? | Yes (PRD §14 ablation "M3 − swap-type augmentation") / No | Yes; the ablation arm removes it. Tag every condition as seen or unseen per arm (MR-11) | Week 2 |
| D-10 | Minimum failure count to report AUROC | 10 / other | 10 positives (FD-07), flagged as a proposal | Week 4 |

---

## 6. Data Requirements

| ID | Requirement | Pri | Src | Verified by |
|---|---|---|---|---|
| DR-01 | The 1,251-case BraTS 2021 training release shall be the development pool for all newly trained models. | M | PRD §12.1 | Case-ID manifest committed |
| DR-02 | A **locked confirmatory test set** shall be designated whose segmentation outcomes do not appear in the project's records (outcome-unseen). No checkpoint selection, early stopping, hyperparameter choice, degradation-level choice, or detector-threshold choice shall use it. *(Revised 2026-10-17. The original text named the existing 250-case seed-42 split. Those cases selected the legacy checkpoint and their per-case results were inspected, so they are exploratory and selection-contaminated, not untouched. The proposed locked set is a fresh internal hold-out of 250 from the 994 eligible, outcome-unseen legacy-training cases (exposure rule in `confirmatory_cohort_proposal.md` §2); see `prereg_v1.md` §4 and `confirmatory_cohort_proposal.md`. Status 2026-10-17: approved (S13, Jagadish Sunil Pednekar); `holdout_seed` = 20261017; the hold-out was drawn ID-only on 2026-10-17 (250, `e0954279…`) and is the access guard's locked list.)* | M | PRD §12.1, §19 | Code review; `ml.eval.runs.check_case_access` against the hash-verified locked list |
| DR-03 | A validation split shall be drawn and its case list pinned by hash, with disjointness from the locked test set asserted in code. *(Revised 2026-10-17. Originally drawn from the 1,001 training cases. Under the proposal, 151 validation cases are drawn from the legacy 250, and training is the other 850; `ml.eval.caselists.confirmatory_partition`. Status 2026-10-17: approved (S13, Jagadish Sunil Pednekar); `validation_split_seed` = 20261018; drawn ID-only 2026-10-17 (151, `b632d799…`).)* | M | PRD §12.1, §18 | Hash manifest plus assertion |
| DR-04 | The epoch-28 checkpoint shall carry the label "selection-contaminated" wherever it is reported and shall not be primary evidence for any comparative claim. | M | PRD §12.1, §3.4 | Label on every table row |
| DR-05 | BraTS-Africa access shall be requested in Week 1. On receipt, the labelled case count, label set and preprocessing shall be verified ([43] used 60 labelled cases). *(Updated 2026-10-17: the TCIA collection lists 146 subjects, 95 adult gliomas + 51 other CNS tumours, all scanned at 1.5 T [55]; the processed BraTS 2023 package is CC BY 4.0 per the collection page. Not yet downloaded.)* | M | PRD §12.1, §29 | Access confirmation; count recorded in Table T1 |
| DR-06 | Any external set from a BraTS-contributing site (UPenn-GBM [46]) shall be de-duplicated against BraTS 2021 at case level before use. UCSF-PDGM [45] shall not be used as external unless the overlap is resolved. | M (if used) | PRD §3.4, §12.1 | Overlap report committed |
| DR-07 | Every external set shall pass through the same documented preprocessing as the development data (co-registration, skull-stripping, 1 mm isotropic, per-case foreground z-score). | M | PRD §19 | Preprocessing log per set |
| DR-08 | Licence, data-use agreement and redistribution terms for each dataset shall be recorded before publication. Per-case CSVs shall list case IDs only if the terms allow. | S | NEW | Table in the repository |
| DR-09 | FeTS institution partitions shall be checked against BraTS 2021 IDs before any per-institution analysis. If they cannot be mapped, the paper shall say "institution information unavailable". | C | PRD §12.1 | Verification note |
| DR-10 | RHUH-GBM [48] (40 patients, subregion labels) shall be prepared as a backup external set. | C | PRD §12.1 | Data staged and preprocessed |
| DR-11 | A fixed 100-case stratified subset of the test set (stratified by tumor volume and ET presence, fixed seed) shall be defined and committed **before any degradation-grid run**. | M | PRD §12.3 | CSV committed earlier than the first grid result |
| DR-12 | A per-case metadata table (tumor volume; NCR, ED, ET presence) shall be generated for every evaluation set to enable stratified reporting. | S | PRD §3.1 | File committed |

---

## 7. Model and Training Requirements

| ID | Requirement | Pri | Src | Verified by |
|---|---|---|---|---|
| MR-01 | The `UNet3D` architecture (18,774,756 parameters) shall be identical across M0–M3. | M | PRD §11 | Parameter count logged per run |
| MR-02 | **M0**: the current recipe retrained under the new protocol, seed 0. | M | PRD §12.2 | Config + checkpoint SHA |
| MR-03 | **M1**: M0 + sequence dropout (each sequence dropped with a single pre-registered p in 0.1–0.25, zero-filled). Required for the M3 vs M1 comparison. | M | PRD §12.2, §12.4; NEW (missing from minimal run set) | Config + checkpoint SHA |
| MR-04 | **M2**: M0 + per-sequence degradation augmentation (noise, blur/low-resolution, bias field, ghosting). | S | PRD §12.2 | Config + checkpoint SHA |
| MR-05 | **M3**: M0 + dropout + degradation augmentation, including swap and T1ce→T1 augmentation per D-09. | M | PRD §12.2, §14 | Config + checkpoint SHA |
| MR-06 | **B1**: nnU-Net 3d_fullres trained on the same train/val split and evaluated on the same locked test set, with its budget declared (D-07). | M | PRD §13 | Budget stated in Table T2 |
| MR-07 | **B2**: region-based (WT/TC/ET sigmoid) variant of M0. | S | PRD §12.2, §13 | Config + checkpoint SHA |
| MR-08 | **B3**: Swin UNETR (MONAI). Optional; memory-heavy on a T4. | C | PRD §13 | Config + checkpoint SHA |
| MR-09 | M0 and M3 shall each be trained with ≥ 3 seeds. M1, M2, B1 may be single-seed and shall be labelled as such. | M | PRD §12.2, §17 | Table T3 shows mean ± SD |
| MR-10 | All arms shall share the same split, epoch budget, patch sampler and augmentation probabilities, except the manipulated factor. | M | PRD §14 | Config diff between arms shows only the intended change |
| MR-11 | Every degradation condition shall be tagged "seen" or "unseen" for each arm (what the arm trained on), and results shall be reported separately for seen and unseen families. | S | NEW | Tag column in the results tables |
| MR-12 | The reported checkpoint of every arm and seed shall be the final epoch of the fixed epoch budget: no early stopping and no best-epoch selection. The validation split may be used for monitoring and detector thresholds only, and the test set for neither. The full SHA-256 of every reported checkpoint shall be recorded. *(Amended 2026-10-17 per S6, approved by Jagadish Sunil Pednekar, 2026-10-17 (`prereg_v1.md` §6.4). The original text read: "Checkpoint selection and early stopping shall use the validation split only." It assumed the legacy recipe, which kept the best proxy-Dice epoch under early-stopping patience 10 (§3 "Selection"). That recipe is historical context only; the legacy run never triggered early stopping.)* | M | PRD §12.1, §18 | Run logs |
| MR-13 | The `worker_init_fn` reseeding shall include the epoch so per-worker random streams do not repeat every epoch. | S | PRD §3.4, §23 | Unit test or log of first-batch parameters across epochs |

**Minimal training set** (PRD §12.2, corrected for MR-03): M0 × 3 seeds, M3 × 3 seeds, M1, B1 = **8 runs**. M2, B2, B3 are added only if compute allows.

---

## 8. Degradation Benchmark Requirements

### 8.1 Conditions (from PRD §12.3)

Each degradation is applied to **one sequence at a time** (T1, T1ce, T2, FLAIR).

| Family | Levels | Sequences | Conditions | Trained on by (default, D-09) |
|---|---|---|---|---|
| Absent (zero-filled) | 1 | 4 | 4 | M1, M3 |
| Noise (Gaussian / Rician) | 3 (σ = 0.05, 0.10, 0.20 of brain SD, matching [34]) | 4 | 12 | M2, M3 |
| Blur / low-resolution (anisotropic ×2, ×4 in the slice direction, then upsample) | 3 | 4 | 12 | M2, M3 |
| Multiplicative bias field | 3 (peak swing 0.3, 0.5, 0.8 [34]) | 4 | 12 | M2, M3 |
| Motion-like k-space ghosting | 3 | 4 | 12 | M2, M3 |
| Contrast absent (T1ce replaced by T1) | 1 | — | 1 | M3 |
| Sequence swap (T2 ↔ FLAIR; T1 ↔ T1ce) | 2 | — | 2 | M3 |
| **Total** | | | **55** | |

### 8.2 Requirements

| ID | Requirement | Pri | Src | Verified by |
|---|---|---|---|---|
| DG-01 | The benchmark shall apply degradations per sequence, one at a time, on the locked test set, for the 55 conditions above. | M | PRD §12.3 | Condition table with IDs |
| DG-02 | The full 55-condition grid shall run on the fixed 100-case subset (DR-11). Clean and absent conditions shall also run on all 250 test cases. | M | PRD §12.3 | Per-case CSVs |
| DG-03 | Every level shall have an explicit numeric parameter table, fixed before test runs. The PRD leaves three items open: (a) the third blur / low-resolution level (only ×2 and ×4 are listed), (b) the ghosting parameters, (c) Gaussian vs Rician noise. | M | PRD §12.3; NEW | Parameter table committed |
| DG-04 | Degradations shall act inside the original brain foreground mask; background shall stay exactly 0 so the `voxel != 0` foreground definition in preprocessing is preserved. | M | PRD §2.1; NEW | Test: background voxel count identical before and after degradation |
| DG-05 | Degradations shall be applied to the raw image, before per-modality z-score normalization and cropping (D-03). The order shall be documented. | M | NEW | Pipeline diagram (Figure F1) |
| DG-06 | Each (case, condition) pair shall use a deterministic seed so a degraded image can be regenerated exactly. | M | PRD §18 | Regeneration test |
| DG-07 | The same degradation module shall serve inference-time evaluation and training-time augmentation. | S | PRD §18 | One module, two call sites |
| DG-08 | Each level of each family shall be visually inspected on a fixed case and the images kept as Figure F2. | M | PRD §23 | Figure F2 |
| DG-09 | A gamma / intensity-scaling sanity condition shall be included; a small effect is expected because augmentation already covers it partly. | C | PRD §16 | Sanity row in Table T5 |
| DG-10 | The 15 non-empty sequence subsets shall be run for M0 and M3 only, for qualitative comparison with [27]. The paper shall not claim superiority on absent modalities. | S | PRD §16, §13 | Table T4 |

---

## 9. Failure-Detection Requirements

| ID | Requirement | Pri | Src | Verified by |
|---|---|---|---|---|
| FD-01 | Four case-level signals shall be implemented: (1) mean voxel entropy within the predicted tumor plus a boundary band; (2) TTA disagreement (sagittal flip plus mild intensity perturbation, 4–8 passes, pairwise Dice); (3) 3-seed ensemble pairwise Dice [33]; (4) predicted-volume inconsistency across TTA. | M | PRD §12.5 | Code and unit tests |
| FD-02 | Case-level failure shall be defined as ET Dice < 0.5 or TC Dice < 0.5, pre-registered, with sensitivity analyses at 0.3 and 0.7. | M | PRD §12.5 | PR-01 |
| FD-03 | For cases with an empty ET reference (33 of 1,251 in the development pool), failure shall follow a pre-registered rule, because ET Dice is degenerate there (D-04). Proposed: any ET voxels surviving the CC filter count as an ET failure. | M | NEW | Rule stated in PR-01 and unit-tested |
| FD-04 | Detectors shall be evaluated by AUROC, AURC (risk–coverage), and selective Dice at 80% and 90% coverage, with bootstrap CIs. | M | PRD §12.5, §15 | Table T7, Figure F5 |
| FD-05 | Evaluation shall cover test-clean, test-degraded and the external set. | M | PRD §12.5 | Table T7 rows |
| FD-06 | Detection shall be run on a pre-registered subset of conditions (proposed: clean; absent per sequence; the highest level of each family per sequence; the swaps), because TTA and ensemble inference multiply the cost of the grid. | M | NEW | Condition list in PR-01 |
| FD-07 | The number of failure cases (positives) shall be reported for every evaluation set and condition. AUROC shall be flagged unreliable, or withheld, where positives < 10 (D-10, proposed). | M | NEW | Positive counts in Table T7 |
| FD-08 | Any detector operating threshold shall be set on the validation split only, never on test or external data. Detectors shall use no ground-truth information. | M | NEW | Code review |
| FD-09 | Ablations shall compare signals (entropy vs TTA vs 3-seed ensemble vs ensemble + TTA) and aggregations (mean-over-tumor vs boundary-band vs volume-variance). | S | PRD §14 | Table T6 or supplement |
| FD-10 | Voxel-level calibration (ECE within the brain) shall be measured for M0 and M3 on clean test data. | S | PRD §15 | Figure F8 |

---

## 10. Evaluation and Metric Requirements

| ID | Requirement | Pri | Src | Verified by |
|---|---|---|---|---|
| EV-01 | A **single committed evaluation script** shall compute WT/TC/ET Dice, HD95, lesion-wise Dice/HD95, and volume error (mL, signed and absolute, WT and ET) for every reported result. | M | PRD §15, §18, §23 | Script in repo; all tables regenerate from it |
| EV-02 | HD95 shall follow the BraTS convention: false positive on an empty reference → 374 mm; both empty → 0 [51]. NaN exclusion shall not be used for reported results. *(Amended 2026-10-17 per S8a, approved by Jagadish Sunil Pednekar, 2026-10-17. This rule, with the S12 distance definition, governs **whole-region** HD95: an unweighted percentile of voxel-surface distances. **Lesion-wise** HD95 (EV-01) follows the official BraTS 2023 implementation, including its area-weighted surface distance (`prereg_v1.md` §5 J.1). They are two metrics, labelled separately in every result table, and never combined or compared.)* | M | PRD §3.3, §15 | Unit tests |
| EV-03 | The Dice rule for empty reference and/or empty prediction shall be stated in the script and unit-tested. The PRD specifies the HD95 rule but not the Dice rule. | M | NEW | Unit tests |
| EV-04 | BraTS regions shall be derived from labels as WT = {1, 2, 4}, TC = {1, 4}, ET = {4}, after mapping the internal label 3 to BraTS 4 (PRD §2.1). NCR/ED/ET label-wise scores are secondary. | M | PRD §2.1, §15 | Unit test on a synthetic volume |
| EV-05 | The script shall be unit-tested on synthetic spheres and hand-computed cases, including empty prediction, empty reference, both empty, and single-voxel objects. | M | PRD §23 | Test suite passes |
| EV-06 | A per-case CSV shall be committed for every reported model × condition, keyed by checkpoint SHA-256. | M | PRD §18 | CSVs in repo |
| EV-07 | The app's `MetricsService` HD95 shall not be used for paper results. Either reconcile it with EV-01 or label it "app only". | S | PRD §3.3 | Reconciliation note |
| EV-08 | Tail metrics shall accompany every mean: worst-decile Dice and the fraction of cases with Dice < 0.5. | M | PRD §15 | Tables T3, T5 |
| EV-09 | Sensitivity and precision per region shall be reported, to separate under- from over-segmentation under degradation. | S | PRD §15 | Supplement |
| EV-10 | ET-presence detection (sensitivity / specificity or AUROC) shall be reported, since 33 cases have no ET. | S | PRD §15 | Supplement |
| EV-11 | Parameters, inference time per case, peak GPU memory, and TTA / ensemble cost shall be reported. "Real-time" shall not be claimed. | S | PRD §15, §26 | Table T9 |
| EV-12 | Specificity and pooled-voxel Dice shall not be reported. | M | PRD §15 | Review |

---

## 11. Statistical Requirements

| ID | Requirement | Pri | Src | Verified by |
|---|---|---|---|---|
| ST-01 | The unit of analysis shall be the case (patient). Voxels shall never be pooled. | M | PRD §17 | Script design |
| ST-02 | Paired comparisons (e.g. M3 vs M0 on the same cases) shall use a two-sided Wilcoxon signed-rank test per region and condition, with the Hodges–Lehmann median difference and a 95% bootstrap CI (10,000 case resamples). | M | PRD §17 | Stats script with fixed bootstrap seed |
| ST-03 | Holm–Bonferroni correction shall be applied within each pre-specified family. Adjusted and unadjusted p-values shall both be reported. | M | PRD §17 | Table T5 |
| ST-04 | A small set of **primary conditions** shall be pre-specified (proposed: the highest level of each family for each sequence, plus absent, contrast-absent and swaps). The remaining grid shall be labelled exploratory. Testing all 55 conditions × 3 regions is 165 tests per comparison (*derived*). | S | NEW | PR-01 lists primary conditions |
| ST-05 | Non-inferiority on clean data: the lower 95% CI bound of (M3 − M0) Dice on the clean locked confirmatory test set shall be above −1.0 Dice point, for each region. *(Revised 2026-10-17: originally "the clean 250-case test set", meaning the legacy 250, which are no longer confirmatory; see DR-02.)* | M | PRD §11, §17 | Table T3 |
| ST-06 | M0 and M3 shall be reported as mean ± SD over ≥ 3 seeds. Effects below about 1 Dice point shall be interpreted against seed variance. | M | PRD §17 | Table T3 |
| ST-07 | Before any run, the paper shall fix how seeds enter paired tests. Proposed: per-case Dice averaged across seeds for the test, seed SD reported separately. *(Amended 2026-11-08 per SH-1, approved by Jagadish Sunil Pednekar, 2026-11-08 (`prereg_v1.md` §10.6): a seed is valid only with a COMPLETED, non-invalidated confirmatory checkpoint (REG-5a, REG-5b; a completed same-seed retry restores it; a failed attempt is never analysed); per-case values are averaged only over the valid seeds both arms of a contrast share; for arms with different sets of valid seeds (M3 − M1, or after a seed is lost) every statistic of that contrast uses the shared valid seeds; if two arms have no valid shared seeds, the affected confirmatory contrast is not estimable, with no substitution of unmatched seeds, no seed selection by observed performance, no adaptive fallback and no unmatched-seed sensitivity comparison in its place; an all-seed version is only a labelled sensitivity analysis that never substitutes for or obscures the confirmatory result; seed SD is reported per arm. The original proposal, kept above, averaged every seed. Timing not met: the rule was fixed after the first confirmatory run (M0 seed 0); seed handling is not a training dependency.)* | S | NEW | PR-01 |
| ST-08 | Failure-detection AUROC and AURC shall carry bootstrap CIs. Detector-vs-detector comparisons shall use a paired bootstrap (DeLong acceptable for AUROC). | M | PRD §17 | Table T7 |
| ST-09 | For Direction 2 only: ranking stability shall be reported as a bootstrap Kendall τ. | C | PRD §17 | Supplement |
| ST-10 | External results shall carry CIs and shall not be over-interpreted; with tens of cases, intervals will be wide. | M | PRD §17, §19 | Table T8 wording |
| ST-11 | The paper shall not rely on a single mean Dice, use normal-approximation CIs on bounded skewed Dice distributions, or test on the selection set. | M | PRD §17 | Review |

---

## 12. Reproducibility Requirements

| ID | Requirement | Pri | Src | Verified by |
|---|---|---|---|---|
| RP-01 | Training code shall be exported from the notebook to a scripted package or single `.py`, and a release tagged. | M | PRD §18 | Tag exists; fresh clone runs |
| RP-02 | The per-run `config.json` shall be committed for every model that appears in the paper. | M | PRD §18 | Config per checkpoint |
| RP-03 | Seeds shall be recorded per run. The paper shall state that training is not bit-deterministic. | S | PRD §18 | Run table |
| RP-04 | Train, validation and test case-ID CSVs shall be committed to the repository. | M | PRD §18 | CSVs in repo |
| RP-05 | The full SHA-256 of each checkpoint shall be recorded (existing fingerprint: `af663316e8bd`). | M | PRD §18 | Table T2 |
| RP-06 | A lock file with exact versions and the Kaggle image tag shall be committed. | S | PRD §18 | File in repo |
| RP-07 | GPU model and GPU-hours per run shall be reported. | S | PRD §18 | Table T2 |
| RP-08 | Inference settings (128³, overlap 0.5, σ = 0.125, CC ≥ 50, plus TTA settings) shall be reported. | M | PRD §18 | Paper methods |
| RP-09 | The degradation module shall be committed with fixed seeds and the parameter tables from DG-03. | M | PRD §18 | Module and tables in repo |
| RP-10 | External data provenance (version, case IDs, overlap checks) shall be documented. | M | PRD §18 | Provenance file |
| RP-11 | For resumed multi-session training, the number of resume cycles shall be recorded, and optimizer, scheduler, scaler and RNG state shall be saved and restored on resume. The PRD reports 3 resumable Kaggle cycles but does not say what state is restored. | S | PRD §2.3; NEW | Resume test |
| RP-12 | Every number in the paper shall be tied to a checkpoint SHA and a per-case CSV. | M | PRD §19 (11) | Traceability check at G5 |
| RP-13 | The README heading "Held-Out Validation" shall be renamed, and the 250 cases shall not be described as a test set for the epoch-28 checkpoint. | M | PRD §26, §29 | README diff |
| RP-14 | The notebook's stale failure-analysis narrative (64³ patches, 16 base channels) shall be corrected to the actual 128³ and 32. | C | PRD §3.4 | Notebook diff |

---

## 13. Compute and Infrastructure Requirements

| ID | Requirement | Pri | Src | Verified by |
|---|---|---|---|---|
| CP-01 | Epoch time and total GPU-hours shall be logged for every training run. The notebook does not log epoch time today. | M | PRD §12.2 | Run logs |
| CP-02 | The compute budget in §13.1 shall be re-estimated once CP-01 gives measured epoch times, and before Week 3 starts. | M | NEW | Updated table at G1 |
| CP-03 | If AMP is used for grid inference to save time, it shall be applied identically to all models, and its effect on clean-test Dice shall be checked against fp32 on a sample. The production path is fp32 and deterministic (PRD §2.4), so AMP changes numerics. | S | PRD §12.3; NEW | Parity note |
| CP-04 | The nnU-Net baseline (B1) shall be given an equal or explicitly declared GPU-hour budget; the budget shall appear in the paper. | M | PRD §13, §27 | Table T2 |
| CP-05 | Any TTA or ensemble cost shall be measured and reported next to its accuracy or detection benefit. | S | PRD §15 | Table T9 |

### 13.1 Budget (derived from PRD numbers, TO MEASURE)

Basis: PRD assumptions of ≈ 20 min/epoch on a T4 with AMP (≈ 10 GPU-h per 30-epoch run) and ≈ 30 GPU-h/week on Kaggle (both ASSUMPTION, PRD §12.2); inference at 6.4 s/case in fp32 (PRD §2.4).

| Component | Derivation | GPU-hours |
|---|---|---|
| Training, minimal set (8 runs; PRD's 7 plus M1) | 8 × 10 | ≈ 80 |
| Grid on 100-case subset, M0 + M1 + M3 | 55 conditions × 100 cases × 6.4 s ≈ 9.8 h per model, × 3 | ≈ 29 |
| Clean + absent on all 250 cases (net of overlap with the subset) | (5 × 250 − 5 × 100) × 6.4 s ≈ 1.3 h per model, × 3 | ≈ 4 |
| 15-subset study, M0 + M3 (11 subsets not already covered) | 11 × 250 × 6.4 s ≈ 4.9 h per model, × 2 | ≈ 10 |
| **Subtotal** | | **≈ 120–125** |
| Not yet estimable: B1 inference, TTA and ensemble passes (Part C), external inference, M2, B2, B3 | NR | TO MEASURE |

The PRD's "about 70–100 GPU-hours" (PRD §28) is therefore likely optimistic once M1, the 15-subset study and Part C are counted. At ≈ 30 GPU-h/week, the subtotal alone is about 4 weeks of quota. Week 4 of the plan (4 extra seed runs ≈ 40 GPU-h) already exceeds one week of quota (see §19).

---

## 14. Pre-registration Requirements

| ID | Requirement | Pri | Src | Verified by |
|---|---|---|---|---|
| PR-01 | A pre-registration file shall be committed and tagged **before the first run that touches the test set**. It shall contain: hypotheses and falsification thresholds (§4.2); degradation families, levels and parameters (DG-03); the failure threshold, its sensitivity levels and the empty-ET rule (FD-02, FD-03); the non-inferiority margin (ST-05); primary conditions (ST-04); seed handling (ST-07); test-subset IDs (DR-11); the detection condition subset (FD-06); the external sets (D-06); and exclusion rules. | M | PRD §19 (7), §27; NEW (contents list) | Git tag date precedes first test-set result |
| PR-02 | Any change after the freeze shall go in a deviation log with date, reason and effect. Results from before and after the change shall both be kept. | M | NEW | Log file |
| PR-03 | Test-set access shall be logged (which script, which model, which condition) to limit repeated looks. | S | PRD §27 | Access log |
| PR-04 | Degradation levels and failure thresholds shall be fixed before test results are seen. | M | PRD §19 (7) | PR-01 timestamp |

---

## 15. Deliverables

Figure and table numbering follows PRD §24–§25. "Placement" is a proposal that depends on the venue's page limit (D-08, DL-03).

| ID | Deliverable | Depends on | Pri | Placement |
|---|---|---|---|---|
| F1 | Pipeline and degradation overview schematic | DG-05 | S | Main |
| F2 | Example degradations per sequence and level, one fixed case | DG-08 | M | Main or supplement |
| F3 | Per-sequence × degradation ΔDice heatmap (WT/TC/ET), M0 and M3 | DG-01, EV-01 | M | Main |
| F4 | Per-case Dice distributions, clean vs worst conditions, M0 vs M3 | EV-08 | S | Main or supplement |
| F5 | Risk–coverage curves per detector: in-distribution, degraded, external | FD-04 | M | Main |
| F6 | Uncertainty vs Dice scatter with failure threshold | FD-01 | S | Supplement |
| F7 | Qualitative panels at predefined percentiles (best, median, worst), clean and swapped case | DL-04 | S | Supplement |
| F8 | Reliability diagram, M0 vs M3 | FD-10 | S | Supplement |
| T1 | Dataset summary (n, source, split, preprocessing, overlap checks) | DR-* | M | Main |
| T2 | Training configurations, GPU-hours, checkpoint SHA | CP-01, RP-05 | M | Main or supplement |
| T3 | Clean-test results: Dice, HD95, volume error; mean ± SD over seeds, 95% CI | MR-09, EV-* | M | Main |
| T4 | Missing-sequence results incl. 15 subsets (M0, M3) | DG-10 | S | Supplement |
| T5 | Degradation summary: worst-condition ΔDice per sequence, Holm-adjusted | ST-03, ST-04 | M | Main |
| T6 | Ablation M0 / M1 / M2 / M3 | MR-03 to MR-05 | M | Main |
| T7 | Failure detection: AUROC, AURC, selective Dice at 80% / 90%, with positive counts | FD-04, FD-07 | M | Main |
| T8 | External-set results | DR-05 | M | Main |
| T9 | Compute: parameters, s/case, peak memory, TTA / ensemble cost | EV-11 | S | Supplement |

| ID | Other deliverable | Pri | Verified by |
|---|---|---|---|
| DL-02 | Code and data release: evaluation script, degradation module, training scripts, configs, split CSVs, per-case CSVs, lock file | M | RP-01 to RP-12 at G5 |
| DL-03 | Main-vs-supplement split decided against the venue page limit (D-08) | S | Decision recorded |
| DL-04 | Qualitative examples chosen by a rule (predefined percentiles) fixed before viewing results | M | Rule in PR-01 |
| DL-05 | Pre-registration file and deviation log | M | PR-01, PR-02 |
| DL-06 | Mentor package: this RRD, the PRD, and answers to D-01 to D-10 | M | Decision log |

---

## 16. Traceability Matrix

| Question / hypothesis | Experiment | Data | Arms | Primary metrics | Statistics | Deliverables | Requirements |
|---|---|---|---|---|---|---|---|
| RQ1 / H1 | Part A: per-sequence degradation grid (inference only) | Test subset (100); clean and absent on 250 | M0 (M1, M3, B1 for context) | ΔDice WT/TC/ET; HD95 (BraTS convention) | ST-02, ST-03, ST-04 | F2, F3, F4, T5 | DR-02, DR-11, DG-01 to DG-08, EV-01, EV-02 |
| RQ2 / H2 | Part B: intervention comparison | Clean test, grid, external | M0, M1, M2, M3; ≥ 3 seeds for M0 and M3 | Clean Dice (non-inferiority); worst-decile ΔDice; % cases < 0.5 | ST-05, ST-06, ST-07 | F3, F4, T3, T5, T6, T8 | MR-01 to MR-12, EV-08 |
| RQ3 / H3 | Part C: failure detection | Test-clean, degraded subset, external | M0, M3; 3-seed ensembles | AUROC, AURC, selective Dice | ST-08 | F5, F6, T7 | FD-01 to FD-10, DR-05 |
| RQ4 / H4 (fallback) | Protocol-sensitivity grid | Existing checkpoints (labelled) + retrained models | M0, B1, B2 | Dice and HD95 under each protocol variant; rank changes | ST-09 | Protocol table | EV-01 to EV-07, DR-04 |

---

## 17. Claims Policy

| ID | Claim | Rule (evidence required) | Status today | Requirements |
|---|---|---|---|---|
| CL-01 | "State-of-the-art" | Better than current top results on the same official test set, or a same-split nnU-Net comparison with significance | **Not supported** | MR-06, ST-02 |
| CL-02 | "Clinically validated" / "doctor-level" | Reader study or prospective protocol. **Never claim** | **Not supported** | — |
| CL-03 | "Generalizes to other hospitals" | Multi-site external test with per-site results. Otherwise write "evaluated on one external cohort (n = NR)" | **Not supported** | DR-05, DR-09 |
| CL-04 | "Robust" | Only "robust to X", with measured degradations, CIs and worst-case metrics | **Not supported** until Parts A and B | DG-01, EV-08 |
| CL-05 | "Real-time" | A latency requirement plus measured latency. Use "≈ 6 s per case on a T4 (fp32)" | **Not supported** | EV-11 |
| CL-06 | "Explainable" | Do not use | **Not supported** | — |
| CL-07 | "Accurate" | Always "Dice X (95% CI) on dataset Y, split Z" | Numbers only | EV-06 |
| CL-08 | "Held-out validation" | Correct only for models trained under the new protocol | **Incorrect today** for the epoch-28 checkpoint | DR-02, DR-04, RP-13 |
| CL-09 | "Outperforms nnU-Net / transformers" | Same split, equal or declared budget, paired test, ≥ 3 seeds | **Not supported** | MR-06, MR-09, ST-02 |
| CL-10 | "Robust training helps" | Non-inferiority on clean data **and** worst-decile improvement | Not yet measured | ST-05, EV-08 |
| CL-11 | "Detects failures" | AUROC and AURC with CIs, including external data, with positive counts | Not yet measured | FD-04, FD-07 |

---

## 18. Gates and Decision Rules

| Gate | When | Pass criteria | If not passed |
|---|---|---|---|
| **G0** Protocol frozen | End Week 1 | DR-02, DR-03, DR-11 committed; EV-01 and EV-05 pass; PR-01 tagged; BraTS-Africa requested (DR-05); existing checkpoints re-scored and labelled (DR-04); README renamed (RP-13) | Do not start training arms |
| **G1** Baseline and module ready | End Week 2 | M0 retrained and scored with EV-01; any gap to the README numbers explained (selection contamination vs training difference); DG-03 to DG-08 complete; CP-01 logging works; compute table re-estimated (CP-02) | Fix before training M1 and M3 |
| **G2** External data and robust arms | End Week 3 | BraTS-Africa access confirmed and count verified; M1 and M3 trained; clean non-inferiority pre-check on the **validation** split | Activate DR-10 (RHUH-GBM, 40 patients) and label H3's external clause as weak evidence. If no external set is obtainable, drop external claims and reframe as in-distribution, or switch to Direction 2 (D-01; PRD §27 rates this HIGH) |
| **G3** Parts A and B done | End Week 5 | Grid complete for M0, M1, M3, B1; statistics per §11; H1 and H2 outcomes recorded | If H1 shows no per-sequence differences **and** H2 shows no gain, switch to Direction 2 using existing runs (PRD §23) |
| **G4** Part C done | End Week 6 | Detection results with positive counts (FD-07); external clean evaluation done | If positives are too few, report detection as descriptive; withhold AUROC claims on clean data |
| **G5** Package complete | End Week 8 | DL-02 to DL-06 done; RP-01 to RP-13 met; every number traceable (RP-12); claims audit against §17 | Delay submission; do not weaken §17 |

---

## 19. Milestones

Timeline follows PRD §23. The right-hand column adds requirement IDs and one compute note.

| Week | Work (PRD §23) | Requirements | Gate | Compute note (ASSUMPTION basis, §13.1) |
|---|---|---|---|---|
| 1 | Evaluation script and tests; export training code; commit split CSVs; re-score existing checkpoints; pre-register; request BraTS-Africa | EV-01 to EV-06, RP-01, RP-04, RP-13, DR-02 to DR-05, DR-11, PR-01, MR-13 | G0 | No GPU needed |
| 2 | Degradation module and visual QC; start M0 and B1 | DG-01 to DG-08, MR-02, MR-06, CP-01 | G1 | 2 runs ≈ 20 GPU-h |
| 3 | Train M1 and M3 (M2 if compute allows); obtain external data | MR-03, MR-05, DR-05 | G2 | 2–3 runs ≈ 20–30 GPU-h |
| 4 | Seeds 1 and 2 for M0 and M3; implement TTA, ensemble and uncertainty signals | MR-09, FD-01 | — | 4 runs ≈ 40 GPU-h, **above one week of the assumed quota**; expect spill into Week 5 |
| 5 | Grid for M0, M1, M3, B1; statistics | DG-02, ST-01 to ST-07 | G3 | ≈ 29 GPU-h for the three U-Nets; B1 TO MEASURE |
| 6 | Failure detection; external clean evaluation | FD-02 to FD-08 | G4 | TO MEASURE |
| 7 | Ablation table, heatmaps, risk–coverage curves, qualitative panels | DL-04, F1 to F8 | — | — |
| 8 | Draft paper; reproducibility package | DL-02 to DL-06, RP-* | G5 | — |

Direction 2 can be done largely from Week 1 and Week 5 outputs; Direction 3 is the Week 2 baseline work written up (PRD §23).

---

## 20. Risks

Ranks for items with a PRD source follow PRD §27; ranks for NEW items are mine.

| ID | Rank | Risk | Mitigation | Requirements |
|---|---|---|---|---|
| R-01 | **CRITICAL** | Selection-set metrics reported as test performance | New locked protocol; retrain M0; label epoch-28 | DR-02, DR-04, MR-02, CL-08 |
| R-02 | **CRITICAL** | Rejected as incremental over [28] and [34] | State the differences explicitly (per-sequence, swaps, intervention, detection, external) | PP-02 |
| R-03 | HIGH | No external data, or too few cases | Request BraTS-Africa in Week 1; RHUH-GBM backup; G2 | DR-05, DR-10, G2 |
| R-04 | HIGH | nnU-Net baseline under-trained, looks like a strawman | Declare or match GPU-hours | MR-06, CP-04 |
| R-05 | HIGH (NEW) | Compute underestimated (§13.1): plan exceeds the assumed quota | Measure epoch time; re-estimate at G1; use the 100-case subset; cut M2, B2, B3 first | CP-01, CP-02, DR-11 |
| R-06 | HIGH | Metric implementation errors (HD95) | Single tested script | EV-01 to EV-07 |
| R-07 | HIGH | External-set overlap with BraTS 2021 (UCSF, UPenn) | Case-level de-duplication | DR-06 |
| R-08 | MEDIUM (NEW) | Too few failure cases for AUROC, especially on clean data | Positive counts; degraded conditions; descriptive reporting | FD-06, FD-07 |
| R-09 | MEDIUM | Synthetic degradations unrealistic | Parameters grounded in [34]; real external data; state the limitation | DG-03, ST-10 |
| R-10 | MEDIUM | Test-set overfitting through repeated looks at the grid | Pre-registration; access log | PR-01, PR-03 |
| R-11 | MEDIUM | Seed variance swamps effects | ≥ 3 seeds; non-inferiority framing | MR-09, ST-05, ST-06 |
| R-12 | MEDIUM | Missing statistics or ablation | §11 and FD-09 are mandatory | ST-*, FD-09 |
| R-13 | MEDIUM (NEW) | AMP inference changes numerics relative to the fp32 production path | Identical treatment across models; parity check | CP-03 |
| R-14 | LOW | Cherry-picked figures | Predefined percentiles | DL-04 |
| R-15 | LOW | Environment drift on Kaggle | Lock versions; record the image | RP-06 |

---

## 21. Assumptions, Dependencies and Open Questions

| ID | Item | Status | Src |
|---|---|---|---|
| A-01 | About 20 min/epoch on a T4 with AMP (≈ 10 GPU-h per 30-epoch run) | ASSUMPTION; the notebook does not log epoch time | PRD §12.2 |
| A-02 | About 30 GPU-h/week available on Kaggle | ASSUMPTION | PRD §12.2 |
| A-03 | One nnU-Net fold at reduced epochs is feasible on a T4; a full 1000-epoch run takes days | ASSUMPTION | PRD §13 |
| A-04 | BraTS-Africa labelled case count (60 in [43]) | Verify on the challenge platform | PRD §12.1 |
| A-05 | FeTS institution partitions map to BraTS 2021 IDs | Unverified | PRD §12.1 |
| A-06 | Whether [10] includes BraTS among its datasets | Not verified in PRD | PRD §6.1 |
| A-07 | Author lists for [18], [42], [50], [52], [54] | Unverified in PRD | PRD §30 |
| A-08 | [28], [34], [44] are arXiv preprints and not peer-reviewed | Cite as preprints | PRD §30 |
| A-09 | 6.4 s/case holds for M1–M3 (same architecture). B1, TTA and ensemble inference times are unmeasured | ASSUMPTION for M1–M3; TO MEASURE otherwise | PRD §2.4; NEW |
| A-10 | Access to BraTS-Africa is granted on a timescale that fits Week 3 | Unknown; the PRD calls it the long-lead item | PRD §29 |

---

## 22. Ethics and Data Governance

| ID | Requirement | Pri | Src |
|---|---|---|---|
| EG-01 | The project shall be described as a research prototype. No claim of clinical use, diagnostic performance, or clinical validation shall appear (CL-02). | M | PRD §26 |
| EG-02 | Terms of use and data-use agreements for BraTS 2021, BraTS-Africa and any further external set shall be read and recorded before data are used or results published (DR-08). | M | NEW |
| EG-03 | External imaging data shall not be redistributed. Released artifacts shall contain code, configurations, and metrics keyed by case ID only where the terms allow. | M | NEW |
| EG-04 | Wording about failures (RQ3) shall not imply that a detector is safe for clinical triage; the paper shall say it was tested retrospectively on public research data. | S | PRD §20, §26 |

---

## 23. Paper Positioning Requirements

| ID | Requirement | Pri | Src |
|---|---|---|---|
| PP-01 | The paper shall be framed as an empirical reliability study with a tested intervention and a failure-detection evaluation, not as a new-architecture paper. | M | PRD §20 |
| PP-02 | The paper shall state, in the introduction and related work, how it differs from [28] (absent FLAIR only) and [34] (whole-image corruptions, no per-sequence analysis, swaps, intervention or external shift): per-sequence, wrong and missing sequences, intervention, detection, external data. | M | PRD §6.2, §27 |
| PP-03 | Preprints [28], [34], [44] shall be cited as preprints. [36] shall not be cited as evidence. | M | PRD §30 |
| PP-04 | The limitations section shall list: synthetic degradations; small external set; single architecture family; training budget below nnU-Net defaults; no prospective or clinical evaluation. | M | PRD §20 |
| PP-05 | The architecture, the preprocessing and the web application shall not be presented as contributions. | M | PRD §22 |
| PP-06 | Target venue type: IEEE conferences with medical-imaging or biomedical tracks (ISBI, EMBC, BIBM, regional IEEE). Venue and page limit are open (D-08). | S | PRD §20 |

**Conditional contributions** (each holds only if its experiment succeeds; PRD §22):

- **C1:** a per-sequence degradation benchmark for BraTS-format glioma segmentation (55 conditions), released with fixed seeds.
- **C2:** a controlled comparison of robustness interventions with seed variance and a pre-registered clean-data non-inferiority margin.
- **C3:** a failure-detection evaluation for ET/TC failures, in-distribution and on an external population.
- **C4:** a reproducible evaluation protocol: locked test split, one BraTS-convention metric implementation, committed per-case results.

**Candidate titles** (PRD §21):

1. *Silent Failures from Degraded MRI Sequences in 3D U-Net Brain Tumor Segmentation: Sensitivity, Robust Training, and Case-Level Detection*
2. *Beyond Missing Modalities: Per-Sequence Degradation Robustness and Failure Detection for Glioma Segmentation*
3. *How Much Does Evaluation Protocol Change BraTS Results? A Controlled Study of Selection, Metric, and Empty-Mask Conventions* (Direction 2 fallback)

---

## 24. Definition of Done

The research is ready to be written up when all of the following hold:

- [ ] G0 to G4 passed, with any deviation logged (PR-02).
- [ ] Every "M" requirement in §6–§14 and §22–§23 is met, or its exception is recorded with the mentor's agreement.
- [ ] Every table and figure marked M in §15 is generated from the committed script and per-case CSVs.
- [ ] H1 to H3 each have a recorded outcome (supported, falsified, or inconclusive), including negative results.
- [ ] The claims audit against §17 is signed off.
- [ ] Decisions D-01 to D-10 are answered and recorded.

---

## 25. References

The full reference list, with titles, venues, DOIs and links, is `PRD_Research.md` §30. This RRD keeps the same numbering. The table lists only references that carry a requirement, with the verification status recorded there. **Status was not re-checked for this document.**

| [n] | Work (short form) | Used for | Status (PRD §30) |
|---|---|---|---|
| [3] | Baid et al., BraTS 2021 benchmark, arXiv | Dataset definition | V-web |
| [6] | Isensee et al., nnU-Net, *Nature Methods* 2021 | Baseline B1; training-budget reference | V-known |
| [7] | Isensee et al., nnU-Net for brain tumor segmentation, BrainLes 2020 | Region-based baseline B2 | V-web |
| [8] | Luu & Park, extended nnU-Net, BrainLes 2021 | Gain magnitudes; artifact failure case | V-web |
| [10] | Isensee et al., nnU-Net Revisited, MICCAI 2024 | Rigorous baselines; no architecture claim | V-web |
| [14] | Hatamizadeh et al., Swin UNETR, BrainLes 2021 | Modern baseline B3; fold-variance evidence | V-web |
| [21]–[26] | HeMIS, RFNet, mmFormer, M3AE, ShaSpec, BraSyn | Absent-modality landscape (saturated) | V-web |
| [27] | Ruffle et al., incomplete imaging data, *Brain Communications* 2023 | Absent-sequence reference (DG-10) | V-web |
| [28] | Öchsner et al., targeted dropout, arXiv 2026 | Closest intervention; M1 design | V-web (preprint) |
| [29] | Ruffle et al., enhancement without contrast, arXiv 2025 | Contrast-absent condition | V-web (preprint) |
| [30] | Mehta et al., QU-BraTS, MELBA 2022 | Uncertainty evaluation | V-web |
| [31] | Jungo et al., uncertainty for tumor segmentation, *Front. Neurosci.* 2020 | Uncertainty methodology | V-web |
| [32] | Mehrtash et al., calibration, *IEEE TMI* 2020 | ECE (FD-10) | V-web |
| [33] | Zenk et al., failure-detection benchmark, *Med. Image Anal.* 2025 | Detectors, AURC (FD-01, FD-04) | V-web |
| [34] | Shet et al., BraTS-GoAT reliability study, arXiv 2026 | Closest prior work; noise and bias-field levels | V-web (preprint) |
| [36] | Silent failures in rare tumor segmentation, Springer LNCS 2026 | **Not used** | UNVERIFIED |
| [37][38] | Metrics Reloaded; metric pitfalls, *Nature Methods* 2024 | Metric choices (EV) | V-web |
| [39] | Kofler et al., segmentation metrics, MELBA 2023 | Volume error rationale | V-web |
| [40][41] | Pati et al. 2022; Zenk et al. (FeTS) 2025, *Nature Communications* | Generalization gap; worst-case reporting | V-web |
| [42][43] | BraTS-Africa dataset paper; Amod et al. | External set (DR-05) | V-web |
| [44] | Kirscher et al., BraTS-GoAT 2026, arXiv | Generalization gap | V-web (preprint) |
| [45][46] | UCSF-PDGM; UPenn-GBM | Overlap hazard (DR-06) | V-web |
| [48] | RHUH-GBM dataset | Backup external set (DR-10) | V-web |
| [51] | Ferreira et al., BraTS 2023 winner, arXiv 2024 | HD95 374 convention; lesion-wise metrics | V-web (preprint) |
| [55] | BraTS-Africa dataset paper, *Radiology: AI* 2025 (added 2026-10-17) | External cohort size, 1.5 T field strength, licence (DR-05) | V-web (PMC full text) |

---

*Sources used for this document:* `PRD_Research.md` (uploaded) only. No repository file, notebook, checkpoint or literature page was opened while preparing this RRD. All requirement IDs, priorities and the items marked NEW are this document's own and need confirmation in the mentor discussion.
