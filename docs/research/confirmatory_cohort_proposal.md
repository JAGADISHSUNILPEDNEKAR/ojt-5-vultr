# Confirmatory cohort — APPROVED (S13, 2026-10-17); case lists drawn ID-only 2026-10-17

**Status (updated 2026-10-17).** The reviewer, Jagadish Sunil Pednekar, **APPROVED** this design on 2026-10-17 (decision S13), with the exposure rule and the 7 exclusions. The same decision fixed the seeds (D1). These are reproducibility choices, declared before any list existed, and are never redrawn to obtain a preferred case composition:
- `holdout_seed` = **20261017**;
- `validation_split_seed` = **20261018**;
- `grid_subset_seed` = **20261019**.

Approved keys: `confirmatory_test_cohort`, `exposure_rule`, `exposure_excluded_cases`, `holdout_eligibility`, `holdout_algorithm`, `locked_test_set`, `legacy_250_role`, `validation_split`, `grid_subset`, `legacy_split_algorithm`, and the three seeds.

Still open:
- the secondary external cohort stays conditional (`external_cohort`, PROPOSED; `external_case_count`, UNRESOLVED);
- split CSVs in git (`split_csv_commit`, UNRESOLVED);
- `locked_test_list` holds the hold-out's hash since the 2026-10-17 draw (250, e0954279…), and was **APPROVED** that day (B1a, Jagadish Sunil Pednekar); before that it held the interim legacy-250 hash.

Nothing is frozen.

**Qualification, unchanged by the approval.** The historical exposure records are incomplete. "Outcome-unseen" means that no segmentation prediction or score for a case appears in the *available* records. It is not proof that a case was never viewed (§2.4).

The approval did not change the evidence. No mask or image was read for this document, before or after the approval, and nothing was downloaded or trained. On 2026-10-17 the lists were drawn from ID lists alone (§3): hold-out 250 (e0954279…), validation 151 (b632d799…), training 850 (6304a443…). Hashes are in `docs/research/case_lists.json`; the IDs are kept outside git. The evidence comes from:
- case-ID lists (hashes only);
- file names and NIfTI headers;
- the saved text outputs of the legacy notebook;
- the repository, its git history, the app database's table contents (no BraTS IDs found) and the project notes;
- the public dataset pages cited.

## 1. Design (approved 2026-10-17, S13)

| Role | Cohort | Analysis |
|---|---|---|
| **Primary confirmatory** | **Outcome-unseen internal confirmatory hold-out:** 250 cases drawn at random from the 994 eligible legacy-training cases (§3) | H1, H2, H3 (in-distribution), clean performance. **Internal validation, not external validation.** |
| **Secondary confirmatory** | Eligible BraTS-Africa adult gliomas, conditional on separate download authorisation, licence verification, source-ID overlap checks, geometry validation and label-mapping validation (§5) | External clean performance and H3's external clause, **analysed separately and never pooled** with the hold-out |
| **Exploratory only** | The legacy 250 (SHA-256 `c8396c22…`) | Never confirmatory. Reuse (approved, `validation_split`): 151 validation + 99 training cases |

"Outcome-unseen" means that no segmentation prediction or segmentation score for the case appears in the available records. It does **not** mean nobody has seen the case's images; §2 sets out exactly what is known.

## 2. Exposure audit and eligibility rule

### 2.1 Kinds of exposure

| Category | Meaning | Affects confirmatory independence? |
|---|---|---|
| **A. Images used in a different modelling task** | MRI (and that dataset's reference masks) used to train or evaluate another model, here the grade classifier | No. Another task's inputs reveal nothing about our segmentation outcomes. |
| **B1. Reference masks or images displayed or loaded, no prediction** | data-loader checks, exploration and preprocessing figures | No outcome was produced, so there is nothing to bias. Disclosed. |
| **B2. Segmentation predictions or scores generated and seen** | a U-Net mask, a Dice score or a loss on the case | Yes, if it happened during development: an outcome could have shaped decisions. |
| **C1. Used to train the legacy segmentation model** | all 1,001 legacy-training cases | No, for new models: the legacy model is exploratory and is never evaluated on the hold-out. |
| **C2. Used for checkpoint selection** | the legacy 250 only | Yes, which is why they are exploratory. |
| **C3. Used for protocol or pipeline development** | calibration, QC, gating tests | Yes: protocol choices were fitted to them. |

### 2.2 Rule (`exposure_rule`, APPROVED, S13)

Exclude a legacy-training case from the hold-out if:
- **X1:** a segmentation prediction or score for it was generated and seen during segmentation-model or pipeline development;
- **X2:** its data were used to choose or tune a protocol parameter; or
- **X3:** its exposure history cannot be established from the records.

Do **not** exclude for C1 alone, for A, or for B1.

### 2.3 What the records show

| Case(s) | Evidence | Category | Decision |
|---|---|---|---|
| 01324, 01533 | legacy notebook §17 "tiny overfit": a model was trained on them and per-patch Dice printed; the test gated full training | B2 + C3 | **exclude (X1)** |
| 00517 | legacy notebook §13.2: compound loss of the untrained model on a real batch (Dice loss 0.98), a pipeline check | B2 + C3 | **exclude (X1)** |
| 00003, 00005, 00102, 01630 | held locally; U-Net masks generated in the classifier demos; images used for the degradation severity calibration and QC panels | B2 + C3 | **exclude (X1, X2)** |
| 00383, 00468, 01257 | legacy notebook §6 and §8 exploration and preprocessing figures (images and reference masks, made before any model existed); 00383 also loaded in §16 TEST 1 | B1 | eligible, disclosed |
| 00802; 00078, 00178, 00251, 00329, 00455, 00668, 00725, 01033, 01526, 01538 | legacy notebook §11 data-loader demo and §18.6b loader stress test: shapes and labels only | B1 | eligible, disclosed |
| 00000 | appears only as a file-listing and path example (notebook §3; backend test fixtures use the name) | none | eligible |
| ~214 BraTS 2021 IDs of UCSF-PDGM patients | `docs/grade_dataset_comparison.md`: 260 patients (262 studies) overlap BraTS 2021, 214 studies in the legacy training split and 48 in the legacy 250. The grade classifier used their UCSF-PDGM MRI and UCSF reference masks for its regions of interest. The grade model card lists "Measurement B — production U-Net masks" as *pending*: no segmentation prediction was generated, and nothing fed back into segmentation development. | A | eligible, disclosed. The IDs cannot be listed without the UCSF metadata on the external SSD; only the count is reported. |
| all other legacy-training cases | used only for legacy training; training logged aggregates, not per-case outcomes | C1 | eligible |
| legacy 250 | selected the legacy checkpoint; per-case results inspected (README, notebook, figures) | C2 + B2 | exploratory, never confirmatory |

Excluded: **7 cases** (`exposure_excluded_cases`, list SHA-256 `1f029c73…`). Eligible pool: **994**.

### 2.4 Residual risk (disclosed, not resolvable)

The records are not a complete viewing log. The legacy notebook ran across three Kaggle sessions and only the final session's outputs are saved. Images may also have been opened outside the repository. "Outcome-unseen" therefore means *according to the available records*. No category X3 case was identified, but unrecorded exposure cannot be ruled out, and the paper should say so.

### 2.5 Change from v1.4 (audit trail)

v1.4 excluded 7 "viewed" cases: 00003, 00005, 00102, 01630, 00383, 00468, 01257. Your rule (exclude for outcomes or development influence, not for display or another task's use) and this fuller audit change the set:
- 00383, 00468 and 01257 move back to eligible (B1: images and reference masks only).
- 00517, 01324 and 01533 are newly excluded (B2: outcomes seen during development). They were missed in v1.4 because that inventory covered figure files and local downloads, not the notebook's text outputs.
- The pool stays at 994; its hash changes from `59043b4f…` to `d3ee3e82…`.

The stricter alternative (also exclude the 14 B1 cases) is listed in §6.

## 3. Primary hold-out: exact algorithm

| Item | Value |
|---|---|
| Parent list | legacy training cases: n = 1,001, SHA-256 `dcfd2fb384f3d34f7dc17c160f096b65a8de1f58f0afbda5de16c4957b1357fa` |
| Excluded | `exposure_excluded_cases`: 7 cases, SHA-256 `1f029c73f2fff158d4daba588d9a64d84a4fe388e5084a2555d901feca5ab2a5` |
| Eligible pool | n = **994**, SHA-256 `d3ee3e82ed49ae3db7bdf9d87b12f5282b6db77459dc4105b10bc97cb3fa4c03` (computed from IDs; verified by a test) |
| Hold-out | first 250 of `seeded_split(eligible, seed=holdout_seed)`: sort, `numpy.random.RandomState(seed).shuffle`, take the first n |
| Validation | first 151 of `seeded_split(legacy_250, seed=validation_split_seed)` |
| Training | the other 850: 744 eligible non-hold-out + 7 excluded + 99 non-validation legacy-250 cases |
| Implementation | `ml.eval.caselists.confirmatory_partition`. It refuses to return anything if: a seed is unresolved; inputs overlap or contain duplicates; an excluded ID is unknown; the hold-out contains an excluded or legacy-250 case; the outputs overlap or don't cover the pool exactly. Tested on synthetic IDs. |
| Seeds | `holdout_seed` = **20261017**, `validation_split_seed` = **20261018** (APPROVED, D1; declared 2026-10-17 before any list existed). Fixed reproducibility choices, not values selected from results; never redrawn for a preferred composition. *(Until 2026-10-17 this row read: UNRESOLVED; any integer is valid, but it must be supplied before drawing and never re-drawn.)* |
| Records | one manifest per list (count, SHA-256, algorithm, seed, parent hash; no IDs), written to `docs/research/case_lists.json` at the 2026-10-17 draw. The ID lists stay outside git, in `$PAPER_RESULTS_ROOT/case_lists/` (`split_csv_commit`, UNRESOLVED). |

## 4. Integrity and access rules

1. **Order of operations.** Draw (IDs only) → set `locked_test_list` and `ml/eval/runs.py` `LOCKED_TEST_N` / `LOCKED_TEST_SHA256` to the hold-out's (n, hash) and regenerate the register → only then read case data. *(Done 2026-10-17. The guard now protects the hold-out; until then it protected the legacy 250, which are now validation and training cases.)*
2. **The guard.** Every module that reads case data calls `check_case_access` first. A test enforces this for `ml/`. Any overlap with the hold-out is refused until the freeze gate passes.
3. **Hold-out kept out of fitting.** The hold-out is never used for training, checkpoint selection, hyperparameter tuning or detector-threshold fitting. Those use the 850 / 151 only (`require_validation_split` enforces it for thresholds).
4. **Grid subset.** Drawn from the hold-out after freezing, with `grid_subset_seed` = 20261019 (APPROVED, D1); reading its reference masks to stratify is logged test access.
5. **One pass.** The hold-out is evaluated once for all arms, after all training is complete.
6. **Pre-specification.** Hypotheses, test families and decision rules are fixed in the frozen register *before* any hold-out result exists. The freeze gate refuses access until then.

## 5. Secondary external cohort: BraTS-Africa

| Item | Status |
|---|---|
| Source | [TCIA "BraTS-Africa"](https://www.cancerimagingarchive.net/collection/brats-africa/): 146 subjects; BraTS 2023 processed images and segmentations **CC BY 4.0** (1.6 GB, IBM Aspera); unprocessed images under the NIH Controlled Data Access Policy. [Dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12319694/) [55]: 95 adult gliomas + 51 other CNS tumours, **all 1.5 T**, SRI24 at 1 mm, skull-stripped. |
| Eligible | adult gliomas with all four sequences and reference labels, excluding the 6 locally seen SSA cases (00002, 00009, 00018, 00028, 00040, 00074; classifier demos) |
| Before use | (1) download authorised; (2) licence recorded per file group (CC BY 4.0 for the processed package; TCIA usage and citation policy); (3) source-ID overlap check against BraTS 2021 and the local 6; (4) geometry: local copies are **RAS**, while the pipeline expects LPS without reorientation, so reorient explicitly and verify on headers; (5) labels: ET = 3 → map with `to_raw_brats(…, 'brats2023')`; (6) inclusion and exclusion rules and the case-list hash fixed before the first evaluation |
| Size | at most 95 gliomas minus exclusions (`external_case_count`, **UNRESOLVED**); wide CIs; analysed separately |

## 6. Alternatives (short list)

| Option | Trade-off |
|---|---|
| **Approved (S13), was the recommendation:** exclude X1–X3 only (7 cases) | Principled and outcome-based; keeps the site mix; relies on records |
| Stricter: also exclude the 14 B1 cases | Removes even displayed-only cases; costs little power (980 eligible); harder to justify on outcome grounds |
| Stricter still: also exclude the UCSF-overlap cases (category A) | Needs the SSD metadata; removes most UCSF cases, skewing the hold-out's site mix |
| Legacy 250 as confirmatory | Not defensible (C2 + B2) |

## 7. Software is not independence

`check_case_access`, the freeze gate and the partition checks stop accidental and mislabelled access after a list is designated, and they log every decision. They **do not establish scientific independence**, which depends on the exposure history in §2. They also do not stop someone who edits the code.
