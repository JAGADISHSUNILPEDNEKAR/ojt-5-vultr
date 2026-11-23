# Study Protocol v1 — PROPOSAL FOR REVIEW (not preregistered)

> **Status: PROPOSAL.** This document is not a pre-registration. Nothing is frozen and no `prereg-frozen` git tag exists. Jagadish Sunil Pednekar has approved, each as an owner act with its own date: S1, S2, S4, S5, S6, S8, S9, S12, S13, the seeds (D1), S8a and B1a (2026-10-17); the REG decisions (2026-10-30); SH-1 (2026-11-08); the M3 training decisions (2026-11-12) and the S7 severity levels (2026-11-21); and the evaluation values (G1-EVAL-A, 2026-11-22). 100 of the 102 register parameters are **APPROVED**. The two bootstrap keys, `bootstrap_resamples` and `bootstrap_method_and_seed`, stay **PROPOSED** (a candidate awaiting approval) until T-1 (G1-EVAL-B). No parameter is **UNRESOLVED**. Do not cite this file as a pre-registration until every decision is approved, the protocol is frozen and a human has created the tag.

| | |
|---|---|
| Paper | *Silent Failures from Degraded MRI Sequences in 3D U-Net Brain Tumor Segmentation: Sensitivity, Robust Training, and Case-Level Detection* |
| Version | v1.20 proposal, 2026-11-22 (v1.1–v1.5 proposals; v1.6 records the reviewer's approvals of 2026-10-17; v1.7 is a consistency cleanup and v1.8 adds a decision proposal, neither with new approvals; v1.9 records the explicit approval of S8a and its implementation; v1.10 records that S8's reporting condition was satisfied; v1.11 records the ID-only draw of the confirmatory lists and the switch of the locked list; v1.12 records the approval of the hold-out lock (B1a) and the first pipeline modules; v1.13 adds pipeline steps 1–3 and the bootstrap p-value proposal, without status changes; changes listed below) |
| Machine-readable twin | `ml/eval/protocol.py`: every parameter, with value, status and source. `tests/test_prereg_sync.py` fails if §15 of this file and that module disagree. |
| Basis | `draft.md`, `RRD.md` (cited in other documents as `RRD_Research.md`), `implementation.md`, `medical_research.md` (cited as `PRD_Research.md`), `research_papers/README.md`, and the code under `ml/` |
| What freezing will mean | (1) each decision in §5 and §15 is marked approved by a named reviewer, with a date; (2) `ml/eval/protocol.py` statuses are changed to `approved`, then `frozen`; (3) a human creates the git tag; (4) the test-access log starts. Until then, no locked-test evaluation may run; `ml.eval.runs.check_case_access` refuses it (§11). |

### Changes in v1.20 (documentation reconciliation, 2026-11-22; no status or value change)

- **What it does:** text that predates the later approvals is brought into line with the register, which is unchanged (its SHA-256 is the same before and after). Patch 19 had this purpose on C6; it is redone on the current text (DD-25).
- **Status statements updated:**
  - the status line;
  - §4.3;
  - §5 C, D, F, G and I;
  - §5 L;
  - §6.1 and §6.3, and the main-risk row;
  - §3's external-cohort row;
  - §14 rows 8 and 17;
  - §16's introduction and closing sentence.
- **Text that contradicted approved values, corrected to them:**
  - §5 F states RV-B's definition;
  - §5 I's disagreement takes the maximum over ET and TC, its volume signal the population SD, and its pass count follows `evaluation_budget_rule`;
  - §9.5 states the brain-mask fallback and the ensemble's maximum;
  - §12.2 and §12.3 state `failed_case_policy` and `systemic_failure_stop_rule`;
  - §13 replaces test-set softmax retention with Q5's in-session summaries.
- **Scope and the locked list:**
  - §7.4 states EVAL-1 Q2's scope (clean and the 23 primary conditions on all 250; exploratory levels on the grid subset) and DG-10;
  - §11 names the locked list's current path and hash (`case_lists/confirmatory_holdout.csv`, `e0954279…`) and the gate's current message.
- **Historical change entries are left as they were.**

### Changes in v1.19 (the evaluation values, G1-EVAL-A; seed handling, SH-1; S9 clarification, S9-C1; 2026-11-22)

- **Approved by Jagadish Sunil Pednekar on 2026-11-22, under G1-EVAL-A,** in 10 decision groups: B2, B3-A, E-p, B6-A, B1-FT, D3b-CL, S3, S11, DG-10 and D3a, 29 keys in all.
- **Values changed:**
  - `not_reported` (Q6);
  - `tta_disagreement`, now the maximum over ET and TC;
  - `tta_volume_signal`, now with the population SD;
  - `entropy_signal`, with the brain-mask fallback;
  - `worst_decile_definition`, now your RV-B text;
  - `split_csv_commit` and `external_case_count`, no longer UNRESOLVED (Q8c).
- **New key:** `evaluation_budget_rule` (Q4).
- **Seed handling (SH-1), entered under G1-EVAL-A:** approved on 2026-11-08 by Jagadish Sunil Pednekar as its own owner act (`records/owner_acts.md`, OA-50; EVAL-1 Q9-a). `seed_handling` takes SH-1's value, which replaces the proposed "average per-case Dice across seeds before paired tests; report seed SD separately".
  - **What it changes:**
    - A seed is valid for an arm only if that arm has a COMPLETED, non-invalidated confirmatory checkpoint for it (REG-5a, REG-5b). A completed retry with the same seed and configuration restores it; the failed attempt is never analysed.
    - A contrast between arms with different sets of valid seeds (M3 − M1, or any contrast after a seed is invalidated) uses only the valid seeds both arms share.
    - A contrast within one arm (H1; M0 degraded − clean) uses all of that arm's valid seeds.
    - If two arms have no valid shared seeds, the affected confirmatory contrast is not estimable: no unmatched seed is substituted, no seed is selected using observed performance, there is no adaptive fallback, and no unmatched-seed sensitivity comparison is reported in its place.
    - A labelled all-seed sensitivity version never substitutes for or obscures the confirmatory result.
    - While M0 and M3 each have seeds 0, 1 and 2, H2 is unaffected.
  - RRD ST-07 is amended in place, its original text kept. ST-07 asked for this rule before any run; it was approved after the first confirmatory run (M0 seed 0, completed 2026-11-05). It is not a training dependency.
- **S9-C1, a clarification of S9** (its own owner act, EVAL-1 Q9-b, recorded 2026-11-22, after SH-1):
  - In S9, "seed-averaged" means averaged over the valid seeds both arms share, as SH-1 defines. If M0 and M3 share no valid seed, S9's comparison is not estimable, and no unmatched-seed comparison is reported in its place.
  - S9's value, status, decision, approver and date are unchanged, and so are its estimator, its −1.0 margin, its bootstrap stream (`stats.bootstrap_ci`) and its implementation (`stats.non_inferiority`).
  - Only the Note of `non_inferiority_estimator` (§15), the §5 E sentence and the §16 S9 row gain the clarification.
  - It has no effect while M0 and M3 each have seeds 0, 1 and 2.
- **Not covered:**
  - `bootstrap_resamples` and `bootstrap_method_and_seed` (G1-EVAL-B, after T-1).
- The §16 rows S3, S9, S11, B1, B2, B3, B6, D3a, D3b and DG-10 are updated, a row SH-1 is added, §5 E and §10.6 state the clarification and the rule, and the register (§15) is regenerated.

### Changes in v1.18 (training-time degradation and the severity levels, G1-M3, 2026-11-21)

- **Entered under G1-M3, exactly as recorded** (`records/owner_acts.md`): B4 (OA-51: `degradation_order`, `degradation_seed`, `absent_definition`); REG-8 (OA-52: `bias_field_swing_definition` = ±s, with patch 04's code and §7.2 text); S7-M (OA-53: the seven mechanics); S10a (OA-54: `degradation_aug_probability`, value unchanged; its note no longer says "not approved"); REG-9 (OA-55: `m3_swap_contrast_absent_aug_probability` = 3/32); REG-10 (OA-56: the new key `degradation_combination_rule` = exclusive, option C1); M3-SAMPLER (OA-57: the new key `degradation_training_seed_rule` = sample_stream). Each with your name and its decision's date, 2026-11-12.
- **S7's levels, by OA-59 P3's rule (S7-LEVELS, 2026-11-21):** noise, blur and bias keep their documented levels; `ghosting_intensity` = (0.133, 0.262, 0.5) from CAL-1, replacing the 4-case (0.12, 0.23, 0.45). §7.3 records CAL-1, CAL-1B, the second reviewer's PASS and the PB-147 disclosure.
- **Code entered with it:** patch 04 (the ±s bias field), patch 16 (the M2/M3 training-time sampler), patch 17 (`ml.train.run` builds M2 and M3 from the register) and patch 20 (a comment).
- 96 parameters: 70 APPROVED, 24 PROPOSED, 2 UNRESOLVED, 0 FROZEN. **No register entry remains open for the training of M2 or M3**; that authorises no run, which still needs its own training act.
- The S7, S10 and B4 rows in §16 and the §7.2 statuses are updated; the register (§15) is regenerated.

### Changes in v1.17 (access control, REG-4, 2026-10-30)

- **Approved on 2026-10-30 by Jagadish Sunil Pednekar** as its own owner act (`records/owner_acts.md`, REG-4), entered under G1-TRAIN version 2, exactly as recorded: `test_access_control`, value and note unchanged.
- **Its precondition:** tests/test_access_guard.py and tests/test_confirmatory_partition.py passed on the commit after the REG-1 entry: 57 tests, 54 passed, 0 failed, 3 skipped (the external-data tests).
- 94 parameters: 51 APPROVED, 40 PROPOSED, 3 UNRESOLVED, 0 FROZEN.
- **The B1 row in §16** marks it APPROVED; `freeze_tag` stays PROPOSED. The register (§15) is regenerated.
- **No register entry remains open for the confirmatory training of M0 and M1.**

### Changes in v1.16 (epoch budget, REG-1, 2026-10-30)

- **Approved on 2026-10-30 by Jagadish Sunil Pednekar** as its own owner act (`records/owner_acts.md`, REG-1): `epoch_budget` = 30 epochs, identical for every arm and seed. Its precondition was checked against the timing pilot (TP-1 version 18: 1,234.0 s per epoch) and the GPU allowance set under R0-B2 (N2 = 330 Kaggle quota-hours, including the evaluation on one GPU).
- 94 parameters: 50 APPROVED, 41 PROPOSED, 3 UNRESOLVED, 0 FROZEN. The D2 row in §16 is marked APPROVED. The register (§15) is regenerated.
- Still open for confirmatory training of M0 and M1: `test_access_control` (REG-4, after TEST-1 on the final training commit).

### Changes in v1.15 (training register approvals, G1-TRAIN version 2, 2026-10-30)

- **Approved on 2026-10-30 by Jagadish Sunil Pednekar,** each decision as its own owner act (`records/owner_acts.md`), entered under G1-TRAIN version 2, exactly as recorded: REG-2 `training_seeds`, REG-3 `worker_seeding`, REG-5a `run_invalidation_criteria`, REG-5b `retry_policy`, REG-5c `compute_logging`, REG-5d `artifact_retention`, and REG-6, the new key `training_recipe` (recipe.as_dict() canonical-JSON SHA-256 `d5afd0b2b16944fe744ef477099cce6ebc1edd1484779f49eba4c4a67fae5a6b`).
- 94 parameters: 49 APPROVED, 41 PROPOSED, 4 UNRESOLVED, 0 FROZEN. Approvals are marked in their existing §16 rows (B5, B6, D3b); `training_recipe` has its own row. The register (§15) is regenerated.
- Still open for confirmatory training of M0 and M1: `epoch_budget` (REG-1, after the timing pilot) and `test_access_control` (REG-4, after TEST-1 on the final training commit).

### Changes in v1.14 (register structure: an approver and a date per decision, AR-01-A, 2026-10-30; no status change)

- **No protocol status or value changed.** 93 parameters: 42 APPROVED, 47 PROPOSED, 4 UNRESOLVED, 0 FROZEN. The generated register table is byte-identical (SHA-256 `84cb501876d488d56fc0e948f93fa0bcfd94f2cb6eb8ef3d183ac3351843febb`).
- **Register structure (AR-01-A, G-42).** `ml/eval/protocol.py`'s single `APPROVER` and `APPROVAL_DATE` constants are replaced by `APPROVAL_RECORDS`: one approver and one date per decision ID. Every existing decision keeps Jagadish Sunil Pednekar and 2026-10-17. A decision without exactly one record is refused.
- `tests/test_protocol_and_results.py` checks each approval against its decision's record.

### Changes in v1.13 (pipeline steps 1–3; bootstrap p-value proposal, 2026-10-17; no status change)

- **No protocol status or value changed.** 93 parameters: 42 APPROVED, 47 PROPOSED, 4 UNRESOLVED, 0 FROZEN.
- **Pipeline steps 1–3 implemented, with synthetic tests only.** No training on real data, no inference on real data, no timing pilot, no calibration.
  - `ml/train/data.py`: guarded case access, preprocessing, patches, augmentation, cache and dataset;
  - `ml/train/trainer.py`: the training loop, with timing, checkpoints, deterministic resume and run history;
  - `ml/eval/inference.py`: inference;
  - `ml/eval/evaluate.py`: the evaluation path, with validated, provenance-carrying tables.
- **Development and confirmatory modes are separated.**
  - Training, validation and development sources cannot take an approval reference, so the hold-out stays closed to them after a freeze.
  - Confirmatory training and evaluation are refused while any dependency is open or the protocol is not frozen.
  - Development results carry a new evidence class, `development`.
- **Blocked:** M2 and M3 (S10, S7, B4), detectors (S3, S11), confirmatory runs (D2, B5, and the rest of §16).
- **Proposal, not approved:** `bootstrap_pvalue_proposal.md` proposes the missing bootstrap p-value method for H3 and H2's per-region claims. It is not in the register and not implemented.

### Changes in v1.12 (hold-out lock approved; first pipeline modules, 2026-10-17)

- **B1a APPROVED,** by explicit decision of Jagadish Sunil Pednekar on 2026-10-17: `locked_test_list` = (250, `e095427960545d10537fa8ce329fc54f2615f6a9c32a9b44e2453f972268c42b`), the confirmatory hold-out drawn in v1.11.
  - It is recorded as `APPROVED_DECISIONS["B1a"]`. The key moved from the B1 row to its own §16.4 row, so B1's other keys (`test_access_control`, `freeze_tag`) stay PROPOSED. **This is the only status change.**
  - Counts: 93 parameters; 42 APPROVED, 47 PROPOSED, 4 UNRESOLVED, 0 FROZEN.
  - The approval does not freeze the protocol and approves nothing else.
- **Register note for `locked_test_list`.** Until v1.11 it ended: "Still PROPOSED (B1): approval needs an explicit decision. Must equal ml.eval.runs.LOCKED_TEST_N / LOCKED_TEST_SHA256 and the freeze manifest". It now records the B1a approval. The value is unchanged.
- **Hygiene.**
  - `tests/test_access_guard.py`'s malformed-request fixtures used, by coincidence, an ID that the v1.11 draw put in the hold-out. They now use the out-of-pool sentinel `BraTS2021_99999`, with the same refusal behaviour.
  - `ml/augment/calibration.py`'s usage now points at `case_lists/training.csv` and `case_lists/confirmatory_holdout.csv`. No calibration was run.
- **Pipeline (first slice).** `ml/train/` holds:
  - the 3D U-Net ported verbatim from the training notebook, with parity tests against the independent backend transcription and the legacy checkpoint;
  - the legacy recipe, pinned to the Kaggle export's `config.json`;
  - the loss and optimiser schedule;
  - seeding, environment lock, a checkpoint manifest and resume history;
  - S4 sequence dropout;
  - a run configuration that refuses confirmatory use while any decision it depends on is not approved.
- **Tier-1 statistics.** `ml/eval/hypotheses.py` holds them, with a patient-clustered bootstrap. The plan, the blockers and the methodological decisions still open are in `docs/research/pipeline_build_plan.md`. No training, inference, timing or calibration was run.

### Changes in v1.11 (confirmatory lists drawn ID-only and the locked list switched, 2026-10-17; no status change)

- **Authorised by the reviewer** (Jagadish Sunil Pednekar, 2026-10-17): the ID-only partition step only. No case data was read; no training, calibration or freeze.
- **Drawn** by `ml.eval.caselists.write_confirmatory_lists`, which calls the approved `confirmatory_partition`. Inputs:
  - the Kaggle export's two ID lists, each checked first against its recorded SHA-256: legacy training `dcfd2fb3…` (1,001) and legacy 250 `c8396c22…`;
  - the 7 `exposure_excluded_cases` (`1f029c73…`);
  - the approved seeds: `holdout_seed` 20261017, `validation_split_seed` 20261018.
- **Result:** eligible pool 994 (`d3ee3e82…`, as recorded); hold-out 250 (`e0954279…`); validation 151 (`b632d799…`); training 850 (`6304a443…`). The three lists are pairwise disjoint and cover the 1,251-case pool exactly. The exclusions are all in training; the hold-out holds no excluded and no legacy-250 case; validation lies within the legacy 250.
- **Where things are:**
  - the ID lists are outside git, in `$PAPER_RESULTS_ROOT/case_lists/` (`split_csv_commit` is UNRESOLVED);
  - the hash-only manifest is `docs/research/case_lists.json`. It records the inputs, outputs, seeds, generator command and git HEAD, and contains no IDs.
- **Locked list switched in the same step, before any case data was read.**
  - `ml/eval/runs.py` `LOCKED_TEST_SHA256` changed from `c8396c22…` (the legacy 250) to `e0954279…`. `LOCKED_TEST_N` stays 250.
  - The guard's default list path is now `$PAPER_RESULTS_ROOT/case_lists/confirmatory_holdout.csv`; `$PAPER_LOCKED_TEST_LIST` still overrides it.
  - The register's `locked_test_list` changed to (250, `e0954279…`) and stays **PROPOSED** (B1). Approving it needs an explicit decision.
- **Not drawn:** the grid subset (`grid_subset_seed` 20261019). Its strata need hold-out reference masks, and §4.2 places it after freezing.
- **Counts unchanged:** 41 APPROVED, 48 PROPOSED, 4 UNRESOLVED, 0 FROZEN.
- **Qualification kept:** "outcome-unseen" means according to the available records, which are incomplete. It is not proof that no hold-out case was ever viewed.

### Changes in v1.10 (S8 reporting condition satisfied, 2026-10-17; no status change)

- **Amendment to the S8 note, not to its status or definition.** When S8 was approved (2026-10-17), the reviewer attached a condition: "do not report until verified against the pinned code". The v1.6 plan (§5 J, "Before approval") said how to verify: "check it against the official code (labels mapped) on multi-lesion synthetic volumes … Until it agrees, lesion-wise numbers stay unreported."
- **The condition is satisfied.** The v1.9 independent comparison (§5 J.2) did exactly that: 952 synthetic cases, 2,856 region rows, 0 disagreements within 10⁻⁹ against the unmodified official code at `a8c4f77`, run in a separate process and environment, with S8a's distance. The v1.7 check is *not* the evidence here, because it substituted the official distance into our scorer.
- **Historical condition, preserved.** Until v1.9 the register note for `lesion_wise_definition` read: "approved at definition level only: not reportable until the implementation agrees with the pinned official code; not one-to-one (one-to-one matching would break comparability with BraTS)". It now records that the condition was satisfied on 2026-10-17, on synthetic volumes only.
- **What did not change.**
  - **Validation scope:** none on real MRI cases. No real mask, image or prediction was read.
  - **Other decisions:** S12, S8a and every other status and value are as they were. Counts: 41 APPROVED, 48 PROPOSED, 4 UNRESOLVED, 0 FROZEN.
  - **Reporting guard:** still refuses lesion-wise columns unless S8 is approved, and lesion-wise HD95 unless S8a is also approved. Its docstring now states that approval is the only remaining gate.
- **Consistency.** Register, guard, §5 J.2, §16 and `confirmatory_pipeline_checklist.md` item 11 now say the same thing. `tests/test_lesionwise_results.py::test_reporting_condition_and_guard_agree` checks the register note against the guard.

### Changes in v1.9 (S8a approved and implemented, 2026-10-17)

- **S8a APPROVED,** explicitly, by Jagadish Sunil Pednekar on 2026-10-17: lesion-wise HD95 uses the official BraTS 2023 area-weighted surface distance; whole-region HD95 keeps S12 unchanged, including its empty-mask rules. Recorded as `APPROVED_DECISIONS["S8a"]`. **This is the only status change.** 93 parameters: 41 APPROVED, 48 PROPOSED, 4 UNRESOLVED; nothing frozen. S10 (M3's swap / contrast-absent probability UNRESOLVED) and S11 (0 voxels, provisional) are unchanged.
- **Register note for `lesion_wise_hd95_distance`** updated on approval. The proposal-time note read: "PROPOSED, not approved (decision S8a). Only this distance reproduces the official lesion-wise values (0 disagreements on synthetic volumes); with the S12 distance, per-lesion gaps at 1 mm isotropic were median 0.25 mm, max 2.0 mm, larger on anisotropic grids. Cost: two HD95 conventions, labelled per column and never compared. ml.eval.lesionwise keeps the S12 distance until approved". The value is unchanged.
- **Implementation** (§5 J.2):
  - the vendored DeepMind `surface-distance` `f850c16` (Apache-2.0);
  - `lesionwise.hd95_brats2023_area_weighted`; the `distance_fn` substitution hook was removed;
  - the module's output keys renamed to the per-case column names;
  - the optional `results.LESION_COLUMNS`, validated all-or-none;
  - `lesionwise.merge_case_rows`;
  - the reporting guard in `results.seed_average`.
- **Integration plan.** The v1.8 plan, items (a)–(e) in `confirmatory_pipeline_checklist.md` item 11, was: rename keys; optional columns; validation; evaluation-script call after the access guard; a summary that names the convention and refuses HD95 without S8a. All of it is implemented except the evaluation-script call, because no evaluation script exists yet. No case-data reader was added; the access-guard test still covers every module under `ml/`.
- **Independent verification:** 952 synthetic cases and 2,856 region rows, 0 disagreements with the unmodified official code, run in a separate process and environment (§5 J.2).
- **Documents:** dated amendments to RRD EV-02, `draft.md` §IV-C and `implementation.md` Week 1 Day 1 step 4; `confirmatory_pipeline_checklist.md` items 8 and 11. Proposal texts in §5 J.1 and §16 are kept, with status notes.

### Changes in v1.8 (decision proposal S8a, 2026-10-17; no new approvals)

- **New decision proposal S8a, PROPOSED and not approved:** per-lesion HD95 would use the official BraTS 2023 area-weighted distance (`lesion_wise_hd95_distance`), while whole-region HD95 keeps the approved S12 convention. §5 A states the scope, and §5 J sets out the comparison, the observed differences and the rationale. 93 parameters: 40 APPROVED, 49 PROPOSED, 4 UNRESOLVED; nothing frozen.
- **No other status changed.** S10 stays PROPOSED, with M3's swap / contrast-absent probability UNRESOLVED. S11 stays provisional at 0 voxels. S8 stays approved at definition level and not reportable.
- **Integration plan.** The plan for lesion-wise columns in the per-case results and the evaluation script is in `confirmatory_pipeline_checklist.md` item 11. It is not implemented.

### Changes in v1.7 (consistency cleanup, 2026-10-17; no new approvals)

- **No status was raised and no approved value changed.** One parameter was added as UNRESOLVED (below). 92 parameters: 40 APPROVED, 48 PROPOSED, 4 UNRESOLVED; nothing frozen.
- **S10 split into its two probabilities.**
  - `degradation_aug_probability` (PROPOSED, provisional) now names the four graded families it covers. Its probability, 0.5, is unchanged. The v1.6 wording was "per training sample, with probability 0.5 apply exactly one degradation (family, level and sequence each uniform)".
  - M3's swap / contrast-absent probability is a new key, `m3_swap_contrast_absent_aug_probability`: **UNRESOLVED**, no value.
  - The v1.6 §16 S10 row stated "M3 also swap or contrast-absent with probability 0.1", while the register called that probability unspecified. 0.1 was never adopted, and the row no longer gives it as a value (§14 #17).
  - The "about 18% of M3 samples fully clean" figure assumed 0.1; it is restated as about 20.5% × (1 − q).
- **S6 reconciled with RRD MR-12.** MR-12 now carries a dated amendment: final-epoch checkpoints for every arm and seed, no early stopping. Its original wording and the legacy patience-10 recipe are kept as history (§6.3, §6.4, §14 #16).
- **S8 audited and implemented** (§5 J). `ml/eval/lesionwise.py` implements the definition; `tests/test_lesionwise.py` checks it by hand; `tests/official/check_lesionwise_brats2023.py` compares it with the pinned official code on synthetic volumes. Dice and lesion counts agree. HD95 agrees only when the official per-lesion distance is substituted, so the per-lesion distance is open for the reviewer. S8 stays approved at definition level, and its "not reportable until it agrees" condition is not lifted here.
- **Stale S13 and seed status lines updated:** §4, §14 #14, `confirmatory_cohort_proposal.md`, `confirmatory_pipeline_checklist.md`, RRD DR-02 and DR-03, `implementation.md` §2, and the S13 notes in `draft.md` §IV-A and §V-A. No case list was drawn.

### Changes in v1.6 (recorded approvals, 2026-10-17)

- **Approvals recorded** from the reviewer's explicit decision (Jagadish Sunil Pednekar, 2026-10-17): S13, S1, S2, S4, S5, S6, S8 (definition level), S9, S12 and the seeds D1 (`holdout_seed` 20261017, `validation_split_seed` 20261018, `grid_subset_seed` 20261019). They are recorded in `protocol.APPROVED_DECISIONS` and in the register's new approval column. 40 parameters APPROVED, 48 PROPOSED, 3 UNRESOLVED; nothing frozen.
- **Kept as proposals:** S10 (p_aug 0.5, one degradation per sample) and S11 (0-voxel entropy band) move from UNRESOLVED to PROPOSED as *provisional* values, not approved. S3, S7, D3b and B1–B6 are unchanged and PROPOSED. D2 and D3a remain UNRESOLVED. `locked_test_list` stays PROPOSED (interim legacy-250 hash) and moves from the S13 row to B1.
- **Amendments:** H1's wording (§1; `draft.md` §V-B; RRD §4.2) per S2; checkpoint selection per S6 (`draft.md` §III-A); entropy band per S11 (`draft.md` §III-E; provisional). No case list was drawn.

### Changes in v1.5 (exposure audit and decision table, 2026-10-17)

- **Exposure audit** (`confirmatory_cohort_proposal.md` §2). Sources: the legacy notebook's text outputs, local files, the repository and git history, the app database, the grade-project records and project notes. It separates images used by another task, displayed reference masks, generated segmentation outcomes, and training, selection or protocol use.
- **New rule `exposure_rule`** (exclude X1 outcomes seen during development, X2 protocol tuning, X3 unknown history; not legacy training use, other-task use, or display). The register key `viewed_cases_excluded` is renamed `exposure_excluded_cases`.
  - The excluded set changes to 00003, 00005, 00102, 01630, 00517, 01324 and 01533.
  - The pool is still 994, with hash `d3ee3e82…` instead of `59043b4f…`.
  - The UCSF-PDGM overlap (about 214 training-split studies) stays eligible, with disclosure.
- **Terminology.** "Unviewed" or "never viewed" becomes "outcome-unseen internal confirmatory hold-out" everywhere, with its evidence basis and residual risk stated.
- **§10.1a.** Cohorts are analysed separately, never pooled.
- **§16.** Rebuilt as a decision table grouped by readiness: ready for approval, needs evidence, blocked, mechanical. It maps every one of the 91 parameters, which a test checks. S2, S10 and S11 carry recommendations; S10 and S11 stay UNRESOLVED because their evidence is indirect.

### Changes in v1.4 (cohort algorithm and approval table, 2026-10-17)

- **§4 and `confirmatory_cohort_proposal.md`.**
  - Three roles: a primary internal hold-out (250 of the 994 eligible cases; internal, not external); a secondary external BraTS-Africa cohort (conditional); and the legacy 250, permanently exploratory.
  - The exact algorithm (`caselists.confirmatory_partition`), the parent hashes (pool `59043b4f…`), the seed fields (`holdout_seed`, new and UNRESOLVED) and the order of operations are documented.
  - The UCSF-overlap eligibility question is recorded under S13.
- **Integrity in code.**
  - The partition refuses overlap, viewed or legacy-250 cases in the hold-out, and unresolved seeds; it is tested on synthetic IDs.
  - A static test requires every case-data reader under `ml/` to call `check_case_access`, and `ml/augment/calibration.py` now does.
- **§16.** Replaced by one approval table (S1–S13, D1–D4 and an implementation bundle). 90 parameters, 9 UNRESOLVED.
- **Other documents.** RRD DR-02, DR-03, DR-05 and ST-05, `draft.md`, `implementation.md` and `medical_research.md` no longer describe the legacy 250 as an untouched locked test set, and BraTS-Africa is described as 1.5 T, citing its dataset paper [55]. Each change carries a dated note.

### Changes in v1.3 (cohort validity and freeze gate, 2026-10-17)

- **§4.4 and `confirmatory_cohort_proposal.md` (new).** The legacy 250 are stated to be **not independently confirmatory**. The proposal is a fresh internal hold-out (worded "unviewed" in v1.3; corrected to "outcome-unseen" in v1.5) plus BraTS-Africa externally. The decision is the new UNRESOLVED key `confirmatory_test_cohort`.
- **§11.** Locked-test access now requires the *designated*, annotated freeze tag (`freeze_tag`), a freeze manifest at that tag, a frozen register with no unresolved parameter, matching register and locked-list hashes, and the same register in this document at the tag. Any existing tag is no longer enough.
- **§3 and §14.** BraTS-Africa facts from its dataset paper and TCIA page: 146 subjects, all at 1.5 T, CC BY 4.0 for the processed images; local copies are RAS-oriented.
- **§6.4 (new).** The checkpoint-selection comparison. The decision stays PROPOSED.
- **Register.** It gains `locked_test_list`, `confirmatory_test_cohort` and `freeze_tag`: 85 parameters, 8 UNRESOLVED.

### Changes in v1.2 (access-guard fix, 2026-10-17)

- **§11.** The name-based guard (`assert_test_access_allowed`, `log_test_access`) was replaced by `check_case_access`. It decides on normalised case IDs against the hash-verified locked list, derives frozen status from `protocol.py` instead of trusting the caller, requires an existing approval tag, fails closed, and logs counts and hashes only. §16 M1 is now implemented and awaits approval. No scientific decision changed.

### Changes in v1.1 (protocol review, 2026-10-17)

Nothing below is approved; every change keeps its PROPOSED or UNRESOLVED label.

1. **B.** The proposed continuous risk changed from 1 − mean(ET, TC) to **1 − min(ET, TC)**. Mean is kept as the alternative. `detection_summary` now defaults to the protocol value.
2. **K and §1.** Test families are restated in tiers, so the Holm families match the tests that actually decide H1–H3. H1 now decides on Holm-adjusted p-values rather than unadjusted CIs, and H3 corrects for its two detector contrasts.
3. **I.** The GPU-hour estimate was removed, because no TTA timing has been measured. The determinism and channel handling of the intensity passes are now explicit.
4. **J.** Rechecked against the pinned official code: verbatim behaviours quoted, the label mapping (ET = 3 in the official code) added, unthresholded false positives noted, and the many-to-one vs one-to-one difference spelled out.
5. **§2 item 8.** New disclosure that legacy per-case results on the 250 test cases have already been inspected.
6. **§6.3.** Checkpoint selection is flagged as a change to the legacy recipe.
7. **§7.2 bias row.** The status now matches the register: PROPOSED, with the interpretation of [34] listed as unverified.
8. **§11.** The test-access guard's limits are documented: it matches the cohort name and is opt-in.
9. **§16.** Rebuilt as a decision-ready checklist, mapped one-to-one to the 7 UNRESOLVED register keys.

---

## 1. Research questions and hypotheses

| ID | Question / hypothesis | Decision rule | Status |
|---|---|---|---|
| RQ1 / H1 | When one sequence is present but degraded or mislabelled, how much do WT/TC/ET Dice fall, and does it depend on the sequence? **H1 (amended 2026-10-17, S2):** T1ce degradations harm ET/TC disproportionately; FLAIR and T2 degradations harm WT. *(Originally "T1ce degradations and swaps …"; swaps are now analysed separately.)* | Per patient, *d* = mean over T1ce primary conditions of (clean − degraded Dice) minus the same mean over T1, T2 and FLAIR. For ET and TC, H1 is supported if HL(*d*) > 0 and the two-sided Wilcoxon p, Holm-adjusted over the 3 region tests, is < 0.05, for both regions. WT analogue: FLAIR and T2 versus T1 and T1ce. Unadjusted 95% bootstrap CIs are reported. "Partially supported" if only some of the three hold. Primary conditions here are absent plus level 3 of each graded family (5 per sequence). Swaps and contrast-absent are reported beside them, not inside *d*. The two swaps and contrast-absent are analysed separately as tier-2 per-condition tests, because a swap changes two sequences at once. | **APPROVED** (Jagadish Sunil Pednekar, 2026-10-17; S2, S5) |
| RQ2 / H2 | Does robust training reduce the loss without costing more than 1.0 Dice point on clean data? **H2:** M3 reduces worst-decile Dice loss under degradation, with clean Dice within 1.0 point of M0. | Supported only if (a) non-inferiority (§10.5) holds for WT, TC and ET, and (b) per region, the mean over the 23 primary conditions of worst-decile(M3) − worst-decile(M0) has a 95% patient-bootstrap CI above 0. Partially supported if (a) holds and (b) holds for some regions. Not supported otherwise. M3 vs M1 is reported with the same statistics. | **APPROVED** (Jagadish Sunil Pednekar, 2026-10-17; S5) |
| RQ3 / H3 | Can a ground-truth-free signal flag the remaining failures? **H3:** ensemble or TTA disagreement detects failures better than softmax entropy, and the ordering holds on BraTS-Africa. | On the locked test set, pooled over the detection subset (§9.6) with a patient-clustered bootstrap: supported if ensemble or TTA disagreement has a lower AURC than entropy, with the paired-bootstrap test Holm-adjusted over these 2 contrasts and the 95% CI of the difference excluding 0. AUROC at t = 0.5 is reported beside it when eligible (§9.4). "Holds externally" only if the BraTS-Africa CI also excludes 0; otherwise the external result is reported as consistent, inconsistent or inconclusive, with its CI. | **APPROVED** (Jagadish Sunil Pednekar, 2026-10-17; S5) |
| RQ4 / H4 (fallback) | Do protocol choices move results by amounts comparable to architecture gains? | Only if the study falls back to Direction 2 (RRD G3). | PROPOSED (fallback only) |

The decision rules are new: RRD §4.2 leaves the thresholds to this document. They must be approved before any test-set result exists.

---

## 2. The legacy run: what it is and what it cannot support

These limitations stay attached to every legacy number in every table, figure and draft.

1. The epoch-28 checkpoint (`models/best_model.pth`, SHA-256 `bba425f88b6312df2a003fc9b620f4efa016cd923b273ae7fcb2fba32b4f9fbf`) was selected by proxy soft Dice on the **same 250 cases** it was later scored on. Its metrics are **exploratory and selection-contaminated** (RRD DR-04).
2. It is **not M0**. M0 is the same recipe retrained under this protocol.
3. Re-computing its metrics with the new metric code does **not** make the 250-case results an untouched test. Re-scoring is protocol-sensitivity analysis (H4) only, and it counts as test access (§11).
4. Its training augmentation added Gaussian noise (σ 0.05 in z-score units, p = 0.15 per sample, all four channels together, background included; notebook §10.3–10.4). That is comparable to benchmark noise level 1, so the noise family is **partially seen**, not unseen, for every arm built on this recipe (§6.2).
5. GPU-hours are **unknown**: the training history has no wall-clock column.
6. The resume history is **incomplete**. The run was resumed across Kaggle sessions (`run_id` ≠ run-directory name), the number of resumes is not recorded, and the scheduler state was rebuilt rather than restored.
7. Data-loader workers were reseeded with `GLOBAL_SEED + worker_id` and no epoch term, so per-worker random streams repeated every epoch (RRD MR-13).
8. **Prior looks at the test cases (disclosure).** The 250 cases that will be the locked test set have already been seen through the legacy model's per-case results. These looks predate this protocol: the README numbers, and the exploratory notebook `notebook/paper_metrics_and_figures.ipynb` (per-case Dice and HD95 distributions, failure counts, the HD95 convention comparison). Two such figures appear in this document as illustration (§5 A, §9.4). No parameter here was chosen or tuned to them; the rules they illustrate come from RRD and [51]. The looks did not involve any model trained under this protocol, but they mean the 250 cases are "untouched" only in the narrow sense of RRD DR-02: no new model is trained, selected or tuned on them. The paper should say so.

---

## 3. Data

| Item | Value | Status |
|---|---|---|
| Development pool | BraTS 2021 Task 1 training release, **1,251** cases, 240×240×155 at 1.0 mm, orientation LPS (Kaggle dataset fingerprint, SHA-256 `38dfd50e…5c30`) | PROPOSED |
| Absent labels in the pool | NCR 43, ED 1, ET 33 cases | measured (fingerprint) |
| Label convention | raw BraTS 2021 {0, 1, 2, 4}; WT = {1, 2, 4}, TC = {1, 4}, ET = {4}. Internal network IDs and BraTS 2023+ masks (ET = 3, including BraTS-Africa) must be mapped explicitly; any other label is rejected (§8.1) | PROPOSED |
| External cohort | BraTS-Africa: 146 subjects (95 adult gliomas + 51 other CNS tumours), all 1.5 T, SRI24 at 1 mm, skull-stripped (dataset paper, Radiology: AI 2025). On TCIA, the BraTS 2023 processed images and segmentations are CC BY 4.0 (1.6 GB, Aspera); the unprocessed images are under NIH controlled access. **Not downloaded.** The labelled glioma count and ET label integer still need verifying. The 6 local SSA cases (1 with a mask) are RAS-oriented, not LPS, and were already viewed. See `confirmatory_cohort_proposal.md`. | count rule **APPROVED** (`external_case_count`, G1-EVAL-A); access still needs its own data-use act |
| Overlap hazards | UCSF-PDGM not used as external data; UPenn-GBM (403 of the 1,251 BraTS 2021 cases, per [28]) only after de-duplication (RRD DR-06) | PROPOSED |

---

## 4. Case splits, frozen case lists and retention (decision L)

> **Read §4.4 first.** The legacy 250 are **exploratory and selection-contaminated for this study**, and they are not a locked confirmatory test set. The confirmatory cohorts and their exact algorithm are in §4.2, §4.4 and `confirmatory_cohort_proposal.md`. The cohort decision (`confirmatory_test_cohort`) was APPROVED on 2026-10-17 (S13, Jagadish Sunil Pednekar). The hold-out, validation and training lists were drawn ID-only on 2026-10-17 (§4.2); the grid subset is not drawn.

### 4.1 Lists that already exist (legacy split, seed 42)

The split is regenerable from the public case IDs. `ml.eval.caselists.legacy_split` (sorted IDs → `numpy.random.RandomState(42).shuffle` → first round(0.8 × 1,251) = 1,001 are train) reproduces the Kaggle export's 1,001 / 250 lists exactly. This was verified on 2026-10-17 (`tests/test_caselists_and_runs.py::test_legacy_split_is_regenerable_from_public_ids`, run with `PAPER_RESULTS_ROOT` set).

| List | n | SHA-256 of canonical serialisation | Role |
|---|---|---|---|
| Development pool | 1,251 | `b3bb03ae2117bb6978e8dd89eb33227d3879d23d2f1be49fabf39ad9d6f26f95` | all cases |
| Train (legacy) | 1,001 | `dcfd2fb384f3d34f7dc17c160f096b65a8de1f58f0afbda5de16c4957b1357fa` | parent of the proposed internal hold-out (§4.2) and of most training cases |
| Hold-out-eligible pool | 994 | `d3ee3e82ed49ae3db7bdf9d87b12f5282b6db77459dc4105b10bc97cb3fa4c03` | legacy train minus the 7 cases excluded by the exposure rule (`exposure_excluded_cases`); computed from IDs; the hold-out was drawn from it on 2026-10-17 (§4.2). Supersedes v1.4's `59043b4f…` (§4.4) |
| Legacy 250 | 250 | `c8396c22bce4f2fe50bb1d5f02275b7f62bba7ef01e6f411a9f3f760dee8d65e` | selection set of the legacy checkpoint; **exploratory and selection-contaminated, never confirmatory**; reused as validation (151) and training (99) since the 2026-10-17 draw. The access guard protected them until then; it now protects the hold-out (§4.2) |

Canonical serialisation: unique IDs, sorted, one per line, UTF-8, trailing newline (`ml.eval.caselists.canonical_bytes`). The hash proves which list was used without redistributing it.

### 4.2 Confirmatory lists (drawn ID-only on 2026-10-17, except the grid subset)

The hold-out, validation and training lists were produced together on 2026-10-17 by `ml.eval.caselists.write_confirmatory_lists`, which calls `confirmatory_partition`. That function refuses to return anything that breaks an integrity rule (§4.4). The ID lists are outside git (`$PAPER_RESULTS_ROOT/case_lists/`); counts, hashes and provenance are in `docs/research/case_lists.json`. *(Until v1.10 this section was titled "Lists still to draw", and nothing in it had been drawn.)*

| List | Algorithm | Parent (SHA-256) | Seed | Status |
|---|---|---|---|---|
| Outcome-unseen internal confirmatory hold-out, 250 (primary) | first 250 of `seeded_split(eligible_994, seed)` | eligible pool `d3ee3e82…` | `holdout_seed` = 20261017 | algorithm and seed **APPROVED** (S13, D1); **drawn** 2026-10-17: 250, `e095427960545d10537fa8ce329fc54f2615f6a9c32a9b44e2453f972268c42b`; locked by the access guard |
| Validation, 151 | first 151 of `seeded_split(legacy_250, seed)` | legacy 250 `c8396c22…` | `validation_split_seed` = 20261018 | algorithm and seed **APPROVED** (S13, D1); **drawn** 2026-10-17: 151, `b632d799a51fee8e51a2ec071a96167a75a132fcac6cb9a97ed89325e6c0b9a2` |
| Training, 850 | everything else: 744 eligible + 7 exposure-excluded + 99 legacy-250 cases | pool `b3bb03ae…` | — | **APPROVED** (S13); **drawn** 2026-10-17: 850, `6304a44314591954ad82396e49560eb9d467fb54b95c0b8bbd1410536297d0d4` |
| Grid subset, 100 of the hold-out (RRD DR-11) | strata = ET present × WT-volume tertile within the hold-out; proportional allocation by largest remainder; random within stratum (`stratified_subset`) | the hold-out | `grid_subset_seed` = 20261019 | algorithm and seed **APPROVED** (S13, D1); drawn after freezing |

Drawing the grid subset reads the hold-out reference masks (ET presence, WT volume). It is not outcome data, but it is test access and must be logged (§11).

### 4.3 Retention and licensing

| Question | Proposal | Status |
|---|---|---|
| What is committed now | Algorithms, seeds, counts and SHA-256 hashes (as above). No case IDs, no per-case results, no images. | **APPROVED** (`case_list_retention`, G1-EVAL-A) |
| Split CSVs in git (RRD RP-04) | Not until a data-use review allows it. RP-04 (commit split CSVs) and DR-08 (record licence terms first) conflict; the hashes plus a regenerable algorithm satisfy RP-04's purpose meanwhile, a recorded deviation from RP-04 and EV-06. | **APPROVED**: not committed (`split_csv_commit`, G1-EVAL-A) |
| Review needed | Read and record (RRD DR-08, EG-02): the BraTS 2021 data-use terms (the challenge's Synapse / RSNA-ASNR-MICCAI terms), BraTS-Africa's data-use agreement, and whether listing case IDs counts as redistribution. The person who accepted the terms should do this; the result goes in a licence table in the repository. | UNRESOLVED |
| Per-case CSVs | Kept outside git with hashes in run manifests; released only if the terms allow, keyed by case ID. | **APPROVED** (`artifact_retention`, REG-5d) |

### 4.4 Confirmatory cohort — APPROVED (Jagadish Sunil Pednekar, 2026-10-17; S13)

Full proposal: `confirmatory_cohort_proposal.md`. In short:

- **Legacy 250: permanently exploratory and selection-contaminated for this study.** They selected the legacy checkpoint and their per-case results were inspected (§2 item 8). No access log or guard changes that.
- **Primary confirmatory: internal hold-out.** 250 cases drawn at random (IDs only, `holdout_seed`) from the 994 eligible legacy-training cases: an **outcome-unseen internal confirmatory hold-out**, meaning no segmentation prediction or score for them appears in the records (exposure rule in `confirmatory_cohort_proposal.md` §2). This is **internal validation, not external validation**.
- **Secondary confirmatory: external.** Eligible BraTS-Africa adult gliomas, conditional on download authorisation, licence review, a subject-overlap check, and validated geometry and labels (the proposal, §4).
- **Validation 151 and training 850** as in §4.2. Planned sizes are unchanged.
- **Integrity rules, enforced before any split exists:**
  - `confirmatory_partition` checks that the hold-out is disjoint from training and validation;
  - no excluded or legacy-250 case can enter it;
  - inputs are duplicate-free and disjoint;
  - the outputs cover the pool exactly;
  - an unresolved seed is refused.
- **Order of operations.** Draw (IDs only) → set `locked_test_list` and the `ml/eval/runs.py` constants to the hold-out's (n, hash) → regenerate the register → only then read case data. *(The draw, the lock switch and the register were done on 2026-10-17, v1.11. No case data has been read.)*
- **Access.** Every case-data reader calls `check_case_access` (enforced for `ml/` by `test_every_module_that_reads_case_data_calls_the_guard` in `tests/test_confirmatory_partition.py`). Model selection, detector thresholds and pre-checks use the 151 only, so hold-out labels and outcomes stay inaccessible to them.
- **Software is not independence.** The guard, freeze gate and partition checks prevent accidental access. They do not establish scientific independence, which rests on the disclosed history.
- **Exposure rule (`exposure_rule`, part of S13; proposal §2).** Exclude a case if a segmentation prediction or score for it was generated and seen during development (X1), if it was used to choose or tune a protocol parameter (X2), or if its history cannot be established (X3). Do not exclude for legacy training use alone, for another task's use of its images (the UCSF-PDGM grade work: about 214 overlap studies in the training split, with no segmentation predictions per the grade model card), or for display without a prediction.
  - The resulting exclusions are 00003, 00005, 00102, 01630 (X1 and X2), 00517, 01324 and 01533 (X1).
  - v1.4 excluded 00383, 00468 and 01257 instead; those were display-only. 00517, 01324 and 01533 were missed because the earlier inventory did not read the notebook's text outputs.
  - "Outcome-unseen" is relative to the available records. Unrecorded exposure cannot be ruled out, and the paper must disclose this.

---

## 5. Decision register A–L (approval checklist)

Each decision lists the proposal, why, the alternatives, what depends on it, and what evidence or review is needed. Values are mirrored in §15.

### A. HD95 — APPROVED (Jagadish Sunil Pednekar, 2026-10-17; S12)

- **Proposal.** Distances in mm using the voxel spacing. Surface = mask voxels removed by one 6-connected erosion. HD95 = the larger of the two directed 95th-percentile surface-to-surface distances (unweighted, `np.percentile`, linear interpolation). Both masks empty: 0 mm. Exactly one empty: 374 mm. Both non-empty: the actual distance, **never 374**, even if the masks do not overlap.
- **Correction to `implementation.md`.** Week 1, Day 2 expected "two non-overlapping spheres → Dice = 0, HD95 = 374". That contradicts its own Day 1 rule and the official BraTS code, where 374 replaces an infinite distance only when a mask is empty. The line is corrected in place. `tests/test_metrics.py::test_regression_separated_spheres_score_their_distance_not_374` pins the intended behaviour.
- **Implications of 374.** 374 mm is a study convention borrowed from BraTS ([51]; 373.13 in 2020, [7]), not a property of HD95. A handful of empty-mask cases dominate mean HD95. On the legacy 250-case results (exploratory), switching from "leave out" to "374" moved mean ET HD95 from 4.49 to 16.31 mm (8 cases) while the median stayed at 1.00 mm. So every HD95 table reports the median and the count of 374-valued cases beside the mean, and HD95 values are never compared across conventions.
- **Alternatives.** Leave one-sided-empty cases out (the legacy notebook; hides the worst failures). Use the official surface-element-weighted percentile (`surface-distance` library), which is not installed; adopting it means a new dependency.
- **Consequence.** HD95 values may differ slightly from BraTS leaderboard values because of the unweighted percentile. This is stated in the paper.
- **Scope (clarified 2026-10-17, v1.8; S8a approved the same day, v1.9).** This convention is for **whole-region** HD95: one value per case and region, columns `hd95_mm` / `hd95_convention` = `ml.eval_brats_374`. Lesion-wise HD95 is a separate metric that uses the official area-weighted distance (§5 J.1, S8a, **APPROVED**), with its own columns and label. Nothing here changed: S12, its empty-mask rules and `ml/eval/metrics.py` are as approved.
- **Evidence for approval.** The unit tests (identical, disjoint, partial, empty variants, single voxel, anisotropic spacing, brute-force agreement).

### B. Continuous failure risk — APPROVED (Jagadish Sunil Pednekar, 2026-10-17; S1): risk = 1 − min(ET Dice, TC Dice)

- **The failure being scored.** A case fails at t when ET Dice < t or TC Dice < t (t = 0.5 primary; 0.3 and 0.7 sensitivity). Equivalently, **min(ET, TC) < t**.
- **Candidate B (proposed): risk = 1 − min(ET, TC).** For every threshold, a case fails exactly when risk > 1 − t. So the binary label at each t is a cut of this one score, and the score measures *how far into failure* a case is: its severity. AURC on this risk and AUROC on the binary label at any t then evaluate the same target. The test `test_min_case_quality_aligns_risk_with_the_failure_label` checks this.
- **Candidate A (alternative): risk = 1 − mean(ET, TC).** This is not monotone in the failure label, and it can rank a failure below a non-failure. Example: ET 0.95 and TC 0.40 is a failure at t = 0.5 but has risk A = 0.325, while ET = TC = 0.55 is not a failure but has risk A = 0.45. A detector is then rewarded for tracking average quality rather than the defined failure.
- **Neither is a probability.** Both are deterministic losses computed from Dice after the fact, in the risk–coverage sense of [33]. Neither is a calibrated probability of failure, and the paper must not describe them as one.
- **Empty reference ET.** By the Dice rules (§8.2), an ET predicted where none exists scores Dice 0, so risk B = 1 (the maximum), consistent with FD-03. A correct empty ET scores Dice 1, so TC alone decides.
- **What B costs.** It ignores the better-segmented region, so ET (the smaller and harder structure) will drive most risk values. Per-region ET and TC Dice remain reported beside it.
- **How AURC is calculated** (`ml.eval.detection`):
  1. Sort cases by detector score ascending, i.e. most confident first. Confidence = −score.
  2. For coverage k/n, k = 1…n, the selective risk is the mean risk of the k most confident cases.
  3. **Ties in the detector score** form blocks. Each case in a block gets the block's mean risk, which is the expected value under random tie-breaking, so the result does not depend on input order (tested). Ties in risk need no rule.
  4. AURC = (1/n) Σₖ selective risk(k). Lower is better. A random detector scores about the mean risk; an oracle that sorts by true risk sets the floor.
- **Selective Dice** at 80% and 90% coverage is the mean case quality, min(ET, TC), among retained cases. The code's `selective_dice_*` columns hold exactly that. Per-region selective ET and TC Dice should be reported beside it (§16, M5).
- **Alternatives not proposed.** Per-region AURC for ET and TC separately avoids the aggregation choice but creates two primary metrics, so multiplicity. 1 − mean(WT, TC, ET) is [33]'s class average, but WT is not part of the failure definition.
- **Consequence.** This is H3's primary metric. It must be approved before any detector output exists.

### C. Bootstrap — PROPOSED (`bootstrap_resamples`, `bootstrap_method_and_seed`: G1-EVAL-B, after T-1); the p-value convention APPROVED (G1-EVAL-A, E-p)

- Unit = patient. Resampling is with replacement over patient indices, never voxels or slices.
- 10,000 resamples, percentile 95% CI, `numpy.random.default_rng(seed=0)`.
- **Paired comparisons use the same patient indices for both arms.** The per-patient difference vector is resampled, which is equivalent and is tested.
- Multi-array statistics (AURC, AUROC) resample all arrays with one shared index vector.
- When several conditions of one patient are pooled (H2's mean over conditions, H3's pooled detection), the resampling unit is still the patient: one draw selects all of that patient's conditions.
- Undefined values are refused (`ValueError`), never dropped inside a statistic.
- Degenerate AUROC resamples (one class only) are counted and excluded from the interval, and the count is reported.

### D. Wilcoxon signed-rank and Hodges–Lehmann — APPROVED (Jagadish Sunil Pednekar, 2026-11-22; G1-EVAL-A, B3-A)

- Two-sided paired Wilcoxon on per-patient differences (`scipy.stats.wilcoxon`, `method="auto"`). Zero differences are discarded (`zero_method="wilcox"`); n, the zero count and the n actually used are reported. If every difference is zero, p is undefined (NaN with a status), not 1.0.
- Inside a Holm family an undefined p enters as 1 (no evidence of a difference), so the family size never shrinks.
- Hodges–Lehmann is the **paired (one-sample)** estimator: the median of the Walsh averages of per-patient differences. It is not the two-sample shift estimator. Its CI is the percentile bootstrap of the estimator (C).
- Alternative: Tukey's exact Wilcoxon-based CI for the HL estimate. Rejected for now because it handles ties and zeros less transparently.

### E. Non-inferiority — APPROVED (Jagadish Sunil Pednekar, 2026-10-17; S9)

- Difference = **M3 − M0**, per patient, in Dice points (×100), seed-averaged first (§10.6). Margin = **1.0 Dice point** (0.01 on the 0–1 Dice scale), passed as −1.0. *(S9-C1, 2026-11-22: "seed-averaged" means averaged over the valid seeds both arms share, as §10.6 (SH-1) defines; if M0 and M3 share no valid seed, the comparison is not estimable and no unmatched-seed comparison is reported in its place; the estimator, the margin and the bootstrap stream are unchanged.)*
- **Non-inferior only if the lower bound of the two-sided 95% percentile-bootstrap CI of the mean difference is strictly greater than −1.0**, for each region. This equals a one-sided test at α = 0.025.
- A CI that crosses −1.0 is **inconclusive**, not non-inferior. A CI entirely below −1.0 shows **inferiority**. `stats.non_inferiority` returns this three-way conclusion and refuses a positive margin.
- The docs fix the margin but not the estimator. The mean is proposed here; the alternative is the HL estimate with its bootstrap CI.

### F. Worst decile — APPROVED (Jagadish Sunil Pednekar, 2026-11-22; G1-EVAL-A, B3-A, in your RV-B wording)

- Mean Dice of the worst ⌈n/10⌉ patients: 25 of 250, 10 of the 100-case subset. Its CI comes from the patient bootstrap.
- The registered definition (RV-B): the mean Dice of the k = ⌈n/10⌉ worst case-level values, for n ≥ 1; an input with n = 0 is refused and gives no estimate (no zero substitution, no NaN). Undefined values are not allowed, and failed inference is never dropped (§12.2): under `systemic_failure_stop_rule` an error stops the run rather than being scored.

### G. Corruption parameters — APPROVED (G1-M3: 2026-11-12; the S7 levels: 2026-11-21; see §7)

Noise model, blur, bias-field definition, ghosting and the seed policy are **APPROVED** (S7-M, REG-8 and B4, 2026-11-12; the levels S7, 2026-11-21), with definitions, tests and the calibration study in §7. Degradation augmentation during M2/M3 training (S10) has two separate probabilities:
- **graded families** (noise, blur, bias field, ghosting; M2 and M3): **APPROVED** (S10a, 2026-11-12). Per sample, with probability 0.5 apply exactly one, with family, level and sequence uniform (`degradation_aug_probability`);
- **M3's swap / contrast-absent augmentation:** **APPROVED** (REG-9, 2026-11-12): `m3_swap_contrast_absent_aug_probability` = 0.09375. The draws are exclusive (`degradation_combination_rule`, REG-10), and their seeds follow `degradation_training_seed_rule` (M3-SAMPLER).

### H. Sequence dropout — APPROVED (Jagadish Sunil Pednekar, 2026-10-17; S4)

- **Proposal (task brief candidate).** p = 0.2 per modality, drawn independently **per training sample** (one 128³ patch of one case per step), applied after normalisation by setting the channel to 0. If all four are drawn, redraw. Never applied at validation or test; "absent" test conditions are applied deterministically by the benchmark (§7).
- **Fit with the training design.** The loader samples one patch per case per step, so per-sample and per-patch are the same unit. Zero is both the background value and the z-scored mean, which matches what the pipeline produces for an all-zero raw sequence (§7, absent).
- **Consequence.** With p = 0.2 only 0.8⁴ / (1 − 0.2⁴) = **41.0%** of training samples keep all four sequences, and 59% lose at least one. With p = 0.1 the figure is 65.6%. [28] dropped only FLAIR, at r = 0.35 or 0.5, and found no clean-data cost. Our design drops every sequence, so the clean non-inferiority margin (E) is at more risk than in [28].
- **Evidence for approval.** A reviewer's choice between p = 0.2 and a lower p (the draft allows 0.10–0.25). A validation-split pre-check (implementation.md Week 3) can flag an obviously unworkable choice, but it must not be used to tune p after looking at test data.

### I. Test-time augmentation — APPROVED (Jagadish Sunil Pednekar, 2026-11-22; G1-EVAL-A, S3)

- **Passes (8).** {identity, sagittal flip} × {none, gamma 0.8, gamma 1.25, intensity shift +0.1}.
  - Only sagittal (left–right, array axis 0) flips are used, because training never saw anterior–posterior or superior–inferior flips.
  - The gamma values lie inside the training range (0.7–1.5) and use the training implementation: power on a min–max-rescaled channel.
  - The shift is one SD of the training shift distribution (std 0.1).
- **Deterministic.** Every value is fixed and no random draws are made, so the same volume always gives the same 8 inputs.
  - Each intensity transform uses one value for all four channels, applied to the cropped z-scored volume before the sliding window. Gamma uses each channel's own min and max, as training did per patch.
  - Training drew a separate random gamma per channel and per patch. Using one fixed value per volume stays inside the training range but is not identical to it; this mismatch is stated.
- **Inverse.** Flipped passes have their softmax flipped back along axis 0. Intensity transforms need no inverse. Spatial alignment and label meaning are unchanged.
- **Use.** Segmentation metrics come from the **identity pass only**, which is the production pipeline: fp32, same sliding window, CC filter. TTA passes feed the detectors only; their mean softmax is not used as a segmentation.
- **Disagreement.** For each pass: argmax, then the production CC filter, then raw labels, then regions. Score = 1 − mean pairwise Dice over all pass pairs (28 for 8 passes, 6 for 4), per region (both empty = 1; one empty = 0). The detector score is the **maximum** over ET and TC, which matches B's min risk (S1).
- **Volume signal.** Coefficient of variation (population SD / mean) of predicted TC volume across the passes (0 when all are empty); secondary. Raw variance scales with tumour size ([31]).
- **Justification and its limits.** Eight is the top of the draft's 4–8 range. Two spatial × four intensity passes probe both kinds of nuisance, and 28 pairs stabilise the mean. No evidence shows 8 beats 4 for this model; it is a design choice.
- **Cost: TO MEASURE.** Cost is 8 single-pass inferences per case-condition. The only timing on record is one legacy case on a T4 (6.4 s, notebook §19). That is not a basis for budgeting new runs, so no GPU-hour figure is given. The timing pilot (§16, E1) measures single-pass time. The pass count is fixed once, at E2, by `evaluation_budget_rule` (EVAL-1 Q4): 8 passes, or the 4-pass design {identity, flip} × {none, gamma 0.8}, decided on validation timing only and before any hold-out access.

### J. Lesion-wise metrics — APPROVED at definition level (Jagadish Sunil Pednekar, 2026-10-17; S8); per-lesion HD95 distance APPROVED (S8a); implemented and compared independently with the official code (v1.9); reporting condition satisfied on synthetic volumes (v1.10)

- **Proposal.** Use the official BraTS 2023 definition, pinned to `github.com/rachitsaluja/BraTS-2023-Metrics` `metrics.py` at commit `a8c4f77c0d8cb53830a99d51362aeb1686c0a6bc`. It was re-read at that commit on 2026-10-17, and the code is quoted where it matters:
  - lesions: `cc3d.connected_components(..., connectivity=26)` per region;
  - grouping and matching: `generate_binary_structure(3, 2)` (18-connected), `binary_dilation(..., iterations=dil_factor)`, with `dilation_factor = 3` for GLI and SSA. Reference components closer than the dilation are grouped into one lesion;
  - matching: `pred_tmp = pred_tmp*gt_tmp_dilation`, then `np.unique`. Any predicted component touching the dilated lesion matches, so **several predicted components may match one lesion, and one predicted component may match several lesions**;
  - false positives: `fp = np.unique(pred_label_cc[np.isin(pred_label_cc, tp+[0], invert=True)])`. **No size threshold applies to false positives**;
  - reference lesions: kept only if `gt_lesion_vol > lesion_volume_thresh` (strict), with `lesion_volume_thresh = 50` for GLI and SSA, in mm³ (voxel count × spacing product);
  - scores: `lesion_wise_dice = sum(dice_lesionwise) / (n_lesions + len(fp))`; `lesion_wise_hd95 = (sum(hd95_lesionwise) + len(fp)*374) / (n_lesions + len(fp))`; infinite HD95 (a missed lesion) is replaced by 374;
  - both empty (zero denominator): Dice 1, HD95 0;
  - labels: the official code uses BraTS 2023 labels (WT = {1, 2, 3}, TC = {1, 3}, ET = {3}). Our BraTS 2021 masks (ET = 4) must be mapped 4 → 3 before using it as a reference implementation;
  - per-lesion HD95: the `surface-distance` library's area-weighted robust Hausdorff, which differs slightly from our unweighted HD95 (§5 A).
- **Many-to-one versus one-to-one: not equivalent.**

  | Situation | Official (many-to-one) | One-to-one (e.g. Hungarian on IoU > 0) |
  |---|---|---|
  | One lesion predicted as 3 fragments | 1 matched lesion, fragments pooled; 0 false positives | 1 match + 2 false positives; lower lesion-wise Dice |
  | One predicted blob covering 2 lesions | the blob counts for both lesions | 1 match + 1 missed lesion |
  | Two lesions whose 3-step dilations touch (a gap of a few voxels) | grouped into one lesion | two lesions |

  Results differ systematically, and the paper must not present one as the other. Recommendation: the official definition is primary, for comparability with BraTS; one-to-one only as a labelled sensitivity analysis, if requested (§16, S8).
- **Lesion sensitivity and false positives per case** are reported from the same matching.
- **Interaction with our CC filter.** It removes predicted components under 50 voxels per *label* (NCR, ED, ET), not per region. Region-level components smaller than 50 voxels can therefore remain, and the official code counts them as false positives.
- **Before approval** (v1.6 plan). Implement it, then check it against the official code (labels mapped) on multi-lesion synthetic volumes. That needs the `cc3d` and `surface-distance` packages in a separate environment; they are not added to the project requirements. Until it agrees, lesion-wise numbers stay unreported.
- **Implementation and agreement check (v1.7, 2026-10-17; superseded by the independent comparison below, kept as history).**
  - `ml/eval/lesionwise.py` implements the rules above with scipy, using a 26-connected `ndimage.label` in place of `cc3d`. `tests/test_lesionwise.py` checks each rule on hand-computed volumes.
  - `tests/official/check_lesionwise_brats2023.py` runs the unmodified official `get_LesionWiseResults` (BraTS-GLI parameters) next to it. It runs in a separate environment built from the commit's own `requirements.txt` (Python 3.10; cc3d 3.12.1, numpy 1.24.3, pandas 1.3.4, scipy 1.11.1, nibabel 5.1.0), with the commit's vendored `surface_distance` package and every official file pinned by SHA-256. Synthetic label volumes only; no case data.
  - **Result.** Two runs (seeds 0 and 1), each of 18 hand-built cases plus 300 random multi-lesion cases: 1,908 region rows. The hand-built cases cover fragments, one blob over two lesions, grouping by dilation, a near miss, 50 vs 51 mm³, anisotropic spacing, empty masks, diagonal contact, the volume border and nested labels. There were **0 disagreements**:
    - lesion-wise Dice (tolerance 1e-9);
    - matched, missed and false-positive lesion counts (exact);
    - lesion-wise HD95 (tolerance 1e-6), **when the official per-lesion distance is substituted**.
  - **The check can fail.** Four deliberate rule changes each produced disagreements: 2 dilation steps, a `>=` threshold, 6-connected components and a 26-connected dilation.
  - **HD95 does not agree when our own distance is used.** With the approved S12 distance (unweighted, voxel surfaces), lesion-wise HD95 differed from the official value in about two thirds of region rows. The difference was:
    - median: 0.10 and 0.11 mm;
    - 95th percentile: 0.52 and 0.48 mm;
    - maximum: 1.4 and 7.3 mm (seeds 0 and 1).
  - **Why.** The official code uses the area-weighted `surface_distance`. S12 chose the unweighted definition for case-level HD95, and S8 adopted "the official definition" without saying which distance applies inside it.
  - **Open for the reviewer.** Either (a) use the S12 distance inside the lesion-wise metric and disclose the gap, or (b) use the official area-weighted distance for lesion-wise HD95 only, which needs a reimplementation or the vendored code as a dependency. Lesion-wise Dice and the counts do not depend on this choice.
  - **Not verified:** behaviour on real masks (none were read), and any official commit other than `a8c4f77`.
- **Two points from re-reading the code.** Both are consistent with the approved definition but easy to misread:
  - "any-overlap matching" means overlap with the lesion's 3-step *dilation*. A predicted component within 3 voxels that does not touch the lesion still matches: it scores Dice 0 and a finite HD95, and it is not a false positive;
  - a predicted component that matches only lesions of ≤ 50 mm³ is neither scored nor counted as a false positive.
- **The official repository** at `a8c4f77` vendors a trimmed `surface_distance` copy and pins its requirements. The published DeepMind `surface-distance` package rejects the integer masks the official code passes, so it cannot stand in for the vendored copy.

#### J.1 Per-lesion HD95 distance — APPROVED (Jagadish Sunil Pednekar, 2026-10-17; S8a)

Proposed in v1.8 and approved explicitly on 2026-10-17. The proposal text below is kept as written, with dated status notes.

- **Proposal** (`lesion_wise_hd95_distance`). Lesion-wise HD95 would use the official BraTS 2023 distance, and whole-region HD95 would keep the approved S12 convention (§5 A). They are two different metrics, with separate columns and separate convention labels, and they are never compared with each other.

  | | Whole-region HD95 | Lesion-wise HD95 |
  |---|---|---|
  | Decision | S12, **APPROVED** | S8a, **APPROVED** (proposed v1.8) |
  | Unit | one value per case and region | one value per reference lesion, then averaged per case with false positives (§5 J) |
  | Surface points | voxels removed by one 6-connected erosion (voxel centres) | surface elements on the 2×2×2 corner grid (neighbourhood codes other than 0 and 255), at voxel corners |
  | Distance | Euclidean distance transform to the other surface, mm via the spacing | the same, between corner-grid surface points |
  | 95th percentile | unweighted, `np.percentile` with linear interpolation | weighted by surface-element area (a 256-entry normals table scaled by the spacing); the first element whose cumulative area reaches 95%, no interpolation |
  | Empty cases | both empty 0 mm; exactly one empty 374 mm | missed lesion: infinite, scored 374; false-positive component: 374; nothing to score: 0 |
  | Reference | `ml/eval/metrics.py` | `metrics.py` and `surface_distance/` at `a8c4f77`. The latter is identical, apart from whitespace, to DeepMind `surface-distance` commit `f850c16` (2018, Apache-2.0) |

- **Observed difference.** Synthetic volumes only, from the v1.7 agreement runs (seeds 0 and 1), per matched and scored lesion. With the S12 distance in place of the official one, HD95 differed for 1,755 of 1,986 lesions:
  - **1 mm isotropic** (the BraTS geometry; 1,266 lesions): median gap 0.25 mm, 95th percentile 0.57 mm, maximum 2.0 mm. The S12 value was the larger one for most lesions (median signed difference +0.24 mm);
  - **anisotropic synthetic grids:** maximum 7.3 mm (0.5 × 1 × 1.5 mm) and 11.4 mm (1 × 1 × 2 mm), because area weighting then depends strongly on surface orientation;
  - **per case,** after averaging with missed and false-positive lesions (374 under both distances): median 0.10–0.11 mm, maximum 1.4–7.3 mm.
- **Rationale.**
  1. Lesion-wise metrics are in the study for comparability with BraTS 2023 (S8). Only the official distance reproduces the official lesion-wise HD95; the agreement check matched it exactly.
  2. Whole-region HD95 is the study's own boundary metric. It is approved under S12 with its unit tests, and it is already declared to differ slightly from BraTS leaderboard values (§5 A). Changing it would reopen an approved decision.
  3. Missed and false-positive lesions score 374 under either distance, so the choice affects only matched lesions. It does not change what counts as a failure.
- **Costs.**
  - Two HD95 conventions coexist. Every HD95 column carries its convention label, and tables never mix or compare them.
  - The area-weighted distance has to be added to the project. The smallest route is to vendor DeepMind's `compute_surface_distances` and `compute_robust_hausdorff`, with the normals table, from commit `f850c16` (Apache-2.0, with its notice), changing only the deprecated `scipy.ndimage.filters` / `scipy.ndimage.morphology` namespaces and `np.Inf`. The BraTS repository has no licence file at that commit, so its copy is not vendored. The agreement check must then pass *without* substituting the distance.
- **Alternative.** The S12 distance everywhere: one convention and no new code. But lesion-wise HD95 would not reproduce BraTS values, and the gap above would have to be disclosed.
- **Status at proposal (v1.8).** PROPOSED, not approved. `ml.eval.lesionwise` keeps the S12 distance by default until a decision is recorded. No lesion-wise value is reported either way until the S8 reportability condition is lifted.
- **Status now (v1.9).** **APPROVED** by Jagadish Sunil Pednekar, 2026-10-17 (S8a), for lesion-wise HD95 only; S12 is unchanged for whole-region HD95. Implemented and independently compared (§5 J.2).

#### J.2 Implementation and independent verification (v1.9, 2026-10-17)

- **Distance (S8a).** `ml.eval.lesionwise.hd95_brats2023_area_weighted` calls DeepMind `surface-distance` at commit `f850c16`, vendored under `ml/eval/_vendor/deepmind_surface_distance/` (Apache-2.0, copyright 2018 Google Inc.).
  - `LICENSE` and `lookup_tables.py` are byte-identical to upstream.
  - `metrics.py` carries a dated modification notice and three compatibility substitutions, recorded in `PROVENANCE.md`: `ndimage.filters.correlate` → `ndimage.correlate`, `ndimage.morphology.distance_transform_edt` → `ndimage.distance_transform_edt`, and `np.Inf` → `np.inf`.
  - A test removes the notice, reverses the three substitutions and gets back the upstream file's SHA-256 (`ee2bbc5f…`).
  - Nothing was copied from the BraTS repository, which has no licence. Its bundled `surface_distance` files have the same SHA-256 values as these upstream files.
- **Whole-region HD95 (S12)** is untouched: `ml/eval/metrics.py` has the same SHA-256 as before this change.
- **Labels and metadata.** Every lesion-wise row carries `lesion_hd95_convention` = `brats2023_lesionwise_area_weighted@a8c4f77` and `lesion_impl` = `ml.eval.lesionwise/1.0.0`. Whole-region rows keep `hd95_convention` = `ml.eval_brats_374`. Validation rejects an unknown or mixed lesion convention, and the lesion label used as the whole-region one.
- **Independent comparison** (`tests/official/check_lesionwise_brats2023.py`). It runs in three separate processes:
  1. synthetic cases are generated and saved;
  2. the unmodified official `get_LesionWiseResults` (BraTS-GLI) runs in an environment built from its own `requirements.txt` (Python 3.10.18, numpy 1.24.3, scipy 1.11.1, pandas 1.3.4, nibabel 5.1.0, cc3d 3.12.1), with every official file checked by SHA-256;
  3. our code runs in the project environment (Python 3.14.4, numpy 2.5.3, scipy 1.18.1).

  Neither step imports the other's code, and nothing is substituted. Spacings were passed as float32, as the official code reads them from NIfTI headers.
  - **Tested conditions.** 952 cases in two seeded sets of 476. Each set holds the same 20 hand-built edge cases, plus 300 multi-lesion ellipsoid cases, 150 irregular smoothed-noise cases and 6 large (96 × 96 × 72) irregular cases. There were five spacings: 1 × 1 × 1, 1 × 1 × 2, 0.5 × 1 × 1.5, 0.9375 × 0.9375 × 1.25, and 1.2 × 0.8 × 3 mm (not exactly representable in float32). In total: 2,856 region rows, 5,558 scored lesions (5,019 detected, 539 missed), 13,400 false-positive components, 3,931 excluded small lesions and 145 nothing-to-score rows.
  - **Result: 0 disagreements.** Matched, missed and false-positive counts are identical. The largest absolute differences were 1.1 × 10⁻¹⁶ in lesion-wise Dice and 5.7 × 10⁻¹⁴ mm in lesion-wise HD95, i.e. floating-point summation order; the tolerance is 10⁻⁹.
  - **The comparison can fail.** Five deliberate changes to our implementation were each detected (seed-0 set): the S12 distance in place of the area-weighted one (1,130 disagreements), 2 dilation steps (2,275), a `>=` size threshold (38), 6-connected components (1,188) and a 26-connected dilation (895).
  - **In the CPU suite.** Eight deterministic golden cases with the official outputs pinned (`tests/test_lesionwise.py::test_agrees_with_pinned_official_outputs`) and the hand-computed rule tests.
- **Limitations.**
  - Synthetic volumes only. No real mask, image or prediction was read, so behaviour on real BraTS masks is not demonstrated (it is expected to match because the computation is the same, but that is not shown).
  - The distance algorithm is shared by design: both sides run DeepMind's code from the same commit. The comparison independently verifies the vendoring, the compatibility changes under NumPy 2 and SciPy 1.18, matching, grouping, exclusion, aggregation, label mapping and cropping. It does not check the surface-distance algorithm against a third implementation; two hand-derived cases do (a translated cube; a cube inside a cube 2 voxels larger: 2√2 mm, against 3.0 mm under S12).
  - Only commit `a8c4f77` and its BraTS-GLI / BraTS-SSA parameters were tested.
- **S8 reportability.** S8's note says lesion-wise values are "not reportable until the implementation agrees with the pinned official code". That condition is now met on synthetic volumes. Whether to treat it as lifted is the reviewer's decision; this version does not edit S8. The code guard (`lesionwise.require_reportable`, used by `results.seed_average`) refuses lesion-wise columns unless S8 is approved, and lesion-wise HD95 unless S8a is also approved.
  - **Amended 2026-10-17 (v1.10).** The condition is recorded as **satisfied** by this comparison, which is the verification the v1.6 plan specified (multi-lesion synthetic volumes against the official code). The S8 register note now says so, and the original wording is kept in the v1.10 changelog. Lesion-wise values may be reported under S8 and S8a, labelled with their convention. They have not been validated on real MRI cases, and the paper must not say they have.

### K. Multiple comparisons — APPROVED (Jagadish Sunil Pednekar, 2026-10-17; S5)

- **55 conditions** = 4 absent + 48 graded (4 families × 4 sequences × 3 levels) + 1 contrast-absent + 2 swaps.
- **Primary (23)** = 4 absent + 16 level-3 graded + contrast-absent + 2 swaps.
- **Exploratory (32)** = levels 1 and 2 of the four graded families × four sequences.
- **Defined before evaluation.** Membership is fixed in code (`protocol.PRIMARY_CONDITIONS`, tested to be 23, with the 32 others exploratory) and depends on no result. The three regions are WT, TC and ET.
- **Problem found in review.** v1 made the 69-test per-condition families "primary". But the rules that decide H1–H3 (§1) use other statistics: H1 a sequence contrast *d*, H2 non-inferiority CIs and a pooled worst-decile difference, H3 AURC differences. The Holm families did not correct the tests that actually decide the hypotheses, and H3's "ensemble *or* TTA" claim was uncorrected.
- **Proposed structure.**

  | Tier | Claim | Tests | Correction |
  |---|---|---|---|
  | 1: hypotheses | H1 | 3 region tests of *d* (ET, TC; WT analogue) | Holm over 3 |
  | 1 | H2 "supported" | non-inferiority × 3 regions **and** worst-decile gain × 3 regions | intersection–union: all 6 must pass, so no adjustment for the joint claim. Per-region "partially supported" claims: Holm over 3 for the worst-decile tests |
  | 1 | H3 | ensemble vs entropy, TTA vs entropy (AURC) | Holm over 2 |
  | 2: per-condition claims | "condition c changes region r" for M0 (degraded − clean), M3 − M0, M3 − M1 | 23 primary conditions × 3 regions = 69 per contrast | Holm within each contrast's 69 |
  | Exploratory | levels 1–2 of the graded families | 32 conditions × 3 regions | none, labelled exploratory |

  Non-inferiority is decided by CI bounds, not p-values. Family-wise error is controlled within each family, not across families.
- **Resolution of the documents.** `medical_research.md` §17 suggests Holm across all 55 conditions; RRD ST-04 and the draft restrict it to the primary set. The later documents govern. The tier structure is new and needs approval (§16, S5).

### L. Licensing and split retention

See §4.3: hashes and algorithms recorded (`case_list_retention`) and split CSVs not committed (`split_csv_commit`), both **APPROVED** under G1-EVAL-A (2026-11-22).

---

## 6. Training arms

### 6.1 Arms

| Arm | Definition | Seeds | Status |
|---|---|---|---|
| M0 | Legacy recipe retrained on the 850-case training split, validation on the 151 | 0, 1, 2 | base recipe **APPROVED** (REG-6); seeds **APPROVED** (REG-2) |
| M1 | M0 + sequence dropout (H) | 0 | base recipe **APPROVED** (REG-6); sequence dropout **APPROVED** (S4); seed **APPROVED** (REG-2) |
| M2 | M0 + degradation augmentation (noise, blur, bias, ghosting) | 0 | base recipe and seed **APPROVED** (REG-6, REG-2); augmentation probability **APPROVED** (S10a); whether M2 is trained follows EVAL-1 Q7, after TP-M3 |
| M3 | M0 + dropout + degradation augmentation, including swap and contrast-absent augmentation (RRD D-09) | 0, 1, 2 | base recipe and seeds **APPROVED** (REG-6, REG-2); sequence dropout and the inclusion of swap and contrast-absent augmentation **APPROVED** (S4); their probabilities, combination and seeds **APPROVED** (S10a, REG-9, REG-10, M3-SAMPLER, 2026-11-12); levels **APPROVED** (S7, 2026-11-21) |
| B1 | nnU-Net 3d_fullres, same split, declared budget | 0 | PROPOSED |
| B2 / B3 | region-based M0; Swin UNETR (optional) | 0 | PROPOSED |

The architecture (18,774,756 parameters), loss, optimiser, patch sampler and baseline augmentation are identical across M0–M3 (RRD MR-10).

### 6.2 What each arm has seen (RRD MR-11)

"Partial" for noise reflects the baseline augmentation (§2 item 4). B1's nnU-Net defaults include noise, blur and low-resolution simulation ([6]). The full table is `ml.eval.protocol.MODEL_ARMS` and is shown in the notebook (§E).

### 6.3 Seeds, selection, resume

| Item | Proposal | Status |
|---|---|---|
| Training seeds | 0, 1, 2 for M0 and M3; 0 for the others | **APPROVED** (REG-2) |
| Worker seeding | seed + 1000 × epoch + worker_id (fixes MR-13) | **APPROVED** (REG-3) |
| Checkpoint selection | **final epoch** of a fixed budget for every arm; no early stopping. A documented departure from the legacy recipe (best proxy-Dice epoch with early-stopping patience 10, recorded in `medical_research.md` §2, `RRD.md` §3 and the legacy `config.json`). The earlier conflict is resolved by dated amendments: `draft.md` §III-A, which held the recipe fixed, and RRD MR-12, which assumed early stopping on validation (both amended 2026-10-17, original text kept). Comparison in §6.4. | **APPROVED** (S6) |
| Epoch budget | the same for all arms, set from a measured epoch time (RRD CP-02): 30 epochs | **APPROVED** (REG-1) |
| Resume | save and restore model, optimiser, scheduler, scaler, every RNG (torch, CUDA, numpy, python, worker) and the epoch; log every resume with time, checkpoint SHA and step | PROPOSED |

### 6.4 Checkpoint selection: early stopping vs final epoch

| Aspect | Early stopping, patience 10 (legacy recipe) | Final epoch (proposed) |
|---|---|---|
| Rule | After each epoch, compute proxy soft Dice on one sampled 128³ patch per validation case; keep the best; stop after 10 epochs without improvement. | Train the fixed budget; keep the last checkpoint. |
| What the legacy run actually did | **Early stopping never fired.** All 30 of 30 epochs ran, and "best" was updated 16 times, last at epoch 28. Best proxy 0.6885 vs final 0.6820: a 0.0065 gap on a one-patch-per-case proxy. In practice the legacy rule was "best of 30 by proxy". | — |
| Reproducibility | The chosen epoch depends on a noisy proxy (one random patch per case, drawn by a loader whose worker streams repeated each epoch). Seeds can pick different epochs, and every proxy value must be logged to reproduce the choice. | Deterministic given the run; no selection step to reproduce. |
| Use of validation data | Validation is used every epoch for selection. Fitting detector thresholds and the non-inferiority pre-check on the same 151 is then a second use of the same data. | Validation stays unused by selection, so it is clean for thresholds and the pre-check. |
| Arm comparability | Each arm stops or peaks at its own epoch. Selection on *clean* validation Dice favours clean accuracy in the robust arms, which interacts with the non-inferiority test. | Identical training exposure and compute for every arm and seed. |
| Compute | Proxy validation every epoch is cheap (151 patches), plus checkpoint writes. It saves compute only if it stops early, which it never did in the legacy 30-epoch run. Expect no saving. | Same training cost. Per-epoch validation is optional (monitoring only). The budget is predictable. |
| Comparability with the existing design | Matches the legacy recipe, the original RRD MR-12 wording (amended 2026-10-17) and `draft.md`'s "recipe held fixed". | A recipe change: it must be logged and stated in the paper. The legacy checkpoint is not a confirmatory comparator, so this affects the narrative, not any planned test. |
| Main risk | Selection noise; validation double use. | A budget too short under-trains every arm alike. The epoch budget (now REG-1, **APPROVED**: 30 epochs) must come from the timing pilot and a validation curve, never from test data. |

**Status: APPROVED (Jagadish Sunil Pednekar, 2026-10-17; S6): final epoch, every arm including B1.** This is a documented departure from the legacy patience-10 recipe, not the unchanged legacy recipe; `draft.md` §III-A and RRD MR-12 carry the dated amendments. Keeping the legacy rule was the alternative considered.

---

## 7. Corruption benchmark (decision G)

### 7.1 Contract shared by all intensity degradations

| Property | Definition |
|---|---|
| Input domain | one raw sequence in BraTS intensity units (skull-stripped, co-registered, 1 mm grid), **before** the per-case foreground z-score and crop |
| Brain mask | that sequence's own non-zero voxels: exactly the set its z-score uses |
| Background | exactly 0 after degradation |
| Grid | shape, spacing, orientation and affine unchanged |
| Foreground set | unchanged; a brain voxel that lands on exactly 0.0 is set to the smallest positive float32 and counted |
| Seed | 64-bit = first 8 bytes of SHA-256(`brats-degradation-v1|<case_id>|<condition_id>`) (`ml.augment.degrade.derive_seed`); low resolution and ghosting use no randomness |
| One module | `ml/augment/degrade.py` serves evaluation and training augmentation (RRD DG-07) |
| Tests | `tests/test_augment.py`: background, grid and foreground preservation for every family; determinism; seed stability; σ calibration; identity at factor 1; constant brain stays constant; peak-to-peak bias range; the ghosting closed form, impulse positions and linearity; all 55 conditions run deterministically; the z-score copy matches the backend's |
| Visual QC | `python -m ml.augment.calibration …` writes one panel per sequence (clean + 3 levels per family, shared window per row) for a training-split case to `results/protocol_qc/figures/` (git-ignored) |

### 7.2 Families

| Family | Definition | Units and levels | Expected visual effect | Status |
|---|---|---|---|---|
| Absent | raw sequence zero-filled. The pipeline's z-score maps an all-zero volume to an all-zero channel, identical to zeroing the normalised channel as in [28]. | — | blank channel | APPROVED (G1-M3) |
| Noise | additive **Gaussian**, inside the brain, σ = k × the population SD of that sequence's raw brain intensities in that case | k = 0.05 / 0.10 / 0.20 (draft Table I; [34]) | grain, visible at k = 0.2 | APPROVED (G1-M3) |
| Blur / low resolution | thick-slice simulation along array axis 2 (superior–inferior): masked block-average of ×f slices, then linear re-interpolation to 1 mm. Masked averaging stops the zero background darkening edge slices. | f = 2 / 3 / 4 | staircase edges and partial-volume smearing in coronal and sagittal views; little change in axial | APPROVED (G1-M3) |
| Bias field | field = 1 + 2s·(g − mid)/range over the brain, where g is a random polynomial of total degree 1–3 (coefficients U(−1, 1) from the seed). The field spans exactly [1 − s, 1 + s], [34]'s ±s swing; [34] draws smoothed noise instead of a polynomial. | s = 0.3 / 0.5 / 0.8 (draft; [34]) | smooth regional brightening and darkening | APPROVED (G1-M3; [34]'s code rescales its field to [1 − amp, 1 + amp]) |
| Ghosting | k-space lines along array axis 1 (anterior–posterior phase encoding) with centred index k ≡ 0 (mod 4), excluding k = 0, multiplied by (1 − a). Closed form: x − (a/4)·Σⱼ roll(x, j·N/4) + a·mean(x) per line, i.e. attenuated replicas every N/4 = 60 mm. Brain mask re-applied, as skull-stripping would. | a = **0.133 / 0.262 / 0.5** (calibrated by CAL-1, §7.3); period 4; DC line kept | faint displaced copies of bright structures (falx, rim) | APPROVED (G1-M3) |
| Contrast absent | T1ce replaced by a copy of T1 | — | no enhancement | PROPOSED |
| Swap | T2 ↔ FLAIR; T1 ↔ T1ce | — | mislabelled channels | PROPOSED |

**Gaussian versus Rician.** The Rician formula assumes the input is a noise-free magnitude signal. BraTS inputs are not: they are already noisy, interpolated onto a 1 mm grid and occasionally negative (the T1 minimum in the fingerprint is −5). At these levels the two models change the network's input by the same amount within 0.001 RMS (§7.3). The proposal is therefore Gaussian, matching [34], with Rician kept as a measured alternative.

### 7.3 Severity calibration (measured, CPU only, training-split cases)

Severity is measured as the RMS change of the per-sequence z-score (the network's input) over the clean brain mask. Data: 4 training-split cases (BraTS2021_00003, 00005, 00102, 01630) × 4 sequences = 16 per cell. No model or test data was involved. Outputs are in `results/protocol_qc/` (manifest SHA-256 `87452a1c2e6ad7a821a69135bfd7a9deb18deaa7ee14b1ebfa3b234c97135ecc`).

| Family | L1 median (IQR) | L2 median (IQR) | L3 median (IQR) |
|---|---|---|---|
| Noise, Gaussian (k) | 0.050 (0.050–0.050) | 0.100 (0.100–0.100) | 0.197 (0.197–0.197) |
| Noise, Rician (alternative) | 0.050 | 0.100 | 0.197 |
| Blur (×2 / ×3 / ×4) | 0.062 (0.053–0.185) | 0.109 (0.096–0.266) | 0.164 (0.145–0.332) |
| Bias (0.3 / 0.5 / 0.8) | 0.160 (0.132–0.213) | 0.283 (0.246–0.398) | 0.405 (0.288–0.525) |
| Ghosting, calibrated to noise | 0.050 by construction | 0.100 | 0.197 |

Ghosting intensities that reach those targets: median 0.120 (range 0.075–0.179), 0.235 (0.148–0.351) and 0.452 (0.290–0.674). At L3 they vary by sequence, from 0.381 (T1) to 0.519 (T2).

**Finding for the reviewer.** Levels are **not comparable across families**. Bias level 1 (0.160) already exceeds noise level 2 (0.100), and blur and bias vary about twofold across sequences. The proposal keeps the documented levels (comparability with [34]) and reports the measured RMS change of each condition as a covariate, so that "level 3" is never read as equal severity across families. The alternative is to recalibrate every family to common RMS targets, which would give up comparability with [34].

**Evidence still needed.**
1. Repeat the calibration on a larger random sample of training cases (for example 20, drawn from the 850 once it exists).
2. Visual review of the QC panels by a second person.
3. Approval of the calibration rule.
4. Choose between one ghosting intensity per level (proposed) and per-sequence intensities.

**CAL-1 and the registered levels (added with G1-M3).** All four items above are now settled. CAL-1 (OA-59, OA-60) ran once on 2026-11-13 on 20 training cases drawn by SHA-256 from the 850 training IDs, × 4 sequences = 80 per cell, with the C6 code (PB-139). Measured severity (median RMS change of the z-scored input): noise 0.050 / 0.100 / 0.197; blur 0.100 / 0.173 / 0.244; bias, under the superseded peak-to-peak definition, 0.155 / 0.270 / 0.382. Ghosting intensities reaching the noise targets, median of 80 solutions per level, 0 unreachable, strictly increasing: 0.1331 / 0.2617 / 0.4999, registered as **0.133 / 0.262 / 0.5** by OA-59 P3's pre-specified rule (one intensity per level; no later adjustment). CAL-1B (OA-62, PB-144) measured bias under the approved ±s definition (REG-8, OA-52) on the same 20 cases: 0.307 / 0.516 / 0.665. These RMS changes are the conditions' severity covariates; noise, blur and bias keep their documented levels (OA-59 P3). The second reviewer inspected all four QC figures and the outcome was PASS (PB-145, PB-146). **Disclosure (PB-147).** Before that review was recorded, the eight QC files of one training case (four figures, PNG and PDF), which show the case identifier, were shared with a third-party AI assistant for supplementary QC under the investigator's personal authorisation, outside the recorded data-use act (OA-60 item 5). No validation or hold-out case was involved, and the formal review above is separate from it.

### 7.4 Conditions

The 55 conditions, their IDs, levels, parameters and primary flags are `ml.eval.protocol.CONDITIONS`. Clean and the 23 primary conditions run on all 250 hold-out patients for every evaluated arm; the 32 exploratory conditions run on the 100-case grid subset (S13). H1, H2 (a) and (b) (worst decile k = 25), H3 and the tier-2 tests use the 250 patients (EVAL-1 Q2, adopted in DD-12; this amends RRD DG-02's plan, in which only clean and absent ran on all 250). DG-10's 10 sequence subsets run for M0 seed 0 and M3 seed 0 on all 250, exploratory and untested (`dg10_sequence_subsets`).

---

## 8. Metrics

### 8.1 Segmentation (decision A)

- **Primary:** per-patient WT, TC and ET Dice.
- **Secondary:** HD95 (§5 A; the median and the count of 374-valued cases are always reported with the mean); signed and absolute volume error in mL (voxel count × spacing product); sensitivity and precision (NaN with a tag when undefined); lesion-wise Dice and HD95 (§5 J); worst-decile Dice; fraction of patients below 0.5.
- **Not reported:** specificity; pooled-voxel Dice.
- Regions are derived only from raw BraTS 2021 labels (`ml.eval.metrics.region_mask`).
  - A stray label 3 raises an error. `to_raw_brats(mask, 'internal' | 'brats2023')` maps it explicitly.
  - `'brats2023'` (used for BraTS-Africa) rejects label 4, so a BraTS 2024 resection-cavity label can never be read as ET.

### 8.2 Edge cases

| Case | Dice | HD95 |
|---|---|---|
| both empty | 1.0 (`both_empty`) | 0 mm |
| reference empty, prediction not | 0.0 (`ref_empty_pred_nonempty`) | 374 mm |
| prediction empty, reference not | 0.0 (`pred_empty_ref_nonempty`) | 374 mm |
| both non-empty, no overlap | 0.0 (`ok`) | actual distance |

---

## 9. Failure definition and detection

1. **Failure.** ET Dice < t or TC Dice < t, with t = 0.5 primary and 0.3 and 0.7 as sensitivity analyses (RRD FD-02).
2. **Empty reference ET.**
   - Any predicted ET that survives the CC filter counts as an ET failure; both empty is not a failure (FD-03 / D-04).
   - Under the Dice rules of §8.2 this agrees with "Dice < t" for every t in (0, 1], and a test checks it.
   - Undefined Dice is never silently set to 0; the rule works from the edge-case tags.
3. **Continuous risk.** §5 B. The AURC definition and ordering are in `ml.eval.detection`.
4. **AUROC eligibility.** It is withheld (reported as "insufficient positives, n = k") when there are fewer than 10 positives (FD-07 / D-10). Positive and negative counts are always reported. The 10-positive rule comes from RRD D-10, written before any per-case result was inspected. The legacy checkpoint's 24 / 250 clean failures at t = 0.5 come from the test cases (§2 item 8). They are exploratory, probably optimistic, and informed no parameter.
5. **Detectors.** Softmax entropy (inside the predicted WT; band width 0 voxels, and the brain mask when the predicted WT is empty (S11, **APPROVED** under G1-EVAL-A), a departure from the draft's "plus a boundary band"; pre-registered as an expected weak baseline: [31], [33], [35]); TTA disagreement and TC-volume CV (§5 I); 3-seed ensemble disagreement (1 − mean pairwise Dice over 3 pairs; maximum over ET and TC, as for TTA; S3). All are oriented so that higher means more likely to fail. Three members is below the 5 in [32] and [33]; this is a stated compute constraint.
6. **Detection condition subset (FD-06).** Clean, absent × 4, level 3 × 16, contrast absent and the 2 swaps: 24 conditions.
7. **Thresholds.** Operating thresholds are fitted on validation only. `require_validation_split` raises for any other split.
8. **External.** The same detectors on BraTS-Africa clean scans. Results are reported with CIs and are not over-interpreted (RRD ST-10).

---

## 10. Statistics

1. **Unit.** The patient. Voxels are never pooled. Conditions and seeds of one patient are never treated as independent patients.
1a. **Cohorts are analysed separately and never pooled:**
    - the outcome-unseen internal confirmatory hold-out (primary);
    - BraTS-Africa (secondary, external);
    - the legacy 250 (exploratory).

    Each has its own tables, CIs and conclusions. H3's external clause is a separate test on BraTS-Africa, not a pooled one. Hypotheses, families and decision rules are fixed in the frozen register before any hold-out or external result exists (§5 K; the freeze gate in §11 enforces the order).
2. **Bootstrap.** §5 C.
3. **Paired tests.** §5 D.
4. **Multiplicity.** §5 K.
5. **Non-inferiority.** §5 E.
6. **Seeds (ST-07; SH-1, APPROVED 2026-11-08).** A seed is valid for an arm only if that arm has a COMPLETED, non-invalidated confirmatory checkpoint for that seed under REG-5a and REG-5b; a successfully completed retry with the same seed and configuration restores that seed's validity, and the failed attempt itself is never analysed. Per-case values are averaged across seeds only over the valid seeds both arms of a contrast have; for a contrast between arms with different sets of valid seeds (M3 − M1, or any contrast after a seed is invalidated), every reported statistic of that contrast — the paired test, the Hodges-Lehmann estimate and its CI, the worst-decile and fraction-below values, and H2's statistics — uses only the shared valid seeds (seed 0 for M3 − M1). If two arms have no valid shared seeds, the affected confirmatory contrast is not estimable; unmatched seeds are not substituted, seeds are not selected using observed performance, no adaptive fallback is introduced, and no unmatched-seed sensitivity comparison is reported in place of that non-estimable confirmatory contrast. A version using all of each arm's valid seeds may be reported only as a labelled sensitivity analysis, and never so as to substitute for or obscure the confirmatory result. Seed SD is reported separately, per arm. A contrast within one arm (H1; M0 degraded − clean) uses all of that arm's valid seeds. The seed SD and the per-seed mean ± SD are reported beside it. *(Replaces the proposal "Per-patient Dice is averaged across seeds before any paired test.")*
7. **Detection comparisons.** Paired bootstrap of the AURC difference on the same patient indices. The DeLong test is acceptable for AUROC (ST-08).
8. **External set.** CIs are always shown; no claim is made beyond them.
9. **Never:** a single mean Dice without its distribution; normal-approximation CIs on Dice; tests on the selection set; choosing a test after seeing results.

---

## 11. Test-access control and deviation logging

- **Before freezing,** no inference, metric or detector computation on the locked 250-case test set for any model in this study.
- **The guard** (`ml.eval.runs.check_case_access`, tested in `tests/test_access_guard.py`) decides on the **case IDs** a caller is about to read, never on a cohort name:
  1. **Locked list.** Loaded from `$PAPER_LOCKED_TEST_LIST`, else `$PAPER_RESULTS_ROOT/case_lists/confirmatory_holdout.csv`. It is accepted only if it is a one-column `case_id` CSV with exactly 250 unique IDs whose canonical SHA-256 is `e0954279…` (§4.2; `runs.LOCKED_TEST_SHA256`). It is re-verified at every call, so a hand-built list cannot pass.
  2. **Normalisation.** Each requested entry is normalised. Any entry containing a BraTS 2021 ID (a path, a filename, any letter case) maps to `BraTS2021_NNNNN`.
  3. **Malformed requests are refused, even if disjoint:** duplicates after normalisation, empty or non-string entries, a single string instead of a list, bare numbers, or two IDs in one entry.
  4. **Decision.** No overlap with the locked list: allowed at any time (training and validation). **Any overlap** — the full list in any order, a subset, a superset, under any label — is refused unless the **freeze gate** (`verify_freeze`, tested in `tests/test_freeze_gate.py`) passes. The caller can assert none of its conditions, and every check fails closed:
     - no parameter is unresolved and every parameter is `frozen` (an *approved* but unfrozen protocol is refused);
     - the approval reference is **exactly** the designated tag `freeze_tag` (`prereg-frozen-v1`); any other tag, even an existing one, is refused;
     - that tag exists and is **annotated**; lightweight and missing tags are refused;
     - the tagged commit contains `docs/research/protocol_freeze.json` with exactly the expected fields, naming the same tag. The manifest is produced by `python -m ml.eval.runs --print-freeze-manifest`, which refuses until the protocol is frozen;
     - the current register's SHA-256 and parameter count equal the manifest's, so editing any parameter after the tag is refused;
     - this document at the tag carries exactly the current register;
     - the locked list in use, `runs.LOCKED_TEST_N` / `LOCKED_TEST_SHA256`, the `locked_test_list` parameter and the manifest all agree.

     `python -m ml.eval.runs --check-freeze` reports the gate's status. Today it reports "the protocol is not frozen": no parameter is open, and none is frozen.
  5. **Fails closed.** No list configured, an unreadable, malformed or mismatched list, a missing purpose, or an unwritable log all mean refusal, including for training IDs.
  6. **Logging.** Every decision (allowed or refused) is appended to a JSON-lines log: time, decision, reason, purpose, the caller's label (recorded only), script, git HEAD, counts requested and overlapping, the request's and locked list's SHA-256, and the approval reference. No case IDs and no image data are logged.
- **Limits.**
  1. It stops mislabelled and accidental access, not someone who edits the code.
  2. It protects only code paths that call it; every training and evaluation entry point must, which is a requirement on the pipeline (`confirmatory_pipeline_checklist.md` items 7–9).
  3. It covers reading case data. It does not cover re-reading the already-produced legacy result tables, which are exploratory and disclosed (§2 item 8).
  4. It does **not** make the 250 cases an untouched test set. Software guards record and block access; they cannot establish scientific independence, which depends on the study's history (`confirmatory_cohort_proposal.md` §6).
- **After freezing,** the same call records each permitted locked-test access before it happens.
- **Proposed access plan.** Evaluate all arms in one pass after training is complete, rather than each arm as it finishes, to limit repeated looks (RRD R-10).
- **Already logged as access.** Drawing the grid subset (§4.2) and re-scoring the legacy checkpoint (§2 item 3).
- **Deviation log.** `docs/research/prereg_deviations.md` is created at freezing. One entry per change, with date, section, old value, new value, reason and effect. Results from before and after the change are both kept (RRD PR-02).

---

## 12. Runs: status, exclusion, retry, invalidation

1. **Status** (`ml.eval.runs.RunStatus`). PLANNED → RUNNING → COMPLETED or FAILED; any of these → INVALIDATED, with a reason. Nothing is deleted; invalidated runs are reported.
2. **Failed case (inference).** `failed_case_policy` and `systemic_failure_stop_rule` (B6-A, **APPROVED**): only a C4 out-of-memory error is retried, once, with identical inputs; every other error stops the run, and no error is scored. A scored failure would take each metric's worst value (REG-12 P1); it cannot occur under the registered C4. Cases are never dropped.
3. **Failed run.** May be repeated once with the same seed and config, under a new run_id that cites the failed one. Both are reported. A stopped evaluation is sealed and repeated at most once, whole; it is never resumed (`systemic_failure_stop_rule`).
4. **INVALIDATED if any of:**
   - non-finite loss;
   - a config or case-list hash differs from the approved manifest;
   - test data was read during training or selection;
   - the checkpoint SHA does not match its log;
   - a resume is undocumented.
5. **Exclusions.** No patient is excluded after freezing. External-set exclusions (for example a missing sequence) are defined before that set is first read, and counted.

---

## 13. Compute and artifact retention

- **Logged per run (CP-01, CP-05, EV-11):** per-epoch wall-clock time; GPU model; peak memory; per-case inference time; TTA and ensemble cost; total GPU-hours.
- **Retained outside git, with a SHA-256 manifest, until publication plus review:**
  - every reported checkpoint and every final checkpoint;
  - configs and logs;
  - per-case CSVs and detector outputs;
  - no test-set softmax: entropy and calibration are reduced in-session to per-case-condition detector scores and per-patient calibration bin statistics, which are kept (EVAL-1 Q5).
- **Committed to git:** code, configs, hashes and aggregate tables. Per-case data only if the terms allow (§4.3).

---

## 14. Contradictions found in the research documents, and how this proposal resolves them

| # | Where | Contradiction | Proposed resolution |
|---|---|---|---|
| 1 | `implementation.md` Week 1, Day 2 | Separated non-empty spheres "→ HD95 = 374" contradicts its own Day 1 rule and BraTS | Corrected in place; regression test (§5 A) |
| 2 | `medical_research.md` §17 vs `RRD.md` ST-04 and `draft.md` §IV-D | Holm across all 55 conditions vs across the primary set | Primary set of 23, per contrast (§5 K) |
| 3 | `draft.md` §IV-E | Says the design is "fixed in `prereg_v1.md` and git-tagged" | Not true yet: this file is a proposal. The draft must not claim pre-registration until §16 is signed |
| 4 | `draft.md` §III-B, `RRD.md` §8.1 | Noise treated as unseen by M0 and M1 | The baseline augmentation already adds noise ≈ level 1 → "partial" (§2, §6.2) |
| 5 | `medical_research.md` §12.3 vs `implementation.md` | Blur: two factors (×2, ×4) for three levels | ×2 / ×3 / ×4 (the later document) |
| 6 | `draft.md` §III-C | M1 "following [28]" with p ∈ [0.10, 0.25] for every sequence | [28] dropped FLAIR only, at r = 0.35 / 0.5. Stated as a design difference (§5 H) |
| 7 | `draft.md` §III-E vs `research_papers/README.md` item 10 | Boundary-band entropy is the documented detector; the literature says it is weak and size-confounded | Kept as a pre-registered weak baseline; band width 0 PROPOSED as provisional (S11; draft §III-E amendment note) |
| 8 | `RRD.md` RP-04 vs DR-08 | Commit split CSVs vs record licence terms first | Hashes and a regenerable algorithm; CSVs not committed (`split_csv_commit`, **APPROVED**, §4.3) |
| 9 | `draft.md` §II-B, `medical_research.md` §6.2 | [34] "disagreement rose 25–33%" | +23% (bias) and +31% (blur), per the [34] note; fix in the draft |
| 10 | `README.md` heading "Held-Out Validation" | Describes the 250 as held out for the legacy checkpoint | RRD RP-13 is still open; rename before submission |
| 11 | File names | Docs cite `PRD_Research.md` and `RRD_Research.md`, but the files are `medical_research.md` and `RRD.md` | Noted here; no rename proposed |
| 12 | `draft.md` §IV-C | Only the false-positive HD95 case is stated | Missed-region (prediction empty) case set to 374 too, following `implementation.md` and the official code |
| 13 | `draft.md` abstract, §II-C and §IV-B ("low-field", "lower-field-strength") | The BraTS-Africa dataset paper says all scans are 1.5 T | Describe it as 1.5 T, lower than BraTS's mixed 1.5 T / 3 T, and with lower image quality; do not call it "low-field" |
| 14 | `draft.md` §IV-A, `RRD.md` DR-02 | The legacy 250 are called a "locked test set touched by no … decision", but their per-case results were inspected | They are not independently confirmatory; the cohort decision was APPROVED on 2026-10-17 (S13, §4.4) |
| 15 | Pipeline assumption (no reorientation, LPS) vs BraTS-Africa | Local BraTS-Africa files are RAS | Reorient to LPS before inference; verify on headers before any evaluation |
| 16 | `RRD.md` MR-12 vs S6 | MR-12 required checkpoint selection and early stopping on validation; S6 takes the final epoch, with no early stopping | MR-12 amended 2026-10-17, original text kept; the legacy patience-10 recipe is historical context (§6.4) |
| 17 | §16 S10 row (v1.6) vs the register | The row gave M3's swap / contrast-absent probability as 0.1; the register called it unspecified | Separate key `m3_swap_contrast_absent_aug_probability`, now **APPROVED** at 0.09375 (REG-9, 2026-11-12); 0.1 recorded as a suggestion never adopted (v1.7) |
| 18 | S8 ("official definition") vs S12 (unweighted distance) | Neither said which distance applies to per-lesion HD95; they give different values (§5 J.1) | Proposed in v1.8; **resolved** 2026-10-17: S8a APPROVED (official distance for lesion-wise HD95 only, S12 for whole-region) |

---

## 15. Parameter register

Generated from `ml/eval/protocol.py`. **APPROVED** = approved by the named reviewer on the date shown (last column; approvals are recorded in `protocol.APPROVED_DECISIONS`); **PROPOSED** = candidate awaiting approval; **UNRESOLVED** = no value. `tests/test_prereg_sync.py` keeps this table and the module in step.

<!-- BEGIN PARAMETER REGISTER (generated from ml/eval/protocol.py; do not edit by hand) -->
| Key | Status | Value | Source | Note | Approved by, date (decision) |
|---|---|---|---|---|---|
| `regions` | **APPROVED** | WT={1,2,4}, TC={1,4}, ET={4} on raw BraTS 2021 labels | RRD EV-04; draft §IV-C |  | Jagadish Sunil Pednekar, 2026-11-22 (B2) |
| `label_conventions` | **APPROVED** | explicit mapping required: brats2021 {0,1,2,4}; internal and brats2023 (incl. BraTS-Africa) map 3 -> 4; anything else rejected | research_papers/README item 8; [42], [43] | BraTS 2023+ releases reject label 4, so a BraTS 2024 resection-cavity label can never be read as ET | Jagadish Sunil Pednekar, 2026-11-22 (B2) |
| `dice_empty_rule` | **APPROVED** | both empty -> 1.0; exactly one empty -> 0.0 | implementation.md Week 1 Day 1; RRD EV-03; official BraTS 2023 metrics.py |  | Jagadish Sunil Pednekar, 2026-11-22 (B2) |
| `hd95_ref_empty_pred_nonempty_mm` | **APPROVED** | 374.0 | draft §IV-C; RRD EV-02; [51] |  | Jagadish Sunil Pednekar, 2026-10-17 (S12) |
| `hd95_both_empty_mm` | **APPROVED** | 0.0 | draft §IV-C; RRD EV-02 |  | Jagadish Sunil Pednekar, 2026-10-17 (S12) |
| `hd95_pred_empty_ref_nonempty_mm` | **APPROVED** | 374.0 | implementation.md Week 1 Day 1; official BraTS 2023 metrics.py (inf -> 374) |  | Jagadish Sunil Pednekar, 2026-10-17 (S12) |
| `hd95_nonempty_pairs` | **APPROVED** | actual surface-distance HD95, never 374, even when the masks do not overlap | correction to implementation.md Week 1 Day 2 (see prereg_v1.md §5 A) |  | Jagadish Sunil Pednekar, 2026-10-17 (S12) |
| `hd95_distance_definition` | **APPROVED** | max of the two directed 95th-percentile surface-to-surface distances; 6-connected voxel surface; unweighted np.percentile (linear); mm via voxel spacing | docs silent | the official BraTS code weights surface elements by area (surface-distance library), so values can differ slightly; the legacy notebook measured surface-to-reference-voxel distance | Jagadish Sunil Pednekar, 2026-10-17 (S12) |
| `lesion_wise_definition` | **APPROVED** | official BraTS 2023 metrics.py @ a8c4f77: 26-connected components; reference lesions grouped and matched via 3x dilation with an 18-connected structure; any-overlap matching (several predicted components may match one lesion); reference lesions <= 50 mm3 excluded; missed and false-positive lesions score Dice 0 / HD95 374; per-case mean over (reference lesions + false positives) | github.com/rachitsaluja/BraTS-2023-Metrics metrics.py, commit a8c4f77c0d8cb53830a99d51362aeb1686c0a6bc | approved at definition level (S8). Its reporting condition, 'not reportable until the implementation agrees with the pinned official code', was satisfied on 2026-10-17 by the independent comparison on synthetic volumes (prereg_v1.md §5 J.2; amendment v1.10); not validated on real MRI cases. Not one-to-one (one-to-one matching would break comparability with BraTS) | Jagadish Sunil Pednekar, 2026-10-17 (S8) |
| `lesion_wise_hd95_distance` | **APPROVED** | official BraTS 2023 per-lesion distance: surface_distance.compute_robust_hausdorff(compute_surface_distances(lesion, matched prediction, spacing), 95) as vendored at a8c4f77 (= DeepMind surface-distance f850c16): surface elements on the 2x2x2 corner grid, each weighted by its area; 95th percentile of the area-weighted distances without interpolation; larger direction; infinite (missed lesion) -> 374. Lesion-wise HD95 only; whole-region HD95 keeps hd95_distance_definition (S12) | github.com/rachitsaluja/BraTS-2023-Metrics metrics.py and surface_distance/, commit a8c4f77c0d8cb53830a99d51362aeb1686c0a6bc; agreement check 2026-10-17 (prereg_v1.md §5 J) | approved 2026-10-17 (S8a; the proposal-time note is quoted in the prereg_v1.md v1.9 changelog). Implemented by ml.eval.lesionwise.hd95_brats2023_area_weighted (DeepMind surface-distance f850c16 vendored, Apache-2.0); rows carry lesion_hd95_convention = brats2023_lesionwise_area_weighted@a8c4f77. With the S12 distance instead, per-lesion gaps at 1 mm isotropic were median 0.25 mm, max 2.0 mm (synthetic). A different metric from whole-region HD95: never combined or compared | Jagadish Sunil Pednekar, 2026-10-17 (S8a) |
| `not_reported` | **APPROVED** | voxel-level specificity; pooled-voxel Dice | EVAL-1 Q6 (EV-10), adopted in DD-12 | ET presence is reported descriptively instead (ml.eval.et_presence) | Jagadish Sunil Pednekar, 2026-11-22 (B2) |
| `failure_threshold` | **APPROVED** | 0.5 | RRD FD-02; draft §III-E | failure = ET Dice < t OR TC Dice < t | Jagadish Sunil Pednekar, 2026-10-17 (S5) |
| `failure_threshold_sensitivity` | **APPROVED** | (0.3, 0.7) | RRD FD-02 |  | Jagadish Sunil Pednekar, 2026-10-17 (S5) |
| `empty_et_failure_rule` | **APPROVED** | reference ET empty and any predicted ET after the CC filter -> ET failure; both empty -> not a failure | RRD FD-03 / D-04 (proposed default) |  | Jagadish Sunil Pednekar, 2026-10-17 (S5) |
| `auroc_min_positives` | **APPROVED** | 10 | RRD FD-07 / D-10 (proposed) |  | Jagadish Sunil Pednekar, 2026-10-17 (S5) |
| `primary_detection_metric` | **APPROVED** | AURC with continuous risk = 1 - case quality; binary-failure AUROC secondary | research_papers/README item 11; [33] | the draft lists AUROC and AURC without naming a primary | Jagadish Sunil Pednekar, 2026-10-17 (S1) |
| `detection_case_quality` | **APPROVED** | min | protocol review 2026-10-17; aligns with the FD-02 failure definition | risk = 1 - min(ET Dice, TC Dice): a case fails at threshold t exactly when risk > 1 - t. Alternative: mean(ET, TC) (earlier candidate). Neither is a calibrated failure probability | Jagadish Sunil Pednekar, 2026-10-17 (S1) |
| `aurc_ordering` | **APPROVED** | cases ranked by detector score ascending (most confident first); ties get their block's mean risk; AURC = mean selective risk over k = 1..n | [33] definition; tie rule added here |  | Jagadish Sunil Pednekar, 2026-10-17 (S1) |
| `selective_dice_coverages` | **APPROVED** | (0.8, 0.9) | RRD FD-04 | selective Dice = mean case quality among retained cases | Jagadish Sunil Pednekar, 2026-10-17 (S1) |
| `detector_threshold_fit_split` | **APPROVED** | val only | RRD FD-08 | enforced in code by ml.eval.detection.require_validation_split | Jagadish Sunil Pednekar, 2026-11-22 (B3-A) |
| `evaluation_budget_rule` | **APPROVED** | TTA runs on the H3 scored model only (M0 seed 0); M3 seed 0 only if the rule below leaves room. The pass count and scope are fixed once, at E2, before any hold-out access, from E2's measured timing on validation cases: - R is the evaluation reserve remaining at that time. - Q(plan) = 1.0674 × (work + sessions × overhead) / 3600, with work and overhead from E2's measured per-case-condition, per-pass, load and session times, and sessions = ceil(work / (14,400 − overhead)). - 8 passes if Q(full plan, 8 passes) ≤ 0.9 R. - Otherwise 4 passes if Q(full plan, 4 passes) ≤ 0.9 R. - Otherwise 4 passes with these cuts applied in order until Q ≤ 0.9 R: (1) DG-10 on M0 seed 0 only; (2) exploratory levels 1–2 only on M0 and M3; (3) exploratory levels 1–2 only on M0 seed 0 and M3 seed 0. - Otherwise the evaluation does not start, and the question returns to me. - Tier-1 and tier-2 scope, the populations and the scored model's TTA are never cut. The evaluation stops: - at a session boundary, if spent evaluation quota plus 4 hours at 1.0674 would exceed R, or if spent plus the projected remainder at the observed throughput exceeds R; - at any time, if the image guard, the in-session freeze verification, the checkpoint allowlist, a hold-out content hash or the output schema check fails, or if more than 1% of a checkpoint's case-conditions end as failed inference after the retry. After a stop, outputs stay sealed and unread, and I decide. A weekly-quota limit pauses the evaluation; it does not stop it. E2 measures timing and determinism only; no detector operating thresholds are fitted. External evaluation is outside the reserve. | EVAL-1 Q4 (Set B), adopted in DD-12 | fixed once at E2 from validation-only timing; never revisited after any hold-out access | Jagadish Sunil Pednekar, 2026-11-22 (S3) |
| `ensemble_size` | **APPROVED** | 3 | draft §III-E | below the 5 members used in [32] and [33] | Jagadish Sunil Pednekar, 2026-11-22 (S3) |
| `tta_passes` | **APPROVED** | 8 | EVAL-1 Q4 and Set A, adopted in DD-12; DD-20 | 8 registered passes; evaluation_budget_rule may fix 4 once, at E2, before any hold-out access: {identity, sagittal flip} x {none, gamma 0.8} (H3 specification 3.2, Set A) | Jagadish Sunil Pednekar, 2026-11-22 (S3) |
| `tta_transforms` | **APPROVED** | {identity, sagittal flip} x {none, gamma 0.8, gamma 1.25, shift +0.1}; fixed values, no random draws; each intensity transform applied with the same value to all four channels of the cropped z-scored volume (gamma on each channel's own min-max rescaling, as in training); inverse = flip the softmax back; segmentation metrics from the identity pass only | draft §III-E; legacy training augmentation ranges | only sagittal flips: training never saw A-P or S-I flips; intensity values sit inside the training gamma (0.7-1.5) and shift (std 0.1) ranges; cost = 8 single passes per case-condition, single-pass time TO MEASURE | Jagadish Sunil Pednekar, 2026-11-22 (S3) |
| `tta_disagreement` | **APPROVED** | 1 - mean pairwise Dice over all pass pairs (28 for 8 passes, 6 for 4), per region (a pair empty in both = Dice 1); detector score = maximum over ET and TC | EVAL-1 Set A, adopted in DD-12 | the maximum matches S1's failure risk, 1 - min(ET Dice, TC Dice) | Jagadish Sunil Pednekar, 2026-11-22 (S3) |
| `tta_volume_signal` | **APPROVED** | coefficient of variation (population SD / mean) of the predicted TC volume across passes (0 when all passes are empty); secondary | EVAL-1 Set A, adopted in DD-12 |  | Jagadish Sunil Pednekar, 2026-11-22 (S3) |
| `entropy_signal` | **APPROVED** | Entropy is the mean voxel entropy of the scored model's softmax inside its predicted WT (band 0). When the predicted WT is empty, it is the mean inside the brain mask. The brain mask is the voxels where any input channel is non-zero in the observed input. | EVAL-1 Set A, adopted in DD-12 | expected to be a weak baseline ([31], [33], [35]); H3's scored model is M0 seed 0 | Jagadish Sunil Pednekar, 2026-11-22 (S11) |
| `entropy_band_voxels` | **APPROVED** | 0 | protocol review 2026-10-17; draft §III-E gives no width | band 0: mean entropy inside the predicted WT only, because boundary uncertainty scales with tumour size [31] and [33] masks the boundary. Departs from the draft's 'plus a boundary band' (draft §III-E amendment note); Set A, adopted in DD-12 | Jagadish Sunil Pednekar, 2026-11-22 (S11) |
| `detection_condition_subset` | **APPROVED** | clean; absent per sequence; highest level of each family per sequence; swaps; contrast absent | RRD FD-06 |  | Jagadish Sunil Pednekar, 2026-10-17 (S5) |
| `unit_of_analysis` | **APPROVED** | case (patient); voxels never pooled; conditions of one patient clustered | RRD ST-01 |  | Jagadish Sunil Pednekar, 2026-11-22 (B2) |
| `bootstrap_resamples` | **PROPOSED** | 10000 | RRD ST-02 |  | — |
| `bootstrap_method_and_seed` | **PROPOSED** | percentile; numpy default_rng(seed=0); patients resampled with replacement; paired comparisons resample the same patient indices for both arms | docs silent |  | — |
| `pvalue_percentile_inversion` | **APPROVED** | the two-sided percentile-inversion p, p = min(1, 2·min(P₋, P₊)), with P₋ = (1 + #{θ*_b ≤ 0})/(B + 1) and P₊ = (1 + #{θ*_b ≥ 0})/(B + 1); whole-patient resampling, B = 10,000, using the BOOT-2 index matrix I_n; the same replicates for each test and its CI; ties in both tails; p = 1 for a degenerate distribution; and status reporting, with the tie mass #{θ*_b = 0}/B reported with every p | your D6, D7, D11 verbatim (v0.13/review_texts/RV-E-p.txt, 80c8301b…; AR-01-E-p); DD-13 | implemented as ml.eval.stats.bootstrap_test_pvalue | Jagadish Sunil Pednekar, 2026-11-22 (E-p) |
| `pvalue_sidedness` | **APPROVED** | two-sided p, with direction determined by the S5a rule | your D6, D7, D11 verbatim (v0.13/review_texts/RV-E-p.txt, 80c8301b…; AR-01-E-p); DD-13 | the S5a rule (claim_direction_rule, AR-01-F) is not approved; until it is, a claim also needs its estimate in the direction its hypothesis states | Jagadish Sunil Pednekar, 2026-11-22 (E-p) |
| `inference_min_patients` | **APPROVED** | 1. Bootstrap-test claims require the realised analysis n to equal the calibrated n=250. If it differs, rerun the gate on synthetic data at the realised n, with the declared seeds, before computing the test. 2. Retain H2 minimum n=100 and H3 minimum n=95 as implementation guards. These floors do not authorize bootstrap claims at an uncalibrated n. 3. This depends on B6's failed-case policy being resolved consistently with the fixed population and calibrated resampling matrix. Do not silently drop cases to restore a preferred n. | your D6, D7, D11 verbatim (v0.13/review_texts/RV-E-p.txt, 80c8301b…; AR-01-E-p); DD-13 | implemented as ml.eval.hypotheses.pvalue_blocker | Jagadish Sunil Pednekar, 2026-11-22 (E-p) |
| `wilcoxon_zero_method` | **APPROVED** | wilcox (zero differences discarded; count reported); all-zero -> undefined | docs silent |  | Jagadish Sunil Pednekar, 2026-11-22 (B3-A) |
| `hl_ci` | **APPROVED** | paired (one-sample) Hodges-Lehmann on per-patient differences; percentile bootstrap of the estimator | draft §IV-D wording is ambiguous |  | Jagadish Sunil Pednekar, 2026-11-22 (B3-A) |
| `holm_family` | **APPROVED** | tier 1 (hypothesis tests): H1 = 3 region tests, Holm; H2 = conjunction of non-inferiority x 3 and worst-decile gain x 3 (intersection-union; per-region claims Holm over 3); H3 = 2 detector contrasts vs entropy, Holm. Tier 2 (per-condition claims): one Holm family per contrast (M0 degraded - clean; M3 - M0; M3 - M1), 23 primary conditions x 3 regions = 69 tests each. Exploratory: the 32 level-1/2 conditions, unadjusted | RRD ST-04; draft §IV-D; restructured in protocol review 2026-10-17 | medical_research.md §17 suggests all 55 conditions instead | Jagadish Sunil Pednekar, 2026-10-17 (S5) |
| `dg10_sequence_subsets` | **APPROVED** | the 10 sequence subsets not in the grid, each pair and each triple of sequences zero-filled as absent_definition does, run for M0 seed 0 and M3 seed 0 on all hold-out patients; exploratory, outside every Holm family, with no tests and no superiority claim on absent modalities | EVAL-1 Q6 (DG-10), adopted in DD-12 (Set B) | family absent_subset; condition IDs absent__<seq>+<seq>[+<seq>] in the sequence order; not part of CONDITIONS, so the 55-condition grid is unchanged | Jagadish Sunil Pednekar, 2026-11-22 (DG-10) |
| `exploratory_conditions` | **APPROVED** | the other 32 conditions: unadjusted p, CIs, labelled exploratory | draft §IV-D |  | Jagadish Sunil Pednekar, 2026-10-17 (S5) |
| `non_inferiority_margin_points` | **APPROVED** | -1.0 | RRD ST-05; draft §IV-D | -1.0 Dice point = -0.01 on the 0-1 Dice scale; the lower 95% bound of (M3 - M0) must be strictly greater; a CI crossing the margin is inconclusive | Jagadish Sunil Pednekar, 2026-10-17 (S9) |
| `non_inferiority_estimator` | **APPROVED** | difference = M3 - M0 in Dice points per patient (seed-averaged); non-inferior only if the lower bound of the 95% percentile-bootstrap CI of the mean difference is > -1.0, per region; a CI crossing -1.0 is inconclusive | docs name the margin but not the estimator | S9-C1 (clarification of S9, 2026-11-22): "seed-averaged" means averaged over the valid seeds both arms share, as seed_handling (SH-1) defines; if M0 and M3 share no valid seed, S9's comparison is not estimable and no unmatched-seed comparison is reported in its place; S9's value, estimator, margin (-1.0), bootstrap stream (stats.bootstrap_ci) and implementation (stats.non_inferiority) are unchanged | Jagadish Sunil Pednekar, 2026-10-17 (S9) |
| `seed_handling` | **APPROVED** | A seed is valid for an arm only if that arm has a COMPLETED, non-invalidated confirmatory checkpoint for that seed under REG-5a and REG-5b; a successfully completed retry with the same seed and configuration restores that seed's validity, and the failed attempt itself is never analysed. Per-case values are averaged across seeds only over the valid seeds both arms of a contrast have; for a contrast between arms with different sets of valid seeds (M3 − M1, or any contrast after a seed is invalidated), every reported statistic of that contrast — the paired test, the Hodges-Lehmann estimate and its CI, the worst-decile and fraction-below values, and H2's statistics — uses only the shared valid seeds (seed 0 for M3 − M1). If two arms have no valid shared seeds, the affected confirmatory contrast is not estimable; unmatched seeds are not substituted, seeds are not selected using observed performance, no adaptive fallback is introduced, and no unmatched-seed sensitivity comparison is reported in place of that non-estimable confirmatory contrast. A version using all of each arm's valid seeds may be reported only as a labelled sensitivity analysis, and never so as to substitute for or obscure the confirmatory result. Seed SD is reported separately, per arm. | RRD ST-07; SH-1 (EVAL-1 Q9-a) replaces the proposed "average per-case Dice across seeds before paired tests; report seed SD separately" |  | Jagadish Sunil Pednekar, 2026-11-08 (SH-1) |
| `worst_decile_definition` | **APPROVED** | mean Dice of the k = ceil(n/10) worst (lowest) case-level values, defined for n >= 1; an input with n = 0 is rejected for this statistic and produces no estimate (no zero substitution, no NaN); undefined values are not allowed (failed inference is scored, never dropped) | your specification of 2026-10-22 (v0.13/review_texts/RV-B.txt; G-37) | under systemic_failure_stop_rule no error is scored, so no failed inference reaches a completed run | Jagadish Sunil Pednekar, 2026-11-22 (B3-A) |
| `tail_threshold` | **APPROVED** | 0.5 | RRD EV-08 | fraction of cases with Dice < 0.5 | Jagadish Sunil Pednekar, 2026-10-17 (S5) |
| `h1_decision_rule` | **APPROVED** | per case, d = mean over T1ce primary conditions (absent + level 3 of each graded family) of (clean - degraded Dice) minus the same mean over the other three sequences; for ET and TC, supported if HL(d) > 0 and the Holm-adjusted (over the 3 region tests) two-sided Wilcoxon p < 0.05, for both; WT analogue with FLAIR and T2 vs T1 and T1ce; unadjusted 95% bootstrap CIs reported | RRD §4.2 leaves the threshold to PR-01 | H1 covers single-sequence degradations only; the two swaps and contrast-absent are analysed separately (tier 2, per condition), because a swap changes two sequences and cannot enter a one-sequence contrast | Jagadish Sunil Pednekar, 2026-10-17 (S2) |
| `h2_decision_rule` | **APPROVED** | supported only if non-inferiority holds for WT, TC and ET AND, per region, the mean over primary conditions of worst-decile(M3) - worst-decile(M0) has a 95% patient-bootstrap CI above 0 | RRD §4.2 |  | Jagadish Sunil Pednekar, 2026-10-17 (S5) |
| `h3_decision_rule` | **APPROVED** | on the locked test set pooled over the detection subset (patient-clustered bootstrap): supported if ensemble or TTA disagreement has lower AURC than entropy, with the Holm-adjusted (over these 2 contrasts) paired-bootstrap test significant and the difference's 95% CI excluding 0; 'holds externally' only if the BraTS-Africa CI also excludes 0 | RRD §4.2 |  | Jagadish Sunil Pednekar, 2026-10-17 (S5) |
| `locked_test_set` | **APPROVED** | the outcome-unseen internal confirmatory hold-out: 250 cases drawn from the 994 eligible legacy-training cases (holdout_algorithm); internal, not external validation | confirmatory_cohort_proposal.md §3; revises RRD DR-02 | 'outcome-unseen' means no segmentation prediction or score for these cases appears in the available records; it does not mean their images were never seen (exposure_rule). The legacy 250 are not a locked confirmatory test set (legacy_250_role) | Jagadish Sunil Pednekar, 2026-10-17 (S13) |
| `legacy_250_role` | **APPROVED** | exploratory and selection-contaminated for this study, permanently; never confirmatory; proposed reuse: 151 validation + 99 training | confirmatory_cohort_proposal.md §1 | their per-case legacy results were inspected and they selected the legacy checkpoint | Jagadish Sunil Pednekar, 2026-10-17 (S13) |
| `locked_test_list` | **APPROVED** | (250, 'e095427960545d10537fa8ce329fc54f2615f6a9c32a9b44e2453f972268c42b') | RRD DR-02; prereg_v1.md §4.2; docs/research/case_lists.json | (n, SHA-256) of the outcome-unseen internal confirmatory hold-out, drawn ID-only on 2026-10-17 by ml.eval.caselists.write_confirmatory_lists (confirmatory_partition; holdout_seed 20261017, validation_split_seed 20261018) from the eligible pool d3ee3e82...; validation 151 = b632d799a51fee8e51a2ec071a96167a75a132fcac6cb9a97ed89325e6c0b9a2, training 850 = 6304a44314591954ad82396e49560eb9d467fb54b95c0b8bbd1410536297d0d4. ID lists outside git ($PAPER_RESULTS_ROOT/case_lists/). Replaces the interim legacy-250 hash c8396c22... in the same step, before any case data was read. Approved 2026-10-17 by explicit decision (B1a); the proposal-time note is quoted in the prereg_v1.md v1.12 changelog. Must equal ml.eval.runs.LOCKED_TEST_N / LOCKED_TEST_SHA256 and the freeze manifest | Jagadish Sunil Pednekar, 2026-10-17 (B1a) |
| `confirmatory_test_cohort` | **APPROVED** | primary: outcome-unseen internal confirmatory hold-out of 250 from the 994 eligible legacy-training cases (holdout_algorithm), internal validation, not external; secondary: BraTS-Africa gliomas, analysed separately and only if external_cohort conditions are met; legacy 250 permanently exploratory | confirmatory_cohort_proposal.md | historical exposure records are incomplete; 'outcome-unseen' is relative to the available records and is disclosed as such | Jagadish Sunil Pednekar, 2026-10-17 (S13) |
| `exposure_rule` | **APPROVED** | exclude a legacy-training case from the hold-out if (X1) a segmentation prediction or segmentation score for it was generated and seen during segmentation-model or pipeline development, (X2) its data were used to choose or tune a protocol parameter, or (X3) its exposure history cannot be established from the records; do NOT exclude for (N1) legacy segmentation-training use alone, (N2) images or reference masks used by a different modelling task, or (N3) images or reference masks loaded or displayed in pipeline checks with no prediction | confirmatory_cohort_proposal.md §2; exposure audit 2026-10-17 | alternative (stricter): also exclude N3 cases (14 more) or the UCSF-overlap cases (N2, about 214, needs the external SSD) | Jagadish Sunil Pednekar, 2026-10-17 (S13) |
| `holdout_eligibility` | **APPROVED** | legacy-training cases (1,001; sha256 dcfd2fb3...) minus exposure_excluded_cases -> 994 cases, sha256 d3ee3e82ed49ae3db7bdf9d87b12f5282b6db77459dc4105b10bc97cb3fa4c03 | confirmatory_cohort_proposal.md §3 | supersedes the v1.4 pool 59043b4f... (which excluded displayed-only cases and kept 00517, 01324, 01533) | Jagadish Sunil Pednekar, 2026-10-17 (S13) |
| `exposure_excluded_cases` | **APPROVED** | ('BraTS2021_00003', 'BraTS2021_00005', 'BraTS2021_00102', 'BraTS2021_01630', 'BraTS2021_00517', 'BraTS2021_01324', 'BraTS2021_01533') | exposure audit 2026-10-17: legacy notebook outputs, local files, repository, git history, app database, project notes | X1: 01324, 01533 (tiny-overfit Dice gated training), 00517 (untrained-model loss on a real batch), 00003, 00005, 00102, 01630 (U-Net masks generated in classifier demos); X2: the same four (severity calibration and QC). Excluded cases go to training, never to the hold-out. List sha256 1f029c73... | Jagadish Sunil Pednekar, 2026-10-17 (S13) |
| `holdout_algorithm` | **APPROVED** | ml.eval.caselists.confirmatory_partition: holdout = first 250 of seeded_split(eligible, holdout_seed); validation = first 151 of seeded_split(legacy 250, validation_split_seed); training = the other 850; all integrity checks run before anything is returned | confirmatory_cohort_proposal.md §3 |  | Jagadish Sunil Pednekar, 2026-10-17 (S13) |
| `holdout_seed` | **APPROVED** | 20261017 | human declaration 2026-10-17 (Jagadish Sunil Pednekar) | fixed reproducibility choice, recorded before any case list exists; never redrawn for a preferred composition | Jagadish Sunil Pednekar, 2026-10-17 (D1) |
| `freeze_tag` | **APPROVED** | prereg-frozen-v1 | prereg_v1.md §11 | the only git tag the access gate accepts; it must be annotated and its commit must contain docs/research/protocol_freeze.json | Jagadish Sunil Pednekar, 2026-11-22 (B1-FT) |
| `legacy_split_algorithm` | **APPROVED** | sorted IDs -> numpy RandomState(42).shuffle -> first round(0.8 n) = train | legacy notebook §7.2; reproduced from public IDs (prereg_v1.md §4) |  | Jagadish Sunil Pednekar, 2026-10-17 (S13) |
| `validation_split` | **APPROVED** | 151 drawn from the legacy 250 (holdout_algorithm); training = the other 850 (744 non-hold-out eligible + 7 exposure-excluded legacy-training cases + 99 legacy-250 cases) | confirmatory_cohort_proposal.md §3; revises RRD DR-03 | not created; validation alone serves checkpoint monitoring, detector thresholds and pre-checks; hold-out labels and outcomes stay inaccessible | Jagadish Sunil Pednekar, 2026-10-17 (S13) |
| `validation_split_seed` | **APPROVED** | 20261018 | human declaration 2026-10-17 (Jagadish Sunil Pednekar) | fixed reproducibility choice, recorded before any case list exists; never redrawn for a preferred composition | Jagadish Sunil Pednekar, 2026-10-17 (D1) |
| `grid_subset` | **APPROVED** | 100 cases of the internal hold-out; strata = ET present x WT-volume tertile (within the hold-out); proportional allocation by largest remainder; random within stratum | RRD DR-11 / D-05 | not created; drawn after freezing, and reading hold-out reference masks for stratification is logged test access | Jagadish Sunil Pednekar, 2026-10-17 (S13) |
| `grid_subset_seed` | **APPROVED** | 20261019 | human declaration 2026-10-17 (Jagadish Sunil Pednekar) | fixed reproducibility choice; the subset itself is drawn only after freezing; never redrawn for a preferred composition | Jagadish Sunil Pednekar, 2026-10-17 (D1) |
| `case_list_retention` | **APPROVED** | case lists stay outside git; commit count + SHA-256 of the canonical serialisation (sorted unique IDs, one per line, UTF-8, trailing newline) + algorithm + seed | resolves RRD RP-04 vs DR-08 pending licence review |  | Jagadish Sunil Pednekar, 2026-11-22 (D3b-CL) |
| `split_csv_commit` | **APPROVED** | not committed; hashes and the regenerable algorithm only, until the data-use terms allow | EVAL-1 Q8c, adopted in DD-12 | a recorded deviation from RRD RP-04 and EV-06 | Jagadish Sunil Pednekar, 2026-11-22 (D3a) |
| `test_access_control` | **APPROVED** | every module that reads case data calls ml.eval.runs.check_case_access first (enforced for ml/ by tests/test_confirmatory_partition.py): requested IDs are normalised and intersected with the hash-verified locked list; any overlap is refused unless verify_freeze passes (designated annotated tag, freeze manifest, frozen register with no unresolved parameter, matching hashes); missing or unverifiable lists fail closed; every decision is logged with counts and hashes, never case IDs | RRD PR-03; prereg_v1.md §11 | guards against mislabelled or accidental access, not deliberate code changes; software access control does not establish scientific independence | Jagadish Sunil Pednekar, 2026-10-30 (REG-4) |
| `external_cohort` | **APPROVED** | secondary external cohort: BraTS-Africa adult gliomas from the TCIA 'BraTS-Africa' BraTS 2023 processed package (CC BY 4.0 per the collection page), excluding the 6 locally viewed SSA cases; conditional on download authorisation, licence review, subject-overlap check and geometry/label validation (ET labelled 3 -> map with to_raw_brats(..., 'brats2023'); local copies are RAS, reorient to LPS) | TCIA collection page; dataset paper (Radiology: AI 2025) [55]; RRD DR-05 / D-06 | 1.5 T scanners per [55]; 146 subjects = 95 gliomas + 51 other CNS tumours | Jagadish Sunil Pednekar, 2026-11-22 (D3a) |
| `external_case_count` | **APPROVED** | all eligible cases after the registered overlap, geometry and label checks, counted at access and before any inference, never set after outcomes | EVAL-1 Q8c, adopted in DD-12 | external evaluation needs its own data-use act and allowance outside N2 | Jagadish Sunil Pednekar, 2026-11-22 (D3a) |
| `degradation_order` | **APPROVED** | raw image, inside the sequence's own non-zero mask, before z-score and crop; background stays 0; grid unchanged | RRD DG-04, DG-05 / D-03 |  | Jagadish Sunil Pednekar, 2026-11-12 (B4) |
| `degradation_seed` | **APPROVED** | 64-bit seed = first 8 bytes of SHA-256('brats-degradation-v1\|<case_id>\|<condition_id>') | RRD DG-06 |  | Jagadish Sunil Pednekar, 2026-11-12 (B4) |
| `absent_definition` | **APPROVED** | raw sequence zero-filled; the pipeline's z-score turns an all-zero volume into an all-zero channel, identical to zeroing the normalised channel as in [28] | legacy notebook §8.3; [28] |  | Jagadish Sunil Pednekar, 2026-11-12 (B4) |
| `noise_model` | **APPROVED** | gaussian | RRD DG-03(c); [34] uses additive Gaussian | Rician assumes a noise-free magnitude signal, which BraTS inputs are not; kept as a measured alternative | Jagadish Sunil Pednekar, 2026-11-12 (S7-M) |
| `noise_sigma_x_brain_sd` | **APPROVED** | (0.05, 0.1, 0.2) | draft Table I; [34] | SD = population SD of the sequence's raw brain-mask intensities in that case | Jagadish Sunil Pednekar, 2026-11-21 (S7) |
| `blur_slice_downsample_factor` | **APPROVED** | (2, 3, 4) | draft Table I; implementation.md Week 2 | x3 was added by implementation.md (RRD DG-03(a)) | Jagadish Sunil Pednekar, 2026-11-21 (S7) |
| `blur_axis` | **APPROVED** | 2 | BraTS arrays are LPS; axis 2 = superior-inferior (thick axial slices, [26]) |  | Jagadish Sunil Pednekar, 2026-11-12 (S7-M) |
| `blur_method` | **APPROVED** | masked block averaging of factor slices, linear re-interpolation to the 1 mm grid | docs silent | nnU-Net's low-resolution simulation (nearest down, cubic up) is the alternative | Jagadish Sunil Pednekar, 2026-11-12 (S7-M) |
| `bias_field_peak_swing` | **APPROVED** | (0.3, 0.5, 0.8) | draft Table I; [34] |  | Jagadish Sunil Pednekar, 2026-11-21 (S7) |
| `bias_field_swing_definition` | **APPROVED** | +/- s over the brain, as in [34]: field in [1 - s, 1 + s] | [34]'s corruptions.py (commit 81ab2f2b) rescales its field to [1 - amp, 1 + amp] | our field is a degree-3 polynomial, [34]'s is smoothed noise; the levels mean what [34]'s mean | Jagadish Sunil Pednekar, 2026-11-12 (REG-8) |
| `bias_field_order` | **APPROVED** | 3 | docs silent | polynomial of total degree 1-3, coefficients U(-1, 1) from the condition seed | Jagadish Sunil Pednekar, 2026-11-12 (S7-M) |
| `ghosting_axis` | **APPROVED** | 1 | docs silent | axis 1 = anterior-posterior, a common phase-encoding direction for axial acquisitions | Jagadish Sunil Pednekar, 2026-11-12 (S7-M) |
| `ghosting_period` | **APPROVED** | 4 | TorchIO RandomGhosting num_ghosts default range (4, 10) | every 4th k-space line attenuated: ghosts every N/4 voxels | Jagadish Sunil Pednekar, 2026-11-12 (S7-M) |
| `ghosting_restore_halfwidth` | **APPROVED** | 0 | TorchIO default restores the central k-space plane | the DC line is never attenuated, so each line keeps its mean | Jagadish Sunil Pednekar, 2026-11-12 (S7-M) |
| `ghosting_intensity` | **APPROVED** | (0.133, 0.262, 0.5) | CAL-1 session 1 under OA-60 (PB-139): per level, the median of the 80 bisection solutions (20 training cases x 4 sequences), round(x, 3), by OA-59 P3's rule | rule: per level, the median intensity whose z-space RMS change matches noise at the same level (targets 0.050 / 0.100 / 0.197 measured); 0 of 240 unreachable, strictly increasing; one intensity per level (OA-59 P3), not per sequence; supersedes the 4-case value (0.12, 0.23, 0.45) of 2026-10-17 | Jagadish Sunil Pednekar, 2026-11-21 (S7) |
| `sequence_dropout_p` | **APPROVED** | 0.2 | task brief candidate; draft §III-C range [0.10, 0.25] | with independent draws, only 41% of training samples keep all four sequences | Jagadish Sunil Pednekar, 2026-10-17 (S4) |
| `sequence_dropout_unit` | **APPROVED** | per training sample (one 128^3 patch of one case), independent per modality; if all four are drawn, redraw; channel set to 0 after normalisation; never applied at validation or test | legacy training samples one patch per case per step |  | Jagadish Sunil Pednekar, 2026-10-17 (S4) |
| `m3_includes_swap_and_contrast_absent_aug` | **APPROVED** | True | RRD D-09 (proposed default) |  | Jagadish Sunil Pednekar, 2026-10-17 (S4) |
| `degradation_aug_probability` | **APPROVED** | per training sample of M2 and M3, with probability 0.5 apply exactly one graded degradation (family among noise, blur, bias field and ghosting; level and sequence each uniform) | protocol review 2026-10-17; draft §III-C: per-epoch random level and sequence | Declared design value, not tuned on data (OA-54); implemented by ml.train.degradation_sampler. Graded families only (scope made explicit 2026-10-17, v1.7; the probability 0.5 is unchanged); M3's swap / contrast-absent augmentation has its own probability, m3_swap_contrast_absent_aug_probability. With dropout p = 0.2 and independent draws, about 20.5% x (1 - q) of M3 samples are fully clean, q being that probability; this bears on non-inferiority | Jagadish Sunil Pednekar, 2026-11-12 (S10a) |
| `m3_swap_contrast_absent_aug_probability` | **APPROVED** | 0.09375 | REG-9 (OA-55): q = 3/32 by the equal-exposure rule (stat_m3_audit.v1 section 3); RRD D-09, MR-05 | per M3 training sample, one of swap__t2_flair, swap__t1_t1ce and contrast_absent__t1ce, uniform; how it combines with the graded draw is degradation_combination_rule; 0.1 (v1.6 suggestion) was never adopted | Jagadish Sunil Pednekar, 2026-11-12 (REG-9) |
| `degradation_combination_rule` | **APPROVED** | exclusive | REG-10 (OA-56), option C1 | per M3 training sample one categorical draw: graded with p, structural with q, none with 1 - p - q; graded on the raw sequence zero-padded to the full grid as at test time, then z-score and crop; structural on the normalised channels; sequence dropout (S4) drawn independently last | Jagadish Sunil Pednekar, 2026-11-12 (REG-10) |
| `degradation_training_seed_rule` | **APPROVED** | sample_stream | M3-SAMPLER v1 (OA-57) | each training draw takes a fresh seed from the run's worker-seeded stream (REG-3), so a case seen in two epochs is degraded differently; case_condition (the evaluation seed, one fixed realisation per case and condition) is the rejected alternative | Jagadish Sunil Pednekar, 2026-11-12 (M3-SAMPLER) |
| `training_seeds` | **APPROVED** | (0, 1, 2) | RRD MR-09 (>= 3 seeds for M0 and M3) | M1, M2, B1-B3 use seed 0 | Jagadish Sunil Pednekar, 2026-10-30 (REG-2) |
| `worker_seeding` | **APPROVED** | seed + 1000 x epoch + worker_id | RRD MR-13 | the legacy run reseeded workers identically every epoch | Jagadish Sunil Pednekar, 2026-10-30 (REG-3) |
| `checkpoint_selection` | **APPROVED** | final epoch of the fixed budget for every arm; no early stopping; validation used for monitoring and detector thresholds only | docs silent | a documented departure from the legacy recipe (best proxy-Dice epoch with early-stopping patience 10); draft §III-A carries a dated amendment; it is not the unchanged legacy recipe | Jagadish Sunil Pednekar, 2026-10-17 (S6) |
| `epoch_budget` | **APPROVED** | 30 | RRD MR-10, CP-02; TP-1 version 18 (t = 1,234.0 s per epoch) | identical for every arm and seed; fits R0-B2's N2 = 330 quota-hours with one-GPU evaluation | Jagadish Sunil Pednekar, 2026-10-30 (REG-1) |
| `failed_case_policy` | **APPROVED** | inference error on a case → one retry with identical inputs; if it fails again, every region of that case is assigned the worst value of each metric (Dice 0.0; HD95 374 mm; lesion-wise metrics at the BraTS 2023 penalty for each reference lesion, or Dice 0 and HD95 374 mm where the reference is empty), the case is flagged inference_failed, and it is never dropped; for H3 its detector score is the least confident value; failure counts are reported per arm and condition; "inference error on a case" means a C4 error under systemic_failure_stop_rule; every other error stops the run and is never scored | REG-12 option P1 with F-3 D-A8-a's clause (SFR-1 version 2, text 2a); DD-12, DD-16 | under D-A2-a a second out-of-memory is C2, so the worst-value branch is not reached in this pipeline; it stays defined for any registered widening of C4 | Jagadish Sunil Pednekar, 2026-11-22 (B6-A) |
| `systemic_failure_stop_rule` | **APPROVED** | Errors. Every error in an evaluation run is classified, checked in the order C5, C3, C2, C4, C1, C6; the first class that fits applies.  C5 (external): an interrupt or exit signal, or the session ending by timeout, kill or quota.  C3 (implementation): TypeError, AttributeError, NameError, ImportError, NotImplementedError, AssertionError or SyntaxError, at any stage.  C2 (systemic runtime): at any stage, an accelerator or runtime fault other than out-of-memory (CUDA error, CUBLAS_STATUS, CUDNN_STATUS, device-side assert, illegal memory access, NCCL error, as pinned in code), or a host MemoryError.  C4 (case inference): GPU out-of-memory raised by inference on one case-condition, and nothing else.  C1 (data path): any other error while reading or verifying a case, degrading, preprocessing, or validating or writing the output.  C6 (unclassified): any other error, at any stage.  Retry. A C4 error is retried once with identical inputs after the GPU memory cache is freed. A recovered case-condition is scored as produced and recorded as retried. A second out-of-memory is treated as C2. No other class is retried within the run, and no error of any class is scored.  Stops. The run stops at once on C1, C2, C3, C5 or C6 (T1). After each case-condition, the triggers are checked in the order T4, T3, T2, T5: - T4: the first case-condition ends as a scored C4 failure; - T3: 3 consecutive case-conditions end as scored C4 failures, a success resetting the count; - T2: scored C4 failures exceed 1% of the planned case-conditions; - T5: recovered out-of-memory retries exceed 1% of the planned case-conditions. The triggers count events, never outcomes. This rule scores no C4 failure, so T2, T3 and T4 cannot fire; they apply only if C4 is widened by a register amendment.  Incomplete runs. A stopped run is FAILED. Its stop record and partial rows are written sealed, as a verified pair whose manifest says STOPPED: - the stop record holds class, trigger, stage, case index and condition, exception type, the masked message and its SHA-256, counts, and the determinism and compute fields; - they go in incomplete/, never in per_case/ or detectors/; - they are never analysed, and the results reader refuses any STOPPED manifest; - on a confirmatory run they stay unread, and are opened only under a recorded owner decision limited to diagnosing the failure; - nothing is deleted.  Repeats. A stopped run is repeated at most once under retry_policy: - it starts from its first case; - it uses the same checkpoint, seed, conditions, case list and settings, a new run_id that cites it, and a new output path; - it is never resumed, and never merged with the stopped run; - a repeat on different code needs an owner act naming the code snapshot hash, and is reported as a deviation; - if the repeat stops, there is no further repeat until the owner decides.  Holds. After a C3 or C6 stop, every run completed in the same session with the same code snapshot is held, unanalysed. It is released by an owner act after a recorded review showing the defective code could not have run in it; otherwise it is invalidated by an owner act and repeated once on the corrected code. | SFR-1 version 2 (decision_briefs/F3_systemic_inference_failure_2026-11-08/, fa411f47…), F-3 D-A1-a to D-A8-a; DD-12, DD-16 | implemented by ml.eval.failure_policy and the stop handling of ml.eval.evaluate and ml.eval.evaluate_group | Jagadish Sunil Pednekar, 2026-11-22 (B6-A) |
| `run_invalidation_criteria` | **APPROVED** | INVALIDATED if: non-finite loss; config or split hash differs from the approved manifest; test data read during training or selection; checkpoint SHA mismatch; undocumented resume | docs silent | invalidated runs are kept and reported, never deleted | Jagadish Sunil Pednekar, 2026-10-30 (REG-5a) |
| `retry_policy` | **APPROVED** | a failed run may be repeated once with the same seed and config under a new run_id that cites the failed one; both are reported | docs silent |  | Jagadish Sunil Pednekar, 2026-10-30 (REG-5b) |
| `compute_logging` | **APPROVED** | per-epoch wall-clock, GPU model, peak memory; per-case inference time; TTA and ensemble cost | RRD CP-01, CP-05, EV-11 |  | Jagadish Sunil Pednekar, 2026-10-30 (REG-5c) |
| `artifact_retention` | **APPROVED** | keep every reported and final checkpoint, configs, logs, per-case CSVs and detector outputs outside git with a SHA-256 manifest until publication plus review | RRD RP-05, RP-12 |  | Jagadish Sunil Pednekar, 2026-10-30 (REG-5d) |
| `training_recipe` | **APPROVED** | the legacy recipe as ported in ml/train/recipe.py and ml/train/loss.py at commit 36eee62: recipe.as_dict() as canonical JSON (json.dumps(sort_keys=True, default=str)) with SHA-256 d5afd0b2b16944fe744ef477099cce6ebc1edd1484779f49eba4c4a67fae5a6b, transcribed from the Kaggle export config.json with SHA-256 00bb8dcd491a8588e21bde671a9b3518870ae04078f73f9b78e989d1422f88c3; architecture compatibility fingerprint af663316e8bd; 18,774,756 parameters; loss = unweighted cross-entropy + mean foreground soft-Dice (eps 1e-6); identical for every arm (RRD MR-10); excluding the epoch count (epoch_budget) and early stopping (replaced by S6) | legacy config.json; draft §III-A; RRD MR-10 | REG-6; enforced in the training gate by CODE-2 version 3 | Jagadish Sunil Pednekar, 2026-10-30 (REG-6) |
| `qualitative_example_rule` | **APPROVED** | predefined percentiles (best / median / worst), fixed before viewing results | RRD DL-04; EVAL-1 Q8, adopted in DD-12 | operational reading (DD-20): for the model and condition of a figure, best / median / worst are the cases at the maximum, the lower median and the minimum of the case-level mean Dice over WT, TC and ET; ties are broken by the SHA-256 of the case ID; code selects them from the per-case table before any image is viewed | Jagadish Sunil Pednekar, 2026-11-22 (B6-A) |
<!-- END PARAMETER REGISTER -->

---

## 16. Decision table

Rows marked **APPROVED** were approved by Jagadish Sunil Pednekar, each as its own owner act, on the date its row or §15 shows: 2026-10-17; the REG decisions, 2026-10-30; SH-1, 2026-11-08; the M3 decisions, 2026-11-12 and 2026-11-21; and G1-EVAL-A, 2026-11-22. Nothing is FROZEN. Any row not marked APPROVED stays a proposal. Register keys from §15 are in backticks, and every one of the 102 parameters appears in exactly one group (a test checks this). No key is UNRESOLVED; the two bootstrap keys (B3) remain PROPOSED until T-1.

### 16.1 Decided, or ready for decision

The evidence available now is sufficient. Approved rows record the approver. Only B3's two bootstrap keys remain proposals (G1-EVAL-B, after T-1).

| ID | Status | Recommended value or definition | Evidence and rationale | Main alternative (trade-off) | Dependencies | Approved by / date |
|---|---|---|---|---|---|---|
| **S1** Failure-risk score (§5 B) | **APPROVED** | risk = 1 − min(ET Dice, TC Dice); AURC most-confident-first, ties block-averaged; selective Dice = mean min(ET, TC) among retained cases · `detection_case_quality`, `aurc_ordering`, `primary_detection_metric`, `selective_dice_coverages` | a case fails at t exactly when risk > 1 − t (tested), so AURC and AUROC share one target; not a calibrated probability | 1 − mean(ET, TC) (smoother, but can rank a failure below a non-failure) | none | Jagadish Sunil Pednekar, 2026-10-17 |
| **REG-6** Training recipe (draft §III-A) | **APPROVED** | the legacy recipe as ported at commit 36eee62; recipe.as_dict() canonical-JSON SHA-256 d5afd0b2b16944fe744ef477099cce6ebc1edd1484779f49eba4c4a67fae5a6b · `training_recipe` | REG-6; transcribed from the Kaggle export config.json (00bb8dcd…) | — | AR-01-A; enforced by CODE-2 v3 | Jagadish Sunil Pednekar, 2026-10-30 |
| **S2** H1 scope (§1) | **APPROVED** | H1 limited to single-sequence degradations (absent + level 3 of each graded family); the two swaps and contrast-absent analysed separately as tier-2 per-condition tests · `h1_decision_rule` | a swap changes two sequences and cannot enter a one-sequence contrast | add a separate tier-1 swap test (more multiplicity) | the draft's H1 wording must then be narrowed | Jagadish Sunil Pednekar, 2026-10-17 |
| **S4** Sequence dropout (§5 H) | **APPROVED** | p = 0.2 per sequence per training sample, redraw if all four dropped, never at validation or test; M3 also gets swap and contrast-absent augmentation · `sequence_dropout_p`, `sequence_dropout_unit`, `m3_includes_swap_and_contrast_absent_aug` | within the draft's 0.10–0.25 range; 41% of samples keep all four sequences | p = 0.1 (66% complete; less non-inferiority risk, weaker robustness signal) | S10 (combined clean fraction) | Jagadish Sunil Pednekar, 2026-10-17 |
| **S5** Hypotheses and families (§5 K) | **APPROVED** | tier 1: H1 Holm over 3 regions; H2 intersection–union of non-inferiority × 3 and worst-decile gain × 3; H3 Holm over 2 detector contrasts. Tier 2: 69-test Holm family per contrast. 32 exploratory conditions; failure at t = 0.5 (0.3 / 0.7 sensitivity); AUROC needs ≥ 10 positives · `holm_family`, `exploratory_conditions`, `h2_decision_rule`, `h3_decision_rule`, `failure_threshold`, `failure_threshold_sensitivity`, `empty_et_failure_rule`, `auroc_min_positives`, `detection_condition_subset`, `tail_threshold` | 23 primary and 32 exploratory conditions fixed in code; families fixed before any result (freeze gate) | v1 (69-test families as primary; did not correct the tests that decide H1–H3) | S2 | Jagadish Sunil Pednekar, 2026-10-17 |
| **S6** Checkpoint selection (§6.4) | **APPROVED** | final epoch of the fixed budget, every arm · `checkpoint_selection` | the legacy run never stopped early (30 / 30 epochs; best epoch 28 was 0.0065 above final on a noisy proxy); keeps validation clean for thresholds; identical exposure for all arms. **A change from the documented patience-10 legacy recipe**, to be logged | keep the legacy best-proxy rule (patience 10) on the 151 (recipe-faithful; selection noise; validation double use) | D2 (budget) | Jagadish Sunil Pednekar, 2026-10-17 |
| **S8** Lesion-wise metrics (§5 J) | **APPROVED** | official BraTS 2023 definition, metrics.py commit a8c4f77, labels 4 → 3 for the reference implementation · `lesion_wise_definition` | definition read from the code at commit a8c4f77 (2026-10-17): 26-connected components, 3× 18-connected dilation, any-overlap many-to-one matching against the dilated lesion, lesions ≤ 50 mm³ excluded, missed and false-positive lesions score 374. v1.7 implementation compared with the official code on synthetic volumes: Dice and counts agree; HD95 agrees only with the official per-lesion distance (§5 J) | one-to-one matching (not equivalent; breaks comparability with BraTS) | S8a (per-lesion HD95 distance, approved); reporting condition satisfied 2026-10-17 on synthetic volumes (§5 J.2, v1.10) | Jagadish Sunil Pednekar, 2026-10-17 |
| **S8a** Per-lesion HD95 distance (§5 J.1) | **APPROVED** (proposed v1.8) | official BraTS 2023 area-weighted distance for lesion-wise HD95 only; whole-region HD95 keeps S12 · `lesion_wise_hd95_distance` | only the official distance reproduces official lesion-wise values (exact on synthetic volumes). With the S12 distance, per-lesion gaps at 1 mm isotropic were median 0.25 mm, maximum 2.0 mm | S12 distance everywhere (one convention; lesion-wise HD95 then differs from BraTS) | S8, S12; vendored area-weighted distance (Apache-2.0), done in v1.9 | Jagadish Sunil Pednekar, 2026-10-17 |
| **S9** Non-inferiority (§5 E) | **APPROVED** | difference = M3 − M0 per patient, seed-averaged, in Dice points; margin 1.0 point; non-inferior only if the lower bound of the two-sided 95% percentile-bootstrap CI of the mean difference is > −1.0, per region; a CI crossing it = inconclusive · `non_inferiority_estimator`, `non_inferiority_margin_points` | implemented and tested, including direction and the three-way conclusion. Clarification S9-C1 (2026-11-22): seed-averaged = over the valid seeds both arms share (SH-1); no valid shared seed → not estimable; estimator, margin and stream unchanged | Hodges–Lehmann with a bootstrap CI | none | Jagadish Sunil Pednekar, 2026-10-17 |
| **SH-1** Seed handling (§10.6) | **APPROVED** | valid seed = a COMPLETED, non-invalidated confirmatory checkpoint (REG-5a, REG-5b; a completed same-seed retry restores it; a failed attempt is never analysed); per-case values averaged only over the valid seeds both arms of a contrast share (seed 0 for M3 − M1); a within-arm contrast uses all of the arm's valid seeds; no valid shared seed → the confirmatory contrast is not estimable (no unmatched substitution, no performance-based seed selection, no adaptive fallback, no unmatched-seed sensitivity comparison in its place); an all-seed version only as a labelled sensitivity analysis that never substitutes for or obscures the confirmatory result; seed SD per arm · `seed_handling` | averaging unequal seed sets lifts the averaged arm's tail statistics (stat_m3_audit.v1.md F-1; synthetic, identical arms, n = 250: +0.57 points at per-case seed SD 0.04) | average every seed of each arm (biased when seed sets differ) | REG-2, REG-5a, REG-5b | Jagadish Sunil Pednekar, 2026-11-08 |
| **S12** HD95 (§5 A) | **APPROVED** | exactly one mask empty → 374 mm; both empty → 0; otherwise the real surface-to-surface distance (never 374) · `hd95_*` | a **study convention** from BraTS ([51]), not a universal definition of HD95; dominates means, so the median and the count of 374-valued cases are always reported; tested | exclude empty cases (hides failures); area-weighted percentile (new dependency) | none | Jagadish Sunil Pednekar, 2026-10-17 |
| **S13** Confirmatory cohort and exposure (§4.4; cohort proposal) | **APPROVED** | primary: outcome-unseen internal confirmatory hold-out of 250 from the 994 eligible cases (pool `d3ee3e82…`); secondary: BraTS-Africa gliomas, analysed separately (conditional); legacy 250 permanently exploratory; exposure rule X1–X3 excludes 7 cases · `confirmatory_test_cohort`, `exposure_rule`, `exposure_excluded_cases`, `holdout_eligibility`, `holdout_algorithm`, `locked_test_set`, `legacy_250_role`, `validation_split`, `grid_subset`, `legacy_split_algorithm` | exposure audit (proposal §2); partition algorithm and integrity checks tested; lists drawn ID-only and the locked list switched on 2026-10-17 (§4.2, v1.11); residual unrecorded exposure disclosed | stricter exclusion (also the 14 display-only cases, or the UCSF overlap); legacy 250 as confirmatory (not defensible) | D1 seeds; locked-list switch done 2026-10-17 (16.4) | Jagadish Sunil Pednekar, 2026-10-17 |
| **S10** Training-time degradation probabilities | **APPROVED** (S10a, REG-9, REG-10, M3-SAMPLER; Jagadish Sunil Pednekar, 2026-11-12) | graded families (M2, M3): per sample, with probability 0.5 apply exactly one of noise, blur, bias field or ghosting (level and sequence uniform) · `degradation_aug_probability`. M3 swap / contrast-absent: q = 3/32 · `m3_swap_contrast_absent_aug_probability`. Combination C1, one categorical draw, dropout last · `degradation_combination_rule`. Training seeds from the worker stream · `degradation_training_seed_rule` | conventional scale (nnU-Net applies each intensity transform at 0.15–0.25 per sample); q by the equal-exposure rule (stat_m3_audit.v1) | graded p = 0.33; independent draws; case_condition seeding | S4, S7, B4 | OA-54 to OA-57; register under G1-M3 |
| **S11** Entropy signal and band (§9) | **APPROVED** (G1-EVAL-A), Jagadish Sunil Pednekar, 2026-11-22 | mean voxel entropy of the scored model's identity softmax inside its predicted WT, band 0; inside the brain mask when the predicted WT is empty · `entropy_band_voxels`, `entropy_signal` | boundary uncertainty scales with tumour size [31]; [33] masks the boundary | 2 or 3 voxels (as drafted) | none | G1-EVAL-A |
| **DG-10** Sequence-subset conditions (exploratory) | **APPROVED** (G1-EVAL-A), Jagadish Sunil Pednekar, 2026-11-22 | the 10 subsets of 2 or 3 zero-filled sequences not in the grid, for M0 seed 0 and M3 seed 0 on all hold-out patients; outside every Holm family, no tests, no superiority claim on absent modalities · `dg10_sequence_subsets` | EVAL-1 Q6 (DG-10), adopted in DD-12 (Set B) | not running them | S13; the absent definition is B4's | G1-EVAL-A |
| **D1** Seeds | **APPROVED** | `holdout_seed` 20261017, `validation_split_seed` 20261018, `grid_subset_seed` 20261019; declared by the reviewer before any list exists; never redrawn · `holdout_seed`, `validation_split_seed`, `grid_subset_seed` | — | — | S13 | Jagadish Sunil Pednekar, 2026-10-17 |
| **D3b** Artifact retention (§13) | **APPROVED**: artifact retention (REG-5d), Jagadish Sunil Pednekar, 2026-10-30; case-list retention **APPROVED** (G1-EVAL-A), Jagadish Sunil Pednekar, 2026-11-22 | keep reported and final checkpoints, configs, logs, per-case CSVs and detector outputs outside git with SHA-256 manifests until publication plus review; case lists by hash · `artifact_retention`, `case_list_retention` | — | commit more artifacts (licence-dependent) | D3a | REG-5d; G1-EVAL-A |

### 16.2 Needs more evidence before approval

| ID | Status | Recommended | Evidence still needed | Alternative | Dependencies |
|---|---|---|---|---|---|
| **S3** TTA (§5 I) | **APPROVED** (G1-EVAL-A), Jagadish Sunil Pednekar, 2026-11-22 | 8 fixed passes {identity, sagittal flip} × {none, γ 0.8, γ 1.25, +0.1 shift}, or 4, {identity, sagittal flip} × {none, γ 0.8}, if the budget rule requires it at E2; identity pass = segmentation; disagreement = 1 − mean pairwise Dice, maximum over ET and TC; TC-volume CV (secondary); 3-seed ensemble · `tta_passes`, `tta_transforms`, `tta_disagreement`, `tta_volume_signal`, `ensemble_size`, `evaluation_budget_rule` | single-pass inference time measured at E2 on validation cases only | — | E2 timing | G1-EVAL-A |
| **S7** Corruption severity (§7.3) | **APPROVED** (S7 levels: Jagadish Sunil Pednekar, 2026-11-21; S7-M mechanics and REG-8 definition: Jagadish Sunil Pednekar, 2026-11-12) | keep the documented levels (noise 0.05 / 0.10 / 0.20; blur ×2 / ×3 / ×4; bias ±0.3 / ±0.5 / ±0.8) and report measured severity per condition; ghosting 0.133 / 0.262 / 0.5 from CAL-1 by OA-59 P3's rule · `noise_*`, `blur_*`, `bias_field_*`, `ghosting_*` | CAL-1 (PB-139) and CAL-1B (PB-144) on 20 training cases; the second reviewer's PASS (PB-146); [34]'s code for the ±s reading | recalibrate all families to common severity targets (rejected, OA-59 P7) | S13 partition; REG-8 | OA-52, OA-53, OA-59; S7-LEVELS v1; register under G1-M3 |

### 16.3 Blocked by access, licensing or timing

| ID | Status | What is needed | Register keys |
|---|---|---|---|
| **D2** Epoch budget | **APPROVED** (REG-1), Jagadish Sunil Pednekar, 2026-10-30: 30 epochs | timing pilot on training and validation data only; the same budget for every arm, B1's declared | `epoch_budget` |
| **D3a** Licensing and external cohort | **APPROVED** (G1-EVAL-A), Jagadish Sunil Pednekar, 2026-11-22; external evaluation still needs its own data-use act | split lists not committed (hashes and algorithm only); external count by the registered rule; BraTS-Africa as the external cohort, conditional on its data use · `split_csv_commit`, `external_case_count`, `external_cohort` |

### 16.4 Mechanical implementation (no scientific judgement)

Confirm as a bundle. The items below are code tasks, not choices.

| ID | Items | Register keys | Status |
|---|---|---|---|
| **B1** Access control | guard on case IDs; freeze gate; every case-data reader calls the guard; switch the locked list to the hold-out right after drawing | `test_access_control`, `freeze_tag` | **APPROVED**: `test_access_control` (REG-4), Jagadish Sunil Pednekar, 2026-10-30; freeze tag **APPROVED** (G1-EVAL-A), Jagadish Sunil Pednekar, 2026-11-22 |
| **B1a** Hold-out lock | the drawn hold-out's (n, SHA-256), pinned in `ml/eval/runs.py` and checked by the guard and the freeze manifest; the interim legacy-250 hash until 2026-10-17 | `locked_test_list` | **APPROVED** (Jagadish Sunil Pednekar, 2026-10-17; split from B1 in v1.12) |
| **B2** Metric plumbing | regions, label conventions, Dice empty rules, unreported metrics (voxel-level specificity; pooled-voxel Dice), unit of analysis | `regions`, `label_conventions`, `dice_empty_rule`, `not_reported`, `unit_of_analysis` | **APPROVED** (G1-EVAL-A), Jagadish Sunil Pednekar, 2026-11-22 |
| **B3** Statistics mechanics | bootstrap, p-value, Wilcoxon zeros, Hodges–Lehmann, worst decile, validation-only thresholds (seed handling: row SH-1) | `bootstrap_*`, `pvalue_*`, `inference_min_patients`, `wilcoxon_zero_method`, `hl_ci`, `worst_decile_definition`, `detector_threshold_fit_split` | **APPROVED** (G1-EVAL-A), Jagadish Sunil Pednekar, 2026-11-22, except the two bootstrap keys (G1-EVAL-B, after T-1) |
| **B4** Degradation implementation | order (raw, in-mask, before z-score), per-condition seed, absent definition | `degradation_order`, `degradation_seed`, `absent_definition` | **APPROVED** (B4, OA-51; register under G1-M3), Jagadish Sunil Pednekar, 2026-11-12 |
| **B5** Training hygiene | seeds 0 / 1 / 2; worker seed includes the epoch | `training_seeds`, `worker_seeding` | **APPROVED** (REG-2, REG-3), Jagadish Sunil Pednekar, 2026-10-30 |
| **B6** Run policies | failed case (P1, with SFR-1's clause), systemic failure, invalidation, retry, compute logging, qualitative-example rule | `failed_case_policy`, `systemic_failure_stop_rule`, `run_invalidation_criteria`, `retry_policy`, `compute_logging`, `qualitative_example_rule` | **APPROVED**: invalidation (REG-5a), retry (REG-5b) and compute logging (REG-5c), Jagadish Sunil Pednekar, 2026-10-30; the rest **APPROVED** (G1-EVAL-A), Jagadish Sunil Pednekar, 2026-11-22 |
| **B7** Still to implement | detectors; tier-1 pooled statistics; training port; the evaluation script that writes lesion-wise columns. The lesion-wise metric, the S8a distance, the per-case columns, their validation and the reporting guard were done in v1.9 (§5 J.2; `confirmatory_pipeline_checklist.md` item 11) | (S8, S3, S5) | — |
