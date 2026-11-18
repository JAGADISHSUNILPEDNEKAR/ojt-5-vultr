# Item 20G — Engineering audit: preprocessing eligibility, evaluation access, backend failures

**Status:** engineering audit, 2026-11-18, working tree on commit `ec9faca` plus
uncommitted 20A–20G work. Nothing is committed.

> **Synthetic tests do not establish external or clinical validity.** Everything
> here was tested on synthetic DICOM, synthetic provenance documents and
> synthetic BraTS-style identifiers (`BraTS2021_9xxxx`, outside the real pool).
> They show that refusals are specific and that the access and eligibility
> boundaries are enforced. They say nothing about how the pipeline behaves on
> real scanners, sites or patients.

**Not done (boundaries held):**
- no patient-data download;
- no external contact or application;
- no EGD processing;
- no real crosswalk;
- no locked hold-out image or mask read;
- no SRI24 registration or skull stripping activated;
- no change to approved hypotheses, endpoints, seeds or thresholds;
- no Item 21 / 22 work;
- no commit.

---

## 1. Baseline (recorded before changes)

- `git log -1`: `ec9faca`.
- Uncommitted at start: `ml/eval/runs.py` (M); untracked `ml/eval/idmap.py`,
  `tests/test_access_guard_external_ids.py`,
  `backend/tests/test_dicom_item20f_preflight.py`, and six `docs/dicom_*`
  reports. All were preserved.

## 2. F-1: preprocessing-provenance eligibility contract

**Implementation.**
- New module `backend/app/dicom/eligibility.py`. `pipeline.inference_eligible()`
  now delegates to it.
- `problems(document)` returns machine-readable reasons; an empty list is the
  only eligible state. The pipeline records the list in every provenance
  document as `eligibility_problems`, for audit.

**What a document needs to be eligible** (each item maps to a reason code):

| Requirement | Reason code(s) when unmet |
|---|---|
| Document status `preprocessed` (no profile produces it today) and no document `reason_code` | `document_status_not_preprocessed`, `document_carries_reason_code` |
| Profile and version; `pipeline_order` equal to the 11 mandatory stages; a parseable `finished_at` (execution record) | `profile_missing`, `pipeline_order_mismatch`, `execution_timestamp_missing` |
| Every mandatory stage present **exactly once**, in order, with no unknown stages | `stage_missing:<s>`, `stage_repeated:<s>`, `stage_order_mismatch`, `unknown_stage` |
| Every stage `passed`; a passed stage carries no `reason_code`; a failed stage carries one | `stage_not_passed:<s>`, `passed_stage_carries_reason_code:<s>`, `failed_stage_without_reason:<s>` |
| Software: a non-empty `{tool: version}` map; a valid tool name; a **concrete version** (starts with a digit; `unknown`, `n/a`, `latest`, `dev`, empty and null are refused; nothing is ever filled in) | `software_missing:<s>`, `software_tool_name_invalid:<s>`, `software_version_missing_or_invalid:<s>` |
| A non-empty parameter record with no null values | `parameters_missing:<s>`, `parameter_value_null:<s>` |
| Input and output provenance: non-empty lists of SHA-256 | `io_provenance_missing:<s>`, `io_provenance_invalid:<s>:<side>` |
| Geometry (orientation, resampling, grid, registration and extraction stages): LPS, 3-D shape, positive spacing; 1 mm from resampling on; SRI24 reference space and 240×240×155 for the registration and extraction stages | `geometry_*:<s>` |
| SRI24 transform: transform, atlas checksums; declared transform direction and matrix frame (the 20C-2 RAS lesson) | `transform_checksum_missing`, `atlas_checksum_missing`, `transform_direction_missing`, `matrix_frame_missing` |
| Skull-strip mask checksum | `mask_checksum_missing:skull_stripping` |
| Source series: exactly the four slots T1, T1ce, T2 and FLAIR, each a distinct series present in the instance list; every source instance hashed | `source_series_slots_incomplete`, `source_series_slots_invalid`, `source_series_not_in_instances`, `source_instance_checksums_missing` |
| Input similarity run on the prepared inputs, not relabelled as a pass | `input_similarity_not_usable` |

**Repeated jobs (service layer).**
- `case_blocks_inference` used to unblock inference if **any** run row was
  flagged eligible.
- It now uses only the **latest** attempt.
- The study stays blocked when:
  - an earlier eligible run is followed by a later failure;
  - two runs share the latest attempt number (contradictory);
  - there are no runs;
  - the stored provenance can't be read;
  - the stored flag is set but the provenance fails the contract (the flag is
    no longer trusted on its own).
- NIfTI cases have no DICOM study and are unchanged (tested).

**DICOM inference stays disabled.** `clinical-dicom-v1` still reports SRI24 and
skull stripping as `unavailable`, so every study has ≥ 20 eligibility problems.
The service-level override in `app/dicom/service.py` that forces
`inference_eligible = False` is unchanged.

**Evidence.**
- `backend/tests/test_dicom_item20g_eligibility.py`: a positive control (a
  complete synthetic document passes, at both the function and the service
  level) and every failure mode above (§7).
- Two earlier positive controls that a minimal forged document passed now
  correctly fail. They were updated to use the complete synthetic document,
  and every original negative assertion is kept:
  `test_dicom_pipeline.py::test_eligibility_requires_real_artifacts` and
  `test_dicom_item20f_preflight.py::_forged_complete`.

## 3. F-2: access-boundary audit (repository-wide)

A search for `nib.load`, `nibabel.load`, `get_fdata`, `.dataobj` and
`sitk.ReadImage` across all Python outside virtual environments found readers in
`ml/`, `backend/scripts/`, `backend/app/`, `training/grade/`,
`tests/official/` and the test suites.

| Utility | What it reads | Patient-derived NIfTI? | Can reach training / validation / hold-out? | Activity | Bypass before 20G? | Action |
|---|---|---|---|---|---|---|
| `backend/scripts/notebook_parity_check.py` | One real case via `--case-dir`, or a synthetic phantom | Yes, with `--case-dir` | Yes: any directory, including a hold-out case | **Runs the segmentation model**, a prediction (exposure rule X1 territory) | **Yes**, unguarded | **Guarded.** The real-case path calls `check_case_access` on the directory name before any read. Non-BraTS names are refused (no crosswalk). Synthetic mode is unchanged |
| `backend/scripts/build_input_domain_reference.py` | Every `BraTS2021_*` folder plus BraTS-SSA files under `--studies` | Yes | Yes: whatever folders are present | Data inspection (intensity statistics); no prediction | Yes, unguarded | **Guarded** for the BraTS 2021 cases before any read. BraTS-SSA files cannot be mapped to BraTS 2021 and are documented below |
| `backend/scripts/build_slot_plausibility_reference.py` | `BraTS2021_*` folders plus BraTS-SSA and BraTS-GLI files | Yes | Yes, as above | Data inspection (slot-relation margins); no prediction | Yes, unguarded | **Guarded** for the BraTS 2021 cases. SSA and GLI are documented below |
| `backend/scripts/notebook_reference.py` | Only paths handed to it | Only through its caller | Only through its caller | Library (notebook transcription), no entry point | Only if called directly | **Isolated and documented.** A test asserts that its only importer is the guarded parity check |
| `backend/scripts/_case_access.py` (new) | Nothing | — | — | The guard helper; logs counts and hashes outside the repository | — | — |
| `ml/train/data.py`, `ml/train/run.py`, `ml/eval/evaluate.py`, `ml/augment/calibration.py` | BraTS training, validation and evaluation cases | Yes | Yes, by design | Training, validation, confirmatory evaluation, calibration | No (20E) | Already guarded (`GuardedCaseSource` / `check_case_access`; external IDs refused) |
| `training/grade/*` | UCSF-PDGM NIfTI (WHO-grade task) | Yes | UCSF-PDGM patients overlap the BraTS 2021 hold-out (58 locked cases are UCSF-PDGM, 20D) | Grade-model training and preprocessing. A **different modelling task**; no segmentation prediction | Outside the guard's scope | **Documented, not changed.** The approved exposure rule's N2 clause says hold-out cases are **not** excluded for "images or reference masks used by a different modelling task". The BraTS guard would refuse every UCSF-PDGM ID and break an approved pipeline. Owner decision if a stricter rule is wanted |
| `backend/app/**` (inference, validation, correction, job queue) | Studies uploaded by a user | User-supplied | Only if a user uploads such a case | Application runtime | Outside the guard's scope | **Documented residual.** The guard cannot see an uploaded study's identity; `prereg_v1.md` §11 already limits the guard to code paths that call it |
| `tests/official/check_lesionwise_brats2023.py` | Synthetic label volumes it generates | No | No | Metric cross-check | — | None needed |

**Unmapped domains read by the reference builders.**
- *BraTS-SSA:* the files read are the locally viewed SSA cases already excluded
  from the reserved external cohort (`protocol.py:external_cohort`).
- *BraTS-GLI 2024 post-treatment:* patient overlap with BraTS 2021 is
  **unknown**.
- In both cases the reads produce statistics only, never predictions. Adding
  more files to `--studies` would extend these reads, so a strict owner rule may
  be wanted. **Recommendation:** run these builders only on the documented local
  set.

**Regression tests** (`tests/test_script_access_boundaries.py`, 10 tests):
- a static check that every `backend/scripts` file reading case data calls a
  guard, unless it is the documented library;
- the library has only one importer;
- the parity check refuses a locked case, a BraTS 2023 GLI name and an
  unrelated external ID, before any image read (reads are intercepted);
- both builders refuse a folder set containing a locked case before any read;
- both builders proceed only after an `allowed_disjoint` decision, which is
  logged without IDs;
- a missing locked-list configuration refuses.

**Against the original scripts, 9 of the 10 fail.** The one exception is the
importer check, which was already true.

## 4. The five backend failures: verified, and the 20F explanation corrected

**20F said** the failures came from "the local environment disables the relevant
features". **That was wrong.**

- The suite's own autouse fixture, `tests/conftest.py::_explicit_mock_inference`
  (added 2026-11-14 in commits `69d18d3` / `e043645` to stop a developer `.env`
  leaking into tests), sets `CLASSIFIER_ENABLED=false` and
  `WHO_GRADE_ENABLED=false` for every test.
- The five tests check **enabled-feature** behaviour but relied on the production
  default (`Settings.classifier_enabled = True`, `who_grade_enabled = True` in
  `app/core/config.py`) instead of enabling the feature themselves.
- The failure is deterministic on any machine, is independent of the developer
  `.env` (which sets both to `true`), and is unrelated to checkpoint
  availability. The tests also fail when run alone.

| # | Test | Flag | Expects | Default suite (disabled by conftest) | Feature enabled (synthetic / junk checkpoints) | Disabled-feature counterpart |
|---|---|---|---|---|---|---|
| 1 | `test_classification_api.py::test_an_unloadable_classifier_checkpoint_does_not_prevent_startup` | `CLASSIFIER_ENABLED` | an enabled classifier whose checkpoint "could not be loaded" | FAILED ("switched off on this server") | **PASSED** (junk bytes as checkpoint) | `test_disabling_the_classifier_yields_the_unavailable_service`: PASSED |
| 2 | `test_who_grade_factory.py::test_the_grade_model_is_off_unless_three_checkpoints_are_configured` | `WHO_GRADE_ENABLED` | an enabled feature with no checkpoints → "No WHO CNS grade model is registered" | FAILED | **PASSED** | `test_disabling_the_feature_yields_an_unavailable_service`: PASSED |
| 3 | `…::test_a_configured_but_absent_checkpoint_yields_unavailable_not_a_crash` | `WHO_GRADE_ENABLED` | an enabled feature, missing paths → "not present" | FAILED | **PASSED** (temporary paths) | as above |
| 4 | `…::test_a_checkpoint_whose_hash_is_not_the_lock_yields_unavailable` | `WHO_GRADE_ENABLED` | an enabled feature, synthetic weights at the right paths → refused by the hash lock ("could not be loaded") | FAILED | **PASSED** (synthetic checkpoints) | as above |
| 5 | `…::test_the_settings_expose_the_seeds_as_configuration` | `WHO_GRADE_ENABLED` | `who_grade_registered is True` when all three are configured | FAILED | **PASSED** | as above |

**Fix (tests only).**
- `test_who_grade_factory.settings()` now sets `who_grade_enabled=True` in its
  base. Disabled behaviour is still tested by overriding it to `False`.
- The classifier test sets `CLASSIFIER_ENABLED=true` with `monkeypatch`.
- No production default, no assertion and no conftest isolation was changed.
- Both files: 32 of 32 pass.

**Unavailable-checkpoint cases (distinct from failures).**
- 3 skipped: `test_real_checkpoint.py` needs `BRATS_CANDIDATE_CHECKPOINT`.
- 6 skipped: Postgres or Redis test URLs are not set (Item 19 integration).

## 5. DICOM refusal and provenance contract (synthetic)

| Scenario | Machine reason | User-facing explanation | Test |
|---|---|---|---|
| Missing modality | `ambiguous_modality` → after a reader confirms three slots, `missing_required_modality` | `detail` text in the provenance document | 20F preflight tests |
| Ambiguous modality | `ambiguous_modality`, `awaiting_review` | as above | `test_two_t1_series_wait_for_a_reader` |
| Registration failure | `stage_not_passed:sri24_registration` (eligibility); the pipeline records `missing_required_training_contract_parameter` while the stage is unavailable | "SRI24 registration and skull stripping cannot be reproduced… refused before inference." | 20G parametrised failed-stage tests |
| Skull-stripping failure | `stage_not_passed:skull_stripping` | as above | 20G |
| Missing software version | `software_version_missing_or_invalid:<stage>` | recorded in `eligibility_problems` | 20G (33 parametrised cases) |
| Missing source-series references | `source_series_*` | as above | 20G |
| Incomplete transform provenance | `transform_checksum_missing`, `atlas_checksum_missing`, `transform_direction_missing`, `matrix_frame_missing` | as above | 20G |
| Input-domain failure / not run | `input_similarity_not_usable` | similarity `detail` | 20G; `test_dicom_similarity.py` |
| Queue retry and idempotency | the latest attempt governs; a repeated attempt is contradictory and blocked; no double run | — | 20G service tests; `test_item19_queue.py`; `test_dicom_api.py` recovery tests |

Every refused document carries a `reason_code`, a `detail` string and the
de-duplicated `eligibility_problems` list (tested). No refused or partial study
can reach inference: the contract fails, and the service override still forces
`False`.

## 6. Security and privacy assessment

- **Identifiers.** None in the new or changed files: only synthetic IDs, checked
  by regex. Access logs hold counts and hashes only; a test asserts no
  `brats2021` text in script logs. Script logs go outside the repository
  (`$PAPER_ACCESS_LOG_DIR` → `$PAPER_RESULTS_ROOT/access_logs` →
  `~/.ojt5_access_logs`).
- **Locked hold-out.**
  - The list was read only through `LockedCaseList.load()` to verify its pin:
    250 IDs, SHA unchanged, file last modified 2026-10-17. No hold-out image or
    mask was opened.
  - Script tests intercept every image read.
- **Weakening check.**
  - Nothing that previously refused now allows.
  - Two positive controls changed from "minimal forged document is eligible" to
    "is **not** eligible", which is stricter.
  - The service went from "any run eligible" to "latest run eligible and
    re-verified", also stricter.
- **New run-time requirement.** The three guarded scripts now need a configured
  locked list to run on real cases, intentionally (fail-closed).

## 7. Test commands and results

From the repository root unless noted. `-p no:cacheprovider`; for the backend,
`-W ignore -rA` with per-test outcomes counted, because the summary line is
suppressed in this environment. `ERROR app.…` lines in that output are captured
application logs, not test errors.

| Command | Result |
|---|---|
| `.venv/bin/python -m pytest tests/test_script_access_boundaries.py -q` | 10 passed (9 fail against the original scripts) |
| `PAPER_RESULTS_ROOT=… .venv/bin/python -m pytest tests -q` (full ML suite, real locked list) | **508 passed**, 0 failed |
| `.venv/bin/python -m pytest tests -q` (full ML suite, no locked list) | 503 passed, 5 skipped |
| `cd backend; ../.venv/bin/python -m pytest` on the 10 DICOM, eligibility, grade and classifier files | 210 passed, 0 failed |
| `cd backend; ../.venv/bin/python -m pytest tests` (full backend) | **1,834 passed, 0 failed, 9 skipped**, exit 0. Before 20G: 1,713 passed, 5 failed, 9 skipped. The difference is the 5 fixed tests plus 116 new tests |

## 8. Remaining limitations

- The eligibility contract is a specification for stages that do not exist yet.
  It will need review when SRI24 and skull stripping are implemented, for
  example per-stage required-parameter lists and atlas pinning to blob
  `124c8f7f`.
- The version rule accepts any digit-led release string. It cannot tell whether
  a version is the *right* one; pinning exact versions is for the future
  implementation's lock file.
- The script guard depends on folder names. A renamed hold-out case (for
  example a copied folder with a new name) would be refused as unmapped, not
  recognised as locked. That fails closed, but the reason given is less
  precise.
- The application runtime and the grade-training pipeline are outside the
  guard's scope (§3).
- No real scanner data was used. Nothing here is evidence of multi-site or
  clinical validity.

## 9. Acceptance criteria

| # | Criterion | Status |
|---|---|---|
| 1 | Missing software versions cause refusal | **MET** |
| 2 | Complete synthetic provenance passes | **MET** (function and service level) |
| 3 | Failed, partial and contradictory provenance is refused | **MET** |
| 4 | All four utilities have a documented access classification | **MET**, plus every other reader in the repository |
| 5 | No evaluation path bypasses the access guard | **MET** for `ml/` and `backend/scripts`. The app runtime and grade training are documented out-of-scope paths, not evaluation paths |
| 6 | The five backend failures are explained and verified | **MET**, and the 20F explanation is corrected |
| 7 | All new tests pass | **MET** |
| 8 | Existing NIfTI inference and upload behaviour unchanged | **MET**: the full backend suite passes (1,834 / 0 failed), including all NIfTI upload, job and inference tests; NIfTI cases have no DICOM study and `case_blocks_inference` returns False for them (tested) |
| 9 | No locked hold-out image or mask accessed | **MET** |
| 10 | No DICOM inference enabled prematurely | **MET** |
