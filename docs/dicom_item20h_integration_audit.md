# Item 20H — Integration audit and commit-readiness review

**Status:** independent integration review of the accumulated, uncommitted
Item 20 change set (20A–20G), written 2026-11-18. **Nothing has been
committed, pushed, stashed, reset or discarded.** No patient data was
downloaded, no hold-out image or mask was opened, no external party was
contacted, and no approved protocol parameter was changed.

---

## 1. Baseline

| Item | Value |
|---|---|
| HEAD | `ec9facada02ee2d47041e14ba46e23e91fba9082` (`ec9faca`, 2026-11-15). The last report also said `ec9faca`, and it is unchanged |
| Branch | `main` |
| Stashes | none |
| Working tree at start | 25 paths: 11 modified, 14 untracked (§2); `git diff --shortstat`: 11 files, +210 / −43 |
| Test configuration | ML suite: `tests/` from the repository root, `.venv/bin/python -m pytest tests`. Backend: `backend/pytest.ini`, run from `backend/` with `../.venv/bin/python -m pytest tests` |
| Locked hold-out | 250 IDs; canonical SHA-256 `e0954279…42b`, equal to the pin `ml.eval.runs.LOCKED_TEST_SHA256`; file SHA-256 `bde98f6f…`; file last modified 2026-10-17 |
| Roadmap | `target.md` §8: Item 19 **done**; Item 20 **partial / blocked**; Items 21 and 22 **not started**. `roadmap.md` §9 agrees on Items 19–22; `roadmap.md` §7 conflicts on Item 19 (§8 below) |

## 2. Change-set inventory

Change origin: E = 20E, F = 20F, G = 20G, H = 20H. Kind: M = modified, N = new.

**Access control (`ml/`, root `tests/`)**

| File | Origin | Kind | Role |
|---|---|---|---|
| `ml/eval/idmap.py` | E | N | Pinned crosswalk; exact matching; use-time `verify()` |
| `ml/eval/runs.py` | E | M | `check_case_access(..., crosswalk=)`: refuses unresolved and ambiguous IDs; provenance fields in the log |
| `tests/test_access_guard_external_ids.py` | E | N | 48 tests |

**DICOM eligibility (`backend/app/dicom/`)**

| File | Origin | Kind | Role |
|---|---|---|---|
| `backend/app/dicom/eligibility.py` | G, H | N | Provenance contract; `problems()` never raises (H) |
| `backend/app/dicom/pipeline.py` | G | M | `inference_eligible()` delegates to the contract; records `eligibility_problems` |
| `backend/app/dicom/service.py` | G | M | `case_blocks_inference`: latest attempt only, re-verified |

**Backend tests and fixtures**

| File | Origin | Kind | Role |
|---|---|---|---|
| `backend/tests/dicom_factory.py` | G | M | `complete_provenance_document()`, the synthetic positive control |
| `backend/tests/test_dicom_pipeline.py` | G | M | Positive control moved to the full-contract document (stricter) |
| `backend/tests/test_dicom_item20f_preflight.py` | F, G | N | 25 synthetic refusal-path tests |
| `backend/tests/test_dicom_item20g_eligibility.py` | G, H | N | 116 contract and service tests, plus 9 20H regressions |
| `backend/tests/test_who_grade_factory.py` | G | M | States `who_grade_enabled=True` precondition |
| `backend/tests/test_classification_api.py` | G | M | States `CLASSIFIER_ENABLED=true` precondition |

**Script access boundaries (`backend/scripts/`)**

| File | Origin | Kind | Role |
|---|---|---|---|
| `backend/scripts/_case_access.py` | G | N | Guard helper; logs go outside the repository |
| `backend/scripts/notebook_parity_check.py` | G | M | Real-case path guarded |
| `backend/scripts/build_input_domain_reference.py` | G | M | BraTS 2021 cases guarded |
| `backend/scripts/build_slot_plausibility_reference.py` | G | M | BraTS 2021 cases guarded |
| `backend/scripts/notebook_reference.py` | G | M | Docstring only: library-only access boundary |
| `tests/test_script_access_boundaries.py` | G | N | 10 tests |

**Reports (`docs/`)**

| File | Origin | Kind |
|---|---|---|
| `docs/dicom_registration_skull_stripping_feasibility.md` | A–C | N |
| `docs/dicom_external_validation_feasibility.md` | D | N |
| `docs/dicom_external_access_readiness.md` | E | N |
| `docs/dicom_external_validation_protocol_draft.md` | E | N |
| `docs/dicom_item20f_research_lead_decisions.md` | F | N |
| `docs/dicom_item20f_execution_plan.md` | F, G | N |
| `docs/dicom_item20g_engineering_audit.md` | G | N |
| `docs/dicom_item20h_integration_audit.md` (this file) | H | N |

**Not changed (verified with `git diff --quiet`):** `frontend/`,
`backend/app/core` (feature defaults), `backend/app/api`,
`backend/app/inference`, `backend/app/services`, `backend/app/db`, `models/`,
`target.md`, `roadmap.md`, `ml/eval/protocol.py`, `docs/research/`,
`backend/tests/conftest.py`.

## 3. Access-control findings

| Check | Finding |
|---|---|
| Crosswalk validation | The header is exact. Targets must be canonical. External IDs may not contain a BraTS ID. Repeated rows are refused. A source, a version and the expected SHA-256 are mandatory. A hand-built or tampered object is refused at use time (`verify()` recomputes the hash) |
| Fail-closed | With no crosswalk, any external ID is refused. Absent or ambiguous IDs are refused. A non-`Crosswalk` object is refused. Malformed requests are refused. A missing locked list is refused (tested) |
| Hold-out protection | Constants, list and freeze gate unchanged; `allowed_disjoint` requires either direct BraTS IDs or full crosswalk resolution |
| Training and evaluation entry points | `ml/train/run.py`, `ml/eval/evaluate.py` and `ml/train/data.py` go through `GuardedCaseSource` → `check_case_access` (no crosswalk path, so external IDs are always refused). `ml/augment/calibration.py` calls the guard directly. `tests/test_confirmatory_partition.py` enforces this for `ml/` |
| Backend scripts | Every `backend/scripts` file that reads case data calls the guard, except the documented library `notebook_reference.py` (enforced by a static test; its only importer is the guarded parity check). Every image read in these tests is intercepted |
| Readers outside both scopes | `training/grade/*` (a different modelling task; exposure rule N2) and the application runtime (user uploads; prereg §11 limit). Documented in 20G, unchanged |

**Can any path bypass the guard silently?** None was found among the files that
read case data. Two residual, documented limits remain; neither is new.

- **R-1 (correcting the 20G audit's §8).** 20G said a renamed hold-out folder
  "would be refused as unmapped". That is only true if the new name is not a
  BraTS 2021 ID. A hold-out case copied or symlinked under **another**
  non-locked BraTS 2021 name would pass the script guard, which decides on
  names, not contents. The parity check resolves symlinks before deciding; the
  reference builders do not. This is the same class of deliberate action the
  guard already disclaims ("stops mislabelled and accidental access, not
  someone who edits the code", `ml/eval/runs.py`). The training pipeline adds
  content hashing (`GuardedCaseSource.pin_reference`); the scripts do not.
  **Not changed.** Recommended only if the owner wants content-level checks for
  maintenance scripts.
- **R-2.** The guard cannot judge whether a crosswalk is *true*, only that it
  is the declared and pinned one. Its truth rests on the crosswalk governance
  (20F, Decision E).

## 4. DICOM eligibility findings

**Verified.**
- 11 mandatory stages, equal to `STAGE_ORDER` (tested). Each must appear
  exactly once, in order, with no unknown stages.
- Each stage needs: a concrete tool version, a parameter record, input and
  output checksums, and geometry (LPS, 1 mm, SRI24 240×240×155 where relevant).
- Registration needs transform, atlas and mask checksums, plus a declared
  transform direction and matrix frame.
- Four distinct source series must be present among the hashed instances.
- Latest-attempt semantics, with re-verification of stored provenance.
- `eligibility_problems` is recorded and de-duplicated in each document.
- The reason code and user-facing `detail` are unchanged for refused studies.
- `clinical-dicom-v1` still produces no passing document (22 problems on a
  standard synthetic study), and the service-level override still forces
  `False`.

**Integration defects found and fixed in 20H.**

| ID | Defect | Impact | Fix | Evidence |
|---|---|---|---|---|
| D-1 | `problems()` raised `TypeError` / `AttributeError` on malformed **stored** provenance: an integer `shape`, a list-valued `series_instance_uid`, a non-dict `similarity`, an integer `pipeline_order` | `case_blocks_inference` re-verifies stored provenance, so a corrupted row would have raised inside predict and job routing (a server error) instead of blocking cleanly. It still failed closed (no inference), but not gracefully | `problems()` wraps the check and returns `provenance_malformed`; `shape` and `similarity` type-checked | 5 parametrised tests plus 2 service-level tests (malformed shape; a stored provenance that is not an object) |
| D-2 | `bool` is an `int` subclass, so `spacing_mm = [True, True, True]` passed as 1 mm, and `True` counted as a shape dimension | A malformed record could satisfy the geometry gate | Booleans excluded from numeric checks | 2 tests |

Against the eligibility module without these two fixes, the four tests that
exercise them fail. With the fixes, all pass. Probed malformed shapes that
already returned problems (a string shape, a non-dict geometry, `None` entries,
a list `modality_assignment`) remain covered.

**Can a DICOM study trigger inference with a mandatory requirement missing?**
No. Three independent layers would each have to fail:
1. the contract (`eligibility.problems`);
2. latest-run re-verification in `case_blocks_inference`, which the predict
   API and the job queue both call;
3. the service-level override in the preprocessing job, which writes
   `inference_eligible = False` for every `clinical-dicom-v1` run.

## 5. Compatibility findings

| Area | Finding |
|---|---|
| NIfTI upload and inference | Unchanged. A NIfTI case has no DICOM study, so `case_blocks_inference` returns `False` (tested). All NIfTI upload, job and inference tests pass in the full backend suite |
| Inference contracts | `backend/app/inference` unchanged; four-input contract unchanged |
| Application behaviour | The only runtime change is in the DICOM path: one additive provenance key (`eligibility_problems`), and stricter eligibility that cannot pass today. No strict response schema covers the provenance document, and the frontend does not type it |
| Feature defaults | `backend/app/core` unchanged (`classifier_enabled = True`, `who_grade_enabled = True` defaults intact); the conftest isolation fixture is unchanged |
| Approved research parameters | `ml/eval/protocol.py`, `docs/research/`, the locked-list constants and seeds unchanged |
| Frontend and models | Unchanged |
| Postgres / Redis skips | Still skipped for the correct reason (`POSTGRES_TEST_URL`, `REDIS_TEST_URL`, `POSTGRES_CRASH_URL` unset): 6 tests. Real-checkpoint skips: 3 |
| **The pinned `ml/` research snapshot (new finding)** | The snapshot bundling procedure (`~/ojt5_synthetic_runs/governance/requests/tp1/snapshot_bundle.sh`) refuses unless `ml/` at the source commit equals base `36eee62` file for file, apart from five audited files. Committing `ml/eval/runs.py` and `ml/eval/idmap.py` therefore makes **any future snapshot from that commit refuse** until a governance act re-pins `ml/`. Existing snapshots, pinned to earlier commits, are unaffected. That is intended fail-closed behaviour, but it is a governance consequence of the commit, not just a code change (§9, commit 4) |

## 6. Research-integrity findings

| Check | Result |
|---|---|
| Locked hold-out (250) | Unchanged: canonical SHA equal to the pin; file unmodified since 2026-10-17 |
| Hold-out images or masks read | None. The list was loaded only to verify its pin. Script tests intercept image reads; synthetic IDs are in the `9xxxx` range |
| Patient identifiers | None in any new or changed file (regex checks on BraTS, UPENN, TCGA and UCSF-PDGM patterns); logs hold counts and hashes only, outside the repository |
| Unapproved cohort or crosswalk | None. Crosswalk code ships no data; tests use synthetic mappings |
| Hypotheses, endpoints, seeds, thresholds | Unchanged. The validation protocol remains a draft with PROPOSED thresholds |
| Approved register | `test_access_control` (REG-4) unchanged; the proposed note awaits an owner act (20F D9) |

## 7. Test results (run in 20H)

| Suite | Command | 20H result | Previous |
|---|---|---|---|
| ML, with locked list | `PAPER_RESULTS_ROOT=$HOME/Downloads/brats_unet3d_results .venv/bin/python -m pytest tests -q -p no:cacheprovider` | **508 passed** | 508 |
| ML, without locked list | `.venv/bin/python -m pytest tests -q -p no:cacheprovider` | **503 passed, 5 skipped** | 503 / 5 |
| Script access boundary | `.venv/bin/python -m pytest tests/test_script_access_boundaries.py -q -p no:cacheprovider -W ignore` | **10 passed** | 10 |
| External-ID guard | `.venv/bin/python -m pytest tests/test_access_guard_external_ids.py -q -p no:cacheprovider` | **48 passed** | 48 |
| Eligibility (focused) | `cd backend; ../.venv/bin/python -m pytest tests/test_dicom_item20g_eligibility.py -p no:cacheprovider -W ignore -rA` | **125 passed** | 116, plus 9 20H regressions |
| Backend, full | `cd backend; ../.venv/bin/python -m pytest tests -p no:cacheprovider -W ignore -rA -q` | **1,843 passed, 0 failed, 0 errors, 9 skipped** (exit 0) | 1,834 / 0 / 9 |

Backend outcomes are counted per test (`-rA`), because the summary line is
suppressed in this environment. `ERROR app.…` lines in that output are captured
application logs; test errors would appear as `ERROR tests/…`, and there are
none.

**Not run:**
- frontend tests (no frontend change);
- Postgres / Redis integration tests (no servers configured; skipped by
  design);
- real-checkpoint tests (no candidate checkpoint configured).

## 8. Documentation discrepancies

| # | Discrepancy | Recommendation (not applied) |
|---|---|---|
| 1 | `roadmap.md` §7 ("P3 — defer") lists "Postgres + object storage and multi-instance" and says "The single-worker in-process queue and SQLite still cannot serve concurrent readers". `target.md` §4 / §8 and `roadmap.md` §9 record Item 19 (PostgreSQL + external queue) as **done** | Minimal edit to `roadmap.md` §7 only: replace "Postgres + object storage and multi-instance" with "object storage and multi-instance deployment (PostgreSQL and the external queue shipped with target.md item 19)", and delete the "single-worker in-process queue and SQLite …" sentence. `target.md` needs no change |
| 2 | 20G audit §8 overstated the renamed-folder case | Corrected here (R-1); the historical 20G report is preserved |
| 3 | 20F reported the five backend failures as environment-caused | Already corrected in 20G §4 and the execution-plan update |
| 4 | Neither roadmap file points to the 20A–20H reports | Add a pointer in the Item 20 status line when the reports are committed, with no status change (owner wording) |

**Status statements, verified across the reports:**
- Item 20G is recorded as engineering-complete (20G audit §9).
- Item 20 stays **partial / blocked** (`target.md` unchanged).
- Items 21 and 22 stay **not started**.
- No report claims external validation or clinical validity; every
  synthetic-test section disclaims it.

## 9. Proposed commit sequence

For the owner to make (memory: the owner commits; no AI attribution or
co-author trailers). Ordered by dependency. Each commit should leave the suites
green.

| # | Commit | Files | Purpose | Depends on | Tests to run | Risks |
|---|---|---|---|---|---|---|
| 1 | `test(backend): state the feature-enabled precondition in classifier and WHO-grade tests` | `backend/tests/test_who_grade_factory.py`, `backend/tests/test_classification_api.py` | Removes 5 deterministic failures caused by the conftest isolation fixture; no production change | none | `cd backend; ../.venv/bin/python -m pytest tests/test_who_grade_factory.py tests/test_classification_api.py` | None found |
| 2 | `feat(dicom): fail-closed provenance contract for inference eligibility` | `backend/app/dicom/eligibility.py`, `backend/app/dicom/pipeline.py`, `backend/app/dicom/service.py`, `backend/tests/dicom_factory.py`, `backend/tests/test_dicom_pipeline.py`, `backend/tests/test_dicom_item20g_eligibility.py`, `backend/tests/test_dicom_item20f_preflight.py` | F-1 contract, latest-attempt semantics, D-1 / D-2 fixes, and the synthetic refusal-path matrix | none (the preflight test needs `complete_provenance_document`, so they belong together) | Full backend suite | Adds a provenance key, additive. Eligibility is stricter but can pass in no existing flow |
| 3 | `feat(scripts): route maintenance-script case reads through the hold-out guard` | `backend/scripts/_case_access.py`, the three guarded scripts, `backend/scripts/notebook_reference.py`, `tests/test_script_access_boundaries.py` | F-2: closes the unguarded parity-check prediction path | **4** (the tests assert the fixed guard's "no verified mapping" refusal). Commit it with or after 4 | `.venv/bin/python -m pytest tests/test_script_access_boundaries.py`, plus the full ML suite | Scripts now need a configured locked list to read real cases (intended) |
| 4 | `feat(eval): refuse external identifiers without a pinned crosswalk` | `ml/eval/idmap.py`, `ml/eval/runs.py`, `tests/test_access_guard_external_ids.py` | 20E guard fix | **Governance decision first** (§5): changes the pinned `ml/` tree, so future snapshots from this commit need a re-pin act. Pair it with the proposed `test_access_control` register note (20F D9) | The full ML suite with and without the locked list | The snapshot procedure refuses until re-pinned, by design. Recommend recording the owner act alongside |
| 5 | `docs(item20): feasibility, access readiness, protocol draft and audits (20A–20H)` | the eight `docs/dicom_*` reports | Evidence trail | 2–4 (the reports describe that code) | None; optionally a link check | The reports describe uncommitted code if committed before 2–4. The protocol draft is explicitly not preregistered |

**Suggested order: 1 → 2 → (owner governance act) → 4 → 3 → 5.** Commits 1
and 2 can be made now. Commits 4 and 3 wait for the owner's decision on the
`ml/` re-pin. The roadmap §7 correction (§8, item 1) is a separate owner edit.

## 10. Remaining Item 20 blockers

1. The SRI24 registration and skull-stripping stages are not implemented; they
   now have a precise contract to satisfy, and implementation needs owner
   authorisation.
2. There is no multi-site validation evidence (20D–20F Track 3).
3. dbGaP access is BLOCKED: no eligible PI, Signing Official or IT Director
   (D1–D4); accession mapping unresolved (D10).
4. Validation criteria not approved (D8).
5. The change set is uncommitted, and the `ml/` part needs a governance re-pin
   decision.

## 11. Final recommendation

| Scope | Recommendation |
|---|---|
| Commits 1 and 2 (backend tests; DICOM eligibility) | **GO.** Integration defects D-1 and D-2 are fixed with regressions; the full backend suite is green; no compatibility impact beyond one additive provenance key |
| Commit 4 (`ml/` guard) | **GO after the owner's governance decision** on re-pinning the `ml/` snapshot. The code is sound (48 tests; ML suite green), but committing it changes a pinned research artifact |
| Commit 3 (scripts) | **GO together with or after commit 4** |
| Commit 5 (docs) | **GO after 2–4** |
| Item 20 completion | **NO-GO.** It stays partial / blocked (§10). Nothing in 20E–20H establishes external or clinical validity |
