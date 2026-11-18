# Item 20F — Execution plan to authorised external validation

**Status:** plan, 2026-11-18. Companion to
`docs/dicom_item20f_research_lead_decisions.md`. This plan contains no
approvals. Tasks marked "approval required" cannot start until a named,
authorised person records the approval.

## Track status

| Track | Status | Reason |
|---|---|---|
| **1 — Can proceed now** | **GO** | No patient data and no approved parameter changes |
| **2 — Supervisor / institutional action** | **NO-GO** until each named person acts | D1–D5, D8, D9 open |
| **3 — Authorised data access** | **NO-GO** | Depends on Track 2 and on D10; dbGaP is BLOCKED (Decision C) |

---

## Track 1 — Can proceed now (GO)

| # | Task | Prerequisite | Deliverable | Acceptance criterion | Blocking dependency | Patient data? | Approval? |
|---|---|---|---|---|---|---|---|
| 1.1 | Synthetic preflight coverage of the refusal paths | none | `backend/tests/test_dicom_item20f_preflight.py` | All scenarios in the 20F matrix map to a passing test; no scenario relies on real data | none | No | No. **Done in 20F (25 tests)** |
| 1.2 | Access-guard code-path audit | none | Audit in decision register §1 (F-2) and D7 | Every `ml/` evaluation and training entry reaches `check_case_access`; external IDs refused on every path | none | No | No. **Done** |
| 1.3 | Owner review and commit of the guard fix and tests | 1.2 | A commit made by the owner | Full ML suite green on the commit (≥ 498 passed with the real list) | owner time | No | Owner commits (memory rule: owner commits, no AI attribution) |
| 1.4 | Decide the guard scope for `backend/scripts` readers (F-2) | 1.2 | Either guarded scripts with tests, or a register note | Enforcement test scope matches the declared scope | owner decision | No | Owner decision on approach |
| 1.5 | Documentation consistency fixes | none | A proposed correction to `roadmap.md` §7 (§Consistency below) | `target.md` and `roadmap.md` agree on Item 19 | owner review | No | Owner applies the roadmap edit |
| 1.6 | Provenance and refusal-path verification for a future SRI24 / skull-strip stage | none | A test specification for F-1: eligibility requires non-null `software` and `parameters` on registration and skull-strip stages | Spec written, tests ready to enable when the stages exist | Implementation of Item 20 stages (itself pending authorisation) | No | No for the spec; implementing the stages needs owner authorisation |
| 1.7 | Reproducibility and environment record | none | A lock file for the 20C-2 toolchain (picsl-greedy 1.4.0.3, SimpleITK 2.5.7, nibabel, torch, HD-BET 2.0.1, BrainMaGe 1.0.4) plus a Greedy tolerance spec (run-to-run spread ≈ 0.006 matrix, 20B) | Versions and hashes recorded outside the repo; tolerance defined | none | No | No |
| 1.8 | Protocol draft maintenance | none | `docs/dicom_external_validation_protocol_draft.md` revisions that change no approved parameter | Every threshold still tagged PROPOSED; F1–F13 list intact | none | No | No for drafting; adoption needs the supervisor |
| 1.9 | Synthetic registration fixtures (optional) | 1.7 | Synthetic phantoms with known rigid transforms, to test the RAS convention and the failure detector once registration is implemented | Known transform recovered within tolerance; large offset isolated without crash | Implementation authorisation | No | Implementation needs owner authorisation |

### Synthetic preflight matrix (task 1.1)

Each scenario maps to a test and the result it produces.

| Scenario | Test | Outcome |
|---|---|---|
| Valid DICOM metadata | `test_dicom_modality.py::test_clear_assignments_use_metadata` | Assigned from headers |
| Invalid / corrupt object | `test_dicom_pipeline.py::test_corrupt_bytes_are_refused` | `corrupt_dicom` |
| Unsupported object (Enhanced MR, compressed) | `test_dicom_pipeline.py::test_enhanced_mr_and_compressed_transfer_are_refused` | `unsupported_sop_class` / `unsupported_transfer_syntax` |
| Missing modality metadata | `test_dicom_modality.py::test_missing_description_is_not_an_identification` | Not identified |
| Conflicting modality metadata | `test_dicom_modality.py::test_description_conflicts_with_timing` | Not silently assigned |
| Ambiguous assignment, reader confirmation | `test_dicom_pipeline.py::test_two_t1_series_wait_for_a_reader`, `test_reader_override_is_recorded_and_still_not_inferable`; `test_dicom_api.py::test_reader_confirmation_keeps_the_first_run` | `awaiting_review`; the override is recorded and the study is still not eligible |
| Missing sequence | **20F:** `test_missing_sequence_waits_for_a_reader_and_is_never_eligible`, `test_reader_cannot_complete_a_study_with_a_missing_sequence` | `ambiguous_modality`, then `missing_required_modality`; never eligible |
| Anisotropic spacing | `test_dicom_pipeline.py::test_anisotropic_flair_does_not_share_a_grid`; `test_dicom_geometry.py::test_linear_resample_to_one_millimetre` | `incompatible_reference_space_geometry`; resample verified |
| Non-LPS orientation | `test_dicom_geometry.py::test_right_left_orientation_is_actually_reoriented` | Reoriented by transform, not relabelled |
| Large head offset | **20F:** `test_large_head_offset_is_isolated_and_still_refused_at_the_contract` | No crash; refused at the contract |
| Registration failure | `test_dicom_pipeline.py::test_identified_study_is_refused_before_similarity` (stage `unavailable`) | `missing_required_training_contract_parameter` |
| Skull-stripping failure | same test (stage `unavailable`) | `missing_preprocessing_dependency` stage, study refused |
| Burned-in annotation | `test_dicom_api.py::test_burned_in_annotation_is_not_stored` | Not stored |
| Missing source-series references | **20F:** `test_every_slot_references_a_source_series_and_every_instance_is_hashed` | Each slot traces to a source series; every instance hashed |
| Incomplete preprocessing provenance | `test_eligibility_requires_real_artifacts`; **20F:** `test_any_missing_stage_record_blocks_eligibility` (11), `test_any_non_passed_stage_blocks_eligibility` (6 × 11 checks) | Never eligible |
| Input-domain check failure / not run | `test_dicom_similarity.py` (3 tests); `test_eligibility_requires_real_artifacts` | `not_run` / `not_available` never allow inference |
| Queue interruption and retry | `test_dicom_api.py::test_recovery_requeues_an_interrupted_run`, `test_recovery_keeps_a_stored_refusal`; `test_item19_queue.py` (expired-lease cases) | Requeued once; refusal preserved |
| Duplicate submission / idempotency | `test_item19_queue.py::test_duplicate_delivery_does_not_run_inference_twice`; `test_dicom_pipeline.py::test_duplicate_sop_is_refused`; `test_dicom_api.py::test_delete_is_refused_while_the_dicom_job_is_queued` | No double run; duplicate instance refused |

**What the matrix does not establish:** behaviour on real scanners, vendors or
sites; registration or skull-stripping correctness (those stages do not exist in
the repository); clinical validity.

---

## Track 2 — Requires supervisor or institutional action (NO-GO)

| # | Task | Prerequisite | Deliverable | Acceptance criterion | Blocking dependency | Patient data? | Approval? |
|---|---|---|---|---|---|---|---|
| 2.1 | Identify an eligible dbGaP PI / sponsor (D1) | none | The PI's written agreement | Named PI meets the published criteria; has an eRA Commons ID | Institution | No | **Yes**: PI and institution |
| 2.2 | Signing Official and eRA Commons registration (D2) | 2.1 | SO named by the research office | Institution registered; SO confirmed | Institution | No | **Yes**: institution |
| 2.3 | IT Director and security attestation (D4) | 2.2 | IT Director's statement for the target environment | Meets the current NIH standard (confirm the 2025 vs 2026 date) | Institution IT | No | **Yes**: institution |
| 2.4 | Ethics determination and data custodian (D3) | DUL text (3.1) | Ethics decision; named custodian | Written determination; custodian accepts duties | Institution ethics | No | **Yes** |
| 2.5 | EGD agreement review (D5), only if EGD is reconsidered | Supervisor wants an exploratory EGD study | Legal interpretation of the current agreement | §2(c) / §4(a) conflict resolved in writing | Legal reviewer | No | **Yes**: legal and supervisor |
| 2.6 | Adopt the cohort recommendation (D6) | 20D, 20F | Supervisor-recorded choice | Recorded with date and name | Supervisor | No | **Yes** |
| 2.7 | Approve validation criteria (D8) | Protocol draft | Signed F9–F12 (thresholds or descriptive-only, CI width, primary extractor, minimum subgroup size) | Recorded before any access; hashed into the freeze record | Supervisor | No | **Yes** |
| 2.8 | Owner act on `test_access_control` and crosswalk governance (D9) | 1.3 | Owner-act record; custodian and retention rule | Register note recorded; governance per Decision E | Owner, institution | No | **Yes** |

---

## Track 3 — Requires authorised data access (NO-GO)

| # | Task | Prerequisite | Deliverable | Acceptance criterion | Blocking dependency | Patient data? | Approval? |
|---|---|---|---|---|---|---|---|
| 3.1 | Collection-to-accession and consent-group confirmation (D10) | Human contact with TCIA | Written reply per collection | Accession and DUL named for TCGA-GBM, TCGA-LGG, CPTAC-GBM, IvyGAP, ACRIN-FMISO | TCIA | No | Human contact only |
| 3.2 | Data access request | 2.1–2.4, 3.1 | Research Use Statement (≤ 2,000–2,200 characters), non-technical summary (≤ 1,100), no cloud statement (local processing) | DAC approval for the named collections | NIH DAC | No (application) | **Yes**: DAC |
| 3.3 | Pinned crosswalk build | 2.8, 3.2 | Crosswalk CSV in the governed location; SHA recorded | Loads through `ml.eval.idmap`; placeholder rows resolve as ambiguous; custodian signs | Custodian | Identifiers only | **Yes** |
| 3.4 | Patient-level overlap clearance | 3.3 | Access-log entry `allowed_disjoint`, `disjoint_basis = crosswalk` | Zero unresolved or ambiguous entries in the drawn cohort | 3.3 | Identifiers only | Covered by 3.2 |
| 3.5 | Metadata-only vendor census | 3.2 | Vendor, field-strength and site counts from headers | Meets the protocol §3 coverage minimum, or the study is redesigned | 3.2 | Header metadata | Covered by 3.2 |
| 3.6 | Raw-DICOM cohort acquisition | 3.4, 3.5, 2.7 frozen | The development and validation sets per protocol §7 | Seed declared before the draw; FREEZE items F1–F13 hashed | Freeze | **Yes** | **Yes** |
| 3.7 | Multi-site preprocessing validation (layers 1–5) | 3.6; SRI24 and extraction stages implemented and authorised | Per-site and per-vendor report | Pre-approved criteria applied; failures reported | Implementation authorisation | **Yes** | **Yes** |
| 3.8 | Prediction stability (layer 6) | 3.7 | T3c-style paired report | Reported against pre-approved anchors; not labelled accuracy | 3.7 | **Yes** | **Yes** |
| 3.9 | Independent annotation accuracy (layer 7) | Independent annotations that exist and were never used for training | Accuracy report | Annotation independence documented | **No such annotations identified yet** | **Yes** | **Yes** |

---

## Roadmap and documentation consistency

| Check | Finding | Recommendation |
|---|---|---|
| Item 20 status | `target.md` §4 / §8 and `roadmap.md` §9 both say **partial / blocked**; SRI24 and skull stripping are not in the repository (V) | **Keep partial / blocked.** Completion needs validated preprocessing to the training contract, per-case provenance and refusal behaviour, and the similarity check after preprocessing. Documentation and guard work do not meet that |
| Item 21 | `target.md` §8: **not started**; `roadmap.md` §7 lists DICOM-SEG / RTSTRUCT as P3 defer (V) | Keep not started. Not implemented in 20F |
| Item 22 | `target.md` §8: **not started**; `roadmap.md` §7: HL7-FHIR P3 defer (V) | Keep not started |
| Item 19 discrepancy | `roadmap.md` §7 still lists "Postgres + object storage and multi-instance" as deferred and says "The single-worker in-process queue and SQLite still cannot serve concurrent readers". `target.md` §4 / §8 and `roadmap.md` §9 record Item 19 (PostgreSQL + external queue) as **done** (V) | Proposed `roadmap.md` §7 wording for owner review: *"object storage and multi-instance deployment (PostgreSQL and the external queue shipped with target.md item 19)"*, and delete the "single-worker in-process queue and SQLite" sentence. Not applied |
| Item 20 evidence trail | Neither roadmap file references the 20A–20F documents, which are all uncommitted | When the owner commits, add a pointer in the Item 20 status line. Wording is the owner's choice; no status change |

## Remaining blockers to Item 20 completion

1. SRI24 registration and brain-extraction stages are not implemented in the
   repository. Implementation needs owner authorisation (Decision G
   prerequisites, F-1).
2. No multi-site validation evidence; Track 3 is NO-GO.
3. dbGaP access is BLOCKED (D1–D4, D10).
4. The validation criteria are not approved (D8).
5. The guard fix is not yet reviewed or committed (D7, task 1.3).

**Single highest-value next action:** ask the supervisor and the institution's
research office one written question that covers D1, D2 and D4 together: *"Can
the institution provide an eligible dbGaP PI, a Signing Official registered in
eRA Commons, and an IT Director able to attest to the NIH security standard for
a non-commercial imaging-validation project?"* Every Track 3 task depends on the
answer, and no amount of engineering can substitute for it.

---

## Update 2026-11-18 (Item 20G)

Recorded here without rewriting the plan above. Details are in
`docs/dicom_item20g_engineering_audit.md`.

- **Task 1.6 (F-1): done.**
  - The fail-closed provenance contract `backend/app/dicom/eligibility.py` is
    in place; a study is never eligible without concrete software versions,
    parameters, I/O checksums, geometry, transform/atlas/mask checksums and
    source-series references.
  - The service now uses the latest run only and re-verifies its stored
    provenance.
  - DICOM inference stays disabled.
- **Task 1.4 (F-2): done for `backend/scripts`.**
  - The parity check and both reference builders call `check_case_access`
    before reading a real case.
  - `notebook_reference.py` is isolated as a library.
  - `training/grade/*` and the application runtime are documented
    out-of-scope paths (exposure rule N2, prereg §11 limits). A stricter rule
    is the owner's decision.
- **Correction to the 20F test report.**
  - The five backend failures were not caused by the local environment. The
    suite's own autouse fixture disables both features, and the five tests did
    not enable the feature they test.
  - Fixed in the tests only; no production default changed.
- **Track status is unchanged:** Track 1 GO, Tracks 2 and 3 NO-GO.
