# Item 20 — Master execution baseline

**Written:** 2026-11-18, Phase 0 of the Item 20 master execution mandate.
**Status of Item 20 at baseline:** **PARTIAL / BLOCKED** (`target.md` §4, §8;
`roadmap.md` §9). Nothing in this document changes that status.

Companion documents, kept deliberately few:

| Document | Role |
|---|---|
| `docs/dicom_item20_master_execution_log.md` | Per-phase log and engineering decision log (ED-n) |
| `docs/dicom_preprocessing_contract.md` | The implementation contract, updated as the pipeline changes |
| Earlier evidence | `docs/dicom_registration_skull_stripping_feasibility.md` (20A–20C), `docs/dicom_external_validation_feasibility.md` (20D), `docs/dicom_external_access_readiness.md` and `docs/dicom_external_validation_protocol_draft.md` (20E), the 20F–20H reports |

---

## 1. Actual repository state (verified 2026-11-18)

| Item | Value |
|---|---|
| Application repository | `main` at `f3226dd72a8b10c719505901acdd55e68f2a672f`, equal to `origin/main` (checked with `git ls-remote`); clean (0 entries, untracked included); no stashes; refs `main`, `hf-deploy`, `v1.0.0` |
| Governance repository | `~/ojt5_synthetic_runs`, `main` at `c250fb8`, equal to its remote; clean; owner acts OA-1…OA-63, with no gaps |
| ML-1 | Commit `602900a`; `ml/` manifest `c276395e…`; recorded under OA-63 |
| SNAP-2 | Every check function passes at `f3226dd` (45 files). **Deferred:** no approved activity needs it, and TRAIN-1 v3 (OA-48) pins the C6 snapshot |
| Locked hold-out | 250 IDs, canonical SHA equal to the pin `e0954279…`; never read here |

**Test baseline at `f3226dd` (run in this phase):**

| Suite | Command | Result |
|---|---|---|
| ML, with locked list | `PAPER_RESULTS_ROOT=… .venv/bin/python -m pytest tests -q` | 508 passed |
| ML, without | `.venv/bin/python -m pytest tests -q` | 503 passed, 5 skipped (all need `PAPER_RESULTS_ROOT`) |
| Backend, full | `cd backend; ../.venv/bin/python -m pytest tests -rA` (run alone) | recorded in the execution log §0 |
| Frontend | `cd frontend; npx vitest run` | recorded in the execution log §0 |

## 2. What exists (engineering)

| Component | Where | Status |
|---|---|---|
| Classic MR DICOM upload (`.dcm`, `.zip`); optional QIDO-RS / WADO-RS | `backend/app/dicom/service.py`, `dicomweb.py`, `api/v1/dicom.py` | Done |
| De-identification `ingest-dicom-v1`; burned-in annotation refusal | `dicom/deidentify.py` | Done (de-identification, not anonymisation) |
| Header-based modality assignment with explicit reader override | `dicom/modality.py` | Done; no pixel-based classification |
| Series integrity, slice ordering by `ImagePositionPatient`, LPS affine | `dicom/series.py`, `geometry.py` | Done |
| 1 mm resampling (per series) and common-grid check | `dicom/pipeline.py` | Done, but this is **not** the training contract (§4) |
| SRI24 registration, skull stripping | — | **Not implemented.** Stages are `unavailable`; studies are refused |
| Fail-closed eligibility contract (20G, 20H) | `dicom/eligibility.py` | Done; hard-wired to the v1 stage list |
| Latest-run re-verification at the inference boundary | `dicom/service.py` `case_blocks_inference`; called by `api/v1/predict.py` and `services/job_queue.py` | Done |
| Service override forcing `inference_eligible = False` | `dicom/service.py` | Present: DICOM inference can never start today |
| Input-similarity check after preprocessing | `dicom/similarity.py`, `validation/input_domain.py` | Wired; `not_run` today |
| §7.14 / §7.17 disclaimers | `dicom/contract.py`, `frontend/src/lib/dicomCopy.ts`; parity test `test_dicom_copy.py` | Done |
| External-ID hold-out guard (ML-1) | `ml/eval/idmap.py`, `ml/eval/runs.py` | Done, OA-63 |

## 3. The training input contract (verified from code and 20B / 20C evidence)

The segmentation network was trained on BraTS 2021 volumes. The facts below
come from `backend/app/inference/brats/{config,preprocessing}.py` and the
companion report §15–§17:

- Grid: the CaPTk SRI24 atlas (`atlastImage.nii.gz`, SHA-256 `423fcd9a…`), 240 × 240 × 155, 1 mm, L / P / S storage, origin (0, 239, 0), int16.
- Rigid 6-DOF registration (BraTSPipeline): T1ce→atlas, then T1, T2, FLAIR→T1ce. Transforms are composed and **one** LINEAR resample is applied to the non-N4 reoriented images. N4 is used only to help registration.
- One brain mask, applied to all four volumes; zero outside the brain.
- Intensities are **not** normalised by preprocessing. The inference path applies its own foreground z-score (`load_and_preprocess_case`), so writing normalised images would apply it twice.
- Channel order `t1, t1ce, t2, flair` (`MODALITY_ORDER`).

**Consequence for this pipeline:** the existing "resample each series to 1 mm,
then require one common grid" sequence would interpolate twice, and it refuses
thick-slice acquisitions that registration handles. The registered path needs
its own stage sequence (§5).

## 4. Gap analysis

| # | Gap | Kind | Can proceed now? |
|---|---|---|---|
| G1 | SRI24 registration stage | Engineering | **Yes** |
| G2 | Skull-stripping stage | Engineering | **Yes** |
| G3 | Registered stage sequence (profile v2) and a profile-aware eligibility contract | Engineering | **Yes** |
| G4 | Service integration: auditable per-attempt outputs; inference handoff behind an explicit switch | Engineering | **Yes** (switch default **off**; superseded by ED-7: no handoff in this build) |
| G5 | Validation on permitted data | Engineering, evidence | Partly. Non-patient data (the SRI24 template, synthetic phantoms) can be used now. Patient data needs an authorised download: the UPENN pilot data was deleted at your request in 20C |
| G6 | Measured resource use | Engineering | Yes, on non-patient data |
| G7 | External multi-site / multi-vendor validation (Gate E) | External | **No.** dbGaP D1–D4 and D10 are blocked |
| G8 | Validation criteria and registration / skull-strip acceptance thresholds approved (Gate F) | Governance | No; needs the owner and supervisor (D8) |

## 5. Architecture decisions taken in Phase 0–1

Full reasoning is in the execution log, ED-1…ED-8.

1. **Profile versioning.**
   - Behaviour stays exactly as today (`clinical-dicom-v1`, refuse) unless a
     complete, verified preprocessing toolchain is configured.
   - With it, the new profile `clinical-dicom-v2` runs the registered path:
     `instance_validation → series_integrity → modality_identification →
     volume_assembly → orientation_lps → sri24_registration → skull_stripping →
     contract_validation → input_similarity`.
   - Resampling to 1 mm happens once, inside registration, onto the atlas grid.
2. **External tools run in isolated subprocesses**, under the configured
   interpreters, never imported into the application:
   - registration: Greedy `picsl-greedy` 1.4.0.3 plus SimpleITK (N4);
   - skull stripping: HD-BET 2.0.1.

   Each run has a timeout. The application never crashes on a tool crash; the
   20B SIGBUS finding is the reason for the isolation.
3. **Assets are pinned, not committed.** The atlas (CC BY-SA 3.0) and the HD-BET
   weights (CC BY 4.0) stay out of git. They are configured by path, verified
   against pinned SHA-256 values, and a mismatch means the toolchain counts as
   not configured.
4. **Registration:**
   - moments-of-inertia initialisation, then rigid 6-DOF Greedy with NMI,
     `-n 100x50x10` (20B / 20C-2);
   - T1ce→atlas, other modalities→T1ce;
   - matrices in RAS;
   - transform direction recorded as fixed→moving;
   - plausibility checks: finite, proper rotation, rotation and translation
     bounds, post-registration similarity.
5. **Skull stripping:** HD-BET 2.0.1 without TTA, on the atlas-space T1ce
   (ED-4). One mask is applied to all four modalities. Checks: non-empty,
   inside the grid, a single dominant component, brain volume within bounds.
6. **Eligibility becomes profile-aware.** v1 keeps its 11 stages unchanged; v2
   has 9. The same fail-closed checks apply per stage.
7. **[Superseded by ED-7 in the execution log: no switch exists; this build never hands a converted study to inference.]** Original plan: **Inference handoff needs `DICOM_INFERENCE_ENABLED=true` (default false).**
   - With it off, an eligible v2 study is fully processed and recorded, but
     inference stays refused.
   - Enabling it is an owner decision, not an engineering one (Gate E is not
     met).
8. **Thresholds are proposals.** Every QA bound is an engineering safety
   default, marked PROPOSED in the contract. None is a validation acceptance
   criterion.

## 6. Dependency-ordered phase plan

| Phase | Work | Depends on | Patient data | Approval |
|---|---|---|---|---|
| 0 | Baseline (this file) | — | No | No |
| 1 | Architecture: stage contracts, data flow (execution log §1) | 0 | No | No |
| 2 | Registration component + validation on the SRI24 template (known rigid transforms, identity, direction, failure, large offset) | 1 | No | No |
| 3 | Skull-strip component + validation on the template against the pre-2020 CaPTk brain mask, plus failure cases | 1 | No | No |
| 4 | Profile v2 pipeline, eligibility v2, service integration, inference switch (default off) | 2, 3 | No | No |
| 5 | Provenance audit at the inference boundary | 4 | No | No |
| 6 | Model-parity checks (geometry, intensity, channel order) on non-patient data | 4 | No | Running the model on patient data needs authorisation |
| 7 | External validation | 4–6 | **Yes** | **Blocked** (D1–D4, D10; data-use authorisation) |
| 8 | Test campaign (unit, integration, adversarial, regression) | 2–5 | No | No |
| 9 | Security, privacy, reliability review | 4 | No | No |
| 10 | Documentation | 4–9 | No | No |
| 11 | Decision register | continuous | No | Owner decisions |
| 12 | Acceptance-gate assessment | all | — | — |

## 7. Definition of done

- **Gate A (ingestion):** already evidenced. Re-verified in the Phase 8
  regression.
- **Gates B–D (preprocessing, provenance, end to end):** done when the v2
  pipeline turns raw DICOM into the exact model-input contract on permitted
  data, with every stage, version, parameter, checksum and geometry recorded,
  and fail-closed eligibility re-verified at the inference boundary.
  - Achievable now on non-patient data.
  - "Validated on clinical acquisitions" needs patient data, and so an
    authorised download.
- **Gate E (external validation):** needs legitimate access to an independent
  multi-site cohort. **Blocked.**
- **Gate F (governance):** needs approved validation criteria and thresholds.
  **Open.**

**The best honest outcome reachable without external action is ENGINEERING
COMPLETE — EXTERNAL VALIDATION PENDING**, and only if Gates B–D are met with
evidence. Item 20 cannot be marked COMPLETE while Gate E or F is open.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Registration converges to a wrong pose silently (20B: CaPTk flags diverge beyond ~10° / 27 mm) | Moments initialisation; plausibility bounds; post-registration similarity check; a refusal reason |
| Tool crash or hang | Subprocess isolation, timeout, failure classification |
| Memory pressure on an 8 GB machine (the 20C freeze) | One heavy subprocess at a time; HD-BET without TTA; measured peak resident memory recorded |
| A configured but tampered atlas or weights | SHA-256 pins; mismatch means not configured, and the v1 refusal applies |
| Eligible-but-unvalidated studies reaching inference | The inference switch defaults off; §7.14 disclaimer; latest-run re-verification |
| Non-patient validation not representing tumour anatomy | Stated as a limitation; patient-data validation listed as needing authorisation |
