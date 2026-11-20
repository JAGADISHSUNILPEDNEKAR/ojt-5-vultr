# Item 20 — master execution log

Branch `item20-sri24-preprocessing`, from `f3226dd`. Companion to
`docs/dicom_item20_master_execution_baseline.md`. No case or patient
identifiers appear in this log. All QA thresholds named here are **PROPOSED
engineering safety defaults**, not approved validation criteria.

## §0 Baselines at `f3226dd` (before any Item 20 change)

| Suite | Command | Result |
|---|---|---|
| ML | `.venv/bin/python -m pytest tests` (locked list configured) | 508 passed |
| ML | same, no locked list | 503 passed, 5 skipped |
| Backend | `cd backend && ../.venv/bin/python -m pytest tests -p no:cacheprovider` (run alone) | 1,843 passed, 0 failed, 9 skipped |
| Frontend | `npx vitest run` (no frontend change on the branch) | 65 files; 989 passed, 2 skipped |

Note: the backend baseline ran while Item 20 source edits were being written
in the same tree. The result equals the reference count from the 20I-F audit
exactly, so the edits did not reach that run.

## §1 Engineering decision log

| ID | Decision | Reason |
|---|---|---|
| ED-1 | New profile `clinical-dicom-v2`, used only when a pinned, verified toolchain is configured. Unconfigured or unverified → the unchanged `clinical-dicom-v1` path, which refuses. | Default deployments keep today's behaviour exactly; the v2 path cannot be reached by accident. |
| ED-2 | Greedy and HD-BET run in separate interpreters as subprocesses (`-I`, minimal environment, timeout, one marked JSON result line; see ED-10). | Their dependencies (SimpleITK, torch, nnU-Net) stay out of the application venv; Greedy SIGBUS cannot kill the worker. |
| ED-3 | The SRI24 atlas (CC BY-SA 3.0) and HD-BET weights (CC BY 4.0) are configured paths, verified by SHA-256 at job time, never committed. | Licence terms and repository size. |
| ED-4 | HD-BET 2.0.1 without test-time augmentation, on the atlas-space T1ce; one mask applied to all four modalities. | Matches the training contract (one mask); TTA off keeps CPU time bounded. |
| ED-5 | Native series are reoriented to LPS only (no resampling); each modality is resampled once, by the composed Greedy chain, LINEAR, onto the atlas grid. N4 copies drive registration only. | v1 interpolated twice and refused thick-slice FLAIR. |
| ED-6 | Registration NMI floors and mask plausibility bounds are recorded on every document with `qa_bounds_status: PROPOSED`. | Calibrated on template data only (Phase 2/3); no patient-data calibration is authorised. |
| ED-7 | This build never hands a converted study to segmentation. A study that meets the contract is recorded (`contract_passed: true`, model inputs and checksums kept) and refused for inference with `dicom_inference_handoff_not_enabled`; `inference_eligible` stays false. A draft `dicom_inference_enabled` switch was removed because nothing read it. | Enabling inference on converted clinical studies is an owner decision; external validation (Gate E) is open; §7.14 applies. |
| ED-8 | Values outside the int16 range refuse at `orientation_lps` (`non_finite_pixel_values`) rather than being rescaled. | Preprocessing must not change intensities; the atlas grid is int16. |
| ED-9 | `validate_preprocessing_template.py` is on the script-boundary `LIBRARY_ONLY` allowlist, pinned by a test that it contains no case-data source. | It reads only the SRI24 templates and synthetic subjects derived from them. |
| ED-10 | Runners write one line prefixed `ITEM20_RESULT ` through a saved copy of stdout, with fd 1 redirected to stderr before any tool runs; the engine accepts only the last marked line. | Found in Phase 2 run 1: every template case failed `registration_failure` ("produced no result, exit 0") although Greedy succeeded, because Greedy's C-stdio output was flushed after the JSON line. Regression tests added. |
| ED-11 | NMI floors set to 1.20 (T1ce vs atlas) and 1.10 (modality vs T1ce), PROPOSED. | Template run 3: success 1.589–1.592 / 1.352–1.548; 180° misregistration 1.073; noise 1.005 / 1.002–1.010. The 1.08 / 1.04 placeholders were within 0.007 and 0.03 of failures. Synthetic subjects inflate success NMI; real-scan calibration is not authorised and remains open. A refusal gate fails safe, so the margin goes to the failure side. |
| ED-12 | `disk_ok` measures the nearest existing ancestor of the work folder. | Run 2 crashed on a not-yet-created folder (repeat case). The production pipeline creates the folder first, so it was not affected; direct engine callers were. Test added. |
| ED-13 | The §7.14 fill for v2 (`_summary_v2`) states what actually ran, stage by stage; the v1 wording is unchanged. DISCLAIMER_PREFIX and DISCLAIMER_REST are untouched. | Found in review: the shared summary always said SRI24 and skull stripping "were not run … not in this repository", which would have been false for every v2 study. Tests added. |
| ED-14 | A runner's exception text is logged server-side; only its exception type reaches the stage record (which the study API returns). | Exception messages can carry absolute server paths. `model_inputs` and `toolchain` are stored on the run record but not returned by the study API. Test added. |
| ED-15 | Experimental research-demonstration handoff behind `DICOM_INFERENCE_ENABLED` (alias `ENABLE_DICOM_INFERENCE`), **default off**; only mode `research_demo`. When on, a contract-passing v2 study's four model inputs are re-hashed against the recorded SHA-256 and the `contract_validation` outputs, copied into `input/` via `CaseService.attach_prepared_volume`, validated by the unchanged `complete_case`, and one ordinary PREDICT job is queued for the shared worker. Any mismatch refuses with `dicom_inference_handoff_failed` and removes attached files; no backend → `dicom_inference_unavailable`. Results carry `research_demo` (label "Research Demonstration — Not Clinically Validated"). With the switch off, ED-7 behaviour is unchanged. See `docs/dicom_research_demo_handoff.md`. | Requested for a presentation demo (2026-11-18). Engineering only: enabling it anywhere is OD-1 (owner + supervisor); Gate E stays blocked and Gate F bounds stay PROPOSED. DICOM and NIfTI converge on the same case files, `complete_case`, worker and checkpoint; no second inference path. |
| ED-16 | Operator override `DICOM_QA_NMI_T1CE_MIN` (1.05–2.0; unset = the PROPOSED 1.20) for the T1ce-to-atlas NMI floor only; the 1.10 modality floor and every other check are unchanged. When set, the registration stage records `qa_override` and the handoff note and result provenance say "operator override, not approved". | First real scans (3 UPENN-GBM legacy-validation cases, 2026-11-20): T1ce-to-atlas NMI 1.087 / 1.101 / 1.107, all refused at 1.20, while checkerboard inspection shows correct alignment; modality NMIs 1.123–1.300 pass 1.10. The 1.20 floor was set on template data (ED-11), where a 180° misregistration scored 1.073, so NMI alone does not separate real-scan success from failure: any lowered floor requires a visual check per case. Owner chose a demo-only override (1.08) for local runs. This is not calibration (OD-3) and not an approved criterion (OD-2). |

## §2 Phase 2 evidence: SRI24 registration on template data

Run 3 (`~/ojt5_item20_validation/20261118T112704/results.json`), synthetic subjects built from the pinned atlas by a known rigid transform, FLAIR at 5 mm slices, Greedy 1.4.0.3, 4 threads.

| Case | Outcome | Mean / max error at brain points |
|---|---|---|
| identity | passed | 0.078 mm |
| translate 10 mm | passed | 0.085 mm |
| translate 60 mm | passed | 0.081 mm |
| rotate 5° | passed | 0.111 mm |
| rotate 15° mixed | passed | 0.090 mm |
| rotate 30° mixed | passed | 0.081 mm |
| 45° + 100 mm offset | passed | 0.083 mm |
| upside-down control | refused `registration_quality_failure` (error 130.6 mm) | — |
| noise T1ce control | refused `registration_quality_failure` | — |
| repeat (same input twice) | transforms differ by 0.019 mm mean / 0.025 mm max | — |

Limits: the subjects are the atlas itself, so this checks mechanics, frames and the QA gate, not accuracy on patient scans. A study stored with a 180° flip is refused, never misregistered.

## §2b Phase 3 evidence: skull stripping on template data

Run `~/ojt5_item20_validation/20261118T113427/results.json`, HD-BET 2.0.1, TTA off, device MPS.

| Case | Outcome |
|---|---|
| SRI24 template T1ce | mask passed QA: 1,320.9 ml, 1 component, inside-head 1.00, clear of the grid edge; Dice 0.943 against the pre-2020 CaPTk atlas mask carried onto the current atlas (1,371.3 ml); 614.5 s, child peak RSS 776 MB |
| empty image control | runner completed; refused by QA ("the brain mask is empty") |
| noise image control | runner completed (1.0 ml mask); refused by QA (volume outside the proposed bounds) |

The 800–2200 ml volume bounds are unchanged (PROPOSED). Limits: one non-patient template, no tumour, no pathology; the reference mask is itself an atlas mask, not a manual segmentation. Runtime on CPU (the default device) was not measured; the 1,800 s default timeout may be tight on CPU and is an open item.

## §2c Phase 4 / 6 evidence: raw DICOM to the model-input contract, real tools

Run `~/ojt5_item20_validation/20261118T121452/results.json`. The four synthetic template contrasts were written as 496 axial classic-MR DICOM instances (FLAIR every 5th slice, 5 mm; no identifying attributes), parsed, and run through `app.dicom.pipeline.preprocess` with the real engine (Greedy 1.4.0.3, HD-BET 2.0.1 on MPS).

| Check | Result |
|---|---|
| Profile, status, reason | `clinical-dicom-v2`, `preprocessed`, none |
| Stages | all 9 passed, in `STAGE_ORDER_V2` |
| Eligibility problems | none |
| T1ce → atlas transform | 0.0°, 0.151 mm (the series were on the atlas grid) |
| Model inputs | 240×240×155, int16, LPS, atlas affine, mask inside the head (all four) |
| Correlation with the source inside the mask | t1 0.9994, t1ce 0.9995, t2 0.9995, flair 0.9303 (5 mm → 1 mm interpolation) |
| §7.14 fill | no "was not run" claim |
| Wall time | 308.2 s |

The same series are refused by `clinical-dicom-v1` (`incompatible_reference_space_geometry`), because v1 cannot put a 5 mm FLAIR on a common grid.

Parity with the inference preprocessor (test `test_v2_model_inputs_pass_the_inference_preprocessor_unchanged`): v2 model inputs load in `MODALITY_ORDER`, keep 240×240×155 at 1 mm L/P/S, are z-scored per channel on their own foreground exactly, and engage the 4-voxel union crop. The model was not run.

## §3 Decision register (owner decisions; none taken here)

| ID | Decision needed | Who | Blocks | Engineering default now |
|---|---|---|---|---|
| OD-1 | Whether converted DICOM studies may ever be handed to segmentation, and under what conditions | Owner (+ supervisor) | Any clinical-facing use of v2 output | Not implemented; every converted study refused for inference (ED-7) |
| OD-2 | Approve validation criteria and the registration / brain-mask acceptance thresholds (Gate F, D8) | Owner + supervisor | Gate F | All bounds PROPOSED (ED-6, ED-11) |
| OD-3 | Authorise patient-scan data (and its data-use terms) for calibrating the NMI and mask bounds | Owner; data-use gate | Real-scan calibration | Template-only calibration; open item |
| OD-4 | External multi-site / multi-vendor validation access (D1–D4, D10) | Owner; external | Gate E | Blocked |
| OD-5 | Deployment of the SRI24 atlas (CC BY-SA 3.0) and HD-BET weights (CC BY 4.0): hosting, attribution text, who installs them | Owner | Any deployment with v2 configured | Not shipped; v2 runs only where an operator configures pinned local copies |
| OD-6 | Deployment device and timeout (CPU runtime not measured; MPS skull strip 614 s) | Owner / operator | Production sizing | `cpu`, 1,800 s, 4 threads |

## §4 Acceptance-gate assessment

| Gate | State | Evidence | Limit |
|---|---|---|---|
| A Ingestion | Met (unchanged) | Final regression, each suite run alone after the last code change: backend 1,878 passed / 0 failed / 9 skipped (§0 baseline 1,843 + 35 new); ML 504 passed / 5 skipped, no locked list (baseline 503 + 1 new); frontend unchanged (§0) | — |
| B Preprocessing | Met on non-patient data | §2 (registration: 7 known transforms within 0.08–0.11 mm mean; controls refused), §2b (skull strip Dice 0.943; controls refused), §2c (raw DICOM to contract) | Not measured on patient scans (OD-3) |
| C Provenance | Met | Every v2 stage records software, parameters, input/output SHA-256 and geometry; v2 eligibility contract; tamper tests; §7.14 fill states what ran (ED-13) | — |
| D End to end | Met on non-patient data | §2c; service tests: the full worker path records the run, writes nothing to `input/`, and predict is refused (409) | No handoff to segmentation exists (ED-7, OD-1) |
| E External validation | **Blocked** | — | OD-4 |
| F Governance (approved criteria and thresholds) | **Open** | All bounds PROPOSED | OD-2 |

**Engineering assessment: ENGINEERING COMPLETE — EXTERNAL VALIDATION PENDING**, with the full regression green (row A). Item 20 is **not COMPLETE**: Gate E is blocked and Gate F is open. Nothing here is clinical or regulatory validation, and no segmentation result on a converted study exists.

## §5 Phase status

| Phase | State |
|---|---|
| 0 Baseline | Done |
| 1 Architecture | Done (baseline document) |
| 2 SRI24 registration | Implemented; template validation passed (§2); real-scan NMI calibration open |
| 3 Skull stripping | Implemented; template validation passed (§2b); CPU runtime unmeasured |
| 4 Pipeline integration | Done behind ED-1 / ED-7; end to end with real tools on non-patient DICOM (§2c) |
| 5 Provenance | Done: per-stage records, v2 eligibility, tamper tests, §7.14 fill (ED-13) |
| 6 Parity | Done for the input contract on non-patient data (§2c); the model is not run on converted studies |
| 7 External validation | **Blocked** (OD-4) |
| 8 Tests | Done: 31 v2 pipeline + 4 v2 service tests; 1 script-boundary pin; full suites in §4 |
| 9 Security | Done: subprocess isolation (ED-2), result protocol (ED-10), no server paths in API-visible records (ED-14), template-only validator pinned (ED-9), work folder per attempt, must be empty |
| 10 Documentation | Done: `docs/dicom_preprocessing_contract.md` v2 section; this log; baseline marked where superseded |
| 11 Decision register | §3 |
| 12 Gate assessment | §4 |
