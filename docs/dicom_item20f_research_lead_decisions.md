# Item 20F — Research-lead decision register

> **READ THIS FIRST.** Nothing in this document is a formal approval.
> - Every entry is either an engineering fact verified in the repository, or a
>   **recommendation** written by the technical lead (an AI assistant working
>   for the project owner).
> - No supervisor, institution, ethics board, legal reviewer, NIH Data Access
>   Committee or data provider has seen or approved any of it.
> - No signature, attestation or institutional role is claimed or implied.
> - Where a row says "can proceed", it means only that the work needs no
>   approval because it uses no patient data and changes no approved parameter.

**Written:** 2026-11-18, against commit `ec9faca` plus uncommitted 20A–20F work.
**Source of D1–D10:** `docs/dicom_external_access_readiness.md` §13, copied
verbatim.

### Classification vocabulary

| Class | Meaning |
|---|---|
| `TECHNICAL_RECOMMENDATION` | Methodological position; needs adoption by an authorised person |
| `ENGINEERING_DECISION` | Within the engineering remit; verified by code and tests |
| `INSTITUTIONAL_APPROVAL_REQUIRED` | Only the institution can close it |
| `LEGAL_REVIEW_REQUIRED` | Contract or licence interpretation by an authorised reviewer |
| `DATA_ACCESS_APPROVAL_REQUIRED` | Needs a data provider's or DAC's grant |
| `SUPERVISOR_SIGN_OFF_REQUIRED` | Needs the supervisor's recorded approval |
| `UNRESOLVED_EVIDENCE` | Facts are missing; no one can decide yet |

---

## 1. State reconciliation (verified 2026-11-18)

| Area | Implemented | Tested | Only documented | Blocked | Not independently verified |
|---|---|---|---|---|---|
| DICOM ingest (`clinical-dicom-v1`) | Upload, DICOMweb (optional), de-identification `ingest-dicom-v1`, header-based modality assignment with reader override, LPS, 1 mm resample, refusal codes, provenance document, service-level eligibility override | `backend/tests/test_dicom_*.py`, plus 25 new preflight tests (§4) | — | SRI24 registration and skull stripping are `unavailable` by design; no study is ever inference-eligible | Behaviour on non-synthetic, multi-vendor DICOM |
| SRI24 + brain extraction | **Not in the repository** | — | 20A–20C reports: the atlas (blob `124c8f7f`), Greedy configuration, BrainMaGe and HD-BET evidence | Implementation was never authorised | Multi-site equivalence; software licences for deployment (companion §12) |
| Hold-out guard | Fail-closed external-ID handling (`ml/eval/idmap.py`, `ml/eval/runs.py`) | 48 tests (`tests/test_access_guard_external_ids.py`); full ML suite 498/498 with the real list | Crosswalk governance (Decision E) | Real crosswalk (no custodian or retention rule) | Owner code review; commit |
| Validation protocol | — | — | `docs/dicom_external_validation_protocol_draft.md` (draft) | Thresholds and seed not approved | Everything; it is a draft |
| External data access | — | — | 20D / 20E reports | dbGaP (no eligible sponsor confirmed); EGD (current agreement unread) | Collection-to-accession mapping |

**Engineering findings from the 20F audit (V = verified in code):**

- **F-1 (V). Eligibility does not check software versions.**
  - `inference_eligible()` requires every stage `passed`, a transform checksum,
    a mask checksum and an advisory similarity result.
  - It does **not** require each stage's software version or parameters to be
    recorded, although `target.md` Item 20 requires per-case step, parameter and
    version provenance.
  - **No runtime risk today:** no stage can pass SRI24 or skull stripping, and
    `app/dicom/service.py` forces `inference_eligible = False` regardless.
  - **Recommendation (`ENGINEERING_DECISION`, deferred):** when SRI24 and
    skull-stripping stages are implemented, extend eligibility to require
    non-null `software` and `parameters` on both, and test it. It is not changed
    now, because changing eligibility rules was outside every approved scope
    since 20A.
- **F-2 (V). Guard enforcement covers `ml/` only.**
  - `tests/test_confirmatory_partition.py` scans `ml/` only. Four
    `backend/scripts/` utilities read local NIfTI studies without the guard:
    `build_input_domain_reference.py`, `build_slot_plausibility_reference.py`,
    `notebook_reference.py`, `notebook_parity_check.py`.
  - The local studies they use were checked in 20B: 0 hold-out overlap.
    `prereg_v1.md` §11 already limits the guard to paths that call it.
  - **Recommendation (`TECHNICAL_RECOMMENDATION`):** either route those scripts
    through `check_case_access`, or record the scope limit in the protocol
    register. That is an owner decision because it changes how the scripts are
    run.
- **F-3 (V). How a missing sequence is reported.**
  - A study with one structural sequence missing first goes to
    `awaiting_review` / `ambiguous_modality`, because a remaining series is a
    plausible candidate for the empty slot (for example FLAIR for T2).
  - After a reader confirms only three slots, it is `refused` /
    `missing_required_modality`.
  - It is never eligible in either state. This is the correct fail-closed
    behaviour, and it is now tested.
- **F-4 (V). Defence in depth holds.** Even a forged all-passed document is
  stopped by the service-level override (`service.py`). Every missing or
  non-passed stage blocks eligibility: in the new preflight file, 11
  missing-stage tests and 66 non-passed-stage checks (6 statuses × 11 stages).

---

## 2. D1–D10 decision register

### D1 — "Is an eligible dbGaP PI or sponsor available (professor or senior-scientist equivalent, permanent employee, eRA Commons)?"

| Field | Content |
|---|---|
| Evidence | TCIA and the dbGaP FAQ require a requester "at a level equivalent to a tenure-track professor, or senior scientist" with eRA Commons; trainees "are not permitted to submit data access requests" (V). No eligible person is identified in any project record |
| Recommended position | **dbGaP access is BLOCKED** until a named, eligible PI agrees in writing to sponsor the project. Do not treat a trainee's participation as sponsorship |
| Why preferable | It is the provider's own rule; working around it would invalidate the data use |
| Alternatives | (a) A sponsor at the user's institution. (b) A sponsor at a collaborating institution; their institution then holds the data and the user works as a project member under them. (c) No sponsor, so pursue no controlled data. Trade-off: (b) moves data custody and processing to the sponsor's site |
| Classification | `INSTITUTIONAL_APPROVAL_REQUIRED` |
| Can implementation proceed? | Only non-data work (Track 1) |
| To close | Written confirmation from a named eligible PI (title, permanent appointment, eRA Commons ID) that they will be the dbGaP requester |

### D2 — "Is an institutional Signing Official, registered in eRA Commons, available?"

| Field | Content |
|---|---|
| Evidence | The SO co-signs the request, binds the institution and confirms destruction at close-out (search excerpts of official pages, E). The institution's eRA Commons registration is unknown |
| Recommended position | BLOCKED; ask the institution's research office whether it is registered in eRA Commons and who its SO is |
| Why preferable | No request can route without an SO |
| Alternatives | A sponsor's institution supplies its SO (D1 option b) |
| Classification | `INSTITUTIONAL_APPROVAL_REQUIRED` |
| Can implementation proceed? | No data work |
| To close | The research office names the SO and confirms eRA Commons registration |

### D3 — "Can the institution provide the required research oversight (IRB/ethics as required; data custodian)?"

| Field | Content |
|---|---|
| Evidence | Whether phs004225's Data Use Limitations need IRB approval is unknown, because its consent groups were unreadable (U). No data custodian is designated |
| Recommended position | Assume ethics review **will** be needed until the DUL is known. Designate a named data custodian before any access (Decision E) |
| Why preferable | Fail-closed on ethics; cheaper than retroactive review |
| Alternatives | Rely on the DUL if it is GRU with no IRB requirement; this needs the DUL text first |
| Classification | `INSTITUTIONAL_APPROVAL_REQUIRED` + `UNRESOLVED_EVIDENCE` (DUL) |
| Can implementation proceed? | No data work |
| To close | (1) The phs004225 consent-group DUL, read from dbGaP by an authorised user or from TCIA. (2) The institution's ethics determination. (3) A named custodian |

### D4 — "Can the security and storage controls be met (an IT Director; NIST SP 800-171 or ISO 27001/27002 attestation; local-only processing)?"

| Field | Content |
|---|---|
| Evidence | An IT Director is required and cannot be the PI or SO; users must follow the NIH Security Best Practices with NIST SP 800-171 or ISO attestation (E). The effective date conflicts between official sources (25 Jan 2025 vs 25 Feb 2026). The current machine is a personal 8 GB Mac |
| Recommended position | BLOCKED. A personal laptop should not be assumed to meet an institutional attestation. Processing should happen on institution-controlled, attested infrastructure |
| Why preferable | The attestation is institutional; an individual cannot give it |
| Alternatives | The sponsor's institution's attested environment (D1 option b) |
| Classification | `INSTITUTIONAL_APPROVAL_REQUIRED` |
| Can implementation proceed? | Track 1 work only |
| To close | The IT Director's written statement that the target environment meets the current NIH standard, and the date confirmed against the current NIH notice |

### D5 — "Is the EGD agreement acceptable as an alternative, once the current text is read?"

| Field | Content |
|---|---|
| Evidence | The 2021 licence is CC BY-NC-SA-based, with an added no-redistribution clause (§2(c)) that conflicts with §4(a); adapted material is shareable under NonCommercial/ShareAlike only (V). The current `data_license.pdf` sits behind an account (U). EGD is MNI-registered, so it cannot test DICOM→SRI24 (V) |
| Recommended position | **Do not select EGD for Item 20 validation** (Decision B). At most a separate exploratory model-sensitivity study, after legal review of the current agreement |
| Why preferable | It cannot answer the Item 20 question, and its terms are ambiguous |
| Alternatives | Use EGD exploratorily for layers D–F; the trade-off is legal effort for evidence that does not move Item 20 |
| Classification | `LEGAL_REVIEW_REQUIRED` + `SUPERVISOR_SIGN_OFF_REQUIRED` |
| Can implementation proceed? | No EGD processing |
| To close | The current agreement obtained by an authorised person and interpreted by institutional legal review; supervisor decision on whether an exploratory EGD study is wanted at all |

### D6 — "Which dataset is authorised for the proposed research?"

| Field | Content |
|---|---|
| Evidence | 20D: TCGA-GBM/LGG is the strongest candidate (raw DICOM from 13 named institutions, BraTS-paired, crosswalk available). Every multi-vendor raw source is controlled (V). The UPENN pilot is the same site |
| Recommended position | **TCGA-GBM + TCGA-LGG as primary candidate** (Decision A), conditional on D1–D4, D10 and patient-level overlap clearance. UPENN stays a development / paired-equivalence pilot. BraTS-Africa stays excluded |
| Why preferable | It is the only verified source that tests ingestion, registration and extraction across sites against a paired reference |
| Alternatives | CPTAC-GBM, IvyGAP or ACRIN-FMISO as extensions (small, same access route); RHUH-GBM (2 centres, its own pipeline) |
| Classification | `TECHNICAL_RECOMMENDATION` + `SUPERVISOR_SIGN_OFF_REQUIRED` + `DATA_ACCESS_APPROVAL_REQUIRED` |
| Can implementation proceed? | No |
| To close | Supervisor adoption of the recommendation, then a DAC-approved data access request naming the collections |

### D7 — "Has the hold-out guard passed its remediation tests?"

| Field | Content |
|---|---|
| Evidence | 48 focused tests pass; 30 of them fail on the original guard. Full ML suite with the real locked list: 498 passed, 0 failed (baseline 450). Locked list unchanged (250 IDs, pinned SHA). 20F audit: every `ml/` evaluation and training path reaches the guard through `GuardedCaseSource`, which has no crosswalk path, so external IDs are always refused there. Finding F-2 (scope) recorded |
| Recommended position | **Technically resolved.** Keep the fail-closed design (Decision D) |
| Why preferable | Removes a demonstrated false-clearance path with no change to approved behaviour for BraTS IDs |
| Alternatives | Refuse all non-BraTS IDs with no crosswalk support: simpler, but blocks any future mapped external cohort |
| Classification | `ENGINEERING_DECISION` (engineering complete); an owner code review and commit are still needed |
| Can implementation proceed? | Yes, already implemented; awaiting the owner's commit |
| To close | The owner reviews the diff of `ml/eval/runs.py` and `ml/eval/idmap.py` and commits it |

### D8 — "Have validation criteria (thresholds, sample size, analysis plan) been approved?"

| Field | Content |
|---|---|
| Evidence | The draft protocol has proposed thresholds anchored to 20C-2 (registration median 1.9 mm, Dice ≈ 0.965, T3c WT 0.961 / TC 0.969 / ET 0.944), all labelled PROPOSED; sample size not computed |
| Recommended position | Keep everything PROPOSED. The supervisor approves margins, CI width and the primary extractor before any data access (Decision F) |
| Why preferable | Thresholds set after seeing data are not validation |
| Alternatives | Descriptive-only reporting with no pass/fail; a legitimate, simpler choice that must also be approved in advance |
| Classification | `SUPERVISOR_SIGN_OFF_REQUIRED` |
| Can implementation proceed? | Drafting yes; freezing no |
| To close | A supervisor-signed record of F9–F12 (protocol draft §20) |

### D9 — "Approve the proposed `test_access_control` note (owner act) and a crosswalk storage and retention rule"

| Field | Content |
|---|---|
| Evidence | The register entry `test_access_control` (REG-4, APPROVED 2026-10-30) is unchanged; the proposed note is in the readiness document §11. No crosswalk exists |
| Recommended position | The owner records the note as a formal act. Adopt the crosswalk governance in Decision E: storage outside git with restricted permissions, a named custodian, SHA-pinned versions, a destruction date |
| Why preferable | Keeps the approved register truthful about tightened behaviour |
| Alternatives | Leave the register text as is: defensible, because the behaviour is stricter, but less transparent |
| Classification | `SUPERVISOR_SIGN_OFF_REQUIRED` (owner act) + `INSTITUTIONAL_APPROVAL_REQUIRED` (custodian and retention, if institutional data rules apply) |
| Can implementation proceed? | No real crosswalk; synthetic tests only |
| To close | The owner-act record, and a named custodian with a written retention rule |

### D10 — "Confirm with TCIA which accession and consent group covers each collection"

| Field | Content |
|---|---|
| Evidence | phs004225 covers "most TCIA face datasets" but lists no collections; none of the five collection pages names an accession. ACRIN-FMISO may be trial-specific (V) |
| Recommended position | Ask TCIA, through its help desk, per collection, before drafting any Research Use Statement |
| Why preferable | Avoids an application under the wrong accession or DUL |
| Alternatives | None acceptable; guessing is ruled out (Decision A) |
| Classification | `UNRESOLVED_EVIDENCE` + `DATA_ACCESS_APPROVAL_REQUIRED` |
| Can implementation proceed? | No |
| To close | A written TCIA or dbGaP reply naming the accession and consent group for TCGA-GBM, TCGA-LGG, CPTAC-GBM, IvyGAP and ACRIN-FMISO-Brain. That contact is a human action |

### D1–D10 summary

| ID | Classification | Technically resolved? | Needs |
|---|---|---|---|
| D1 | INSTITUTIONAL_APPROVAL_REQUIRED | No | Eligible PI |
| D2 | INSTITUTIONAL_APPROVAL_REQUIRED | No | Signing Official, eRA Commons |
| D3 | INSTITUTIONAL_APPROVAL_REQUIRED, UNRESOLVED_EVIDENCE | No | DUL text, ethics determination, custodian |
| D4 | INSTITUTIONAL_APPROVAL_REQUIRED | No | IT Director attestation |
| D5 | LEGAL_REVIEW_REQUIRED, SUPERVISOR_SIGN_OFF_REQUIRED | Recommendation made: do not use for Item 20 | Legal review if reconsidered |
| D6 | TECHNICAL_RECOMMENDATION, SUPERVISOR_SIGN_OFF_REQUIRED, DATA_ACCESS_APPROVAL_REQUIRED | Recommendation made: TCGA | Supervisor adoption, DAC grant |
| D7 | ENGINEERING_DECISION | **Yes** (tests pass) | Owner review and commit |
| D8 | SUPERVISOR_SIGN_OFF_REQUIRED | No | Supervisor approval of F9–F12 |
| D9 | SUPERVISOR_SIGN_OFF_REQUIRED, INSTITUTIONAL_APPROVAL_REQUIRED | No | Owner act, custodian |
| D10 | UNRESOLVED_EVIDENCE, DATA_ACCESS_APPROVAL_REQUIRED | No | TCIA / dbGaP reply |

---

## 3. Recommended Research-Lead Positions

> These are **recommendations**. None is a supervisor approval.

**A — External validation cohort.**
- Prioritise TCGA-GBM + TCGA-LGG for independent multi-site validation,
  conditional on all of: verified collection-to-accession mapping (D10),
  controlled-access authorisation (D1–D4, DAC), patient-level overlap clearance
  through a pinned crosswalk, and availability of the four raw structural series.
- It is not called "independent" until overlap is ruled out at patient level.
- phs004225 is not assumed to cover every collection, and eligibility is not
  inferred from a collection name.
- UPENN-GBM stays the development and paired-equivalence pilot. BraTS-Africa
  stays excluded from this pathway.

**B — EGD.**
- Not the primary Item 20 cohort; possibly a separate exploratory
  model-sensitivity study.
- No processing, upload or sharing until the current agreement is reviewed by an
  authorised institutional or legal reviewer.
- The 2021-licence interpretation in the readiness document §6 is
  **provisional**, and the §2(c) / §4(a) conflict is unresolved.

**C — dbGaP access.**
- **BLOCKED.** No eligible sponsor is confirmed.
- No application, and no invented PI, SO, IT Director, affiliation or
  attestation.
- The prerequisites and institutional questions are D1–D4 and D10. Trainee
  participation is not sponsorship.

**D — External-ID overlap guard.**
- Keep the fail-closed `ml/eval/idmap.py` design. It refuses:
  - unmapped identifiers;
  - ambiguous mappings;
  - invalid identifiers;
  - wrong-hash or undeclared-provenance crosswalks;
  - hand-built or tampered crosswalk objects (use-time `verify()`).
- `allowed_disjoint` with `disjoint_basis = crosswalk` happens only when every
  identifier resolves through a pinned crosswalk and the resolved BraTS IDs miss
  the locked list.
- **Residual limit:** the guard cannot tell whether a crosswalk is *true*. It
  only checks that the crosswalk is the declared, pinned version. Truth rests on
  the custodian's sourcing (Decision E).

**E — Crosswalk governance.** A future real crosswalk needs all of the
following, approved **before** it is created:
- a controlled, access-restricted location outside every git repository;
- a named custodian;
- a documented source and version;
- SHA-256 pinning;
- least-privilege file permissions;
- access logging where the platform supports it;
- defined retention and destruction dates;
- no identifiers in application logs, experiment summaries or reports.

Synthetic mappings for tests only, with no real identifiers.

**F — Validation design.**
- Keep the seven layers: (1) ingestion and object integrity, (2) metadata
  modality identification, (3) registration to the training space, (4) brain
  extraction, (5) input-domain and plausibility checks, (6) prediction stability
  and agreement, (7) accuracy against independent annotations.
- No single combined score. Each layer's pass says nothing about another layer.
- All thresholds stay PROPOSED until their evidence, rationale and authorised
  approval are recorded.
- No tuning on the locked hold-out.

**G — Registration and skull-stripping pipeline.** The 20A–20C configuration (CaPTk SRI24 blob `124c8f7f`, picsl-greedy 1.4.0.3, BrainMaGe 1.0.4 / HD-BET 2.0.1) may be implemented only when all of these hold:
1. versions and licences are verified for deployment (companion §12; HD-BET
   deployment terms open);
2. transform direction and the RAS matrix convention are covered by tests (the
   20C-2 RAS finding);
3. registration failures are detected (a frozen detector), not accepted;
4. large-offset and malformed studies are isolated (Greedy in a subprocess, with
   moments initialisation);
5. every transform and parameter is recorded (F-1 extends eligibility to
   require this);
6. non-conformant studies are refused.

Bitwise reproducibility is **not** claimed, because Greedy is non-deterministic
even single-threaded. Define a numerical tolerance from repeat runs and record
the software and environment versions. A different registration method or
skull stripper needs a documented comparison and a separate decision.

**H — Clinical and safety boundary.**
- **No claim of:** clinical validation, diagnostic suitability, regulatory
  compliance, DICOM GSDF calibration, anonymisation (the project performs
  de-identification), or safe clinical or departmental deployment.
- **Input contract:** exactly the four inputs T1, T1ce, T2 and FLAIR.
- **Not added:** no ADC, rCBV, perfusion or MRS features; no prognosis or
  survival output; no per-case confidence percentages; no age or sex covariates
  without a pre-registered retrain and bias evaluation.
- **Sequencing:** Item 21 and Item 22 stay **not started**.
