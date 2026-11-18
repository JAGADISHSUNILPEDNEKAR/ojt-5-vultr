# Item 20E — External data access readiness and hold-out safety

**Status:** access decision record, written 2026-11-18 against commit `ec9faca`
plus uncommitted work. **No access application has been made, no agreement has
been signed or accepted, no provider or institution has been contacted, and no
patient image or DICOM file has been downloaded.**

**Starting evidence:** `docs/dicom_external_validation_feasibility.md` (20D).
**Companion:** `docs/dicom_external_validation_protocol_draft.md`, the draft
validation protocol.

**Evidence labels**

| Label | Meaning |
|---|---|
| **V** | Verified in this milestone: code or tests run, a local file read, or a public document read in full |
| **E** | Stated by an official source, but seen only through a search-result excerpt; the full page refused automated access (§15) |
| **A** | Assumption or inference, with the basis given |
| **U** | Unknown |
| **R** | Recommendation |

---

## 1. Executive decision

| Question | Answer |
|---|---|
| Can the project request dbGaP-controlled TCIA images now? | **No.** dbGaP requires a requester at professor or senior-scientist level, an institution registered in eRA Commons, a Signing Official and an IT Director (§2–§3). None of these is established for this project. Whether the project's institution has them is **U**, and this record does not assume it |
| Is there a verified accession for each candidate collection? | **No.** TCIA names dbGaP study **phs004225** for "most TCIA face datasets" (V). That dbGaP record lists no collection names, and none of the five collection pages names an accession (V). The mapping from collection to accession is **U** until it is confirmed with TCIA or dbGaP |
| Is EGD a usable alternative? | **Conditionally.** It is non-commercial, and the data itself may not be redistributed (V, 2021 licence text). Processing and inference are not prohibited. Sharing adapted material is allowed only on a non-commercial, ShareAlike basis. The **current** agreement could not be read (§6) |
| Is the hold-out guard safe for external identifiers? | **Yes, after the 20E fix (V).** Before the fix, any non-BraTS identifier was cleared as disjoint. Now it is refused unless a pinned crosswalk maps it to exactly one BraTS 2021 ID. 48 new tests pass; the full ML suite passes, 498 of 498 (§10–§11) |
| Is the validation protocol ready? | **Ready for human review as a draft**, not preregistered, with the thresholds still to be approved (§12) |

**Decision (R):** do not request or download external imaging yet. The next
step is entirely human:
1. confirm whether an eligible dbGaP requester and the institutional roles
   exist;
2. confirm with TCIA or dbGaP which accession covers each candidate
   collection;
3. obtain and read the current EGD agreement;
4. approve, or revise, the draft protocol and its thresholds.

---

## 2. dbGaP requester eligibility

| # | Requirement | What the sources say | Label |
|---|---|---|---|
| 1 | Minimum requester qualifications | TCIA: requesters "must be at a level equivalent to a tenure-track professor, or senior scientist". dbGaP FAQ: the PI "must be a tenure-track professor, senior scientist, or equivalent and have a valid eRA Commons account". An NIH page, in a search excerpt: "a permanent employee of their institution at a level equivalent to an academic professor, or a senior researcher". The wording differs between sources | V (TCIA, dbGaP FAQ); E (NIH) |
| 2 | Trainees | TCIA: "Laboratory staff and trainees such as graduate students and postdoctoral fellows are not permitted to submit data access requests in dbGaP. However, they may be part of projects using such data when the projects are overseen by an eligible user." So an eligible PI is required, and trainees can only join as members of that PI's project | V |
| 3 | Institutional affiliation | dbGaP FAQ: "You must have institutional affiliation to apply for access." Foreign organisations can register in eRA Commons (E). Countries of concern under NOT-OD-25-083 (China including Hong Kong and Macau, Russia, Iran, North Korea, Cuba, Venezuela) are barred from NIH controlled-access repositories from 4 April 2025 (V, as quoted on the TCIA policy page). Whether the project's institution is registered is **U** | V / E / U |
| 4 | eRA Commons | The PI needs a valid eRA Commons account (V, dbGaP FAQ). The institution must register in eRA Commons first; registration is done by a person with signature authority (the SO) (E). dbGaP gets SO information through eRA (E) | V / E |
| 5 | Signing Official | The request routes to the institutional SO "for review, approval, and co-signature" before the Data Access Committee (E). The SO is someone with authority to legally bind the institution (E), confirms data destruction at close-out (E), and must use an institutional email (E). The PI may not name themselves as SO (E) | E |
| 6 | IT Director and security | An IT Director with a computer-security background must be named. It may not be the PI, a collaborator, the SO or the IRB (E). Users must follow the *NIH Security Best Practices for Users of Controlled-Access Data*, attesting to NIST SP 800-171, or ISO/IEC 27001/27002 for non-US users (E). NOT-OD-24-157 gives 25 January 2025 as the effective date; NIH's requirements page gives 25 February 2026 for new or renewed agreements. **The dates conflict**; confirm the current one (E/U) | E / U |
| 7 | Data Access Committee | The DAC "reviews the application to confirm that the proposed research use(s) is consistent with the Data Use Limitations (DULs)"; the PI and SO are emailed the decision (V, dbGaP FAQ). The DAC responsible for phs004225 and the review timeline are **U** | V / U |
| 8 | Research Use Statement | Objectives, design and analysis plan, consistent with the dataset's DULs; capped at 2,200 characters (one NIH document) or 2,000 (dbGaP FAQ). A non-technical summary of ≤ 1,100 characters. A Cloud Use Statement only if cloud is used, naming the provider, the security standard and the use. These statements are published on dbGaP (E) | E |
| 9 | IRB / ethics | Depends on the consent group's Data Use Limitation; some DULs carry an IRB-approval requirement. The consent groups and DULs of phs004225 could not be read (**U**). Whether the institution's own ethics policy requires review regardless is **U** | U |
| 10 | Retention and renewal | DAR approvals are "typically granted for a one-year period"; the project "must be reviewed and renewed once a year … even when there are no changes" (V, dbGaP FAQ). Expanding the scope needs a revised Research Use Statement (E) | V / E |
| 11 | Destruction and close-out | At close-out, the requester and approved users destroy "all copies, versions, and Data Derivatives … including cloud copies"; the close-out is done in the dbGaP system, and the SO confirms destruction. Failing to close out can terminate all access, for associated personnel too (E). Approvals cannot move with the PI to another institution (E) | E |
| 12 | External collaborators | Collaborators on one request must be from the requester's institution. Each external site submits its own DAR with the same project title and Research Use Statement (E) | E |
| — | Other obligations | Report incidents within **24 hours** to the NIH Incident Response Team, the DAC and OER/DSPI (E, current model DUC). Do not use the data "alone or in concert with any other information, to identify or contact individual participants" (E). Publication embargo and acknowledgement wording for phs004225: **U** | E / U |

**Not verified from full text.** Several authoritative NIH pages refused
automated reading (403). These are the grants.nih.gov dbGaP page,
NOT-OD-25-083, the security best-practices PDF and the Genomic Data User Code of
Conduct. Every **E** row comes from search excerpts of those or related official
pages, and a person should read the full current text before applying.

---

## 3. Required institutional roles

| Role | Who can fill it | Status for this project |
|---|---|---|
| Principal Investigator (requester) | A permanent employee at professor or senior-scientist level | **U.** The user is not assumed to qualify. A trainee may only be a project member under an eligible PI |
| Signing Official | Someone with legal authority to bind the institution, registered in eRA Commons | **U** |
| IT Director | A senior IT or security official, not the PI, collaborator, SO or IRB | **U** |
| Institution | Registered in eRA Commons; not in a country of concern; able to meet NIST SP 800-171 or ISO 27001/27002 | **U** |
| IRB / ethics committee | As the DUL or local policy requires | **U** |
| Data custodian (R) | Named person responsible for storage, the access log and destruction | Not designated |

This record does not assume that the user's school, or any named institution,
has an eligible PI, a Signing Official, eRA Commons registration or dbGaP
infrastructure.

---

## 4. Candidate datasets and access pathways

| Collection | dbGaP accession | DUL / consent group | Delivery after approval | Notes |
|---|---|---|---|---|
| TCGA-GBM | **U.** phs004225 is plausible (TCIA: "most TCIA face datasets"), not confirmed | U | NCI Data Commons API key + TCIA Data Retriever + the collection's General Commons manifest (V, TCIA policy and collection page) | TCGA's genomic study phs000178 lists no radiology (V); not the route |
| TCGA-LGG | **U** (as above) | U | as above | Page text: login downloads "no longer available via TCIA", yet it still lists a General Commons manifest (V; inconsistent) |
| CPTAC-GBM | **U** (as above) | U | as above | CPTAC study phs001287 lists no radiology (V). The page also links a "Radiology Discovery Cohort" search on the public portal, so which series are public is U |
| IvyGAP | **U** (as above) | U | as above | Clinical/genomic data at ivygap.org needs separate registration (V) |
| ACRIN-FMISO-Brain | **U**. Its row on TCIA's Imaging Clinical Trials page lists no PHS number, though NCTN datasets are said to carry trial-specific PHS numbers (V) | U | as above | May fall under a trial-specific accession instead of phs004225 (A) |

**phs004225 (V, dbGaP record).** "Radiology Imaging Data Containing Faces from
The Cancer Imaging Archive", version v1.p1, 9,605 consented subjects. It
includes radiology that "could be used to reconstruct a 3D volume resembling a
human face" and excludes de-faced images. The record lists no collection names,
and its consent groups and DULs could not be read.

**Required clarification (R):** ask TCIA, through its help desk, which dbGaP
accession and consent group covers each of the five collections, before any
Research Use Statement is drafted. That contact is a human action and was not
made here.

---

## 5. Dataset-specific access restrictions

- **All five (V).** The TCIA collection pages say some data "could potentially
  be used to reconstruct a human face" and point to the NIH controlled-access
  policy. Which individual series are controlled and which are open is not
  stated (U).
- **TCIA hosting change (V).** "TCIA ceased hosting of controlled access
  datasets as of July 8, 2025". dbGaP handles requests and the NCI Cancer
  Research Data Commons handles hosting. The collection pages still show
  manifests, which point to General Commons.
- **Clinical data** (TCGA via GDC, ACRIN CSVs under CC BY 3.0) have their own
  terms, separate from the images (V). This project has no use for them; they
  stay out of scope.
- **CPTAC public subset.** Whether the "Radiology Discovery Cohort" link exposes
  any face-containing series publicly is U. Do not treat it as open without
  confirmation.

---

## 6. EGD agreement assessment

**Sources.**
- **Original licence (V).** The EGD paper's supplementary file `mmc1.pdf`
  (Europe PMC; SHA-256 `2ab9ca7f…`; 7 pages; read with its strike-out / add
  markup rendered).
- **Current provider page (V).** The Health-RI XNAT project page says access is
  by email to the Health-RI service desk, after which "You will then be asked to
  sign the data usage agreement". It adds "ACCESS REQUESTS DIRECTLY THROUGH THE
  XNAT PORTAL WILL NOT BE CONSIDERED", and gives the conditions as
  `data_license.pdf` under Resources → PROJECT_DATA, which only approved
  accounts can open.
- **The current agreement was not read (U).** It may differ from the 2021 text.

**What the 2021 licence is (V).** "comparable to the Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA) license, with the main
adjustment that the data cannot be redistributed". The markup shows:

- **Struck out:** §2(a)(1)(a), the right to "reproduce and Share the Licensed
  Material".
- **Kept:** §2(a)(1)(b), "produce, reproduce, and Share Adapted Material for
  NonCommercial purposes only".
- **Added:** §2(c), "The Licensor prohibits You to reproduce, redistribute or
  Share the Licensed Material, in whole or in part, both for Commercial and
  NonCommercial purposes."
- §2(a)(4) allows "technical modifications".
- **ShareAlike (§3(b)) kept** for adapted material.
- The attribution conditions for sharing the licensed material (§3(a)) are
  struck out.

| Use | Assessment | Basis |
|---|---|---|
| Non-commercial academic research | **Permitted** | §2(a)(1), NonCommercial |
| Image preprocessing | **Permitted** (technical modification; produces adapted material) | §2(a)(1)(b), §2(a)(4) |
| Automated segmentation / model inference | **Not stated explicitly.** Not prohibited; a non-commercial use of licensed material | A |
| Model development / training on EGD | **Not stated.** Not prohibited for non-commercial purposes. Whether trained weights are "Adapted Material" is legally U | U |
| Commercial product validation | **Prohibited** | NonCommercial |
| Retention of derived masks | **Not stated**; no retention or destruction clause in the 2021 text | U |
| Retention of aggregate metrics | **Not stated**; aggregate numbers are unlikely to be licensed material | A |
| Publication of aggregate findings | **Not stated**; not prohibited | A |
| Publication of representative images | **Unclear, treat as prohibited.** Sharing licensed images is prohibited under §2(c); whether a figure counts as "adapted material" is U | §2(c); U |
| Sharing derived data (masks, preprocessed volumes) | **Permitted only as adapted material**: non-commercial, under a BY-NC-SA-compatible licence (ShareAlike). Volumes that are essentially the original images likely fall under §2(c) and are prohibited | §2(a)(1)(b), §3(b), §2(c); A |
| External collaboration | **Not stated.** Giving collaborators the data would be redistribution (§2(c)) and is prohibited. Each collaborator would need their own agreement (A) | §2(c); A |
| Cloud processing | **Not stated** | U |
| Use in a research software project | **Permitted if non-commercial.** The project must not be "primarily intended for or directed towards commercial advantage" | NonCommercial |

**Internal inconsistency (V).** §4(a), which grants the right to "extract,
reuse, reproduce, and Share all or a substantial portion of the contents of the
database for NonCommercial purposes", is **not** struck out. It conflicts with
the added §2(c). The prudent reading is §2(c): no sharing of the data. Ask the
provider to clarify.

**Scientific limitation (unchanged from 20D).** EGD images are already
registered to MNI152 (Elastix affine) and defaced. EGD **cannot** establish the
correctness of the raw-DICOM → SRI24 ingestion pipeline (layers A–C of the
protocol). It is an exploratory cohort for scanner and field-strength diversity
and for model robustness only. Its overlap with the BraTS 2021 hold-out is **U**
(20D §7).

---

## 7. Storage and retention requirements

| Source | Local storage | Retention | Destruction |
|---|---|---|---|
| dbGaP (TCIA controlled) | Only on systems covered by the IT Director's attestation and the NIH security best practices (E) | One-year approval with annual renewal (V) | All copies and data derivatives destroyed at close-out; the SO confirms (E) |
| EGD | Not restricted in the 2021 text (U for the current agreement) | Not stated | Not stated; follow the project rule (R) |
| Project rule (20C-2 precedent) | `~/ojt5_*` outside any git repository, on the internal APFS volume; never on removable exFAT media | For the life of an approved study only | Logged deletion of raw data and skull-on derivatives at study end |

---

## 8. Cloud and external-processing restrictions

- **dbGaP.** Cloud use must be declared in the Data Access Request with the
  provider named and a Cloud Use Statement, which is published, and must meet the
  same security standard (E). Without that, process locally only.
- **EGD.** Cloud use is not stated (U). Do not upload until the current
  agreement is read.
- **Project rule.** No upload of identifiable or controlled imaging to Kaggle,
  Hugging Face, Colab or any third party without a terms review. The local Mac
  has 8 GB of RAM, so heavy jobs run strictly one at a time (20C-2).

---

## 9. Publication and derived-data restrictions

| Item | dbGaP / TCIA | EGD (2021 text) |
|---|---|---|
| Aggregate results | Expected; acknowledgement wording U | Not prohibited (A) |
| Representative images | U (DUC text not read in full) | Treat as prohibited (§6) |
| Derived masks / outputs | Data derivatives must be destroyed at close-out (E), so they cannot be published as data | Shareable only non-commercially under ShareAlike |
| Model weights trained on the data | U | U |
| Re-identification | Prohibited (E) | Not stated; the project prohibits it anyway |

---

## 10. Hold-out guard audit findings (V)

| Finding | Evidence |
|---|---|
| **The defect.** `check_case_access` returned `allowed_disjoint` for any identifier that is not a canonical BraTS 2021 ID | `normalize_case_id` keeps non-BraTS strings; the intersection with the locked list is empty by construction |
| **Concrete bypasses on the old code** | A BraTS 2023+ name reusing a locked case's 2021 number (`BraTS-GLI-NNNNN-000`), `BraTS21_…`, hyphen and space variants, and every TCIA, UPENN or EGD identifier. On the original code, **30 of the 48 new tests fail**; the other 18 test BraTS-only behaviour or the new crosswalk loader |
| **Who calls the guard** | `ml/train/data.py` (`GuardedCaseSource`), `ml/augment/calibration.py`, plus tests. Neither production caller relies on non-BraTS identifiers passing; both read BraTS-layout data. Synthetic fixtures use `BraTS2021_9xxxx`. `tests/test_confirmatory_partition.py` keeps enforcing that every `ml/` reader calls the guard |
| **What did not change** | The locked list (250 IDs, SHA-256 `e0954279…`, file unmodified since 2026-10-17), `LOCKED_TEST_N` / `LOCKED_TEST_SHA256`, the hold-out seed, the freeze gate, `ml/eval/protocol.py`, `docs/research/` |

---

## 11. Remediation

**Implemented (minimal, isolated; V).**

1. **New module `ml/eval/idmap.py`.**
   - `Crosswalk` is loaded only from a CSV with the exact header
     `external_id,brats2021_id`.
   - Every target must be canonical. An external ID may not itself contain a
     BraTS 2021 ID.
   - Repeated rows are refused.
   - The caller must supply a named source, a version and the expected SHA-256.
     A different or edited file is refused.
   - Matching is exact, after trimming outer whitespace only. There is no
     similarity matching, case-folding or format guessing.
   - It ships no mapping data.
2. **Change to `ml/eval/runs.check_case_access`**, via a new optional
   `crosswalk=` argument.
   - Each entry is classified as BraTS-direct, **mapped**, **unresolved**,
     **ambiguous** (more than one BraTS target) or **invalid** (malformed, as
     before).
   - Any unresolved or ambiguous entry is refused, with or without a crosswalk.
   - Two entries resolving to one subject are refused as malformed.
   - A crosswalk object that isn't a verified `Crosswalk` is refused. That covers a hand-built or tampered object: `Crosswalk.verify()` recomputes the hash and checks the targets at use time, as `_verify` does for the locked list.
   - Only a fully resolved request reaches the existing locked-list
     intersection and freeze gate.
3. **Provenance.** Every log entry now adds `n_external`, `n_mapped`,
   `n_unresolved`, `n_ambiguous` and `disjoint_basis` (`direct_ids` or
   `crosswalk`), plus the crosswalk's source, version and SHA-256 when one is
   used.
   - `allowed_disjoint` therefore always means an explicit determination, never
     an inability to find overlap.
   - Logs still hold counts and hashes only. A test checks that no external or
     BraTS identifier reaches the log.
4. **The five outcomes in the 20E brief:**
   - confirmed disjoint → `allowed_disjoint`;
   - confirmed overlap → refused (or the freeze gate);
   - unresolved → refused;
   - ambiguous → refused;
   - invalid → refused as malformed.

**Tests (V).**

- `tests/test_access_guard_external_ids.py`: 48 tests covering every case
  listed in the 20E brief, including both production callers and tampered
  crosswalk objects.
- Full ML suite with the real locked list configured: **498 passed, 0 failed,
  0 skipped**. Baseline on the original guard: 450 passed, so no existing test
  changed or broke.
- Without the external list: 493 passed, 5 skipped.

**Not implemented: needs owner decisions (R).**

- **A real crosswalk.** No mapping from real identifiers was created. Building
  one from the TCIA crosswalk (`BraTS2021_MappingToTCIA.xlsx`, CC BY 4.0, local
  outside git) needs an approved storage location outside git and a retention
  rule. Note that 351 training rows (65 locked) share one placeholder patient
  value. Exact matching makes these **ambiguous**, so they fail closed, which is
  the intended behaviour.
- **Register wording.** The approved register entry `test_access_control`
  (REG-4) is unchanged; the fix only tightens behaviour it already describes
  ("fails closed"). Proposed note for an owner act: *"Entries that are not BraTS
  2021 IDs are refused unless a pinned crosswalk (`ml.eval.idmap`) maps each to
  exactly one BraTS 2021 ID (Item 20E)."* `prereg_v1.md` §11 can be updated in
  the same act.
- **Crosswalk load failures** (missing, corrupted or version mismatch) raise
  `CrosswalkError` in the caller before the guard is called, so they are not in
  the access log. A wrapper that logs them is optional, and its design is the
  owner's choice.

---

## 12. External validation protocol readiness

`docs/dicom_external_validation_protocol_draft.md` covers every required element
(research question through publication limits), across layers A–G. It is a
**draft, not preregistered**. Every threshold is a labelled proposal anchored to
20C-2. Each decision is tagged by who must approve it, and the items to freeze
before cohort selection are listed. **Readiness: ready for supervisor and
sponsor review; not ready to execute** (no data access, no approved thresholds).

---

## 13. Outstanding user and institutional decisions

| # | Decision | Owner | Status |
|---|---|---|---|
| D1 | Is an eligible dbGaP PI or sponsor available (professor or senior-scientist equivalent, permanent employee, eRA Commons)? | User, with the institution | **Open** |
| D2 | Is an institutional Signing Official, registered in eRA Commons, available? | Institution | **Open** |
| D3 | Can the institution provide the required research oversight (IRB/ethics as required; data custodian)? | Institution | **Open** |
| D4 | Can the security and storage controls be met (an IT Director; NIST SP 800-171 or ISO 27001/27002 attestation; local-only processing)? | Institution IT | **Open** |
| D5 | Is the EGD agreement acceptable as an alternative, once the current text is read? | User and supervisor | **Open**; the current agreement has not been read |
| D6 | Which dataset is authorised for the proposed research? | User and supervisor, plus the data provider | **Open** |
| D7 | Has the hold-out guard passed its remediation tests? | User review of §11 | **Tests pass (V); owner review and commit pending** |
| D8 | Have validation criteria (thresholds, sample size, analysis plan) been approved? | Supervisor | **Open**; the draft protocol is ready for review |
| D9 | Approve the proposed `test_access_control` note (owner act) and a crosswalk storage and retention rule | User | **Open** |
| D10 | Confirm with TCIA which accession and consent group covers each collection | User (a human contact) | **Open** |

---

## 14. Go / no-go conditions for data access

**GO only when all of these hold:** D1–D8 resolved in writing; for dbGaP, an
approved DAR naming this project and the exact collections; for EGD, the current
agreement read and signed by an authorised person; the guard fix committed by
the owner; a pinned crosswalk approved for the chosen dataset (if it is mapped
to BraTS); the protocol's FREEZE items (protocol draft §20) frozen and hashed;
the storage, retention and destruction plan recorded; the sequential-compute
plan and memory guard in place.

**NO-GO if any of these hold:**
- any requirement is met only by assumption;
- the requester is ineligible;
- the use would be commercial;
- the plan needs cloud processing that the terms don't permit;
- a cohort includes unresolved or ambiguous identifiers;
- thresholds would be set on the confirmatory cohort;
- the plan would consume BraTS-Africa (reserved);
- any FREEZE item is still open.

### Access decision checklist

- [ ] Is an eligible dbGaP PI/sponsor available?
- [ ] Is an institutional Signing Official available?
- [ ] Can the institution provide the required research oversight?
- [ ] Can the required security and storage controls be met?
- [ ] Is an EGD agreement acceptable as an alternative?
- [ ] Which dataset is authorised for the proposed research? ____________
- [x] Has the hold-out guard passed its remediation tests? *(tests pass, V; owner review and commit still required)*
- [ ] Have validation criteria been approved?

---

## 15. Sources

Read 2026-11-17/18.

**Read in full (V)**
- TCIA NIH Controlled Data Access Policy — https://www.cancerimagingarchive.net/nih-controlled-data-access-policy/
- TCIA collection pages — https://www.cancerimagingarchive.net/collection/tcga-gbm/ , /tcga-lgg/ , /cptac-gbm/ , /ivygap/ , /acrin-fmiso-brain/
- TCIA Imaging Clinical Trials — https://www.cancerimagingarchive.net/imaging-clinical-trials
- dbGaP phs004225 — https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs004225
- dbGaP phs000178 — https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs000178
- dbGaP phs001287 — https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs001287
- dbGaP FAQ — https://dbgap.ncbi.nlm.nih.gov/FAQs/data-content/ ; https://dbgap.ncbi.nlm.nih.gov/aa/landing/
- EGD licence (2021 supplementary `mmc1.pdf`) via Europe PMC — https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8203723/supplementaryFiles ; paper doi 10.1016/j.dib.2021.107191
- Health-RI XNAT EGD project page — https://xnat.health-ri.nl/app/template/XDATScreen_report_xnat_projectData.vm/search_element/xnat%3AprojectData/search_field/xnat%3AprojectData.ID/search_value/egd

**Search excerpts only (E); the full pages refused automated access (HTTP 403) and need human reading**
- How to Request and Access Datasets from dbGaP — https://grants.nih.gov/policy-and-compliance/policy-topics/sharing-policies/accessing-data/dbgap
- dbGaP request procedures — https://dbgap.ncbi.nlm.nih.gov/aa/dbgap_request_process.pdf
- dbGaP FAQ, data access requests — https://dbgap.ncbi.nlm.nih.gov/beta/FAQs/data-access-requests/
- NIH Data Use Certification Agreement — https://grants.nih.gov/policy-and-compliance/policy-topics/sharing-policies/accessing-data/certification-agreement
- Model DUC (Ver. January 25, 2025), example study DUC — https://dbgap.ncbi.nlm.nih.gov/aa/wga.cgi?view_pdf=&stacc=phs000424.v10.p2
- NOT-OD-24-157 — https://grants.nih.gov/grants/guide/notice-files/NOT-OD-24-157.html
- Requirements for NIH Controlled-Access Data Repositories and Users — https://grants.nih.gov/policy-and-compliance/policy-topics/sharing-policies/accessing-data/requirements
- NIH Security Best Practices for Users of Controlled-Access Data — https://grants.nih.gov/sites/default/files/flmngr/NIH-Security-BPs-for-Users-of-Controlled-Access-Data.pdf
- NOT-OD-25-083 — https://grants.nih.gov/grants/guide/notice-files/NOT-OD-25-083.html (country list as quoted by TCIA)
- eRA Commons registration — https://www.era.nih.gov/register-accounts/create-and-edit-an-account.htm

**Repository**
- `ml/eval/runs.py`, `ml/eval/idmap.py`, `tests/test_access_guard_external_ids.py`, `tests/test_access_guard.py`
- `ml/eval/protocol.py` (`test_access_control`, `external_cohort`), `docs/research/prereg_v1.md` §11
- `docs/dicom_external_validation_feasibility.md`
