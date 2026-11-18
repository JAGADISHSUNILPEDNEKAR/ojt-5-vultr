# Item 20D — Multi-site external validation: feasibility and protocol design

**Status:** research and planning only. Written 2026-11-17 against commit
`ec9faca`.

**What this milestone did not do.** No patient images or DICOM were downloaded,
no inference was run, and no application code, model, checkpoint, `target.md`
or `roadmap.md` was changed. No case or patient identifier appears in this
document; overlap results are aggregate counts.

**Companion to:** `docs/dicom_registration_skull_stripping_feasibility.md`
(20A–20C, uncommitted), which holds the evidence baseline summarised in §2.

**Evidence labels**

| Label | Meaning |
|---|---|
| **V** | Verified in this investigation: repository code read, local metadata computed, or a public metadata API queried |
| **E** | Stated by a primary or official source, cited in §18 |
| **A** | Assumption or estimate; the basis is given |
| **U** | Unknown; could not be verified |
| **R** | Recommendation |

---

## 1. Executive summary

**Is multi-site validation of Item 20 feasible now? Not with data this project
can obtain today without an access application.**

- **No usable public multi-vendor raw DICOM.** Anonymous NBIA lists exactly two
  human brain-MR collections (V): UPENN-GBM (the 20C-2 source, same site) and
  ReMIND. ReMIND blanks the manufacturer on every series and replaces the
  original series descriptions with curator labels (V). It therefore cannot
  test vendor coverage or metadata-based modality assignment.
- **Every collection that combines raw DICOM with several sites or vendors is
  controlled access.** This covers TCGA-GBM, TCGA-LGG, CPTAC-GBM, IvyGAP,
  REMBRANDT, ACRIN-FMISO-Brain, ACRIN-DSC-MR-Brain, Burdenko-GBM-Progression,
  RHUH-GBM (DICOM part), LGG-1p19qDeletion, QIN-GBM-Treatment-Response and
  Brain-Tumor-Progression, all under the NIH Controlled Data Access Policy (E).
  - TCIA stopped hosting controlled datasets on 8 July 2025. Requests now go
    through dbGaP (mostly PHS004225) (E).
  - The requester must hold a senior position: "a level equivalent to a
    tenure-track professor, or senior scientist". Trainees cannot apply
    themselves (E).
- **The public multi-vendor sources are processed NIfTI.** These are EGD,
  LUMIERE, MU-Glioma-Post, UCSD-PTGBM and UCSF-PDGM. Processed data cannot
  establish that raw-DICOM ingestion is correct. At most it covers parts of the
  registration, brain-extraction and model-sensitivity layers.

**Strongest candidate to investigate first: TCGA-GBM together with TCGA-LGG,
through dbGaP (R).** It is the only verified source with all of the following:

- raw DICOM from 8 + 5 named institutions, described as "extremely
  heterogeneous in terms of scanner modalities, manufacturers and acquisition
  protocols" (E);
- a BraTS 2021 processed counterpart for the mapped cases, giving the same
  paired design as 20C-2;
- a patient-level crosswalk to BraTS 2021 IDs, so the hold-out can actually be
  cleared (V).

The blocker is eligibility for access, not the science.

**Alternative that needs no NIH application: the Erasmus Glioma Database
(EGD).**

- What it offers: 774 patients scanned on Siemens (347), Philips (254), GE
  (172) and Toshiba (1), at 0.5–3 T (E). It is distributed under a data-use
  agreement.
- Its format: NIfTI already affinely registered to MNI152 and defaced. The skull
  is mostly kept, and HD-BET brain masks are supplied (E).
- What it can test: brain extraction and model sensitivity across vendors and
  field strengths.
- What it cannot test: DICOM ingestion, or registration from native space.

**What remains unknown**

1. Whether the project owner, or a sponsor, is eligible to request dbGaP
   access.
2. Vendor and field-strength counts for each candidate. The pages only say
   "heterogeneous"; the counts need series metadata after access.
3. Patient-level overlap between the BraTS 2021 hold-out and any dataset outside
   the named TCIA collections. 65 hold-out cases have no public patient
   identity (V).
4. Defensible reference masks outside UPenn-style manually reviewed data.

**Current Item 20 decision, unchanged:** feasible in principle, pending
multi-site validation. Item 20 stays **partial / blocked** in `target.md`.

---

## 2. Current Item 20 evidence baseline

Verified against the repository and the companion report (V unless noted).

| Element | State |
|---|---|
| `target.md` Item 20 status | **partial / blocked**. "SRI24 registration and skull stripping are not in this repository, so no study is inference-eligible and input similarity is recorded as `not_run`" (target.md §4 item 20, §8) |
| Implemented (`docs/dicom_preprocessing_contract.md`) | `clinical-dicom-v1`: classic MR only; uncompressed transfer syntaxes; de-identification profile `ingest-dicom-v1`; modality assignment from headers; slices ordered by `ImagePositionPatient`; LPS reorientation; 1 mm linear resampling |
| Refused stages | SRI24 registration (`missing_required_training_contract_parameter`) and skull stripping (`missing_preprocessing_dependency`); `inference_eligible` stays false |
| Input-similarity check (`docs/input_domain_check.md`) | Advisory `bulk_fraction` statistic against **7** BraTS 2021 reference studies. Never gates; `not_run` on DICOM until the contract exists |
| 20B (companion §15) | The training grid is the current CaPTk SRI24 atlas (blob `124c8f7f`). Greedy is characterised: matrices are RAS, moments initialisation is needed, Greedy must run in a subprocess, and results are not bit-deterministic |
| 20C-2 pilot (companion §17), 30 UPENN-GBM cases, 0 hold-out overlap | Registration: intensities preserved; median pose offset ≈ 1.9 mm / 1.6°; r ≥ 0.98 in all cases after undoing one rigid. Brain masks: BrainMaGe ≈ HD-BET Dice ≈ 0.965 vs released (−3% / +1% volume); SynthStrip dropped for memory |
| 20C-2 model sensitivity | Mask choice changes prediction agreement by < 0.001. T3b (pose aligned): WT 0.963 / TC 0.984 / ET 0.967. T3c (as-built pipeline, mapped back): WT 0.961 / TC 0.969 / ET 0.944; 3/30 cases WT < 0.9; volumes −6.9% to +3.7% |
| 20C-2 data | All raw DICOM, reconstructions, masks and released cases deleted (companion §17.7) |

**Limits of the baseline.**

- One site and one vendor family: the pilot's 30 cases were all Siemens.
- Pre-operative glioblastoma only.
- BraTS training cases; prediction agreement is not segmentation accuracy.
- UPENN-GBM is 32% of the training cohort.
- The intra-pipeline evidence is agreement with the BraTS release. It does not
  validate against any independently established ground truth.

### 2.1 Inconsistencies between `target.md` and `roadmap.md` (V; not edited)

1. **Item 19 status.** `roadmap.md` §7 ("P3 — defer") still lists "Postgres +
   object storage and multi-instance". It also says "The single-worker
   in-process queue and SQLite still cannot serve concurrent readers". However,
   `roadmap.md` §9 and `target.md` §8 record Item 19 (PostgreSQL + external
   queue) as **done**. Only object storage and multi-instance remain plausibly
   deferred.
2. **Item 20 staleness.** Both documents describe Item 20 only as of the
   ingest implementation. Neither references the 20A–20C feasibility evidence,
   which exists only in an uncommitted document. That is not a contradiction;
   status wording should change only after review, and this milestone does not
   change it.

Both are recorded for owner review.

---

## 3. Research questions

**Primary.** Can the existing DICOM ingestion, plus the SRI24 / brain-extraction
design established in 20A–20C, bring clinical MRI from independent institutions
and scanner vendors into the input domain the four-modality segmentation model
expects? That domain is T1, T1ce, T2 and FLAIR; 1 mm isotropic; LPS; SRI24;
skull-stripped with one shared mask. Does it refuse studies it cannot bring
there?

Secondary questions, each with the layer it belongs to (§7):

| # | Question | Layer |
|---|---|---|
| Q1 | Does header-based series identification and modality assignment work on other vendors' naming conventions, and does it refuse ambiguous or missing series? | A |
| Q2 | Is rigid registration to SRI24 stable across vendors, field strengths and slice thicknesses up to 5 mm, and is its failure detectable? | B |
| Q3 | Do the brain-extraction candidates (BrainMaGe 1.0.4, HD-BET 2.0.1) keep their 20C-2 behaviour across vendors, at 1.5 T and with 2D thick-slice acquisitions? | C |
| Q4 | Do the outputs pass the technical contract checks, and where do they fall on the input-similarity statistic? | D |
| Q5 | Where a reference processed version exists, does the model's prediction on the pipeline's output agree with its prediction on the reference version, by site and by vendor? | E |

**Out of scope, kept separate.** These are not Item 20 preprocessing questions:

- whether the model segments other tumour populations correctly;
- clinical validity;
- regulatory status.

---

## 4. Dataset discovery methodology

1. **Repository audit (V).** `target.md`, `roadmap.md`, the 20A–20C report,
   `docs/input_domain_check.md`, `docs/dicom_preprocessing_contract.md`,
   `ml/eval/runs.py` (`check_case_access`, `normalize_case_id`,
   `LockedCaseList`) and `ml/eval/protocol.py` (hold-out and external-cohort
   parameters).
2. **Public metadata (V).** NBIA v1 `getCollectionValues` (anonymous), and
   `getSeries?Modality=MR` for UPENN-GBM and ReMIND. These are series-level
   header fields only: manufacturer, model, series description, counts and
   licence.
   - Stored outside the repository in `~/ojt5_item20d/metadata/`.
   - Aggregates in `~/ojt5_item20d/results/overlap_aggregates.json`.
3. **Local metadata (V).** The TCIA crosswalk `BraTS2021_MappingToTCIA.xlsx`
   (downloaded in 20C step 1; CC BY 4.0) was joined against the locked hold-out
   list loaded and SHA-verified through `LockedCaseList.load()`. Only counts were
   printed.
4. **Official pages (E).** The TCIA collection page for each candidate and
   TCIA's NIH Controlled Data Access Policy page.
5. **Primary papers (E).** EGD (Data in Brief 2021) and LUMIERE (Scientific Data
   2022), read through the Europe PMC full-text API because PMC blocks automated
   reads. The BraTS 2021 paper (arXiv 2107.02314) was read for its institution
   list.
6. **Not done.** No dataset was downloaded, no access request was filed, and no
   image was read.

---

## 5. Candidate dataset comparison

Format classes:

| Class | Meaning |
|---|---|
| **RAW** | raw DICOM |
| **MIN** | converted, minimally processed NIfTI |
| **SS** | skull-stripped research NIfTI |
| **BR** | fully preprocessed, BraTS-style (atlas-registered and skull-stripped) |
| **PAIR** | paired raw and processed versions of the same studies |

Counts are from each TCIA collection page or primary paper (E) unless marked V.

| Dataset (institution) | Subjects | Sites | Vendors (evidence) | 4 structural seqs | Format | Seg labels | Population | Access | Licence |
|---|---|---|---|---|---|---|---|---|---|
| **TCGA-GBM** (TCGA; 8 named hospitals) | 262 | 8 | "extremely heterogeneous … manufacturers" (E); counts U | U on page; BraTS-mapped cases have all 4 | RAW; PAIR via BraTS 2021 for 135 mapped (V) | BraTS labels for mapped cases (E) | GBM; baseline "pre-surgical" | **dbGaP controlled** | NIH Controlled Data Access Policy |
| **TCGA-LGG** (5 named hospitals) | 199 | 5 | as TCGA-GBM (E) | as above | RAW; PAIR for 108 mapped (V) | as above | LGG; pre-surgical | **dbGaP controlled**; "no longer available via TCIA" | NIH CDA |
| **CPTAC-GBM** (4 named sources) | 70 (radiology) | 4 | "heterogeneous" (E) | U | RAW; PAIR for 39 mapped (V) | U | GBM; pre-diagnosis and follow-up | **dbGaP controlled** | NIH CDA |
| **IvyGAP** (Ivy Glioblastoma Atlas Project; institution U on page) | 39 | U | U | U | RAW; PAIR for 34 mapped (V) | U | GBM; pre-, post-op, follow-up | **dbGaP controlled** | NIH CDA |
| **ACRIN-FMISO-Brain** (ACRIN 6684 trial) | 45 | multi-site trial; count U | Philips 3T 12, GE 3T 12, Siemens 3T 2, Siemens 1.5T 5 (E) | yes (protocol list) | RAW; PAIR for 4 mapped (V) | dT1 enhancing VOI masks | GBM, post-resection baseline, longitudinal | **dbGaP controlled** | NIH CDA |
| **ACRIN-DSC-MR-Brain** (ACRIN 6677 / RTOG 0625) | 123 | trial; U | U | yes (standard protocol) | RAW | none stated | **recurrent** GBM | **dbGaP controlled** | NIH CDA |
| **Burdenko-GBM-Progression** (Moscow) | 180 | "different sites" | "4 vendors" (E); counts U | yes at RT planning | RAW (native space) | RTSTRUCT GTV/CTV/PTV | GBM, post-op RT, follow-up | **dbGaP controlled** | NIH CDA |
| **RHUH-GBM** (Valladolid) | 40 | 2 centres, 3 scanners | U on page | yes | RAW (controlled) + BR NIfTI (CC BY; SRI24 via FLIRT, SynthStrip) = PAIR, different pipeline | expert-corrected | GBM pre-op, early post-op, recurrence | DICOM controlled; NIfTI public | NIH CDA / CC BY 4.0 |
| **REMBRANDT** | 130 | U | U | "multi-sequence"; U | RAW | external (NITRC) | LGG and malignant glioma, pre-surgical | **dbGaP controlled** | NIH CDA |
| **LGG-1p19qDeletion** (Mayo) | 159 | U | U | U (T2 segmentations) | RAW + DICOM-SEG | T2 abnormality | LGG, pre-op | **dbGaP controlled** | NIH CDA |
| **QIN-GBM-Treatment-Response** (MGH) | 54 | U | Siemens Trio 3T (E) | yes | RAW | none stated | GBM post-op, pre-therapy (test-retest) | **dbGaP controlled** | NIH CDA |
| **Brain-Tumor-Progression** | 20 | U | U | yes | RAW (co-registered to T1+C) | binary masks | GBM post-CRT, progression | **dbGaP controlled** | NIH CDA |
| **ReMIND** (Brigham; pre-op "multiple institutions") | 114 | multiple, count U | **manufacturer blanked on all 670 MR series** (V) | native T1 in ≤ 14 pre-op subjects (V) | RAW, defaced; descriptions curator-normalised (V) | manual whole tumour | surgical brain tumours; pre-op and intra-op | **public** | CC BY 4.0 |
| **UPENN-GBM** (UPenn) | 630 | 1 | Siemens 622 subjects, GE 8 (V) | yes for most | RAW (defaced) + BR = PAIR | expert-corrected | de novo GBM | **public** | CC BY 4.0 |
| **EGD** (Erasmus MC) | 774 | 1 (multi-scanner) | Siemens 347, Philips 254, GE 172, Toshiba 1; 3T 83, 1.5T 571, 1T 110, 0.5T 6 (E) | yes, inclusion criterion | MNI-registered (Elastix affine), defaced, skull largely kept; HD-BET masks (E) | WT: 374 manual, 400 automatic | glioma grade II–IV, pre-op | DUA via Health-RI XNAT | DUA (terms U); paper CC BY |
| **LUMIERE** (Inselspital Bern) | 91 (638 studies) | 1 | Siemens 95%, Philips 3%, GE 2% of images (E) | yes | SS, native coordinates, unregistered (HD-BET) (E) | automated (DeepBraTumIA, HD-GLIO-AUTO) | GBM, longitudinal post-op | Figshare | CC BY 4.0, "non-commercial purposes" only |
| **MU-Glioma-Post** (Missouri) | 203 | 1 | Siemens 97.5%, GE 2.0%, Philips 0.5% (E) | yes | BR (SRI24, 1 mm, skull-stripped) | nnU-Net, neuroradiologist-refined | post-treatment glioma | public | CC BY 4.0 |
| **UCSD-PTGBM** (UCSD) | 178 | 2 | GE Signa HDx / Discovery MR750, 3T (E) | T1, T1ce, FLAIR (T2 not listed) | MNI 1 mm, nnU-Net masked | neuroradiologist-approved | post-treatment HGG | public | CC BY 4.0 |
| **UCSF-PDGM** (UCSF) | 495 | 1 | GE Discovery 750 3T (E) | yes | SS, co-registered; "We cannot provide original DICOM data" | corrected, 2 reviewers | diffuse glioma grade 2–4, pre-op | public | CC BY 4.0 |
| **BraTS-Africa** | 146 (95 gliomas) | several African centres | U | yes | BR | yes | adult glioma and other CNS | public (TCIA) | CC BY 4.0 (per `protocol.py`) |
| **BraTS 2023+ GLI (Synapse)** | — | — | — | yes | BR | yes | pre-op glioma | Synapse DUA | challenge terms |

Notes on individual rows:

- **IvyGAP institution.** Not stated on the TCIA page, and not verified here (U).
- **UPENN-GBM vendors (V).** The NBIA manufacturer field gives 618 subjects as
  "SIEMENS" and 4 as "Siemens HealthCare GmbH", which is 622 Siemens, plus 8 GE.
- **UCSF-PDGM count.** 495 is the corrected patient count.
- **BraTS-Africa** is reserved as the project's secondary confirmatory cohort
  (§7, §15). It is listed for completeness and **excluded from 20D use**.
- **BraTS 2023+ GLI** overlaps BraTS 2021 (§7). Excluded.

**What each class can establish (R).**

| Class | Layer A (ingest) | Layer B (registration) | Layer C (extraction) | Layer D (domain) | Layer E (model) |
|---|---|---|---|---|---|
| RAW + PAIR (TCGA, CPTAC, IvyGAP, ACRIN-FMISO, RHUH, UPENN) | yes | yes, vs the reference | yes, vs the reference mask | yes | paired agreement |
| RAW only (Burdenko, ACRIN-DSC, REMBRANDT, QIN, LGG-1p19q, ReMIND) | yes | stability and failure detection only | plausibility only, no reference | yes | single-arm only |
| Atlas-registered, skull on (EGD) | no | partial (MNI→SRI24, not native) | yes; the HD-BET mask is not independent truth | yes | single-arm, or vs EGD masks |
| Skull-stripped native (LUMIERE, UCSF-PDGM) | no | yes (native→SRI24 of stripped images) | no | yes | single-arm |
| BraTS-style (MU-Glioma-Post, UCSD-PTGBM, BraTS-Africa) | no | no | no | input-similarity only | model behaviour only, not Item 20 |

---

## 6. Data availability and access restrictions

- **The controlled-access route changed (E).** TCIA "ceased hosting of
  controlled access datasets as of July 8, 2025".
  - Requests go to dbGaP. Most TCIA face datasets fall under **PHS004225**
    ("Radiology Imaging Data Containing Faces from The Cancer Imaging Archive").
  - Download then uses an NCI Data Commons API key and the TCIA Data Retriever.
  - The requester must be "a level equivalent to a tenure-track professor, or
    senior scientist".
  - The policy page cites NOT-OD-25-083 (April 2025), which restricts access
    from certain countries.
  - The collection pages still show download buttons next to the NIH licence,
    which is inconsistent with the policy page. Treat the current route as the
    dbGaP one, and confirm it before applying (U).
- **Why these collections are restricted (E).** Each collection page says some
  data "could potentially be used to reconstruct a human face."
- **Public raw DICOM is limited to UPENN-GBM and ReMIND (V).** Both are CC BY
  4.0. UPENN-GBM is the 20C-2 site, so it is not independent. ReMIND cannot
  support vendor coverage or header-based modality assignment (§5).
- **Processed public alternatives:**
  - **EGD**: a supplementary data usage agreement on the Health-RI XNAT server
    (E). Its terms were not read (U).
  - **LUMIERE**: CC BY 4.0 with a non-commercial restriction (E).
  - **MU-Glioma-Post, UCSD-PTGBM and UCSF-PDGM**: CC BY 4.0 (E).
- **Cloud and removable storage.**
  - For the controlled collections, dbGaP data-use certification normally
    restricts storage and transfer to approved environments (A; read the actual
    Data Use Certification before any download).
  - For EGD, check the DUA (U).
  - For CC BY data there are no storage restrictions beyond attribution (E).
    The project's own rule still applies: identifiable head imaging is not moved
    to removable or cloud storage without review.

---

## 7. Hold-out overlap analysis

**What the guard can and cannot do (V).**

- `check_case_access` compares a request with the 250 locked BraTS 2021 IDs.
- `normalize_case_id` turns any string containing a BraTS 2021 ID into
  `BraTS2021_NNNNN`, and **keeps every other ID unchanged**.
- So a request made of external identifiers (TCIA, UPENN, EGD, Synapse) always
  returns `allowed_disjoint`. **That result is not a clearance.** External
  subjects must first be mapped to BraTS 2021 IDs through a crosswalk, and any
  subject that cannot be mapped must be treated as uncleared.
- Recommendation (R, not implemented): a future access helper should refuse
  non-BraTS identifiers unless they come with a crosswalk mapping.

**Hold-out composition by source (V; locked list SHA-verified; all 250 matched
in the crosswalk).**

| Source | BraTS 2021 rows mapped to TCIA patients (training / validation) | Locked hold-out |
|---|---|---|
| UPENN-GBM | 447 (403 / 44) | 83 |
| UCSF-PDGM | 299 (263 / 36) | 58 |
| TCGA-GBM | 135 (102 / 33) | 19 |
| TCGA-LGG | 108 (65 / 43) | 13 |
| CPTAC-GBM | 39 (33 / 6) | 6 |
| IvyGAP | 34 (30 / 4) | 6 |
| ACRIN-FMISO-Brain | 4 (4 / 0) | 0 |
| **No TCIA patient ID**: UPENN-GBM_Additional, UCSF-PDGM_Additional, private Collections 1, 3, 4, 5, 7, 9 | 413 rows (351 / 53 / 9 other) | **65** (23 UPENN-Additional, 21 UCSF-Additional, 21 private) |

**What this means for each candidate.**

1. **Named TCIA collections** (TCGA-GBM, TCGA-LGG, CPTAC-GBM, IvyGAP,
   ACRIN-FMISO). Clearance is possible at the patient level for mapped
   patients. Exclude the locked patients and **every study of those patients**,
   including other timepoints.
   - Unmapped patients in these collections (for example TCGA-GBM: 262 on TCIA,
     135 mapped) are not BraTS 2021 cases under these collection names.
   - A small residual risk remains that the same patient reached BraTS through
     a private collection. That cannot be checked (U).
2. **UPENN-GBM.**
   - 447 of 630 TCIA subjects are mapped, and 83 of them are locked.
   - The other **183 cannot be cleared**. The 115 UPENN-GBM_Additional BraTS
     cases (23 locked) have no TCIA identifier and may be among them.
3. **UCSF-PDGM.** 299 of about 495 patients are mapped, 58 locked. The rest are
   uncleared for the same reason (139 UCSF-PDGM_Additional rows, 21 locked).
4. **Non-TCIA datasets** (EGD, LUMIERE, MU-Glioma-Post, UCSD-PTGBM, RHUH-GBM,
   Burdenko, ReMIND). There is no crosswalk to BraTS 2021, so overlap with the
   65 identity-less hold-out cases is **U**.
   - The BraTS 2021 author list does **not** include Erasmus MC (V).
   - It **does** include Bern University Hospital (Inselspital), LUMIERE's
     source (V). The paper does not say whether that affiliation contributed
     data. LUMIERE's overlap risk is therefore U and higher than EGD's.
   - These datasets may be used for **exploratory** technical validation, with
     the uncertainty disclosed. They must not be described as cleared against
     the hold-out.
5. **BraTS 2023 and later GLI releases.** A Synapse forum statement says the
   pre-treatment GLI training subjects are identical to those of BraTS
   2021–2023 (E, indirect). Treat them as overlapping. They cannot be used
   without a verified name-mapping file.
6. **BraTS-Africa.** It is outside BraTS 2021. It is reserved by
   `protocol.py:external_cohort` as the secondary confirmatory cohort, so using
   it in 20D would spend that cohort. **Excluded.**
7. **Patient-level structure (V).** Within the mapped TCIA rows, no patient
   carries more than one BraTS 2021 training ID. The single exception is a
   shared placeholder value on the identity-less rows, which is not a real
   patient.

**Never permitted on any hold-out patient** (restating the constraint): tuning
of preprocessing, extraction, registration or thresholds; evaluation; pilots.

---

## 8. Scanner and vendor coverage

| Variation | Covered by 20C-2 | Verified available elsewhere | Where |
|---|---|---|---|
| Siemens | yes | yes | most |
| GE | no | yes | EGD (172), ACRIN-FMISO (12), UCSF-PDGM / UCSD-PTGBM (all GE, processed). UPENN-GBM: only 4 GE subjects have all four series, and 1 is clearable (V) |
| Philips | no | yes | EGD (254), ACRIN-FMISO (12), LUMIERE (3%), MU-Glioma-Post (0.5%) |
| Toshiba / other | no | 1 patient | EGD |
| 1.5 T | partly (UPENN mixed, U per case) | yes | EGD (571), ACRIN-FMISO (5), MU-Glioma-Post |
| < 1.5 T | no | yes | EGD (1 T: 110; 0.5 T: 6) |
| Thick 2D slices (≥ 4 mm) | yes (up to 5 mm) | yes | LUMIERE (T1 mean 3.8 mm, FLAIR 3.7 mm); EGD U per case |
| Vendor sequence naming in headers | Siemens only | **only in RAW collections; controlled except ReMIND (descriptions rewritten) and UPENN (CaPTk-suffixed)** | TCGA, CPTAC, ACRIN, Burdenko after access |
| Contrast agents | U | yes | UCSF-PDGM (gadobutrol / gadoterate) |
| Motion and artefacts | not measured | U | none documents per-case artefact labels |
| Skull on vs off | skull on (defaced) | both | EGD skull on (defaced); LUMIERE / UCSF-PDGM off |

**Remaining gaps.** Vendor-specific DICOM header conventions (series naming,
enhanced vs classic MR, private tags) cannot be tested on any public source.
This is the main ingest gap, and only controlled RAW collections or
institutional data can close it.

---

## 9. Tumour population coverage

Kept separate from preprocessing equivalence. Correct preprocessing of a study
says nothing about whether the model is valid for its population.

| Population | Sources |
|---|---|
| Pre-op GBM | TCGA-GBM, CPTAC-GBM, IvyGAP, UPENN, RHUH, EGD (grade IV subset) |
| Lower-grade diffuse glioma | TCGA-LGG, LGG-1p19qDeletion, REMBRANDT, EGD, UCSF-PDGM |
| Post-operative / post-treatment | ACRIN-FMISO (residual disease), QIN-GBM, Burdenko, RHUH, IvyGAP, LUMIERE, MU-Glioma-Post, UCSD-PTGBM, Brain-Tumor-Progression |
| Recurrent | ACRIN-DSC-MR-Brain, RHUH, Brain-Tumor-Progression |
| Paediatric | none reviewed here. The BraTS-PEDs line exists but was not assessed; it is out of scope for an adult model |
| Other intracranial tumours | ReMIND (mixed WHO 2021 types), BraTS-Africa (51 non-glioma; reserved) |

The segmentation model was trained on pre-operative glioma (BraTS 2021).
Applying it to post-operative or recurrent studies is a population shift, not a
preprocessing question. Any such use needs its own evaluation and disclaimer
(`target.md` §7.14 already states that accuracy on converted studies is not
validated).

---

## 10. DICOM availability assessment

| Need | Best source | Status |
|---|---|---|
| Multi-vendor raw DICOM with a BraTS-processed pair and crosswalk | TCGA-GBM + TCGA-LGG (+ CPTAC-GBM, IvyGAP) | Controlled (dbGaP) |
| Multi-vendor raw DICOM, documented vendor counts | ACRIN-FMISO-Brain (Philips, GE, Siemens; 1.5 and 3 T) | Controlled; only 4 BraTS-paired |
| Raw DICOM, 4 vendors, native space, RT contours | Burdenko | Controlled; no processed pair |
| Raw DICOM + independently processed NIfTI (different pipeline) | RHUH-GBM | DICOM controlled; 2 centres |
| Public raw DICOM | UPENN-GBM (same site), ReMIND (metadata stripped) | Public; neither independent nor vendor-informative |
| Institutional PACS data | none arranged | Would need ethics approval, a DUA and local de-identification; not assessed |

**Conclusion (R).** Layer A (DICOM ingest) cannot be validated across vendors on
public data. It needs controlled access or an institutional collaboration.

---

## 11. Proposed validation design

Five stages, each gated. No stage starts without the approvals named in §17.

### Stage 1 — Dataset feasibility (this report, plus access confirmation)

- Confirm requester eligibility for dbGaP PHS004225, or identify a sponsor.
- Read the dbGaP Data Use Certification, the EGD DUA and any data-sharing
  restrictions, and record the storage, retention and publication terms.
- After access is granted, and before any image read, pull series-level
  metadata (manufacturer, model, field strength, slice thickness,
  `SeriesDescription`) to measure actual vendor coverage.

### Stage 2 — Small external pilot

- **Cohort.** About 30 cases, sized to match 20C-2 (A). Stratified by
  site × vendor; allocation declared before the draw.
- **Before any data read:**
  - declare the seed, the eligibility rules (four classic-MR structural series,
    exactly one per slot by header rule) and the exclusion rules;
  - pass `check_case_access` on **crosswalk-mapped BraTS IDs**;
  - exclude locked patients and all of their studies.
- **Reference.** For PAIR sources, the BraTS-released volumes and masks, which
  were manually reviewed per the BraTS protocol. For RAW-only sources, there is
  no reference; plausibility checks only.
- **Measure** runtime, memory and disk per case. Run one heavy job at a time.
- **Rule.** The pilot may tune nothing that the Stage 3 cohort will be scored on.
  If parameters change, Stage 3 must draw fresh cases.

### Stage 3 — Multi-site preprocessing validation

- A cohort that does not overlap the Stage 2 pilot, with layers A–D (§12)
  reported per institution and per vendor.
- Failure modes are catalogued. A refused study counts as a correct outcome
  when the refusal reason matches a predeclared rule.

### Stage 4 — Model robustness

- Only for PAIR cases, and only after layers A–D are reported.
- Layer E paired agreement (as T3, T3b and T3c), reported per site and vendor.
- No tuning on this cohort.
- Prediction agreement is not segmentation accuracy, and these are BraTS
  training cases (exposure disclosed).

### Stage 5 — Item 20 completion review

Map the evidence to each `target.md` Item 20 acceptance clause:

1. per-case auditable preprocessing: steps, parameters, versions;
2. refusal with a reason;
3. input-similarity check after preprocessing;
4. header-based modality identification.

Grade each clause satisfied, partial or unsatisfied, and list the residual
risks.

### Thresholds: preregister, do not invent

No numerical pass threshold is set here. Each threshold must be declared,
approved and hashed into a protocol record **before** Stage 2 data access.
Proposed method (R):

| Decision | Question to preregister | Proposed method |
|---|---|---|
| Registration acceptable | What residual (mm, degrees) is tolerable? | Anchor to the 20C-2 UPENN distribution (median 1.9 mm, range 0.25–9.9) as the within-site reference. External sites are compared with it by a predeclared non-inferiority margin that the owner chooses before access |
| Registration failure | When is a case refused? | Predeclare a detector (residual metric or NMI floor) and its operating point using UPENN cases only, then freeze |
| Mask acceptable | Dice / HD95 / volume-ratio bounds vs a manually reviewed reference | As above, anchored to 20C-2 (Dice ≈ 0.965). Bounds set on non-hold-out UPENN cases |
| Model agreement | What WT / TC / ET agreement is "materially unchanged"? | Anchor to T3c (WT 0.961, TC 0.969, ET 0.944). Report the distribution and outliers; no single pass number unless approved |
| Site-level conclusion | How many cases per site? | Precision-based sizing (width of the median's CI), declared before access |

---

## 12. Proposed evaluation metrics

| Layer | Metric | Reference needed | Notes |
|---|---|---|---|
| **A Ingest** | series found / expected; modality assignment confusion (header rule vs the curated label of the processed pair); refusal counts by reason; duplicate / conflicting series rate; geometry checks (orientation, spacing, slice gaps); de-identification audit (tags removed per `ingest-dicom-v1`) | for PAIR, the BraTS modality slots | Pixel-based modality classification stays forbidden (`target.md` §6.5) |
| **B Registration** | rigid residual vs the reference (mean / max mm, rotation, **RAS frame**); NMI; failure flag; per-modality intra-study residual; repeatability (re-run delta, cross-version delta) | reference volumes (PAIR) | Greedy is non-deterministic; report run-to-run spread |
| **C Extraction** | Dice, HD95, MSD, volume ratio, FP / FN ml (leakage, missing tissue); per-case failure class | **manually reviewed** masks only (BraTS-released for PAIR). EGD's HD-BET masks are a comparator, not truth | Report candidate-vs-candidate agreement separately |
| **D Domain** | shape 240×240×155, 1 mm, LPS, SRI24 affine equality; shared-mask consistency across the 4 inputs; `bulk_fraction` status (below / within / above / not_available); modality completeness | the training contract | Technical compliance ≠ biological validity |
| **E Model** | paired WT / TC / ET Dice of prediction vs prediction; volume differences; outliers; mask-swap delta | PAIR only | Not accuracy; no per-case confidence %; nulls stay null |

Missing or unmeasurable values are reported as `null` or "not available", never
0.

---

## 13. Data governance and licence review

| Item | Dataset licences | Software licences | Model weights |
|---|---|---|---|
| Terms | CC BY 4.0 (UPENN, ReMIND, MU-Glioma-Post, UCSD-PTGBM, UCSF-PDGM, RHUH NIfTI); CC BY 4.0 + non-commercial (LUMIERE); NIH Controlled Data Access / dbGaP (controlled RAW); EGD DUA (terms U) | Greedy, CaPTk, BrainMaGe (BSD-3) and HD-BET: as reviewed in companion §12. HD-BET deployment terms remain open there | Project checkpoint: unchanged, not distributed. HD-BET and BrainMaGe weights: as in companion §12 |
| Attribution | Every CC BY source needs the data citation and DOI (§18) | per tool | — |
| Local storage | CC BY: allowed. dbGaP: only as the DUC permits (A). EGD: U | — | — |
| Removable / cloud storage | Not without review of the specific terms; the project rule is no identifiable head imaging off the internal APFS volume without approval | — | — |
| Retention and deletion | dbGaP DUCs typically require destruction at project end (A; confirm). Project practice from 20C-2: delete raw and skull-on derivatives after use, logged | — | — |
| Publication | Generally allowed with citation for CC BY. dbGaP requires acknowledgement and annual progress reports (A) | — | — |
| Model outputs | Prediction masks derived from controlled data inherit its restrictions (A) | — | — |

**Do not upload any patient data anywhere** (no cloud inference, no Kaggle)
without a terms review. 20C-2 precedent: everything stayed in
`~/ojt5_item20b/` and was deleted.

---

## 14. Resource requirements

Measured in 20C-2 on this Mac (8 GB RAM, Apple MPS) (V), with estimates (A)
scaled from them.

| Resource | Per case (20C-2, V) | 30-case pilot (A) | Notes |
|---|---|---|---|
| Raw download | median 52 MB structural DICOM (UPENN) | ~1.6 GB; other sites U (TCGA-GBM collection 73.5 GB total, all series) | Download only the 4 structural series per study |
| Reference data | the 13.4 GB BraTS 2021 tar was needed for 30 cases | 13.4 GB transient | Delete after extraction |
| Working disk | ~250 MB reconstructions + intermediates | ~10 GB peak | 20C-2 peaked near 15 GB |
| Read + reorient + N4 | 8.7 s median (max 45 s) | ~5 min | CPU |
| Greedy rigid (moments) | 8.8 s median (max 16 s) | ~5 min | subprocess; 4 threads |
| BrainMaGe | ~90 s per sequence | ~45 min (1 sequence) | CPU |
| HD-BET (no TTA) | ~1–2.5 min per image | ~1–2 h (2 images) | MPS; TTA impractical (~27 min/image) |
| Model inference | ~24 s per prediction | — | MPS |
| Paired T3c-type run | ~4.5 min per case | ~2.3 h | |
| RAM | **heavy jobs strictly sequential** | — | The Mac froze once under parallel jobs; SynthStrip ran out of memory; use a memory guard |
| GPU | Apple MPS sufficient | — | No CUDA needed |

A full Stage 3 (for example 150 cases across 5 sites) is about 5× the pilot:
~15 h of compute and ~8 GB of raw data (A). This is feasible sequentially on this
machine, given the memory guard.

---

## 15. Risks and limitations

1. **Access eligibility.** dbGaP requires a senior requester (E). Without one,
   no controlled RAW collection is reachable, and Layer A cannot be validated
   across vendors.
2. **Hold-out leakage through identity-less rows.** 65 locked cases have no
   public patient identity (V). Any non-crosswalked dataset carries
   unquantifiable overlap risk, so such datasets stay exploratory.
3. **False clearance by the guard.** Non-BraTS IDs pass `check_case_access`
   trivially (V). The mapping must come first (§7).
4. **The reference is not ground truth.** BraTS-released volumes include manual
   corrections (companion §16.3). Agreement with them measures equivalence to
   the organiser pipeline, not correctness. Different organiser pipelines (RHUH:
   FLIRT and SynthStrip; EGD: Elastix to MNI) are not the training contract.
5. **Training exposure.** All PAIR candidates are BraTS 2021 training or
   validation cases. Model agreement on them is optimistic and must not be
   reported as performance.
6. **Reserved cohorts.** BraTS-Africa must not be consumed by 20D (`protocol.py`
   `external_cohort`).
7. **Population drift.** Post-operative or recurrent datasets test the model
   outside its training population. Never fold them into preprocessing
   conclusions.
8. **Metadata gaps.** Vendor counts for TCGA, CPTAC, IvyGAP and Burdenko are U
   until series metadata is read after access. ReMIND's metadata is unusable for
   vendor and naming tests (V).
9. **Compute fragility.** 8 GB RAM; one forced restart in 20C-2. Sequential
   execution with a memory guard is mandatory.
10. **Moving targets.** TCIA pages and the dbGaP route changed in 2025, and
    pages disagree with the policy page (§6). Re-verify immediately before
    applying.

---

## 16. Recommended next milestone — 20E "access readiness" (R)

**Exact next action.** Before any download, establish whether a dbGaP request
for PHS004225 (TCGA-GBM and TCGA-LGG first; CPTAC-GBM, IvyGAP and ACRIN-FMISO as
extensions) can be made. In parallel, read the EGD data usage agreement.

| Step | Deliverable | Approval needed |
|---|---|---|
| 1 | Identify an eligible requester or sponsor; record the decision | Owner; the institution's signing official |
| 2 | Read the dbGaP Data Use Certification and the EGD DUA; record storage, retention, cloud, publication and output terms | Owner |
| 3 | Draft the 20E protocol: cohort algorithm, seed, eligibility and exclusion rules, crosswalk-mapped clearance, the §11 thresholds | Owner sign-off **before** access |
| 4 | Add a mapping-first clearance procedure to the access-control utilities (proposal only; implementation is a separate approved change) | Owner; a code change outside 20D |
| 5 | After access: series-metadata-only vendor census; no image reads | Data-use approval (D-gate) |

Exploratory fallback if Step 1 fails (R): request EGD under its DUA for
Layers C–E across vendors and field strengths. Label the work exploratory
because of §7 item 4, and state plainly that it does not validate DICOM ingest.

---

## 17. Go / no-go conditions for a future data-access pilot

**GO only when all of these hold:**

1. A written data-use approval from the owner for the specific dataset, size and
   storage location (D-gate).
2. The licence or DUC has been read, and the storage, retention, cloud and
   publication terms are recorded.
3. The requester is eligible, and the access was granted to that person.
4. The cohort is drawn from **crosswalk-mapped** subjects only. `check_case_access`
   on the mapped BraTS IDs returns `allowed_disjoint`, and locked patients are
   excluded with all their studies.
5. Seed, eligibility, exclusion and stratification were declared and hashed
   before the draw.
6. Thresholds or reporting rules (§11) are preregistered, or explicitly declared
   descriptive-only.
7. The disk, RAM and sequential-execution plan fits this machine (§14), with a
   memory guard.
8. The deletion plan and log location are agreed.

**NO-GO if any of these hold:**

- the only available data is BraTS-style processed (cannot test ingest);
- overlap with the hold-out cannot be bounded for a confirmatory claim;
- the use would consume BraTS-Africa;
- the terms forbid local processing on this machine;
- the plan relies on cloud upload of identifiable images without explicit
  terms;
- the design tunes on the evaluation cohort.

---

## 18. References and source URLs

Read 2026-11-17 unless noted.

**TCIA collection pages**

- TCGA-GBM — https://www.cancerimagingarchive.net/collection/tcga-gbm/ (DOI 10.7937/K9/TCIA.2016.RNYFUYE9)
- TCGA-LGG — https://www.cancerimagingarchive.net/collection/tcga-lgg/ (DOI 10.7937/K9/TCIA.2016.L4LTD3TK)
- CPTAC-GBM — https://www.cancerimagingarchive.net/collection/cptac-gbm/ (DOI 10.7937/K9/TCIA.2018.3RJE41Q1)
- IvyGAP — https://www.cancerimagingarchive.net/collection/ivygap/ (DOI 10.7937/K9/TCIA.2016.XLwaN6nL). Puchalski RB et al., Science 2018;360:660–663, doi 10.1126/science.aaf2666
- REMBRANDT — https://www.cancerimagingarchive.net/collection/rembrandt/ (DOI 10.7937/K9/TCIA.2015.588OZUZB)
- ACRIN-FMISO-Brain — https://www.cancerimagingarchive.net/collection/acrin-fmiso-brain/ (DOI 10.7937/K9/TCIA.2018.vohlekok)
- ACRIN-DSC-MR-Brain — https://www.cancerimagingarchive.net/collection/acrin-dsc-mr-brain/ (DOI 10.7937/tcia.2019.zr1pjf4i)
- Burdenko-GBM-Progression — https://www.cancerimagingarchive.net/collection/burdenko-gbm-progression/ (DOI 10.7937/E1QP-D183)
- LGG-1p19qDeletion — https://www.cancerimagingarchive.net/collection/lgg-1p19qdeletion/ (DOI 10.7937/K9/TCIA.2017.DWEHTZ9V)
- RHUH-GBM — https://www.cancerimagingarchive.net/collection/rhuh-gbm/ (DOI 10.7937/4545-c905). Cepeda S et al., Data in Brief 2023;50:109617
- UCSD-PTGBM — https://www.cancerimagingarchive.net/collection/ucsd-ptgbm/ (DOI 10.7937/fwv2-dt74)
- MU-Glioma-Post — https://www.cancerimagingarchive.net/collection/mu-glioma-post/ (DOI 10.7937/7K9K-3C83)
- UCSF-PDGM — https://www.cancerimagingarchive.net/collection/ucsf-pdgm/ (DOI 10.7937/tcia.bdgf-8v37)
- UPENN-GBM — https://www.cancerimagingarchive.net/collection/upenn-gbm/ (DOI 10.7937/TCIA.709X-DN49). Bakas S et al., Sci Data 2022;9:453
- ReMIND — https://www.cancerimagingarchive.net/collection/remind/ (DOI 10.7937/3RAG-D070). Juvekar P et al., Sci Data 2024
- QIN-GBM-Treatment-Response — https://www.cancerimagingarchive.net/collection/qin-gbm-treatment-response/
- Brain-Tumor-Progression — https://www.cancerimagingarchive.net/collection/brain-tumor-progression/

**TCIA access policy**

- NIH Controlled Data Access Policy — https://www.cancerimagingarchive.net/nih-controlled-data-access-policy/ (dbGaP PHS004225; 8 July 2025 hosting change; requester eligibility; NOT-OD-25-083)
- Browse collections — https://www.cancerimagingarchive.net/browse-collections/

**NBIA public API (metadata only)**

- https://services.cancerimagingarchive.net/nbia-api/services/v1/getCollectionValues
- https://services.cancerimagingarchive.net/nbia-api/services/v1/getSeries

**Dataset papers**

- EGD: van der Voort SR et al., Data in Brief 2021;37:107191, doi 10.1016/j.dib.2021.107191 (PMC8203723; read through Europe PMC https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8203723/fullTextXML). Data: https://xnat.bmia.nl/data/archive/projects/egd
- LUMIERE: Suter Y et al., Sci Data 2022;9:768, doi 10.1038/s41597-022-01881-7 (PMC9755255, via Europe PMC). Data: Figshare doi 10.6084/m9.figshare.c.5904905.v1
- BraTS 2021: Baid U et al., arXiv:2107.02314 — https://arxiv.org/abs/2107.02314
- BraTS 2021 TCIA crosswalk `BraTS2021_MappingToTCIA.xlsx` (CC BY 4.0; local copy, SHA-256 `223243c5…`, from 20C step 1)
- BraTS 2023+ GLI subject reuse (indirect; forum) — https://www.synapse.org/Synapse:syn64153130/discussion/threadId=11951

**Repository**

- `target.md` §2, §4 item 20, §6.5, §7.14, §8
- `roadmap.md` §7, §9
- `docs/dicom_preprocessing_contract.md`
- `docs/input_domain_check.md`
- `ml/eval/runs.py` (`normalize_case_id`, `LockedCaseList`, `check_case_access`)
- `ml/eval/protocol.py` (`locked_test_list`, `exposure_rule`, `external_cohort`)
- `docs/dicom_registration_skull_stripping_feasibility.md` §15–§17
