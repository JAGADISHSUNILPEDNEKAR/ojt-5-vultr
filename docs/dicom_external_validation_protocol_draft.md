# External validation of DICOM ingestion and preprocessing — protocol DRAFT

**Status: DRAFT FOR REVIEW. NOT PREREGISTERED. NOT APPROVED.** Written
2026-11-18 for review by the project supervisor and an eligible institutional
research sponsor. No data has been requested or accessed under this draft.

**Scope:** `target.md` Item 20 (DICOM / DICOMweb ingest and clinical
preprocessing). This protocol does not evaluate clinical validity, and it makes
no regulatory claim. The model stays a research prototype (`target.md` §2).

**Builds on:**
- `docs/dicom_registration_skull_stripping_feasibility.md` (20A–20C, including
  the 20C-2 pilot);
- `docs/dicom_external_validation_feasibility.md` (20D);
- `docs/dicom_external_access_readiness.md` (20E).

### Decision tags

| Tag | Meaning |
|---|---|
| **[P]** | Proposed here; not yet decided |
| **[SUP]** | Requires supervisor approval |
| **[INST]** | Requires institutional approval (sponsor PI, Signing Official, IT, ethics) |
| **[DP]** | Requires data-provider approval (dbGaP DAC, or the EGD agreement) |
| **[FREEZE]** | Must be frozen and hashed before cohort selection (collected in §20) |

---

## 1. Research question

Can clinical MRI from institutions and scanner vendors independent of the 20C-2
pilot pass through the project's DICOM ingestion and preprocessing pipeline?
That means identification of four structural series from metadata, followed by
conversion and rigid registration to SRI24, brain extraction, and checks against
the four-input contract (T1, T1ce, T2, FLAIR; 1 mm; LPS; SRI24; shared brain
mask). Does the pipeline produce, or correctly refuse, model inputs equivalent to
the reference preprocessing? And how stable are the segmentation model's
predictions on those inputs?

## 2. Objectives

**Primary** [P][SUP]
- **P1.** Quantify ingestion correctness (layer A) and metadata-based modality
  identification (layer B) across sites and vendors.
- **P2.** Quantify rigid-registration agreement with the reference
  preprocessing (layer C) across sites and vendors.

**Secondary** [P][SUP]
- **S1.** Brain-extraction agreement with a manually reviewed reference mask
  (layer D).
- **S2.** Input-domain compatibility: the technical contract and the advisory
  input-similarity statistic (layer E).
- **S3.** Model prediction stability: agreement between the prediction on the
  pipeline's output and the prediction on the reference inputs (layer F).
- **S4.** Segmentation accuracy against **independent** reference annotations,
  only where such annotations exist and the case was not used in training
  (layer G).

**The layers are separate outcomes.** A pass in one layer is never evidence for
another. Layer F (agreement) is **not** accuracy, and only layer G with
independent annotations speaks to accuracy.

| Layer | Question | Outcome type |
|---|---|---|
| A | DICOM ingestion correctness | Technical |
| B | Metadata-based modality identification | Technical |
| C | Rigid registration correctness | Technical, against a reference |
| D | Brain extraction agreement | Technical, against a reference mask |
| E | Input-domain compatibility | Contract compliance; advisory statistic |
| F | Model prediction stability | Agreement between predictions; not accuracy |
| G | Segmentation accuracy | Against independent annotations only |

---

## 3. Dataset selection criteria

[P][SUP][DP]

1. **Raw data.** Raw DICOM (classic MR storage) is required for layers A and B.
   Processed NIfTI cannot test them (20D §5).
2. **Reference.** A **paired reference preprocessing** of the same studies
   (BraTS-processed volumes and manually reviewed masks) is required for layers
   C, D and F.
3. **Hold-out mapping.** A crosswalk to BraTS 2021 IDs is required, so that
   hold-out overlap can be established (§5).
4. **Coverage.** At least two vendors and two institutions not in the 20C-2
   pilot. **[SUP]** decides the minimum.
5. **Licence.** The licence or DUC must permit local processing, inference,
   retention of aggregate metrics, and publication of aggregate results.
6. **Not eligible:**
   - BraTS-Africa, which is reserved as the project's secondary confirmatory
     cohort (`protocol.py:external_cohort`);
   - BraTS 2023+ GLI releases, which overlap BraTS 2021;
   - any dataset whose terms forbid this use.

**Primary candidate:** TCGA-GBM and TCGA-LGG through dbGaP, if access is
granted [INST][DP]. **Extensions:** CPTAC-GBM, IvyGAP, ACRIN-FMISO-Brain.

**Exploratory only:** EGD, for layers D–F across vendors and field strengths.
It has no raw DICOM and is already MNI-registered. Its hold-out overlap cannot
be established, so it never feeds a confirmatory statement [SUP][DP].

## 4. Inclusion and exclusion criteria (unit: imaging study)

[P][FREEZE]

**Include**
- Adult subject (as recorded by the provider).
- Pre-operative glioma study (the training population).
- Exactly one candidate series per slot (T1, T1ce, T2, FLAIR) under the frozen
  header rule (§9).
- Classic MR Image Storage with an uncompressed transfer syntax (the current
  `clinical-dicom-v1` contract).
- A reference preprocessing for paired layers.

**Exclude, recorded with a reason code; never silently dropped**
- Any subject whose identifier is unresolved or ambiguous through the pinned
  crosswalk (§5).
- Any subject who maps to a locked hold-out case: **all studies** of that
  subject.
- Post-operative or recurrent studies, which may be analysed separately as a
  population-shift stratum, never pooled.
- Missing slots, enhanced or multi-frame MR, compressed syntaxes. These count
  as **expected refusals** in layer A. They are not excluded from layer A.
- Provider-flagged unusable scans (for example EGD's "unacceptable" quality
  marks).

## 5. Hold-out exclusion strategy

[P][SUP]

1. Every external identifier is mapped through a **pinned crosswalk**
   (`ml.eval.idmap.Crosswalk`), declared with its source, version and SHA-256,
   before any data read.
2. `ml.eval.runs.check_case_access(..., crosswalk=…)` must return
   `allowed_disjoint` with `disjoint_basis = crosswalk` for the **whole** draw.
   - Unresolved and ambiguous identifiers are refused by design (20E).
   - The 351 training rows that share a placeholder TCIA value (65 of them
     locked) resolve as ambiguous and are therefore excluded.
3. The access log entry (counts, hashes and crosswalk provenance) is part of
   the study record.
4. **Never on hold-out patients:** tuning, threshold setting, method selection,
   pilot work or evaluation.
5. **Residual risk.** Patients who reached BraTS through private collections
   cannot be matched. This is disclosed, not tested.

## 6. Unit of analysis

[P][FREEZE]

- **Layers A and B:** the series and the study.
- **Layers C–G:** the study, one per subject (the earliest eligible
  pre-operative study).
- **Aggregation and reporting:** by subject, then by site and by vendor.
- A sensitivity analysis uses one randomly chosen study per subject.

## 7. Cohort selection procedure

[P][FREEZE]

1. Build the eligible pool from **metadata only** (series headers via the
   provider's manifest), after the crosswalk filter.
2. **Stratify** by site × vendor. Allocation is declared before the draw: equal
   per stratum up to its size, with the remainder spread proportionally.
3. **Draw:**
   - sort the eligible study keys;
   - `numpy.random.RandomState(seed).permutation`;
   - take the first *n* per stratum.

   The same algorithm family was used in 20C-2.
4. **Two disjoint sets:**
   - a **development set**, used for any tuning, and the only place a
     registration-failure detector may be calibrated;
   - a **validation set**, never used for tuning.

   If any parameter changes after the validation set is opened, the validation
   set is discarded and redrawn from unseen cases. The deviation is logged.

## 8. Fixed random seed declaration

[FREEZE][SUP]

The seed is chosen by a human, recorded with a timestamp and SHA-256 in a seed
declaration file **before** the eligible pool is built. It is never redrawn for
a preferred composition. **Proposed form:** an integer date stamp of the
approval day, as in 20C-2's `20261116`. The value itself is **not chosen here**.

## 9. Required metadata

[P][FREEZE]

**Per series, from DICOM headers only.** Pixel-based modality classification is
forbidden (`target.md` §6.5).
- SOP Class UID, transfer syntax
- Manufacturer and ManufacturerModelName
- MagneticFieldStrength
- SeriesDescription and ProtocolName
- EchoTime, RepetitionTime, InversionTime, FlipAngle
- SliceThickness, spacing, orientation (ImageOrientationPatient), number of
  frames
- Contrast agent tags
- Acquisition dimension (2D/3D)

Any missing tag is recorded as `null`, never 0 (`target.md` §2.6).

**Frozen header rule for slot assignment** [FREEZE]. The `clinical-dicom-v1`
rule plus any amendment, frozen with its version string. The rule is tuned on
the development set only.

**Per study:** site, the provider's study and subject keys (kept outside git),
date offsets as provided, and the provider's quality flags.

## 10. Required reference standards

[P][SUP][DP]

| Layer | Reference | Independence |
|---|---|---|
| A | Provider metadata and file manifest | Independent of the pipeline |
| B | The provider's slot labels (for example BraTS t1 / t1ce / t2 / flair files for the same study) | Independent of the header rule |
| C | The released BraTS-processed volumes (SRI24 grid) for the same study | Organiser pipeline. Includes manual corrections, so it is **not** ground truth for registration |
| D | Released BraTS brain mask (manually reviewed). EGD `Brain_mask` (HD-BET) is a **comparator only**, not truth | Manual review where stated |
| E | The training contract (`docs/dicom_preprocessing_contract.md`) and the input-similarity reference (`docs/input_domain_check.md`) | Fixed |
| F | The model's own prediction on the reference inputs | Not ground truth |
| G | Expert annotations **not** used to train the model (for example annotations of cases outside BraTS 2021) | Required for any accuracy statement; none confirmed available |

## 11. Preprocessing versions

[P][FREEZE]

Every case records each step, its parameters and its software version, as
`target.md` Item 20 requires. Versions are frozen before cohort selection:

| Component | Version |
|---|---|
| Ingest profile | `clinical-dicom-v1` and `ingest-dicom-v1`, plus the commit SHA |
| Atlas | CaPTk SRI24 `atlastImage.nii.gz`, blob `124c8f7f`, SHA-256 `423fcd9a…` |
| Registration | picsl-greedy 1.4.0.3 run in a subprocess. Rigid 6-DOF, NMI, `-n 100x50x10`, `-moments 1` initialisation (20B/20C-2). Matrices in RAS. One composed LINEAR resample |
| N4 | Used for registration only (SimpleITK version pinned) |
| Brain extraction | BrainMaGe 1.0.4 (weights SHA-256 `7eff7f10…`) and/or HD-BET 2.0.1 without TTA (checkpoint SHA-256 `d31dc59b…`). **[SUP]** chooses the primary; the other is secondary. SynthStrip is excluded on this hardware (20C-2) |
| Segmentation model | The checkpoint SHA recorded in the run (20C-2 used `bba425f88b63…`), unchanged and not retrained |
| Environment | Python, torch, nibabel and SimpleITK versions, captured in a lock file |

## 12. Evaluation metrics

[P]

| Layer | Primary metric | Secondary metrics |
|---|---|---|
| A | Proportion of studies correctly ingested **or** correctly refused, with the reason code | Refusal counts by reason; geometry-check failures; de-identification audit (tags removed per `ingest-dicom-v1`) |
| B | Slot-assignment accuracy vs the reference labels (a 4×4 confusion matrix including "unassigned") | Ambiguity and duplicate rates; per-vendor naming coverage |
| C | Mean displacement over the brain (mm) of the residual rigid vs the reference, computed in the **RAS** frame | Max displacement, rotation (°), NMI, failure flag; intra-study per-modality residual; run-to-run spread (Greedy is non-deterministic) |
| D | Dice vs the reference mask | HD95, MSD, volume ratio, FP/FN ml |
| E | Contract compliance (shape 240×240×155, 1 mm, LPS, SRI24 affine, shared mask, four modalities) | `bulk_fraction` status (below / within / above / not_available), advisory only |
| F | WT, TC and ET Dice between predictions (pipeline output vs reference), after mapping the label map into the reference pose (the T3c method) | Volume differences (%); outlier list; effect of swapping the mask |
| G | WT, TC and ET Dice and HD95 vs independent annotations | Only where layer G references exist |

## 13. Statistical analysis plan

[P][SUP][FREEZE]

- **Descriptive first.** Medians, IQRs and ranges per layer, overall and per
  site and per vendor. No pooled p-values across layers.
- **Uncertainty.** Percentile bootstrap 95% CIs over subjects for the medians
  (B = 10,000, seed frozen). Clustered bootstrap by site for pooled estimates.
- **Candidate thresholds (PROPOSALS ONLY; not approved).** Anchored to the
  20C-2 within-site distribution (n = 30, UPENN-GBM, Siemens), so that external
  results can be read as "no worse than within-site by more than a margin":

| Layer | 20C-2 anchor (V) | Candidate rule (P) | Approval route |
|---|---|---|---|
| C | Residual mean displacement: median 1.9 mm (range 0.23–9.9) | Non-inferiority: the upper 95% CI of the external median ≤ the 20C-2 median + a margin *m_C*. *m_C* is to be chosen; for example one voxel (1 mm), which is a proposal | [SUP], frozen before access |
| C | 3/30 cases with WT agreement < 0.9 were registration outliers | A registration-failure detector calibrated **on the development set only** | [SUP] |
| D | Dice ≈ 0.965 (BrainMaGe and HD-BET) | Non-inferiority margin *m_D* on the median Dice (for example 0.01), a proposal | [SUP] |
| F | T3c: WT 0.961, TC 0.969, ET 0.944 | Reported descriptively against the anchors; no pass/fail unless [SUP] approves a margin | [SUP] |
| A / B | none (no external baseline) | Descriptive with exact CIs; any target is set by [SUP] | [SUP] |

  Each threshold is approved in writing, recorded with its rationale, and hashed
  into the freeze record **before** any external image is accessed. Thresholds
  are never tuned on the validation set.
- **Sample size.** Precision-based. Choose *n* per stratum so that the CI
  half-width of the median of the primary metric is at most a chosen width,
  estimated by resampling the 20C-2 distributions [SUP][FREEZE]. **Not
  computed here**, because the width is a decision.
- **Multiplicity.** Layers are not combined into a single verdict. Within a
  layer, the primary metric is primary and everything else is descriptive.

## 14. Missing-data handling

- A missing header tag is recorded as `null` and reported as "not available";
  it is never imputed as 0.
- A missing slot means the study is **refused** (layer A outcome) and is not
  imputed. A study refused in A does not enter C–G, and the refusal count is
  reported.
- Missing reference data (for example no reference mask) means that layer is
  not computed for that case, and the gap is reported per layer.
- No case is silently dropped. Every exclusion has a reason code in the
  analysis log.

## 15. Failure handling

| Failure | Handling |
|---|---|
| Registration crash (for example Greedy SIGBUS) | Isolated in a subprocess. Recorded as a layer C failure, not retried with changed parameters on the validation set |
| Registration divergence | Flagged by the frozen detector. Counted as a failure and reported. The study is refused per the Item 20 rule "refused with the reason" |
| Brain-extraction failure (empty or implausible mask) | Recorded as a layer D failure; the study is refused |
| Out-of-memory or system instability | One heavy job at a time with a memory guard. A killed job is resumed per case and the rerun logged. Results computed before the kill are kept only if they were complete |
| Guard refusal | Expected for unmapped identifiers. Logged; never overridden |

## 16. Scanner and vendor subgroup analysis

[P][SUP]

Layers A–F are reported per manufacturer (from the header) and per field
strength (1.5 T, 3 T, other), with the n per subgroup. Subgroups with n below a
frozen minimum are reported as counts only, without CIs. Vendor coverage is
claimed only from header evidence, never from a dataset's name.

## 17. Site-level subgroup analysis

[P][SUP]

Layers A–F are reported per contributing institution, as recorded by the
provider, along with the between-site spread. No site is identified beyond what
the provider publishes.

## 18. Reproducibility requirements

- A frozen manifest: protocol version, seed declaration, crosswalk SHA, code
  commit SHA, environment lock, atlas and weight hashes, header-rule version,
  thresholds.
- Per case: step parameters, software versions, and input and output hashes.
- Greedy non-determinism is acknowledged. The run-to-run spread is measured on
  the development set, and conclusions must exceed it.
- Scripts live in the repository or a versioned location. Data and identifiers
  never go in git.
- Deviations are logged with date, section, old value, new value, reason and
  effect, in a deviation log created at freezing.

## 19. Data retention plan

[INST][DP]

- Storage: internal APFS volume, outside every git repository, in a dedicated
  `~/ojt5_*` folder. No removable or cloud storage unless the terms allow it.
- Retained: aggregate metrics and logs (counts and hashes). Derived masks and
  volumes are kept only as long as the terms permit; for dbGaP, all copies and
  derivatives are destroyed at close-out.
- Destruction is logged, as the 20C-2 deletion log was. For dbGaP, the Signing
  Official confirms destruction.

## 20. Items to freeze before cohort selection

[FREEZE]

| # | Item | Section |
|---|---|---|
| F1 | Dataset(s) and their authorisation reference (DAR number or signed agreement) | §3 |
| F2 | Inclusion and exclusion criteria and reason codes | §4 |
| F3 | Pinned crosswalk: source, version, SHA-256 | §5 |
| F4 | Unit of analysis and study-per-subject rule | §6 |
| F5 | Stratification, allocation, draw algorithm, development / validation split | §7 |
| F6 | Seed declaration (value, timestamp, hash) | §8 |
| F7 | Header rule for slot assignment and its version | §9 |
| F8 | Preprocessing versions, hashes and the primary brain extractor | §11 |
| F9 | Primary metrics per layer | §12 |
| F10 | Thresholds and margins, or an explicit "descriptive only" | §13 |
| F11 | Sample-size and CI-width targets | §13 |
| F12 | Minimum subgroup size | §16 |
| F13 | Retention and destruction plan | §19 |

## 21. Publication and reporting limitations

- Report layers A–G separately. Never present layer F agreement as accuracy.
- Training exposure: BraTS-paired cases are BraTS 2021 training or validation
  cases, so model metrics on them are optimistic. Disclose this.
- No clinical-validity, diagnostic or regulatory claim. The `target.md` §7.14
  disclaimer applies to any converted study.
- No case or patient identifiers in any publication or ordinary log.
- No images unless the data terms allow it (EGD: treat as prohibited; dbGaP:
  check the DUC).
- State the limits: provider references include manual corrections; private
  BraTS collections leave a residual overlap risk; exploratory cohorts (EGD) are
  labelled as such.
- The DICOM GSDF display-calibration limitation (`target.md` §5, §7.17) is
  unaffected by this study.

## 22. Constraints preserved

- Four model inputs only.
- No ADC, rCBV, MRS or perfusion as features.
- No age or sex covariates.
- No prognosis.
- No per-case confidence percentages.
- No pixel-based modality identification.
- Nulls stay null.
- No inference recomputed from human-edited masks.
- Model-mask immutability and correction provenance are unchanged.
- No production DICOM inference is enabled by this protocol, and Item 20 stays
  partial / blocked until reviewed.
