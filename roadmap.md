# Clinical Feature Roadmap — Radiologist and Oncologist Workflows

**Status:** living document. Written 2026-10-02 against commit `8f90535`.
**Scope:** what this application must add to be useful to a radiologist or a
neuro-oncologist. It does not change the project's standing constraint:
**research / decision-support prototype, not a medical device, not clinically
validated.** Every item below is scoped so that it adds *no new clinical claim*
unless that claim is separately evidenced.

---

## 1. The structural finding

The gap between this application and a clinical reading environment is not
accuracy and it is not honesty. It is **shape**.

This is a *single-study inference tool*: one case in, one result out.
A radiologist's and an oncologist's working surface is *patient- and
time-centric*: this patient, this study, against the prior, under this
treatment.

The constraint is in the data model. `CaseRecord`
(`backend/app/db/models.py`) has no patient, no study date and no link to
another case. Everything downstream inherits that, so the system cannot
answer **"did it grow?"** — the question that dominates both specialties from
the second scan onward.

Where the project is already **ahead** of typical commercial AI plugins: the
reliability layer. Seed disagreement, calibration bins, operating point,
cohort scope, withheld predictions, provenance verification with checkpoint
SHA. Most vendors ship a bare "Glioma 94%". Every item below must preserve
that discipline — a new panel that asserts more than it can support is a
regression, not a feature.

---

## 2. What is already present

| Layer | Present |
|---|---|
| Ingest | Four NIfTI modalities + optional ground-truth `seg`; geometry / shape / affine / label validation; per-user case isolation |
| Segmentation | 3D U-Net, sliding window, provenance (model version, checkpoint SHA, timestamp), real / synthetic / unverified verdict |
| Measurements | Per-label NCR / ED / ET: voxel count, mm³, cm³, bounding box, centroid |
| Evaluation | Per-label Dice + HD95 + means, only when ground truth is uploaded |
| Predictions | Tumour type (withheld on BraTS input by design); WHO grade group 4 vs 2-3 with full reliability panel; derived benign/malignant |
| Viewer | Three linked planes at once; radiological R/L/A/P orientation derived from the affine; wheel-scroll slices; crosshair; zoom/pan; brightness/contrast; overlay opacity and per-region visibility; modality thumbnails; 3D marching-cubes mesh; keyboard navigation |
| Other | Voice assistant (seven viewer/measurement tools); printable nine-section report; auth; recent-jobs list |

The viewer is close to a basic reading view. The results and report pages are
strong on model epistemics. The **workflow around them** is what is missing.

---

## 3. P0 — cheap, clinical, no new claims

Numbers and plumbing a reader expects, all derivable from data already
computed. None of these require a model change or a new validation study.

| # | Item | Why it matters | Where |
|---|---|---|---|
| P0-1 | **WT / TC / ET composite volumes** | Every BraTS paper, this repo's own README, and every clinical reader uses whole tumour (1∪2∪4), tumour core (1∪4) and enhancing (4). The app reports only NCR / ED / ET; NCR alone is noisy and nobody acts on it | `measurement_service.py`, `metrics_service.py`, `schemas/results.py`, `types/viewer.ts` |
| P0-2 | **Maximal diameters** — 3D longest axis, plus in-plane major/minor and bidimensional product | *The* number in neuro-oncology reporting (Macdonald / RANO lineage). Fully derivable from the existing mask | `measurement_service.py` |
| P0-3 | **ET presence flag, necrotic fraction of core, edema-to-core ratio** | One line each from numbers already computed; all three are read directly off a report | `measurement_service.py` |
| P0-4 | **Fix `centroid_mm`** | It is `voxel_index × spacing`, which ignores the affine origin, so it is not a coordinate anyone can quote. Rename to what it is and add a true scanner-space centroid | `measurement_service.py` |
| P0-5 | **Composite Dice / HD95** | Per-label NCR Dice is noise; WT/TC/ET is the published convention. Add alongside, do not silently redefine the existing per-label means | `metrics_service.py` |
| P0-6 | **Exports** — measurements CSV, segmentation NIfTI download, server-side PDF | `window.print` is fragile; researchers need the numbers elsewhere | `api/v1/results.py`, `ResultsPage.tsx` |
| P0-7 | **Worklist** — `GET /api/v1/cases` owner-scoped, plus a case list page | There is no case list endpoint at all; `HomePage` shows only the last ten jobs. No search, filter, sort or status column | `api/v1/cases.py`, `case_service.py`, new page |
| P0-8 | **Deletion with retention** — `DELETE` case/result, files removed | **No DELETE route exists anywhere**, so patient-derived volumes are retained forever | `api/v1/cases.py`, `storage/filesystem.py` |
| P0-9 | **Per-case domain-shift flag** | See §6 — the highest-value safety item in this document | new check in `validation/`, result schema |

**Acceptance for P0:** every new number is labelled as automated and
mask-derived, never as a radiologist's measurement; no composite is presented
as a validated metric; `derived` ratios are `null` rather than `0.0` when the
denominator is empty.

---

## 4. P1 — the structural unlock

In order. Each step is useless without the one before it.

1. **Subject entity + study date + timepoint** on `CaseRecord`. A `SubjectRecord`,
   a `study_date`, and a timepoint ordinal. Owner-scoped like everything else.
2. **Longitudinal volume panel** — WT and ET volume per timepoint, absolute and
   percentage change, growth rate. **No registration at first**, stated plainly
   on the panel: volumes are compared, images are not co-registered.
3. **Prior / current side-by-side viewer** — two cases, linked slice and crosshair.
4. **RANO response assessment as a calculator, not a prediction.**
   Bidimensional product change → CR / PR / SD / PD, with the non-imaging
   criteria the clinician *enters*: steroid dose, clinical status, ≥12 weeks
   post-radiotherapy flag. Labelled "computed from entered criteria". This
   keeps it outside model-claim territory entirely and is the single thing that
   makes the product useful to an oncologist.
5. **Treatment timeline on the same axis as volume** — surgery date, RT start/end
   and dose, TMZ cycles, steroid dose. Without this, post-RT pseudoprogression
   is indistinguishable from true progression, and that misread changes
   treatment.

---

## 5. P2 — clinical context the models cannot produce

| Item | Note |
|---|---|
| **Pathology and molecular record** ✅ **done** — IDH, 1p/19q, MGMT, ATRX/TERT, EGFR, CDKN2A/B, H3K27M, Ki-67 | WHO CNS 2021 grading is *molecularly defined*; the grade ensemble is image-only and takes no covariates. Entered by the user, never predicted |
| **Model-vs-pathology reconciliation** ✅ **done** | Compared against the model's *group*, plus a cohort-premise check the grade model could never make for itself. A comparison, never a correction |
| **Extent of resection** ✅ **done** — pre/post volumes, residual volume, 72-hour timing check | Prognostic. No GTR/STR category: published thresholds disagree |
| **Manual contour correction** ✅ **done** — upload a corrected mask; model output preserved beside it | A radiologist will not sign off on a contour they cannot edit. Grade and type are deliberately *not* recomputed |
| **Viewer measurement tools** ✅ **done** — caliper, region with mean±SD, and key images, all saved on the case | W/L presets and a cursor intensity readout still absent. Intensity is labelled arbitrary units |
| **2×2 linked multi-sequence compare** | Readers compare T1ce / T2 / FLAIR simultaneously; thumbnails are previews, not panes |
| **Audit trail and roles** | ✅ **done** — five roles, owner scope unchanged, read events, SHA-256 chain. Operational traceability only; not assessed against 21 CFR Part 11 or HIPAA. See [docs/activity_history.md](docs/activity_history.md) |
| **De-identification on ingest** | ✅ **done** — profile `ingest-nifti-v1` version `1` on study NIfTI upload. Recorded on the case and shown in the tumor board packet beside `packet-v1`. De-identification, not anonymisation. See [docs/deidentification_ingest.md](docs/deidentification_ingest.md) |
| **Tumor board packet** ✅ **done** | De-identified key slices, volume table, RANO criteria and calculated category, treatment chronology, pathology and extent of resection, as one PDF. Profile `packet-v1` is on by default and cannot be switched off. This is de-identification, not anonymisation |

---

## 6. The safety item that outranks most of §4

The BraTS-SSA degradation is already **measured**: both models fail there, grade
p(4) sits in the 0.5–0.6 calibration bin that holds **zero** patients, and the
type classifier went 0/3. That knowledge currently lives in `ARCHITECTURE.md`
and the model cards — not on the screen, for the case in front of the reader.

**Compute a per-case domain-shift score** from intensity statistics, foreground
fraction and spacing against the training fingerprint, and surface it on the
result: *this study sits outside the distribution the model was evaluated on.*

It uses only data already on hand, makes no new clinical claim, and converts a
documented finding into a per-case warning. Highest value per unit of work in
this document.

---

## 7. P3 — defer

DICOM-SEG / RTSTRUCT · finishing SRI24 registration and skull stripping (item 20 is partial) · HL7-FHIR DiagnosticReport ·
calibrated uncertainty map (needs a calibration study first) · Postgres +
object storage and multi-instance. Roles shipped with target.md item 16.
The single-worker in-process queue and SQLite still cannot serve concurrent
readers, so concurrency must land before any departmental use. Item 16 does
not make this prototype ready for that use.

---

## 8. Do not build

| Item | Why |
|---|---|
| Survival or prognosis prediction | Unsupported by any model or evaluation here; direct medical-claim risk |
| Per-case "confidence %" | No calibration study below 0.8; a number would imply certainty the project has measured as absent |
| Age/sex covariates in the grade model | Defensible, but requires a fresh pre-registration and retrain — not a UI change |
| Perfusion / MRS / ADC-DWI features | Outside the four-modality input contract. Item 15 views one optional ADC, rCBV, or 3D MRS map. It does not add those as model features, measurements, or a fifth input channel |
| Automatic modality classification | Slot-based identity is honest; this needs its own validated model |

---

## 9. Progress

| Item | State |
|---|---|
| P0-1 WT/TC/ET composite volumes | **done** |
| P0-2 Maximal diameters | **done** |
| P0-3 ET flag + derived ratios | **done** |
| P0-4 Centroid fix | **done** |
| P0-5 Composite Dice / HD95 | **done** |
| P0-6 Exports | **done** — measurements CSV, segmentation NIfTI, and the server-assembled PDF. The browser renders the slices; `POST /api/v1/results/{id}/report.pdf` composes them with the stored result. The tumor board packet is a separate document |
| P0-7 Worklist | **done** |
| P0-8 Deletion + retention | **done** — owner-scoped delete, the 409 guard while a job is `QUEUED` or `RUNNING`, and a scheduled sweep that calls that same delete. Off until `RETENTION_SWEEP_ENABLED` and `RETENTION_WINDOW_DAYS` are both set. See [docs/retention_sweep.md](docs/retention_sweep.md) |
| P0-9 Domain-shift flag | **done** — shipped as the input-similarity check; see [docs/input_domain_check.md](docs/input_domain_check.md) |
| P1-1 Subject + study date + timepoint | **done** |
| P1-2 Longitudinal volume panel | **done** |
| P1-3 Prior/current side-by-side viewer | **done** — linked panes with grid-aware slice linking; see `frontend/src/lib/comparison.ts` |
| P1-4 RANO calculator | **done** — RANO 2010 (`RANO 2010 (high-grade glioma)`) and RANO 2.0 (`RANO 2.0 (2023)`) as separate calculators. Stored inputs keep the version they were entered under. See [docs/rano_response_assessment.md](docs/rano_response_assessment.md) |
| P1-5 Treatment timeline | **done** — merged treatment/imaging chronology; multi-course radiotherapy now drives the RANO window per study |
| P2 Pathology + molecular record | **done** |
| P2 Model-vs-pathology reconciliation | **done** — includes the cohort-premise check |
| P2 Audit trail (target.md item 16) | **done** — roles, read events, and a SHA-256 chain over the existing append-only log. The screen is Audit Trail. `scope_note` is the §7.12 sentence. Attending radiologist and researcher share one owner-scoped permission set until there is a credentialing path. The chain is tamper evidence, not immutability. See [docs/activity_history.md](docs/activity_history.md) |
| P2 Extent of resection | **done** — per surgery, with the 72-hour window resolved as far as dates allow |
| P2 Contour correction | **done** — upload path with full provenance, and an in-viewer brush and eraser on a separate working copy. The model mask is not edited. Save uses the item 9 writer and the existing correction endpoint |
| P2 Viewer measurement tools | **done** — distance + region, saved on the case with sequence and slice |
| P2 Key-image capture | **done** — stored as a view reference, not a picture |
| P2 Per-sequence window/level + presets | **done** — percentile pairs named by sequence, with a voxel-value readout in arbitrary units |
| P2 Multi-sequence reading grid | **done** — 2×2 linked panes, one plane, per-pane window and overlay |
| P2 Slice capture substrate | **done** — canvas PNG stored beside the view reference with the provenance verdict stamped on it |
| P2 Tumor board packet | **done** — `POST /api/v1/cases/{case_id}/tumor-board-packet.pdf`, profile `packet-v1` |
| Structured findings block | **done** — copyable numbers and units from the stored mask measurements, opening with the §7.7 disclaimer. The quoted centroid is the whole-tumour scanner-space position. The voxel-offset centroid is not a scanner coordinate and is not included |
| Non-enhancing / T2-FLAIR signal (target.md item 11) | **done** — `measurements.non_enhancing` (`NE`), labels 1 and 2, reported beside WT/TC/ET and not folded into them. T2/FLAIR signal is not specific to tumour; it may include treatment effect and gliosis. RANO 2.0 does not call a category from `NE`. RANO-LGG does not either |
| RANO 2.0 (target.md item 12) | **done** — second criteria set, version `RANO 2.0 (2023)`, stored separately from `RANO 2010 (high-grade glioma)`. Historical null versions stay RANO 2010 and are not recategorised. Both results can be shown for one timepoint. Progression from nadir, partial response from baseline. Post-radiotherapy baseline and the 12-week confirmation rule follow Wen et al., JCO 2023. Subset only: this calculator is not RANO-LGG, not iRANO, not volumetric thresholds |
| RANO-LGG (target.md item 13) | **done** — third criteria set, version `RANO-LGG (2011)`, stored in `rano_lgg_assessments`. The reader selects it. The WHO grade model does not. The measurement is a reader-entered T2/FLAIR product, not the automated `NE` measurement. Partial response from baseline (≥50%, sustained 4 weeks), minor response (≥25% and <50%), progression from the nadir (≥25%). Subset of van den Bent et al., Lancet Oncol 2011. Not iRANO |
| Demographic and clinical context (target.md item 14) | **done** — one user-entered record per subject: age in years, sex, KPS (0–100, steps of 10), presenting symptoms, and baseline steroid dose in mg/day dexamethasone-equivalent. Null stays null; an entered zero stays zero. Shown on the subject page and beside the grade and tumour-type output, with the §7.10 sentence. Not passed to either model. Not an adjusted grade. The tumor board packet includes the saved values. The Item 6 PDF report does not. See [docs/clinical_context.md](docs/clinical_context.md) |
| Reference-sequence viewing (target.md item 15) | **done** — one optional `.nii` or `.nii.gz` per ready study (`adc`, `rcbv`, or `mrs_map`), stored outside `input/` and shown in the item 4 grid only when the reader puts it in one pane. Header mismatch is stored and withheld; nothing is resampled. No measurement, and no path into segmentation, grade, tumour type, or input similarity. The §7.11 sentence is on the pane. 4D DSC/DCE, pharmacokinetic modelling, and MRS spectra stay deferred. See [docs/reference_sequences.md](docs/reference_sequences.md) |
| Client-side NIfTI writer (target.md item 9) | **done** — `frontend/src/lib/niftiWriter.ts` round-trips little-endian NIfTI-1 and NIfTI-2. Header geometry is copied, not rebuilt. Unchanged voxel bytes are preserved. Correction labels stay `{0, 1, 2, 4}`. A file it writes is accepted by `PUT /api/v1/results/{id}/correction`. Item 10 reuses this writer for the working correction |
| De-identification on ingest (target.md item 17) | **done** — `ingest-nifti-v1` version `1` on the four-modality NIfTI upload. Provenance is stored on the case. Historical cases stay `not_recorded`. DICOM uses the separate profile `ingest-dicom-v1`. See [docs/deidentification_ingest.md](docs/deidentification_ingest.md) |
| Scheduled retention sweep (target.md item 18) | **done** — in-process sweep beside the inference worker. Reuses `delete_case` and the 409 guard. On PostgreSQL a transaction advisory lock keeps two API replicas from sweeping or from submitting and deleting at once. Window is `RETENTION_WINDOW_DAYS` on `cases.created_at`; there is no default, and the task does not start until that window is set. Rows commit before files. `case_files_orphaned` is unchanged. See [docs/retention_sweep.md](docs/retention_sweep.md) |
| PostgreSQL and external queue (target.md item 19) | **done** — PostgreSQL holds job state. Redis Streams carry a job id, at least once. An outbox retries publication. Expired `RUNNING` work is recovered or failed with `JOB_INTERRUPTED`. One GPU lease across processes. SQLite plus the in-memory broker remains the single-process default, including tests and the Hugging Face entry. See [docs/infrastructure_postgres_queue.md](docs/infrastructure_postgres_queue.md) |
| DICOM / DICOMweb ingest (target.md item 20) | **partial / blocked** — `clinical-dicom-v1` accepts classic MR, de-identifies it as `ingest-dicom-v1`, assigns modalities from headers, reorients to LPS, and resamples to 1 mm. SRI24 registration and skull stripping are not in the repository, so the study is refused and is not inference-eligible. Input similarity stays `not_run` until that contract exists. Same queue and worker. See [docs/dicom_preprocessing_contract.md](docs/dicom_preprocessing_contract.md) |
