# Tumour Grade — Dataset Investigation and Comparison

**Phase 1–3 deliverable. Research artefact. No grade model exists in this
repository, no grade model has been trained, and nothing in the production API
has changed.**

This document records what was investigated, what was verified against primary
sources, and which dataset is recommended. It is deliberately separate from the
released tumour-type classifier, which remains untouched
([`classification_v1.md`](classification_v1.md)).

| | |
|---|---|
| Investigation date | 2026-09-29 |
| Recommended dataset | **UCSF-PDGM** (TCIA, DOI [10.7937/tcia.bdgf-8v37](https://doi.org/10.7937/tcia.bdgf-8v37), CC BY 4.0) |
| Recommended external validation | **BraTS-TCGA-GBM + BraTS-TCGA-LGG** analysis results (TCIA, CC BY 3.0) |
| Label verification status | **Labels verified from the official metadata file**, downloaded and counted — see §2 |
| Imaging verification status | **Not yet downloaded.** Access route documented in §6; a 142 GB package vs 21 GB free local disk is the one open logistics item |
| Machine-readable audit | [`grade_dataset_label_audit.json`](grade_dataset_label_audit.json), reproduced by `training/grade/audit_grade_labels.py` |

---

## 1. What was investigated

Every candidate below was checked against its **official** source (TCIA
collection page, challenge site, or the dataset's own data descriptor), not
against a Kaggle mirror's description. Where a claim could not be verified from
a primary source it is marked **unverified** rather than stated.

| # | Candidate | Contains real grade labels? | Verdict |
|---|---|---|---|
| 1 | **UCSF-PDGM** | **Yes — WHO CNS 2021 grade 2 / 3 / 4, per case** | **Selected (training + internal test)** |
| 2 | **BraTS 2020** | Yes — but **HGG / LGG only**, not a WHO numeral | Optional second external set; access requires manual approval |
| 3 | **BraTS-TCGA-GBM / BraTS-TCGA-LGG** (TCIA analysis results) | Grade not in the imaging package; obtainable by joining GDC clinical data on the TCGA barcode | **Selected (external validation)** |
| 4 | **EGD** (Erasmus Glioma Database) | Yes — WHO 2016 grade, 716 of 774 patients | Deferred — data usage agreement required |
| 5 | **UPENN-GBM** | No grade *variation* — all glioblastoma | Rejected |
| 6 | **REMBRANDT** | Yes — grade II / III / IV | Rejected — restricted licence + severe domain mismatch |
| 7 | **BraTS 2021 / 2023 (GLI, SSA)** | **No** — the HGG/LGG split was dropped after 2020 | Rejected |
| 8 | **IvyGAP, CPTAC-GBM, LUMIERE, Brain-Tumor-Progression** | Single grade (GBM) | Rejected |
| 9 | **LGG-1p19qDeletion** | Grade II/III only | Rejected — see §5.4 (site would predict class perfectly) |
| 10 | **UCI "Glioma Grading Clinical and Mutation Features"** | Yes, but **no imaging** | Rejected — not an imaging dataset |
| 11 | **Kaggle "Brain Tumor Classification (MRI)"** and similar | No grade label of any kind | Rejected (already rejected for v1) |

---

## 2. UCSF-PDGM — full record

**University of California San Francisco Preoperative Diffuse Glioma MRI.**

| Field | Value | Verified from |
|---|---|---|
| Official source | [cancerimagingarchive.net/collection/ucsf-pdgm](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/) | TCIA collection page |
| DOI / identifier | [10.7937/tcia.bdgf-8v37](https://doi.org/10.7937/tcia.bdgf-8v37) — **Version 5**, 2025-05-30 | TCIA |
| Publication | Calabrese E, Villanueva-Meyer JE, Rudie JD, Rauschecker AM, Baid U, Bakas S, Cha S, Mongan JT, Hess CP. *Radiology: Artificial Intelligence* 2022;4(6):e220058 ([PMC9748624](https://pmc.ncbi.nlm.nih.gov/articles/PMC9748624), [arXiv:2109.00356](https://arxiv.org/abs/2109.00356)) | Journal |
| Licence | **CC BY 4.0** + TCIA Data Usage Policy | TCIA collection page |
| Number of patients | **495** | TCIA: *"the true number of patients in this Collection is 495 not 501"* |
| Number of cases (studies) | **501** — 6 are follow-up scans of patients already present | TCIA + metadata CSV (§2.2) |
| MRI modalities | 3D T1 pre-contrast, 3D T1 post-contrast, 3D T2, 3D T2/FLAIR, SWI, DWI, 3D ASL perfusion, 2D 55-direction HARDI, plus derived MD/AD/RD/FA | TCIA / paper |
| 3D or 2D | **3D**, 1 mm isotropic | Paper |
| File format | NIfTI (`.nii.gz`) + `.bval`/`.bvec`. **Original DICOM is not available** | TCIA |
| Patient IDs | `UCSF-PDGM-0004` … `UCSF-PDGM-0540`; follow-up scans renamed `UCSF-PDGM-0429_FU003d` (base ID + days) | Metadata CSV |
| Grade labels | Column **`WHO CNS Grade`**, values **`2`, `3`, `4`** | Metadata CSV + glossary |
| Grade definition | *"Grade per the 2021 World Health Organization Classification of Tumors of the Central Nervous System (WHO CNS 2021)"* — [doi:10.1093/neuonc/noab106](https://doi.org/10.1093/neuonc/noab106) | `UCSF-PDGM-metadata_glossary.csv`, verbatim |
| IDH status | Per case, as mutation subtype (`IDH1 p.R132H`, `wildtype`, `mutated (NOS)`, …), UCSF500 NGS panel | Metadata CSV + glossary |
| Histopathology | Column `Final pathologic diagnosis (WHO 2021)`: *Glioblastoma, IDH-wildtype* / *Astrocytoma, IDH-mutant* / *Astrocytoma, IDH-wildtype* / *Oligodendroglioma, IDH-mutant, 1p/19q-codeleted*. Also MGMT status + index, 1p/19q, extent of resection, overall survival | Metadata CSV |
| Segmentation masks | **Yes** — 3 compartments (enhancing tumour, non-enhancing/necrotic core, FLAIR abnormality), produced by an ensemble of prior BraTS-winning algorithms then **manually corrected and neuroradiologist-approved** as part of BraTS 2021 | Paper |
| Train/test split | **None provided.** We define our own (see [`grade_task_definition.md`](grade_task_definition.md) §4) | — |
| Download requirements | IBM Aspera Connect via TCIA Faspex; **142 GB**. Metadata CSVs are ordinary HTTP downloads | TCIA |
| Access restrictions | **None** beyond CC BY 4.0 attribution and the TCIA Data Usage Policy. No application, no DUA, no embargo | TCIA |
| Potential leakage | **Material — see §2.3.** 298 studies carry a BraTS 2021 ID; 260 of the 495 patients were in the training/validation split of *this repository's deployed segmentation U-Net*, and **all 260 are grade 4** | Computed, §2.3 |
| Potential domain mismatch | Single scanner (3 T GE Discovery 750, 8-channel head coil), single institution; volumes live in each patient's own T2/FLAIR space, **not** the BraTS SRI24 atlas grid | Paper |

### 2.1 Why this dataset and not a mirror

`UCSF-PDGM-metadata_v5.csv` (54 kB) and `UCSF-PDGM-metadata_glossary.csv` were
downloaded directly from TCIA and are the label source of record. A third-party
Hugging Face mirror exists
([`chehablab/UCSF_PDGM`](https://huggingface.co/datasets/chehablab/UCSF_PDGM),
1.6 GB, CC BY 4.0, 77,655 2-D slices from 501 volumes with `who_grade`), and it
is attractive because it is 1 % of the download size. It is **not** accepted as
the label source, and it must not be the source of the frozen test set, because:

* it carries **T1, T1c, T2 and a binary tumour mask only — no FLAIR**, and FLAIR
  is one of the four modalities this application's pipeline is built around;
* it is 2-D 240×240 slices, so the 3-D geometry and the 3-compartment
  segmentation (enhancing / necrotic / FLAIR-abnormality) are both lost — and
  the compartment breakdown is exactly the signal a grading model should use;
* provenance is a third party, not the collection's investigators.

It is acceptable for one narrow purpose: a pipeline smoke-test before the 142 GB
download, **after** verifying that its per-volume `who_grade` matches the
official CSV for all 501 volumes. That check is a prerequisite, not an
assumption.

### 2.2 Label audit — actually computed, not quoted

Run against `UCSF-PDGM-metadata_v5.csv` (501 rows, 501 unique IDs, 0 missing
grades):

| | Grade 2 | Grade 3 | Grade 4 | Total |
|---|---:|---:|---:|---:|
| **Studies** | 56 | 43 | 402 | 501 |
| **Patients** (after collapsing the 6 follow-ups) | 56 | 43 | **396** | **495** |

Grade × integrated diagnosis, all 501 studies:

| Grade | Diagnosis | n |
|---:|---|---:|
| 2 | Astrocytoma, IDH-mutant | 35 |
| 2 | Oligodendroglioma, IDH-mutant, 1p/19q-codeleted | 11 |
| 2 | Astrocytoma, IDH-wildtype | 10 |
| 3 | Astrocytoma, IDH-mutant | 27 |
| 3 | Astrocytoma, IDH-wildtype | 14 |
| 3 | Oligodendroglioma, IDH-mutant, 1p/19q-codeleted | 2 |
| 4 | Glioblastoma, IDH-wildtype | 374 |
| 4 | Astrocytoma, IDH-mutant | 28 |

Two things follow, and both matter for how the model may be described:

1. **Grade 4 is not the same thing as glioblastoma here.** 28 of the 402 grade-4
   studies are *Astrocytoma, IDH-mutant* — WHO CNS 2021 grades IDH-mutant
   astrocytoma 4 on molecular/histological criteria without calling it
   glioblastoma. A model trained on this target predicts **grade**, not "GBM".
2. **Grade is not a proxy for IDH status.** Grade 4 contains 28 IDH-mutant
   cases and grade 2 contains 10 IDH-wildtype cases, so the label cannot be
   recovered from, or silently substituted by, IDH.

The 6 follow-up studies, all grade 4, are named on the TCIA page and confirmed
in the CSV:

`UCSF-PDGM-0391_FU016d` · `UCSF-PDGM-0396_FU175d` · `UCSF-PDGM-0409_FU001d` ·
`UCSF-PDGM-0429_FU003d` · `UCSF-PDGM-0431_FU001d` · `UCSF-PDGM-0433_FU007d`

Each is a repeat scan of the base ID it is named after (e.g. the study formerly
released as `UCSF-PDGM-0315` is a 7-day follow-up of `UCSF-PDGM-0433`). Grade is
consistent within all 6 patients. **Patient grouping rule:** strip the `_FU\d+d`
suffix and the leading zero-padding; 501 studies → 495 patients.

**One documented inconsistency.** The TCIA collection page's narrative text says
*"55 (11%) grade II, 42 (9%) grade III, and 403 (80%) grade IV"*, using WHO 2016
Roman numerals. The versioned metadata file (v5) says 56 / 43 / 402, which is
what the peer-reviewed paper reports. The CSV is the source of record — it is
versioned, machine-readable, and the glossary defines the grading edition — but
the discrepancy is real, affects 1–2 cases at the grade-3/4 boundary, and is
recorded here rather than smoothed over.

### 2.3 Leakage this dataset creates against *this* repository

The production segmentation U-Net (`models/best_model.pth`) was trained on the
BraTS 2021 training set (1251 cases; 1001 train / 250 validation, seed 42 — from
the run artefacts that produced the checkpoint). UCSF contributed cases to BraTS
2021, and the UCSF metadata carries the mapping (`BraTS21 ID`).

Joining the two:

| | Patients |
|---|---:|
| UCSF-PDGM patients with a BraTS 2021 ID | 298 studies → 296 patients |
| **…that the deployed U-Net trained or validated on** | **260** (262 studies: 214 in its train split, 48 in its validation split) |
| …their grade distribution | **grade 4: 260. Grade 2: 0. Grade 3: 0** |
| UCSF-PDGM patients the U-Net has never seen | 235 (grade 2: 56, grade 3: 43, grade 4: 136) |

This is a confound, not a curiosity: segmentation-model exposure is **perfectly
correlated with the positive class**. If the grade pipeline takes its tumour ROI
from the production U-Net, the masks will be systematically better on grade-4
cases for a reason that has nothing to do with grade. The mitigation is
specified in [`grade_training_plan.md`](grade_training_plan.md) §7 and is
non-negotiable: train and evaluate on the dataset's own expert-corrected masks,
and report the U-Net-mask number separately, split by exposure.

---

## 3. BraTS 2020 — full record

| Field | Value | Verified from |
|---|---|---|
| Official source | [med.upenn.edu/cbica/brats2020/data.html](https://www.med.upenn.edu/cbica/brats2020/data.html) | CBICA |
| DOI / identifier | Menze et al. *IEEE TMI* 2015 [10.1109/TMI.2014.2377694](https://doi.org/10.1109/TMI.2014.2377694); Bakas et al. *Sci Data* 2017 [10.1038/sdata.2017.117](https://doi.org/10.1038/sdata.2017.117); Bakas et al. [arXiv:1811.02629](https://arxiv.org/abs/1811.02629); TCIA [10.7937/K9/TCIA.2017.KLXWJJ1Q](https://doi.org/10.7937/K9/TCIA.2017.KLXWJJ1Q), [10.7937/K9/TCIA.2017.GJQ7R0EF](https://doi.org/10.7937/K9/TCIA.2017.GJQ7R0EF) | CBICA (citation is mandatory) |
| Licence | No SPDX licence. Free use conditioned on citing the five references above; the challenge's data-use terms govern | CBICA |
| Number of patients / cases | **369 training cases** — **293 HGG, 76 LGG**. Validation and test cohorts carry no released labels | Literature; CBICA page confirms the cohort composition qualitatively |
| MRI modalities | T1, T1Gd, T2, T2-FLAIR | CBICA |
| 3D / format | 3D NIfTI, co-registered to one anatomical template, interpolated to 1 mm³, skull-stripped | CBICA |
| Patient IDs | `BraTS20_Training_XXX`; `name_mapping.csv` links BraTS'17–'20 IDs and TCGA/TCIA IDs | CBICA |
| Grade labels | **HGG / LGG**, distributed with the training set. **Exact column layout to be verified against the delivered file** | CBICA describes the mapping file; column names unverified |
| Grade definition | *"glioblastoma (GBM/HGG) and lower grade glioma (LGG) … with pathologically confirmed diagnosis"* | Bakas 2017 / CBICA |
| IDH / histopathology | Not in the imaging package. Obtainable for the TCGA subset via GDC | CBICA |
| Segmentation masks | Yes — ET / ED / NCR-NET, expert-approved, 1–4 raters | CBICA |
| Train/test split | Challenge split; test labels never released | CBICA |
| Download requirements | Account on CBICA's Image Processing Portal (ipp.cbica.upenn.edu), manual approval (reported 3–4 days), then the "BraTS'20: Data Request" job. **Synapse does not host 2018–2020** | CBICA registration page |
| Access restrictions | Registration and approval required | CBICA |
| Potential leakage | **High against this repository.** The BraTS 2020 training cases are contained, re-numbered, in the BraTS 2021 training set that the deployed U-Net was trained on. Grade labels do not leak, but segmentation quality does | Reasoned from the challenge lineage; must be verified empirically before use (plan in [`grade_training_plan.md`](grade_training_plan.md) §8.2) |
| Potential domain mismatch | Low for imaging (identical preprocessing to this app's expected input); **high for labels** — see §4 | — |

---

## 4. What "grade" means in each dataset — the part that must not be blurred

| Dataset | Label as distributed | What it is | May we print "WHO Grade N"? |
|---|---|---|---|
| **UCSF-PDGM** | `WHO CNS Grade` ∈ {2, 3, 4} | Integrated histopathological + molecular grade under **WHO CNS 2021**, per the glossary | **Yes**, with the edition named |
| **BraTS 2020** | `HGG` / `LGG` | Cohort membership: glioblastoma vs "lower grade glioma", pathologically confirmed, **no numeral per case** | **No.** A model trained on this predicts **high-grade vs low-grade**, and must be called that |
| **BraTS-TCGA-GBM/LGG** | none in the imaging package | Grade must be joined from GDC clinical data: TCGA-GBM = glioblastoma; TCGA-LGG = `neoplasm_histologic_grade` G2/G3, i.e. **WHO 2007 histological** grading | Only as "WHO 2007 histological grade", never as CNS 2021 |
| **EGD** | grade (716/774) | **WHO 2016** subtype and grade | Only as "WHO 2016 grade" |

The mapping `HGG → WHO Grade 4` and `LGG → WHO Grade 2` is **not** performed
anywhere in this project. It is wrong in both directions under WHO CNS 2021:

* "LGG" in BraTS covers WHO grade II **and** III (the source calls it *lower
  grade*, not *low grade*);
* an IDH-wildtype grade II/III astrocytoma with molecular glioblastoma features
  is **grade 4** under CNS 2021 while sitting in a BraTS "LGG" folder;
* UCSF's own data shows the converse case: 28 grade-4 tumours that are
  IDH-mutant astrocytomas, not glioblastoma.

This is why UCSF-PDGM is the training set and BraTS 2020 is at most a *second*
external set, reported in its own vocabulary.

---

## 5. The rejected candidates, and why

### 5.1 UPENN-GBM
630 de-novo glioblastoma patients, TCIA, CC BY 3.0, ~357 GB, with
BraTS-style preprocessing and expert-corrected segmentations
([doi:10.1038/s41597-022-01560-7](https://doi.org/10.1038/s41597-022-01560-7)).
Every patient is the same grade. A classifier cannot be trained, and it cannot
be used as an external validation set on its own because a set with one class
has no specificity to measure.

### 5.2 EGD — Erasmus Glioma Database
774 patients, T1/T1c/T2/FLAIR, grade for 716, IDH for 467, 1p/19q for 259, WHO
2016 subtype for 415; manual segmentations for 374 and automatic for 400; scans
from four vendors registered to a common atlas and **defaced rather than
skull-stripped** ([doi:10.1016/j.dib.2021.107191](https://doi.org/10.1016/j.dib.2021.107191)).
Access is through Health-RI XNAT
([xnat.bmia.nl/data/archive/projects/egd](https://xnat.bmia.nl/data/archive/projects/egd))
under a data usage agreement supplied with the paper. It is the **best available
second external validation set** on scientific grounds — multi-vendor, large,
with a genuine low-grade population — and is deferred only because the DUA has
not been obtained. Deferred, not rejected: if the agreement is signed, §8 of
[`grade_training_plan.md`](grade_training_plan.md) applies unchanged.

### 5.3 REMBRANDT
130 patients with grade II/III/IV, but the TCIA collection requires a
**Restricted License Agreement** (facial-reconstruction risk), and the imaging
is raw multi-sequence clinical DICOM: not skull-stripped, not co-registered, no
tumour masks, highly heterogeneous acquisition. Both the access friction and the
domain gap disqualify it for this pipeline.

### 5.4 LGG-1p19qDeletion + a GBM-only collection
Tempting arithmetic — 159 grade II/III patients plus a grade-4 collection would
"make" a balanced grading set. **Rejected on principle.** Institution and
acquisition protocol would predict the class perfectly, so the model would learn
the site, not the tumour, and every metric would be meaningless. This is exactly
the kind of manufactured solution the investigation is meant to refuse.

### 5.5 BraTS 2021 / 2023
The HGG/LGG distinction was dropped after BraTS 2020; the 2021+ glioma releases
carry segmentations (and, for 2021, MGMT status for a subset) but **no grade
label**. The seven BraTS2021/BraTS-SSA cases present on this machine under
`~/Downloads/` are therefore unusable as grade data — useful only as pipeline
smoke-test inputs. (One of them, `BraTS2021_00621`, is in fact UCSF-PDGM-0534, a
grade-4 case — which is a neat illustration of §2.3 rather than a source of
labels.)

---

## 6. Comparison table

| Dataset | Patients | Grade labels | MRI modalities | Segmentation | Licence | Access | Patient IDs | Domain compatibility | Class balance | Rationale |
|---|---:|---|---|---|---|---|---|---|---|---|
| **UCSF-PDGM** | **495** (501 studies) | **WHO CNS 2021 grade 2/3/4**, per case, 0 missing | T1, T1c, T2, FLAIR (+SWI, DWI, ASL, HARDI) | **Yes** — 3-compartment, expert-corrected | **CC BY 4.0** | Public; Aspera, 142 GB | `UCSF-PDGM-XXXX` (+`_FU###d`) | High — 1 mm iso, skull-stripped, all four required modalities; different spatial grid | 56 / 43 / 396 (11 % / 9 % / 80 %) | Only accessible dataset with genuine per-case WHO grades, segmentations, and this app's four modalities |
| **BraTS 2020** | 369 (training) | **HGG/LGG only** | T1, T1Gd, T2, FLAIR | Yes | Citation-conditioned, no SPDX | Registration + manual approval | `BraTS20_Training_XXX` | **Highest** — identical preprocessing to the app's input | 293 / 76 (79 % / 21 %) | Label vocabulary differs from the target; segmentation-stage contamination against our U-Net |
| **BraTS-TCGA-GBM + -LGG** | 102 + 65 = **167** | Join from GDC: GBM (grade IV) vs LGG G2/G3, **WHO 2007** | T1, T1Gd, T2, FLAIR | Yes | **CC BY 3.0** | Public; Aspera, 767 MB + 536 MB | TCGA barcodes | High — BraTS-style, multi-institution | 102 / 65 (61 % / 39 %) | **Selected external set**: openly accessible, multi-site, genuine domain shift |
| **EGD** | 774 (716 graded) | WHO **2016** grade | T1, T1c, T2, FLAIR | 374 manual + 400 automatic | DUA | Health-RI XNAT application | EGD IDs | Medium — defaced, not skull-stripped | not verified | Best second external set; blocked on the DUA |
| **UPENN-GBM** | 630 | Single grade | T1, T1Gd, T2, FLAIR + advanced | Yes | CC BY 3.0 | Public, ~357 GB | `UPENN-GBM-XXXXX` | High | 100 % grade 4 | No class variation |
| **REMBRANDT** | 130 | Grade II/III/IV | Heterogeneous clinical | No | **Restricted** | Signed agreement | TCIA IDs | Low | not verified | Access + domain |
| **BraTS 2021/2023** | 1251 / varies | **None** | T1, T1ce, T2, FLAIR | Yes | Challenge terms | Public mirrors | `BraTS2021_XXXXX` | Highest | n/a | No grade label exists |

---

## 7. Recommendation

**Train and internally test on UCSF-PDGM. Externally validate on
BraTS-TCGA-GBM + BraTS-TCGA-LGG. Treat BraTS 2020 and EGD as optional second
external sets if and when access is granted.**

Reasons, in order of weight:

1. **It is the only accessible dataset whose labels are actual WHO grades.**
   The grading edition is named in the dataset's own glossary, the values are
   2/3/4, and no case is missing a grade. Nothing has to be inferred or mapped.
2. **The labels were verified here, from the official file**, not copied from a
   secondary description — §2.2, reproducible via
   `training/grade/audit_grade_labels.py`.
3. **Modality compatibility is exact** for the four sequences this application
   already requires, and the volumes are already skull-stripped at 1 mm
   isotropic.
4. **Expert-corrected segmentations ship with it**, which makes the
   ROI-based design possible without depending on the production U-Net for
   training data — the only way to break the exposure confound in §2.3.
5. **The licence is CC BY 4.0 with no application**, which keeps the work
   reproducible by a third party.

Against that, three properties constrain what may be claimed, and they are
carried into the task definition rather than argued away:

* **80 % of patients are grade 4.** Balanced metrics are mandatory; accuracy
  alone is meaningless here.
* **43 grade-3 patients** is too few for a released 3-class WHO grader — see
  [`grade_task_definition.md`](grade_task_definition.md) §5.
* **Single scanner, single institution.** Internal test performance will
  overstate deployment performance; the external set exists precisely to measure
  by how much.

### What is still blocking

| Item | Status |
|---|---|
| Licence / access to UCSF-PDGM | **Clear** — CC BY 4.0, no application |
| Grade labels | **Verified** — official metadata CSV, counted |
| Imaging download | **Open** — 142 GB via Aspera vs **21 GB free** on this host. Requires an external volume, a cloud VM, or per-file selection in Faspex. Handled in [`grade_training_plan.md`](grade_training_plan.md) §2 |
| External validation set | **Clear** — 1.3 GB total, CC BY 3.0, public |
| Grade labels for the external set | **Open** — requires a GDC clinical join on TCGA barcodes; straightforward but not yet done |
| 3-class WHO grading | **Blocked** — insufficient grade-3 patients (see task definition §5) |

---

## 8. Benign / malignant — the separate dataset question, answered

**Investigated 2026-10-01, on the question "why not train benign/malignant on
another dataset and combine it here?". Verdict: no suitable dataset exists, and
the task is a poor fit for a borrowed model even if one did.** No model was
trained. The shipped behaviour remains the WHO CNS 2021 derivation documented
in [`grade_benign_malignant.md`](grade_benign_malignant.md).

### 8.1 Candidates

Checked against primary sources, by the same rule as §1 — a Kaggle listing's
description is not a source.

| # | Candidate | Carries a real benign/malignant label? | Verdict |
|---|---|---|---|
| 12 | **Kaggle "TCD" (350 benign / 350 malignant)**, **"BTTypes" (1,200 / 1,200)** and similar | **Unverifiable** — no pathology report, no patient IDs, no provenance chain | **Rejected.** These are the same class of artefact as candidate #11, already rejected for v1. Image-level, not patient-level, so a patient's slices can straddle the split; several are re-labelled derivatives of the figshare set the tumour-type classifier already trains on. A measured accuracy here would not mean what it appears to mean |
| 13 | **MOTUM** (multi-centre, multi-parametric) | No — the cohort is **high-grade glioma vs brain metastasis**, both malignant | **Rejected** — no benign class to learn |
| 14 | **AJBDS-2023** | Labels are consultant **radiology reports**, not pathology | **Rejected** — 33 patients, and the label is an imaging impression, which is the thing a model is supposed to predict |
| 15 | **Meningioma-SEG-CLASS** (TCIA, DOI [10.7937/0TKV-1A36](https://doi.org/10.7937/0TKV-1A36)) | **Grade, not malignancy** — WHO grade I vs II, neuropathology-confirmed | **Rejected for this purpose** — see §8.2. The only scientifically serious candidate found |

### 8.2 Meningioma-SEG-CLASS, in full, because it is the near miss

| Field | Value | Consequence |
|---|---|---|
| Patients | **96** (55 grade I, 41 grade II) | A 20 % patient-level test split is ~19 patients, ~8 of them grade II. **This is the exact support that produced the 0.56-wide CI in [`grade_task_definition.md`](grade_task_definition.md) §5.2 and the 0/35 grade-3 recall in [`grade_3class_exploratory_results.md`](grade_3class_exploratory_results.md).** The null result would be bought a second time |
| Label | WHO grade I vs II, confirmed by two neuropathologists and a fellow | **Not a malignancy label.** Grade II (atypical) is intermediate, not malignant. Calling it "benign vs malignant" would be the same vocabulary substitution §4 refuses for HGG/LGG |
| Edition | **WHO 2016 Bluebook** | Edition drift. `grade_task_definition.md` §9.5: a set graded under an earlier edition is not measuring the same target, and the gap cannot be attributed to domain shift or re-grading without the molecular data |
| Grade III | **Absent** | Anaplastic meningioma — the one meningioma grade that is unambiguously malignant — is not in the dataset at all |
| Sequences | T1, T1-CE, T2-FLAIR | No standalone T2. The grade model's input is `[T1c, FLAIR, T2, mask]`, so the frozen input representation cannot be reused unchanged |
| Access | Clinical data CC BY 4.0; **imaging under NIH Controlled Data Access** | Not open. The same blocker that rejected EGD (§5) and REMBRANDT (§5) |

### 8.3 Why the task resists a borrowed model, independent of the data

1. **Malignancy is nearly a function of tumour type.** Diffuse glioma is
   malignant at WHO CNS 2021 grade 2 and above; pituitary adenoma is benign
   (carcinoma is well under 1 % of pituitary tumours); meningioma is roughly
   four-fifths WHO grade 1. A malignancy model trained across these would
   largely be relearning the tumour type — which the released classifier
   already predicts at 0.9583 accuracy on its own dataset — while adding a
   second error rate.
2. **It would compound three domains, not two.** The tumour-type classifier is
   already out of domain here (non-skull-stripped 0.49 mm clinical T1ce in
   training vs skull-stripped BraTS-format 1.0 mm at inference), and the result
   page says so. A third model from a fourth source inherits that gap with
   nothing measuring it.
3. **A prediction and a definition cannot be reconciled.** If the grade model
   returns grade 4 — malignant *by definition* under WHO CNS 2021 — and a
   borrowed classifier returns benign, there is no principled winner. The two
   are not the same kind of claim.

### 8.4 What was done instead

The tumour-type prediction is used **only to withhold**, never to assert. When
the classifier predicts meningioma or pituitary, the glioma premise behind the
WHO definition is contradicted: the malignancy statement is suppressed and the
grade carries a cohort caution. The grade, the group and the probability are
unchanged.

This is deliberately the opposite operation to the chaining
`grade_task_definition.md` §9.2 rules out. That section refuses to let the
classifier **gate** a grade prediction, because doing so compounds two
unmeasured error rates. Suppression carries the opposite risk profile: a
tumour-type error can only ever cost a caveat, never manufacture a claim. The
asymmetry is the justification, and a test asserts that no tumour type can
produce or change a malignancy call.

---

## 9. Sources

* UCSF-PDGM collection — <https://www.cancerimagingarchive.net/collection/ucsf-pdgm/>
* UCSF-PDGM metadata (v5) — <https://www.cancerimagingarchive.net/wp-content/uploads/UCSF-PDGM-metadata_v5.csv>
* UCSF-PDGM glossary — <https://www.cancerimagingarchive.net/wp-content/uploads/UCSF-PDGM-metadata_glossary.csv>
* Calabrese et al. 2022, *Radiology: AI* — <https://pmc.ncbi.nlm.nih.gov/articles/PMC9748624>
* WHO CNS 2021 classification — <https://doi.org/10.1093/neuonc/noab106>
* BraTS 2020 data — <https://www.med.upenn.edu/cbica/brats2020/data.html>
* BraTS 2020 registration — <https://www.med.upenn.edu/cbica/brats2020/registration.html>
* Bakas et al. 2017, *Scientific Data* — <https://doi.org/10.1038/sdata.2017.117>
* BraTS-TCGA-GBM — <https://www.cancerimagingarchive.net/analysis-result/brats-tcga-gbm/>
* BraTS-TCGA-LGG — <https://www.cancerimagingarchive.net/analysis-result/brats-tcga-lgg/>
* EGD — <https://doi.org/10.1016/j.dib.2021.107191>, <https://xnat.bmia.nl/data/archive/projects/egd>
* UPenn-GBM — <https://doi.org/10.1038/s41597-022-01560-7>
* REMBRANDT — <https://wiki.cancerimagingarchive.net/display/Public/REMBRANDT>
* Hugging Face mirror (not used as a source of truth) — <https://huggingface.co/datasets/chehablab/UCSF_PDGM>
* Meningioma-SEG-CLASS — <https://www.cancerimagingarchive.net/collection/meningioma-seg-class/>, <https://doi.org/10.7937/0TKV-1A36>
* MOTUM multi-centre brain tumour dataset — <https://www.nature.com/articles/s41597-024-03634-0>
* AJBDS-2023 — <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10790026/>
