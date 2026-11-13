# RANO response assessment

**Status:** shipped as a calculator. RANO 2010 built 2026-10-03. RANO 2.0 added 2026-11-11. RANO-LGG added 2026-11-11.
**Criteria:** `RANO 2010 (high-grade glioma)`, `RANO 2.0 (2023)`, and, separately, `RANO-LGG (2011)`.
**What it is:** published thresholds applied to criteria a reader enters.
**What it is not:** a measurement, a prediction, or an automated RANO assessment.

---

## 1. Why a calculator and not a measurement

This application already computes a bidimensional product from the segmentation
mask, and `ARCHITECTURE.md` states plainly that it is **not** a RANO
measurement: RANO requires a reader-chosen slice and reader-drawn perpendicular
diameters.

That ruled out the obvious design. Feeding the automated product into a RANO
calculation would produce a "RANO category" from a non-RANO measurement — a
category that looks authoritative and is not. So the reader enters the sum of
products of perpendicular diameters (SPD) themselves, measured where they
normally measure it, and this module applies the rules.

That leaves the calculator with exactly the work that is error-prone by hand:

1. **The comparison bases differ by category.** Progression is measured from the
   **nadir**; a partial response from **baseline**. Using one for both is the
   common mistake, and it changes the answer — a lesion that fell from 1000 to
   400 mm² and rebounded to 520 is *progression* (30 % above nadir) while still
   48 % *below* baseline.
2. **The post-radiotherapy window changes what may be asserted.**
3. **Corticosteroid dose gates both the progression and the response criterion.**

An automated extent may still be taken as a **starting point** in the entry
form. Doing so sets `measurement_source` to `automated_extent`, and every
assessment computed from it carries a reason saying it is not a reader-drawn
measurement and therefore not a RANO assessment. The provenance travels with the
number rather than being lost at the point of entry.

## 2. The rules as implemented

`backend/app/services/rano.py` is a pure module over an ordered list of
timepoints. Thresholds are named constants, not inline numbers, so they can be
checked against the publication without reading the branching.

| Category | Rule |
|---|---|
| **CR** | All enhancing disease gone, off corticosteroids, not clinically worse. Sustained ≥ 4 weeks. |
| **PR** | SPD ≥ 50 % below **baseline**, corticosteroid dose same or lower, not clinically worse. Sustained ≥ 4 weeks. |
| **PD** | SPD ≥ 25 % above the **nadir**, or a new lesion, or unequivocal non-enhancing progression, or clinical deterioration. |
| **SD** | None of the above. |

Measurable disease is both perpendicular diameters ≥ 10 mm on ≥ 2 slices. With no
measurable disease at baseline, a partial response cannot be assessed by
measurement, and the series says so.

### The baseline is not a response

The first study sets the reference. A response category describes a change from a
baseline, so the baseline itself is `not_evaluable` with that stated as the
reason — not silently blank.

### Corticosteroid gating

- A measured **increase** on a **reduced** dose is not called progression. RANO
  requires the increase to occur on a stable or increasing dose, so the category
  is withheld and a confirmatory scan is required.
- A measured **decrease** on an **increased** dose is not called a response; it
  is recorded as stable disease with the reason.
- The gate applies to the *measurement* criterion only. A new lesion on a reduced
  dose is still progression.

### Enhancement reappearing from zero

A percentage increase needs something to increase from. Enhancement appearing
where the nadir was zero is the *appearance* of disease, which RANO handles as a
new lesion rather than as a 25 % increase, so the measurement criterion does not
fire and the reason says which rule applies instead.

## 3. The post-radiotherapy window

The window dates come from the subject's **treatment events** — every
radiotherapy course's end — and each study is judged against the most recent
course that ended **on or before** it. Re-irradiation is ordinary in recurrent
glioma, and judging an early study against a later course would be wrong in the
direction that matters: it would withhold a genuine progression.

`SubjectRecord.radiotherapy_end_date` is a fallback for dates entered before
treatment events existed. A radiotherapy event always takes precedence, and
`radiotherapy_window_source` on the response payload says which was used.

Within **12 weeks** of the end of radiotherapy, pseudoprogression is common, and
RANO does not allow progression to be called from imaging alone. It requires two
sequential scans ≥ 4 weeks apart, a new lesion clearly **outside the radiation
field**, or pathological confirmation.

This application does not know the radiation field. So inside that window an
imaging-only progression is **withheld**: `category` becomes `not_evaluable` and
`provisional_category` carries `PD`, which is the same shape the tumour-type
panel uses when a headline is not supported. The UI renders it as *"Progression
suspected — not confirmed"*, never as a bare `PD` chip and never as nothing.

Clinical deterioration is not imaging, so it is still progression inside the
window.

### Retrospective pseudoprogression

Because the whole series is available, a withheld progression can be settled
later, which is a judgement no single-timepoint tool can make:

- A study ≥ 4 weeks later showing SD, PR or CR → the earlier study is marked
  `pseudoprogression`.
- A study ≥ 4 weeks later showing progression → the withheld category is
  **promoted** to an asserted `PD`, with the confirming date in the reason.

A scan fewer than 28 days later settles nothing, and the assessment stays open
(`confirmed: null`) rather than being resolved on insufficient interval.

## 4. Why nothing is stored

Only the reader's **inputs** are stored (`rano_assessments`). Every category is
computed on read. Correcting an SPD re-derives not just that study but every
category downstream of it, because the nadir may have moved. A stored category
would go stale silently the moment a threshold or an input changed.

## 5. Undated studies are excluded, not reordered

A response category describes a change over time. A study with no acquisition
date has no verifiable place in time, so it is left out of the series entirely
rather than placed by upload order, and the excluded ids are listed so the
omission is visible. This is the same rule the volume timeline applies.

## 6. Limits worth stating plainly

- **RANO 2.0 (2023) is a second calculator, not a replacement.** Version string
  `RANO 2.0 (2023)`. RANO 2010 remains `RANO 2010 (high-grade glioma)`. Inputs
  for RANO 2.0 are stored in `rano_2_assessments`. A historical
  `rano_assessments.criteria_version` of null is RANO 2010, because that table
  was written only by the RANO 2010 path. The null is not backfilled. Categories
  are still computed on read, each series from its own rows. One study can hold
  both. Editing one does not write the other.
- **RANO-LGG (2011) is a third calculator.** Version string `RANO-LGG (2011)`.
  Inputs are stored in `rano_lgg_assessments`. Saving or editing that row does
  not write `rano_assessments` or `rano_2_assessments`. A row whose stored
  version is not `RANO-LGG (2011)` is not recategorised under the current
  rules. The model's WHO grade does not select it.
- **Treatment detail is free text.** Dose, fractionation and regimen live in a
  label and nothing computes on them. Only a radiotherapy course's end changes an
  assessment.
- **Steroid dose is per study, not a history.** It is entered on each study's
  assessment rather than tracked as a continuous record, so a dose change between
  studies is visible only through those two values.
- **The radiation field is unknown**, so the "outside the field" branch of the
  new-lesion rule is left to the reader, and every new-lesion reason says so.
- **Clinical deterioration "not attributable to another cause"** is the reader's
  judgement; the calculator takes the entered status at face value and says so.
- A single reader entering values is not a reviewed assessment. Saving the row
  records who did it, and the role they held then, on the audit trail. That
  record is operational traceability. It is not a second reader and it is not
  a regulatory audit.

## 7. RANO 2.0, as implemented

**Source.** Wen PY, van den Bent M, Youssef G, et al. RANO 2.0: Update to the
Response Assessment in Neuro-Oncology Criteria for High- and Low-Grade Gliomas
in Adults. *J Clin Oncol.* 2023;41(33):5187-5199. doi:10.1200/JCO.23.01059.
Where the primary paper states the requirement and the operational guide states
the residual category, the guide is Ellingson BM, Sanvito F, Cloughesy TF, et al.
*AJNR Am J Neuroradiol.* 2024;45(12):1846-1856, coauthored by the RANO 2.0 group.

**What is implemented, from Wen 2023.**

| Rule | Implementation |
|---|---|
| Partial response | ≥50% decrease in the reader-entered SPD **from baseline**, stable or decreasing corticosteroids, clinically stable or improved, sustained ≥4 weeks |
| Progression | ≥25% increase in SPD **from the nadir** (smallest SPD at baseline or afterwards), on a stable or increasing corticosteroid dose; or a new lesion; or clinical deterioration as entered |
| Newly diagnosed, radiotherapy | Reader selects this setting. Baseline is the first MRI on or after the recorded radiotherapy end. Pre-radiotherapy scans are not the baseline and not the nadir. The recommended 21–35 day window is reported; a scan outside it is still used if it is the first post-radiotherapy scan, and the reason says so |
| No radiotherapy date | Not treated as "radiotherapy did not occur". No baseline is chosen |
| Pretreatment / recurrent | Reader selects this setting. The first measured study is the baseline. The ≤14 day pre-treatment interval is not checked |
| 12-week confirmation | Inside 84 days of a recorded radiotherapy end, imaging progression is provisional until a scan ≥4 weeks later shows an **additional** ≥25% increase against that scan. The date of progression stays on the earlier scan. Outside 12 weeks, confirmation is not required |
| Non-enhancing disease | Not a progression criterion for contrast-enhancing disease unless the reader selects antiangiogenic assessment. Then the reader's unequivocal-progression flag counts. The stored `NE` measurement is not used |
| Complete response | Enhancing SPD of 0, recorded corticosteroid dose of 0, clinically stable or improved, sustained ≥4 weeks. A dose above zero that is stable or lower than baseline is a partial response, not a complete response |

A missing corticosteroid dose is unavailable. It is not treated as zero and not
treated as stable. A measured increase or a measured response in that case stays
`not_evaluable` with a provisional category.

**What is not implemented.**

- Volumetric thresholds (65% decrease, 40% increase). Mask volumes are not RANO
  measurements.
- Minor response. RANO-LGG is a separate criteria set (section 8) and is not
  applied by this calculator.
- iRANO. Confirmation is not extended for immunotherapy.
- KPS, ECOG and NANO numeric thresholds. Clinical status is the entered value.
- A physiologic corticosteroid replacement dose, as distinct from any dose above
  zero.
- Radiation field, histopathology, and leptomeningeal disease. They cannot waive
  the 12-week confirmation.
- A new response baseline after re-irradiation. The baseline stays the first
  post-radiotherapy scan after the earliest recorded radiotherapy end, or the
  pretreatment scan when the reader selected that setting.
- Using `NE` (union of BraTS labels `{1, 2}`) as a T2/FLAIR target-lesion
  product. T2/FLAIR signal is not specific to tumour. It may include treatment
  effect and gliosis.

The panel states the §7.9 wording and, when more than one version has a result
and they differ, shows each of them. It does not choose.

## 8. RANO-LGG, as implemented

**Source.** van den Bent MJ, Wefel JS, Schiff D, et al. Response assessment in
neuro-oncology (a report of the RANO group): assessment of outcome in trials of
diffuse low-grade gliomas. *Lancet Oncol.* 2011;12(6):583-593.
doi:10.1016/S1470-2045(11)70057-2.

The Lancet table is not available as open full text in this repository. The
thresholds below are those reproduced with permission from that paper in
Chukwueke UN, Wen PY. Use of the Response Assessment in Neuro-Oncology (RANO)
criteria in clinical trials and clinical practice. *CNS Oncol.* 2019;8(1):CNS28.
Table 3. doi:10.2217/cns-2018-0007. The comparison point for progression, and
the requirement that a size increase be on a stable or increasing corticosteroid
dose, are the working-group criteria restated by Kim MM, Lawrence TS, Cao Y.
*Semin Radiat Oncol.* 2015;25(3):172-180. Table 1, which cites van den Bent 2011.
The minor-response bounds follow van den Bent MJ, et al. *Neuro-Oncology.* 2025.
doi:10.1093/neuonc/noaf173: at least a 25% and less than a 50% reduction. That
matches the 2019 table, where stable disease is a decrease of less than 25% and
partial response is at least 50%. The 2019 prose also says ">25% but <50%".
Exactly 25% is implemented as minor response because stable disease in the table
excludes it, and the 2025 paper by the original first author says "at least 25%".

This is a supported subset. It is not complete compliance with the 2011 paper.

**What is implemented.**

| Rule | Implementation |
|---|---|
| Measurement | Reader-entered product of perpendicular diameters of the T2/FLAIR target lesion. Stored as `t2_flair_spd_mm2`. The automated `NE` measurement is not accepted as that product. An `automated_extent` source is `not_evaluable` and is not the baseline |
| Baseline | The earliest reader-entered RANO-LGG study. The baseline itself is `not_evaluable` |
| Complete response | Product of 0, no new lesion, no new or increased enhancement, reader confirms residual enhancement is absent, recorded corticosteroid dose of 0, clinical status stable or improved. No four-week hold: the reproduced table states that duration for partial response only |
| Partial response | At least 50% decrease from baseline, same or lower corticosteroid dose than baseline, clinical status stable or improved, no new lesion and no new or increased enhancement, still present on a study at least 28 days later. Until then the category is `not_evaluable` with provisional `PR` |
| Minor response | Decrease of at least 25% and less than 50% from baseline, with the same steroid, clinical, and lesion conditions as partial response. No duration is applied |
| Stable disease | None of the response or progression categories, corticosteroid dose same or lower than baseline, clinical status stable or improved, and the product has not increased by 25% or more |
| Progression | Any of: a new lesion the reader does not attribute to radiation effect; new or increased enhancement; clinical deterioration as entered; unequivocal progression of non-measurable disease; or a product at least 25% above the smallest prior reader-entered product (baseline or best response) on a corticosteroid dose stable or higher than the dose at that nadir |
| Non-measurable disease | Percentage thresholds are not applied. Stable disease or progression then depends on the entered clinical, steroid, and unequivocal-progression findings |
| Missing values | A missing product is not zero. A missing corticosteroid dose is not zero and is not stable. Either leaves the affected category `not_evaluable` |

Progression is compared with the nadir. Partial response, minor response, and
complete response are compared with baseline. A size increase on a reduced
corticosteroid dose is not called progression. An increase in corticosteroids
alone is not progression.

**What is not implemented.**

- A physiologic corticosteroid replacement dose. Complete response requires a
  recorded dose of zero. Any dose above zero is not treated as "off
  corticosteroids".
- An automatic post-radiotherapy window. Whether new T2/FLAIR signal is
  radiation effect is the reader's judgement. The radiation field is not known.
- Failure to return for evaluation, death, and attribution of deterioration to
  a comorbid event. Clinical status is the entered value.
- KPS, cognition, seizure control, and patient-reported outcomes.
- Volumetric thresholds and growth-rate kinetics, including those discussed in
  the 2025 RANO perspective. Those are not the 2011 criteria.
- A numeric minimum diameter. The reader marks the lesion measurable or not.
- iRANO.
- Using `NE` (BraTS labels `{1, 2}`) as the T2/FLAIR target-lesion product.
  T2/FLAIR signal is not specific to tumour. It may include treatment effect
  and gliosis.

The reader's selection is the only way a study is assessed under this version.
A predicted WHO grade of 2, 3, or 4, a missing grade, and a recorded pathology
grade do not create or change a RANO-LGG row.

## Sources

- [Response assessment in neuro-oncology (a report of the RANO group): assessment of outcome in trials of diffuse low-grade gliomas](https://doi.org/10.1016/S1470-2045(11)70057-2) — van den Bent et al., *Lancet Oncol* 2011. Primary RANO-LGG paper
- [Use of the Response Assessment in Neuro-Oncology (RANO) criteria in clinical trials and clinical practice](https://doi.org/10.2217/cns-2018-0007) — Chukwueke and Wen, *CNS Oncol* 2019. Table 3 reproduces the 2011 criteria with permission
- [Advances in MR and PET imaging: assessing response in the treatment of low grade glioma](https://doi.org/10.1016/j.semradonc.2015.02.003) — Kim, Lawrence, and Cao, *Semin Radiat Oncol* 2015. Table 1 cites van den Bent 2011
- [The use of minor response, volumetric assessment and growth rate kinetics as endpoints in grade 1–3 glioma clinical trials: A RANO perspective](https://doi.org/10.1093/neuonc/noaf173) — van den Bent et al., *Neuro-Oncology* 2025. Clarifies the 25% to <50% minor-response bounds. Volumetric proposals in that paper are not implemented
- [Updated Response Assessment Criteria for High-Grade Gliomas: Response Assessment in Neuro-Oncology Working Group](https://pubmed.ncbi.nlm.nih.gov/20231676/) — Wen et al., RANO 2010
- [RANO 2.0: Update to the Response Assessment in Neuro-Oncology Criteria for High- and Low-Grade Gliomas in Adults](https://pmc.ncbi.nlm.nih.gov/articles/PMC10860967/) — Wen et al., *J Clin Oncol* 2023
- [A Neuroradiologist's Guide to Operationalizing the Response Assessment in Neuro-Oncology (RANO) Criteria Version 2.0 for Gliomas in Adults](https://www.ajnr.org/content/45/12/1846) — Ellingson et al., AJNR 2024
- [RANO 2.0: critical updates and practical considerations for radiological assessment in neuro-oncology](https://link.springer.com/article/10.1007/s11604-025-01821-6)
- [Summary of Key Points of the Response Assessment in Neuro-Oncology (RANO) 2.0](https://kjronline.org/DOIx.php?id=10.3348%2Fkjr.2024.0016)
- [Determining Progressive Disease Using RANO 2.0 — Further Clarifications and Explanations](https://kjronline.org/DOIx.php?id=10.3348%2Fkjr.2024.0476)
- [Early Pseudoprogression following Chemoradiotherapy in Glioblastoma Patients: The Value of RANO Evaluation](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3755387/)
- [Evolution and implementation of radiographic response criteria in neuro-oncology](https://academic.oup.com/noa/article/5/1/vdad118/7272996)
