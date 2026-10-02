# RANO response assessment

**Status:** shipped as a calculator. Built 2026-10-03.
**Criteria:** RANO 2010 for high-grade glioma.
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

- **RANO 2.0 (2023) is not implemented.** It revises the baseline for newly
  diagnosed glioblastoma, the handling of non-enhancing tumour, and confirmation
  requirements. `criteria_version` names the rule set that produced every result.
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
- A single reader entering values is not a reviewed assessment, and nothing here
  records who entered them — there is no audit trail in this application yet.

## Sources

- [RANO 2.0: critical updates and practical considerations for radiological assessment in neuro-oncology](https://link.springer.com/article/10.1007/s11604-025-01821-6)
- [Summary of Key Points of the Response Assessment in Neuro-Oncology (RANO) 2.0](https://kjronline.org/DOIx.php?id=10.3348%2Fkjr.2024.0016)
- [Determining Progressive Disease Using RANO 2.0 — Further Clarifications and Explanations](https://kjronline.org/DOIx.php?id=10.3348%2Fkjr.2024.0476)
- [Early Pseudoprogression following Chemoradiotherapy in Glioblastoma Patients: The Value of RANO Evaluation](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3755387/)
- [Evolution and implementation of radiographic response criteria in neuro-oncology](https://academic.oup.com/noa/article/5/1/vdad118/7272996)
