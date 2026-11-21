# target.md — Sequential Build Order for Clinical Feature Completion

**Written:** 2026-10-12 against commit `f144174`
**Supersedes for sequencing purposes:** the unordered "Phase A / B / C" lists in
[`ANTIGRAVITY_HANDOFF.md`](ANTIGRAVITY_HANDOFF.md) §4
**Companion to:** [`roadmap.md`](roadmap.md) (which states *what* and *why*; this
states *in what order*, and *what must not be built*)

**Goal of this document.** Make the application as feature-rich and as
genuinely supportive to a radiologist and a neuro-oncologist as it can be
*without* the platform asserting a single thing it has not measured. Where a
feature is clinically valuable but cannot be fully evidenced, this document does
not drop it — it scopes it down to the honest version and writes the exact
disclaimer that must ship with it (§7).

---

## 1. How to read this

Items are numbered **1 → 22 in strict build order**. The order is not a
priority ranking. It is a dependency chain: each item is placed where it is
because building it earlier means building it twice, and building it later means
blocking something else.

| Column | Meaning |
|---|---|
| **Size** | S = under a day · M = a few days · L = a week or more · XL = a project with its own plan |
| **Blocks** | What cannot be built, or must be rebuilt, until this ships |
| **Disclaimer** | ✅ = a disclaimer in §7 must ship *with the feature*, in the same view, not in a footer |

Three tiers never move: **Tier 0 must precede every new surface** (it stops the
existing surfaces from being read wrongly), **Tier 5 must precede any
multi-user deployment**, and **Tier 6 item 21 cannot precede item 20** — see §4.

---

## 2. Standing constraints — unchanged by anything below

Every item in this document is scoped to add **no new clinical claim**.

1. **Research / decision-support prototype. Not a medical device. Not clinically
   validated.** No FDA 510(k), no De Novo, no CE-MDR. Must not be used for
   primary diagnosis or treatment decisions.
2. **The four-modality input contract holds.** T1, T1ce, T2, FLAIR are the only
   inputs to any model. Item 15 adds *viewing* of other sequences and explicitly
   excludes them from inference.
3. **Measurements are automated and mask-derived.** They are never labelled as a
   radiologist's measurement.
4. **An export can never disagree with the screen.** `export_service.py` does not
   recompute; it serialises. This rule decides item 6 — see §3.3.
5. **No prediction is recomputed from a human-edited mask.** Already enforced in
   `correction_service.py`; item 10 inherits it unchanged.
6. **A `null` is better than a `0.0`.** Empty denominators stay null.
7. **The reliability layer is a feature, not overhead.** Seed disagreement,
   calibration bins, operating point, cohort scope, withheld predictions,
   checkpoint SHA. A new panel that asserts more than it can support is a
   regression.

---

## 3. Corrections to the handoff, grounded in the tree

The handoff's feature inventory is accurate. Seven of its *effort and approach*
claims are not, and four of them change the build order. Read this section
before starting item 1.

### 3.1 The 2×2 grid is a layout change, not a data-loading project
The handoff implies four volumes must be loaded. They already are.
`ViewerPage.tsx:121` holds a `volumeCacheRef` — *"every modality of this case
parsed so far, shared by the 2D planes and the 3D view"* — and `ViewerPage.tsx:312`
already **prefetches all four** when the 3D view opens. The grid needs pane
layout, per-pane window state and linked slice indices. The parsing, the affine
handling and the caching exist. This is why item 4 sits early and is sized **M**,
not **L**.

### 3.2 "Brain / Subdural / Stroke / Bone" window presets are a CT concept and are wrong here
The handoff recommends them. They cannot be built as named, for three stacked
reasons:
* MRI has **no absolute intensity units** — unlike CT Hounsfield units, there is
  no physical scale for a preset to name.
* BraTS inputs are **per-volume foreground z-score normalised**
  (`backend/app/inference/brats/preprocessing.py:63`), so even relative values
  are not comparable between cases.
* The frontend NIfTI parser does **not** apply `scl_slope` / `scl_inter`
  (`frontend/src/lib/nifti.ts`), and the display path is 1–99th **percentile**
  windowing (`sliceExtraction.ts:399`).

So item 3 ships **per-sequence percentile window/level presets** (a different and
honest thing) and a readout labelled *stored voxel value, arbitrary units*. The
handoff's "**calibrated** cursor intensity readout" is **struck from scope** —
it cannot be delivered and is not deferred, it is withdrawn. See §7.3.

### 3.3 Server-side PDF rendering is the wrong resolution of the PDF question
`ARCHITECTURE.md:583` defers it on a dependency argument (weasyprint pulls cairo
and pango, awkward on the Hugging Face Space; reportlab means hand-duplicating
`ReportPage`). There is a second, stronger argument the handoff misses:

Key images are stored as **view references, not pixels**, by deliberate design
(`db/models.py:203`: *"A PNG would be a second copy of imaging data in a place
with no link back to the NIfTI it came from, and it would bake in a display
window that this application treats as presentation rather than data"*).
Rendering slices server-side therefore means re-implementing the affine-derived
orientation, the percentile normalisation and the overlay compositing in Python —
a second renderer that **can drift from the screen**, which constraint 4 forbids.

**The browser is already the renderer.** `PlaneView.tsx:245-266` draws through a
2D canvas, so `toBlob()` yields exactly what the reader saw. The correct shape is:
**client renders → server assembles and stores → server serves the PDF.** This
resolves the dependency question too: the server composes a document from
supplied PNGs and its own data, which needs no cairo and no pango.

That inversion is why **item 5 (slice capture) precedes item 6 (PDF)**.

### 3.4 The in-viewer brush already has its backend contract
`correction_service.py` validates geometry against the base mask, refuses to
resample, stores the base mask's SHA-256, recomputes measurements beside the
originals, and never overwrites model output. `PUT /results/{id}/correction`
exists (`api/v1/results.py:174`). The brush is a **frontend** feature
that terminates in that existing endpoint. Item 9 is the browser writer it
uses, and item 10 now paints a working copy and sends it through that writer.

### 3.5 RANO 2.0 is additive, not a rewrite
`services/rano.py` carries `CRITERIA_VERSION` for RANO 2010. A second rule set
lands beside the first. No migration, no reinterpretation of stored assessments.
Item 12 did that: `assess_series_rano_2` sits beside `assess_series`, historical
rows with a null `criteria_version` remain RANO 2010, and a RANO 2.0 row is a
separate record.

### 3.6 RBAC is additive onto an isolation model that already exists
`auth/models.py` has **no `role` column** — that part is real work. But
`owner_id` scoping is already pervasive across every service and every route, so
roles layer onto an enforced boundary rather than inventing one.

### 3.7 The retention sweep has two constraints the handoff does not name
Celery/Redis is not available in the deployment target (single container, Hugging
Face Space, `DATABASE_URL=sqlite:////app/data/app.db`), so the sweep needs an
**in-process scheduler**. And it must respect the **same 409 guard** that
`delete_case` uses while a job is active, or a sweep will delete files from under
the single worker. Also note: the Space filesystem is **ephemeral** unless a
persistent disk is attached — a retention policy is a correctness feature there,
not just a compliance one.

---

## 4. The build order

### Tier 0 — Per-case honesty, before any new surface

Both items convert something the project has **already measured** into a warning
on the case in front of the reader. `roadmap.md` §6 makes this argument for the
domain-shift flag and it is the same argument here: highest value per unit of
work in the document. Neither adds a claim. Both must precede new surfaces,
because a new surface built on a silently-wrong read is worse than no surface.

---

#### 1. Grade calibration-support readout
**Size:** S · **Blocks:** nothing · **Disclaimer:** ✅ §7.1

The grade ensemble's probability is shown; the **evidential support for that
particular probability** is not. The project has measured that p(4) in the
0.5–0.6 calibration bin holds **zero** evaluation patients, and that on
BraTS-Africa input p(4) lands in roughly 0.52–0.78 — where the 0.5 decision
threshold hides the problem entirely.

Surface, per case: which calibration bin this case's p(4) falls into, **how many
evaluation patients populate that bin**, and the measured accuracy in it. When
the bin is empty or thinly populated, say so in words.

* **Where:** `inference/grade/reliability.py`, `schemas/grade.py`,
  `components/results/WhoGradePanel.tsx`
* **Acceptance:** an empty bin renders as *"no evaluation patients in this
  probability band"*, never as a percentage. Bin counts come from the stored
  calibration artifacts (`docs/grade_resnet18_roi_v2_calibration.json`), never
  recomputed at request time.
* **Why not a "confidence %":** this is the honest inverse of the banned feature.
  It reports the *support* for a number instead of dressing the number up. See §6.2.

---

#### 2. Modality slot plausibility warning
**Size:** S · **Blocks:** nothing · **Disclaimer:** ✅ §7.2

A reader who uploads T1ce into the T2 slot gets a convincing, completely wrong
segmentation and **no warning at all**. This is the highest-severity silent
failure mode in the application.

Check the four volumes' intensity relationships against the training fingerprint
and flag an implausible assignment. **This never reassigns a slot** — slot-based
identity stays the user's declaration, which is the honest design. It only says
*this does not look like what you said it is*.

* **Where:** extend `validation/input_domain.py`, reuse the input-similarity plumbing
  (`docs/input_domain_check.md`, `docs/input_domain_reference.json`), surface in
  `components/results/InputSimilarityPanel.tsx`
* **Acceptance:** a flag is a warning, never a block and never an auto-correction.
  Phrased as a question to the reader, not as a finding.
* **Relation to the banned item:** automatic modality *classification* stays
  banned (§6.5). A plausibility *warning* is its safe half and can ship now.

---

### Tier 1 — The reading view

Order within this tier matters more than anywhere else in the document.

---

#### 3. Per-sequence window/level state, presets and intensity readout
**Size:** S · **Blocks:** 4, 10 · **Disclaimer:** ✅ §7.3

Today `brightness` and `contrast` are **single global scalars** on `ViewerState`
(`types/viewer.ts:206-208`). Move them to **per-sequence** state, add
percentile-pair presets per sequence, and add a cursor readout of the stored
voxel value.

**Build this before item 4.** If the 2×2 grid lands first, four panes get
retrofitted with per-pane window state afterwards — the same work, done twice,
with a migration of the key-image `brightness`/`contrast` columns in the middle.

It also blocks item 10: a reader cannot responsibly contour what they cannot
window.

* **Where:** `types/viewer.ts`, `hooks/useViewerController.ts`,
  `components/viewer/ImageControls.tsx`, `lib/sliceExtraction.ts`,
  `services/key_image_store.py` (per-sequence window on restore)
* **Acceptance:** presets are named by **sequence and percentile pair** (e.g.
  *"FLAIR, 2–98%"*), never by CT tissue names. The readout is labelled
  *arbitrary units*. The source NIfTI is never modified — the existing
  display-only guarantee holds.

---

#### 4. 2×2 linked multi-sequence grid
**Size:** M · **Blocks:** 7, 10 · **Disclaimer:** —

The single largest gap between this viewer and a reading view. A reader cannot
separate true enhancement from intrinsic T1 hyperintensity (subacute blood,
proteinaceous fluid, melanin) without T1 and T1ce **simultaneously**, nor
non-enhancing tumour from vasogenic oedema without T2 and FLAIR alongside.
Thumbnails are previews, not panes.

Four panes, one plane, linked slice index and linked crosshair, per-pane window
from item 3, overlay toggleable per pane. Keep the existing 3-plane single-
sequence layout as a switchable mode — both are real reading patterns.

* **Where:** `pages/ViewerPage.tsx`, `components/viewer/PlaneView.tsx` (already
  parameterised per plane; parameterise per sequence too), `types/viewer.ts`
* **Already present:** all four volumes are parsed and cached — see §3.1
* **Acceptance:** panes stay linked through zoom, pan and slice change. A
  sequence that failed to load renders an explicit empty pane, never a blank one.
  No measurement is implied across panes.

---

#### 5. Slice capture substrate
**Size:** M · **Blocks:** 6, 7 · **Disclaimer:** ✅ §7.4

The primitive that two deliverables need and neither can fake: capture the
rendered canvas to a PNG and store it **beside** the key-image view reference,
never replacing it.

The view reference stays the source of truth; the PNG is a **rendering of a
stated view at a stated window**, carrying its sequence, plane, slice index,
window settings, overlay state, and the result and model identifiers that were
on screen. This keeps `db/models.py:203`'s reasoning intact — the picture can
always be traced back to the volume and the window that produced it.

* **Where:** new `frontend/src/lib/sliceCapture.ts` (canvas `toBlob`), new
  attachment store beside `services/key_image_store.py`, new route on
  `api/v1/results.py`
* **Acceptance:** a stored PNG without its full view reference is rejected. A
  capture records the provenance verdict that was displayed, so an image cannot
  be separated from whether its segmentation was verified.

---

### Tier 2 — Deliverables a clinician takes out of the application

---

#### 6. Server-assembled PDF report — completes P0-6
**Size:** M · **Blocks:** 7, 22 · **Disclaimer:** ✅ §7.5

`window.print()` (`ReportPage.tsx:83`) is the current path and it is fragile:
the output depends on the reader's browser, printer margins and headers.

Assemble server-side from the **nine sections `ReportPage` already renders** plus
client-captured PNGs from item 5. Composing a document from supplied images and
owned data needs **no cairo and no pango** — it resolves the dependency objection
in `ARCHITECTURE.md:583` rather than accepting it. See §3.3 for why the images
must come from the client.

* **Where:** `services/export_service.py`, `api/v1/results.py`,
  `pages/ReportPage.tsx` (capture + request), `requirements.txt`
* **Acceptance:** the PDF contains no number the result does not contain — it
  serialises, it does not recompute (constraint 4). Every page carries the
  non-clinical-use disclaimer and the provenance verdict in the footer. A
  `synthetic` or `invalid` provenance verdict is stamped on **every page**, not
  just the first.
* **Also log:** `export.report_pdf` added to `ACTIONS` in `services/activity.py:41`.

---

#### 7. Tumor board packet
**Size:** M · **Blocks:** nothing · **Disclaimer:** ✅ §7.6

One artifact for the weekly MDT meeting: de-identified key slices, the
longitudinal volume table, RANO status and its entered criteria, the treatment
chronology, the pathology and molecular record, and the extent-of-resection
figures. Low effort once items 5 and 6 exist; high visibility; **no new medical
claim** — every component already exists on screen.

**Keep it a table, not a chart.** `TimelinePanel.tsx:4` states the existing
decision: *"Deliberately a table and not a line chart. A series here is two or
three points."* That reasoning does not change because the destination is a
projector. Add a sparkline only when a subject actually has enough timepoints to
support one, and never a trend line through two points.

* **Where:** new `services/tumor_board_service.py`, new route, new frontend page
  reusing the longitudinal components
* **Acceptance:** de-identification is **on by default and cannot be silently
  switched off** — the packet states which de-identification profile produced it.
  Entered criteria are shown as entered, attributed to the person who entered
  them. Nothing in the packet is attributed to a model that did not produce it.

---

#### 8. Structured findings block
**Size:** S · **Blocks:** nothing · **Disclaimer:** ✅ §7.7

A copy-pasteable block of the automated numbers — WT/TC/ET volumes, maximal
diameters, bidimensional product, ET presence, necrotic fraction, edema-to-core
ratio, centroid — formatted for pasting into a dictation system.

**Scope limit, which is the whole point of the item:** numbers and their units
only. **No impression, no assessment, no comparison sentence.** Generating prose
that reads like a radiologist's impression is the failure mode this item is
deliberately shaped to avoid.

* **Where:** `components/results/TumorBurdenPanel.tsx`, `lib/structuredFindings.ts`
* **Acceptance:** no sentence in the block contains an interpretive verb. The
  block opens with its provenance line.

**Shipped.** The block formats measurements already stored on the model's
composites and derived measures. It does not recompute them, and it does not
read a corrected mask. Volumes are `volume_cm3`. Maximal diameter is
`extent.max_3d_mm`. The bidimensional product is the stored
`extent.bidimensional_product_mm2`. In-plane major and minor axes stay in the
tumour-burden table; they are the axes of that stored product and are not
restated. ET presence, necrotic fraction and the edema-to-core ratio come from
`derived`. The centroid is the whole-tumour `centroid_scanner_mm`: the mask
centre of mass through the NIfTI affine, in millimetres in that affine's
scanner space. `centroid_voxel_mm_offset` is voxel index times spacing with no
affine applied, so it is not quoted. A null or non-finite value is
`unavailable`. A stored zero stays zero. A missing model version or checkpoint
id is `not recorded`. The §7.7 sentence is the first line of the visible block
and of the copied text.

---

### Tier 3 — The reader owns the contour

---

#### 9. Client-side NIfTI writer
**Size:** S–M · **Blocks:** 10 · **Disclaimer:** —

The real new primitive behind in-viewer editing. The app reads NIfTI
(`nifti-reader-js`, `lib/nifti.ts`) and writes none. Item 10 cannot start without
this, and it is worth landing and testing **alone**, because
`correction_service.py` rejects any byte-level mismatch in shape, affine or
spacing — it resamples nothing, by design.

* **Where:** new `frontend/src/lib/niftiWriter.ts`, with `pako` for gzip (already
  a dependency)
* **Acceptance:** round-trip a parsed volume unchanged, then round-trip it
  through `PUT /results/{id}/correction` and have the server's geometry
  validation accept it. Label values are BraTS-convention on the wire
  (`lib/labelConvention.ts`, `tests/test_label_conventions.py`).

**Shipped.** `frontend/src/lib/niftiWriter.ts` writes the volume
`parseNiftiBuffer` already parsed. The header bytes are copied: NIfTI-1 and
NIfTI-2, `pixdim`, qform, sform, quaternion, offsets, srows, units, datatype,
bitpix and `scl_slope` / `scl_inter`. The affine is not rebuilt from spacing.
Unchanged voxels are the original payload bytes. Little-endian only. Datatypes
the reader can return exactly are uint8, int16, uint16, int32 and float32;
float64 and an int32 value float32 cannot hold round-trip only while the
voxels are untouched, and an edit of those is refused. `.nii.gz` uses the
existing `pako` dependency. A correction write accepts only `{0, 1, 2, 4}` —
the wire labels in `BRATS_LABELS`, not a second mapping, and not label 3.
`PUT /api/v1/results/{id}/correction` accepts a file this writer produced.
The model's mask, grade and tumour type stay unchanged. Item 10 uses this
writer for the working correction.

---

#### 10. In-viewer brush and eraser
**Size:** L · **Blocks:** nothing · **Disclaimer:** ✅ §7.8

A radiologist will not sign off on a contour they cannot edit — already the
stated reasoning in `correction_service.py`. The upload path satisfies the letter
of that; nobody edits a mask in external software between cases.

2D brush and eraser on the slice canvas, per-label, adjustable radius, undo/redo,
slice-to-slice copy. On save, compose the full volume and send it through the
**existing** correction endpoint, which already does everything that matters.

* **Where:** `components/viewer/` (new overlay tool), `pages/ViewerPage.tsx`,
  `lib/niftiWriter.ts` from item 9. **Backend: no change.**
* **Acceptance:** inherits all four correction rules unchanged — model output
  preserved beside the edit, geometry identical, base mask SHA recorded, **grade
  and tumour type not recomputed**. Measurements recompute and display beside the
  originals. Interpolation between edited slices, if offered at all, is **off by
  default** and labelled as interpolated — it is a guess about slices the reader
  did not look at.

**Shipped.** Editing is on the existing slice canvas: `ContourEditor`,
`PlaneView`, `useContourEditing` and `frontend/src/lib/maskEdit.ts`. The model
mask is the array the session is given and is never written. Paint, erase,
undo, redo and save use a separate working copy. The brush is a closed disk on
the active display slice: pixel `(c, r)` is the rectangle `[c, c+1] × [r, r+1]`,
scaled by that plane's spacing, and it is inside when the distance from the
centre to the rectangle is at most the radius. The radius is millimetres when
both in-plane spacings are positive and finite, and voxels otherwise, which the
control states. The eraser sets only the selected label to background. The
selectable labels are the existing ones: 1 necrotic core, 2 edema, 4 enhancing
tumour. Label 3 is refused and is not remapped. One pointer gesture is one undo
entry, stored as changed indices and their previous and new values, capped at
50; older gestures stay in the mask and the editor says they can no longer be
undone. A gesture that changes nothing is not recorded and does not mark the
copy dirty. Slice-to-slice copy duplicates the current slice's labels onto the
previous or next slice of the same plane. It is not interpolation, and
interpolation is not offered. Save calls
`writeNifti(volume, { role: "correction", gzip: true })` and the existing
`PUT /api/v1/results/{id}/correction`. The persisted copy is replaced only
after that response. A failed save leaves the working copy dirty. The 3D view
keeps showing the model mask and cannot be opened while editing. A plane whose
spacing unit differs from the active plane is not painted. §7.8 is shown on
the editor. The correction endpoint accepted a brush stroke produced this way;
the model mask, its SHA-256, the WHO grade and the tumour type were unchanged,
and the job was not run again.

---

### Tier 4 — Oncology criteria depth

Independent of Tiers 1–3; may run in parallel by a second pair of hands.

---

#### 11. Non-enhancing / T2-FLAIR measurable disease
**Size:** S · **Blocks:** 12, 13 · **Disclaimer:** —

RANO 2.0 and RANO-LGG both assess **non-enhancing** disease, and the current
measurement set is organised around enhancement. The oedema label already exists;
what is missing is the non-enhancing composite and its diameters as a
first-class, separately reported measurement.

* **Where:** `services/measurement_service.py`, `schemas/results.py`
  (`MeasurementsInfo.non_enhancing`; reader measurements stay in
  `schemas/measurements.py`), `components/results/TumorBurdenPanel.tsx`
* **Acceptance:** reported alongside WT/TC/ET, never folded into them. The label
  states that T2/FLAIR signal is not specific to tumour — it includes treatment
  effect and gliosis.

**Shipped.** `measurements.non_enhancing` (`NE`) is the union of the stored
labels 1 (NCR) and 2 (edema). Label 4 is excluded. WT = {1,2,4}, TC = {1,4}
and ET = {4} are unchanged, and `NE` is not a member of `COMPOSITE_REGIONS`.
Volume, maximal 3D diameter and the bidimensional product use the same mask
geometry as those regions. An empty mask is present=false with volume 0 and
extent null; a result stored before this field existed leaves `non_enhancing`
null, which is not shown as 0. The label states: "T2/FLAIR signal is not
specific to tumour. It may include treatment effect and gliosis." Label 1
still conflates necrosis with the former non-enhancing tumour label; this
measurement does not split them and does not call the signal tumour. A reader
correction is measured by the same service and stored beside the model
measurements. RANO 2.0 does not call a category from `NE`. RANO-LGG does not
either: its target-lesion product is entered by the reader.

---

#### 12. RANO 2.0 as a second criteria set
**Size:** M · **Blocks:** nothing · **Disclaimer:** ✅ §7.9

Current trials and practice are moving to RANO 2.0 (2023): a revised baseline for
newly diagnosed glioblastoma, explicit handling of non-enhancing tumour, and
updated post-radiotherapy timing. The module already names it as unimplemented
and already version-tags its output (§3.5).

* **Where:** `services/rano.py` (second rule set beside RANO 2010),
  `schemas/subjects.py`, `components/longitudinal/RanoPanel.tsx`
* **Acceptance:** stored assessments keep the `criteria_version` they were
  computed under and are **never retro-recategorised**. Both versions can be
  displayed for one timepoint, and when they disagree the panel shows **both**
  rather than choosing. The two-comparison-point discipline that `rano.py` exists
  to enforce — progression from nadir, partial response from baseline — carries
  over. Still a calculator over entered criteria, never a prediction.
* **iRANO** (immunotherapy) is **deferred** — see §5.

**Shipped.** RANO 2.0 is a second calculator beside RANO 2010. The version
strings are `RANO 2010 (high-grade glioma)` and `RANO 2.0 (2023)`. A historical
`rano_assessments` row with a null `criteria_version` stays RANO 2010, because
that table was written only by the RANO 2010 path; the null is not backfilled
and the row is not recalculated under RANO 2.0. RANO 2.0 inputs live in
`rano_2_assessments`. Both rows can exist for one study. Categories are still
computed on read, each from its own inputs.

The RANO 2.0 path follows Wen et al., *J Clin Oncol* 2023;41(33):5187-5199, for
the rules this data model can represent. Partial response is a ≥50% decrease
from baseline. Progression is a ≥25% increase from the nadir. For a reader
setting of newly diagnosed glioma treated with radiotherapy, the baseline is
the first MRI on or after the recorded radiotherapy end, not a pre-radiotherapy
scan; a missing radiotherapy date does not become "no radiotherapy" and does
not make the earliest scan the baseline. Inside 12 weeks (84 days) of a
recorded radiotherapy end, imaging progression stays provisional until a later
scan shows an additional ≥25% increase against that scan. Non-enhancing
progression is not applied for contrast-enhancing disease unless the reader
selects antiangiogenic assessment. The stored `NE` measurement is not used.
The reader selects the criteria version and the clinical setting. The model's
WHO grade does not.

This is a subset. Volumetric 65%/40% thresholds, minor response, RANO-LGG,
iRANO, KPS/ECOG/NANO thresholds, a physiologic steroid replacement dose, the
radiation field, histopathology, and leptomeningeal disease are not represented.
The panel shows both results when both exist, including when they disagree, and
shows the §7.9 wording.

---

#### 13. RANO-LGG for low-grade glioma
**Size:** M · **Blocks:** nothing · **Disclaimer:** ✅ §7.9

The grade model's own task is **4 vs 2–3**, so low-grade cases are squarely in
scope — yet the only response calculator is for high-grade glioma. For these
patients response is assessed on **T2/FLAIR** disease, which item 11 provides.
Without this, half the model's declared cohort has no response pathway at all.

* **Where:** `services/rano.py`, same panel
* **Acceptance:** the criteria set is selected by the reader, never inferred from
  the model's grade output — the model's group is not a diagnosis and must not
  silently pick a response standard.

**Shipped.** RANO-LGG is a third calculator, version `RANO-LGG (2011)`, stored
in `rano_lgg_assessments`. It does not write `rano_assessments` or
`rano_2_assessments`, and a row stored under another version string is not
recategorised. The reader selects the version. A WHO grade group of `2-3` or
`4`, a numeric grade, and a recorded pathology grade do not.

The rules are the 2011 low-grade criteria (van den Bent et al., *Lancet Oncol*
2011;12(6):583-593), taken from the reproduction published with permission from
that paper and from the comparison point in Kim et al., *Semin Radiat Oncol*
2015, Table 1. Partial response is a ≥50% decrease from baseline, sustained
≥4 weeks. Minor response is a decrease of ≥25% and <50% from baseline, with no
duration. Progression is a ≥25% increase from the smallest prior reader-entered
product, on a stable or increasing corticosteroid dose, or a new lesion, new or
increased enhancement, clinical deterioration, or unequivocal progression of
non-measurable disease. Complete response requires a recorded corticosteroid
dose of zero. The T2/FLAIR product is entered by the reader. The stored `NE`
measurement is not used. This is a subset: physiologic steroid replacement, an
automatic radiotherapy window, and volumetric thresholds are not implemented.
The panel shows every entered criteria set for a timepoint, including when they
disagree, and shows the §7.9 wording.

---

#### 14. Demographic and clinical context record
**Size:** S · **Blocks:** nothing · **Disclaimer:** ✅ §7.10

Age, sex, KPS, presenting symptoms, baseline steroid dose — **recorded and
displayed, never fed to any model.** This is the integrable half of a banned item
(§6.3): age is among the strongest epidemiological predictors of glioblastoma,
and an oncologist reading the report needs it on the page. Feeding it to the
image-only grade ensemble is a retraining project; **writing it down is not**.

* **Where:** follows the `PathologyRecord` pattern exactly
  (`db/models.py:295`, `services/pathology.py`) — entered by the user, never
  predicted, displayed beside the model output
* **Acceptance:** the record states explicitly that the grade and type models
  take no covariates and did not see these values. No reconciliation, no
  "adjusted" anything.

**Shipped.** One `ClinicalContextRecord` per subject, following `PathologyRecord`:
entered by the user, never predicted. The fields are age in whole years (0–130,
or null), sex (`female`, `male`, `other`, `unknown`, or null), KPS on the 0–100
scale in steps of 10 (or null), presenting symptoms (text, at most 500
characters, or null), and baseline steroid dose in mg/day
dexamethasone-equivalent (an entered zero stays zero; null stays null). The
grade ensemble, the tumour-type classifier, and segmentation do not read the
row. Saving it does not start inference and does not change a stored grade or
tumour type. The §7.10 sentence is shown with the record on the subject page
and beside the grade and tumour-type output. The tumor board packet includes
the saved values and the same sentence. The Item 6 PDF report is unchanged: it
has no subject-context section. No adjusted grade is computed. §6.3 is unchanged.

---

#### 15. Reference-sequence viewing — ADC, rCBV, MRS maps
**Size:** M · **Blocks:** nothing · **Disclaimer:** ✅ §7.11

The integrable half of a banned item (§6.4), and the single most clinically
requested thing in the handoff's gap list. Distinguishing **pseudoprogression and
radiation necrosis from true recurrence** is the question that dominates
follow-up, and it is largely answered by looking at diffusion and perfusion.

Accept an **additional, optional reference volume** — a derived parametric map
(ADC, rCBV) — for **viewing in the grid from item 4 only**. It is **not a model
input**, it is not measured, it is not in the four-modality contract, and no
number is derived from it. Full 4D DSC/DCE time series, pharmacokinetic
modelling and MRS spectral display stay **deferred** (§5) — this is the viewing
slice of that scope, and it is the part that needs no new science.

* **Where:** ingest (`api/v1/upload.py`, `lib/uploadValidation.ts`) accepts an
  optional extra slot; `ViewerPage` renders it as a pane; **inference untouched**
* **Acceptance:** the pane is visually distinct from the four contract sequences
  and labelled as a reference sequence. A reference volume of mismatched geometry
  is **refused, not resampled** — the project resamples nothing, anywhere. The
  volume is excluded from the input-similarity check, from measurements and from
  every model path. Prove the exclusion with a test, not a comment.

**Shipped.** One `ReferenceVolumeRecord` per ready study, file at
`cases/{id}/reference/volume.nii[.gz]`, outside `input/`. The reader selects
`adc`, `rcbv`, or `mrs_map`. The type is not inferred. `.nii` and `.nii.gz`
only; DICOM, 2D, and 4D series are rejected. A 3D MRS map is a named volume,
not a spectrum. Header comparison against T1, T1ce, T2, and FLAIR decides
whether the grid may draw it. A mismatch is stored and withheld. Nothing is
resampled or registered. The 2×2 grid stays the four sequences until the reader
puts the map in one pane and can put that pane back. The pane is labelled
`Reference · ADC` (or rCBV, or MRS map). Its window is its own. Measurement,
brush, eraser, and capture do not apply to it. The §7.11 sentence is shown
while that pane is on screen. Segmentation, grade, tumour type, and input
similarity do not receive the file. Upload, replace, and delete do not start a
job and do not change stored predictions or measurements. No ADC or rCBV number
is computed. 4D DSC/DCE, pharmacokinetic modelling, and MRS spectral display
remain deferred. §6.4 is unchanged.

---

### Tier 5 — Multi-user safety. Nothing here is optional before a second reader.

`roadmap.md` §7 is explicit: *"roles and concurrency must land before any
departmental use."*

---

#### 16. Roles, read events, and the upgrade to an audit trail
**Size:** L · **Blocks:** 22, and any real deployment · **Disclaimer:** ✅ §7.12

The activity history is now the audit trail: five roles, read events, and a
SHA-256 hash chain (`docs/activity_history.md`). Ownership is unchanged. The
§7.12 sentence is the disclaimer. The chain is tamper evidence for a research
prototype. It has not been assessed against 21 CFR Part 11 or HIPAA, and it
does not make the prototype ready for departmental or clinical deployment.

* **Where:** `auth/models.py` (`role`), `auth/roles.py`, `auth/authorization.py`,
  `services/activity.py`, `services/audit_chain.py`, `db/session.py`
  `_ADDITIVE_COLUMNS`, the Audit Trail screen
* **Acceptance:** roles layer onto the existing `owner_id` scoping and never
  widen it — a role grants no cross-owner access that did not exist. Read-event
  logging cannot be disabled by a user. The UI name is **Audit Trail**.

---

#### 17. De-identification on ingest
**Size:** M · **Blocks:** 20 · **Disclaimer:** ✅ §7.13

**Shipped.** Profile `ingest-nifti-v1` version `1` runs inside study-volume
upload (`CaseService.add_file`), which is the path used by the case-file route,
the token upload route, and predict/evaluate. It clears NIfTI-1 and NIfTI-2
text fields, well-formed extension payloads, unstructured pre-voxel bytes, and
the gzip filename. Voxel values, dimensions, spacing, affine, orientation, and
datatype stay byte-identical. A file whose extra metadata cannot be checked is
rejected with `METADATA_REQUIRES_REVIEW` and is not stored. The applied profile
is stored on the case and shown on the tumor board preview and PDF, beside
packet profile `packet-v1`, which remains a separate presentation step. A case
with a null ingest record, including every case stored before this profile, is
reported as having no ingest profile recorded. No profile, version, timestamp,
or §7.13 sentence is invented for it. Reference volumes and correction masks
are not rewritten. DICOM ingest, private tags, DICOMweb, and clinical
preprocessing are item 20 and are not implemented here. See
`docs/deidentification_ingest.md`.

* **Where:** `services/ingest_deidentify.py`, `services/case_service.py`,
  `api/v1/deidentification.py`, the tumor board packet
* **Acceptance:** the profile applied is **recorded on the case** and shown in the
  packet from item 7. A NIfTI's own limited header fields are handled in the same
  pass, so the policy is one policy and not two. De-identification is **never
  described as anonymisation** — these are different standards and conflating
  them is a compliance claim the project cannot make.

---

#### 18. Scheduled retention sweep — completes P0-8
**Size:** S · **Blocks:** nothing · **Disclaimer:** —

**Shipped.** Cleanup stays off until an operator sets both
`RETENTION_SWEEP_ENABLED` and `RETENTION_WINDOW_DAYS`. There is no default
window. The clock is `cases.created_at` (when the row was stored), not
`updated_at`, `study_date`, or last access. One in-process asyncio task, started
from the application lifespan and kept separate from the inference worker, waits the configured interval and then runs one bounded batch through
`CaseService.delete_case`. That is the same delete as the public route, including
the 409 refusal while a job is `QUEUED` or `RUNNING`. Job submission and that
check share one critical section through the row commit, so a job cannot attach
after the check and before the rows are gone. On PostgreSQL that section is a
transaction advisory lock, so two API replicas exclude each other. On a single
process it is also the original thread lock. The lock is not held while files
are removed. Rows are committed first. An `OSError` does not restore them; the
log line remains `case_files_orphaned`. Every sweep action is an activity event
with actor `retention_sweep`, which is not a user role. The sweep does not
rewrite ingest de-identification records. It is not a regulatory retention
program, and an ephemeral disk can still lose files the sweep never saw. See
`docs/retention_sweep.md`.

* **Where:** `app/main.py` lifespan, `services/retention.py`,
  `services/case_service.py`, `services/case_guard.py`, `api/v1/predict.py`,
  `storage/filesystem.py`
* **Acceptance:** the sweep reuses the **existing** delete path and its 409
  guard — it must not delete files from under the single worker. Every sweep
  action is an activity event. The policy window is configuration, not a
  constant. Rows first, then files, and a filesystem error does not undo the
  rows — the existing `case_files_orphaned` reasoning carries over verbatim.

---

### Tier 6 — Infrastructure and hospital interoperability

Each is a project with its own plan. They are listed in the only order that works.

---

#### 19. PostgreSQL and an external task queue
**Size:** L · **Blocks:** 20, 21, 22 · **Disclaimer:** —

**Shipped.** PostgreSQL is the supported application database. Job status stays
in PostgreSQL. Redis Streams deliver a job id only, at least once, not exactly
once. The job row and an outbox row commit together; a publisher retries until
the broker accepts the id. A crash does not leave a committed job queued or
running forever: startup and a 15-second pass requeue an expired `RUNNING` job
once when no result row exists, mark it completed when a result row does, and
fail it with `JOB_INTERRUPTED` when the output directory cannot be removed or
the job was already interrupted once. A live lease is left alone. One GPU lease
row, held for the life of the worker process, is the concurrency limit. It is
1, because parallel inference can exhaust a single accelerator, and this item
did not measure a higher budget. `APP_ROLE=api` does not load checkpoints.
`python -m app.worker` does, and only after it holds the lease. SQLite remains
the default URL so the existing test suite and the Hugging Face entry still
boot; that single-process mode uses an in-memory broker and is not the
deployment. Copying an existing SQLite file is an explicit command and does not
run at startup. Historical audit hashes are copied, not recomputed. See
`docs/infrastructure_postgres_queue.md`.

* **Where:** `app/db/migrate.py`, `app/db/sqlite_to_postgres.py`,
  `services/broker.py`, `services/outbox.py`, `services/job_queue.py`,
  `services/job_recovery.py`, `services/leases.py`, `app/worker.py`
* **Acceptance:** job recovery on restart — the documented gap where a crashed
  process leaves rows `QUEUED`/`RUNNING` forever — is **in scope for this item**,
  not deferred again. Queue concurrency stays bounded by available accelerator
  memory; parallel inference OOMs a single GPU, which is why the single worker
  exists in the first place.

---

#### 20. DICOM / DICOMweb ingest and clinical preprocessing
**Size:** XL · **Blocks:** 21 · **Disclaimer:** ✅ §7.14

The largest practical blocker to clinical use, and the one no UI work can
substitute for. Radiologists do not export, skull-strip, co-register and convert
four `.nii.gz` files by hand.

Two halves, and **the second is the hard one**: transport (C-FIND / C-MOVE /
WADO-RS, or Orthanc / dcm4chee in front) and **preprocessing to the contract the
models were trained on** — 1 mm isotropic, skull-stripped, co-registered to
SRI24, LPS. Clinical acquisitions are 5 mm anisotropic FLAIR with skull on.
Feeding them in unprocessed produces a confident, invalid segmentation.

* **Acceptance:** preprocessing is **auditable per case** — every step, its
  parameters and its software version, recorded on the case like checkpoint
  provenance is today. Any study the pipeline cannot bring to contract is
  **refused with the reason**, not processed anyway. The input-similarity check
  (`docs/input_domain_check.md`) runs **after** preprocessing and is load-bearing
  here, because this is precisely the path that introduces out-of-distribution
  input. This item also unlocks modality identification from `SeriesDescription`
  / `EchoTime` / `RepetitionTime` — header reading, not guessing, which is the
  only form of it this project should ever ship (§6.5).

**Status: engineering complete; external validation pending.** Upload of classic
MR, optional QIDO-RS/WADO-RS, `ingest-dicom-v1`, metadata modality assignment,
LPS reorientation and 1 mm resampling were the `clinical-dicom-v1` scope.
`clinical-dicom-v2` adds SRI24 registration (Greedy, rigid) and skull stripping
(HD-BET) in isolated subprocesses, with per-case QA whose bounds remain
**PROPOSED engineering defaults, not approved validation criteria**. The input
similarity check runs after the contract passes.

**2026-11-21 (item 20H):** the provenance now records, per assigned series, the
source grid, its `FrameOfReferenceUID`, its SOP Instance UIDs in slice order and
the SOP class — `export_geometry`, at `schema_version` 2. The `FrameOfReferenceUID`
was previously read for one compatibility check and discarded, and the SRI24
matrices were validated and then dropped with the work directory. Item 21 cannot
produce a conformant object without them. See
`docs/dicom_preprocessing_contract.md` and `docs/items_21_22_build_decisions.md`.

---

#### 21. DICOM-SEG and RTSTRUCT export
**Size:** L · **Blocks:** nothing · **Disclaimer:** ✅ §7.15

Radiation oncology (Eclipse, RayStation) and neuronavigation (Brainlab,
StealthStation) **cannot import NIfTI**. Without this, the segmentation cannot
reach the systems that would act on it.

**This strictly cannot precede item 20, and not for convenience.** A conformant
DICOM-SEG or RTSTRUCT references the source series' SOP Instance UIDs and frame
of reference. Those UIDs exist only if the case arrived as DICOM. From a NIfTI
alone you cannot produce a conformant object — only a plausible-looking one that
a TPS will reject or, worse, silently misregister.

* **Acceptance:** exported structures carry the research-use designation in the
  structure set label itself, so the disclaimer survives import into a TPS where
  this application's UI is nowhere in sight. A corrected mask (item 10) exports
  as a **distinct, separately named** structure set from the model's own.

**Status: done (2026-11-21).** Both object types are written with `pydicom`
alone. The segmentation is mapped out of SRI24 atlas space onto the source
series' own grid by inverting the recorded rigid transform, so every frame and
every contour references the SOP Instance UID of the slice it came from, and the
object carries the source `FrameOfReferenceUID` and study. A case that did not
arrive as DICOM, or whose record lacks the geometry or the transform, is
**refused with a reason code** — never exported as a plausible-looking object.
Structures are the composite regions WT, TC and ET, nested as they are in the
viewer. Contours trace exact voxel boundaries rather than a smoothed outline,
because a smoothed contour is not the mask the reader approved. The designation
is layered across `StructureSetLabel` (SH, 16 characters), `StructureSetName`
and `StructureSetDescription`, and every `ROIName` and `SegmentLabel` is
prefixed. Where: `app/dicom/native_space.py`, `app/dicom/contours.py`,
`app/dicom/export_objects.py`, `app/dicom/export_eligibility.py`,
`app/services/structure_export.py`, `app/api/v1/structure_export.py`.

---

#### 22. HL7 ORU / FHIR DiagnosticReport
**Size:** L · **Blocks:** nothing · **Disclaimer:** ✅ §7.16

Push the report into Epic / Cerner and pull molecular pathology from the lab
system instead of typing it. Requires item 6 (the document), item 16 (roles and
an audit trail, because writing to an EHR is an attributable act) and item 19
(an EHR integration cannot hang off one in-process worker).

* **Acceptance:** the research-use designation is carried in the resource itself,
  not in an accompanying note. Inbound molecular data is reconciled against the
  existing pathology record, never silently overwriting a human entry.

**Status: done, with one part deliberately not built (2026-11-21).** A FHIR R4
`DiagnosticReport` bundle and an HL7 v2.5.1 `ORU^R01` message are built from the
result, both `preliminary` and never `final`, with the §7.16 designation inside
the resource — in `conclusion`, a `meta.security` research label and a tag for
FHIR; in an `NTE` attached to **each** `OBX` for HL7, because interface engines
map OBX rows and drop trailing notes. No `Patient` resource and no `PID-5` are
written: the application stores no name or birth date, and a fabricated one is
worse than an absent one. Inbound molecular data returns a **proposal**: fields
whose stored value was absent are fillable, disagreements are conflicts that only
a person resolves, and unrecognised values are reported rather than guessed.

**Transmission is not implemented, on purpose.** The route and its configuration
gate exist and are tested, and they refuse: disabled by default, refused without
a configured endpoint, and refused even when one is configured, because this
repository has no record system to test a write against. An untested write into a
patient's chart is the one thing this item must not ship. Payloads download for
an interface engine that has been validated against the receiving system. Where:
`app/interop/`, `app/services/interop_service.py`, `app/api/v1/interop.py`.

---

## 5. Deferred — with the reason and the condition that unblocks it

Deferred is not rejected. Each has a stated unblock.

| Feature | Why deferred | What unblocks it |
|---|---|---|
| **Full perfusion (DSC/DCE), MRS, 4D DWI analysis** | Different physics, different dimensionality: 4D hemodynamic time series, pharmacokinetic modelling, chemical-shift spectra. New ingest, new viewers, new networks. Item 15 ships the *viewing* slice that needs no new science | A scoped sub-project with its own validation plan, after item 20 |
| **iRANO (immunotherapy response)** | Depends on RANO 2.0 landing first (item 12) and adds a distinct confirmation-scan rule for immunotherapy pseudoprogression | Item 12 in production, plus a clinical reviewer to validate the rule encoding |
| **Hanging protocols, multi-monitor layouts** | A browser tab cannot own a reading room's display topology. Partially approximated by item 4 | A desktop deployment target, or a deliberate decision to live inside one window |
| **DICOM Part 14 GSDF / calibrated grayscale** | **Not achievable in a browser at all.** Requires a calibrated diagnostic display and a calibrated display path. Must be *disclaimed* rather than deferred-with-a-plan — see §7.17 | Nothing in this repository. It is a hardware and platform property |
| **Automatic modality classification** | A wrong auto-assignment fails silently and convincingly. Item 2 ships the warning half | Item 20 — then it is DICOM header reading, not inference (§6.5) |
| **Calibrated uncertainty / voxel-wise uncertainty map** | Needs a calibration study the project has not run; `roadmap.md` §7 already defers it on exactly this ground | A multi-centre calibration study. Until then, item 1 |
| **Age/sex as grade-model covariates** | Architecture change, pre-registration, retrain, and a demographic bias re-evaluation. Item 14 ships the recording half | A pre-registered retraining study, not a UI change (§6.3) |
| **Survival / prognosis prediction** | Not deferred. **Do not build** — §6.1 | — |
| **Per-case "confidence %"** | Not deferred. **Do not build** — §6.2 | — |

---

## 6. Do not build — reaffirmed, with the buildable substitute

`roadmap.md` §8 holds. These are not UI limitations; they are the boundary
between a research prototype and an unapproved medical claim. **A disclaimer does
not cure an unvalidated number** — it only documents that you knew.

For four of the five, there is an honest adjacent feature that *is* in the build
order above. That substitute is the deliverable. The banned form is not.

### 6.1 Survival or prognosis prediction — **do not build, no substitute in scope**
*"Median survival: 14.2 months"* is a direct clinical claim with nothing behind
it. Image-only survival regression performs close to age-alone baselines in the
BraTS benchmarks. An inaccurate estimate can shift a patient between aggressive
therapy and palliative care. **No disclaimer makes this shippable.** If
population-level reference figures are ever wanted, they belong as **cited
literature by grade and molecular status, attributed to the publication**, never
as a per-patient output of this system — and even that is a documentation
decision, not a feature.

### 6.2 Per-case "confidence %" — **do not build → build item 1 instead**
Softmax is uncalibrated and overconfident; a model is routinely 98% "confident"
and wrong. The honest inverse is **item 1**: report the *evidential support* for
the probability — which calibration bin, how many evaluation patients in it. A
single badge would need conformal prediction or temperature scaling validated
across multi-centre external data, i.e. a study, not a component.

### 6.3 Age/sex covariates in the grade model — **do not build → build item 14 instead**
Two form fields do not make an image-only PyTorch model use them. Real integration
means fusing tabular features with 3D convolutional embeddings, pre-registering,
retraining and re-evaluating for demographic bias. **Item 14** records and
displays the same data without pretending the model saw it.

### 6.4 Perfusion / MRS / ADC-DWI features — **do not build as model features → build item 15 instead**
Outside the four-modality input contract. **Item 15** lets a reader *look* at a
derived map in the grid while the model contract stays exactly where it is, and
nothing numeric is derived from it.

### 6.5 Automatic modality classification — **do not build → build item 2 instead; revisit at item 20**
Slot-based identity is honest. A silent T1ce/T2 swap produces a convincing,
invalid mask. **Item 2** warns without reassigning. After **item 20**, identity
comes from DICOM headers — which is reading metadata, not classifying images, and
is the only form of this that should ever ship.

---

## 7. Disclaimer and note library

Exact copy to ship **with the feature, in the same view** — not in a footer and
not in a tooltip. Voice matches `CORRECTION_NOTE` (`correction_service.py:43`)
and `ViewerDisclaimer.tsx`: declarative, states what is claimed and what is not,
no hedging. Render these from a shared constant so the server and client cannot
drift, exactly as `CORRECTION_NOTE` already does.

**§7.1 — Grade calibration support (item 1)**
> The probability above is the ensemble's output. The bar beside it is how much
> evaluation data supports a probability in that band. Where the count is zero,
> this model's accuracy at this probability has not been measured — the number is
> not wrong, it is unverified. A probability near the decision threshold with no
> evaluation support behind it should not be read as a borderline case; it should
> be read as a case this model was not evaluated on.

**§7.2 — Modality slot plausibility (item 2)**
> The intensity relationships in these four volumes do not match what this slot
> assignment usually looks like. Nothing has been changed and nothing has been
> reassigned — the slots are as you declared them. Please confirm each file is in
> the correct slot before relying on this segmentation. A swapped sequence
> produces a confident and completely invalid result.

**§7.3 — Window/level and intensity readout (item 3)**
> Window presets here are percentile ranges of this volume, named by sequence.
> They are not calibrated tissue windows: MRI carries no absolute intensity
> units, and these volumes are normalised per case, so values are not comparable
> between studies or between patients. The readout is the stored voxel value in
> arbitrary units. Window and level are display-only; the source image is never
> modified.

**§7.4 — Captured slice images (item 5)**
> This image is a rendering of a stated view — sequence, plane, slice and window
> are recorded with it. It is a picture of the data at one display setting, not
> the data. Measure on the volume in the viewer, never on this image.

**§7.5 — PDF report (item 6) — on every page footer**
> Research prototype. Not a medical device, not clinically validated, and not for
> diagnosis, treatment, or other clinical decisions. Segmentation and
> measurements are automated and mask-derived; they are not a radiologist's
> measurements. Model output: {provenance verdict} · {model version} ·
> {checkpoint id}. Generated {timestamp} from result {result id}.

**§7.6 — Tumor board packet (item 7) — cover page**
> Prepared for discussion from a research prototype. Not a medical device and not
> clinically validated. De-identification profile: {profile}. This packet
> combines automated, mask-derived measurements with criteria entered by
> {entered-by} on {date}. Response category is calculated from those entered
> criteria under {criteria version} — it is not a model prediction. No item in
> this packet is a diagnosis.

**§7.7 — Structured findings block (item 8)**
> Automated, mask-derived measurements from {model version}, checkpoint
> {checkpoint id}. Values only — this block contains no interpretation,
> impression or comparison. Verify against the images before use.

**§7.8 — In-viewer contour editing (item 10)**
> You are editing a copy. The model's own segmentation is preserved unchanged
> beside your edit and both remain available — they are different claims.
> Volumes are recomputed from your edited mask; the WHO grade and the tumour type
> on this result are **not** recomputed, because they were produced from the
> model's mask and running them on an edited mask would be a different inference
> that has not been performed. Slices you did not edit are unchanged. Any
> interpolated slice is marked as interpolated.

**§7.9 — RANO 2.0 and RANO-LGG (items 12, 13)**
> Calculated from criteria you entered, under {criteria version}. This is
> threshold arithmetic over your inputs, not a model prediction and not a
> response assessment. Criteria version is recorded with every assessment;
> assessments stored under an earlier version are never recategorised. Where two
> criteria versions disagree for this timepoint, both are shown — the choice
> between them is clinical and is yours.

**§7.10 — Demographic and clinical context (item 14)**
> Entered by a user and displayed for reference. The grade and tumour-type models
> are image-only: they take no demographic or clinical covariates and did not see
> any of these values. Nothing on this result is adjusted for them.

**§7.11 — Reference sequence viewing (item 15)**
> This is a reference sequence, shown for viewing only. It is not part of the
> four-modality input contract: no model received it, no measurement is derived
> from it, and the input-similarity check does not cover it. Parametric maps such
> as ADC and rCBV depend on acquisition and post-processing parameters that this
> application does not read and cannot verify. Interpret it in your own reading
> environment.

**§7.12 — Audit trail (item 16)**
> Access and modification events are recorded and hash-chained. This record is
> for operational traceability in a research prototype. It has not been assessed
> against 21 CFR Part 11, HIPAA technical safeguards, or any other regulatory
> audit standard.

**§7.13 — De-identification (item 17)**
> De-identification profile {profile} removed the identifiers listed in {link}.
> This is de-identification, not anonymisation: residual identifiability from
> image content — facial structure in particular — and from dates and rare
> findings is not eliminated. Do not treat the output as anonymous data.

**§7.14 — DICOM ingest and preprocessing (item 20)**
> This study was converted and preprocessed to the input contract the models were
> trained on: {steps, parameters, software versions}. Preprocessing changes the
> images the models see. Segmentation accuracy on studies converted this way has
> not been separately validated against the published evaluation, which used
> already-preprocessed research data. Check the input-similarity result for this
> case before relying on anything below.

**§7.15 — DICOM-SEG / RTSTRUCT export (item 21) — in the structure set label itself**
> RESEARCH USE ONLY — NOT FOR TREATMENT PLANNING. Generated by an unvalidated
> research prototype, {model version}, checkpoint {checkpoint id}. Review and
> edit every contour before any clinical use.

**§7.16 — FHIR / HL7 report (item 22)**
> Research prototype output. Not a medical device, not clinically validated, not
> for diagnosis or treatment. Produced by {model version}, checkpoint
> {checkpoint id}, from automated segmentation. Requires review by a qualified
> reader before any clinical use.

**§7.17 — Display calibration (standing, in the viewer)**
> This viewer runs on an uncalibrated display. It does not implement the DICOM
> Part 14 Grayscale Standard Display Function, and the browser's own colour
> management is outside its control. Subtle low-contrast findings may not be
> visible here that are visible on a calibrated diagnostic display. This is a
> limitation of the platform, not a setting.

---

## 8. Progress

Maintain alongside `roadmap.md` §9.

| # | Item | Tier | Size | Disclaimer | State |
|---|---|---|---|---|---|
| 1 | Grade calibration-support readout | 0 | S | §7.1 | **done** |
| 2 | Modality slot plausibility warning | 0 | S | §7.2 | **done** |
| 3 | Per-sequence W/L + presets + readout | 1 | S | §7.3 | **done** |
| 4 | 2×2 linked multi-sequence grid | 1 | M | — | **done** |
| 5 | Slice capture substrate | 1 | M | §7.4 | **done** |
| 6 | Server-assembled PDF (P0-6) | 2 | M | §7.5 | **done** |
| 7 | Tumor board packet | 2 | M | §7.6 | **done** |
| 8 | Structured findings block | 2 | S | §7.7 | **done** |
| 9 | Client-side NIfTI writer | 3 | S–M | — | **done** |
| 10 | In-viewer brush and eraser | 3 | L | §7.8 | **done** |
| 11 | Non-enhancing / T2-FLAIR disease | 4 | S | — | **done** |
| 12 | RANO 2.0 | 4 | M | §7.9 | **done** |
| 13 | RANO-LGG | 4 | M | §7.9 | **done** |
| 14 | Demographic / clinical context record | 4 | S | §7.10 | **done** |
| 15 | Reference-sequence viewing | 4 | M | §7.11 | **done** |
| 16 | Roles + read events → audit trail | 5 | L | §7.12 | **done** |
| 17 | De-identification on ingest | 5 | M | §7.13 | **done** |
| 18 | Retention sweep (P0-8) | 5 | S | — | **done** |
| 19 | PostgreSQL + external queue | 6 | L | — | **done** |
| 20 | DICOM / DICOMweb ingest + preprocessing | 6 | XL | §7.14 | **done (engineering); external validation pending** — `clinical-dicom-v2` registers to SRI24 and skull-strips; provenance now records the per-series export geometry (schema 2) |
| 21 | DICOM-SEG + RTSTRUCT export | 6 | L | §7.15 | **done** — conformant only from a DICOM-ingested study; refuses with a reason otherwise |
| 22 | HL7 ORU / FHIR DiagnosticReport | 6 | L | §7.16 | **done (build + inbound reconciliation); transmission deliberately not implemented** — see `docs/items_21_22_build_decisions.md` |

**Withdrawn from scope** (not deferred — not deliverable as specified):
calibrated absolute-unit intensity readout (§3.2) · DICOM Part 14 GSDF
compliance (§5, disclaimed in §7.17).

**Do not build** (§6): survival/prognosis · per-case confidence % ·
age/sex as grade-model covariates · perfusion/MRS/DWI as model features ·
automatic modality classification.

---

## 9. What this buys a clinician, in order

* **After Tier 1** (items 1–5): a viewer a neuroradiologist can actually read
  from — four sequences at once, windowed per sequence, with the model's
  reliability stated per case rather than per model card.
* **After Tier 2** (6–8): something they can take to a meeting, put in a chart,
  or paste into a dictation system.
* **After Tier 3** (9–10): a contour they can sign off on, because they can fix it.
* **After Tier 4** (11–15): a neuro-oncologist's response assessment for
  **both** halves of the model's declared cohort, under current criteria, with
  the clinical context on the page and the sequences that answer the
  pseudoprogression question in view.
* **After Tier 5** (16–18): a second reader can log in without the first one's
  data governance becoming a problem.
* **After Tier 6** (19–22): the application sits inside a hospital's imaging and
  record systems rather than beside them.

Tier 6 is where "prototype" stops being the right word — and it is also where
regulatory clearance stops being optional. Nothing in Tiers 0–5 changes the
standing constraint in §2.
