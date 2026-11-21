# Items 20H, 21 and 22 — what was built, and why

**Written:** 2026-11-21 · **Against:** `a5f6dc6` · **Scope:** `target.md` §8 items 20 (completion),
21 (DICOM-SEG / RTSTRUCT export) and 22 (HL7 ORU / FHIR DiagnosticReport)

This document exists because the work below required design decisions that `target.md` did not
settle. Every decision is recorded with the alternative that was rejected and the reason. Nothing
here changes a clinical claim: §2's standing constraints and the §7 disclaimer library are unchanged,
and both new surfaces ship the disclaimer `target.md` specifies for them.

---

## 1. Opening audit — what was actually done before this work

`target.md` §8 listed items 1–19 **done**, 20 **partial / blocked**, 21 and 22 **not started**.
Checked against the tree rather than the table:

| Item | Table said | Tree shows |
|---|---|---|
| 1–19 | done | consistent — the services, endpoints and tests exist |
| 20 | "SRI24 registration and skull stripping are not in this repository" | **stale.** `clinical-dicom-v2` exists with `app/dicom/tools/register_runner.py` (Greedy → SRI24) and `app/dicom/tools/skullstrip_runner.py` (HD-BET), plus `test_dicom_item20f_preflight.py` and `test_dicom_item20g_eligibility.py` |
| 21 | not started | **confirmed absent.** No SEG or RTSTRUCT writer anywhere outside `pydicom`'s own test fixtures |
| 22 | not started | **confirmed absent.** No FHIR or HL7 code |

**Decision D0 — the item 20 status line in `target.md` is corrected, not the item reopened.**
Item 20's remaining gap is external validation, which is tracked outside this document and is not an
engineering task. Its §8 row is rewritten to say what is true today.

---

## 2. What item 21 actually needed, which was not available

`target.md` item 21 is explicit that a conformant object "references the source series' SOP Instance
UIDs and frame of reference", and that from a NIfTI alone one can only produce "a plausible-looking
one that a TPS will reject or, worse, silently misregister."

Three things are needed to do it properly. The audit found **two of the three already present** and
one missing:

| Needed | State before this work |
|---|---|
| Per-instance `SOPInstanceUID` and `SeriesInstanceUID`, in slice order | **present** — `provenance_json.instances[]`, and `BuiltVolume.sop_instance_uids` is ordered to match array axis 2 |
| Source series geometry (orientation, spacing, origin, per-slice positions) | **partly present** — computed during ingest, not persisted |
| `FrameOfReferenceUID`, and the atlas→native rigid transform | **missing from the record.** `frame_of_reference_uid` was parsed and used for one compatibility check then dropped; the Greedy matrices were validated as proper rigid transforms and then discarded with the work directory |

The segmentation is produced in **SRI24 1 mm atlas space**, not in the source series' grid. So a
conformant export is impossible without mapping the mask back. That is what the missing pieces were
for.

**Decision D1 — item 20's provenance is extended (item "20H") rather than item 21 reaching around it.**
The alternative was for the export to re-read the original DICOM files and recompute geometry at
export time. Rejected: the originals are not guaranteed to still exist, and recomputing geometry at
export time would mean the exported object's geometry is not the geometry the pipeline actually used.
Persisting what the pipeline did keeps the export auditable against the run that produced the mask,
which is the same principle as item 20's per-case provenance.

**Decision D2 — the transform is persisted, not re-derived.** Greedy writes `fixed_to_moving` 4×4
matrices in RAS, already validated as proper rigid by `preprocess_engine._check_registration`. A
rigid matrix inverts exactly, so mapping atlas→native needs no optimisation and no re-registration at
export time. The matrices, their frame and direction declarations, and the native series affine are
recorded in the provenance so the inverse is reproducible from the record alone.

---

## 3. Item 21 — DICOM-SEG and RTSTRUCT

### D3 — Built on `pydicom` alone; `highdicom` was not added

`highdicom` is the obvious library for writing SEG and it would have been less
code. It is not a dependency of this project, and adding a library that writes
clinical objects means adding something whose conformance this repository cannot
test. Every attribute is written explicitly in `app/dicom/export_objects.py` so
the test suite can assert on it — 24 tests do. Rejected alternative: add
`highdicom` and trust it.

### D4 — A case that did not arrive as DICOM is **refused**, not exported

`target.md` says a non-conformant object is one "a TPS will reject or, worse,
silently misregister". So `app/dicom/export_eligibility.py` is a gate that
returns either everything the writers need or a refusal with a reason code:

| Code | When |
|---|---|
| `not_a_dicom_case` | the case was uploaded as NIfTI; no source UIDs exist |
| `no_source_geometry_recorded` | the ingest predates `schema_version` 2 |
| `no_atlas_transform_recorded` | no run reached the atlas, or the stage did not declare RAS / fixed-to-moving |
| `series_not_found` / `series_not_assigned` | the requested series is not in the record, or was never assigned a modality |
| `no_frame_of_reference_recorded` | the source series carries no frame of reference |
| `no_segmentation_available` / `segmentation_has_no_labelled_voxel` | nothing to contour |
| `recorded_geometry_unusable` | the recorded grid is incomplete or inconsistent |

A refusal is an HTTP 409 with the reason, **and it is recorded in the audit
trail** (`export.structure_refused`). "We would not emit a conformant object" is
part of a case's history. `GET …/export/structure-eligibility` answers the same
question without building anything, so the viewer can grey the buttons out and
say why before a reader tries.

### D5 — The transform is read from where the pipeline already put it

The SRI24 matrices were **already** persisted, in the `sri24_registration`
stage's `parameters.matrices`. The gate reads them there rather than copying them
to a second location, so the export cannot disagree with the run that produced
the mask. It also requires the stage to have **passed** and to declare
`matrix_frame: RAS` and `transform_direction: fixed_to_moving`; a run that
declared anything else is treated as having no usable transform rather than being
reinterpreted. This made D2 smaller than drafted: only `export_geometry` is new.

### D6 — Export the composite regions WT / TC / ET, not the raw labels

The raw BraTS labels are necrotic core, oedema and enhancing tumour. The viewer
measures, the report states and RANO assesses **WT, TC and ET**. Exporting raw
labels would hand a planning system a different decomposition from the one the
rest of the application talks about. Regions nest, so each segment carries a
*set* of label values and selects `isin(labels, values)`:

    WT -> (1, 2, 3)      TC -> (2, 3)      ET -> (3,)

**This was a bug first.** The first implementation stored the most specific
region per voxel and selected `labels == value`, which exports whole tumour as
the rind around its own core — 8 voxels where 16 were correct. The test
`test_regions_nest_so_whole_tumour_includes_its_own_core` pins it.

Overlap is kept, not flattened: an enhancing core inside a whole tumour is normal
in both object types, and a planning system expects GTV inside CTV. The SEG
declares `SegmentsOverlap: YES` when more than one region is exported, so a
reader treats the shared voxels as intended rather than as a fault.

### D7 — Contours trace exact voxel boundaries; they are not smoothed

Two options existed for turning a mask into polygons:

* **marching squares** interpolates between pixel centres and gives a smooth
  outline — and asserts sub-voxel precision a nearest-neighbour label map does
  not have;
* **voxel-boundary tracing**, chosen, walks the edges between a labelled and an
  unlabelled pixel.

The result is rectilinear and looks like a staircase in a TPS. That is the point:
a smoothed contour would be a *different shape* from the one the reader approved
in the viewer, and the difference would be invisible to whoever imported it.
`test_contour_area_equals_the_painted_voxel_area` asserts the polygon's shoelace
area equals voxel count times voxel area, and
`test_contours_are_voxel_boundaries_not_centres` asserts a one-voxel mask
encloses the voxel rather than collapsing onto its centre. Collinear points are
dropped, so a straight run is two points, not one per pixel. Holes come out as
separate `CLOSED_PLANAR` contours, which is how DICOM expresses them.

Also avoided a dependency: `scikit-image` is not installed, and a contour tracer
is ~140 lines that can be tested exactly.

### D8 — The designation is layered because of DICOM value representations

§7.15 says the disclaimer goes "in the structure set label itself".
`StructureSetLabel` is **SH: 16 characters**. The §7.15 sentence does not fit, and
truncating it would leave a fragment. So:

| Field | VR | Carries |
|---|---|---|
| `StructureSetLabel` | SH (16) | `RESEARCH ONLY` |
| `StructureSetName` | LO (64) | the marked name, **guaranteed** to say "research" |
| `StructureSetDescription` | ST (1024) | §7.15 in full, with model version and checkpoint |
| every `ROIName`, `SegmentLabel` | LO (64) | prefixed `RESEARCH-` |
| `SegmentDescription`, `ROIObservationDescription` | | §7.15 in full |

`StructureSetName` is produced by `_marked_name`, which prepends the marker when
the caller's name does not already carry it. **This was a test finding:** the
builder originally trusted the caller, so a future caller passing a clean name
would silently drop the designation from the one field a TPS user reads most.

`ApprovalStatus` is `UNAPPROVED`. `ImplementationVersionName` had to be shortened
to 14 characters — it is also SH, and pydicom warns past 16.

### D9 — A reader's correction is a separate object, not a revision

Per item 21's acceptance. Model and reader exports differ in Series Instance UID,
SOP Instance UID, series description, structure-set name, `SegmentAlgorithmType`
(`AUTOMATIC` vs `SEMIAUTOMATIC`), `ROIGenerationAlgorithm` (`AUTOMATIC` vs
`MANUAL`), `ROIInterpreter` and series number (9101/9201 vs the reader's). A
planning system lists them as two different things.

### D10 — T1ce is the default source series

The registration chain is anchored on T1ce (`atlas -> T1ce -> other`), and it is
the series a reader wants for an enhancing tumour. Another assigned series can be
requested and the transform composes as `M_mod @ M_t1ce`; an unassigned series is
refused, because the pipeline never registered it.

---

## 4. Item 22 — FHIR and HL7

### D11 — No FHIR or HL7 library

Both formats are built as plain dictionaries and plain text. The mapping is the
part that carries a clinical claim, so it is visible in this repository and
asserted by 36 tests. Rejected: `fhir.resources`, `hl7apy`.

### D12 — Status is `preliminary`, never `final`

`DiagnosticReport.status`, every `Observation.status`, HL7 `OBR-25` and every
`OBX-11` say preliminary. `final` is the flag that tells a clinician a result
stands on its own; nothing here has been signed by a reader. `MSH-11` is `P`
(processing), not production.

### D13 — The designation rides inside the resource, per field

§7.16's acceptance criterion is that it is "carried in the resource itself, not
in an accompanying note".

* **FHIR** — `DiagnosticReport.conclusion` opens with it, plus a
  `meta.security` `HRESCH` label, a `meta.tag`, and an explicit extension so a
  system that understands nothing else can key on one field.
* **HL7** — an `NTE` attached to **each** `OBX`, not one at the end of the
  message. Interface engines routinely map OBX rows into discrete fields and drop
  trailing notes.

### D14 — No `Patient` resource and no `PID-5`

The application stores no patient name or birth date — `DicomStudyRecord` says so
in its own docstring. A Patient resource would be either empty or invented. The
report references the subject by the local identifier instead.

### D15 — HL7 escaping, and what must *not* be escaped

Segments are CR-separated, not LF: an LF-separated message is usually rejected.
Values are escaped against the five separators, backslash first. But a coded
field is `code^text^system`, and those carets are **structure**: escaping the
assembled string turns the field into one literal component containing `\S\`,
which is then what a clinician sees. `components()` escapes each value and joins
with a raw `^`. **This was a bug found in review**, fixed and pinned by
`test_a_coded_field_keeps_its_component_separators`.

Segments are built by **field number**, not by counting commas. Counting is how a
result status ends up in `OBR-23` instead of `OBR-25` — which is exactly what the
first draft did.

`OBX-7` (reference range) is deliberately empty. There is no normal range for a
segmented tumour volume, and an invented one reads as clinical guidance.

### D16 — Inbound molecular data is a proposal, never a write

`reconcile_molecular` buckets every inbound field:

| Bucket | Meaning |
|---|---|
| `fill` | stored value absent or `unknown`; safe, because no human entry is replaced |
| `agree` | both sides match; nothing to do |
| `conflict` | both have values and they differ; **never auto-applied** |
| `ignored` | a field not modelled, or a value not recognised — reported, not guessed |

A conflict needs a person, because the stored value may be the one a pathologist
typed from a signed report while the inbound one is an earlier draft. `apply_fills`
applies only the `fill` bucket **whatever the caller asks for**, and a WHO-grade
disagreement carries its own reason: a grade drives the cohort premise check.
Synonyms seen in real lab feeds are mapped; anything else is `ignored` rather
than guessed.

### D17 — Transmission is gated, and then still not implemented

This is the decision most worth challenging, so it is stated plainly.

Building a payload is a local document and anyone with `EXPORT` may do it.
*Transmitting* writes into a patient's hospital record. So it is a separate route,
off by default (`interop_transmit_enabled = False`), refused without a configured
endpoint — there is no default destination, because a guessed one writes a
research payload into whatever answers.

And when an endpoint *is* configured, the route still refuses, with HTTP 501 and
an explanation. This repository has no record system to test a write against, and
an untested write into a patient's chart is the one thing item 22 must not ship.
The gate exists, is tested, and the refusal path is the only path that can run
today. Payloads download for an interface engine validated against the receiving
system.

The alternative — implement an HTTP POST to a FHIR endpoint and an MLLP sender —
was rejected because it would be code that has never spoken to a real receiver,
guarded only by a configuration flag an operator could set in a afternoon.

### D18 — Every act is audited separately

Nine new audit actions. A build is not a send: `interop.fhir_report_built`,
`interop.hl7_oru_built`, `interop.report_transmitted`,
`interop.transmission_refused`, `interop.molecular_received`,
`interop.molecular_filled`, plus `export.dicom_seg`, `export.dicom_rtstruct` and
`export.structure_refused`. Item 22 requires item 16 for exactly this reason:
writing to an EHR is an attributable act.

---

## 5. What was not done, and why

| Not done | Reason |
|---|---|
| Actual transmission to a record system | D17. No receiver to test against |
| Frontend buttons for either export | The API and the eligibility probe exist; no UI work was requested and the viewer's export surface is item-6/7 territory |
| `highdicom`, a FHIR library, `scikit-image` | D3, D11, D7 |
| Item 20's external validation | Not an engineering task; tracked outside this document |
| A `Patient` resource / `PID-5` | D14 |
| Smoothed contours | D7 |

## 6. Verification

| Suite | Tests |
|---|---|
| `tests/test_structure_export_geometry.py` | 24 — tracing, rigid transforms, resampling, region nesting |
| `tests/test_structure_export_objects.py` | 25 — SEG and RTSTRUCT conformance, the designation, model vs reader, declared overlap |
| `tests/test_interop_payloads.py` | 36 — FHIR, HL7 escaping and field numbering, reconciliation, the transmission gate |
| `tests/test_structure_export_api.py` | 29 — the refusal path over HTTP, audit rows, permissions, the happy path end to end, and the reported volumes |
| **New total** | **114** |

The happy-path test builds a real object from a real mask and asserts the exported
voxel counts are `WT 25 / TC 9 / ET 1` for a mask whose oedema block is 5×5, core
3×3 and enhancement one voxel — which checks the whole chain at once: provenance,
gate, inverse transform, resampling, region nesting, frame selection and bit
packing.

**Four defects were found by writing these tests**, each recorded above:

1. the nested-region selection (D6) — whole tumour exported as the rind around
   its own core;
2. the escaped coded field (D15) — `code^text^system` collapsed into one literal
   component, plus segments built by counting commas instead of field numbers;
3. the designation the builder trusted a caller to supply (D8);
4. **the report carried no observations at all.** `ResultResponse.measurements`
   is a `MeasurementsInfo` *object*, not a list. Iterating it as a list produced
   a well-formed FHIR bundle and a valid ORU message with **zero** volumes and no
   error anywhere — the worst kind of defect, because every structural assertion
   passed. The volumes live on `.composites` (WT/TC/ET) and `.non_enhancing`
   (item 11's NE). Volumes are recorded in cm³ and reported in UCUM `mL`, which
   is the same unit, so no factor is applied. A region whose `present` is false
   is **skipped, not reported as 0 mL**: "absent" and "measured as zero" are
   different statements. Pinned by
   `test_the_fhir_report_actually_carries_the_measured_volumes`,
   `test_the_hl7_message_carries_the_same_volumes` and
   `test_a_region_that_is_absent_is_not_reported_as_zero`.

A fifth finding came from the existing suite rather than the new one:
`test_audit_trail.py::test_every_patient_data_get_is_classified` requires every
new `/api/v1` GET to be classified as a read-logged GET, an export GET or a
deliberate exclusion. The eligibility probe names one case and reports its source
series and frame of reference, so it was classified as a **read** — logged as
`structure_export.eligibility_viewed` and coalesced, because the viewer may poll
it. That is item 16 doing its job on item 21.

## 6b. One packaging change

`pydicom`'s floor was raised from `>=2.4.0` to `>=3.0.0` in both
`requirements.txt` files. The export uses `pydicom.pixels.pack_bits` and
`save_as(enforce_file_format=...)`, neither of which exists in 2.x — the old
`pydicom.pixel_data_handlers.numpy_handler.pack_bits` path is gone in 3.0.2. The
declared range allowed 2.4, so a fresh install inside the old range would have
failed to import the new modules. Found by checking the declaration against the
APIs actually used, not by a test: the installed version is 3.0.2, so nothing in
this environment would ever have caught it.

## 7. Standing constraints — unchanged

No new clinical claim. `target.md` §2 holds: research prototype, not a medical
device, not clinically validated. §7.15 ships inside every structure object and
§7.16 inside every payload. No model, register, preprocessing parameter or
threshold changed. Nothing was committed — the owner performs all Git operations.
