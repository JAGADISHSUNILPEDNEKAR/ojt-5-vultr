# Document 11 — Testing Strategy

## Test Cases

| Test ID | Category | Scenario | Input | Expected Outcome | Priority |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TEST-01** | Unit | Dice/HD95 computed on synthetic arrays with known, hand-computed values | Two small synthetic masks with a known overlap | Computed Dice/HD95 match the hand-computed expected values, including empty-mask edge cases. | High |
| **TEST-02** | Unit | Resampling preserves the label set on ground-truth masks | A label mask with classes `{0,1,2,4}` resampled via nearest-neighbor | Resampled mask contains only the original label set — no fractional/interpolated classes introduced. | High |
| **TEST-03** | Integration | Model forward pass produces the expected tensor shape | Dummy input tensor `(1, 4, 128, 128, 128)` | Output tensor of shape `(1, C, 128, 128, 128)` where `C` = number of classes. | High |
| **TEST-04** | API | Upload a case missing one modality | 3 of 4 required modality files | API returns HTTP 400 with a machine-readable error naming the missing modality. | Medium |
| **TEST-05** | System E2E | End-to-end upload → mask → metrics → mesh pipeline | One fixture 4-modality case with ground truth | Job reaches `done` status; response includes a valid `mask_url`, computed metrics, and a `mesh_url`. | High |

## Report PDF (`POST /api/v1/results/{result_id}/report.pdf`)

`backend/tests/test_report_pdf.py` opens the assembled PDF with pypdf. It checks the nine report sections, the stored PNG dimensions, the research-use disclaimer and provenance line on every page, the synthetic and invalid stamps, a verified result with no warning stamp, a missing model identity left as "not recorded", ownership, capture-to-result association, a malformed PNG, a composer failure that returns no path and records no export, and `export.report_pdf`.

`frontend/src/pages/ReportPage.test.tsx` checks the generate action, the capture ids it sends, the loading and ready states, an error that re-enables the button, an empty capture list that does not call the API, and that the on-screen sections still render.

## Tumor board packet

`backend/tests/test_tumor_board_packet.py` opens the assembled PDF with pypdf. It checks section order, the §7.6 cover disclaimer, profile `packet-v1`, an embedded stored PNG, preserved volumes including a null that stays unavailable and a zero that stays zero, RANO criteria version and reader attribution, treatment order, explicit empty treatment / pathology / resection states, identifier leakage, owner scope, a capture from another case, an export recorded only on success, and that the Item 6 report PDF still carries §7.5 and does not carry this profile.

`frontend/src/pages/TumorBoardPage.test.tsx` checks the section preview, missing-information text, the de-identification notice, the absence of a control that disables it, generate and download, a loading state that ignores a second click, and an API failure that re-enables the button. A preview without an ingest record says "No ingest profile recorded" and does not show the §7.13 sentence. A preview with `ingest-nifti-v1` shows that profile and the sentence. `SubjectsPage.test.tsx` checks the subject-page entry point.

## Ingest de-identification

`backend/tests/test_ingest_deidentification.py` checks profile `ingest-nifti-v1` version `1`, deterministic header clearing, NIfTI-1 and NIfTI-2 `descrip` and `aux_file`, extension payloads, malformed extensions, trailing bytes, a big-endian header, gzip filenames, the upload path, provenance, filename hiding, rejection without storage, ownership, the auditor's read-only boundary, historical cases, and the same profile text on the packet preview and PDF. See `docs/deidentification_ingest.md`.

## RANO criteria versions

`backend/tests/test_rano.py` is the RANO 2010 regression suite: nadir versus baseline, the 25% and 50% cuts, corticosteroid gating, the 12-week withhold, retrospective pseudoprogression, and an automated extent that is not a RANO measurement.

`backend/tests/test_rano_2.py` is the RANO 2.0 suite. Each test names the Wen et al., JCO 2023 rule it checks: post-radiotherapy baseline, a missing radiotherapy date, partial response from baseline, progression from nadir, non-enhancing disease only when antiangiogenic assessment is selected, unavailable corticosteroid doses, and confirmation by an additional 25% increase inside 12 weeks. RANO 2010 is not run through those rules.

`backend/tests/test_rano_versions.py` checks that a new RANO 2010 row stores `RANO 2010 (high-grade glioma)`, that a null historical version stays null and is still calculated as RANO 2010, that RANO 2010 and RANO 2.0 rows can exist for one study, that editing one leaves the other, that a case from another subject is not a comparison point, and that deleting a case removes both of those rows. The subject series also lists `RANO-LGG (2011)` when that table is empty.

`backend/tests/test_rano_lgg.py` is the RANO-LGG suite. It checks the 50% partial-response cut, the 25% and 50% minor-response bounds, the 25% progression cut from the nadir, the 28-day partial-response hold, a missing corticosteroid dose against an entered zero, a missing product, non-measurable disease, an automated extent that is not the baseline, a stored foreign version that is not recategorised, isolation from the RANO 2010 and RANO 2.0 tables, and that a WHO grade group of `2-3` or `4`, a numeric grade of 2, 3, or 4, and a recorded pathology grade do not select or rewrite the row.

`frontend/src/components/longitudinal/RanoPanel.test.tsx` checks the §7.9 wording, a single RANO 2010 series, both results when the categories disagree, and RANO-LGG shown beside the others with its reader-entered T2/FLAIR label, with no preferred result. `RanoDialog.test.tsx` checks that the criteria version starts unselected, that the WHO grade does not choose it, that switching version does not keep values typed for the other version, and that RANO-LGG saves a reader-entered T2/FLAIR product rather than the automated extent.

## Client-side NIfTI writer

`frontend/src/lib/nifti.test.ts` checks that parsing keeps shape, absolute spacing, a non-identity affine and translation, and that `scl_slope` / `scl_inter` are not applied to the voxel values. Gzip is inflated before the header is read. A 2D file and a truncated payload are rejected.

`frontend/src/lib/niftiWriter.test.ts` is the round-trip suite. For each supported datatype it parses a fixture, writes it, and parses the result. Dimensions, spacing, affine, quaternion, qform/sform, srows, units, slope and every voxel must match, and an unchanged payload must be the original bytes. The geometry fixture is not an identity grid: it has a rotation, a translation and anisotropic spacing, and a separate fixture uses qform only, with a negative qfac, so srows are not overwritten from the quaternion. NIfTI-2 is included. uint8, int16, uint16, int32 and float32 are rewritten only when the value survives the float32 view exactly; an int32 value outside that range, and float64, round-trip as the original bytes and an edit is rejected. Gzip is inflated and the inflated bytes are compared to the uncompressed write, then parsed. Correction writes accept `{0, 1, 2, 4}` and reject label 3, label 7 and a non-integer. The writer must not mutate the volume it was given. Invalid dimensions, a short voxel array, an unsupported datatype, big-endian, a 4D volume, a mismatched or singular affine, zero or non-finite spacing, a non-finite offset or srow, a non-finite rewritten voxel, and a truncated or inconsistent header are rejected.

`backend/tests/test_nifti_writer_correction.py` is the cross-runtime check. It builds a case with a non-identity affine, runs the existing mock inference, asks the frontend writer to serialise that segmentation, and submits the file to `PUT /api/v1/results/{id}/correction`. The unchanged write must decompress to the original NIfTI bytes. The edited write must keep the same shape, affine and spacing, use only labels `{0, 1, 2, 4}`, and be stored as submitted. The model's mask bytes, measurements, WHO grade and tumour type stay as they were, and the job stays `COMPLETED`.

## In-viewer brush and eraser

`frontend/src/lib/maskEdit.test.ts` covers the closed-disk footprint, including the boundary and an anisotropic millimetre ellipse, letterbox, zoom and pan, a pointer outside the bitmap, axial, coronal and sagittal mapping, a stroke that does not touch the neighbouring slice, brush overwrite, eraser-to-background for the selected label only, refusal of label 3, no-op gestures, undo and redo, the 50-gesture cap, dirty state across a failed and a successful save, separate buffers for the model mask, the working copy and the persisted copy, and slice-to-slice copy. A 240×240×155 stroke of 200 samples must finish in under 1500 ms and must change only the addressed slice. The same file serialises an edit through `writeNifti` with `role: "correction"` and checks that the model mask and its header bytes are unchanged. One test is skipped unless `NIFTI_BRUSH_IN`, `NIFTI_BRUSH_OUT` and `NIFTI_BRUSH_META` are set; that is the bridge the backend test drives.

`frontend/src/components/viewer/PlaneView.editing.test.tsx` paints the voxel under the pointer, does not move the crosshair or start a measurement, leaves shift-drag as pan, and shows an eraser cursor. `ContourEditor.test.tsx` checks the §7.8 text, disabled undo and save, the unsaved and history-limit notices, the selected label, and the confirm before discard. `useContourEditing.test.tsx` paints, undoes, fails a save, then saves, and parses the uploaded `correction.nii.gz` back through `parseNiftiBuffer`. The model mask stays byte-for-byte the same.

`backend/tests/test_brush_correction.py` loads a completed mock-inference case, runs that bridge on the model segmentation, and submits the written file to the existing correction endpoint. The stored artifact must match the stroke, stay on the same shape and affine, and carry the base segmentation SHA-256. The model mask bytes, WHO grade and tumour type stay as they were, and the job stays `COMPLETED`.

Editing is not offered in the 3D view. A plane whose spacing unit differs from the active plane is not painted. Interpolation is not implemented. Browser Back is not blocked.

## Non-enhancing / T2-FLAIR signal

`backend/tests/test_non_enhancing_measurement.py` checks the composite. It is labels 1 and 2 only. Label 4 and label 3 are excluded. `COMPOSITE_REGIONS` stays WT = {1,2,4}, TC = {1,4}, ET = {4}, and `NE` is not one of those keys. Volume uses voxel spacing, including an anisotropic voxel. The maximal diameter is the voxel-centre distance: a single voxel is 0, two voxels three indices apart at 2 mm spacing are 6 mm, and an L-shaped mask is the diagonal between its end voxels. The bidimensional product is the established major × minor product. A non-identity affine changes the scanner centroid and does not redefine the diameter. An empty mask has volume 0, `present` false and extent null. A stored result without `non_enhancing` validates as null, not as 0. A stored 0 stays 0. The CSV writes one `non_enhancing` row from the stored object and writes no row when the field is null. The tumour-board parser keeps a stored volume, a stored 0 and a missing field distinct, and the packet PDF prints the stored number with the sentence "T2/FLAIR signal is not specific to tumour. It may include treatment effect and gliosis."

`backend/tests/test_report_pdf.py` checks that the report PDF prints the stored non-enhancing volume and diameter and, when the field is absent, prints unavailable rather than a computed volume. `backend/tests/test_correction.py` checks that an erased correction mask stores an empty non-enhancing measurement beside the unchanged model measurements, with the correction description and `grade_and_type_recomputed` false.

`frontend/src/components/results/TumorBurdenPanel.test.tsx` renders the measurement outside the WT/TC/ET rows, with its volume, diameter, product and the same T2/FLAIR sentence. A missing field is "Unavailable", not 0. An empty mask is "Not present". `frontend/src/lib/structuredFindings.test.ts` copies the stored numbers and writes `unavailable` when the object was not stored. The §7.7 disclaimer stays the first line.

## Structured findings block

`frontend/src/lib/structuredFindings.test.ts` formats the stored composites and derived measures. It checks the §7.7 line is first, each requested field and its unit, a stored zero kept as zero, a null kept as `unavailable`, a missing provenance left as `not recorded`, and that the measurement lines contain no interpretive wording. The voxel-offset centroid is not substituted for a missing scanner-space centroid.

`frontend/src/components/results/TumorBurdenPanel.structuredFindings.test.tsx` reads the clipboard payload. The copied text is the visible block, including unavailable fields and the disclaimer. A rejected clipboard write and a missing clipboard API both surface an error and leave the text unchanged. The existing burden table is still rendered from the same measurements.

## Demographic and clinical context (target.md item 14)

`backend/tests/test_clinical_context.py` stores a complete record, a partial record, and a record whose fields are all null. It keeps an entered steroid dose of zero distinct from a null, rejects age and KPS values outside the stated ranges without clamping or overwriting the saved row, preserves symptom text, and checks owner scope. The activity row names the fields and does not contain the symptom text.

The same file inspects `WhoGradeService.predict`, `ClassificationService.classify`, segmentation `predict`, and `JobQueue._grade_case` / `_classify_case`. A completed mock job with a full context record is spied on those call paths. The arguments are the image paths and ids. The stored result metadata does not gain the context fields. Editing the record afterwards does not call them again and does not change the stored result. Inference still completes when the record is absent and when every field is null.

`frontend/src/components/longitudinal/ClinicalContextPanel.test.tsx` covers the empty, partial, complete, blank, loading, and failure states, a zero dose against a missing dose, and the §7.10 sentence. `ClinicalContextDialog.test.tsx` covers save, unknown sex, validation, and a rejected request. `ClinicalContextBesideResult.test.tsx` and `ResultsPage.test.tsx` place the record beside the grade and tumour type.

## Reference-sequence viewing (target.md item 15)

`backend/tests/test_reference_volume.py` uploads an ADC map and an rCBV map, keeps the original bytes, and checks the type, the basename, and the study association. It rejects a non-NIfTI payload, a DICOM name, a 2D file, a 4D series, a truncated file, and a type that is not `adc`, `rcbv`, or `mrs_map`. An incompatible affine, spacing, or shape is stored with `geometry_compatible` false. The test patches `resample_from_to`, `resample_to_output`, `zoom`, and `affine_transform` so a call would fail the test. Deletion removes the reference file and leaves the four modality hashes, a saved measurement, and a completed result row. A second account and a second study of the same account cannot read or delete it. A new app process can still read the file. An upload before the study is ready is 409.

The same file spies on `JobQueue.predict`, `_classify_case`, and `_grade_case`, on `input_domain.assess`, and on `RealBraTSInferenceService.predict`, `WhoGradeService.predict`, `TumourTypeClassificationService.classify`, and the unavailable stand-ins. Upload, replace, and delete do not call them. A later predict job receives the `input/` directory, whose filenames are the four modalities. `load_and_preprocess_case` still stacks four channels when an extra `adc` key is handed to it. Grade resolution and classifier resolution do not return a `reference/` path. The stored result metadata and measurements do not gain the reference hash.

`frontend/src/lib/referenceSequence.test.ts` locks the §7.11 sentence, the four-slot default, a reader-chosen replacement, a separate window per reference id, and the withhold text for a mismatched grid. `ReferenceSequencePanel.test.tsx` shows the geometry sentence and an upload error, and posts the type the reader selected rather than a type guessed from the filename. `ViewerPage.test.tsx` keeps T1, T1ce, T2, and FLAIR until the reader chooses a slot, labels that pane `Reference · ADC`, shows the disclaimer, keeps the map's window off the FLAIR control, returns to the four sequences, and does not fetch an incompatible volume into the grid.

## Roles, read events, and the audit trail (target.md item 16)

`backend/tests/test_audit_trail.py` assigns each of the five roles, rejects a role that is not one of them, and checks that signup and profile update cannot set a role and that no HTTP route assigns one. A stored unknown role receives 403. Resident, oncologist, and auditor are checked against the writes they are denied and the reads they are allowed. Every role is checked against another account's case, subject, pathology, clinical context, treatment, RANO, timeline, resection, reference volume, measurements, and artifacts: the response is 404 and no `case.viewed` row is written. A denied write on an owned subject is 403 and does not record a successful change.

The same file records case, subject, result, report, volume, and tumor-board reads, keeps volume `detail` to the artifact name, coalesces repeated inline segmentation fetches, and keeps `download=true` as `export.segmentation`. A cross-owner 404 does not add an event. `audit=false` and an `X-Skip-Audit` header still record the read. Patching the append to raise returns 503 and leaves the row count unchanged. Job polling adds no case or result read. Every `/api/v1` GET is classified as a logged read, an export, or an exclusion.

The chain tests tamper with a payload and a predecessor, delete a middle row, and rewind the head. Verification reports the first break and does not rewrite the row. Concurrent appends stay one chain. A second `configure_database` continues the same head. A legacy SQLite file without `role` or hash columns migrates to `researcher`, keeps the original detail text, labels the old row `unrecorded`, and does not rehash it on a second startup. A fresh database verifies at the genesis head. Mutation routes stay unrouted. The disclaimer is the §7.12 sentence and does not say the chain is compliant or immutable.

`frontend/src/pages/ActivityPage.test.tsx` renders that sentence verbatim, titles the page Audit Trail, shows the role stored on the event, distinguishes a read from a write, states a successful verification, and shows an integrity warning without calling a failed chain verified.
