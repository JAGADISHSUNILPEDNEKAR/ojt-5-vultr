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

`frontend/src/pages/TumorBoardPage.test.tsx` checks the section preview, missing-information text, the de-identification notice, the absence of a control that disables it, generate and download, a loading state that ignores a second click, and an API failure that re-enables the button. `SubjectsPage.test.tsx` checks the subject-page entry point.

## Structured findings block

`frontend/src/lib/structuredFindings.test.ts` formats the stored composites and derived measures. It checks the §7.7 line is first, each requested field and its unit, a stored zero kept as zero, a null kept as `unavailable`, a missing provenance left as `not recorded`, and that the measurement lines contain no interpretive wording. The voxel-offset centroid is not substituted for a missing scanner-space centroid.

`frontend/src/components/results/TumorBurdenPanel.structuredFindings.test.tsx` reads the clipboard payload. The copied text is the visible block, including unavailable fields and the disclaimer. A rejected clipboard write and a missing clipboard API both surface an error and leave the text unchanged. The existing burden table is still rendered from the same measurements.
