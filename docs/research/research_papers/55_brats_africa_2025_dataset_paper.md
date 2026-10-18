# The BraTS-Africa Dataset: Expanding the Brain Tumor Segmentation Data to Capture African Populations

| | |
|---|---|
| **Citation** | [FILL: authors], *Radiology: Artificial Intelligence*, 2025 |
| **DOI / links** | [10.1148/ryai.240528](https://doi.org/10.1148/ryai.240528) · [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12319694/) · [TCIA collection](https://www.cancerimagingarchive.net/collection/brats-africa/) (DOI 10.7937/v8h6-8x67) |
| **Status in our docs** | Added 2026-10-17 as [55]. Cited for BraTS-Africa's size, field strength and licence. |
| **What this note is based on** | The PMC full text, read on 2026-10-17 through a fetch tool that returns a summary with quotations, plus the TCIA collection page. The publisher page returned HTTP 403. **The author list was not captured: verify before citing.** |

## Summary

This is the data-resource paper for BraTS-Africa. It extends the BraTS collections with adult brain-tumour MRI from Sub-Saharan Africa, released with reference labels on TCIA.

## Key facts (as reported)

- **146 adult patients:** "95 patients with presumed adult diffuse glioma not otherwise specified", plus 51 with other CNS neoplasms (types not stated). The 95 gliomas were the BraTS 2023 challenge cases; 20 of them were withheld during the challenge for testing.
- **Inclusion:** all four sequences (T1, T1-post-contrast, T2, FLAIR). 93 cases were excluded "for missing sequences or failure to meet image quality standards".
- **Scanners:** **all 1.5 T.** Manufacturers are not stated.
- **Preprocessing:** de-identified, converted to NIfTI, registered to SRI24, resampled to 1 mm isotropic, intensity normalised, skull-stripped with a custom nnU-Net. The matrix size and orientation are not stated. Local copies are 240×240×155 with RAS orientation, from header reads only.
- **Labels:** the BraTS 2023 sub-region definitions; the integer codes are not stated in the paper. [42] and our local copies use ET = 3.
- **Licence:** CC BY 4.0, per the paper. The TCIA page lists CC BY 4.0 for the BraTS 2023 processed images and segmentations (1.6 GB, IBM Aspera), and the NIH Controlled Data Access Policy for the unprocessed NIfTI images. One third-party catalogue (TIB/LDM) shows "No License Provided".

## How our paper uses it

- **`draft.md` §II-C, §IV-B and abstract:** BraTS-Africa is described as **1.5 T** with lower image quality, not as "low-field". This corrects `research_papers/README.md` item 7 and the [42] note.
- **`prereg_v1.md` §3 and §4.4, `confirmatory_cohort_proposal.md` §4:** the secondary external cohort, at most 95 gliomas, conditional on an authorised download, licence review, an overlap check and validation of geometry (RAS → LPS) and labels (ET = 3).
- **Watch:** [54] describes BraTS-SSA scanners as "typically below 1.5T". That disagrees with this paper, which is the primary dataset description; prefer this paper and note the discrepancy if [54] is cited.
