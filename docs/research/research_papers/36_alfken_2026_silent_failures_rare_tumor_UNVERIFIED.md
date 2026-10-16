# Detecting Silent Failures in Rare Tumor Segmentation: The Impact of Distributional Shift on Uncertainty-Aware Quality Assessment

| | |
|---|---|
| **Our reference no.** | [36]. Marked **UNVERIFIED, DO NOT USE AS PRIMARY EVIDENCE** in `medical_research.md` §30 |
| **Authors** | Paula Alfken, Jacqueline Isabel Bereska, Robert Hemke, Henk Marquering, Aneta Lisowska (**verified from Crossref metadata**; affiliations not available in the metadata) |
| **Venue** | *Artificial Intelligence in Medicine* (AIME 2026), **Lecture Notes in Computer Science**, pp. 136–146, published 8 July 2026 (Crossref) |
| **DOI / link** | [10.1007/978-3-032-30710-1_16](https://doi.org/10.1007/978-3-032-30710-1_16) · [Springer](https://link.springer.com/chapter/10.1007/978-3-032-30710-1_16) |
| **Status in our docs** | UNVERIFIED (authors and venue were not confirmed when our docs were written) |
| **What these notes are based on** | **Bibliographic metadata only.** The Springer page blocks automated access (JavaScript challenge), Crossref has no abstract, and **no arXiv preprint was found** (arXiv API title and author search, plus a web search, October 2026). **The content of this paper has not been read.** |

---

## 1. What is known for certain
- **Title:** "Detecting Silent Failures in Rare Tumor Segmentation: The Impact of Distributional Shift on Uncertainty-Aware Quality Assessment".
- **Authors (Crossref):** Paula Alfken, Jacqueline Isabel Bereska, Robert Hemke, Henk Marquering, Aneta Lisowska.
- **Venue:** a chapter in the LNCS proceedings volume *Artificial Intelligence in Medicine* (AIME), pages 136–146, 2026.

So **two of the three open items in our §30 entry (authors, venue) can now be filled in**. The remaining unknown is the **content**.

## 2. What the title implies (not verified)
From the title alone, the paper appears to study:
- **"Silent failures"**: confident but wrong segmentations.
- **"Rare tumor segmentation"**: an uncommon tumour type. `medical_research.md` §30 says "soft-tissue tumors, not glioma". **That could not be confirmed here.** The authors' affiliations (Amsterdam UMC: Hemke, a musculoskeletal radiologist; Marquering, biomedical engineering) are consistent with a soft-tissue or musculoskeletal application, but treat this as **unconfirmed**.
- **"The impact of distributional shift on uncertainty-aware quality assessment"**: whether uncertainty-based quality control still works when the test data shifts.

## 3. How our paper uses it
- **Where it is cited:**
  - `medical_research.md` §5 (category 11: "validity under shift less studied [34][36]").
  - §7 Gap B ("[36] (UNVERIFIED authors) reports that QA reliability under shift is unclear for rare tumors").
  - `RRD.md` §25 ("**Not used**").
  - `implementation.md` line 313.
- **Recommendation:**
  1. **Keep it out of `draft.md`** unless you can read the full text (through institutional Springer access or by emailing the authors).
  2. If you read it and it is relevant, it would strengthen two points: (a) "silent failure" as established terminology, and (b) uncertainty-based QA weakening under distribution shift, which is our RQ3 premise. It would then sit next to [33], [34] and [35].
  3. Update `medical_research.md` §30 [36] with the verified authors and venue, while keeping "content not verified".
- **Do not** quote any finding from this paper until it has been read.
