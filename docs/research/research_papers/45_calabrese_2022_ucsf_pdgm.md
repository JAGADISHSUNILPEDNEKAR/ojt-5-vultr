# The University of California San Francisco Preoperative Diffuse Glioma MRI (UCSF-PDGM) Dataset

| | |
|---|---|
| **Our reference no.** | [45] |
| **Authors** | Evan Calabrese, Javier E. Villanueva-Meyer, Jeffrey D. Rudie, Andreas M. Rauschecker, Ujjwal Baid, Spyridon Bakas, Soonmee Cha, John T. Mongan, Christopher P. Hess (UCSF Center for Intelligent Imaging; UPenn CBICA) |
| **Venue** | *Radiology: Artificial Intelligence*, vol. 4, no. 6, e220058, 2022 |
| **DOI / link** | [10.1148/ryai.220058](https://doi.org/10.1148/ryai.220058) · [PubMed 36523646](https://pubmed.ncbi.nlm.nih.gov/36523646/) · preprint [arXiv:2109.00356](https://arxiv.org/abs/2109.00356) · data on TCIA |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full text of the **arXiv preprint** (2021). The journal version may report slightly different counts. |

---

## 1. In one paragraph

UCSF-PDGM is a public dataset of **500 adult patients with histopathologically confirmed grade 2–4 diffuse gliomas**. All were imaged **pre-operatively at a single centre (UCSF, 2015–2021) on one 3 T scanner model** (GE Discovery 750, 8-channel head coil) with a **standardised, mostly 3D protocol**. Each case has **11 co-registered, skull-stripped contrasts**: T1, T1-Gd, T2, FLAIR, SWI, DWI, HARDI-derived maps (FA, MD, AD, RD) and ASL perfusion, all at 1 mm isotropic. It also includes **multi-compartment tumour segmentations**, **IDH status** for all cases, **MGMT** for grades 3–4, 1p/19q where available, extent of resection and overall survival. **The segmentations were produced as part of BraTS 2021, and part of the dataset is included in BraTS 2021.**

## 2. Data details
| Item | Detail |
|---|---|
| Patients | 500 adults (arXiv Table 1: grade 2 = 55, grade 3 = 43, grade 4 = 400; the text says 55 / 42 / 403); 60% male; mean age 57 ± 15 |
| Genetics | IDH-mutant 106/500 (83% of grade 2, 67% of grade 3, 8% of grade 4); MGMT methylated 262/411; 1p/19q co-deletion 16/408 |
| Scanner | **Single site, single 3 T scanner model** (GE Discovery 750) |
| Sequences | 3D T2, 3D FLAIR, SWI, DWI, pre- and post-contrast T1, 3D ASL, 2D 55-direction HARDI |
| Pre-processing | All contrasts **non-linearly registered (ANTs) to the 1 mm isotropic FLAIR space**, then skull-stripped with the authors' own method. **This is different from the BraTS SRI24 template pipeline.** |
| Segmentation | **Done as part of BraTS 2021**: automated ensemble of prior BraTS algorithms → manual correction by annotators → approval by one of two neuroradiologists (> 15 years' experience). Labels: enhancing tumour, necrotic/non-enhancing core, surrounding FLAIR abnormality. |
| Availability | "**A portion of the UCSF-PDGM dataset is available via the 2021 RSNA/ASNR/MICCAI BraTS challenge**." The whole dataset is on TCIA. |

## 3. Why it is useful
More cases than earlier public glioma sets, a consistent 3 T **3D** protocol, advanced sequences (diffusion, perfusion), and molecular and survival data. It supports segmentation, radiogenomics and survival research.

## 4. Limitations
- **Single institution, single scanner model.** Little scanner diversity, so it is not a good test of acquisition shift.
- **Overlap with BraTS 2021** (both images and labels).

## 5. How our paper uses it
- **Where it is cited:**
  - `draft.md` §IV-B: "Any dataset outside BraTS 2021 that could overlap with it at the case level (e.g., UCSF-PDGM [45], UPenn-GBM [46]) is either excluded or de-duplicated before use."
  - `RRD.md` §25 ("overlap hazard (DR-06)").
  - `medical_research.md` §3.4 ("UCSF-PDGM segmentations were produced as part of BraTS 2021 … using either as 'external' without de-duplication would be leakage") and §6.2.
- **Verified:**
  - ✔ The segmentations were produced as part of BraTS 2021.
  - ✔ A portion of the dataset is in BraTS 2021.
  - So using UCSF-PDGM as an "external" test set without de-duplication **would be leakage**.
- **De-duplication note:** UCSF-PDGM is registered to FLAIR space with a different skull-stripping method, while BraTS uses SRI24. **Matching overlapping cases needs image-content matching** (e.g., correlation after resampling), not just filename or voxel comparison. [29] removed cross-dataset duplicates using a correlation threshold (r > 0.95), which is a workable approach.
- **Even after de-duplication, it is a poor test of acquisition shift** (one scanner, one site, high quality). Its value would be as a high-quality single-centre cohort, not a degradation domain.
- **Local note:** your project memory mentions a UCSF-PDGM copy on an external SSD (with intermittent read-permission errors). If it is used anywhere in this repository (e.g., by the tumour-type classifier), keep it out of any BraTS-segmentation evaluation unless it has been de-duplicated.
