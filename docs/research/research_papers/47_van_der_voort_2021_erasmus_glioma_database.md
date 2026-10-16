# The Erasmus Glioma Database (EGD): Structural MRI scans, WHO 2016 subtypes, and segmentations of 774 patients with glioma

| | |
|---|---|
| **Our reference no.** | [47] |
| **Authors** | Sebastian R. van der Voort, Fatih Incekara, Maarten M. J. Wijnenga, Georgios Kapsas, Renske Gahrmann, Joost W. Schouten, Hendrikus J. Dubbink, Arnaud J. P. E. Vincent, Martin J. van den Bent, Pim J. French, Stefan Klein, Marion Smits (Erasmus MC, Rotterdam) |
| **Venue** | *Data in Brief*, vol. 37, 107191, 2021 |
| **DOI / link** | [10.1016/j.dib.2021.107191](https://doi.org/10.1016/j.dib.2021.107191) · [PMC8203723](https://pmc.ncbi.nlm.nih.gov/articles/PMC8203723/) · data: Health-RI XNAT (xnat.bmia.nl, project "egd"), **data-usage agreement required** |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full open-access text (Europe PMC) |

---

## 1. In one paragraph

EGD is a public dataset of **774 adult glioma patients** treated at Erasmus MC (Rotterdam) between 2008 and 2018. Each patient has **pre-operative T1, T1-Gd, T2 and FLAIR** from routine clinical care on **many scanners from four vendors and four field strengths (0.5 T to 3 T)**. It also has genetic and histological labels (IDH, 1p/19q, grade, giving the WHO 2016 subtype for 415 patients) and **whole-tumour segmentations only**: **374 manual** (by one of four observers) and **400 automatic** (CNN). The scans are **registered to the MNI152 atlas and defaced**. A brain mask (HD-BET) is provided, but the released images are not skull-stripped.

## 2. Data details
| Item | Detail |
|---|---|
| Patients | 774 (281 female, 492 male, 1 unknown), age 19–86 |
| Vendors | Siemens 347, Philips 254, GE 172, Toshiba 1 |
| **Field strength** | **3 T: 83; 1.5 T: 571; 1 T: 110; 0.5 T: 6**; unknown: 4. **Mostly 1.5 T, with a notable low-field subset.** |
| Registration | Affine (Elastix) to **MNI152 ICBM 2009a nonlinear**, 1×1×1 mm, **197×233×189** voxels. T1/T1-Gd registered to the T1 atlas, T2/FLAIR to the T2 atlas. |
| Defacing | Atlas-based defacing mask (voxels outside set to 0). **Brain mask from HD-BET provided** for skull stripping. |
| Genetics | IDH status for 467; 1p/19q for 259; grade for 716; full WHO 2016 subtype for 415 |
| **Segmentation** | **Whole tumour only (label 1 = tumour).** 374 manual (on T2 or FLAIR, before registration, transformed to atlas space) + 400 automatic (CNN trained on the manual cases plus others; never applied to manually segmented cases) |

## 3. Value according to the authors
- Real-life heterogeneity from routine care, at large size.
- Can serve as "a **large, heterogenous independent test set**" or to enlarge training sets.

## 4. Limitations (for our use)
- **No sub-region labels (no TC or ET).** It can only test WT.
- **Half of the labels are automatic** (CNN-generated). Use only the 374 manual cases for evaluation.
- **Data-usage agreement** needed through XNAT.
- MNI space (not SRI24), not skull-stripped, different dimensions.

## 5. How our paper uses it
- **Where it is cited:** `medical_research.md` §6.2: "EGD: 774 patients, 4 vendors, 4 sequences, whole-tumor segmentations only. Usable for WT external validation, but access needs a data-use agreement." ✔ All verified.
- **Not cited in `draft.md` or `RRD.md`.**
- **Why it could be valuable despite WT-only labels:**
  - It is **the most scanner-diverse labelled set** in our reference list (4 vendors, **0.5 T to 3 T, with 116 cases at ≤ 1 T**).
  - Our blur/low-res and noise degradations simulate low-field and thick-slice acquisitions, so a **WT-only external check on the 1 T / 0.5 T subset** would be a **real-world counterpart** to the synthetic benchmark.
  - It is also a natural place to test whether **failure detection works for WT on real low-field data**.
- **If used, practical steps:**
  1. Apply the provided brain mask (skull stripping) to match BraTS inputs.
  2. **Check orientation and spacing.** Our pipeline assumes LPS, 1 mm, BraTS-like geometry, while MNI files are usually RAS. Reorient or resample before inference and transform predictions back.
  3. Evaluate WT against the 374 **manual** labels only.
  4. Check for overlap with BraTS. None is expected (EGD is not a BraTS source), but confirm.
