# Robust Glioblastoma Segmentation and Volumetry Without T2-FLAIR: External Validation of Targeted Dropout Training

| | |
|---|---|
| **Our reference no.** | [28] (**one of the two closest prior works**, with [34]) |
| **Authors** | Marco Öchsner, Lena Kaiser, Robert Stahl, Nathalie L. Albert, Thomas Liebig, Robert Forbrig, Jonas Reis (Neuroradiology and Nuclear Medicine, LMU University Hospital Munich) |
| **Venue** | *arXiv:2602.20218*, 2026. **Preprint** "under consideration for peer review". Not peer-reviewed. |
| **Link** | [arXiv](https://arxiv.org/abs/2602.20218) · code (private until acceptance): github.com/LMU-NRAD/FLAIR-dropout |
| **Status in our docs** | V-web (preprint) |
| **What these notes are based on** | Full arXiv text (27-page manuscript) |

---

## 1. In one paragraph

The authors trained **3D nnU-Net** models on BraTS 2021 **with or without "targeted T2-FLAIR dropout"**: during training, only the FLAIR channel is replaced with zeros, with probability r (0.35 or 0.50). They tested on the **UPenn-GBM cohort (n = 403), which was entirely withheld** from development. Each test case was run twice: with FLAIR present, and with FLAIR zeroed at inference to simulate a missing FLAIR.

- **With full data**, dropout training did **not** hurt: median overall DSC **94.8% vs 95.0%**, equivalent within ±1.5 points by TOST.
- **Without FLAIR**, dropout raised overall DSC from **81.0% to 93.4%**, WT DSC from **60.4% to 92.6%**, cut WT HD95 from **17.24 to 2.45 mm**, and removed a large **whole-tumour volume bias (−45.6 mL → +0.83 mL)**.

**The authors explicitly state that their design "does not capture degraded-yet-present acquisitions"**, which is our gap.

## 2. Data
| Role | Data | n |
|---|---|---|
| Development | BraTS 2021 training cohort **after excluding UPenn-GBM cases** | **848** |
| External test | **UPenn-GBM** (baseline pre-treatment GBM, expert-revised segmentations), withheld entirely | **403** |

Note that **848 + 403 = 1,251**: the UPenn-GBM cases make up 403 of the 1,251 BraTS 2021 training cases. This matters for our overlap hazard (see §7). The "external" cohort is a **held-out contributing site within BraTS 2021**, not a dataset from outside BraTS.

Reference labels: NCR/NET, ED, ET, as provided (no extra contouring).

## 3. Method
| Item | Detail |
|---|---|
| Framework | nnU-Net 3d_fullres, **default settings, 1000 epochs per fold**, 5-fold CV (80/20), checkpoint with best validation foreground Dice, **CV ensemble** at inference |
| Configurations | 6 models: {label-wise, region-wise} × {r = 0.0, 0.35, 0.50} |
| Targeted dropout | **Only FLAIR is zeroed**, with probability r per training sample. T1, T1-CE and T2 are never dropped. |
| Test scenarios | (1) FLAIR present; (2) FLAIR absent, simulated by **zeroing the pre-processed FLAIR channel just before inference** (a paired design) |
| Primary endpoint | Per-patient overall region-wise DSC (mean of WT, TC, ET) |
| Secondary endpoints | Region-specific DSC, label-wise DSC, HD95, **Bland–Altman WT volume bias (mL)** |
| Statistics | Median [Q1–Q3]; paired median differences with **95% bootstrap CI (2,000 patient-level resamples)**; **TOST equivalence, prespecified ±1.5 DSC points** |
| Reporting | CLAIM 2024 checklist |

## 4. Results (external UPenn-GBM, region-wise; r = 0.0 vs r = 0.35)
| Metric | FLAIR present, r = 0 | FLAIR present, r = 0.35 | FLAIR absent, r = 0 | FLAIR absent, r = 0.35 |
|---|---|---|---|---|
| Overall DSC (median [IQR]) | 95.0 [90.3–97.1] | 94.8 [90.0–97.1] | **81.0** [75.1–86.4] | **93.4** [89.1–96.2] |
| WT DSC | 95.5 | 95.6 | **60.4** [45.7–71.9] | **92.6** [88.7–95.2] |
| TC DSC | 96.5 | 96.4 | 94.4 | 96.2 |
| ET DSC | 94.1 | 94.0 | 92.4 | 93.5 |
| Overall HD95 (mm) | 1.61 | 1.55 | — | — |
| WT HD95 (mm) | — | — | **17.24** | **2.45** |
| WT volume bias (mL) | — | — | **−45.6** (95% CI −48.8 to −42.6), LoA −108.0 to 16.8 | **+0.83** (−0.28 to 1.92), LoA −20.8 to 22.5 |

- **Equivalence with FLAIR present:** TOST p < 0.001 for all endpoints, so dropout costs nothing on full data.
- The failure without FLAIR is **localised to edema** (label-wise analysis). **ET and TC are fairly stable**, because they depend mainly on T1-CE.
- r = 0.50 gave consistent results (supplement). Contextual comparison with HD-GLIO is in the supplement.

## 5. Authors' interpretation
- A model trained only on complete inputs **learns to rely on FLAIR** for whole-tumour delineation and underuses T2. Dropout forces it to use the redundant information in the other sequences.
- Their claim is deliberately **narrow**: a practical fix for one prespecified missing-sequence scenario, "**not a universal solution for incomplete or degraded MRI**."

## 6. Limitations the authors state (very relevant to us)
1. Absence was simulated by zeroing an available channel, so the design "**does not capture degraded-yet-present acquisitions, including motion corruption, partial coverage, misregistration, or unusual intensity characteristics**."
2. The external cohort is a single institution (multi-scanner) drawn from the broader BraTS/UPenn public data.
3. Only FLAIR missingness and only baseline GBM. "**Robustness to other missing sequences, combinations of missing and degraded inputs**, postoperative examinations, and follow-up imaging remains unproven."
4. Public reference labels, with no inter-reader analysis.
5. **No comparison with a dedicated 3-sequence model** trained without FLAIR.
6. The HD-GLIO comparison is contextual only.

Their future-work statement: "evaluate the approach under **more realistic missingness and degradation patterns**."

## 7. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-A and the positioning paragraph ("closest prior work"); §III-C (M1 "following [28]'s intervention").
  - `RRD.md` §25 ("closest intervention; M1 design").
  - `implementation.md` (positioning against [28] and [34]).
  - `medical_research.md` §1, §4.3, §5, §6.1, **§6.2**, §7 and §8.
- **Numbers verified against the paper:**
  - ✔ Trained on BraTS 2021 (n = 848), tested on UPenn (n = 403).
  - ✔ Median DSC 94.8% with full data (with dropout; **95.0% without dropout**).
  - ✔ Without FLAIR: 81.0% → 93.4%.
  - ✔ WT volume bias −45.6 mL → 0.83 mL.
- **⚠ Wording to refine in `draft.md` §II-A:**
  - "externally validated on an independent hospital cohort": the cohort is UPenn-GBM, **itself part of the BraTS 2021 collection** but held out by site. "Externally validated on a held-out institutional cohort (UPenn-GBM) excluded from training" is more precise.
  - "at full-data parity of 94.8%": this is the **dropout** model's full-data DSC. The no-dropout model scored 95.0%. Fine as is, but say "≈95% with or without dropout" if a reviewer could misread it.
- **What our paper adds beyond [28]** (state this explicitly, as the draft's positioning paragraph does):
  1. **All four sequences, not just FLAIR.** Our M1 drops every sequence independently with p ∈ [0.10, 0.25]. Theirs drops only FLAIR with r = 0.35 or 0.50. **Note the difference in dropout rate**: our per-sequence p is lower, but the probability that *some* sequence is dropped is higher. Report both.
  2. **Degraded-but-present sequences**: noise, blur/low-res, bias field, ghosting, contrast absent, swaps. These are exactly the cases their limitation #1 says they do not cover.
  3. **Detection of failures** (RQ3). They do no failure detection.
  4. **Degradation augmentation** (M2/M3) in addition to dropout.
- **Methodological lessons to copy:**
  - Their **TOST equivalence with a ±1.5-point margin** is the same idea as our **non-inferiority margin of 1.0 Dice** (draft §IV-D). Cite them to show margins of this size are used in the field.
  - **Bland–Altman volume bias** is a clinically interpretable secondary endpoint. Our protocol already includes signed and absolute volume error, so consider adding a Bland–Altman figure.
  - The **paired design** (same case, sequence zeroed or not) is the same one our degradation benchmark uses.
- **Important for our data planning (`RRD.md` DR-06, overlap hazard):** since 848 + 403 = 1,251, using UPenn-GBM as an external set would mean removing **403 cases (about 32%)** from our BraTS 2021 pool. That is why our docs treat UPenn as "usable only after de-duplication", and this paper shows how large the de-duplication is.
