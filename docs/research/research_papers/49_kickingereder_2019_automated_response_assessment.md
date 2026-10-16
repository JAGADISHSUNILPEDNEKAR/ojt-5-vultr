# Automated quantitative tumour response assessment of MRI in neuro-oncology with artificial neural networks: a multicentre, retrospective study

| | |
|---|---|
| **Our reference no.** | [49] |
| **Authors** | Philipp Kickingereder, Fabian Isensee, Irada Tursunova, Jens Petersen, Ulf Neuberger, David Bonekamp, Gianluca Brugnara, Marianne Schell, Tobias Kessler, Martha Foltyn, Inga Harting, Felix Sahm, Marcel Prager, Martha Nowosielski, Antje Wick, Marco Nolden, Alexander Radbruch, Jürgen Debus, Heinz-Peter Schlemmer, Sabine Heiland, Michael Platten, Andreas von Deimling, Martin J. van den Bent, Thierry Gorlia, Wolfgang Wick, Martin Bendszus, Klaus H. Maier-Hein (Heidelberg University Hospital, DKFZ, EORTC and others) |
| **Venue** | *The Lancet Oncology*, vol. 20, no. 5, pp. 728–740, May 2019 |
| **DOI / link** | [10.1016/S1470-2045(19)30098-1](https://doi.org/10.1016/S1470-2045(19)30098-1) · [PubMed 30952559](https://pubmed.ncbi.nlm.nih.gov/30952559/) |
| **Status in our docs** | V-web |
| **What these notes are based on** | **The structured abstract only** (from PubMed / Europe PMC). The full text is behind the Lancet paywall and has no open preprint. Everything below comes from the abstract. |

---

## 1. In one paragraph

The authors built an **artificial neural network (ANN) pipeline** (the precursor of HD-GLIO, from the nnU-Net group) for **fully automated volumetric segmentation of contrast-enhancing (CE) tumour and non-enhancing T2/FLAIR abnormality (NE)** in brain tumours, and used it for **automated quantitative tumour response assessment**. It was trained on Heidelberg data and tested on an independent Heidelberg longitudinal cohort and on the **multicentre EORTC-26101 trial (34 institutions)**. Segmentation was excellent (**median Dice about 0.89–0.93**). Crucially, **ANN-based volumetric time to progression was a better surrogate endpoint for overall survival than central RANO assessment**, and much more reliable than local vs central RANO. That is direct clinical evidence that **automated volumetry matters**.

## 2. Background
- **RANO (Response Assessment in Neuro-Oncology)** relies mainly on **manual 2D measurements** of contrast-enhancing lesions. These are unreliable and do not capture full tumour burden.
- The goal was to replace manual 2D assessment with automated **3D volumetric** quantification.

## 3. Data (from the abstract)
| Cohort | Size | Role |
|---|---|---|
| Heidelberg training | 455 patients (one MRI each), 2009–2017 | Train the ANN |
| Heidelberg test (longitudinal) | 40 patients, 239 MRI scans | Independent test |
| **EORTC-26101 test** (phase 2/3 trial, NCT01290939) | **532 patients, 2,034 MRI scans, 34 institutions** (2011–2015) | Multicentre longitudinal test |
| Heidelberg simulation | 466 patients, 595 scans (2018) | Simulated clinical deployment |

## 4. Results (from the abstract)
| Metric | Value |
|---|---|
| **CE tumour Dice (Heidelberg test)** | median **0.89** (95% CI 0.86–0.90) |
| NE Dice (Heidelberg test) | median **0.93** (0.92–0.94) |
| **CE tumour Dice (EORTC multicentre)** | median **0.91** (0.90–0.92) |
| NE Dice (EORTC) | median **0.93** (0.93–0.94) |
| **Time to progression as a surrogate for overall survival (EORTC)** | **ANN: HR 2.59** (95% CI 1.86–3.60) **vs central RANO: HR 2.07** (1.46–2.92); p < 0.0001 |
| **Reliability of time to progression** | **ANN vs radiologist ground truth: 87% agreement** (266/306) **vs local vs central RANO: 51%** (155/306), a **36% margin**, p < 0.0001 |
| Processing time (simulation) | About 10 minutes per scan |

**Interpretation (authors):** ANN-based assessment enables objective, automated, high-throughput tumour response assessment and "could ultimately serve as a blueprint" for ANNs in radiology. Future work should include **prospective validation within clinical trials**.

## 5. Limitations
- Retrospective design. Prospective trial validation was not done.
- From the abstract alone, robustness to missing or degraded sequences is not reported.

## 6. Key terms
- **RANO:** standard criteria for response and progression in neuro-oncology trials.
- **CE tumour / NE:** contrast-enhancing tumour / non-enhancing T2/FLAIR signal abnormality. These correspond roughly to BraTS ET+NCR (core) and edema.
- **Surrogate endpoint:** a measure (e.g., time to progression) used to predict a clinical outcome (overall survival).

## 7. How our paper uses it
- **Where it is cited:**
  - `draft.md` §I (first sentence): "Automated segmentation … supports treatment planning and longitudinal response assessment [49], [50]."
  - `medical_research.md` §5 (category 14, clinical deployment), §7 Gap B ("ET … drives treatment-response assessment [49][50]") and §15 ("Volume error … clinically used volumetry [28][49]").
- **Verified:** ✔ Automated volumetric response assessment is clinically meaningful. It was a better surrogate for survival than RANO in a multicentre trial.
- **Arguments it supports:**
  1. **Why segmentation reliability matters clinically**: segmentation feeds **volumetric response assessment**, so a silent failure becomes a wrong progression call.
  2. **Why we report volume error** (signed and absolute, in mL): the clinical endpoint here is **volume change over time**, not Dice.
  3. A good model can work across many centres (34 institutions, Dice about 0.91), but this tells us nothing about **degraded sequences**, which is our gap.
- **Caution:** quote only abstract-level facts unless you obtain the full text.
