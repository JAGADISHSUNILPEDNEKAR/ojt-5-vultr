# Federated learning enables big data for rare cancer boundary detection

| | |
|---|---|
| **Our reference no.** | [40] |
| **Authors** | Sarthak Pati\*, Ujjwal Baid\*, Brandon Edwards\*, Micah Sheller\*, … Spyridon Bakas (corresponding); a consortium spanning 71 sites (Penn, Intel and many hospitals) |
| **Venue** | *Nature Communications*, vol. 13, 7346, 2022 |
| **DOI / link** | [10.1038/s41467-022-33407-5](https://doi.org/10.1038/s41467-022-33407-5) · [PMC9722782](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9722782/) · preprint [arXiv:2204.10836](https://arxiv.org/abs/2204.10836) |
| **Status in our docs** | V-web (DOI V-known) |
| **What these notes are based on** | Full text of the **arXiv preprint**. **The numbers in its Results section differ from its abstract** (see §4). Check the published Nature Communications version before quoting percentages. |

---

## 1. In one paragraph

This was **the largest real-world federated learning (FL) study** of its time. **71 institutions on 6 continents** trained a glioblastoma sub-region segmentation model (ET, TC, WT) on **25,256 MRI scans from 6,314 patients** without sharing data. Only model updates went to a central aggregation server at Penn. The FL **"final consensus model"** was compared with the **"public initial model"** (trained on public data only) on each site's local validation data and on **out-of-sample sites that never took part in training**. The consensus model was much better, which shows that **a model trained on limited public data generalises poorly to real multi-site clinical data**, and that data scale and diversity drive generalisation.

## 2. Data and design
| Item | Detail |
|---|---|
| Disease | Adult-type diffuse glioma with glioblastoma radiological features |
| Sequences | T1, T1Gd, T2, T2-FLAIR (2D and 3D acquisitions allowed; T1-FLAIR excluded) |
| Collaborating sites | 55 sites, 6,083 cases; vendors Siemens, GE, Philips, Hitachi, Toshiba; 1 T to 3 T; ages 7–94 |
| Training sites | 49 sites, 5,493 cases, split 4:1 at each site into train and local validation |
| **Out-of-sample sites** | **6 sites (590 cases)**, never used in training, including **ACR/RTOG 0825 trial data** (362 cases). A centralised subset of 332 cases was also assembled. |
| Public initial model | Trained on **231 cases from 16 sites** (public data); used to initialise the federation |
| Total | 71 sites, 6,314 cases (including the public-data node) |
| Pre-processing | **Harmonised BraTS pre-processing pipeline** run locally at every site (via the FeTS software) |
| Model | **3D residual U-Net**, 30 base filters, Adam (lr 5e-5), **generalised Dice loss on the "mirrored" complement**, sigmoid outputs for ET, TC, WT |
| FL protocol | Each round: one local epoch per site → server averages parameters (on trusted-execution hardware) → redistributes. **73 federated rounds**; no meaningful change after round 42. |

## 3. Results

### Abstract (headline numbers)
"**33% improvement over a publicly trained model to delineate the surgically targetable tumor, and 23% improvement over the tumor's entire extent.**"

### Results section of the arXiv preprint
- **Public initial model on sites' local validation data:** mean DSC **ET 0.63, TC 0.62, WT 0.75** (overall 0.66).
- **Consensus vs public model, local validation:** **+27% ET, +33% TC, +16% WT** (all p < 1e-21).
- **Consensus vs public model, complete out-of-sample data:** **+15% ET, +27% TC, +16% WT** (p < 1e-5).
- The only difference between the two models is the extra data the consensus model learned from.

## 4. ⚠ Inconsistency to check
- In the arXiv preprint, the **abstract (33% / 23%)** does not match the Results section (local validation +33% TC / +16% WT; out-of-sample +27% TC / +16% WT).
- The "23%" for whole tumour does not appear in the preprint's Results.
- The published Nature Communications version may have updated numbers. **Verify the exact percentages against the published article** before quoting them, and say whether they refer to local validation or out-of-sample data.
- These are **relative** improvements over a **weak initial model** (DSC about 0.62–0.75, trained on only 231 cases). They do not mean a state-of-the-art BraTS model loses 33% at new sites.

## 5. Limitations (our reading; the paper focuses on feasibility)
- The comparison is against a weak public baseline trained on 231 cases.
- No comparison with a centrally trained model on the same 6,314 cases (earlier simulated work by the same group showed FL is close to central training).
- Out-of-sample sites were chosen by availability, not at random.

## 6. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-C: "a model trained on public data alone underperformed a federated model trained across 71 sites by 33% (surgically targetable core) and 23% (whole tumor extent) on real multi-site data".
  - `RRD.md` §25 ("generalization gap; worst-case reporting").
  - `medical_research.md` §4.2, §5, §6.1 and §6.2 ("the strongest evidence for a generalization gap").
- **⚠ Suggested rewording for `draft.md` §II-C** (to survive a careful reviewer):
  > "In the largest federated study to date (71 sites, 6,314 patients), a consensus model trained on multi-site data improved over an initial model trained on limited public data by up to 33% (tumour core) on the participating sites and up to 27% on held-out out-of-sample sites [40]."

  Re-check the numbers against the published version first.
- **What it supports:** models trained on limited, homogeneous data generalise poorly to heterogeneous clinical data, which motivates external validation (our BraTS-Africa set). It also shows that the **BraTS pre-processing pipeline can be applied at new sites**, so external data can be put into BraTS format, as BraTS-Africa is.
