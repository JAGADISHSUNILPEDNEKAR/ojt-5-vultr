# The 2024 Brain Tumor Segmentation (BraTS) Challenge: Glioma Segmentation on Post-treatment MRI

| | |
|---|---|
| **Our reference no.** | [52] |
| **Authors** | Maria Correia de Verdier\*, Rachit Saluja\*, Louis Gagnon, Dominic LaBella, Ujjwal Baid, Nourel Hoda Tahon, Martha Foltyn-Dumitru, Jikai Zhang, … Mariam Aboian, Gian Marco Conte, … Jeffrey D. Rudie (large consortium). Our §30 says "authors not verified"; **the first authors are confirmed here from the PDF**. |
| **Venue** | *arXiv:2405.18368*, 2024 (challenge-design paper, **not peer-reviewed**) |
| **Link** | [arXiv](https://arxiv.org/abs/2405.18368) |
| **Status in our docs** | V-web (title); authors unverified (**now verified**) |
| **What these notes are based on** | Full arXiv text |

---

## 1. In one paragraph

BraTS 2024 was **the first BraTS challenge on post-treatment glioma MRI**. It built **the largest expert-annotated post-treatment glioma dataset (about 2,200 cases from 7 academic centres in the USA and Germany)** and asked for four sub-regions:
- **ET:** enhancing tissue.
- **SNFH:** surrounding non-enhancing T2/FLAIR hyperintensity.
- **NETC:** non-enhancing tumour core.
- **RC:** resection cavity, a new label.

Evaluation uses **lesion-wise Dice and HD95**. The authors' motivation: **98.3% of published glioma segmentation studies use pre-operative imaging**, but post-treatment monitoring is where segmentation matters most clinically, and treatment effects (cavities, blood products, radiation changes, gliosis) make the task much harder.

## 2. Data
| Site | Approx. cases |
|---|---|
| Duke | 680 |
| UCSF (including UCSF-LPTDG) | 600 |
| University of Missouri | 400 |
| UC San Diego | 350 |
| Heidelberg University Hospital | 300 |
| University of Michigan | 100 |
| Indiana University | 70 |
| **Total** | **≈ 2,200** |

- **Sequences:** T1, T1-Gd, T2, FLAIR.
- **Pre-processing:** dcm2niix → **HD-BET skull stripping** → affine registration to the **Linear Symmetrical MNI atlas** (CaPTk/Greedy). Some sites used in-house pipelines or FeTS 2.0. **This differs from the SRI24 used in BraTS 2017–2023.**
- **Pre-segmentation:** STAPLE fusion of **5 nnU-Net-based models** (FL-PoST and others, including a proprietary Cortechs.ai model). A **T1-Gd − T1 subtraction image** helped annotators.
- **Annotation:** a clinically approved protocol; annotators refine, board-certified neuroradiologists approve iteratively. **The test data were annotated by two independent annotator/approver sets** to measure inter-rater reliability.

## 3. Label definitions (post-treatment specific)
1. **ET:** thick or nodular enhancement, excluding vessels and **thin linear treatment-related enhancement** along cavities or dura.
2. **NETC:** dark on T1 and T1-Gd (necrosis or cysts), plus T1-bright / T1-Gd-dark regions not explained by a cavity.
3. **SNFH:** all T2/FLAIR abnormality, including **radiation-related change**, gliosis, edema and non-enhancing tumour. Excludes chronic microvascular disease.
4. **RC:** recent or chronic resection cavities. Chronic ones are CSF-like; recent ones may contain air, blood or protein.

## 4. Common automated-segmentation errors
1. Vessels and choroid plexus labelled as ET.
2. **Non-enhancing lesions with intrinsic T1 hyperintensity labelled as ET.**
3. Under-segmentation of subtle SNFH or ET.
4. Microvascular white-matter changes labelled as SNFH.
5. RC confused with NETC.
6. RC extending into ventricles or extra-axial spaces.

## 5. Evaluation
- Synapse platform. **Lesion-wise Dice and lesion-wise HD95** (the BraTS 2023/2024 standard), per region. Containerised submissions.

## 6. How our paper uses it
- **Where it is cited:**
  - `medical_research.md` §20 (future work: "post-treatment scans (BraTS 2024 [52])").
  - `RRD.md` §21 A-07 (author list unverified; **now resolved**).
- **Not cited in `draft.md`.**
- **Uses:**
  1. In the **Limitations / Future work**: our study (like BraTS 2021) covers only **pre-operative** scans, while post-treatment MRI is clinically more important and harder ("98.3% of studies use pre-operative imaging"). This is the citation for that sentence.
  2. **Error 2 (T1-bright non-enhancing tissue labelled as ET)** is the same confusion our **T1 ↔ T1ce swap** condition is designed to provoke. With [41] (blood products confused with ET), it supports the swap condition as clinically meaningful.
- **Update for our docs:** fill in the authors (Correia de Verdier M., Saluja R., … Rudie J. D.) in `medical_research.md` §30 [52], and close `RRD.md` A-07 for [52].
