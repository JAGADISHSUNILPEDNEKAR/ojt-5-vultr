# The Brain Tumor Segmentation (BraTS) Challenge 2023: Glioma Segmentation in Sub-Saharan Africa Patient Population (BraTS-Africa)

| | |
|---|---|
| **Our reference no.** | [42] (our **planned external validation cohort**) |
| **Authors** | Maruf Adewole, Jeffrey D. Rudie, Anu Gbdamosi (spelling as printed), Oluyemisi Toyobo, Confidence Raymond, Dong Zhang, Olubukola Omidiji, Rachel Akinola, Mohammad Abba Suwaid, Adaobi Emegoakor, Nancy Ojo, … Ujjwal Baid, Spyridon Bakas, Farouk Dako, Abiodun Fatade, Udunna C. Anazodo (MAI Lab Lagos; University of Lagos; Crestview Radiology; Lagos University Teaching Hospital; UCSD; Penn; and the CAMERA network). Our §30 says "author lists not verified"; **the list is verified here against the arXiv PDF**. |
| **Venue** | *arXiv:2305.19369*, 2023 (challenge-design paper, **not peer-reviewed**). **Dataset paper:** *Radiology: AI*, DOI 10.1148/ryai.240528. **Challenge results:** *Neuro-Oncology Advances*. |
| **Link** | [arXiv](https://arxiv.org/abs/2305.19369) · [PMC10312814](https://ncbi.nlm.nih.gov/pmc/articles/PMC10312814) · [Radiology: AI dataset paper](https://pubs.rsna.org/doi/abs/10.1148/ryai.240528) · [Neuro-Oncology Advances results](https://academic.oup.com/noa/article/8/1/vdag082/8667669) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full text of the **arXiv challenge-design paper** only. **The Radiology: AI dataset paper and the Neuro-Oncology Advances results paper were not read here.** Case counts and per-team results come from those papers. |

---

## 1. In one paragraph

BraTS-Africa 2023 is the **first BraTS challenge with glioma MRI from Sub-Saharan Africa (SSA)**. It was organised with the CAMERA consortium (Consortium for Advancement of MRI Education and Research in Africa) and funded by the Lacuna Fund. The motivation:
- Glioma death rates in SSA rose by about 25% between 1990 and 2016, while they fell 10–30% in the Global North.
- It is unclear whether BraTS-trained methods work on SSA data, which comes largely from **lower-quality (often low-field) MRI with poor contrast and resolution**, with **late presentation** (larger, advanced tumours) and possibly different disease characteristics (e.g., suspected higher rates of gliomatosis cerebri).

The data are **pre-operative routine clinical scans** from multiple African institutions, **pre-processed with exactly the BraTS pipeline** and labelled with the BraTS 2023 protocol.

## 2. Data and pre-processing
- **Content:** retrospective pre-operative glioma mpMRI (T1, T1Gd, T2, T2-FLAIR), standard clinical protocols, multiple institutions and scanners. "Vastly heterogeneous image quality."
- **Splits:** **70% training / 10% validation / 20% testing.** Validation and test labels are withheld. (This design paper gives no absolute counts; see the dataset paper.)
- **Pre-processing (identical to BraTS 2017–2022):** DICOM → NIfTI → co-registration to **SRI24** → **1 mm³** → DL-based skull stripping (CaPTk/FeTS tools).
- **Figure 1:** an SSA case shows clearly **lower resolution, especially in the sagittal plane**, compared with a BraTS 2021 case. That is the anisotropic, thick-slice signature.
- **Supplementary data allowed:** teams may use other data but must also report BraTS-data-only results.

## 3. Annotation protocol (BraTS 2023 three-label system)
- **Initial labels from an nnU-Net trained on BraTS 2021** (and the FeTS fused pipeline), then manual refinement by volunteer radiology experts in ITK-SNAP. A **T1Gd − T1 subtraction image** was also provided. Two senior board-certified radiologists (≥ 5 years' experience) reviewed iteratively, with final neuroradiologist approval.
- **Labels:**
  1. **ET (enhancing tumour):** visible T1 signal increase post-contrast vs pre-contrast. Excludes vessels and **intrinsic T1 hyperintensity**.
  2. **NETC (non-enhancing tumour core):** necrosis, cysts, calcification, **and intrinsic T1 hyperintensity such as haemorrhage**.
  3. **SNFH (surrounding non-enhancing FLAIR hyperintensity):** the FLAIR abnormality around the core. Excludes infarcts and microvascular changes.
- **Common automated errors:**
  1. ET extending into vessels and choroid plexus.
  2. Under- or over-segmented SNFH.
  3. **Haemorrhage segmented as ET.**

## 4. Evaluation
- **Metrics:** DSC, **HD95**, sensitivity, specificity, precision.
- **Missing results:** worst value (DSC 0; HD = image diagonal).
- **Ranking:** sum of ranks across averaged metrics, with permutation-based ranking uncertainty.
- **Infrastructure:** containerised (MLCube) submissions evaluated through **MedPerf** on each contributing site's data. GaNDLF baseline.

## 5. Limitations (of this paper)
- A design paper: no case counts and no results.
- **Our notes:**
  - The label definitions are the **BraTS 2023 convention** (ET / NETC / SNFH), which differs slightly from BraTS 2021 (ET / NCR / ED). For example, haemorrhage is explicitly NETC.
  - **The initial labels came from a BraTS-2021-trained nnU-Net**, which may bias references towards the behaviour of BraTS-trained models.

## 6. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-C and **§IV-B (external validation cohort)**.
  - `RRD.md` §25 ("external set (DR-05)").
  - `medical_research.md` §1, §5, §6.2, §7 and §12.6.
- **Verified from this paper:**
  - ✔ Lower-quality MRI ("poor image contrast and resolution").
  - ✔ BraTS-identical pre-processing.
  - ✔ Labelled cases with BraTS-style sub-regions.
  - "**Low-field**" is stated in our docs. This design paper says "lower-quality MRI technology", but the specific field strengths should be confirmed from the **Radiology: AI dataset paper** before writing "lower-field-strength" in draft §II-C and §IV-B. **Resolved 2026-10-17:** the dataset paper reports all scans at 1.5 T ([55](55_brats_africa_2025_dataset_paper.md)); the draft now says "1.5 T".
- **⚠ Practical checks before using it as our external set (draft §IV-B):**
  1. **Label mapping:** BraTS 2023 releases use a three-label scheme (NETC, SNFH, ET), and **Amod et al. [43] confirm that BraTS-Africa 2023 uses ET = 3** (NCR = 1, ED = 2), whereas BraTS 2021 uses ET = 4. Our pipeline converts internal 3 → BraTS 4, so a wrong mapping would make ET Dice silently zero. **Unit-test the mapping** on the downloaded files.
  1b. **Size:** per [43], BraTS-Africa 2023 had **95 cases: 60 training (labelled), 15 validation and 20 test (labels withheld)**. Unless a later release adds labels, our external set is about 60 cases.
  2. **Region definitions:** WT = NETC + SNFH + ET; TC = NETC + ET; ET = ET. These are compatible with our WT/TC/ET evaluation.
  3. **Case count and access date:** draft §IV-B still has "[FILL: final case count and access-verification date]". Take the count from the dataset paper or the download.
  4. **Haemorrhage → NETC** in BraTS-Africa but sometimes mislabelled as ET by models. Expect ET false positives, which matter for our ET failure definition.
  5. **Ground-truth initialisation bias:** a BraTS-2021-trained nnU-Net produced the starting labels. Mention it in the Limitations when interpreting external Dice.
