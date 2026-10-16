# The Brain Tumor Segmentation (BraTS) Challenge 2023: Brain MR Image Synthesis for Tumor Segmentation (BraSyn)

| | |
|---|---|
| **Our reference no.** | [26] |
| **Authors** | Hongwei Bran Li, Gian Marco Conte, Qingqiao Hu, Syed Muhammad Anwar, Florian Kofler, Ivan Ezhov, Koen Van Leemput, … Spyridon Bakas, Marius George Linguraru, Bjoern Menze, Juan Eugenio Iglesias, Benedikt Wiestler (large consortium) |
| **Venue** | *arXiv:2305.09011*, 2023 (v6, Nov 2024); challenge-design paper, **not peer-reviewed** |
| **Link** | [arXiv](https://arxiv.org/abs/2305.09011) · [PubMed 37608932](https://pubmed.ncbi.nlm.nih.gov/37608932/) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full arXiv v6 text |

---

## 1. In one paragraph

BraSyn is the **BraTS 2023 image-synthesis challenge**. Teams must **generate a missing MRI sequence** (one of T1, T1Gd, T2 or FLAIR, randomly removed per case at validation and test time) from the other three, so that standard 4-sequence BraTS segmentation pipelines can still run. Submissions are ranked on **SSIM** (inside the tumour and in healthy brain) and on the **Dice** of a fixed downstream segmenter (the FeTS model) applied to the completed set. The data is BraTS 2021. This paper describes the design only; it contains no results.

## 2. Motivation (quotable)
- "Some sequences are often missing in clinical practice due to **time constraints or image artifacts, such as patient motion**." Also: "Some sequences, especially FLAIR and T1, are often missing from routine MRI examinations."
- Technical challenges the authors list:
  1. **Different resolutions per sequence:** "FLAIR images tend to be acquired using 2D sequences, leading to **anisotropic resolution**."
  2. "**Motion artifacts** may be present in some of the sequences."
  3. "MRI **bias fields** may differ in their local impact on the different image modalities, leading to spatially inconstant artifacts."
  4. "A general **domain shift** between the training and test sets … can be expected in almost any large and multi-institutional dataset."

## 3. Design
| Item | Detail |
|---|---|
| Data | BraTS 2021 (RSNA-ASNR-MICCAI), multi-institutional, organiser pre-processing (SRI24, 1 mm³, skull-stripped). Labels NCR = 1, ED = 2, ET = 4. |
| Training | All 4 modalities + labels |
| Validation / test | **One modality randomly dropped** per case; labels hidden |
| Metrics | SSIM (tumour region), SSIM (healthy region), and Dice for 3 tumour regions from the **FeTS** segmenter on the completed set: 5 ranking metrics |
| Ranking | Equally weighted rank-sum per test case |
| Extra data | Public healthy-brain scans allowed, if declared |

## 4. Limitations
- A design paper, so there are no results here. The challenge outcome appears in later publications.
- Only **one** missing sequence per case, and only **absent** sequences.

## 5. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-A: "… with synthesis of a missing sequence from the others as a further alternative [26]".
  - `RRD.md` §25.
  - `medical_research.md` §5 (category 9) and §7 (existing attempts for Gap A).
- **Why it matters more than one line suggests:** the BraTS organisers themselves list **motion artifacts, per-sequence bias fields and anisotropic (2D) FLAIR resolution** as real-world problems with clinical MRI. **These are exactly three of our degradation families**: ghosting, bias field and blur/low-resolution (Table I). Use these quotes in **draft §III-B** to justify the choice of degradation families as clinically motivated rather than arbitrary.
- **Contrast with our work:** BraSyn assumes the problem sequence is known to be *missing* and must be *synthesised*. Our paper asks what happens when the problem sequence is *present but degraded*, and whether we can tell.
