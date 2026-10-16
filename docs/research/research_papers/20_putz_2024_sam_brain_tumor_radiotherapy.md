# The Segment Anything foundation model achieves favorable brain tumor auto-segmentation accuracy in MRI to support radiotherapy treatment planning

| | |
|---|---|
| **Our reference no.** | [20] |
| **Authors** | Florian Putz, Johanna Grigo, Thomas Weissmann, Philipp Schubert, Daniel Höfler, Ahmed Gomaa, Hassen Ben Tkhayat, Amr Hagag, Sebastian Lettmaier, Benjamin Frey, Udo S. Gaipl, Luitpold V. Distel, Sabine Semrau, Christoph Bert, Rainer Fietkau, Yixing Huang (Radiation Oncology, Universitätsklinikum Erlangen / FAU) |
| **Venue** | *Strahlentherapie und Onkologie*, 2024, DOI 10.1007/s00066-024-02313-8 |
| **Link** | [Springer](https://link.springer.com/article/10.1007/s00066-024-02313-8) · [PubMed 39503868](https://pubmed.ncbi.nlm.nih.gov/39503868/) · preprint [arXiv:2304.07875](https://arxiv.org/abs/2304.07875) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full text of the **arXiv preprint** (2023). The published journal version may differ in details. |

---

## 1. In one paragraph

This was one of the first evaluations of Meta's **Segment Anything (SA/SAM, ViT-H)** on brain-tumour MRI, done **zero-shot** with no fine-tuning. On **BraTS 2020 training data (369 cases, 16,744 axial slices)**, SAM segmented the **tumour core on T1ce only**, slice by slice. Up to **9 point prompts per slice** were placed **automatically from the ground truth**, simulating an ideal expert. With the best of SAM's three candidate masks per slice (the "oracle" mask), stacked 2D masks gave a **3D tumour-core Dice of 0.872**. Combining axial, sagittal and coronal stacks by majority vote raised it to **0.919**. These numbers measure an **interactive, oracle-prompted task**, not automatic segmentation.

## 2. Set-up
- **Data:** BraTS 2020 training set, 369 cases (259 HGG, 110 LGG). Only slices containing tumour core were evaluated.
- **Input:** a single sequence (**T1ce**), intensities scaled to 0–255 and replicated to 3 channels.
- **Model:** SAM v1.0 with ViT-H weights, run on an RTX A6000.
- **Prompting protocol (simulated):**
  1. The first point goes at the tumour centre (maximum of the distance transform).
  2. Each later point goes at the centre of the largest error region: a foreground point if the ground truth exceeds the prediction, otherwise a background point.
  3. At most 9 points per slice.
- **Two mask choices:**
  - **Oracle mask:** the best of SAM's 3 outputs by *true* IoU.
  - **Suggested mask:** the output SAM itself rates highest by *predicted* IoU.
- **Also tested:** cropping to the 3D tumour extent + 2 cm, and box prompts.
- **Statistics:** Wilcoxon signed-rank and rank-sum tests; maximally selected rank statistics for the threshold on tumour area.

## 3. Results
| Metric | Value |
|---|---|
| Mean best IoU per slice (oracle, full slices) | **0.762** (IQR 0.713–0.917) |
| HGG vs LGG | **0.789 vs 0.668** (p < 0.001) |
| Points needed for the best mask | 6.6 on average (IQR 5–9) |
| Single-point IoU (oracle) | 0.586 overall; 0.640 HGG, 0.397 LGG |
| Slices with tumour area ≥ 300 mm² vs < 300 mm² | **0.841 vs 0.537** |
| Cropped to the tumour | 0.759 (cropping slightly *worse*) |
| **Suggested mask (SAM's own confidence)** | **0.572**, and it did not improve with more points |
| 3D tumour-core Dice, axial stack | **0.872** (IQR 0.843–0.941) |
| 3D tumour-core Dice, 3 orientations combined | **0.919** (IQR 0.903–0.956) |

- **Common errors:** segmenting the whole head or brain outline (prompt ambiguity), and poor results on peripheral slices with little tumour.
- The authors compare these numbers with the BraTS 2020 winner's validation TC Dice (0.8506, [7]) but explicitly state the two "**must not be directly compared**": the tasks and datasets differ.

## 4. Limitations
- Prompts are **simulated from the ground truth** (oracle), so this is an upper bound for an interactive workflow.
- Tumour core only, on T1ce only. No edema/WT and no ET separately.
- The training set was used as the test set (zero-shot, so there is no leakage, but there is no external cohort).
- **SAM's own mask-quality estimate is unreliable on medical images.** The suggested mask is far worse than the oracle.

## 5. How our paper uses it
- **Where it is cited:**
  - `medical_research.md` §4.1: "Putz et al. [20] report TC Dice 0.872 from stacked 2D point-prompted masks, and 0.919 combining three orientations; that is an interactive task, not automatic segmentation" ✔ verified.
  - §5 (categories 7 and 15).
  - §6.1 (row: BraTS 2020 (369), T1ce, "Interactive, oracle prompts").
- **Not cited in `draft.md` or `RRD.md`.**
- **A point we may use in the failure-detection discussion:** SAM's **self-predicted IoU (0.572) was much worse at picking the right mask than the oracle (0.762)**. This is a concrete example that **a model's own confidence output is not a reliable quality signal** under domain shift (photos → MRI). It supports the motivation for evaluating confidence-based detectors carefully (RQ3), together with [32] (over-confidence) and [34] (flat single-model confidence under corruption).
- **Caution:** never put 0.872 / 0.919 in a table next to automatic segmentation Dice.
