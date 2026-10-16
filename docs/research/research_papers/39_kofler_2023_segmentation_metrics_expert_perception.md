# Are we using appropriate segmentation metrics? Identifying correlates of human expert perception for CNN training beyond rolling the DICE coefficient

| | |
|---|---|
| **Our reference no.** | [39] |
| **Authors** | Florian Kofler, Ivan Ezhov, Fabian Isensee, Fabian Balsiger, Christoph Berger, Maximilian Koerner, Beatrice Demiray, Julia Rackerseder, Johannes Paetzold, Hongwei Li, Suprosanna Shit, Richard McKinley, Marie Piraud, Spyridon Bakas, Claus Zimmer, Nassir Navab, Jan Kirschke, Benedikt Wiestler, Bjoern Menze (TUM, Helmholtz AI, DKFZ, Bern, UZH, Penn and others) |
| **Venue** | *Machine Learning for Biomedical Imaging (MELBA)*, 2023:002, vol. 2, pp. 27–71 |
| **Link** | [MELBA](https://www.melba-journal.org/papers/2023:002.html) · [arXiv:2103.06205](https://arxiv.org/abs/2103.06205) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full MELBA version (via arXiv) |

---

## 1. In one paragraph

Through **psychophysical rating experiments**, the paper asks how well standard segmentation metrics match **expert radiologists' judgements** of segmentation quality.

- **15 radiologists** blindly rated BraTS 2019 *test-set* segmentations (25 exams × 3 views × 4 conditions = 300 trials each).
- **8 experts** rated ultrasound brain-tissue segmentations.

Findings:
- **Common metrics and losses correlate only weakly to moderately with expert ratings**, and **worst for the clinically most important enhancing-tumour label**.
- **Experts consistently rated CNN segmentations higher than the human reference labels.** That challenges the treatment of reference labels as "ground truth" and of Dice against them as the gold standard.
- Compound losses designed to mimic expert perception did **not** beat a Dice + BCE baseline.

## 2. Experiment 1: BraTS MR rating
- **Data:** BraTS 2019 **test set** (non-public, so no algorithm had trained on it). 3 random exams from each of 8 institutions, plus one control exam with deliberately wrong labels.
- **4 conditions per exam:**
  1. The human reference.
  2. Team zyx (a top BraTS 2019 algorithm).
  3. A **SIMPLE fusion of 7 BraTS algorithms** (BraTS-Toolkit).
  4. A randomly chosen BraTS 2019 submission.
- **Presentation:** centre-of-mass slices in axial, coronal and sagittal views, all four sequences side by side, star rating.
- **Raters:** 15 radiologists from 6 institutions, 10.0 ± 5.1 years' experience.

### Results (mean stars, bias-corrected)
| Condition | Mean rating |
|---|---|
| **SIMPLE fusion** | **4.79** |
| Team zyx | 4.71 |
| **Human reference labels** | **4.47** |
| Random submission | 4.04 |

- **Correlation between metrics and expert rating: low to moderate overall, especially low for ET.** Dice was outperformed by less established metrics.
- The fusion's advantage comes mainly from **fewer bad outliers**, echoing [1].
- Radiologists explained their preference for CNN outputs by **better contour tracing**. Humans lack the diligence to trace voxel-perfect contours.

## 3. Experiments 2–4 (summary)
- **Ultrasound tissue segmentation:** experts again rated algorithmic segmentations above the reference.
- **Loss functions vs expert ratings:** low correlation for ET and TC, moderate for WT. Implementations of "Generalized Dice" vary a lot.
- **Compound losses** were built from complementary loss clusters, with weights from linear mixed models. **No significant improvement over Dice + BCE**, which helps explain why Dice + CE/BCE is such a solid default.

## 4. Limitations the authors state
- Metric–expert correlations depend on reference quality, and the two effects cannot be separated without true ground truth.
- 3D segmentations were judged from 2D views.
- **Poor segmentations were under-represented** (BraTS cases are mostly segmented well). With the full quality range, correlations might be higher.

## 5. How our paper uses it
- **Where it is cited:**
  - `RRD.md` §25 ("volume error rationale").
  - `medical_research.md` §5, §6.2 ("Experts often rate CNN outputs above the reference labels, especially for ET, so Dice alone is an imperfect target. Supports adding volume error and expert-relevant metrics").
- **Verified:**
  - ✔ Experts rated CNN outputs above reference labels.
  - ✔ Dice correlates weakly with expert opinion, worst for ET.
- **⚠ Nuance:** the paper **does not specifically recommend volume error**. It shows that standard overlap metrics are imperfect proxies for expert judgement and that the ET channel matters most clinically. ET volume increase defines progression (RANO). So the volume-error argument is **our inference**, combining [39] (Dice is imperfect) with [49] and [50] (volumetry is the clinical endpoint). Phrase it that way: "Because Dice correlates only moderately with expert judgement, particularly for ET [39], and volumetric change drives response assessment [49], [50], we additionally report volume error."
- **Further uses:**
  1. **Interpreting small Dice differences.** If expert-perceived quality does not track Dice closely, a 1-point Dice change (our non-inferiority margin) is unlikely to be clinically noticeable. This supports the margin.
  2. **Label noise.** The reference is imperfect (see also [3]: single annotator plus approvers). This belongs in the Limitations.
  3. **Loss choice.** Their failure to beat Dice + BCE supports keeping our CE + soft Dice loss fixed.
