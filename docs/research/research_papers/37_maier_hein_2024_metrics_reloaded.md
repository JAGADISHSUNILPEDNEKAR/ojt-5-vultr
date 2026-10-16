# Metrics Reloaded: Recommendations for image analysis validation

| | |
|---|---|
| **Our reference no.** | [37] |
| **Authors** | Lena Maier-Hein\*, Annika Reinke\* (shared first), Patrick Godau, Minu D. Tizabi, … Paul F. Jäger (corresponding); about 70 authors in an international consortium (DKFZ, Imperial, UCL/KCL, Penn, Radboud, Oxford, NIH and others) |
| **Venue** | *Nature Methods*, vol. 21, pp. 195–212, 2024 |
| **DOI / link** | [10.1038/s41592-023-02151-z](https://doi.org/10.1038/s41592-023-02151-z) · [arXiv:2206.01653](https://arxiv.org/abs/2206.01653) (v8, Feb 2024) · [PubMed 38347141](https://pubmed.ncbi.nlm.nih.gov/38347141/) · code: [github.com/Project-MONAI/MetricsReloaded](https://github.com/Project-MONAI/MetricsReloaded) |
| **Status in our docs** | V-web |
| **What these notes are based on** | The main text of arXiv v8 (the full document is over 200 pages with supplements; the main framework and segmentation recommendations were read, not every supplementary cheat sheet) |

---

## 1. In one paragraph

Metrics Reloaded is a **consensus framework** for choosing validation metrics in biomedical image analysis. It was built through a **multi-stage Delphi process** (5 workshops, 9 surveys, 2020–2022). Users first build a **"problem fingerprint"**: a structured description of the task covering the domain interest (boundaries, volume, centre), target-structure properties (size, shape, disconnected parts), data-set properties (class imbalance, **possibility of empty references**, reference noise) and algorithm-output properties. A decision tree then recommends **which metrics to use and how to apply them** (implementation, aggregation, ranking, reporting). It covers image-level classification, semantic segmentation, object detection and instance segmentation, and is implemented in MONAI.

## 2. Three categories of pitfall it addresses
1. **Wrong problem category:** e.g., treating an object-detection problem (find every lesion) as semantic segmentation, which hides missed small objects.
2. **Poor metric selection:** e.g., **DSC on very small structures**.
3. **Poor metric application:** e.g., **ignoring hierarchical data structure** (multiple hospitals, multiple images per patient) when aggregating.

## 3. Recommendations for semantic segmentation (most relevant to us)
- **Compute metrics per image first, then aggregate across images.** Do not pool pixels across the dataset, because pixels within an image are correlated. **Dice equals the pixel-level F1 score.**
- **Overlap metric by default:** DSC or IoU, unless structures are consistently small *and* the reference is noisy. Use an F-score if FP and FN carry different costs.
- **Always complement overlap with a boundary-based metric.** If annotation imprecision should be tolerated, the default is **NSD (Normalised Surface Distance/Dice)**. Otherwise choose between penalising errors by existence or by distance; **HD95**-type metrics penalise by distance.
- **Small test sets:** report **confidence intervals for all metrics**.
- **Empty references** (fingerprint item FP4.6): handle them explicitly in aggregation (Extended Data Table 1). This matters for no-ET cases.
- **Disconnected structures** may call for framing the problem as **instance segmentation or detection** rather than semantic segmentation. This is the logic behind **lesion-wise** metrics (see [51]).
- **Calibration:** if the task needs calibrated scores, add a calibration metric (Brier score, ECE-type) via its own subprocess.
- **Class imbalance:** use prevalence-independent metrics (e.g., balanced accuracy) for classification-type tasks.

## 4. Why it matters
The authors argue that poorly chosen metrics are a major reason why published numbers do not reflect clinical usefulness, and that bad practices propagate between generations of researchers. Challenges, the de facto benchmarks, often use inappropriate metrics.

## 5. How our paper uses it
- **Where it is cited:**
  - `RRD.md` §25 ("metric choices (EV)").
  - `medical_research.md` §5, §6.1, §6.2, §7 Gap C and §9 ("paired tests, bootstrap, ranking stability [37]").
- **Not cited in `draft.md`**, although draft §IV-C makes exactly the choices this paper supports. **Add [37] and [38] to §IV-C:**
  - per-case Dice aggregated over cases ("we never pool voxels across cases" ✔);
  - Dice + HD95 (overlap + boundary) ✔;
  - **explicit empty-reference handling** ✔;
  - lesion-wise metrics for disconnected lesions ✔;
  - **"we do not report specificity or pooled-voxel Dice"** ✔. Both are discouraged for segmentation here (specificity is dominated by background).
- **Possible addition:** Metrics Reloaded's **default boundary metric when annotations are imprecise is NSD**, not HD95. BraTS labels come from a single annotator plus approvers ([3]), so imprecision is real. Consider adding **NSD** (at, e.g., 1 mm tolerance) as a secondary boundary metric. [34] and [10] already report NSD on BraTS.
- **Our case is the unit of analysis**, as the paper recommends (hierarchical data: aggregate per image, then across images).
- **Caution about `medical_research.md` §9**, which credits [37] for "paired tests, bootstrap, ranking stability". Metrics Reloaded mainly covers **metric selection and application**, including CI reporting. For **statistical testing and ranking**, cite the sister paper [38] or dedicated challenge-ranking work, not [37] alone.
