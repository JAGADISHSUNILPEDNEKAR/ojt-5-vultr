# Better than Average: Spatially-Aware Aggregation of Segmentation Uncertainty Improves Downstream Performance

| | |
|---|---|
| **Our reference no.** | [35] |
| **Authors** | Vanessa Emanuela Guarino\*, Claudia Winklmayr\*, Jannik Franzen\*, Josef Lorenz Rumberger, Manuel Pfeuffer, Sonja Greven, Klaus Maier-Hein, Carsten T. Lüth†, Christoph Karg†, Dagmar Kainmueller† (MDC Berlin; Helmholtz Imaging; Charité; HU Berlin; University of Potsdam; DKFZ; Heidelberg University) |
| **Venue** | *arXiv:2603.29941* (31 Mar 2026). Listed for **CVPR 2026** per the arXiv metadata. |
| **Link** | [arXiv](https://arxiv.org/abs/2603.29941) · library: [github.com/Kainmueller-Lab/aggrigator](https://github.com/Kainmueller-Lab/aggrigator) |
| **Status in our docs** | V-web. "Does not verifiably use BraTS; cited only for the aggregation method." |
| **What these notes are based on** | Full arXiv v1 text |

---

## 1. In one paragraph

Segmentation uncertainty is produced per pixel, but OoD detection and failure detection need **one score per image**. The default is the **global average (AVG)**. This paper systematically studies **aggregation strategies (AggS)**:

1. A formal analysis of the properties and pitfalls of common aggregators: AVG ignores spatial structure, some aggregators are not proportion-invariant, and threshold-based averaging is non-monotonic.
2. **New spatially-aware aggregators** based on Moran's I (spatial autocorrelation), Shannon entropy and edge density of the uncertainty map.
3. **A meta-aggregator (GMM-All)** that fits a Gaussian mixture model to a vector of aggregator outputs on in-distribution data and scores new images by negative log-likelihood.

Across **10 datasets**:
- **AVG ranks among the worst** for both OoD and failure detection.
- **Spatial and prediction-based aggregators do better.**
- The best single aggregator **depends on the dataset**, so the meta-aggregator is a robust default.

## 2. Set-up
- **Uncertainty source:** mainly **MC-dropout**, replicated with max-softmax probability, **deep ensembles** and **test-time augmentation** with consistent trends. Uncertainty maps normalised to [0, 1].
- **Datasets (10 settings):**
  - Synthetic histopathology (Arctique) and Lizard nuclei (centre shift).
  - **LIDC lung nodules (CT, texture and malignancy shifts)**.
  - Worms/microorganisms (microscopy).
  - GTA → Cityscapes street scenes.
  - Weeds/crops (multispectral).
  - Semantic and instance segmentation. **No brain MRI or BraTS.**
- **Aggregators:**
  - Pixel-wise: AVG, quantile/threshold variants.
  - Class- and boundary-based: class-average, boundary-class-average (BCA).
  - Prediction-based: e.g., QFR, with object-size-independent thresholds.
  - Spatial: Moran's I, entropy, edge density.
  - Meta: GMM-Spa, GMM-Int, **GMM-All**.
- **Failure detection metric:** selective risk–coverage with risk = **1 − Dice**, scored by **E-AURC** (excess AURC, i.e., ranking quality relative to the optimum), because the model is fixed and only aggregators are compared. Bootstrapped (500×) with Wilcoxon tests.

## 3. Results
- **AVG is among the lowest-ranked aggregators** for OoD and failure detection. It **underestimates uncertainty on fully misclassified samples**.
- **Failure detection:** prediction-based **QFR** is best overall (significant, p < 0.001), followed by BCA and the GMM meta-aggregators (p < 0.05).
- On the Lizard dataset, segmentation "**suffers from silent failures, i.e. samples confidently misclassified**". The GMM aggregators reduce this.
- OoD-detection and failure-detection rankings can **invert** for the same aggregator, which again shows the **two tasks are different** (as [33] found).
- GMM-All beats its ablations, so combining intensity and spatial features helps.

## 4. Limitations
- The meta-aggregator needs a **sufficiently large, representative in-distribution set** to fit the GMM, and assumes the features follow a suitable distribution.
- **No BraTS or brain MRI datasets.** LIDC is the only 3D medical-volume task.

## 5. How our paper uses it
- **Where it is cited:** `medical_research.md` §5 ("latest: … spatial aggregation (2026) [35]") and §30 ("Does not verifiably use BraTS; cited only for the aggregation method"). ✔ Verified: no BraTS.
- **Not cited in `draft.md` or `RRD.md`.**
- **Relevance:** together with [31] and [33], it gives **three independent papers showing that mean (global-average) aggregation of voxel uncertainty is a poor case-level failure detector**. That is directly relevant to our entropy signal (1). Suggested use in §III-E: "Global averaging of voxel uncertainty is known to be a weak case-level detector [31], [33], [35]; we therefore aggregate within the predicted tumour [32] and compare against disagreement-based signals [33]."
- **Also useful:** the term "**silent failures, i.e. samples confidently misclassified**" appears here as well. Together with [33] and [34], that shows the term is established.
- **Caution:** it is a CVPR-style general computer-vision paper, not medical-segmentation-specific. Cite it only for aggregation and terminology.
