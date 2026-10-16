# Understanding metric-related pitfalls in image analysis validation

| | |
|---|---|
| **Our reference no.** | [38] |
| **Authors** | Annika Reinke\*, Minu D. Tizabi\*, Michael Baumgartner, Matthias Eisenmann, … Lena Maier-Hein (consortium of 62 experts; DKFZ-led). Companion to Metrics Reloaded ([37]). |
| **Venue** | *Nature Methods*, vol. 21, pp. 182–194, 2024 |
| **DOI / link** | [10.1038/s41592-023-02150-0](https://doi.org/10.1038/s41592-023-02150-0) · [arXiv:2302.01790](https://arxiv.org/abs/2302.01790) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Main text of the arXiv version (the supplementary notes with figure-level examples were not read in full) |

---

## 1. In one paragraph

This is the **sister paper of Metrics Reloaded** ([37]). Where [37] says *which metrics to choose*, this paper catalogues **what can go wrong** with validation metrics. It was built from a Delphi process with 62 experts plus community feedback, and organises pitfalls into a **domain-agnostic taxonomy** with illustrated examples. Supporting evidence:
- Many challenges choose metrics by **habit**: 24% of 138 ISBI/MICCAI/MIDL challenges (2018–2022) did so.
- Information about metric pitfalls is **scattered and inaccessible**.
- A wrongly defined "mean Average Precision" spread through the cell-segmentation literature.

## 2. The taxonomy
| Category | Examples relevant to segmentation |
|---|---|
| **[P1] Wrong problem category** | Using segmentation metrics for a detection problem. Pixel Dice can **rank a prediction that finds 1 of 3 lesions above one that finds all 3** (Fig. 3). |
| **[P2.1] Ignoring the domain interest** | Dice is **boundary-unaware**: two predictions with very different boundaries can have identical Dice. |
| **[P2.2] Ignoring target-structure properties** | **Small structures** make Dice unstable; disconnected structures; high size variability |
| **[P2.3] Ignoring data-set properties** | Class imbalance (accuracy and balanced accuracy can look good despite many FPs); **small test sets make ECE biased** (a perfectly calibrated model still shows ECE > 0 at small n); **a single mislabelled voxel can blow up the Hausdorff distance**, which is why HD95 exists; **empty references** cause division by zero |
| **[P2.4] Ignoring algorithm-output properties** | **Empty predictions** (division by zero); overlapping predictions; missing class scores |
| **[P3.1] Inadequate implementation** | **Implementations of the same metric differ.** Boundary extraction for surface distances is not standardised (LiTS vs DeepMind surface-distance), which matters most for HD. Tie handling in AP and AUROC also differs. |
| **[P3.2] Inadequate aggregation** | **Pooling Dice over all voxels in the dataset** (e.g., the TorchMetrics default) hides failures on small structures. **Ignoring hierarchical structure** (several images per patient, several sites). |
| **[P3.3] Inadequate ranking** | Using mathematically related metrics together (Dice and IoU); synonyms (sensitivity = recall); **rankings are unstable** to the aggregation operator, the dataset and the ranking method |
| **[P3.4] Inadequate reporting** | Box plots without raw data points; **reporting only the best run** instead of variability across runs; **no SDs or CIs**; non-determinism even with fixed seeds |
| **[P3.5] Inadequate interpretation** | Tiny metric differences that are irrelevant in practice but change ranks; metrics without achievable bounds |

## 3. How our paper uses it
- **Where it is cited:**
  - `RRD.md` §25 ("metric choices (EV)").
  - `medical_research.md` §5, §6.2 ("metric selection and pitfalls, including empty references and HD95 edge cases") and §7 Gap C.
- **Verified:** ✔ The paper explicitly covers empty references and empty predictions (division by zero), Hausdorff sensitivity to outliers (with HD95 as the mitigation), small structures, aggregation and reporting.
- **Every pitfall maps onto a decision in our protocol** (good material for one sentence plus a citation in §IV-C):

| Pitfall | Our protocol |
|---|---|
| P2.3/P2.4 empty reference or prediction | Explicit HD95 convention: 374 for a false positive against an empty reference, 0 for both empty ([51]); no-ET cases handled in the failure definition |
| P2.3 HD sensitivity | HD95, not max HD; also report medians |
| P3.1 inconsistent implementation | **One evaluation script, unit-tested on synthetic volumes**. Note that our repository currently has **two disagreeing HD95 implementations** (`medical_research.md` §3.3), which is exactly this pitfall. |
| P3.2 aggregation | Case is the unit; never pool voxels; per-region results |
| P3.4 reporting | 3 seeds (mean ± SD), bootstrap CIs, per-case CSVs; jittered dots on box plots |
| P2.3 small-sample ECE bias | **Use the same number of cases when comparing ECE across models, and caveat ECE on the smaller external set** |
| P1 wrong problem category | **Lesion-wise metrics** ([51]) cover the detection aspect, since BraTS tumours can be multifocal |

- **Suggested citation sentence:** "Metric choice and implementation follow Metrics Reloaded [37] and avoid the pitfalls catalogued in [38] (empty references, outlier-sensitive distances, pooled aggregation)."
