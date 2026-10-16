# QU-BraTS: MICCAI BraTS 2020 Challenge on Quantifying Uncertainty in Brain Tumor Segmentation — Analysis of Ranking Scores and Benchmarking Results

| | |
|---|---|
| **Our reference no.** | [30] |
| **Authors** | Raghav Mehta, Angelos Filos, Ujjwal Baid, Chiharu Sako, Richard McKinley, Michael Rebsamen, … Spyridon Bakas, Tal Arbel, and the participating teams (large consortium) |
| **Venue** | *Machine Learning for Biomedical Imaging (MELBA)*, 2022:026, pp. 1–54 |
| **Link** | [MELBA](https://www.melba-journal.org/papers/2022:026.html) · [arXiv:2112.10074](https://arxiv.org/abs/2112.10074) · code: [github.com/RagMeh11/QU-BraTS](https://github.com/RagMeh11/QU-BraTS) |
| **Status in our docs** | V-web |
| **What these notes are based on** | Full MELBA PDF (via arXiv) |

---

## 1. In one paragraph

QU-BraTS was the **uncertainty-quantification task** of BraTS 2019 and 2020. Teams submitted a segmentation plus **voxel-wise uncertainty maps (0–100) for WT, TC and ET**. The paper defines and analyses the **QU-BraTS score**: it rewards uncertainty that is low on correct voxels and high on incorrect ones, and penalises marking correct voxels as uncertain, which would only add to clinicians' review burden. It benchmarks **14 teams** from QU-BraTS 2020. Main finding: **ranking on segmentation and ranking on uncertainty differ**. A good segmenter is not necessarily a good uncertainty estimator, so the two are complementary.

## 2. The QU-BraTS score
For each tumour entity (WT, TC, ET) and each uncertainty threshold τ (100 → 0):
1. Voxels with uncertainty ≥ τ are **filtered** (marked uncertain, sent to review).
2. Compute **Dice on the remaining voxels** (should rise as errors are filtered).
3. Compute the **Filtered True Positive ratio**, FTP = (TP₁₀₀ − TP_τ) / TP₁₀₀, and the **Filtered True Negative ratio**, FTN (both should stay low).
4. **Score = [AUC(Dice vs τ) + (1 − AUC(FTP vs τ)) + (1 − AUC(FTN vs τ))] / 3**.

The score is computed per entity and per patient. Teams are ranked BraTS-style (per-case ranks, then a Normalised Ranking Score) with permutation-based significance testing.

## 3. Illustrative 3D U-Net experiment
- **Data:** BraTS 2019 training data (n = 335), split 228 / 57 / 50.
- **Methods compared, all using entropy as the uncertainty measure:** MC-Dropout, Deep Ensemble, Dropout Ensemble, Bootstrap, Dropout Bootstrap, Deterministic (plain softmax).
- **Purpose:** to show how the curves behave across methods.

## 4. Challenge results (QU-BraTS 2020)
- **14 teams**, all of whom also took part in the BraTS 2020 segmentation task (78 teams).
- **Team SCAN** ranked 1st (NRS ≈ 0.14). UmU and DSI Med tied for 2nd (≈ 0.28). QTIM was 3rd (≈ 0.31).
- **Rankings do not match.** UmU and QTIM were both 7th in segmentation but 2nd and 3rd in uncertainty. Three teams tied at 13th in segmentation ranked 2nd, 5th and 6th in uncertainty.
- Rankings also **differ by tumour entity** (WT vs TC vs ET), so each must be evaluated separately.
- An ablation confirms that all three components (Dice-AUC, FTP, FTN) are needed.

## 5. Limitations the authors state
- **Segmentation and uncertainty method are entangled** in team submissions, so uncertainty methods cannot be compared on a fixed segmenter.
- **The score can be gamed.** The winner, SCAN, did well by **never marking positive predictions as uncertain**, which in practice means confident over-segmentation.
- **Dice is unstable on few voxels**, which distorts the curves at low thresholds. The authors suggest precision and recall AUCs instead.
- Each entity is treated as a binary problem, although the task is multi-class.
- **Our observation:** evaluated in-distribution only (BraTS test data). No shift or degradation.

## 6. Key terms
- **Voxel-wise vs case-level uncertainty:** QU-BraTS evaluates **voxel-level** maps. Our RQ3 needs **case-level** signals (one score per patient), as in [33].
- **MC-Dropout:** dropout kept on at test time with multiple stochastic passes.
- **Deep ensemble:** several independently trained models.
- **NRS:** Normalised Ranking Score.

## 7. How our paper uses it
- **Where it is cited:**
  - `draft.md` §II-B: "the BraTS community has run a dedicated challenge on quantifying voxel- and case-level uncertainty [30], finding that segmentation quality and uncertainty quality are not the same skill".
  - `RRD.md` §25 ("uncertainty evaluation").
  - `medical_research.md` §4.3, §5, §6.1, §6.2 and §7 Gap B ("QU-BraTS is in-distribution").
- **Verified:**
  - ✔ "Segmentation quality and uncertainty quality are complementary / not aligned across teams" (Section 5.2.1).
  - ✔ In-distribution only.
  - ✔ 14 teams.
- **⚠ Wording check for `draft.md` §II-B:** the draft says QU-BraTS quantifies "voxel- and **case-level** uncertainty". **The QU-BraTS score evaluates voxel-wise uncertainty maps** (filtering voxels by threshold), aggregated per patient for ranking. It is not a case-level failure-detection task. Suggested wording: "a dedicated challenge on voxel-wise uncertainty for brain tumour segmentation [30]". Then introduce case-level failure detection via [31] and [33].
- **Why it matters for our design:**
  1. It justifies **not assuming** that a better segmenter (e.g., M3) has better-calibrated or more useful uncertainty. Report detection performance separately for each model.
  2. The "**gaming**" limitation is a warning for our detectors too. Risk–coverage (AURC, [33]) is harder to game than threshold-filtered Dice.
  3. Per-entity differences mean we should evaluate failure detection **separately for ET and TC**, which our protocol already does (failure = ET or TC Dice < 0.5).
