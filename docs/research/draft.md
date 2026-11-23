> **Status of this draft.** This is a rough draft written *before* the Week 5–8 experiments in `implementation.md` have run. Sections I–IV and VI–VII (Introduction, Related Work, Method, Experimental Setup, Discussion, Limitations) are written in near-final prose because they describe the design, not the outcome, and the design is frozen (`prereg_v1.md`). Section V (Results) and the numeric parts of the Abstract and Conclusion are **skeletons with bracketed placeholders** — filling them is Week 7–8 work, not a rewrite. Search `[FILL:` to find every placeholder. Author names, affiliations, and acknowledgments are left as placeholders for you to add (or strip, if the venue is double-blind).

---

# Silent Failures from Degraded MRI Sequences in 3D U-Net Brain Tumor Segmentation: Sensitivity, Robust Training, and Case-Level Detection

*[Author names — remove for double-blind submission]*
*[Affiliation — remove for double-blind submission]*

## Abstract

Brain tumor segmentation networks are trained and evaluated on curated, complete, multi-sequence MRI. In deployment, a single sequence is sometimes not missing but *degraded* — noisy, blurred, motion-corrupted, acquired without contrast, or mislabeled — and unlike a missing file, a degraded sequence produces a plausible-looking mask with no warning. We study this failure mode in a standard 3D U-Net trained on BraTS 2021. Across a 55-condition benchmark of per-sequence degradations, absences, and mislabelings (noise, blur/low-resolution, bias field, motion-like ghosting, missing contrast, and sequence swaps applied one sequence at a time), we measure how whole-tumor (WT), tumor-core (TC), and enhancing-tumor (ET) Dice degrade; test whether sequence-dropout and degradation-augmentation training recovers the loss without reducing clean-data accuracy by more than a pre-registered 1.0-Dice-point margin; and evaluate whether case-level signals — softmax entropy, test-time-augmentation (TTA) disagreement, and small-ensemble disagreement — detect the resulting failures, in-distribution and on an external Sub-Saharan African cohort acquired at 1.5 T (BraTS-Africa). [FILL: one-sentence headline finding, e.g. "We find that T1ce degradations disproportionately harm ET/TC Dice ([X] points at the highest corruption level), that combined dropout-and-degradation training recovers [X]% of the worst-decile loss at a cost of [X] clean-data Dice points, and that ensemble disagreement detects failures with AUROC [X] in-distribution and [X] externally."] We release the degradation benchmark, training configurations, and evaluation protocol.

**Index Terms** — brain tumor segmentation, BraTS, robustness, missing/degraded modalities, uncertainty estimation, failure detection, external validation

---

## I. Introduction

Automated segmentation of glioma sub-regions from multi-sequence MRI — T1, T1-weighted post-contrast (T1ce), T2, and FLAIR — supports treatment planning and longitudinal response assessment [49], [50]. The dominant recipe, a self-configuring CNN U-Net trained on the BraTS challenge data, now reaches Dice scores in the high 0.8s to low 0.9s on curated benchmark splits [6], [7], [8], and the field has largely converged on the view that further architectural changes — attention, transformers, state-space blocks — do not reliably improve on a properly tuned CNN baseline [10], [14].

That convergence has shifted the open problem from *what architecture* to *what happens when the input isn't the curated benchmark input*. A well-studied version of this problem is the **missing** sequence: an acquisition that was never taken, a corrupted DICOM series that gets dropped, a contraindication to contrast. A decade of work — from early hetero-modal fusion [21] through region-aware and transformer-based fusion networks [22], [23] to masked-pretraining and shared-specific feature approaches [24], [25] and, most recently, systematic sequence-dropout training with external validation [28] — has made missing-sequence robustness a mature, near-saturated area. Critically, *missing* is also the easy case operationally: most pipelines, including the one this paper builds on, raise a hard error the moment a required file is absent, so the failure is visible before a clinician ever sees output.

The harder and far less studied case is the sequence that is **present but wrong** — noisy from a low-field scanner, blurred by thick-slice acquisition, ghosted by patient motion, biased by coil inhomogeneity, or simply mislabeled so that a T2 volume is fed into the network as a FLAIR. None of these conditions raise an error. They produce a mask that looks like every other mask the network has ever produced, and the clinician has no signal that anything is wrong. The closest prior work addresses only pieces of this: sequence-dropout training has been externally validated for the specific case of *absent* FLAIR [28], and a controlled study of whole-image synthetic corruption has shown that deep-ensemble disagreement tracks accuracy loss better than single-model confidence does [34] — but that study corrupts the whole image rather than one sequence at a time, does not include sequence swaps or missing-contrast conditions, includes no training-time intervention, and validates only against synthetic shift rather than a real external cohort.

This paper asks three questions about that gap, on a standard 3D U-Net trained on BraTS 2021:

- **RQ1.** When a single MRI sequence is present but degraded or mislabeled, how much does WT/TC/ET segmentation quality fall, and does the pattern differ by which sequence is affected?
- **RQ2.** Does training with sequence dropout, degradation augmentation, or both reduce this loss, without giving up more than a pre-registered margin of clean-data accuracy?
- **RQ3.** Can a cheap, ground-truth-free, case-level signal detect the failures that remain — both on held-out BraTS data and on an external cohort from a different population and scanner base?

Our contributions are: **(C1)** a 55-condition per-sequence degradation, absence, and swap benchmark for BraTS-format glioma segmentation, released with fixed seeds; **(C2)** a controlled comparison of sequence-dropout and degradation-augmentation training, with seed variance and a pre-registered clean-data non-inferiority margin; **(C3)** a failure-detection evaluation of entropy-, TTA-, and ensemble-based signals for ET/TC failures, reported with AUROC, AURC, and selective Dice, in-distribution and on BraTS-Africa [42], [43]; and **(C4)** a reproducible evaluation protocol — a locked test split, a single BraTS-convention metric implementation, and committed per-case results — that we use to re-score and correctly label our own prior, selection-contaminated checkpoint. We deliberately do not propose a new architecture: the evidence that architectural changes do not reliably beat a tuned CNN U-Net [10] is one of the reasons this paper studies evaluation and reliability instead.

---

## II. Related Work

### A. Missing and Degraded MRI Sequences

Robustness to *absent* sequences has been studied since HeMIS's hetero-modal latent averaging [21], through region-aware fusion [22] and transformer-based fusion for arbitrary modality subsets [23], to masked multimodal pretraining [24] and shared/specific feature decomposition [25], with synthesis of a missing sequence from the others as a further alternative [26]. Ruffle et al. [27] evaluated a single nnU-Net-derived model across all 15 possible sequence subsets on BraTS 2021 plus 50 real-world cases, establishing which sequences are necessary for which sub-region — whole-tumor Dice from 0.907 with a single sequence to 0.945 with all four. Most recently, Öchsner et al. [28] showed that targeted sequence-dropout training, externally validated on an independent hospital cohort, recovers most of the accuracy lost when FLAIR is absent (median Dice 93.4% with dropout training vs. 81.0% without, at full-data parity of 94.8%). Taken together, this line of work treats *absence* as the failure mode and leaves *degradation* — a sequence that is present but corrupted or mislabeled — essentially untouched; the one exception is whole-image synthetic corruption studied for its effect on ensemble uncertainty rather than segmentation accuracy per se [34], which we build on directly in Section III.

### B. Uncertainty Estimation and Failure Detection

U-Net segmentation confidence is known to be poorly calibrated [32], and the BraTS community has run a dedicated challenge on quantifying voxel- and case-level uncertainty [30], finding that segmentation quality and uncertainty quality are not the same skill — a model can be a good segmenter and a poor uncertainty estimator, or vice versa. Jungo et al. [31] established the standard toolkit of calibration, error localization, and failure-detection analysis for brain tumor uncertainty. Zenk et al. [33] benchmarked failure-detection methods across five public segmentation datasets and found simple pairwise Dice between ensemble members to be a strong baseline, and argued for risk–coverage (AURC) evaluation over threshold-free AUROC alone — both a methodological basis and the detection baselines we adopt in Section III-E. Shet et al. [34] is the closest prior work to our detection question: under graded synthetic whole-image corruption on BraTS-GoAT, a 3-seed ensemble's disagreement rose 25–33% as accuracy fell, while a single model's softmax confidence stayed flat. Our study differs by operating per-sequence rather than on the whole image, by including sequence swaps and missing-contrast conditions in addition to graded corruption, by pairing detection with a training-time intervention, and by validating on real external data rather than synthetic shift alone.

### C. Domain Generalization and External Validation

Evidence for a real generalization gap in glioma segmentation is strong at scale: Pati et al. [40] showed that a model trained on public data alone underperformed a federated model trained across 71 sites by 33% (surgically targetable core) and 23% (whole tumor extent) on real multi-site data. The Federated Tumor Segmentation (FeTS) benchmark [41] found good average cross-institution generalization but institution-specific worst-case failures. BraTS-Africa [42], [43], [55] provides labeled Sub-Saharan African scans, all acquired at 1.5 T and of lower image quality than the main BraTS collections [55], and shows that models trained on standard BraTS data need fine-tuning to perform well there — the most realistic labeled external cohort available in BraTS format, and the one we use in Section IV-B. Most recently, Kirscher et al. [44] report an nnU-Net trained in-distribution dropping from 0.906 to 0.831 mean regional Dice on the multi-population BraTS-GoAT 2026 validation, with small or fragmented ET the hardest case. This body of work motivates evaluating any detection method beyond the distribution it was tuned on, which RQ3 does directly.

**Positioning.** This paper's contribution is the combination, not any single piece: per-sequence (not whole-image) degradation, including swaps and missing-contrast conditions that neither [28] nor [34] studies; a training-time intervention evaluated jointly with detection, rather than either alone; and validation against a real external cohort rather than synthetic shift. We cite [28] and [34] as the closest prior work throughout and report where our findings agree or disagree with theirs in Section VI.

---

## III. Method

The architecture is unchanged from our prior work and is not a contribution of this paper; we use it as the fixed instrument for the reliability study that follows.

### A. Architecture and Training Recipe (M0)

`UNet3D` is a plain 3D U-Net with no residual connections, attention, or deep supervision: 5 encoder stages (the fifth is the bottleneck) with channel widths [32, 64, 128, 256, 320], 4 decoder stages with skip concatenation, 3×3×3 convolutions (InstanceNorm, LeakyReLU 0.01) in each block, strided 2×2×2 convolutions for downsampling, and transposed 2×2×2 convolutions for upsampling, giving 16× total downsampling from a 128³ input patch to an 8³ bottleneck. It takes 4 input channels (T1, T1ce, T2, FLAIR) and produces a 4-class softmax (background, necrotic core, edema, enhancing tumor), for a total of 18,774,756 parameters. Loss is cross-entropy plus mean foreground soft Dice; optimization is AdamW (lr 1e-4) with polynomial decay; inference uses Gaussian-weighted sliding-window aggregation (128³ patches, 0.5 overlap) followed by per-class connected-component filtering. This recipe and its hyperparameters are held fixed across every model in this paper (M0–M3, Section III-C) [Amended 2026-10-17 (S6, approved by Jagadish Sunil Pednekar, 2026-10-17): with one documented departure. Checkpoints are taken at the final epoch of a fixed budget for every arm, instead of the legacy recipe's best proxy-Dice epoch with early-stopping patience 10. The legacy run never triggered early stopping (`prereg_v1.md` §6.4).]; only the training data and augmentation change.

### B. Per-Sequence Degradation Benchmark

We construct 55 conditions by applying one degradation, at a time, to one MRI sequence at a time (T1, T1ce, T2, or FLAIR), summarized in Table I.

**Table I. Degradation benchmark conditions.**

| Family | Levels | Parameters | Conditions |
|---|---|---|---|
| Absent | 1 | zero-filled | 4 |
| Noise (Gaussian) | 3 | σ = 0.05 / 0.10 / 0.20 × brain SD | 12 |
| Blur / low-resolution | 3 | slice-direction downsample ×2 / ×3 / ×4, then upsample | 12 |
| Bias field | 3 | smooth multiplicative field in [1 − s, 1 + s], s = 0.3 / 0.5 / 0.8 | 12 |
| Motion-like ghosting | 3 | every 4th phase-encoding k-space line attenuated by a = 0.133 / 0.262 / 0.5 | 12 |
| Contrast absent | 1 | T1ce replaced by T1 | 1 |
| Sequence swap | 2 | T2↔FLAIR; T1↔T1ce | 2 |
| **Total** | | | **55** |

Degradations are applied to the raw image, inside the existing brain foreground mask, *before* the pipeline's per-modality z-score normalization and bounding-box crop; background voxels are left exactly at zero so the foreground definition used elsewhere in the pipeline is preserved. Each (case, condition) pair uses a deterministic seed so any degraded volume can be regenerated exactly. The same degradation module is used for training-time augmentation (Section III-C) and inference-time evaluation, so the two never drift apart.

**Severity calibration.** Noise, blur, and bias-field levels are the documented ones; the bias field follows [34]'s ±s swing. The ghosting intensities were calibrated once, before any confirmatory training. The calibration used 20 training-split cases chosen by a fixed hash rule. At each level it takes the median intensity at which ghosting changes the z-scored input, by RMS, as much as noise does at the same level (0.050 / 0.100 / 0.197), which gives 0.133 / 0.262 / 0.5. The families are not equally severe at equal level numbers: bias-field level 1, for example, already changes the input more than noise level 2. The measured RMS change of each condition is therefore reported as a severity covariate, and 'level 3' is never read as one common severity. Before the levels were fixed, a second reviewer who took no part in the calibration visually inspected its quality-control figures. [Registered 2026-11-21 (S7, owner act OA-64); mechanics S7-M and the ±s definition (REG-8) decided 2026-11-12; register entries G1-M3, OA-65.]

### C. Robust Training Arms

Four models share the architecture, loss, optimizer, and epoch budget of Section III-A and differ only in training data:

- **M0** — the baseline recipe, retrained under the locked-split protocol of Section IV-A (this is *not* the original selection-contaminated checkpoint; see Section V-A).
- **M1** — M0 plus sequence dropout: each of the four sequences is independently zero-filled with probability *p* = 0.2 per training sample, redrawn if all four would be dropped, and never at validation or test, following [28]'s intervention. [Approved 2026-10-17 (S4).]
- **M2** — M0 plus degradation augmentation: with probability 0.5 per training sample, exactly one graded degradation of Table I (noise, blur, bias field, or ghosting), with family, level, and sequence each drawn uniformly. [Registered 2026-11-21 (S10a, decided 2026-11-12).]
- **M3** — M0 plus sequence dropout *and* degradation augmentation, including swap and contrast-absent augmentation. Each training sample receives at most one corruption: with probability 0.5 a graded degradation, with probability 3/32 one of the two swaps or contrast-absent, and otherwise none. Sequence dropout (*p* = 0.2) is then drawn independently. Each draw takes fresh randomness, and a graded degradation is applied to the raw image exactly as at test time. [Registered 2026-11-21 (S10a, REG-9, REG-10, M3-SAMPLER; decided 2026-11-12).] M3 is the primary intervention; M3 vs. M0 tests RQ2, and M3 vs. M1 isolates whether degradation augmentation adds anything beyond dropout alone.

M0 and M3 are each trained with three seeds (0, 1, 2) and M1 with one (seed 0), each for 30 epochs, taking the final-epoch checkpoint [Approved 2026-10-30 (REG-1, REG-2)]. M2 (seed 0) is trained only if a pre-specified budget rule shows that it fits the study's GPU allowance. The rule is applied after M3's timing pilot and before any hold-out access. If M2 does not fit, it is not trained, and Section V says so. [Pre-specified 2026-11-21 (DD-12); FILL: M2 trained or not.]

### D. Baselines

No external baseline is trained in this study. The design originally named nnU-Net's 3d_fullres configuration (B1) [6] as a comparator, together with a region-based variant of M0 (B2) [7] and, optionally, Swin UNETR (B3) [14]. B1 was removed before any confirmatory arm was trained, for three reasons: no hypothesis depends on it, its cost does not fit the study's single-account GPU allowance, and it would need its own pipeline. B2 and B3 were never in the funded run list. This is a recorded deviation from the research design (Section VII). The study's claims are comparative, within one fixed architecture; it makes no claim about absolute performance against the field's standard. [Decided 2026-11-21 (DD-12, Q7a); recorded deviation.]

### E. Case-Level Failure Detection Signals

We implement four signals, none of which uses ground truth. All are computed for the scored model, M0 seed 0, on the clean condition and the 23 primary degraded conditions. (1) **Entropy:** the mean voxel entropy of the identity pass's softmax inside the predicted whole tumor, with no boundary band; when the predicted whole tumor is empty, the mean inside the brain mask. (2) **TTA disagreement:** one minus the mean pairwise Dice among test-time-augmentation predictions, per region, aggregated by the maximum over ET and TC. The passes are the fixed set {identity, sagittal flip} × {none, γ 0.8, γ 1.25, +0.1 shift}; each pass's softmax is flipped back before the argmax. (3) **Ensemble disagreement:** the same statistic over the identity predictions of M0 seeds 0, 1, and 2. It is a signal only; no ensemble segmentation is formed. (4) **TC-volume variation** (secondary): the coefficient of variation of the predicted TC volume across the TTA passes. The maximum over ET and TC matches the failure definition. A case is a failure if its ET or TC Dice falls below 0.5, with 0.3 and 0.7 reported as sensitivity checks. For a reference with no ET, any ET prediction surviving connected-component filtering counts as an ET failure, since ET Dice is undefined there. Any detector threshold is fit on the validation split only. [Approved 2026-10-17 (S1, S5); signals as decided 2026-11-21 (DD-12, Set A; register entries pending, G1-EVAL-A). FILL: TTA pass count. Before any hold-out access, a pre-specified budget rule fixes, from timing measured on validation cases only, whether all 8 passes are used or the 4-pass subset {identity, sagittal flip} × {none, γ 0.8}.]

---

## IV. Experimental Setup

### A. Data and Locked Split

We use the BraTS 2021 Task 1 training release: 1,251 cases, each with T1, T1ce, T2, FLAIR, and a segmentation label, co-registered, skull-stripped, and resampled to 240×240×155 at 1.0 mm isotropic by the challenge organizers [3]. The necrotic-core, edema, and enhancing-tumor labels are absent in 43, 1, and 33 cases respectively; mean tumor volume is 95.97 cm³ (median 89.3). An earlier patient-level 80/20 split (seed 42, disjoint by assertion) produced 1,001 development and 250 held-out cases. Our prior checkpoint was selected on those 250 cases, and its per-case results on them were inspected. We therefore treat them throughout as **exploratory and selection-contaminated**, and never as a confirmatory test set. [DECIDED (S13, approved by Jagadish Sunil Pednekar, 2026-10-17, `prereg_v1.md` §4.4; case lists drawn from case IDs alone on 2026-10-17, before any image was read): the locked confirmatory test set is a fresh internal hold-out of 250 cases drawn at random from the 994 earlier-development cases for which no segmentation prediction or score appears in our records (an outcome-unseen internal confirmatory hold-out; some of their images were seen in other work, as disclosed). 151 of the earlier 250 cases form the validation set that supplies all selection decisions, and the remaining 850 cases form the training set (all disjoint, asserted in code). This hold-out is internal validation, not external validation.] The images come from a third-party Kaggle mirror of the BraTS 2021 Task 1 training data: data obtained from a third-party Kaggle mirror of the BraTS 2021 Task 1 training data; data-use permission for this copy not established; risk accepted (LIC-3 B2). The 1,001 training and validation cases were extracted for training; the 250 hold-out cases are identified by name only and none of their images is read before the protocol freeze (Section IV-E).

### B. External Validation Cohort

We evaluate clean-data performance and failure detection (RQ3) on BraTS-Africa [42], [43], a labeled cohort of 1.5 T scans from Sub-Saharan African centers (146 subjects, of whom 95 are adult gliomas [55]), using [FILL: final eligible glioma count after an authorised download, licence review, overlap check and label and geometry validation; access-verification date] cases. This cohort was chosen because it is, to our knowledge, the most realistic labeled external set available in BraTS format, and because [43] already demonstrates that BraTS-trained models require adaptation to perform well on it — making it a meaningful stress test for both segmentation accuracy and failure detection rather than only the latter. [FILL, if used: RHUH-GBM [48] as a secondary external set.] Any dataset outside BraTS 2021 that could overlap with it at the case level (e.g., UCSF-PDGM [45], UPenn-GBM [46]) is either excluded or de-duplicated before use.

### C. Evaluation Protocol and Metrics

All results are produced by a single evaluation script, unit-tested against synthetic volumes with known Dice/HD95 values (perfect overlap, disjoint objects, empty reference, empty prediction, both empty). We report Dice for the BraTS regions WT, TC, and ET; HD95 under the BraTS convention (a false positive against an empty reference is scored 374 mm rather than excluded, and both-empty is scored 0 mm) [51]; lesion-wise Dice and HD95 [51] [Amended 2026-10-17 (S8a, approved by Jagadish Sunil Pednekar, 2026-10-17). Lesion-wise metrics follow the official BraTS 2023 implementation, including its surface-area-weighted distance for lesion-wise HD95; ours matched that implementation on synthetic volumes. Whole-region HD95 uses an unweighted 95th percentile of voxel-surface distances, so it can differ slightly from BraTS leaderboard values. The two HD95 values are different metrics and are not compared with each other.]; signed and absolute volume error in mL for WT and ET; sensitivity and precision per region; worst-decile Dice; and the fraction of cases with Dice below 0.5. We do not report specificity or pooled-voxel Dice, both of which are uninformative on this task. Every reported number is tied to a checkpoint SHA-256 and a per-case CSV. No case is dropped. An inference error on one case is retried once only if it is a GPU out-of-memory error. Any other error, or a second out-of-memory, stops the evaluation run, which is sealed unread and repeated at most once. No error is ever scored. Were a failure ever scored, it would take the worst value of every metric (Dice 0, HD95 374 mm), never an empty prediction's perfect score where the reference is empty. ET presence is reported descriptively, outside every test family: a 2×2 table on the clean condition, with sensitivity and specificity and their Wilson 95% intervals. Calibration is also reported descriptively, as the region-wise expected calibration error for WT, TC and ET: 15 equal-width bins of the region probability, inside the brain mask, per patient, then the mean over patients with a patient-bootstrap 95% interval, for M0 seed 0 and M3 seed 0 on the clean condition. It is computed during inference from per-patient bin statistics, and no softmax map is kept. [Decided 2026-11-21 (DD-12, DD-16: SFR-1 and REG-12 P1; EVAL-1 Q5 and Q6; register entries pending, G1-EVAL-A).]

### D. Statistical Analysis

The case (patient) is the unit of analysis throughout; voxels are never pooled across cases. For H1, the degraded-versus-clean contrast per region uses a two-sided Wilcoxon signed-rank test, with the Hodges–Lehmann estimate and its interval, Holm-adjusted over the three regions. Per-condition (tier-2) tests use one Holm family of 69 tests (23 primary conditions × 3 regions) per contrast: M0 degraded versus clean, M3 versus M0, and M3 versus M1. The clean condition and the 23 primary conditions are evaluated on all 250 hold-out patients. The 32 exploratory conditions (severity levels 1 and 2) are evaluated on a 100-patient subset, drawn after the protocol freeze by a registered algorithm stratified by ET presence and whole-tumor-volume tertile, and are not tested. Ten further combinations of two or three absent sequences are evaluated for M0 seed 0 and M3 seed 0, descriptively and without tests. Bootstrap intervals resample patients with replacement, keeping all of a patient's conditions and arms together: 10,000 resamples, numpy default_rng(0), percentile intervals. H2 requires non-inferiority of M3 to M0 on clean data in all three regions, meaning the lower bound of the 95% bootstrap interval of the mean difference must exceed −1.0 Dice point. It also requires, per region, the mean worst-decile gain over the primary conditions to have a 95% interval above zero. M3 versus M1 is reported with the same statistics, without a decision rule. H3 compares the area under the risk–coverage curve of each disagreement signal with entropy's, with a paired patient bootstrap, Holm-adjusted over the two contrasts. A bootstrap test's p-value is the two-sided percentile-inversion value, min(1, 2·min(P₋, P₊)), on the same resamples as its interval. It is computed only at the calibrated sample size of 250, and a claim also needs its estimate in the hypothesised direction. No adaptive fallback is used. Seeds are averaged only over the valid seeds both arms of a contrast share; a contrast within one arm uses all of that arm's valid seeds, and a contrast whose arms share no valid seed is reported as not estimable. Seed-to-seed variation is reported separately, per arm. External-set results are reported with their intervals and are not over-interpreted. [Approved 2026-10-17 (S2, S5, S9); seed handling SH-1 (OA-50); p-value per the owner's D6/D7/D11 (DD-13; register entry pending, G1-EVAL-A); patient scope EVAL-1 Q2 and Q6 (DD-12).]

### E. Pre-Registration

Hypotheses H1–H3, the degradation parameters (Table I), the failure threshold and its sensitivity checks, the non-inferiority margin, the primary-condition set, and the hold-out case list are fixed in `prereg_v1.md` before any model is evaluated on the hold-out. That document's parameter register records each value's status, approver, and date. It will be frozen and git-tagged before the hold-out is first read. Every amendment and deviation is recorded with its date, reason, and authority in the study's decision ledger, and none is made silently. [FILL: freeze tag and date.]

---

## V. Results

*[FILL — Section V is populated from Weeks 5–6 of `implementation.md`, after the grid (Section III-B) has been run for M0, M1, M3 and, if trained, M2, and detection (Section III-E) has been run in-distribution and on BraTS-Africa. Each subsection below states exactly what evidence it needs; write the prose once the corresponding table or figure exists, and report the hypothesis outcome honestly whether or not it supports the paper's framing.]*

### A. Baseline Performance Under the Locked Protocol

*[FILL: Table [FILL] — clean-test Dice and HD95 (BraTS convention) for M0 (per seed, and averaged over seeds) on the locked confirmatory test set [S13 approved 2026-10-17: the outcome-unseen internal confirmatory hold-out; drawn from case IDs on 2026-10-17], with the GPU-hour budget used (Section IV). State explicitly how these numbers compare to, and differ in protocol from, the prior selection-contaminated epoch-28 checkpoint (WT 0.9288 / TC 0.8869 / ET 0.8429), which is not used as evidence anywhere in this paper.]*

### B. Per-Sequence Degradation Sensitivity (RQ1 / H1)

*H1: T1ce degradations and swaps disproportionately harm ET/TC Dice; FLAIR and T2 degradations disproportionately harm WT Dice.*

[Amended 2026-10-17 (S2, approved by Jagadish Sunil Pednekar, 2026-10-17): H1 covers single-sequence degradations only: "T1ce degradations disproportionately harm ET/TC Dice; FLAIR and T2 degradations disproportionately harm WT Dice." The two swaps and contrast-absent are analysed separately as per-condition (tier-2) tests, because a swap changes two sequences at once (`prereg_v1.md` §1, §5 K).]

*[FILL: Fig. [FILL] — a sequence × degradation-family heatmap of ΔDice (WT/TC/ET) for M0. Report, per region, which sequence produced the largest ΔDice at its highest corruption level, with the Holm-adjusted p-value from the primary-condition family (Section IV-D), and state plainly whether the pattern in H1 is supported, partially supported (e.g., holds for TC but not ET), or not supported. If it is not supported, say so as a finding, not as a caveat.]*

### C. Effect of Robust Training (RQ2 / H2)

*H2: Robust training (M3) reduces worst-decile Dice loss under degradation without reducing clean-data Dice by more than 1.0 point relative to M0.*

*[FILL: Table [FILL] — clean-test Dice for M0 vs. M3 with the non-inferiority CI (Section IV-D); worst-decile Dice and % cases < 0.5 under the primary degraded conditions for M0 vs. M1 vs. M2 vs. M3 (the ablation of Table [FILL], Section III-C). Report the M3-vs-M1 comparison explicitly — this isolates whether degradation augmentation adds anything beyond the dropout-only intervention in [28]. State the outcome for H2 plainly.]*

### D. Failure Detection (RQ3 / H3)

*H3: Ensemble or TTA disagreement detects ET/TC failures (Dice < 0.5) with higher AUROC and lower AURC than softmax entropy, and this ordering holds on BraTS-Africa.*

*[FILL: Fig. [FILL] — risk–coverage curves per detector, on test-clean, test-degraded, and BraTS-Africa. Table [FILL] — AUROC, AURC, and selective Dice at 80%/90% coverage per detector and dataset, each row carrying its positive-case count; where positives are fewer than roughly 10 (expected on clean data with a well-performing model), report this explicitly rather than a numerically precise but statistically unsupported AUROC. State whether the entropy-vs-TTA-vs-ensemble ordering found in-distribution holds, weakens, or reverses on the external cohort.]*

---

## VI. Discussion

*[FILL: 2–3 paragraphs once V is complete. At minimum, address: (1) what the combined H1–H3 outcome implies about where in the pipeline a deployment should add a safety check — e.g., if T1ce is the highest-risk sequence and ensemble disagreement is the best detector, a practical recommendation is a lightweight 3-seed check specifically triggered by T1ce-adjacent uncertainty, not a blanket QC pass; (2) how the findings agree or disagree with the two closest prior works — does robust training here close a similar fraction of the gap to what [28] reports for FLAIR dropout, and does ensemble disagreement's detection strength here match the 25–33% rise in disagreement under corruption that [34] reports; (3) whether the external result on BraTS-Africa changes the interpretation of the in-distribution result, consistent with the generalization-gap evidence in [40], [41], [44] — a detector that works in-distribution but not externally is a different and more cautious finding than one that transfers.]*

---

## VII. Limitations

This study has seven limitations that bound its claims. First, the degradation benchmark (Table I) is synthetic: noise, blur, bias field, and ghosting are simulated with fixed parametric models, which may not match the full diversity of real scanner artifacts; the BraTS-Africa external evaluation partially, but only partially, addresses this, since the real artifacts of its lower-quality 1.5 T acquisitions [55] are not identical to any single simulated condition. Second, the external cohort is small relative to the locked test set, so external confidence intervals are wide and the external findings should be read as suggestive rather than conclusive. Third, the study covers a single architecture family — a plain 3D U-Net — and does not establish whether the degradation-sensitivity pattern or the detection-signal ordering generalizes to transformer- or state-space-based segmentation models. Fourth, all models in this paper are trained for a fixed 30 epochs, well below nnU-Net's default training budget, and no nnU-Net comparator was trained (Section III-D). This is a deliberate single-GPU constraint rather than an attempt at a best-possible absolute Dice score, and the paper does not claim state-of-the-art performance on any metric. Fifth, this is a retrospective, offline evaluation: no result here constitutes clinical validation, and the failure-detection signals of Section III-E are not evaluated as part of a prospective clinical workflow or reader study. We do not claim real-time performance, explainability, or generalization to institutions or scanner types beyond the one external cohort evaluated. Sixth, the images come from a third-party mirror of the BraTS 2021 training data, for which data-use permission was not established; the risk was accepted explicitly (data obtained from a third-party Kaggle mirror of the BraTS 2021 Task 1 training data; data-use permission for this copy not established; risk accepted (LIC-3 B2)). Seventh, a data-handling deviation is disclosed. During the calibration's quality control, the eight quality-control files of one training case (four figures, as PNG and PDF), which show that case's identifier, were shared with a third-party AI assistant for supplementary review, under the investigator's personal authorisation and outside the study's recorded data-use act. No validation or hold-out case was involved. The formal review of those figures was carried out separately by an independent human reviewer.

---

## VIII. Conclusion

*[FILL once Section V is final. Draft shape: restate RQ1–RQ3 as answered — not as open questions — using the specific outcome from Sections V-B through V-D (supported, partially supported, or falsified, per Section IV-D's framing). State the practical implication in one sentence (e.g., which sequence and which detector combination is the actionable takeaway for a deployment, or, if the hypotheses were largely falsified, what that implies about where the real risk lies instead). Close with the release described in the Abstract (benchmark, configs, protocol) and one sentence of future work drawn from Section VII's limitations — most naturally, real (not synthetic) artifact cohorts and a prospective evaluation of the detection signal as a triage step.]*

---

## Acknowledgment

*[FILL, if applicable.]*

---

## References

[1] B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)," *IEEE Trans. Med. Imaging*, vol. 34, no. 10, 2015.

[3] U. Baid et al., "The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification," *arXiv:2107.02314*, 2021.

[6] F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, K. H. Maier-Hein, "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation," *Nature Methods*, vol. 18, 2021.

[7] F. Isensee, P. F. Jaeger, P. M. Full, P. Vollmuth, K. H. Maier-Hein, "nnU-Net for Brain Tumor Segmentation," in *BrainLes 2020 (MICCAI workshop)*, LNCS 12659, 2021.

[8] H. M. Luu, S.-H. Park, "Extending nn-UNet for brain tumor segmentation," in *BrainLes 2021 (MICCAI workshop)*, 2022.

[10] F. Isensee et al., "nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation," in *MICCAI 2024*, LNCS 15009.

[14] A. Hatamizadeh, V. Nath, Y. Tang, D. Yang, H. R. Roth, D. Xu, "Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images," in *BrainLes 2021*, 2022.

[21] M. Havaei, N. Guizard, N. Chapados, Y. Bengio, "HeMIS: Hetero-Modal Image Segmentation," in *MICCAI 2016*.

[22] Y. Ding, X. Yu, Y. Yang, "RFNet: Region-aware Fusion Network for Incomplete Multi-modal Brain Tumor Segmentation," in *ICCV 2021*.

[23] Y. Zhang et al., "mmFormer: Multimodal Medical Transformer for Incomplete Multimodal Learning of Brain Tumor Segmentation," in *MICCAI 2022*, LNCS 13435.

[24] H. Liu, D. Wei, D. Lu, J. Sun, L. Wang, Y. Zheng, "M3AE: Multimodal Representation Learning for Brain Tumor Segmentation with Missing Modalities," in *AAAI 2023*.

[25] H. Wang et al., "Multi-Modal Learning With Missing Modality via Shared-Specific Feature Modelling," in *CVPR 2023*.

[26] H. B. Li et al., "The Brain Tumor Segmentation (BraTS) Challenge 2023: Brain MR Image Synthesis for Tumor Segmentation (BraSyn)," *arXiv:2305.09011*, 2023.

[27] J. K. Ruffle, S. Mohinta, R. Gray, H. Hyare, P. Nachev, "Brain tumour segmentation with incomplete imaging data," *Brain Communications*, vol. 5, no. 2, fcad118, 2023.

[28] M. Öchsner et al., "Robust Glioblastoma Segmentation and Volumetry Without T2-FLAIR: External Validation of Targeted Dropout Training," *arXiv:2602.20218*, 2026 (preprint).

[30] R. Mehta et al., "QU-BraTS: MICCAI BraTS 2020 Challenge on Quantifying Uncertainty in Brain Tumor Segmentation," *Machine Learning for Biomedical Imaging (MELBA)*, 2022:026.

[31] A. Jungo, F. Balsiger, M. Reyes, "Analyzing the Quality and Challenges of Uncertainty Estimations for Brain Tumor Segmentation," *Frontiers in Neuroscience*, vol. 14, 282, 2020.

[32] A. Mehrtash, W. M. Wells, C. M. Tempany, P. Abolmaesumi, T. Kapur, "Confidence Calibration and Predictive Uncertainty Estimation for Deep Medical Image Segmentation," *IEEE Trans. Med. Imaging*, vol. 39, no. 12, 2020.

[33] M. Zenk, D. Zimmerer, F. Isensee, J. Traub, T. Norajitra, P. F. Jäger, K. H. Maier-Hein, "Comparative benchmarking of failure detection methods in medical image segmentation," *Medical Image Analysis*, vol. 101, 103392, 2025.

[34] R. D. Shet, C. Liang, L. Zhang, "Reliability analysis for BraTS-GoAT segmentation: a controlled robustness study of deep-ensemble uncertainty," *arXiv:2608.13223*, 2026 (preprint).

[40] S. Pati et al., "Federated learning enables big data for rare cancer boundary detection," *Nature Communications*, vol. 13, 2022.

[41] M. Zenk et al., "Towards fair decentralized benchmarking of healthcare AI algorithms with the Federated Tumor Segmentation (FeTS) challenge," *Nature Communications*, vol. 16, 6274, 2025.

[42] M. Adewole et al., "The Brain Tumor Segmentation (BraTS) Challenge 2023: Glioma Segmentation in Sub-Saharan Africa Patient Population (BraTS-Africa)," *arXiv:2305.19369*, 2023.

[43] A. R. Amod et al., "Bridging the Gap: Generalising State-of-the-Art U-Net Models to Sub-Saharan African Populations," *arXiv:2312.11770*, 2023.

[44] T. Kirscher, V. Metzger, P. Meyer, X. Coubez, "Assessing nnU-Net Generalization across Brain Tumor Populations in BraTS-GoAT 2026," *arXiv:2609.15524*, 2026 (preprint).

[45] E. Calabrese et al., "The University of California San Francisco Preoperative Diffuse Glioma MRI Dataset," *Radiology: Artificial Intelligence*, 2022.

[46] S. Bakas et al., "The University of Pennsylvania glioblastoma (UPenn-GBM) cohort," *Scientific Data*, 2022.

[48] S. Cepeda et al., "The Río Hortega University Hospital Glioblastoma dataset (RHUH-GBM)," *Data in Brief*, vol. 50, 109617, 2023.

[49] P. Kickingereder et al., "Automated quantitative tumour response assessment of MRI in neuro-oncology with artificial neural networks," *The Lancet Oncology*, 2019.

[50] "Artificial Intelligence for Response Assessment in Neuro Oncology (AI-RANO), part 2," *The Lancet Oncology*, 2024.

[51] A. Ferreira et al., "How we won BraTS 2023 Adult Glioma challenge? Just faking it!," *arXiv:2402.17317*, 2024.

[55] [FILL: authors], "The BraTS-Africa Dataset: Expanding the Brain Tumor Segmentation Data to Capture African Populations," *Radiology: Artificial Intelligence*, 2025, doi:10.1148/ryai.240528.

---

*Draft prepared from `RRD_Research.md` and `PRD_Research.md`; no experiment in Section V has been run yet. Every `[FILL:` marker is a Week 5–8 task in `implementation.md`, not an editorial gap to paper over with an invented number.*
