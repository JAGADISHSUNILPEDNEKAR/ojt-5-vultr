"""The study protocol as data: conditions, arms, detectors and every parameter.

**Nothing here is frozen or pre-registered.** `docs/research/prereg_v1.md`
is a *proposal*. Some parameters were approved by a named reviewer on
2026-10-17 (`APPROVED_DECISIONS`); the others are proposals or open, and no
tag exists. Every parameter carries a status:

- ``proposed_docs`` - value taken from `docs/research` (draft / RRD /
  implementation.md); still needs approval.
- ``proposed_here`` - the docs are silent; a candidate was chosen, with its
  rationale in prereg_v1.md. Needs approval.
- ``open``          - no value decided; anything depending on it is blocked.
- ``approved``      - approved by a named reviewer; set only through
  `APPROVED_DECISIONS`, which records the approver, date and decision ID.
- ``frozen``        - fixed in a tagged pre-registration (none yet).

`review_status` maps these onto the review labels PROPOSED / UNRESOLVED /
APPROVED used in prereg_v1.md. A test keeps that document's parameter
register in step with this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

SEQUENCES: tuple[str, ...] = ("t1", "t1ce", "t2", "flair")
SEQUENCE_LABELS = {"t1": "T1", "t1ce": "T1ce", "t2": "T2", "flair": "FLAIR"}

STATUS_PROPOSED_DOCS = "proposed_docs"
STATUS_PROPOSED_HERE = "proposed_here"
STATUS_OPEN = "open"
STATUS_APPROVED = "approved"
STATUS_FROZEN = "frozen"

REVIEW_LABELS = {
    STATUS_PROPOSED_DOCS: "PROPOSED",
    STATUS_PROPOSED_HERE: "PROPOSED",
    STATUS_OPEN: "UNRESOLVED",
    STATUS_APPROVED: "APPROVED",
    STATUS_FROZEN: "APPROVED",
}

PROTOCOL_VERSION = "prereg_v1 (proposal; partly approved 2026-10-17; not frozen)"


@dataclass(frozen=True)
class ProtocolParam:
    key: str
    value: object
    status: str
    source: str
    note: str = ""
    decision: str = ""  # the §16 decision ID an approval was recorded under
    approved_by: str = ""
    approved_on: str = ""

    @property
    def review_status(self) -> str:
        return REVIEW_LABELS[self.status]


_PROPOSALS: tuple[ProtocolParam, ...] = (
    # -- metrics (decision A) ---------------------------------------------------------
    ProtocolParam("regions", "WT={1,2,4}, TC={1,4}, ET={4} on raw BraTS 2021 labels", STATUS_PROPOSED_DOCS, "RRD EV-04; draft §IV-C"),
    ProtocolParam("label_conventions", "explicit mapping required: brats2021 {0,1,2,4}; internal and brats2023 (incl. BraTS-Africa) map 3 -> 4; anything else rejected", STATUS_PROPOSED_HERE, "research_papers/README item 8; [42], [43]", "BraTS 2023+ releases reject label 4, so a BraTS 2024 resection-cavity label can never be read as ET"),
    ProtocolParam("dice_empty_rule", "both empty -> 1.0; exactly one empty -> 0.0", STATUS_PROPOSED_DOCS, "implementation.md Week 1 Day 1; RRD EV-03; official BraTS 2023 metrics.py"),
    ProtocolParam("hd95_ref_empty_pred_nonempty_mm", 374.0, STATUS_PROPOSED_DOCS, "draft §IV-C; RRD EV-02; [51]"),
    ProtocolParam("hd95_both_empty_mm", 0.0, STATUS_PROPOSED_DOCS, "draft §IV-C; RRD EV-02"),
    ProtocolParam("hd95_pred_empty_ref_nonempty_mm", 374.0, STATUS_PROPOSED_DOCS, "implementation.md Week 1 Day 1; official BraTS 2023 metrics.py (inf -> 374)"),
    ProtocolParam("hd95_nonempty_pairs", "actual surface-distance HD95, never 374, even when the masks do not overlap", STATUS_PROPOSED_HERE, "correction to implementation.md Week 1 Day 2 (see prereg_v1.md §5 A)"),
    ProtocolParam("hd95_distance_definition", "max of the two directed 95th-percentile surface-to-surface distances; 6-connected voxel surface; unweighted np.percentile (linear); mm via voxel spacing", STATUS_PROPOSED_HERE, "docs silent", "the official BraTS code weights surface elements by area (surface-distance library), so values can differ slightly; the legacy notebook measured surface-to-reference-voxel distance"),
    ProtocolParam("lesion_wise_definition", "official BraTS 2023 metrics.py @ a8c4f77: 26-connected components; reference lesions grouped and matched via 3x dilation with an 18-connected structure; any-overlap matching (several predicted components may match one lesion); reference lesions <= 50 mm3 excluded; missed and false-positive lesions score Dice 0 / HD95 374; per-case mean over (reference lesions + false positives)", STATUS_PROPOSED_HERE, "github.com/rachitsaluja/BraTS-2023-Metrics metrics.py, commit a8c4f77c0d8cb53830a99d51362aeb1686c0a6bc", "approved at definition level (S8). Its reporting condition, 'not reportable until the implementation agrees with the pinned official code', was satisfied on 2026-10-17 by the independent comparison on synthetic volumes (prereg_v1.md §5 J.2; amendment v1.10); not validated on real MRI cases. Not one-to-one (one-to-one matching would break comparability with BraTS)"),
    ProtocolParam("lesion_wise_hd95_distance", "official BraTS 2023 per-lesion distance: surface_distance.compute_robust_hausdorff(compute_surface_distances(lesion, matched prediction, spacing), 95) as vendored at a8c4f77 (= DeepMind surface-distance f850c16): surface elements on the 2x2x2 corner grid, each weighted by its area; 95th percentile of the area-weighted distances without interpolation; larger direction; infinite (missed lesion) -> 374. Lesion-wise HD95 only; whole-region HD95 keeps hd95_distance_definition (S12)", STATUS_PROPOSED_HERE, "github.com/rachitsaluja/BraTS-2023-Metrics metrics.py and surface_distance/, commit a8c4f77c0d8cb53830a99d51362aeb1686c0a6bc; agreement check 2026-10-17 (prereg_v1.md §5 J)", "approved 2026-10-17 (S8a; the proposal-time note is quoted in the prereg_v1.md v1.9 changelog). Implemented by ml.eval.lesionwise.hd95_brats2023_area_weighted (DeepMind surface-distance f850c16 vendored, Apache-2.0); rows carry lesion_hd95_convention = brats2023_lesionwise_area_weighted@a8c4f77. With the S12 distance instead, per-lesion gaps at 1 mm isotropic were median 0.25 mm, max 2.0 mm (synthetic). A different metric from whole-region HD95: never combined or compared"),
    ProtocolParam("not_reported", "voxel-level specificity; pooled-voxel Dice", STATUS_PROPOSED_HERE, "EVAL-1 Q6 (EV-10), adopted in DD-12", "ET presence is reported descriptively instead (ml.eval.et_presence)"),
    # -- failure definition and detection (decisions B, I) ---------------------------------
    ProtocolParam("failure_threshold", 0.5, STATUS_PROPOSED_DOCS, "RRD FD-02; draft §III-E", "failure = ET Dice < t OR TC Dice < t"),
    ProtocolParam("failure_threshold_sensitivity", (0.3, 0.7), STATUS_PROPOSED_DOCS, "RRD FD-02"),
    ProtocolParam("empty_et_failure_rule", "reference ET empty and any predicted ET after the CC filter -> ET failure; both empty -> not a failure", STATUS_PROPOSED_DOCS, "RRD FD-03 / D-04 (proposed default)"),
    ProtocolParam("auroc_min_positives", 10, STATUS_PROPOSED_DOCS, "RRD FD-07 / D-10 (proposed)"),
    ProtocolParam("primary_detection_metric", "AURC with continuous risk = 1 - case quality; binary-failure AUROC secondary", STATUS_PROPOSED_DOCS, "research_papers/README item 11; [33]", "the draft lists AUROC and AURC without naming a primary"),
    ProtocolParam("detection_case_quality", "min", STATUS_PROPOSED_HERE, "protocol review 2026-10-17; aligns with the FD-02 failure definition", "risk = 1 - min(ET Dice, TC Dice): a case fails at threshold t exactly when risk > 1 - t. Alternative: mean(ET, TC) (earlier candidate). Neither is a calibrated failure probability"),
    ProtocolParam("aurc_ordering", "cases ranked by detector score ascending (most confident first); ties get their block's mean risk; AURC = mean selective risk over k = 1..n", STATUS_PROPOSED_HERE, "[33] definition; tie rule added here"),
    ProtocolParam("selective_dice_coverages", (0.8, 0.9), STATUS_PROPOSED_DOCS, "RRD FD-04", "selective Dice = mean case quality among retained cases"),
    ProtocolParam("detector_threshold_fit_split", "val only", STATUS_PROPOSED_DOCS, "RRD FD-08", "enforced in code by ml.eval.detection.require_validation_split"),
    ProtocolParam("evaluation_budget_rule", "TTA runs on the H3 scored model only (M0 seed 0); M3 seed 0 only if the rule below leaves room. The pass count and scope are fixed once, at E2, before any hold-out access, from E2's measured timing on validation cases:\n- R is the evaluation reserve remaining at that time.\n- Q(plan) = 1.0674 × (work + sessions × overhead) / 3600, with work and overhead from E2's measured per-case-condition, per-pass, load and session times, and sessions = ceil(work / (14,400 − overhead)).\n- 8 passes if Q(full plan, 8 passes) ≤ 0.9 R.\n- Otherwise 4 passes if Q(full plan, 4 passes) ≤ 0.9 R.\n- Otherwise 4 passes with these cuts applied in order until Q ≤ 0.9 R: (1) DG-10 on M0 seed 0 only; (2) exploratory levels 1–2 only on M0 and M3; (3) exploratory levels 1–2 only on M0 seed 0 and M3 seed 0.\n- Otherwise the evaluation does not start, and the question returns to me.\n- Tier-1 and tier-2 scope, the populations and the scored model's TTA are never cut.\nThe evaluation stops:\n- at a session boundary, if spent evaluation quota plus 4 hours at 1.0674 would exceed R, or if spent plus the projected remainder at the observed throughput exceeds R;\n- at any time, if the image guard, the in-session freeze verification, the checkpoint allowlist, a hold-out content hash or the output schema check fails, or if more than 1% of a checkpoint's case-conditions end as failed inference after the retry.\nAfter a stop, outputs stay sealed and unread, and I decide. A weekly-quota limit pauses the evaluation; it does not stop it. E2 measures timing and determinism only; no detector operating thresholds are fitted. External evaluation is outside the reserve.", STATUS_PROPOSED_HERE, "EVAL-1 Q4 (Set B), adopted in DD-12", "fixed once at E2 from validation-only timing; never revisited after any hold-out access"),
    ProtocolParam("ensemble_size", 3, STATUS_PROPOSED_DOCS, "draft §III-E", "below the 5 members used in [32] and [33]"),
    ProtocolParam("tta_passes", 8, STATUS_PROPOSED_HERE, "EVAL-1 Q4 and Set A, adopted in DD-12; DD-20", "8 registered passes; evaluation_budget_rule may fix 4 once, at E2, before any hold-out access: {identity, sagittal flip} x {none, gamma 0.8} (H3 specification 3.2, Set A)"),
    ProtocolParam("tta_transforms", "{identity, sagittal flip} x {none, gamma 0.8, gamma 1.25, shift +0.1}; fixed values, no random draws; each intensity transform applied with the same value to all four channels of the cropped z-scored volume (gamma on each channel's own min-max rescaling, as in training); inverse = flip the softmax back; segmentation metrics from the identity pass only", STATUS_PROPOSED_HERE, "draft §III-E; legacy training augmentation ranges", "only sagittal flips: training never saw A-P or S-I flips; intensity values sit inside the training gamma (0.7-1.5) and shift (std 0.1) ranges; cost = 8 single passes per case-condition, single-pass time TO MEASURE"),
    ProtocolParam("tta_disagreement", "1 - mean pairwise Dice over all pass pairs (28 for 8 passes, 6 for 4), per region (a pair empty in both = Dice 1); detector score = maximum over ET and TC", STATUS_PROPOSED_HERE, "EVAL-1 Set A, adopted in DD-12", "the maximum matches S1's failure risk, 1 - min(ET Dice, TC Dice)"),
    ProtocolParam("tta_volume_signal", "coefficient of variation (population SD / mean) of the predicted TC volume across passes (0 when all passes are empty); secondary", STATUS_PROPOSED_HERE, "EVAL-1 Set A, adopted in DD-12", ""),
    ProtocolParam("entropy_signal", "Entropy is the mean voxel entropy of the scored model's softmax inside its predicted WT (band 0). When the predicted WT is empty, it is the mean inside the brain mask. The brain mask is the voxels where any input channel is non-zero in the observed input.", STATUS_PROPOSED_HERE, "EVAL-1 Set A, adopted in DD-12", "expected to be a weak baseline ([31], [33], [35]); H3's scored model is M0 seed 0"),
    ProtocolParam("entropy_band_voxels", 0, STATUS_PROPOSED_HERE, "protocol review 2026-10-17; draft §III-E gives no width", "band 0: mean entropy inside the predicted WT only, because boundary uncertainty scales with tumour size [31] and [33] masks the boundary. Departs from the draft's 'plus a boundary band' (draft §III-E amendment note); Set A, adopted in DD-12"),
    ProtocolParam("detection_condition_subset", "clean; absent per sequence; highest level of each family per sequence; swaps; contrast absent", STATUS_PROPOSED_DOCS, "RRD FD-06"),
    # -- statistics (decisions C, D, E, F, K) ------------------------------------------------
    ProtocolParam("unit_of_analysis", "case (patient); voxels never pooled; conditions of one patient clustered", STATUS_PROPOSED_DOCS, "RRD ST-01"),
    ProtocolParam("bootstrap_resamples", 10_000, STATUS_PROPOSED_DOCS, "RRD ST-02"),
    ProtocolParam("bootstrap_method_and_seed", "percentile; numpy default_rng(seed=0); patients resampled with replacement; paired comparisons resample the same patient indices for both arms", STATUS_PROPOSED_HERE, "docs silent"),
    ProtocolParam("pvalue_percentile_inversion", "the two-sided percentile-inversion p, p = min(1, 2·min(P₋, P₊)), with P₋ = (1 + #{θ*_b ≤ 0})/(B + 1) and P₊ = (1 + #{θ*_b ≥ 0})/(B + 1); whole-patient resampling, B = 10,000, using the BOOT-2 index matrix I_n; the same replicates for each test and its CI; ties in both tails; p = 1 for a degenerate distribution; and status reporting, with the tie mass #{θ*_b = 0}/B reported with every p", STATUS_PROPOSED_HERE, "your D6, D7, D11 verbatim (v0.13/review_texts/RV-E-p.txt, 80c8301b…; AR-01-E-p); DD-13", "implemented as ml.eval.stats.bootstrap_test_pvalue"),
    ProtocolParam("pvalue_sidedness", "two-sided p, with direction determined by the S5a rule", STATUS_PROPOSED_HERE, "your D6, D7, D11 verbatim (v0.13/review_texts/RV-E-p.txt, 80c8301b…; AR-01-E-p); DD-13", "the S5a rule (claim_direction_rule, AR-01-F) is not approved; until it is, a claim also needs its estimate in the direction its hypothesis states"),
    ProtocolParam("inference_min_patients", "1. Bootstrap-test claims require the realised analysis n to equal the calibrated n=250. If it differs, rerun the gate on synthetic data at the realised n, with the declared seeds, before computing the test. 2. Retain H2 minimum n=100 and H3 minimum n=95 as implementation guards. These floors do not authorize bootstrap claims at an uncalibrated n. 3. This depends on B6's failed-case policy being resolved consistently with the fixed population and calibrated resampling matrix. Do not silently drop cases to restore a preferred n.", STATUS_PROPOSED_HERE, "your D6, D7, D11 verbatim (v0.13/review_texts/RV-E-p.txt, 80c8301b…; AR-01-E-p); DD-13", "implemented as ml.eval.hypotheses.pvalue_blocker"),
    ProtocolParam("wilcoxon_zero_method", "wilcox (zero differences discarded; count reported); all-zero -> undefined", STATUS_PROPOSED_HERE, "docs silent"),
    ProtocolParam("hl_ci", "paired (one-sample) Hodges-Lehmann on per-patient differences; percentile bootstrap of the estimator", STATUS_PROPOSED_HERE, "draft §IV-D wording is ambiguous"),
    ProtocolParam("holm_family", "tier 1 (hypothesis tests): H1 = 3 region tests, Holm; H2 = conjunction of non-inferiority x 3 and worst-decile gain x 3 (intersection-union; per-region claims Holm over 3); H3 = 2 detector contrasts vs entropy, Holm. Tier 2 (per-condition claims): one Holm family per contrast (M0 degraded - clean; M3 - M0; M3 - M1), 23 primary conditions x 3 regions = 69 tests each. Exploratory: the 32 level-1/2 conditions, unadjusted", STATUS_PROPOSED_HERE, "RRD ST-04; draft §IV-D; restructured in protocol review 2026-10-17", "medical_research.md §17 suggests all 55 conditions instead"),
    ProtocolParam("dg10_sequence_subsets", "the 10 sequence subsets not in the grid, each pair and each triple of sequences zero-filled as absent_definition does, run for M0 seed 0 and M3 seed 0 on all hold-out patients; exploratory, outside every Holm family, with no tests and no superiority claim on absent modalities", STATUS_PROPOSED_HERE, "EVAL-1 Q6 (DG-10), adopted in DD-12 (Set B)", "family absent_subset; condition IDs absent__<seq>+<seq>[+<seq>] in the sequence order; not part of CONDITIONS, so the 55-condition grid is unchanged"),
    ProtocolParam("exploratory_conditions", "the other 32 conditions: unadjusted p, CIs, labelled exploratory", STATUS_PROPOSED_DOCS, "draft §IV-D"),
    ProtocolParam("non_inferiority_margin_points", -1.0, STATUS_PROPOSED_DOCS, "RRD ST-05; draft §IV-D", "-1.0 Dice point = -0.01 on the 0-1 Dice scale; the lower 95% bound of (M3 - M0) must be strictly greater; a CI crossing the margin is inconclusive"),
    ProtocolParam("non_inferiority_estimator", "difference = M3 - M0 in Dice points per patient (seed-averaged); non-inferior only if the lower bound of the 95% percentile-bootstrap CI of the mean difference is > -1.0, per region; a CI crossing -1.0 is inconclusive", STATUS_PROPOSED_HERE, "docs name the margin but not the estimator", "S9-C1 (clarification of S9, 2026-11-22): \"seed-averaged\" means averaged over the valid seeds both arms share, as seed_handling (SH-1) defines; if M0 and M3 share no valid seed, S9's comparison is not estimable and no unmatched-seed comparison is reported in its place; S9's value, estimator, margin (-1.0), bootstrap stream (stats.bootstrap_ci) and implementation (stats.non_inferiority) are unchanged"),
    ProtocolParam("seed_handling", "A seed is valid for an arm only if that arm has a COMPLETED, non-invalidated confirmatory checkpoint for that seed under REG-5a and REG-5b; a successfully completed retry with the same seed and configuration restores that seed's validity, and the failed attempt itself is never analysed. Per-case values are averaged across seeds only over the valid seeds both arms of a contrast have; for a contrast between arms with different sets of valid seeds (M3 − M1, or any contrast after a seed is invalidated), every reported statistic of that contrast — the paired test, the Hodges-Lehmann estimate and its CI, the worst-decile and fraction-below values, and H2's statistics — uses only the shared valid seeds (seed 0 for M3 − M1). If two arms have no valid shared seeds, the affected confirmatory contrast is not estimable; unmatched seeds are not substituted, seeds are not selected using observed performance, no adaptive fallback is introduced, and no unmatched-seed sensitivity comparison is reported in place of that non-estimable confirmatory contrast. A version using all of each arm's valid seeds may be reported only as a labelled sensitivity analysis, and never so as to substitute for or obscure the confirmatory result. Seed SD is reported separately, per arm.", STATUS_PROPOSED_HERE, "RRD ST-07; SH-1 (EVAL-1 Q9-a) replaces the proposed \"average per-case Dice across seeds before paired tests; report seed SD separately\""),
    ProtocolParam("worst_decile_definition", "mean Dice of the k = ceil(n/10) worst (lowest) case-level values, defined for n >= 1; an input with n = 0 is rejected for this statistic and produces no estimate (no zero substitution, no NaN); undefined values are not allowed (failed inference is scored, never dropped)", STATUS_PROPOSED_HERE, "your specification of 2026-10-22 (v0.13/review_texts/RV-B.txt; G-37)", "under systemic_failure_stop_rule no error is scored, so no failed inference reaches a completed run"),
    ProtocolParam("tail_threshold", 0.5, STATUS_PROPOSED_DOCS, "RRD EV-08", "fraction of cases with Dice < 0.5"),
    ProtocolParam("h1_decision_rule", "per case, d = mean over T1ce primary conditions (absent + level 3 of each graded family) of (clean - degraded Dice) minus the same mean over the other three sequences; for ET and TC, supported if HL(d) > 0 and the Holm-adjusted (over the 3 region tests) two-sided Wilcoxon p < 0.05, for both; WT analogue with FLAIR and T2 vs T1 and T1ce; unadjusted 95% bootstrap CIs reported", STATUS_PROPOSED_HERE, "RRD §4.2 leaves the threshold to PR-01", "H1 covers single-sequence degradations only; the two swaps and contrast-absent are analysed separately (tier 2, per condition), because a swap changes two sequences and cannot enter a one-sequence contrast"),
    ProtocolParam("h2_decision_rule", "supported only if non-inferiority holds for WT, TC and ET AND, per region, the mean over primary conditions of worst-decile(M3) - worst-decile(M0) has a 95% patient-bootstrap CI above 0", STATUS_PROPOSED_HERE, "RRD §4.2"),
    ProtocolParam("h3_decision_rule", "on the locked test set pooled over the detection subset (patient-clustered bootstrap): supported if ensemble or TTA disagreement has lower AURC than entropy, with the Holm-adjusted (over these 2 contrasts) paired-bootstrap test significant and the difference's 95% CI excluding 0; 'holds externally' only if the BraTS-Africa CI also excludes 0", STATUS_PROPOSED_HERE, "RRD §4.2"),
    # -- data, splits, access (decision L) ---------------------------------------------
    ProtocolParam("locked_test_set", "the outcome-unseen internal confirmatory hold-out: 250 cases drawn from the 994 eligible legacy-training cases (holdout_algorithm); internal, not external validation", STATUS_PROPOSED_HERE, "confirmatory_cohort_proposal.md §3; revises RRD DR-02", "'outcome-unseen' means no segmentation prediction or score for these cases appears in the available records; it does not mean their images were never seen (exposure_rule). The legacy 250 are not a locked confirmatory test set (legacy_250_role)"),
    ProtocolParam("legacy_250_role", "exploratory and selection-contaminated for this study, permanently; never confirmatory; proposed reuse: 151 validation + 99 training", STATUS_PROPOSED_HERE, "confirmatory_cohort_proposal.md §1", "their per-case legacy results were inspected and they selected the legacy checkpoint"),
    ProtocolParam("locked_test_list", (250, "e095427960545d10537fa8ce329fc54f2615f6a9c32a9b44e2453f972268c42b"), STATUS_PROPOSED_DOCS, "RRD DR-02; prereg_v1.md §4.2; docs/research/case_lists.json", "(n, SHA-256) of the outcome-unseen internal confirmatory hold-out, drawn ID-only on 2026-10-17 by ml.eval.caselists.write_confirmatory_lists (confirmatory_partition; holdout_seed 20261017, validation_split_seed 20261018) from the eligible pool d3ee3e82...; validation 151 = b632d799a51fee8e51a2ec071a96167a75a132fcac6cb9a97ed89325e6c0b9a2, training 850 = 6304a44314591954ad82396e49560eb9d467fb54b95c0b8bbd1410536297d0d4. ID lists outside git ($PAPER_RESULTS_ROOT/case_lists/). Replaces the interim legacy-250 hash c8396c22... in the same step, before any case data was read. Approved 2026-10-17 by explicit decision (B1a); the proposal-time note is quoted in the prereg_v1.md v1.12 changelog. Must equal ml.eval.runs.LOCKED_TEST_N / LOCKED_TEST_SHA256 and the freeze manifest"),
    ProtocolParam("confirmatory_test_cohort", "primary: outcome-unseen internal confirmatory hold-out of 250 from the 994 eligible legacy-training cases (holdout_algorithm), internal validation, not external; secondary: BraTS-Africa gliomas, analysed separately and only if external_cohort conditions are met; legacy 250 permanently exploratory", STATUS_PROPOSED_HERE, "confirmatory_cohort_proposal.md", "historical exposure records are incomplete; 'outcome-unseen' is relative to the available records and is disclosed as such"),
    ProtocolParam("exposure_rule", "exclude a legacy-training case from the hold-out if (X1) a segmentation prediction or segmentation score for it was generated and seen during segmentation-model or pipeline development, (X2) its data were used to choose or tune a protocol parameter, or (X3) its exposure history cannot be established from the records; do NOT exclude for (N1) legacy segmentation-training use alone, (N2) images or reference masks used by a different modelling task, or (N3) images or reference masks loaded or displayed in pipeline checks with no prediction", STATUS_PROPOSED_HERE, "confirmatory_cohort_proposal.md §2; exposure audit 2026-10-17", "alternative (stricter): also exclude N3 cases (14 more) or the UCSF-overlap cases (N2, about 214, needs the external SSD)"),
    ProtocolParam("holdout_eligibility", "legacy-training cases (1,001; sha256 dcfd2fb3...) minus exposure_excluded_cases -> 994 cases, sha256 d3ee3e82ed49ae3db7bdf9d87b12f5282b6db77459dc4105b10bc97cb3fa4c03", STATUS_PROPOSED_HERE, "confirmatory_cohort_proposal.md §3", "supersedes the v1.4 pool 59043b4f... (which excluded displayed-only cases and kept 00517, 01324, 01533)"),
    ProtocolParam("exposure_excluded_cases", ("BraTS2021_00003", "BraTS2021_00005", "BraTS2021_00102", "BraTS2021_01630", "BraTS2021_00517", "BraTS2021_01324", "BraTS2021_01533"), STATUS_PROPOSED_HERE, "exposure audit 2026-10-17: legacy notebook outputs, local files, repository, git history, app database, project notes", "X1: 01324, 01533 (tiny-overfit Dice gated training), 00517 (untrained-model loss on a real batch), 00003, 00005, 00102, 01630 (U-Net masks generated in classifier demos); X2: the same four (severity calibration and QC). Excluded cases go to training, never to the hold-out. List sha256 1f029c73..."),
    ProtocolParam("holdout_algorithm", "ml.eval.caselists.confirmatory_partition: holdout = first 250 of seeded_split(eligible, holdout_seed); validation = first 151 of seeded_split(legacy 250, validation_split_seed); training = the other 850; all integrity checks run before anything is returned", STATUS_PROPOSED_HERE, "confirmatory_cohort_proposal.md §3"),
    ProtocolParam("holdout_seed", 20261017, STATUS_PROPOSED_HERE, "human declaration 2026-10-17 (Jagadish Sunil Pednekar)", "fixed reproducibility choice, recorded before any case list exists; never redrawn for a preferred composition"),
    ProtocolParam("freeze_tag", "prereg-frozen-v1", STATUS_PROPOSED_HERE, "prereg_v1.md §11", "the only git tag the access gate accepts; it must be annotated and its commit must contain docs/research/protocol_freeze.json"),
    ProtocolParam("legacy_split_algorithm", "sorted IDs -> numpy RandomState(42).shuffle -> first round(0.8 n) = train", STATUS_PROPOSED_HERE, "legacy notebook §7.2; reproduced from public IDs (prereg_v1.md §4)"),
    ProtocolParam("validation_split", "151 drawn from the legacy 250 (holdout_algorithm); training = the other 850 (744 non-hold-out eligible + 7 exposure-excluded legacy-training cases + 99 legacy-250 cases)", STATUS_PROPOSED_HERE, "confirmatory_cohort_proposal.md §3; revises RRD DR-03", "not created; validation alone serves checkpoint monitoring, detector thresholds and pre-checks; hold-out labels and outcomes stay inaccessible"),
    ProtocolParam("validation_split_seed", 20261018, STATUS_PROPOSED_HERE, "human declaration 2026-10-17 (Jagadish Sunil Pednekar)", "fixed reproducibility choice, recorded before any case list exists; never redrawn for a preferred composition"),
    ProtocolParam("grid_subset", "100 cases of the internal hold-out; strata = ET present x WT-volume tertile (within the hold-out); proportional allocation by largest remainder; random within stratum", STATUS_PROPOSED_DOCS, "RRD DR-11 / D-05", "not created; drawn after freezing, and reading hold-out reference masks for stratification is logged test access"),
    ProtocolParam("grid_subset_seed", 20261019, STATUS_PROPOSED_HERE, "human declaration 2026-10-17 (Jagadish Sunil Pednekar)", "fixed reproducibility choice; the subset itself is drawn only after freezing; never redrawn for a preferred composition"),
    ProtocolParam("case_list_retention", "case lists stay outside git; commit count + SHA-256 of the canonical serialisation (sorted unique IDs, one per line, UTF-8, trailing newline) + algorithm + seed", STATUS_PROPOSED_HERE, "resolves RRD RP-04 vs DR-08 pending licence review"),
    ProtocolParam("split_csv_commit", "not committed; hashes and the regenerable algorithm only, until the data-use terms allow", STATUS_PROPOSED_HERE, "EVAL-1 Q8c, adopted in DD-12", "a recorded deviation from RRD RP-04 and EV-06"),
    ProtocolParam("test_access_control", "every module that reads case data calls ml.eval.runs.check_case_access first (enforced for ml/ by tests/test_confirmatory_partition.py): requested IDs are normalised and intersected with the hash-verified locked list; any overlap is refused unless verify_freeze passes (designated annotated tag, freeze manifest, frozen register with no unresolved parameter, matching hashes); missing or unverifiable lists fail closed; every decision is logged with counts and hashes, never case IDs", STATUS_PROPOSED_DOCS, "RRD PR-03; prereg_v1.md §11", "guards against mislabelled or accidental access, not deliberate code changes; software access control does not establish scientific independence"),
    ProtocolParam("external_cohort", "secondary external cohort: BraTS-Africa adult gliomas from the TCIA 'BraTS-Africa' BraTS 2023 processed package (CC BY 4.0 per the collection page), excluding the 6 locally viewed SSA cases; conditional on download authorisation, licence review, subject-overlap check and geometry/label validation (ET labelled 3 -> map with to_raw_brats(..., 'brats2023'); local copies are RAS, reorient to LPS)", STATUS_PROPOSED_HERE, "TCIA collection page; dataset paper (Radiology: AI 2025) [55]; RRD DR-05 / D-06", "1.5 T scanners per [55]; 146 subjects = 95 gliomas + 51 other CNS tumours"),
    ProtocolParam("external_case_count", "all eligible cases after the registered overlap, geometry and label checks, counted at access and before any inference, never set after outcomes", STATUS_PROPOSED_HERE, "EVAL-1 Q8c, adopted in DD-12", "external evaluation needs its own data-use act and allowance outside N2"),
    # -- degradations (decision G) -----------------------------------------------------
    ProtocolParam("degradation_order", "raw image, inside the sequence's own non-zero mask, before z-score and crop; background stays 0; grid unchanged", STATUS_PROPOSED_DOCS, "RRD DG-04, DG-05 / D-03"),
    ProtocolParam("degradation_seed", "64-bit seed = first 8 bytes of SHA-256('brats-degradation-v1|<case_id>|<condition_id>')", STATUS_PROPOSED_HERE, "RRD DG-06"),
    ProtocolParam("absent_definition", "raw sequence zero-filled; the pipeline's z-score turns an all-zero volume into an all-zero channel, identical to zeroing the normalised channel as in [28]", STATUS_PROPOSED_HERE, "legacy notebook §8.3; [28]"),
    ProtocolParam("noise_model", "gaussian", STATUS_PROPOSED_HERE, "RRD DG-03(c); [34] uses additive Gaussian", "Rician assumes a noise-free magnitude signal, which BraTS inputs are not; kept as a measured alternative"),
    ProtocolParam("noise_sigma_x_brain_sd", (0.05, 0.10, 0.20), STATUS_PROPOSED_DOCS, "draft Table I; [34]", "SD = population SD of the sequence's raw brain-mask intensities in that case"),
    ProtocolParam("blur_slice_downsample_factor", (2, 3, 4), STATUS_PROPOSED_DOCS, "draft Table I; implementation.md Week 2", "x3 was added by implementation.md (RRD DG-03(a))"),
    ProtocolParam("blur_axis", 2, STATUS_PROPOSED_HERE, "BraTS arrays are LPS; axis 2 = superior-inferior (thick axial slices, [26])"),
    ProtocolParam("blur_method", "masked block averaging of factor slices, linear re-interpolation to the 1 mm grid", STATUS_PROPOSED_HERE, "docs silent", "nnU-Net's low-resolution simulation (nearest down, cubic up) is the alternative"),
    ProtocolParam("bias_field_peak_swing", (0.3, 0.5, 0.8), STATUS_PROPOSED_DOCS, "draft Table I; [34]"),
    ProtocolParam("bias_field_swing_definition", "+/- s over the brain, as in [34]: field in [1 - s, 1 + s]", STATUS_PROPOSED_HERE, "[34]'s corruptions.py (commit 81ab2f2b) rescales its field to [1 - amp, 1 + amp]", "our field is a degree-3 polynomial, [34]'s is smoothed noise; the levels mean what [34]'s mean"),
    ProtocolParam("bias_field_order", 3, STATUS_PROPOSED_HERE, "docs silent", "polynomial of total degree 1-3, coefficients U(-1, 1) from the condition seed"),
    ProtocolParam("ghosting_axis", 1, STATUS_PROPOSED_HERE, "docs silent", "axis 1 = anterior-posterior, a common phase-encoding direction for axial acquisitions"),
    ProtocolParam("ghosting_period", 4, STATUS_PROPOSED_HERE, "TorchIO RandomGhosting num_ghosts default range (4, 10)", "every 4th k-space line attenuated: ghosts every N/4 voxels"),
    ProtocolParam("ghosting_restore_halfwidth", 0, STATUS_PROPOSED_HERE, "TorchIO default restores the central k-space plane", "the DC line is never attenuated, so each line keeps its mean"),
    ProtocolParam("ghosting_intensity", (0.133, 0.262, 0.5), STATUS_PROPOSED_HERE, "CAL-1 session 1 under OA-60 (PB-139): per level, the median of the 80 bisection solutions (20 training cases x 4 sequences), round(x, 3), by OA-59 P3's rule", "rule: per level, the median intensity whose z-space RMS change matches noise at the same level (targets 0.050 / 0.100 / 0.197 measured); 0 of 240 unreachable, strictly increasing; one intensity per level (OA-59 P3), not per sequence; supersedes the 4-case value (0.12, 0.23, 0.45) of 2026-10-17"),
    # -- training arms (decision H) ---------------------------------------------------
    ProtocolParam("sequence_dropout_p", 0.2, STATUS_PROPOSED_HERE, "task brief candidate; draft §III-C range [0.10, 0.25]", "with independent draws, only 41% of training samples keep all four sequences"),
    ProtocolParam("sequence_dropout_unit", "per training sample (one 128^3 patch of one case), independent per modality; if all four are drawn, redraw; channel set to 0 after normalisation; never applied at validation or test", STATUS_PROPOSED_HERE, "legacy training samples one patch per case per step"),
    ProtocolParam("m3_includes_swap_and_contrast_absent_aug", True, STATUS_PROPOSED_DOCS, "RRD D-09 (proposed default)"),
    ProtocolParam("degradation_aug_probability", "per training sample of M2 and M3, with probability 0.5 apply exactly one graded degradation (family among noise, blur, bias field and ghosting; level and sequence each uniform)", STATUS_PROPOSED_HERE, "protocol review 2026-10-17; draft §III-C: per-epoch random level and sequence", "Declared design value, not tuned on data (OA-54); implemented by ml.train.degradation_sampler. Graded families only (scope made explicit 2026-10-17, v1.7; the probability 0.5 is unchanged); M3's swap / contrast-absent augmentation has its own probability, m3_swap_contrast_absent_aug_probability. With dropout p = 0.2 and independent draws, about 20.5% x (1 - q) of M3 samples are fully clean, q being that probability; this bears on non-inferiority"),
    ProtocolParam("m3_swap_contrast_absent_aug_probability", 0.09375, STATUS_PROPOSED_HERE, "REG-9 (OA-55): q = 3/32 by the equal-exposure rule (stat_m3_audit.v1 section 3); RRD D-09, MR-05", "per M3 training sample, one of swap__t2_flair, swap__t1_t1ce and contrast_absent__t1ce, uniform; how it combines with the graded draw is degradation_combination_rule; 0.1 (v1.6 suggestion) was never adopted"),
    ProtocolParam("degradation_combination_rule", "exclusive", STATUS_PROPOSED_HERE, "REG-10 (OA-56), option C1", "per M3 training sample one categorical draw: graded with p, structural with q, none with 1 - p - q; graded on the raw sequence zero-padded to the full grid as at test time, then z-score and crop; structural on the normalised channels; sequence dropout (S4) drawn independently last"),
    ProtocolParam("degradation_training_seed_rule", "sample_stream", STATUS_PROPOSED_HERE, "M3-SAMPLER v1 (OA-57)", "each training draw takes a fresh seed from the run's worker-seeded stream (REG-3), so a case seen in two epochs is degraded differently; case_condition (the evaluation seed, one fixed realisation per case and condition) is the rejected alternative"),
    ProtocolParam("training_seeds", (0, 1, 2), STATUS_PROPOSED_HERE, "RRD MR-09 (>= 3 seeds for M0 and M3)", "M1, M2, B1-B3 use seed 0"),
    ProtocolParam("worker_seeding", "seed + 1000 x epoch + worker_id", STATUS_PROPOSED_HERE, "RRD MR-13", "the legacy run reseeded workers identically every epoch"),
    ProtocolParam("checkpoint_selection", "final epoch of the fixed budget for every arm; no early stopping; validation used for monitoring and detector thresholds only", STATUS_PROPOSED_HERE, "docs silent", "a documented departure from the legacy recipe (best proxy-Dice epoch with early-stopping patience 10); draft §III-A carries a dated amendment; it is not the unchanged legacy recipe"),
    ProtocolParam("epoch_budget", 30, STATUS_PROPOSED_HERE, "RRD MR-10, CP-02; TP-1 version 18 (t = 1,234.0 s per epoch)", "identical for every arm and seed; fits R0-B2's N2 = 330 quota-hours with one-GPU evaluation"),
    # -- runs, failures, compute, retention -------------------------------------------
    ProtocolParam("failed_case_policy", "inference error on a case → one retry with identical inputs; if it fails again, every region of that case is assigned the worst value of each metric (Dice 0.0; HD95 374 mm; lesion-wise metrics at the BraTS 2023 penalty for each reference lesion, or Dice 0 and HD95 374 mm where the reference is empty), the case is flagged inference_failed, and it is never dropped; for H3 its detector score is the least confident value; failure counts are reported per arm and condition; \"inference error on a case\" means a C4 error under systemic_failure_stop_rule; every other error stops the run and is never scored", STATUS_PROPOSED_HERE, "REG-12 option P1 with F-3 D-A8-a's clause (SFR-1 version 2, text 2a); DD-12, DD-16", "under D-A2-a a second out-of-memory is C2, so the worst-value branch is not reached in this pipeline; it stays defined for any registered widening of C4"),
    ProtocolParam("systemic_failure_stop_rule", "Errors. Every error in an evaluation run is classified, checked in the order C5, C3, C2, C4, C1, C6; the first class that fits applies.\n\nC5 (external): an interrupt or exit signal, or the session ending by timeout, kill or quota.\n\nC3 (implementation): TypeError, AttributeError, NameError, ImportError, NotImplementedError, AssertionError or SyntaxError, at any stage.\n\nC2 (systemic runtime): at any stage, an accelerator or runtime fault other than out-of-memory (CUDA error, CUBLAS_STATUS, CUDNN_STATUS, device-side assert, illegal memory access, NCCL error, as pinned in code), or a host MemoryError.\n\nC4 (case inference): GPU out-of-memory raised by inference on one case-condition, and nothing else.\n\nC1 (data path): any other error while reading or verifying a case, degrading, preprocessing, or validating or writing the output.\n\nC6 (unclassified): any other error, at any stage.\n\nRetry. A C4 error is retried once with identical inputs after the GPU memory cache is freed. A recovered case-condition is scored as produced and recorded as retried. A second out-of-memory is treated as C2. No other class is retried within the run, and no error of any class is scored.\n\nStops. The run stops at once on C1, C2, C3, C5 or C6 (T1). After each case-condition, the triggers are checked in the order T4, T3, T2, T5:\n- T4: the first case-condition ends as a scored C4 failure;\n- T3: 3 consecutive case-conditions end as scored C4 failures, a success resetting the count;\n- T2: scored C4 failures exceed 1% of the planned case-conditions;\n- T5: recovered out-of-memory retries exceed 1% of the planned case-conditions.\nThe triggers count events, never outcomes. This rule scores no C4 failure, so T2, T3 and T4 cannot fire; they apply only if C4 is widened by a register amendment.\n\nIncomplete runs. A stopped run is FAILED. Its stop record and partial rows are written sealed, as a verified pair whose manifest says STOPPED:\n- the stop record holds class, trigger, stage, case index and condition, exception type, the masked message and its SHA-256, counts, and the determinism and compute fields;\n- they go in incomplete/, never in per_case/ or detectors/;\n- they are never analysed, and the results reader refuses any STOPPED manifest;\n- on a confirmatory run they stay unread, and are opened only under a recorded owner decision limited to diagnosing the failure;\n- nothing is deleted.\n\nRepeats. A stopped run is repeated at most once under retry_policy:\n- it starts from its first case;\n- it uses the same checkpoint, seed, conditions, case list and settings, a new run_id that cites it, and a new output path;\n- it is never resumed, and never merged with the stopped run;\n- a repeat on different code needs an owner act naming the code snapshot hash, and is reported as a deviation;\n- if the repeat stops, there is no further repeat until the owner decides.\n\nHolds. After a C3 or C6 stop, every run completed in the same session with the same code snapshot is held, unanalysed. It is released by an owner act after a recorded review showing the defective code could not have run in it; otherwise it is invalidated by an owner act and repeated once on the corrected code.", STATUS_PROPOSED_HERE, "SFR-1 version 2 (decision_briefs/F3_systemic_inference_failure_2026-11-08/, fa411f47…), F-3 D-A1-a to D-A8-a; DD-12, DD-16", "implemented by ml.eval.failure_policy and the stop handling of ml.eval.evaluate and ml.eval.evaluate_group"),
    ProtocolParam("run_invalidation_criteria", "INVALIDATED if: non-finite loss; config or split hash differs from the approved manifest; test data read during training or selection; checkpoint SHA mismatch; undocumented resume", STATUS_PROPOSED_HERE, "docs silent", "invalidated runs are kept and reported, never deleted"),
    ProtocolParam("retry_policy", "a failed run may be repeated once with the same seed and config under a new run_id that cites the failed one; both are reported", STATUS_PROPOSED_HERE, "docs silent"),
    ProtocolParam("compute_logging", "per-epoch wall-clock, GPU model, peak memory; per-case inference time; TTA and ensemble cost", STATUS_PROPOSED_DOCS, "RRD CP-01, CP-05, EV-11"),
    ProtocolParam("artifact_retention", "keep every reported and final checkpoint, configs, logs, per-case CSVs and detector outputs outside git with a SHA-256 manifest until publication plus review", STATUS_PROPOSED_HERE, "RRD RP-05, RP-12"),
    ProtocolParam("training_recipe", 'the legacy recipe as ported in ml/train/recipe.py and ml/train/loss.py at commit 36eee62: recipe.as_dict() as canonical JSON (json.dumps(sort_keys=True, default=str)) with SHA-256 d5afd0b2b16944fe744ef477099cce6ebc1edd1484779f49eba4c4a67fae5a6b, transcribed from the Kaggle export config.json with SHA-256 00bb8dcd491a8588e21bde671a9b3518870ae04078f73f9b78e989d1422f88c3; architecture compatibility fingerprint af663316e8bd; 18,774,756 parameters; loss = unweighted cross-entropy + mean foreground soft-Dice (eps 1e-6); identical for every arm (RRD MR-10); excluding the epoch count (epoch_budget) and early stopping (replaced by S6)', STATUS_PROPOSED_HERE, 'legacy config.json; draft §III-A; RRD MR-10', "REG-6; enforced in the training gate by CODE-2 version 3"),
    ProtocolParam("qualitative_example_rule", "predefined percentiles (best / median / worst), fixed before viewing results", STATUS_PROPOSED_DOCS, "RRD DL-04; EVAL-1 Q8, adopted in DD-12", "operational reading (DD-20): for the model and condition of a figure, best / median / worst are the cases at the maximum, the lower median and the minimum of the case-level mean Dice over WT, TC and ET; ties are broken by the SHA-256 of the case ID; code selects them from the per-case table before any image is viewed"),
)

# -- human approvals ----------------------------------------------------------
# Recorded from the explicit decision of 2026-10-17. Only these keys are
# approved; every other parameter keeps its proposal status above. Nothing is
# frozen. Changing this table is an amendment and must be logged.
APPROVED_DECISIONS: dict[str, tuple[str, ...]] = {
    "S13": ("confirmatory_test_cohort", "exposure_rule", "exposure_excluded_cases", "holdout_eligibility", "holdout_algorithm",
            "locked_test_set", "legacy_250_role", "validation_split", "grid_subset", "legacy_split_algorithm"),
    "S1": ("detection_case_quality", "aurc_ordering", "primary_detection_metric", "selective_dice_coverages"),
    "S2": ("h1_decision_rule",),
    "S4": ("sequence_dropout_p", "sequence_dropout_unit", "m3_includes_swap_and_contrast_absent_aug"),
    "S5": ("holm_family", "exploratory_conditions", "h2_decision_rule", "h3_decision_rule", "failure_threshold",
           "failure_threshold_sensitivity", "empty_et_failure_rule", "auroc_min_positives", "detection_condition_subset", "tail_threshold"),
    "S6": ("checkpoint_selection",),
    "S8": ("lesion_wise_definition",),
    "S8a": ("lesion_wise_hd95_distance",),  # approved 2026-10-17, after S8; same approver and date
    "B1a": ("locked_test_list",),  # the drawn hold-out's (n, SHA-256); approved 2026-10-17, after the draw
    "S9": ("non_inferiority_estimator", "non_inferiority_margin_points"),
    "S12": ("hd95_ref_empty_pred_nonempty_mm", "hd95_both_empty_mm", "hd95_pred_empty_ref_nonempty_mm", "hd95_nonempty_pairs", "hd95_distance_definition"),
    "D1": ("holdout_seed", "validation_split_seed", "grid_subset_seed"),
    "REG-1": ("epoch_budget",),
    "REG-2": ("training_seeds",),
    "REG-4": ("test_access_control",),
    "REG-3": ("worker_seeding",),
    "REG-5a": ("run_invalidation_criteria",),
    "REG-5b": ("retry_policy",),
    "REG-5c": ("compute_logging",),
    "REG-5d": ("artifact_retention",),
    "REG-6": ("training_recipe",),
    "B4": ("degradation_order", "degradation_seed", "absent_definition"),  # OA-51 (REG-7); register entry under G1-M3
    "REG-8": ("bias_field_swing_definition",),  # OA-52, option B-a
    "S7-M": ("noise_model", "blur_axis", "blur_method", "bias_field_order", "ghosting_axis", "ghosting_period", "ghosting_restore_halfwidth"),  # OA-53
    "S7": ("noise_sigma_x_brain_sd", "blur_slice_downsample_factor", "bias_field_peak_swing", "ghosting_intensity"),  # S7-LEVELS v1, OA-59 P3's rule applied to CAL-1
    "S10a": ("degradation_aug_probability",),  # OA-54
    "REG-9": ("m3_swap_contrast_absent_aug_probability",),  # OA-55
    "REG-10": ("degradation_combination_rule",),  # OA-56
    "M3-SAMPLER": ("degradation_training_seed_rule",),  # OA-57
    "SH-1": ("seed_handling",),  # EVAL-1 Q9-a; OA-50, approved 2026-11-08
    "B2": ("regions", "label_conventions", "dice_empty_rule", "unit_of_analysis", "not_reported"),  # G1-EVAL-A
    "B3-A": ("wilcoxon_zero_method", "hl_ci", "worst_decile_definition", "detector_threshold_fit_split"),  # G1-EVAL-A
    "E-p": ("pvalue_percentile_inversion", "pvalue_sidedness", "inference_min_patients"),  # G1-EVAL-A
    "B6-A": ("failed_case_policy", "systemic_failure_stop_rule", "qualitative_example_rule"),  # G1-EVAL-A
    "B1-FT": ("freeze_tag",),  # G1-EVAL-A
    "D3b-CL": ("case_list_retention",),  # G1-EVAL-A
    "S3": ("tta_passes", "tta_transforms", "tta_disagreement", "tta_volume_signal", "ensemble_size", "evaluation_budget_rule"),  # G1-EVAL-A
    "S11": ("entropy_band_voxels", "entropy_signal"),  # G1-EVAL-A
    "DG-10": ("dg10_sequence_subsets",),  # G1-EVAL-A
    "D3a": ("split_csv_commit", "external_case_count", "external_cohort"),  # G1-EVAL-A
}

APPROVAL_RECORDS: dict[str, tuple[str, str]] = {  # decision ID -> (approver, date): one record per decision (AR-01-A)
    "S13": ("Jagadish Sunil Pednekar", "2026-10-17"),
    "S1": ("Jagadish Sunil Pednekar", "2026-10-17"),
    "S2": ("Jagadish Sunil Pednekar", "2026-10-17"),
    "S4": ("Jagadish Sunil Pednekar", "2026-10-17"),
    "S5": ("Jagadish Sunil Pednekar", "2026-10-17"),
    "S6": ("Jagadish Sunil Pednekar", "2026-10-17"),
    "S8": ("Jagadish Sunil Pednekar", "2026-10-17"),
    "S8a": ("Jagadish Sunil Pednekar", "2026-10-17"),
    "B1a": ("Jagadish Sunil Pednekar", "2026-10-17"),
    "S9": ("Jagadish Sunil Pednekar", "2026-10-17"),
    "S12": ("Jagadish Sunil Pednekar", "2026-10-17"),
    "D1": ("Jagadish Sunil Pednekar", "2026-10-17"),
    "REG-1": ("Jagadish Sunil Pednekar", "2026-10-30"),
    "REG-2": ("Jagadish Sunil Pednekar", "2026-10-30"),
    "REG-4": ("Jagadish Sunil Pednekar", "2026-10-30"),
    "REG-3": ("Jagadish Sunil Pednekar", "2026-10-30"),
    "REG-5a": ("Jagadish Sunil Pednekar", "2026-10-30"),
    "REG-5b": ("Jagadish Sunil Pednekar", "2026-10-30"),
    "REG-5c": ("Jagadish Sunil Pednekar", "2026-10-30"),
    "REG-5d": ("Jagadish Sunil Pednekar", "2026-10-30"),
    "REG-6": ("Jagadish Sunil Pednekar", "2026-10-30"),
    "B4": ("Jagadish Sunil Pednekar", "2026-11-12"),
    "REG-8": ("Jagadish Sunil Pednekar", "2026-11-12"),
    "S7-M": ("Jagadish Sunil Pednekar", "2026-11-12"),
    "S7": ("Jagadish Sunil Pednekar", "2026-11-21"),
    "S10a": ("Jagadish Sunil Pednekar", "2026-11-12"),
    "REG-9": ("Jagadish Sunil Pednekar", "2026-11-12"),
    "REG-10": ("Jagadish Sunil Pednekar", "2026-11-12"),
    "M3-SAMPLER": ("Jagadish Sunil Pednekar", "2026-11-12"),
    "SH-1": ("Jagadish Sunil Pednekar", "2026-11-08"),
    "B2": ("Jagadish Sunil Pednekar", "2026-11-22"),
    "B3-A": ("Jagadish Sunil Pednekar", "2026-11-22"),
    "E-p": ("Jagadish Sunil Pednekar", "2026-11-22"),
    "B6-A": ("Jagadish Sunil Pednekar", "2026-11-22"),
    "B1-FT": ("Jagadish Sunil Pednekar", "2026-11-22"),
    "D3b-CL": ("Jagadish Sunil Pednekar", "2026-11-22"),
    "S3": ("Jagadish Sunil Pednekar", "2026-11-22"),
    "S11": ("Jagadish Sunil Pednekar", "2026-11-22"),
    "DG-10": ("Jagadish Sunil Pednekar", "2026-11-22"),
    "D3a": ("Jagadish Sunil Pednekar", "2026-11-22"),
}


def _apply_approvals(proposals: tuple[ProtocolParam, ...]) -> tuple[ProtocolParam, ...]:
    decision_of = {key: d for d, keys in APPROVED_DECISIONS.items() for key in keys}
    known = {p.key for p in proposals}
    unknown = sorted(set(decision_of) - known)
    if unknown:
        raise ValueError(f"approvals name unknown parameters: {unknown}")
    if set(APPROVAL_RECORDS) != set(APPROVED_DECISIONS):
        raise ValueError("every approved decision needs exactly one approval record")
    out = []
    for p in proposals:
        if p.key in decision_of:
            if p.value is None:
                raise ValueError(f"cannot approve {p.key!r}: it has no value")
            p = replace(p, status=STATUS_APPROVED, decision=decision_of[p.key], approved_by=APPROVAL_RECORDS[decision_of[p.key]][0], approved_on=APPROVAL_RECORDS[decision_of[p.key]][1])
        out.append(p)
    return tuple(out)


PARAMS: tuple[ProtocolParam, ...] = _apply_approvals(_PROPOSALS)
PARAMS_BY_KEY = {p.key: p for p in PARAMS}


def param(key: str):
    """Value of a protocol parameter; raises if it is still open."""
    p = PARAMS_BY_KEY[key]
    if p.status == STATUS_OPEN:
        raise LookupError(f"protocol parameter {key!r} is open (no value decided): {p.source}")
    return p.value


def review_status(key: str) -> str:
    return PARAMS_BY_KEY[key].review_status


def protocol_is_frozen() -> bool:
    """True only when every parameter is frozen. Read by the test-access guard;
    callers cannot assert it themselves."""
    return all(p.status == STATUS_FROZEN for p in PARAMS)


def params_table() -> list[dict]:
    return [{**asdict(p), "review_status": p.review_status} for p in PARAMS]


REGISTER_BEGIN = "<!-- BEGIN PARAMETER REGISTER (generated from ml/eval/protocol.py; do not edit by hand) -->"
REGISTER_END = "<!-- END PARAMETER REGISTER -->"


def register_markdown() -> str:
    """The parameter register as the Markdown table embedded in prereg_v1.md §15."""

    def cell(value) -> str:
        text = "—" if value is None else str(value)
        return text.replace("|", "\\|").replace("\n", " ")

    def approval(p: ProtocolParam) -> str:
        return f"{p.approved_by}, {p.approved_on} ({p.decision})" if p.approved_by else "—"

    lines = ["| Key | Status | Value | Source | Note | Approved by, date (decision) |", "|---|---|---|---|---|---|"]
    lines += [f"| `{p.key}` | **{p.review_status}** | {cell(p.value)} | {cell(p.source)} | {cell(p.note)} | {approval(p)} |" for p in PARAMS]
    return "\n".join(lines)


def register_sha256() -> str:
    """SHA-256 of the register table; the freeze manifest pins this value."""
    import hashlib

    return hashlib.sha256(register_markdown().encode("utf-8")).hexdigest()


def unresolved_keys() -> list[str]:
    return [p.key for p in PARAMS if p.status == STATUS_OPEN]


def write_register(path) -> None:
    """Replace the register block between the markers in `path` with the current table."""
    from pathlib import Path

    path = Path(path)
    text = path.read_text()
    start, end = text.index(REGISTER_BEGIN) + len(REGISTER_BEGIN), text.index(REGISTER_END)
    path.write_text(text[:start] + "\n" + register_markdown() + "\n" + text[end:])


# -- degradation conditions ---------------------------------------------------

GRADED_FAMILIES: dict[str, str] = {
    "noise": "noise_sigma_x_brain_sd",
    "blur": "blur_slice_downsample_factor",
    "bias": "bias_field_peak_swing",
    "ghost": "ghosting_intensity",
}
FAMILY_LABELS = {
    "absent": "Absent",
    "noise": "Noise",
    "blur": "Blur / low-res",
    "bias": "Bias field",
    "ghost": "Ghosting",
    "contrast_absent": "Contrast absent",
    "swap": "Swap",
    "absent_subset": "Absent (2 or 3 sequences)",
}


@dataclass(frozen=True)
class Condition:
    condition_id: str
    family: str
    sequence: str  # the affected sequence, or a pair for swaps
    level: int  # 1-3 for graded families, 1 otherwise
    parameter: object  # None while the family's parameters are open
    parameter_status: str
    primary: bool


def _build_conditions() -> tuple[Condition, ...]:
    out = []
    for seq in SEQUENCES:
        out.append(Condition(f"absent__{seq}", "absent", seq, 1, "zero-filled", PARAMS_BY_KEY["absent_definition"].status, True))
    for family, key in GRADED_FAMILIES.items():
        p = PARAMS_BY_KEY[key]
        for seq in SEQUENCES:
            for level in (1, 2, 3):
                value = p.value[level - 1] if p.value is not None else None
                out.append(Condition(f"{family}__{seq}__l{level}", family, seq, level, value, p.status, level == 3))
    out.append(Condition("contrast_absent__t1ce", "contrast_absent", "t1ce", 1, "T1ce replaced by T1", STATUS_PROPOSED_DOCS, True))
    out.append(Condition("swap__t2_flair", "swap", "t2<->flair", 1, "T2 and FLAIR exchanged", STATUS_PROPOSED_DOCS, True))
    out.append(Condition("swap__t1_t1ce", "swap", "t1<->t1ce", 1, "T1 and T1ce exchanged", STATUS_PROPOSED_DOCS, True))
    return tuple(out)


def _build_sequence_subsets() -> tuple[Condition, ...]:
    """DG-10: every pair and triple of sequences, zero-filled, in SEQUENCES order. Exploratory; never primary."""
    from itertools import combinations
    status = PARAMS_BY_KEY["absent_definition"].status
    return tuple(Condition("absent__" + "+".join(c), "absent_subset", "+".join(c), 1, "zero-filled", status, False)
                 for k in (2, 3) for c in combinations(SEQUENCES, k))


CLEAN = "clean"
CONDITIONS: tuple[Condition, ...] = _build_conditions()
SEQUENCE_SUBSET_CONDITIONS: tuple[Condition, ...] = _build_sequence_subsets()  # DG-10, outside the 55-condition grid
CONDITIONS_BY_ID = {c.condition_id: c for c in (*CONDITIONS, *SEQUENCE_SUBSET_CONDITIONS)}
PRIMARY_CONDITIONS: tuple[str, ...] = tuple(c.condition_id for c in CONDITIONS if c.primary)
VALID_CONDITION_IDS = frozenset({CLEAN, *CONDITIONS_BY_ID})


def conditions_table() -> list[dict]:
    return [asdict(c) for c in CONDITIONS]


# -- models and what each was trained on ------------------------------------

@dataclass(frozen=True)
class ModelArm:
    model_id: str
    description: str
    planned_seeds: int
    trained_on: dict  # family -> "seen" | "partial" | "unseen" | "unknown"
    note: str = ""


_ALL_FAMILIES = tuple(FAMILY_LABELS)


def _exposure(seen=(), partial=(), unknown=()) -> dict:
    out = {}
    for fam in _ALL_FAMILIES:
        out[fam] = "seen" if fam in seen else "partial" if fam in partial else "unknown" if fam in unknown else "unseen"
    return out


# The legacy recipe's own augmentation adds Gaussian noise (std 0.05 on
# z-scored intensities, p = 0.15 per training sample, all four channels at
# once and including background; notebook §10.3-10.4), comparable to noise
# level 1, so "noise" is partially seen by every arm built on it.
_BASE_NOTE = "baseline augmentation adds Gaussian noise std 0.05 (z-score units) to all four channels together with p=0.15, plus gamma (0.7-1.5) and intensity shift (std 0.1)"

MODEL_ARMS: tuple[ModelArm, ...] = (
    ModelArm("legacy_e28", "Existing epoch-28 checkpoint, selected on the 250-case set (selection-contaminated, DR-04). Not M0.", 1, _exposure(partial=("noise",)), _BASE_NOTE),
    ModelArm("M0", "Baseline recipe retrained under the locked protocol", 3, _exposure(partial=("noise",)), _BASE_NOTE),
    ModelArm("M1", "M0 + sequence dropout", 1, _exposure(seen=("absent", "absent_subset"), partial=("noise",)), _BASE_NOTE),
    ModelArm("M2", "M0 + degradation augmentation (noise, blur, bias, ghosting)", 1, _exposure(seen=("noise", "blur", "bias", "ghost"))),
    ModelArm("M3", "M0 + dropout + degradation augmentation, incl. swap and contrast-absent (D-09)", 3, _exposure(seen=("absent", "absent_subset", "noise", "blur", "bias", "ghost", "contrast_absent", "swap"))),
    ModelArm("B1", "nnU-Net 3d_fullres, same split, declared budget", 1, _exposure(partial=("noise", "blur")), "nnU-Net default augmentation includes Gaussian noise, blur and low-resolution simulation ([6]; research_papers/README item 15)"),
    ModelArm("B2", "Region-based (WT/TC/ET sigmoid) variant of M0", 1, _exposure(partial=("noise",)), _BASE_NOTE),
    ModelArm("B3", "Swin UNETR (optional)", 1, _exposure(unknown=_ALL_FAMILIES), "augmentation not yet specified"),
)
MODEL_ARMS_BY_ID = {m.model_id: m for m in MODEL_ARMS}


def exposure(model_id: str, condition_id: str) -> str:
    """'seen', 'partial', 'unseen' or 'unknown' for one arm and condition (MR-11)."""
    if condition_id == CLEAN:
        return "clean"
    return MODEL_ARMS_BY_ID[model_id].trained_on[CONDITIONS_BY_ID[condition_id].family]


# -- detectors ---------------------------------------------------------------

DETECTORS: dict[str, str] = {
    "entropy": "mean softmax entropy in the predicted tumour plus a boundary band",
    "tta_disagreement": "1 - mean pairwise Dice among TTA predictions",
    "ensemble_disagreement": "1 - mean pairwise Dice among the 3 seed models",
    "tta_volume_variance": "coefficient of variation of predicted TC volume across TTA passes",
}

# -- evidence classes ---------------------------------------------------------

EVIDENCE_CONFIRMATORY = "confirmatory"
EVIDENCE_EXPLORATORY_CONTAMINATED = "exploratory_selection_contaminated"
EVIDENCE_DEVELOPMENT = "development"  # pipeline development on training / validation / synthetic data
EVIDENCE_LABELS = {
    EVIDENCE_CONFIRMATORY: "Confirmatory (locked protocol)",
    EVIDENCE_EXPLORATORY_CONTAMINATED: "EXPLORATORY - selection-contaminated, not a test result",
    EVIDENCE_DEVELOPMENT: "DEVELOPMENT - not confirmatory evidence",
}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Regenerate the parameter register in prereg_v1.md")
    parser.add_argument("--write-register", required=True, help="path to docs/research/prereg_v1.md")
    write_register(parser.parse_args().write_register)
