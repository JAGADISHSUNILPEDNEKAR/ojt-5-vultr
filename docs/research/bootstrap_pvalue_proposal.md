# Proposal: p-values from bootstrap tests (H2 per-region claims, H3) — PROPOSED, not approved, not implemented

**Status.** This is a proposal for review, dated 2026-10-17. It is not in the protocol register and not implemented. `ml/eval/hypotheses.py` returns `BOOTSTRAP_P_BLOCKER` wherever this p-value is needed, and H3's decision is `None` until a method is approved.

**Reviewed 2026-10-17:** `bootstrap_pvalue_review.md` (pilot simulations; corrections to §2–§4 of this proposal; decisions needed). This proposal's text is unchanged pending your decision.

**Corrected 2026-10-17, after the calibration study (`bootstrap_calibration_report.md`).** Five statements below are inaccurate. Their original wording is kept and marked **[C1]–[C5]**, and §0 corrects them. The candidate method itself (formula, resampling, B, seed, ties, Holm families) is unchanged, and the proposal is still PROPOSED.

## 0. Corrections (2026-10-17)

| # | Original statement | Correction |
|---|---|---|
| C1 | §2: the method is presented as a test of "H₀: θ = 0", with the p-value read off the bootstrap distribution | **This is not a null-distribution test.** The bootstrap distribution of θ* is centred near θ̂; it is not generated under H₀. The p-value is the **inversion of the equal-tailed percentile interval**: up to the +1 and the quantile interpolation, it is the smallest α at which the (1 − α) percentile interval excludes 0. H₀: θ = 0 is still the hypothesis being judged, but calibration under H₀ is not a property of the construction. It is asymptotic (the percentile method's justification) and has to be shown by simulation (calibration report §3–§4). |
| C2 | §2: P₋ = (1 + #{θ*_b ≤ 0}) / (B + 1), and "Why this method" 1: "up to the +1 correction" | **The +1 confers no exactness.** (1 + #)/(B + 1) is exact for permutation and randomisation tests, where the observed statistic is exchangeable with the replicates under H₀. Bootstrap replicates are not. Here the +1 only prevents p = 0, bounds p ≥ 2/(B + 1) ≈ 2.0 × 10⁻⁴, and is slightly conservative. |
| C3 | "Why this method" 1: "p < 0.05 exactly when the equal-tailed 95% percentile interval excludes 0"; §6: "p < 0.05 if and only if the 95% CI excludes 0" | **One direction only.** With `numpy.quantile` (linear interpolation) and strict comparison with 0, p < α implies that the (1 − α) interval excludes 0, for every B and α. The converse fails in a band about one replicate wide (review §3). So H3's condition "Holm-adjusted p < 0.05 **and** the CI excludes 0" can never conflict: the p condition implies the CI condition. The §6 test should be the one-way property, which `tests/test_bootstrap_calibration.py` now checks. |
| C4 | §4: permutation is "not defined … for differences of worst-decile means (H2)" | **It is defined for H2**: swap the arms within each patient and recompute both worst deciles. The real objection is that it tests the **sharp** null (the arms exchangeable within every patient), not the preregistered weak null θ = 0. It stays unsuitable for H3, where the detector scores are on different scales. |
| C5 | §2: "Degenerate resamples: Not possible" | Each resample's statistic is always defined, but the bootstrap **distribution** can be degenerate (every θ* equal) or carry a large mass at exactly 0, for example when conditions saturate (10% or more of patients at Dice 0 in both arms). A degenerate distribution gets p = 1, a zero-width CI and the status `degenerate`; it never supports a claim. The tie mass #{θ* = 0}/B is reported with every p. |

## 1. The gap

The approved decision rules need two p-values that the register does not define:
- **H3** (S5): "the Holm-adjusted (over these 2 contrasts) paired-bootstrap test significant and the difference's 95% CI excluding 0";
- **H2's per-region "partially supported" claims** (S5): "Holm over 3 for the worst-decile tests".

The register fixes the bootstrap *confidence interval*: percentile, 10,000 resamples, `numpy.random.default_rng(seed=0)`, patients resampled with replacement (`bootstrap_resamples`, `bootstrap_method_and_seed`; B3, PROPOSED). It does not fix how a *p-value* is obtained from the bootstrap. H2's main claim (an intersection–union test on CIs) and H1 (Wilcoxon) do not need one.

## 2. Proposed method: two-sided percentile-bootstrap test inversion, patient-clustered

| Element | H2, per-region worst-decile test | H3, detector contrast |
|---|---|---|
| **Estimand θ** | The mean over the 23 primary conditions of worst-decile Dice(M3, c) − worst-decile Dice(M0, c), per region, on the locked hold-out. Worst decile = the mean of the worst ⌈n/10⌉ patients. | AURC(entropy) − AURC(detector), pooled over the 24 detection-subset conditions; risk = 1 − min(ET Dice, TC Dice) (S1); M0. Positive means the detector is better. |
| **Resampling unit** | The patient. Each draw takes all of a patient's conditions and both arms together. | The patient. Each draw takes all 24 of a patient's conditions and its risk, entropy score and detector score together. |
| **Null hypothesis** | H₀: θ = 0 **[C1]** | H₀: θ = 0 **[C1]** |
| **Tails** | Two-sided. The claim also needs θ̂ > 0, as H1 needs HL(d) > 0. | Two-sided. The claim also needs θ̂ > 0. |
| **p-value** | p = min(1, 2 · min(P₋, P₊)), with P₋ = (1 + #{θ*_b ≤ 0}) / (B + 1) and P₊ = (1 + #{θ*_b ≥ 0}) / (B + 1) **[C2]** | same |
| **Confidence interval** | Equal-tailed 95% percentile interval of θ*. This is the interval already implemented for H2's intersection–union test. | same |
| **Ties** | A resample with θ*_b exactly 0 counts in *both* tails, which is conservative. | same. Tied detector scores within a resample keep the approved block-averaged risk (S1 `aurc_ordering`). |
| **Resamples and seed** | B = 10,000; `numpy.random.default_rng(0)`. One B × n index matrix per hypothesis, shared by all 3 regions (common random numbers). | One index matrix shared by both contrasts. |
| **Degenerate resamples** **[C5]** | Not possible: the worst-decile mean is always defined. If one ever were undefined, it would be counted and reported, never dropped. | Not possible: AURC is always defined. Same rule. |

**Why this method:**
1. **It agrees with the interval already in use.** With this p-value, p < 0.05 exactly when the equal-tailed 95% percentile interval excludes 0, up to the +1 correction and quantile interpolation. H3's rule asks for both. A borderline case where the two disagree is therefore not supported, which is the conservative outcome. **[C2, C3]**
2. **It adds nothing new.** It uses the same patient-clustered resampling, B and seed as the CIs, and assumes no distribution.
3. **It can resolve the thresholds.** The smallest attainable p is 2 / (B + 1) ≈ 2.0 × 10⁻⁴. The Holm thresholds needed are 0.025 for 2 tests and 0.0167 for 3. Near p = 0.05, the Monte Carlo standard error is √(p(1 − p)/B) ≈ 0.0022.

## 3. Compatibility with the approved multiplicity corrections (S5)

- **H3.** Holm over its 2 contrasts (TTA vs entropy, ensemble vs entropy) uses the two p-values above. H3 is supported if, for at least one contrast, θ̂ > 0, the Holm-adjusted p < 0.05 and the 95% CI excludes 0. Holm is valid under any dependence, and the two contrasts are dependent: they share the entropy baseline and the patients.
- **H2.**
  - The main claim stays the intersection–union test of non-inferiority × 3 and worst-decile gain × 3 on CIs; no p-value enters it.
  - The per-region "partially supported" claims use Holm over the 3 worst-decile p-values. A region is partially supported if its Holm-adjusted p < 0.05, θ̂ > 0, and non-inferiority holds in that region.
- **Unaffected:** H1 (two-sided Wilcoxon, Holm over 3) and tier 2 (Wilcoxon, Holm over 69 per contrast).

## 4. Alternatives considered

| Alternative | Why not proposed |
|---|---|
| Null-shifted bootstrap: p = #{\|θ* − θ̂\| ≥ \|θ̂\|} / B | It can disagree with the percentile interval that the H2 and H3 rules already use. |
| One-sided p-value | It halves p, which is inconsistent with the two-sided CI and with H1's two-sided convention. A direction requirement does the same job transparently. |
| BCa intervals and p-values | Better small-sample coverage, but it needs a patient jackknife, and the register fixes the percentile method. It could be proposed as a sensitivity analysis. |
| Permutation / sign-flip test | Natural for per-patient paired differences, but not defined for the pooled AURC (H3) or for differences of worst-decile means (H2), which are not means of per-patient differences. **[C4]** |

## 5. Limitations

- **Approximate.** The test is approximate; percentile intervals can under-cover for skewed statistics.
- **Thin tail for H2.** The worst-decile statistic rests on about 25 of the 250 hold-out patients, so H2's per-region tests have modest power.
- **No reference implementation.** These are new code paths with no external reference to check them against.

## 6. If approved

- **Register.** Add a key (for example `bootstrap_test_pvalue`) holding this definition, under the approving decision.
- **Implementation.** Replace `BOOTSTRAP_P_BLOCKER` in `ml/eval/hypotheses.py` with the computation, through one shared index matrix per hypothesis.
- **Tests:**
  - p < 0.05 if and only if the 95% CI excludes 0, on synthetic data away from the boundary; **[C3]**
  - a symmetric null gives p near 1, and a strong effect gives p = 2 / (B + 1);
  - exact-zero resamples are counted in both tails;
  - common random numbers across regions and contrasts;
  - the Holm decisions for H2 and H3 on hand-built examples.
