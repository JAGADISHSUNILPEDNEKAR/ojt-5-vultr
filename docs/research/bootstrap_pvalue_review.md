# Statistical review: bootstrap p-values for H2's per-region claims and H3 (2026-10-17)

**Status.** This reviews `bootstrap_pvalue_proposal.md`, which remains PROPOSED. Nothing here is approved, registered or implemented, and `ml/eval/hypotheses.py` is unchanged: it still returns `BOOTSTRAP_P_BLOCKER`. The pilot simulations in §7 used synthetic data only. Their script lives outside the repository; §9 specifies the full study to run before approval.

**Verdict.**
- **The method is defensible.** The proposed p-value can be justified as the **inversion of the percentile interval** that the H2 and H3 rules already use.
- **The pilot supports it.** It was calibrated for H3 and for continuous H2 outcomes, and conservative, never liberal, when Dice values pile up at 0 (§7).
- **The proposal needs corrections.** Three of its statements are wrong (§2–§4).
- **A calibration gate is needed.** It must be pre-specified and run before any hold-out evaluation (§8).
- **A new design issue:** the worst-decile estimand saturates when 10% or more of patients fail in both arms (§7, finding 4).

The decisions that are yours to make are listed in §10.

## 1. Estimands and null hypotheses

All quantities are on the locked hold-out (n patients) and use seed-averaged per-patient Dice. The patient is the sampling unit; a patient's conditions, arms and detector scores are dependent.

**H2, per region r ∈ {WT, TC, ET}.**
- Estimand: θ_r = (1/23) Σ_c [WD_c(M3) − WD_c(M0)] over the 23 primary conditions c, where WD_c(arm) is the mean of the ⌈n/10⌉ lowest per-patient Dice values.
- Population analogue: the condition-averaged difference of lower-tail means, CVaR₀.₁ (the mean of the worst 10% of the patient distribution).
- Null: H₀,r: θ_r = 0. This is a **weak** null: the two lower-tail means are equal, but the two distributions may otherwise differ.
- Claim: θ_r > 0.
- **The arms' worst deciles are usually different patients, so θ_r is not a mean of per-patient differences.**

**H3, per detector d ∈ {TTA disagreement, ensemble disagreement}.**
- Estimand: θ_d = AURC(entropy) − AURC(d).
  - Each AURC is computed over the N = 24n pooled (patient, condition) pairs of the detection subset.
  - Risk = 1 − min(ET Dice, TC Dice) (S1); confidence = −score; tied confidence values get block-averaged risk (S1 `aurc_ordering`).
- Population analogue: the AURC functional of the joint distribution of (risk, score) under patient sampling.
- Null: H₀,d: θ_d = 0 (equal AURC; also a weak null).
- Claim: θ_d > 0, i.e. the detector ranks failures better than entropy.

## 2. Is the proposed tail-proportion p-value calibrated under the null?

**What it is.** p = min(1, 2·min(P₋, P₊)), with P₋ = (1 + #{θ*_b ≤ 0}) / (B + 1) and P₊ = (1 + #{θ*_b ≥ 0}) / (B + 1), computed on the patient-clustered bootstrap distribution of θ*. That distribution is centred near θ̂, **not generated under H₀**. Up to the +1, p is the smallest α at which the equal-tailed (1 − α) percentile interval excludes 0. It is a *percentile-interval inversion*, not a null-distribution test.

**Why it can be calibrated.**
- It inherits the percentile method's justification: if √n(θ̂ − θ) is asymptotically normal and the patient bootstrap is consistent for it, P(p ≤ α | H₀) → α. Two-sided percentile intervals for smooth statistics have coverage error of order n⁻¹. Calibration is therefore an **asymptotic** property, and its accuracy at n = 250 depends on the statistic:
  - **H3 (AURC).** A smooth, rank-based functional, like AUC. The cluster bootstrap is consistent; no special concern.
  - **H2 (worst decile).** An L-statistic with a quantile cut. The plug-in lower-tail mean is asymptotically normal when the 10% quantile is unique. Point masses at 0 (failures) and 1 (both empty) do not break uniqueness; only a gap in the Dice distribution exactly at its 10% quantile would. When 10% or more of patients fail under a condition, the 10% quantile sits on the point mass at 0, and that condition's worst-decile mean is 0 in almost every resample: a degenerate but harmless contribution. However, the bootstrap of "the k smallest values" is **biased downward** in finite samples, because resamples duplicate the lowest patients. In a difference of two arms that bias cancels only when the arms' lower tails have the same shape. Under the weak null they need not. That is the scenario that needs checking (§8, §9).
- **Centring.** A null-centred test approximates the null distribution of θ̂ by θ* − θ̂, assuming the sampling distribution of θ̂ − θ is shift-invariant. The tail-proportion p makes no such assumption, but it relies on the percentile assumption: some monotone transformation makes the distribution symmetric and pivotal. Neither is exact. They agree when the bootstrap distribution is symmetric around θ̂.
- **The +1 does not make the test exact. The proposal should stop implying it does.** In permutation and randomisation tests, (1 + #)/(B + 1) is exact because, under H₀, the observed statistic is exchangeable with the replicates. Bootstrap replicates are not drawn under H₀, and θ̂ is not exchangeable with θ*. Here the +1 only prevents p = 0, bounds p ≥ 2/(B + 1), and is slightly conservative.
- **Monte Carlo error at B = 10,000.** The standard error of p near 0.05 is about 0.0022. The smallest attainable p, 2.0 × 10⁻⁴, is far below the Holm thresholds (0.025 for 2 tests, 0.0167 for 3).

## 3. Does "p < 0.05" correspond to "the 95% percentile CI excludes 0"?

Under the exact implemented procedure (`numpy.quantile`, linear interpolation at position h = (B − 1)·α/2, endpoints compared strictly with 0), the answer is **one direction only**.

- **p < α ⇒ the (1 − α) interval excludes 0, for every B and α.**
  - Let k = #{θ*_b ≤ 0}. Then p < α via the lower tail ⇔ k < (B + 1)α/2 − 1 = h + α − 1 < h.
  - So all replicates at index ≥ k are positive, including the order statistics at ⌊h⌋ and ⌈h⌉.
  - So the interpolated lower endpoint is > 0. The upper tail is symmetric.
  - This holds at the Holm-adjusted levels too.
- **The converse fails in a band about one replicate wide.**
  - For B = 10,000 and α = 0.05: when exactly 250 replicates are ≤ 0, the endpoint 0.025·θ*₍₂₄₉₎ + 0.975·θ*₍₂₅₀₎ can be positive while p = 2·251/10,001 = 0.0502.
- **Numerical check.** 20,000 constructed bootstrap vectors were tested, with B ∈ {999, 1,999, 10,000}, α ∈ {0.05, 0.025, 0.0167}, ties, point masses at 0 and adversarial boundary cases. There were **0** violations of the implication and 1,258 boundary cases of the converse, almost all from the deliberately adversarial construction.

**Consequences.**
- The proposal's "p < 0.05 exactly when the interval excludes 0" should become the one-way implication.
- H3's rule asks for "Holm-adjusted p < 0.05 **and** the CI excludes 0". Because p_Holm ≥ p, the CI condition is *implied* by the p condition, so the two can never conflict. With a null-centred p they could.

## 4. Alternatives

| Method | Null it tests | Assumptions | H2 | H3 | Fit with the approved CI-based rules |
|---|---|---|---|---|---|
| **Percentile inversion (proposed)** | weak θ = 0 | asymptotic normality; consistent patient bootstrap; percentile (transformation) assumption | yes | yes | It is the step-down inversion of the percentile intervals the rules use, so it is consistent with them by construction (§3) |
| Null-centred (basic) bootstrap, p = (1 + #{\|θ* − θ̂\| ≥ \|θ̂\|})/(B + 1) | weak | the distribution of θ̂ − θ is shift-invariant | yes, but power 0 with point masses (§7) | yes | Inverts the *basic* interval, which is skewed the opposite way. It can disagree with the percentile CIs in the rules. |
| BCa inversion | weak | smooth statistic; bias and acceleration estimated by a patient jackknife | the jackknife is unreliable for quantile-based statistics | yes | Better small-sample coverage; replaces the percentile CI in the rules too |
| Studentised (bootstrap-t) | weak | smooth statistic; a reliable per-resample SE (nested bootstrap, since the jackknife is inconsistent for quantile statistics) | costly (about B × 200 evaluations) | feasible | Second-order accurate for smooth statistics; also changes the interval |
| Within-patient arm swap (permutation), H2 | **sharp**: M0 and M3 exchangeable within every patient (no effect at all) | exchangeability; exact for the sharp null | defined (swap arms per patient, recompute both worst deciles) | not meaningful: entropy and disagreement live on different scales, and "identical detectors" is not the preregistered null | Tests a different, stronger null. Under the weak null it can be liberal or conservative unless studentised (Chung & Romano, 2013) |
| CI-only inference | — | — | — | — | Holm needs p-values. Applying Holm to intervals means building intervals at the adjusted levels, which is test inversion, i.e. the proposed p |

**Correction to the proposal's §4.** It says permutation is "not defined" for H2. It is defined: arms can be swapped within patients for any statistic. The real objection is that it tests the sharp null rather than the preregistered weak null θ = 0.

## 5. Paired structure and dependence

- **Resampling.** Each replicate draws one patient index vector and applies it to every condition and both arms (H2), or to every condition and all three planes: risk, entropy, detector (H3). `patient_cluster_bootstrap` does this already: it indexes axis 0 of a patients × conditions × arms/planes array. Pairing and within-patient dependence are preserved.
- **Common random numbers.** One B × n index matrix per hypothesis, shared by the 3 regions (H2) and the 2 contrasts (H3). Members of a Holm family then share Monte Carlo noise. Holm's validity needs no independence; sharing only removes spurious Monte Carlo differences in ordering.
- **Non-inferiority intervals.** These come from `stats.bootstrap_ci`, which draws indices in chunks, so they do not share the index matrix of the H2 gain test. This is acceptable, because the intersection–union claim uses intervals only. Unifying the draws is optional.

## 6. Ties, degenerate distributions, missing outcomes, too few patients (proposed handling)

| Situation | Handling |
|---|---|
| θ*_b exactly 0 (ties) | Counted in **both** tails (conservative). The tie mass #{θ*_b = 0}/B is reported. AURC ties within a resample are block-averaged (S1). |
| θ̂ = 0 | p = 1 automatically (both tails hold at least about half the replicates); the direction requirement fails; not supported. |
| Degenerate bootstrap (all θ*_b equal) | p = 1 and a zero-width CI; the status `degenerate` is recorded; not supported. |
| Undefined statistic in a resample | Not possible for these statistics (worst-decile mean and AURC are always defined). If it ever occurred, it would be counted and reported, never dropped. |
| Missing outcomes | Never dropped. A failed inference is scored by `failed_case_policy` (B6, PROPOSED) as an empty prediction. An incomplete patient makes the test refuse to run (current behaviour of `_cube`). |
| Too few patients | **Decision needed.** Proposal: H2 p-values only if n ≥ 100, so the worst decile has at least 10 patients (the hold-out has n = 250, k = 25); H3 p-values only if n ≥ 30 patients. Otherwise the status is `insufficient patients` and the claim is not supported. |
| External cohort (BraTS-Africa) | Unchanged: H3's external clause uses the CI only, so no p-value is needed there. |

## 7. Pilot simulation (synthetic; n = 250; B = 999; percentile p as proposed, plus alternatives)

- **Settings.** n = 250 patients; 23 (H2) or 24 (H3) conditions with patient random effects; B = 999 (the final method uses 10,000); 300 replicates per null scenario and 200 per alternative.
- **Monte Carlo SE of a rejection rate.** ±0.013 at α = 0.05, ±0.009 at 0.025 and ±0.007 at 0.0167.
- **Scenarios.** All nulls are *exchangeable*: arms or detectors identically distributed within patients, so θ = 0 by symmetry.
- **Script.** `simulate.py` (SHA-256 `714d3590…`) lives in the session scratch directory, not in the repository; it would be rewritten as part of §9.

Rejection rates at α = 0.05 / 0.025 / 0.0167:

| Scenario | θ | Percentile p (proposed) | Null-centred bootstrap p | Arm-swap permutation (H2) | 95% CI excludes 0 |
|---|---|---|---|---|---|
| H2 null, continuous Dice | 0 | **0.050 / 0.027 / 0.020** (KS uniformity p = 0.11) | 0.063 / 0.033 / 0.017 | 0.057 / 0.023 / 0.013 | 0.057 |
| H2 null, zero-inflated (14% of patients at Dice 0 per arm) | 0 | **0.000 / 0.000 / 0.000** | 0.000 / 0.000 / 0.000 | 0.053 / 0.023 / 0.020 | 0.000 |
| H2 alternative, continuous (θ̂ ≈ +0.033) | > 0 | 1.00 | 1.00 | 1.00 | 1.00 |
| H2 alternative, zero-inflated (failures 14.1% → 12.3%; θ̂ ≈ +0.004) | > 0 | **0.43 / 0.24 / 0.19** | **0.00 / 0.00 / 0.00** | 0.53 / 0.42 / 0.37 | 0.47 |
| H3 null, exchangeable detectors | 0 | **0.053 / 0.010 / 0.007** (KS p = 0.46) | 0.063 / 0.017 / 0.007 | — | 0.063 |
| H3 alternative (θ̂ ≈ +0.010) | > 0 | 0.99 / 0.99 / 0.99 | 0.99 / 0.99 / 0.99 | — | 0.99 |

**Findings.**
1. **Percentile p (proposed).** Calibrated in the continuous H2 null and the H3 null. *Conservative*, never anti-conservative, when the worst decile sits on the point mass at 0. In all 1,500 replicates, p < 0.05 never occurred with a CI that included 0. The reverse (CI excludes 0 but p ≥ 0.05) occurred 12 times, the boundary band of §3, which is wider at B = 999.
2. **Null-centred bootstrap p.** No better calibrated in the continuous cases (0.063 at α = 0.05, within Monte Carlo error), and it **fails completely with point masses**: power 0 in the zero-inflated alternative. Every replicate at the atom satisfies \|θ* − θ̂\| ≥ \|θ̂\|. Not recommended.
3. **Arm-swap permutation.** Calibrated for its *sharp* null in both H2 nulls, and more powerful under zero inflation (0.53 vs 0.43). But it tests "no effect at all", not the preregistered θ = 0 (§4).
4. **The estimand saturates, which is a design issue rather than a p-value issue.** When 10% or more of patients have Dice 0 in *both* arms under a condition, both worst-decile means are 0, and that condition adds nothing to θ, however much M3 lowers its failure rate. In the zero-inflated alternative, M3 cut failures from 14.1% to 12.3%, yet θ was only about +0.4 Dice points. Degraded conditions with many failures (for example ET with T1ce absent) may well be in this regime. This bears on the power of H2 and on what H2 measures. It is listed as a decision (§10 item 7); nothing has been changed.
5. **Not covered by the pilot** (all are in §9):
   - non-exchangeable weak nulls, the case most likely to reveal miscalibration (§2);
   - smaller H2 effects in the continuous case;
   - B = 10,000;
   - correlated regions and the Holm family-wise error;
   - n = 95.

## 8. Recommendation

Adopt the **two-sided percentile-inversion p-value**, patient-clustered, with these amendments:

1. **Justification.** State it as the inversion of the percentile interval used by the H2 and H3 rules, valid asymptotically. Drop the implied exactness of the +1: it only prevents p = 0.
2. **CI correspondence.** Replace "p < 0.05 exactly when the interval excludes 0" with the one-way implication (§3), and note that H3's CI condition is implied.
3. **Permutation.** Correct the statement in the proposal's §4 (§4 above).
4. **Reproducibility.**
   - B = 10,000 and `numpy.random.default_rng(0)` (`bootstrap_resamples`, `bootstrap_method_and_seed`; B3, PROPOSED);
   - **one B × n index matrix per hypothesis**, with its SHA-256 recorded next to the results, along with the NumPy version;
   - each test reports p, the CI, the tie mass and a status (`ok`, `degenerate`, `insufficient patients`).
5. **Calibration gate, pre-specified before any hold-out result.** Run the simulation study of §9 at B = 10,000. If, in any pre-specified null scenario, a statistic's rejection rate at α ∈ {0.05, 0.025, 0.0167} exceeds α + 2 Monte Carlo SE, that statistic switches to the pre-specified fallback (**BCa inversion** for H3; for H2, see §10 item 2). The study uses synthetic data only, so the switch cannot depend on hold-out results.

**Holm integration (families unchanged):**
- **H3.** Holm over {p_TTA, p_ensemble}. Supported if, for some d, θ̂_d > 0 and p_Holm,d < 0.05 (the CI condition is then implied).
- **H2.** The main claim stays the intersection–union test on intervals (no p-value). Per-region "partially supported": Holm over {p_WT, p_TC, p_ET}, with θ̂_r > 0 and p_Holm,r < 0.05 (plus non-inferiority in region r; §10 item 4).
- **Unchanged:** H1 (Wilcoxon, Holm over 3) and tier 2.

## 9. Test plan

**Unit tests** (deterministic, fast; to add with the implementation once approved):
1. **Implication:** p < α ⇒ the (1 − α) percentile interval excludes 0, as a property test over random and adversarial bootstrap vectors, for B ∈ {999, 10,000} and α ∈ {0.05, 0.025, 0.0167}.
2. **Bounds:** p ∈ [2/(B + 1), 1]. A strong effect gives exactly 2/(B + 1); all replicates equal to 0 give p = 1 with status `degenerate`.
3. **Ties:** exact zeros count in both tails; the tie mass is reported.
4. **Reproducibility:** the same seed gives the same index-matrix SHA-256 and the same p; all members of a Holm family share one matrix.
5. **Clustering:** a patient's conditions and arms stay together. Two identical planes give an exact zero difference in every replicate; this extends the existing test.
6. **Refusals:** an incomplete patient refuses; n below the minimum gives `insufficient patients`.
7. **Holm decisions:** hand-built H2 and H3 examples, including H3's implied CI condition.
8. **Saturation:** a condition where 10% or more of patients fail in both arms contributes exactly 0 to θ, and this is reported as `saturated_conditions`.

**Simulation study** (synthetic; required before approval):
- **Design:** n = 250 (H2 and H3) and n = 95 (the external-size check, H3 CI coverage only); 23 or 24 conditions with patient random effects; Dice generated through a logit model with point masses (shared and arm-specific failures at 0, both-empty at 1).
- **Null scenarios:**
  - exchangeable arms or detectors;
  - **non-exchangeable weak nulls**, with the arms' lower-tail shapes differing but θ = 0, the parameter set by a 10⁶-patient pilot to |θ| < 10⁻⁴;
  - heavy zero inflation (30%), where the 10% quantile sits on the atom;
  - coarse Dice values (ties).
- **Alternative scenarios:** worst-decile gains of 1, 2 and 3 Dice points; AURC differences of 0.005, 0.01 and 0.02.
- **Replication:** R = 2,000 per null scenario (Monte Carlo SE at α = 0.05 ≈ 0.005) and R = 500 per alternative. B = 2,000 for the size sweep, plus a confirmation subset at B = 10,000. The "warp-speed" method (one bootstrap draw per replicate; Giacomini, Politis & White, 2013) can screen many scenarios cheaply.
- **Metrics:**
  - rejection rates at 0.05, 0.025 and 0.0167;
  - p-value uniformity (KS) under the null;
  - family-wise error of the Holm families under the global null (2 contrasts for H3; 3 regions for H2, which are correlated, so they are generated jointly);
  - power;
  - interval coverage of θ.
- **Acceptance:** rejection rate ≤ α + 2 Monte Carlo SE in every null scenario. If a statistic fails, its pre-specified fallback applies (§8.5).

## 10. Decisions needed from you

1. **Method.** Approve the percentile-inversion p-value with the amendments in §8, or choose an alternative from §4 (basic, BCa or bootstrap-t), which would also change the intervals in the rules.
2. **Calibration gate and fallbacks.**
   - Pre-specify the acceptance criterion (§9).
   - Choose H3's fallback: BCa is recommended.
   - Choose H2's fallback. The jackknife is unreliable for worst-decile statistics, so the options are: (a) a bootstrap-t with a nested-bootstrap SE; (b) BCa with acceleration estimated from the bootstrap distribution; (c) report H2's per-region claims as descriptive only if calibration fails.
3. **Tails.** Two-sided p plus a direction requirement (recommended; consistent with the two-sided 95% intervals and with H1), or one-sided.
4. **H2 per-region "partially supported".** Must region r also be non-inferior? The approved `holm_family` text does not say.
5. **Minimum sample sizes** for reporting p-values: n ≥ 100 for H2 and n ≥ 30 for H3 are proposed.
6. **Common index matrix** per hypothesis (recommended), and confirmation of B = 10,000 and seed 0 (B3, still PROPOSED).
7. **The worst-decile estimand saturates** (§7, finding 4). Options:
   - (a) keep H2 as approved, and report per condition how many patients fail in each arm and which conditions are saturated (recommended at minimum);
   - (b) also pre-specify a sensitivity estimand that does not saturate. The approved fraction of patients with Dice < 0.5 (`tail_threshold`, S5) is already reported and could serve, with the same patient-clustered inference.

   Changing H2's decision rule itself would be an amendment to S5, and is yours to decide.
