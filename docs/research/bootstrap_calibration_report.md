# Synthetic calibration of the proposed H2/H3 bootstrap inference (2026-10-18)

**Status.**
- **Evidence for review only.** No method is approved, registered, implemented or recommended here.
- **Unchanged:** `ml/eval/hypotheses.py` (it still returns `BOOTSTRAP_P_BLOCKER`), the protocol register, `prereg_v1.md` and `bootstrap_pvalue_proposal.md`.
- **Synthetic only.** No MRI, masks, predictions, case lists or hold-out data were read.
- **Scope.** Results are observed values from the completed study unless explicitly marked *preliminary*.

Related: `bootstrap_pvalue_proposal.md` (the candidate) and `bootstrap_pvalue_review.md` (the review that specified this study).

## 1. Provenance

| Item | Value |
|---|---|
| Script | `ml/eval/bootstrap_calibration.py`, SHA-256 at launch `06b77ddc565ee38d930d10ebfb0bd944fe5a6c36ccb75fb53b037be2fd183511`. A read-only copy is kept next to the outputs. |
| Post-run edits | Rendering only: `supplementary_tables` (the §3.1 pooled table, §6.3 and the §5 all-regions column). Trial, scenario and statistic code is identical to the launch copy (§11). |
| Environment | Python 3.14.4, NumPy 2.5.3, SciPy 1.18.1; Apple M1, 8 GB; 7 worker processes, one BLAS thread each |
| Run | Launched 2026-10-17T16:29:03Z. Worker pool 16:36:50Z–21:35:57Z. Wall 5.11 h; 34.8 worker CPU-hours under load (§9). |
| Outputs (outside the repository) | `~/ojt5_synthetic_runs/bootstrap_calibration_2026-10-17/`: `full.json` (SHA-256 `62fdb2ac…`), `full.json.rows.jsonl` (one row per trial, `de93581c…`), `full.log`, `health.log`, `population_check.md`, `tables_with_supplement.md` |
| Bootstrap index matrices (B = 10,000, `default_rng(0)`) | n = 95 `52df2240…`; 100 `9a4c4aea…`; 151 `f186d143…`; 250 `d5c4926d…` |
| Completeness | 46 of 46 scenarios; all 35,850 expected (scenario, seed) pairs present exactly once; no missing, extra or duplicated rows. The trial counts in `full.json` equal the definitions. |
| Reproduce | `OMP_NUM_THREADS=1 python -m ml.eval.bootstrap_calibration --profile full --workers 7 --benchmark --out full.json`, then `--tables full.json` and `--population-check full.json` |

**Deviation: the first run was lost.**
- The first launch (2026-10-17T10:20Z) wrote to the session's temporary directory.
- The laptop then slept repeatedly, including two "Dark Wake Thermal Emergency" sleeps, and was force-rebooted at 16:16Z. The boot wiped that directory, so nothing from the first run survives.
- The study was relaunched with an identical configuration, writing to a persistent directory, detached from the session and with sleep inhibited. The relaunch logged no thermal warnings, sleeps or stalls.

**Cross-check against the first run.**
- **Matched:** the first five scenarios reproduced all 45 rejection counts recorded from the first run exactly: 3 regions × (percentile at 0.05 and 0.0167, BCa at 0.05) × 5 scenarios.
- **Unverifiable:** **only these five scenarios could be compared**; the other 41 have no pre-reboot record.

## 2. Design

**Candidate procedure** (`bootstrap_pvalue_proposal.md` with its corrections C1–C5):
- **p-value:** two-sided, by percentile-interval inversion: p = min(1, 2 min(P₋, P₊)), with P₋ = (1 + #{θ* ≤ 0})/(B + 1) and P₊ = (1 + #{θ* ≥ 0})/(B + 1).
- **Resampling:** whole patients; B = 10,000; seed 0.
- **Index matrix:** one per hypothesis and n, shared by every member of a Holm family.
- **Claim:** θ̂ > 0 and a Holm-adjusted p < 0.05 (H2: Holm over 3 regions; H3: over 2 contrasts).

**Compared on the same trials:**
- **BCa inversion,** with a patient jackknife, on every trial.
- **Nested bootstrap-t** (sub-studies):
  - H2: outer 1,999 resamples, inner 50, 200 trials;
  - H3: outer 999, inner 30, 150 trials.
- **Within-patient arm-swap permutation** (H2 ET; 1,999 permutations; 500 trials × 2 scenarios).
- **Sensitivity measure:** the fraction of patients with Dice < 0.5 (the approved `tail_threshold`). Its gain is the condition-averaged difference M0 − M3, with the same patient-clustered percentile inversion.

**Generators.**
- **H2:** patients × 3 regions × 23 conditions × 2 arms.
  - Dice is drawn on the logit scale, with a patient effect (SD 0.8), condition and region offsets, and patient–condition noise.
  - Failures (Dice exactly 0) at rate f per arm; 60% of them are shared between the arms, and failures are more likely in weaker patients.
- **H3:** patients × 24 conditions.
  - Risk = 1 − Dice, with failures (Dice < 0.15) at 12%.
  - Each detector score = risk + a patient effect + detector noise.
  - Synthetic risk uses one Dice, not min(ET, TC).

**Null scenarios (θ = 0).**
- **Exchangeable:** the arms or detectors are identically distributed within patients, so θ = 0 by symmetry.
- **Non-exchangeable:**
  - **H2:** M3 noisier (σ 0.7 vs 0.35), with heterogeneous patient effects (τ 0.3).
  - **H3:** the TTA noise is t₃ (heavy-tailed) and the ensemble noise depends on the condition.
  - **Tuning:** in both cases a shift or noise SD was tuned by bisection on a 50,000-patient (H2) or 20,000-patient (H3) sample with seed 12345, so that the population θ = 0.
  - **Independent check:** with seed 777 on 200,000 (H2) or 50,000 (H3) patients, the residual population θ is −0.0009 / −0.0004 / +0.0012 (H2, WT / TC / ET) and −0.0004 / −0.0003 (H3). That is at most 0.1 SD of θ̂ at n = 250 (SD 0.013 for H2 ET, 0.0023 for H3), which moves a two-sided 5% rejection rate by less than 0.001.

**Coverage.**

| Group | n | Trials |
|---|---|---|
| H2 nulls: continuous, 5% failures, non-exchangeable | 100, 151, 250 | 1,000 each (2,000 at n = 250) |
| H2 zero-inflated nulls, f = 8, 10, 12, 15, 25% | 250 | 1,000 each |
| H2 alternatives: population gain of 1, 2, 3 points per region | 151, 250 | 500 each |
| H2 saturation sweep: fixed M3 mechanism, f = 0–25% | 250 | 500 each |
| H3 nulls: exchangeable, non-exchangeable | 95, 100, 151, 250 | 1,000 or 500 |
| H3 tied scores (grid 0.05) | 250 | 1,000 |
| H3 alternatives: TTA AURC gain 0.005, 0.01, 0.02 | 95, 250 | 500 each |

**Conditioning.**
- Within an n, every trial uses the same seed-0 index matrix: the one the method would actually use.
- The results are therefore conditional on that matrix, by design.
- Monte Carlo (MC) SEs below are binomial over the independent synthetic datasets.

**Acceptance criterion** (review §8.5, PROPOSED, not approved).
- **Rule:** a statistic passes if its two-sided rejection rate is ≤ α + 2 MC SE in every null scenario, member and α ∈ {0.05, 0.025, 0.0167, 0.01}.
- **Expected exceedances:** there are 284 such checks per method. Even under exact calibration about 6.5 would exceed the bound by chance. The checks are strongly correlated (nested α, shared trials), so the count is only a rough guide.

## 3. Type-I error (null calibration)

### 3.1 Pooled over scenarios (all members; SE treats each trial as a cluster)

Two-sided rejection rate ± SE.

| Group | Trials | Method | α = 0.05 | 0.025 | 0.0167 | 0.01 |
|---|---|---|---|---|---|---|
| H2 exchangeable nulls, f ≤ 5%, n 100–250 | 8,700 | percentile | 0.0510 ± 0.0014 | 0.0274 ± 0.0010 | 0.0176 ± 0.0008 | 0.0112 ± 0.0007 |
| | | BCa | 0.0717 ± 0.0016 | 0.0417 ± 0.0012 | 0.0299 ± 0.0011 | 0.0202 ± 0.0009 |
| H2 non-exchangeable nulls, n 100–250 | 4,500 | percentile | 0.0527 ± 0.0019 | 0.0284 ± 0.0014 | 0.0198 ± 0.0012 | 0.0125 ± 0.0010 |
| | | BCa | 0.0723 ± 0.0022 | 0.0396 ± 0.0017 | 0.0290 ± 0.0014 | 0.0191 ± 0.0012 |
| H2 exchangeable, f = 8%, n 250 | 1,000 | percentile | 0.0440 ± 0.0039 | 0.0183 ± 0.0025 | 0.0100 ± 0.0019 | 0.0053 ± 0.0013 |
| | | BCa | 0.0940 ± 0.0054 | 0.0557 ± 0.0043 | 0.0423 ± 0.0037 | 0.0280 ± 0.0031 |
| H2 exchangeable, f = 10–25%, n 250 | 4,000 | percentile | 0.0047 ± 0.0006 | 0.0019 ± 0.0004 | 0.0012 ± 0.0003 | 0.0005 ± 0.0002 |
| | | BCa | 0.0143 ± 0.0011 | 0.0064 ± 0.0007 | 0.0039 ± 0.0006 | 0.0026 ± 0.0005 |
| H3 nulls, n 95–100 | 3,650 | percentile | 0.0581 ± 0.0029 | 0.0312 ± 0.0022 | 0.0199 ± 0.0017 | 0.0119 ± 0.0013 |
| | | BCa | 0.0674 ± 0.0031 | 0.0364 ± 0.0023 | 0.0266 ± 0.0020 | 0.0164 ± 0.0016 |
| H3 nulls, n 151 | 1,500 | percentile | 0.0563 ± 0.0043 | 0.0300 ± 0.0032 | 0.0203 ± 0.0027 | 0.0133 ± 0.0021 |
| | | BCa | 0.0613 ± 0.0045 | 0.0330 ± 0.0034 | 0.0227 ± 0.0028 | 0.0153 ± 0.0023 |
| H3 nulls, n 250, incl. ties | 3,000 | percentile | 0.0530 ± 0.0031 | 0.0262 ± 0.0022 | 0.0178 ± 0.0018 | 0.0105 ± 0.0014 |
| | | BCa | 0.0567 ± 0.0032 | 0.0277 ± 0.0022 | 0.0197 ± 0.0019 | 0.0128 ± 0.0015 |

### 3.2 Observed pattern for the candidate (percentile inversion)

- **H2, exchangeable, failures ≤ 5%:** at nominal level at every α (pooled 0.0510 at 0.05; 0.0176 at 0.0167).
- **H2, non-exchangeable:** slightly liberal at the small α levels Holm uses (pooled 0.0198 at 0.0167 and 0.0125 at 0.01; about 2.5 SE above nominal).
  - The excess is concentrated in **ET at n = 250**: 0.0625 ± 0.0054 at 0.05, 0.0345 at 0.025, 0.0240 at 0.0167 and 0.0145 at 0.01. All four exceed α + 2 SE.
  - The same specification at n = 100 and n = 151 gave ET rates of 0.057 and 0.047. So the excess does not shrink monotonically with n, and part of it may be Monte Carlo noise.
  - The residual population θ (+0.0012 for ET) is too small to explain it (§2).
- **H2, zero-inflated:** conservative once failures reach the worst decile. At f = 10% the rate is 0.011–0.024; at f ≥ 12% it is about 0. The tie mass at 0 is 0.196 at f = 15%, and 1.0 at f = 25%, where 59–60% of trials are degenerate (p = 1).
- **H3:** mildly liberal at small n, close to nominal at n = 250.
  - Pooled at 0.05: 0.058 (n 95–100), 0.056 (n 151), 0.053 (n 250).
  - **The exchangeable null at n = 95 is the largest excess:** 0.078 ± 0.008 (TTA) and 0.067 ± 0.008 (ensemble). The non-exchangeable null at the same n gave 0.049 and 0.053.
- **H3, tied scores (n = 250), ensemble:** liberal at small α: 0.031 at 0.0167 and 0.022 at 0.01.
- **Acceptance criterion:** 16 of 284 checks exceed α + 2 SE, against about 6.5 expected by chance. They are the non-exchangeable H2 ET row at n = 250 (4), H3 n = 95 (7), H3 ties (3), H2 f = 5% n = 151 ET at 0.025 (1), and the H3 bootstrap-t sub-study's percentile column (1).
  - **Verdict: under the criterion as written, the candidate does not pass.**
  - Most exceedances are of order 0.003–0.03 in absolute terms.

## 4. Holm family-wise error (all members null)

| | Claim FWE (some member with θ̂ > 0 and Holm p < 0.05) | Two-sided FWE (some member with Holm p < 0.05) |
|---|---|---|
| H2, 17 null scenarios | 0.000–0.044. Highest: 0.044 ± 0.009 (non-exchangeable, permutation sub-study); 0.043 ± 0.006 (non-exchangeable, n 151); 0.037 ± 0.004 (non-exchangeable, n 250) | 0.000–0.062. Highest: 0.062 ± 0.005 (non-exchangeable, n 250) |
| H3, 10 null scenarios | 0.019–0.034; 0.060 ± 0.019 in the 150-trial bootstrap-t sub-study | 0.037–0.067. Highest: 0.065 ± 0.008 (exchangeable, n 95) |

The rules make only directional claims. The claim FWE, which is the probability of a false supported claim, stayed below 0.05 in every scenario except the small H3 sub-study, where 0.060 ± 0.019 is within 1 SE of 0.05.

## 5. Power, CI coverage and sample size

Each cell is the probability of a directional claim (θ̂ > 0 and p < α), ± MC SE.

| Scenario | Population θ per member | Per member, unadjusted p < 0.05 | Family claim, Holm | H2 only: all three regions' 95% CIs above 0 | 95% CI covers the population θ |
|---|---|---|---|---|---|
| H2, 1 point, n 151 / 250 | 0.010 | WT 0.088 / 0.098; TC 0.076 / 0.118; ET 0.138 / 0.166 | 0.132 / 0.186 | 0.000 / 0.000 | ET 0.946 / 0.944 |
| H2, 2 points, n 151 / 250 | 0.020 | WT 0.176 / 0.180; TC 0.270 / 0.312; ET 0.336 / 0.458 | 0.394 / 0.450 | 0.018 / 0.028 | ET 0.960 / 0.946 |
| H2, 3 points, n 151 / 250 | 0.030 | WT 0.348 / 0.444; TC 0.408 / 0.534; ET 0.610 / 0.758 | 0.674 / 0.842 | 0.086 / 0.162 | ET 0.942 / 0.950 |
| H3, TTA gain 0.005, n 95 / 250 | TTA 0.005; ensemble null | TTA 0.266 / 0.582 | 0.210 / 0.466 | — | TTA 0.956 / 0.956 |
| H3, TTA gain 0.010, n 95 / 250 | | TTA 0.810 / 0.990 | 0.706 / 0.984 | — | TTA 0.956 / 0.932 |
| H3, TTA gain 0.020, n 95 / 250 | | TTA 1.000 / 1.000 | 1.000 / 1.000 | — | TTA 0.942 / 0.952 |

The table's SEs are ≤ 0.022 (500 trials each). In the H3 alternatives the ensemble contrast is null; its directional rejection was 0.016–0.030.

**Observed:**
- **H2's per-region tests have low power** for gains of 1–2 points. The SD of θ̂ at n = 250 is 0.011–0.018 by region.
- **The gain condition of H2's intersection–union rule is very hard to meet in this generator:** all three regions above 0 in only 16% of trials with a true 3-point gain everywhere at n = 250. That figure excludes the non-inferiority condition, which was not simulated.
- **H3 has adequate power at n = 250** for AURC gains ≥ 0.01, but not for 0.005.
- **Percentile CI coverage of the population θ was 0.932–0.960.**

These power figures depend on the generator's variance. Real worst-decile variability could differ, so they are not a sample-size calculation for the study.

## 6. Zero inflation, ties, degeneracy and H2 saturation

### 6.1 Saturation sweep (n = 250; fixed M3 mechanism; 500 trials each)

The M3 mechanism is held fixed: a shift giving a 2-point gain without failures, and M3's arm-specific failures cut by 40%. Only the failure rate f changes.

| f | Zero rate M0 / M3 (ET) | Population θ, ET | Mean θ̂, ET | ET claim (worst decile) | All three CIs above 0 | ET claim (fraction < 0.5) | Population fraction gain, ET |
|---|---|---|---|---|---|---|---|
| 0% | 0 / 0 | 0.0200 | 0.0200 | 0.998 | 0.986 | 1.000 | 0.016 |
| 5% | 0.050 / 0.042 | 0.0439 | 0.0439 | 0.980 | 0.944 | 1.000 | 0.022 |
| 8% | 0.080 / 0.067 | 0.0504 | 0.0476 | 0.984 | 0.966 | 1.000 | 0.026 |
| 10% | 0.100 / 0.084 | 0.0428 | 0.0351 | 0.984 | 0.962 | 1.000 | 0.028 |
| 12% | 0.120 / 0.101 | 0.0004 | 0.0171 | **0.928** | **0.818** | 1.000 | 0.031 |
| 15% | 0.150 / 0.127 | 0.0000 | 0.0023 | **0.320** | **0.062** | 1.000 | 0.035 |
| 25% | 0.250 / 0.210 | 0.0000 | 0.0000 | 0.000 | 0.000 | 1.000 | 0.047 |

The independent population check agrees: θ_ET = 0.0422 at f = 10%, and 0.0000 at 12% and 15%.

**Observed:**
1. **The worst-decile estimand has a cliff.**
   - It rises with f while M3's failure rate is below 10%: a failure in M0's worst decile becomes a non-failure in M3's.
   - It falls to exactly 0 once both arms' failure rates are ≥ 10%, however large M3's improvement.
2. **Near the cliff, the finite-sample statistic does not track the population estimand.**
   - At f = 12% and 15%, the population θ is 0 but θ̂ is positive on average, because M3's sample failure count falls below k = 25 in some conditions.
   - The test claims a gain in 93% and 32% of trials, and the full gain condition holds in 82% and 6%.
   - Relative to the preregistered population estimand, these are **rejections of a true θ = 0**. The direction is substantively right (M3 does fail less), but the estimand's value is 0.
   - Exchangeable nulls at the same failure rates do not show this (§3.2). It needs arms that differ in their failure rates.
3. **The fraction with Dice < 0.5 does not saturate.** Its gain grows with f (0.016 → 0.047) and was detected in every trial. It is a different estimand: the proportion of poor segmentations, not the lower-tail mean.

### 6.2 Degenerate distributions and BCa breakdowns

- **Exchangeable, f = 25%:** 588 / 592 / 601 of 1,000 trials (WT / TC / ET) have every bootstrap replicate equal to 0. The status is `degenerate` and p = 1; BCa cannot run.
- **Saturation sweep, f = 25%:** 12–14 of 500 trials.
- **No other scenario** had a degenerate distribution or a BCa breakdown.

### 6.3 The sensitivity measure under the null (exchangeable H2 nulls; its population gain is 0 by symmetry)

The largest member's rejection at α = 0.05 by n:
- **n = 100:** 0.065 and 0.072;
- **n = 151:** 0.054 and 0.064;
- **n = 250, f = 0–25%:** 0.050–0.064.

Its Holm two-sided FWE was 0.044–0.068. It is therefore mildly liberal at n ≤ 151 and near nominal at n = 250. These figures take the largest of 3 members, so they are biased upward.

In the non-exchangeable H2 scenario its population gain is not 0 (+0.003 / +0.011 / +0.028), so those rows measure power, not type-I error.

## 7. Method comparison

| | Percentile inversion (candidate) | BCa inversion | Bootstrap-t (nested) | Arm-swap permutation (H2) |
|---|---|---|---|---|
| Hypothesis tested | weak null θ = 0 | weak null θ = 0 | weak null θ = 0 | **sharp** null: arms exchangeable within every patient |
| Assumptions vs the estimand | asymptotic normality and a consistent patient bootstrap. H2's worst decile is a non-smooth L-statistic; the assumptions fail near its saturation boundary (§6.1). | as for percentile, plus jackknife bias and acceleration estimates | a smooth statistic and a stable per-resample SE (unstable for the worst decile) | exact for its own null; not designed for the weak null |
| Observed null calibration | §3: near nominal for H2 exchangeable; mildly liberal for H2 non-exchangeable (ET, n 250) and H3 at n ≤ 151 | **liberal throughout H2** (pooled 0.072 at 0.05; 0.094 at f = 8%); liberal for H3 at n ≤ 151 (0.067); about equal to percentile at n = 250 (0.057) | **inconclusive**: H2 0.050 ± 0.015 (200 trials), H3 0.067 ± 0.020 (150 trials) | 0.046 ± 0.009 (non-exchangeable) and 0.056 ± 0.010 (exchangeable), ET, n 250 |
| Zero inflation and ties | conservative at the atom (rate → 0 for f ≥ 10%); degenerate → p = 1; ties counted in both tails | breaks down when the distribution is degenerate (§6.2); liberal at f = 8% | the SE can be 0 at the atom | the pilot showed more power at the atom (review §7); not re-tested at high f here |
| Cost per analysis (n 250, B = 10,000) | H2 0.62 s, H3 2.6 s | jackknife adds < 0.1 s | outer B × inner B evaluations, roughly 50–200× | 1,999 permutations: 0.23 s per region |
| Changes to the approved CIs or rules | none: it inverts the same percentile interval (B3, PROPOSED) | the CI method in B3 would change to BCa, to stay consistent with the S5 CI conditions | the CI method in B3 would change | p and CI would test different nulls. S5's "paired-bootstrap test" wording (H3) would not fit, and for H2 the per-region claims would rest on the sharp null |

**BCa: decomposing its excess (*preliminary*).**
- **Setup:** before the main run, one diagnostic was run: H2 ET, continuous null, n = 100, B = 2,000, 300 trials. It was not part of the pre-specified study.
- **Rejection at 0.05:**

  | Variant | Rate |
  |---|---|
  | Percentile | 0.043 |
  | Full BCa | 0.067 |
  | Bias correction only (a = 0) | 0.067 |
  | Acceleration only (z₀ = 0) | 0.047 |

- **Components:** z₀ varied from dataset to dataset with SD 0.099, against about 0.03 expected from Monte Carlo error at that B. The acceleration was negligible (a = 0.0015 ± 0.025).
- **Reading:** the bias-correction term appears to drive BCa's excess. But each rate has MC SE of about 0.013, so the contrast is about 1.5–2 SE.
- **What the main study adds:** it confirms the excess at full scale (0.072 vs 0.051 pooled) but recorded neither z₀ nor a, so it cannot attribute it.

## 8. p-value / CI correspondence (96,400 member-trials)

- **p < 0.05 with a 95% CI that includes 0:** never observed.
- **CI excluding 0 with p ≥ 0.05:** 23 cases, the one-replicate boundary band (correction C3).

So the one-way implication held in every trial, as proved in review §3.

## 9. Computational cost

| One analysis (n = 250, B = 10,000, single process) | Seconds |
|---|---|
| Index matrix | 0.015 |
| H2, 3 regions, counts-based (as in this script) | 0.62 |
| H2, 3 regions, explicit resampling (`hypotheses._worst_decile_gain` per resample) | 6.2 |
| H3, 2 contrasts, counts-based | 2.6 |
| H3, 2 contrasts, explicit (`detection.aurc` per resample) | 234 |
| BCa jackknife, extra (H2 / H3) | 0.001 / 0.087 |
| Permutation, 1,999, one region | 0.23 |

**The study:**
- 35,850 trials took 5.11 h of wall time with 7 workers on an M1 (34.8 worker CPU-hours under load; about 10 h single-process equivalent).
- Under the 7-worker load, trials ran 2.3–3.6× slower than single-process: H3 at n = 250 took 10.3 s per trial.
- The lost first run cost a further 1–5 h, the exact amount unknown.

## 10. Limitations

- **Synthetic generators.** Real per-patient Dice distributions may differ: multimodality, region dependence, condition structure, and how failures are shared between arms. Synthetic H3 risk uses one Dice, not min(ET, TC).
- **H2's non-inferiority condition was not simulated.** The intersection–union power in §5 covers the gain condition only.
- **Fixed index matrix.** Calibration is conditional on the seed-0 matrix for each n, which is what the analysis would use. Monte Carlo errors are correlated across trials that share it.
- **Multiplicity of the acceptance checks.** The checks are correlated, so the count of exceedances against the ~6.5 expected is a rough guide, not a test.
- **Reduced-scale sub-studies.**
  - Bootstrap-t: 200 / 150 trials, inner B 50 / 30.
  - Permutation: 2 scenarios, both with f = 5%.
  - Neither supports conclusions at the precision of the main scenarios.
- **The z₀ / acceleration decomposition is preliminary** (§7).
- **Sample sizes.** H3's smallest n is 95; nothing below that was studied. H2's smallest n is 100.
- **Population tuning residuals** of up to 0.0012 (≤ 0.1 SD); the effect on rejection rates is negligible.
- **Reboot.** Only 5 of 46 scenarios could be checked against pre-reboot records (§1).

## 11. Verification

- **Tests (2026-10-18).**
  - Research suite `pytest tests`:
    - without `PAPER_RESULTS_ROOT`: 306 passed, 5 skipped (the 5 need the external export);
    - with it: 311 passed.
  - That is the previous baseline (291 + 5 skipped / 296) plus the 15 tests in `tests/test_bootstrap_calibration.py`.
  - The backend suite was not run. Nothing under `backend/` changed, and nothing there imports `ml`.
  - The fast statistics equal `hypotheses._worst_decile_gain` and `detection.aurc` on explicitly resampled data, ties and jackknife included.
  - The tests also cover p bounds, ties, degeneracy, the one-way p/CI implication, BCa reducing to the percentile p, Holm with the direction requirement, generator targets, determinism, resume and the CLI.
- **Post-run edits.** Diffed against the launch copy, they add only `_clustered` and `supplementary_tables`, plus one call to them at the end of `render_tables`. No launch line was removed or changed, so the trial, scenario, generator and statistic code is byte-identical.
- **A bug in the new renderer, found by the suite.** It failed on a partial run with no H2 scenarios (an empty group), and now skips empty groups. The full-run tables are byte-identical before and after the fix.

## 12. Decisions: evidence only, all PROPOSED, none recommended

| # | Decision | What this study shows | Still open |
|---|---|---|---|
| 1 | Final method | Percentile inversion: near nominal for H2 with exchangeable arms and failures ≤ 5%; mildly liberal for H2 non-exchangeable ET at n = 250 and for H3 at n ≤ 151; conservative or degenerate at H2's atom; fails the proposed acceptance criterion as written (§3.2) | Whether a 0.003–0.03 excess at specific α and n is acceptable, or the criterion should be restated (e.g. pooled, or claim FWE). A larger replication of the failing cells would shrink the MC error. |
| 2 | Fallback | BCa was more liberal than percentile in every pooled group, so it is not a calibration fallback for H2 in this study. Bootstrap-t and permutation results are inconclusive or test another null. | Whether any fallback is needed. A full-scale bootstrap-t study (cost about 50–200× per analysis) and a high-f permutation study were not run. |
| 3 | Two-sided p with a direction requirement vs one-sided | With the direction requirement, the claim FWE was ≤ 0.044 in every main null scenario (§4) | Your choice of convention |
| 4 | H2 per-region claims also need non-inferiority | Not addressed: non-inferiority was not simulated | A reading of S5's text, for you |
| 5 | Minimum sample sizes | H2: per-scenario rates at n = 100 were 0.044–0.057 at α = 0.05. H3 0.058 pooled at n 95–100 (0.078 in one scenario). The earlier H3 floor of n ≥ 30 has **no support** here (nothing below 95 was studied). | Floors, and whether to study smaller n |
| 6 | Resampling and reproducibility (B = 10,000, seed 0, one matrix per hypothesis with its SHA-256) | Exact reproduction of 45 of 45 recorded counts across separate runs and worker schedules; matrix hashes in §1 | B3 is still PROPOSED |
| 7 | H2 saturation and the sensitivity analysis | The worst-decile estimand has a cliff where both arms' failure rates reach 10%. Next to it, the test rejects a true population θ = 0 in 32–93% of trials when the arms' failure rates differ (§6.1). The fraction-below-0.5 gain does not saturate, is near nominal at n = 250, and is mildly liberal at n ≤ 151 (§6.3). | Whether to pre-specify per-condition saturation reporting and the fraction-below gain as a secondary analysis. Changing H2's primary estimand would amend S5 (approved). |

## 13. Unresolved issues

1. The candidate does not meet the proposed acceptance criterion in 16 of 284 checks; its interpretation is open (§3.2, decision 1).
2. The H2 worst-decile test's behaviour next to the saturation boundary contradicts the population estimand (§6.1). This is a property of the approved estimand together with any bootstrap p-value, not of one method.
3. The BCa decomposition is preliminary, and the bootstrap-t and permutation sub-studies are reduced-scale.
4. Neither the non-inferiority component of H2 nor H3 at n < 95 was simulated.
5. The pre-reboot cross-check covers 5 of 46 scenarios.

## Appendix A. Full tables

These are the verbatim output of `python -m ml.eval.bootstrap_calibration --tables full.json`, followed by `--population-check full.json`. ⚠ marks a null rejection rate above α + 2 MC SE; it appears only in the null-calibration tables.


### Null calibration, H2, percentile inversion (two-sided rejection rate ± MC SE; ⚠ = above α + 2 SE)

| scenario | n | trials | population θ | WT @0.05 | TC @0.05 | ET @0.05 | max member @0.025 | max member @0.0167 | max member @0.01 | Holm FWE (claim) | Holm FWE (two-sided) | mean θ̂ (member farthest from 0) ± MC SE | tie mass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H2_null_exch_continuous_n100 | 100 | 1000 | +0.0003, -0.0002, +0.0001 | 0.047 ± 0.007 | 0.045 ± 0.007 | 0.048 ± 0.007 | 0.032 ± 0.006 | 0.021 ± 0.005 | 0.016 ± 0.004 | 0.023 ± 0.005 | 0.057 ± 0.007 | -0.0003 ± 0.0002 | 0.000 |
| H2_null_exch_f05_n100 | 100 | 1000 | +0.0002, +0.0004, -0.0008 | 0.044 ± 0.006 | 0.054 ± 0.007 | 0.045 ± 0.007 | 0.027 ± 0.005 | 0.019 ± 0.004 | 0.015 ± 0.004 | 0.027 ± 0.005 | 0.049 ± 0.007 | +0.0007 ± 0.0007 | 0.000 |
| H2_null_nonexch_hetero_n100 | 100 | 1000 | +0.0000, +0.0000, +0.0000 | 0.047 ± 0.007 | 0.044 ± 0.006 | 0.057 ± 0.007 | 0.029 ± 0.005 | 0.021 ± 0.005 | 0.012 ± 0.003 | 0.033 ± 0.006 | 0.054 ± 0.007 | +0.0024 ± 0.0006 | 0.000 |
| H2_null_exch_continuous_n151 | 151 | 1000 | +0.0003, -0.0002, +0.0001 | 0.055 ± 0.007 | 0.043 ± 0.006 | 0.055 ± 0.007 | 0.030 ± 0.005 | 0.024 ± 0.005 | 0.012 ± 0.003 | 0.028 ± 0.005 | 0.060 ± 0.008 | +0.0001 ± 0.0002 | 0.000 |
| H2_null_exch_f05_n151 | 151 | 1000 | +0.0002, +0.0004, -0.0008 | 0.059 ± 0.007 | 0.055 ± 0.007 | 0.061 ± 0.008 | 0.038 ± 0.006 ⚠ | 0.022 ± 0.005 | 0.014 ± 0.004 | 0.024 ± 0.005 | 0.055 ± 0.007 | +0.0005 ± 0.0005 | 0.000 |
| H2_null_nonexch_hetero_n151 | 151 | 1000 | +0.0000, +0.0000, +0.0000 | 0.049 ± 0.007 | 0.051 ± 0.007 | 0.047 ± 0.007 | 0.032 ± 0.006 | 0.023 ± 0.005 | 0.014 ± 0.004 | 0.043 ± 0.006 | 0.060 ± 0.008 | +0.0033 ± 0.0005 | 0.000 |
| H2_null_exch_continuous_n250 | 250 | 2000 | +0.0003, -0.0002, +0.0001 | 0.046 ± 0.005 | 0.050 ± 0.005 | 0.056 ± 0.005 | 0.028 ± 0.004 | 0.017 ± 0.003 | 0.013 ± 0.003 | 0.024 ± 0.003 | 0.048 ± 0.005 | -0.0001 ± 0.0001 | 0.000 |
| H2_null_exch_f05_n250 | 250 | 2000 | +0.0002, +0.0004, -0.0008 | 0.048 ± 0.005 | 0.049 ± 0.005 | 0.056 ± 0.005 | 0.029 ± 0.004 | 0.019 ± 0.003 | 0.011 ± 0.002 | 0.026 ± 0.004 | 0.052 ± 0.005 | +0.0007 ± 0.0004 | 0.000 |
| H2_null_nonexch_hetero_n250 | 250 | 2000 | +0.0000, +0.0000, +0.0000 | 0.058 ± 0.005 | 0.051 ± 0.005 | 0.062 ± 0.005 ⚠ | 0.035 ± 0.004 ⚠ | 0.024 ± 0.003 ⚠ | 0.015 ± 0.003 ⚠ | 0.037 ± 0.004 | 0.062 ± 0.005 ⚠ | +0.0013 ± 0.0003 | 0.000 |
| H2_null_exch_f08_n250 | 250 | 1000 | -0.0013, +0.0007, -0.0007 | 0.043 ± 0.006 | 0.047 ± 0.007 | 0.042 ± 0.006 | 0.019 ± 0.004 | 0.012 ± 0.003 | 0.007 ± 0.003 | 0.018 ± 0.004 | 0.029 ± 0.005 | -0.0008 ± 0.0005 | 0.000 |
| H2_null_exch_f10_n250 | 250 | 1000 | -0.0010, -0.0002, -0.0001 | 0.011 ± 0.003 | 0.024 ± 0.005 | 0.013 ± 0.004 | 0.012 ± 0.003 | 0.009 ± 0.003 | 0.004 ± 0.002 | 0.003 ± 0.002 | 0.014 ± 0.004 | +0.0003 ± 0.0002 | 0.000 |
| H2_null_exch_f12_n250 | 250 | 1000 | +0.0000, +0.0000, +0.0000 | 0.000 ± 0.000 | 0.002 ± 0.001 | 0.006 ± 0.002 | 0.001 ± 0.001 | 0.001 ± 0.001 | 0.000 ± 0.000 | 0.001 ± 0.001 | 0.001 ± 0.001 | -0.0001 ± 0.0002 | 0.000 |
| H2_null_exch_f15_n250 | 250 | 1000 | +0.0000, +0.0000, +0.0000 | 0.000 ± 0.000 | 0.001 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | -0.0000 ± 0.0000 | 0.196 |
| H2_null_exch_f25_n250 | 250 | 1000 | +0.0000, +0.0000, +0.0000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.0000 ± 0.0000 | 1.000 |
| H2_null_perm_n250 | 250 | 500 | +0.0000, +0.0000, +0.0000 | 0.048 ± 0.010 | 0.044 ± 0.009 | 0.056 ± 0.010 | 0.038 ± 0.009 | 0.026 ± 0.007 | 0.016 ± 0.006 | 0.044 ± 0.009 | 0.052 ± 0.010 | +0.0024 ± 0.0006 | 0.000 |
| H2_null_exch_perm_n250 | 250 | 500 | +0.0002, +0.0004, -0.0008 | 0.054 ± 0.010 | 0.050 ± 0.010 | 0.052 ± 0.010 | 0.030 ± 0.008 | 0.022 ± 0.007 | 0.012 ± 0.005 | 0.018 ± 0.006 | 0.046 ± 0.009 | +0.0010 ± 0.0006 | 0.000 |
| H2_null_bootstrap_t_n100 | 100 | 200 | +0.0002, +0.0004, -0.0008 | 0.065 ± 0.017 | 0.060 ± 0.017 | 0.050 ± 0.015 | 0.030 ± 0.012 | 0.030 ± 0.012 | 0.015 ± 0.009 | 0.035 ± 0.013 | 0.060 ± 0.017 | +0.0018 ± 0.0016 | 0.000 |

### Null calibration, H3, percentile inversion (two-sided rejection rate ± MC SE; ⚠ = above α + 2 SE)

| scenario | n | trials | population θ | TTA @0.05 | ENSEMBLE @0.05 | max member @0.025 | max member @0.0167 | max member @0.01 | Holm FWE (claim) | Holm FWE (two-sided) | mean θ̂ (member farthest from 0) ± MC SE | tie mass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H3_null_exch_n95 | 95 | 1000 | +0.0001, +0.0003 | 0.078 ± 0.008 ⚠ | 0.067 ± 0.008 ⚠ | 0.038 ± 0.006 ⚠ | 0.025 ± 0.005 ⚠ | 0.014 ± 0.004 | 0.034 ± 0.006 | 0.065 ± 0.008 ⚠ | -0.0002 ± 0.0001 | 0.000 |
| H3_null_nonexch_n95 | 95 | 1000 | +0.0000, -0.0004 | 0.049 ± 0.007 | 0.053 ± 0.007 | 0.035 ± 0.006 ⚠ | 0.027 ± 0.005 ⚠ | 0.014 ± 0.004 | 0.024 ± 0.005 | 0.061 ± 0.008 | -0.0005 ± 0.0001 | 0.000 |
| H3_null_exch_n100 | 100 | 1000 | +0.0001, +0.0003 | 0.061 ± 0.008 | 0.048 ± 0.007 | 0.029 ± 0.005 | 0.020 ± 0.004 | 0.014 ± 0.004 | 0.030 ± 0.005 | 0.051 ± 0.007 | +0.0001 ± 0.0001 | 0.000 |
| H3_null_nonexch_n100 | 100 | 500 | +0.0000, -0.0004 | 0.046 ± 0.009 | 0.048 ± 0.010 | 0.028 ± 0.007 | 0.014 ± 0.005 | 0.010 ± 0.004 | 0.024 ± 0.007 | 0.046 ± 0.009 | -0.0003 ± 0.0002 | 0.000 |
| H3_null_exch_n151 | 151 | 1000 | +0.0001, +0.0003 | 0.051 ± 0.007 | 0.058 ± 0.007 | 0.030 ± 0.005 | 0.021 ± 0.005 | 0.013 ± 0.004 | 0.027 ± 0.005 | 0.052 ± 0.007 | -0.0001 ± 0.0001 | 0.000 |
| H3_null_nonexch_n151 | 151 | 500 | +0.0000, -0.0004 | 0.060 ± 0.011 | 0.060 ± 0.011 | 0.036 ± 0.008 | 0.026 ± 0.007 | 0.018 ± 0.006 | 0.022 ± 0.007 | 0.066 ± 0.011 | -0.0003 ± 0.0002 | 0.000 |
| H3_null_exch_n250 | 250 | 1000 | +0.0001, +0.0003 | 0.052 ± 0.007 | 0.045 ± 0.007 | 0.020 ± 0.004 | 0.012 ± 0.003 | 0.005 ± 0.002 | 0.021 ± 0.005 | 0.037 ± 0.006 | +0.0001 ± 0.0001 | 0.000 |
| H3_null_nonexch_n250 | 250 | 1000 | +0.0000, -0.0004 | 0.053 ± 0.007 | 0.048 ± 0.007 | 0.030 ± 0.005 | 0.019 ± 0.004 | 0.011 ± 0.003 | 0.019 ± 0.004 | 0.049 ± 0.007 | -0.0004 ± 0.0001 | 0.000 |
| H3_null_ties_n250 | 250 | 1000 | +0.0001, +0.0003 | 0.058 ± 0.007 | 0.062 ± 0.008 | 0.037 ± 0.006 ⚠ | 0.031 ± 0.005 ⚠ | 0.022 ± 0.005 ⚠ | 0.025 ± 0.005 | 0.062 ± 0.008 | +0.0001 ± 0.0001 | 0.000 |
| H3_null_bootstrap_t_n100 | 100 | 150 | +0.0001, +0.0003 | 0.087 ± 0.023 ⚠ | 0.053 ± 0.018 | 0.040 ± 0.016 | 0.027 ± 0.013 | 0.020 ± 0.011 | 0.060 ± 0.019 | 0.067 ± 0.020 | +0.0004 ± 0.0003 | 0.000 |

### Alternatives on the same null trials (rejection rate at α = 0.05 / 0.0167, two-sided; H2: ET, H3: TTA)

| scenario | trials | percentile | BCa | BCa breakdowns | permutation (sharp null) | bootstrap-t (nested) |
|---|---|---|---|---|---|---|
| H2_null_exch_continuous_n100 | 1000 | 0.048 ± 0.007 / 0.016 ± 0.004 | 0.076 ± 0.008 ⚠ / 0.029 ± 0.005 ⚠ | 0 | — | — |
| H2_null_exch_f05_n100 | 1000 | 0.045 ± 0.007 / 0.014 ± 0.004 | 0.073 ± 0.008 ⚠ / 0.037 ± 0.006 ⚠ | 0 | — | — |
| H2_null_nonexch_hetero_n100 | 1000 | 0.057 ± 0.007 / 0.020 ± 0.004 | 0.102 ± 0.010 ⚠ / 0.037 ± 0.006 ⚠ | 0 | — | — |
| H2_null_exch_continuous_n151 | 1000 | 0.055 ± 0.007 / 0.021 ± 0.005 | 0.068 ± 0.008 ⚠ / 0.032 ± 0.006 ⚠ | 0 | — | — |
| H2_null_exch_f05_n151 | 1000 | 0.061 ± 0.008 / 0.014 ± 0.004 | 0.082 ± 0.009 ⚠ / 0.040 ± 0.006 ⚠ | 0 | — | — |
| H2_null_nonexch_hetero_n151 | 1000 | 0.047 ± 0.007 / 0.021 ± 0.005 | 0.060 ± 0.008 / 0.023 ± 0.005 | 0 | — | — |
| H2_null_exch_continuous_n250 | 2000 | 0.056 ± 0.005 / 0.015 ± 0.003 | 0.068 ± 0.006 ⚠ / 0.021 ± 0.003 | 0 | — | — |
| H2_null_exch_f05_n250 | 2000 | 0.056 ± 0.005 / 0.019 ± 0.003 | 0.067 ± 0.006 ⚠ / 0.028 ± 0.004 ⚠ | 0 | — | — |
| H2_null_nonexch_hetero_n250 | 2000 | 0.062 ± 0.005 ⚠ / 0.024 ± 0.003 ⚠ | 0.070 ± 0.006 ⚠ / 0.030 ± 0.004 ⚠ | 0 | — | — |
| H2_null_exch_f08_n250 | 1000 | 0.042 ± 0.006 / 0.009 ± 0.003 | 0.092 ± 0.009 ⚠ / 0.039 ± 0.006 ⚠ | 0 | — | — |
| H2_null_exch_f10_n250 | 1000 | 0.013 ± 0.004 / 0.001 ± 0.001 | 0.038 ± 0.006 / 0.008 ± 0.003 | 0 | — | — |
| H2_null_exch_f12_n250 | 1000 | 0.006 ± 0.002 / 0.001 ± 0.001 | 0.013 ± 0.004 / 0.002 ± 0.001 | 0 | — | — |
| H2_null_exch_f15_n250 | 1000 | 0.000 ± 0.000 / 0.000 ± 0.000 | 0.000 ± 0.000 / 0.000 ± 0.000 | 0 | — | — |
| H2_null_exch_f25_n250 | 1000 | 0.000 ± 0.000 / 0.000 ± 0.000 | 0.000 ± 0.000 / 0.000 ± 0.000 | 601 | — | — |
| H2_null_perm_n250 | 500 | 0.056 ± 0.010 / 0.026 ± 0.007 | 0.058 ± 0.010 / 0.028 ± 0.007 | 0 | 0.046 ± 0.009 / 0.022 ± 0.007 | — |
| H2_null_exch_perm_n250 | 500 | 0.052 ± 0.010 / 0.022 ± 0.007 | 0.070 ± 0.011 ⚠ / 0.030 ± 0.008 ⚠ | 0 | 0.056 ± 0.010 / 0.026 ± 0.007 | — |
| H2_null_bootstrap_t_n100 | 200 | 0.050 ± 0.015 / 0.010 ± 0.007 | 0.095 ± 0.021 ⚠ / 0.035 ± 0.013 ⚠ | 0 | — | 0.050 ± 0.015 / 0.005 ± 0.005 |
| H3_null_exch_n95 | 1000 | 0.078 ± 0.008 ⚠ / 0.024 ± 0.005 | 0.085 ± 0.009 ⚠ / 0.030 ± 0.005 ⚠ | 0 | — | — |
| H3_null_nonexch_n95 | 1000 | 0.049 ± 0.007 / 0.017 ± 0.004 | 0.062 ± 0.008 / 0.026 ± 0.005 ⚠ | 0 | — | — |
| H3_null_exch_n100 | 1000 | 0.061 ± 0.008 / 0.012 ± 0.003 | 0.073 ± 0.008 ⚠ / 0.020 ± 0.004 | 0 | — | — |
| H3_null_nonexch_n100 | 500 | 0.046 ± 0.009 / 0.012 ± 0.005 | 0.056 ± 0.010 / 0.024 ± 0.007 | 0 | — | — |
| H3_null_exch_n151 | 1000 | 0.051 ± 0.007 / 0.016 ± 0.004 | 0.056 ± 0.007 / 0.017 ± 0.004 | 0 | — | — |
| H3_null_nonexch_n151 | 500 | 0.060 ± 0.011 / 0.026 ± 0.007 | 0.070 ± 0.011 ⚠ / 0.030 ± 0.008 ⚠ | 0 | — | — |
| H3_null_exch_n250 | 1000 | 0.052 ± 0.007 / 0.010 ± 0.003 | 0.053 ± 0.007 / 0.010 ± 0.003 | 0 | — | — |
| H3_null_nonexch_n250 | 1000 | 0.053 ± 0.007 / 0.019 ± 0.004 | 0.056 ± 0.007 / 0.024 ± 0.005 | 0 | — | — |
| H3_null_ties_n250 | 1000 | 0.058 ± 0.007 / 0.020 ± 0.004 | 0.063 ± 0.008 / 0.024 ± 0.005 | 0 | — | — |
| H3_null_bootstrap_t_n100 | 150 | 0.087 ± 0.023 ⚠ / 0.020 ± 0.011 | 0.100 ± 0.024 ⚠ / 0.033 ± 0.015 | 0 | — | 0.067 ± 0.020 / 0.020 ± 0.011 |

### Power, H2 (directional claim: estimate > 0 and p < α; Holm over the family at 0.05)

| scenario | n | trials | population θ | WT p<0.05 | TC p<0.05 | ET p<0.05 | family: any claim (percentile) | family: any claim (BCa) | 95% CI covers population θ (ET) |
|---|---|---|---|---|---|---|---|---|---|
| H2_alt_gain1pt_n151 | 151 | 500 | +0.0100, +0.0100, +0.0100 | 0.088 ± 0.013 | 0.076 ± 0.012 | 0.138 ± 0.015 | 0.132 ± 0.015 | 0.188 ± 0.017 | 0.946 ± 0.010 |
| H2_alt_gain1pt_n250 | 250 | 500 | +0.0100, +0.0100, +0.0100 | 0.098 ± 0.013 | 0.118 ± 0.014 | 0.166 ± 0.017 | 0.186 ± 0.017 | 0.210 ± 0.018 | 0.944 ± 0.010 |
| H2_alt_gain2pt_n151 | 151 | 500 | +0.0200, +0.0200, +0.0200 | 0.176 ± 0.017 | 0.270 ± 0.020 | 0.336 ± 0.021 | 0.394 ± 0.022 | 0.434 ± 0.022 | 0.960 ± 0.009 |
| H2_alt_gain2pt_n250 | 250 | 500 | +0.0200, +0.0200, +0.0200 | 0.180 ± 0.017 | 0.312 ± 0.021 | 0.458 ± 0.022 | 0.450 ± 0.022 | 0.468 ± 0.022 | 0.946 ± 0.010 |
| H2_alt_gain3pt_n151 | 151 | 500 | +0.0300, +0.0300, +0.0300 | 0.348 ± 0.021 | 0.408 ± 0.022 | 0.610 ± 0.022 | 0.674 ± 0.021 | 0.682 ± 0.021 | 0.942 ± 0.010 |
| H2_alt_gain3pt_n250 | 250 | 500 | +0.0300, +0.0300, +0.0300 | 0.444 ± 0.022 | 0.534 ± 0.022 | 0.758 ± 0.019 | 0.842 ± 0.016 | 0.838 ± 0.016 | 0.950 ± 0.010 |

### Power, H3 (directional claim: estimate > 0 and p < α; Holm over the family at 0.05)

| scenario | n | trials | population θ | tta_disagreement p<0.05 | ensemble_disagreement p<0.05 | family: any claim (percentile) | family: any claim (BCa) | 95% CI covers population θ (TTA) |
|---|---|---|---|---|---|---|---|---|
| H3_alt_tta0.005_n95 | 95 | 500 | +0.0050, +0.0003 | 0.266 ± 0.020 | 0.030 ± 0.008 | 0.210 ± 0.018 | 0.224 ± 0.019 | 0.956 ± 0.009 |
| H3_alt_tta0.005_n250 | 250 | 500 | +0.0050, +0.0003 | 0.582 ± 0.022 | 0.020 ± 0.006 | 0.466 ± 0.022 | 0.464 ± 0.022 | 0.956 ± 0.009 |
| H3_alt_tta0.010_n95 | 95 | 500 | +0.0100, +0.0003 | 0.810 ± 0.018 | 0.024 ± 0.007 | 0.706 ± 0.020 | 0.706 ± 0.020 | 0.956 ± 0.009 |
| H3_alt_tta0.010_n250 | 250 | 500 | +0.0100, +0.0003 | 0.990 ± 0.004 | 0.022 ± 0.007 | 0.984 ± 0.006 | 0.982 ± 0.006 | 0.932 ± 0.011 |
| H3_alt_tta0.020_n95 | 95 | 500 | +0.0200, +0.0003 | 1.000 ± 0.000 | 0.016 ± 0.006 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.942 ± 0.010 |
| H3_alt_tta0.020_n250 | 250 | 500 | +0.0200, +0.0003 | 1.000 ± 0.000 | 0.028 ± 0.007 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.952 ± 0.010 |

### H2 saturation sweep (fixed M3 mechanism; n = 250): worst decile vs the fraction with Dice < 0.5

| scenario | trials | zero rate M0 / M3 (ET) | population θ (WT, TC, ET) | mean θ̂ ET | tie mass ET | ET claim, worst decile | ET claim, fraction < 0.5 | population fraction gain ET | family claim, worst decile | family claim, fraction < 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| H2_saturation_f00_n250 | 500 | 0.000 / 0.000 | +0.0200, +0.0200, +0.0200 | +0.0200 | 0.000 | 0.998 ± 0.002 | 1.000 ± 0.000 | +0.0164 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| H2_saturation_f05_n250 | 500 | 0.050 / 0.042 | +0.0608, +0.0529, +0.0439 | +0.0439 | 0.000 | 0.980 ± 0.006 | 1.000 ± 0.000 | +0.0223 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| H2_saturation_f08_n250 | 500 | 0.080 / 0.067 | +0.0745, +0.0638, +0.0504 | +0.0476 | 0.000 | 0.984 ± 0.006 | 1.000 ± 0.000 | +0.0259 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| H2_saturation_f10_n250 | 500 | 0.100 / 0.084 | +0.0667, +0.0561, +0.0428 | +0.0351 | 0.000 | 0.984 ± 0.006 | 1.000 ± 0.000 | +0.0284 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| H2_saturation_f12_n250 | 500 | 0.120 / 0.101 | +0.0003, +0.0011, +0.0004 | +0.0171 | 0.000 | 0.928 ± 0.012 | 1.000 ± 0.000 | +0.0310 | 0.990 ± 0.004 | 1.000 ± 0.000 |
| H2_saturation_f15_n250 | 500 | 0.150 / 0.127 | +0.0000, +0.0000, +0.0000 | +0.0023 | 0.025 | 0.320 ± 0.021 | 1.000 ± 0.000 | +0.0347 | 0.334 ± 0.021 | 1.000 ± 0.000 |
| H2_saturation_f25_n250 | 500 | 0.250 / 0.210 | +0.0000, +0.0000, +0.0000 | +0.0000 | 0.993 | 0.000 ± 0.000 | 1.000 ± 0.000 | +0.0472 | 0.000 ± 0.000 | 1.000 ± 0.000 |

**p / CI correspondence (all 35850 trials × members):** p < 0.05 with a CI including 0: 0; CI excluding 0 with p ≥ 0.05: 23.

**Gate (p_pct):** 284 checks, 16 above α + 2 SE (≈ 6.5 expected by chance if exactly calibrated)
- H2_null_exch_f05_n151 ET α = 0.0250: 0.0380 > 0.0349
- H2_null_nonexch_hetero_n250 ET α = 0.0500: 0.0625 > 0.0597
- H2_null_nonexch_hetero_n250 ET α = 0.0250: 0.0345 > 0.0320
- H2_null_nonexch_hetero_n250 ET α = 0.0167: 0.0240 > 0.0224
- H2_null_nonexch_hetero_n250 ET α = 0.0100: 0.0145 > 0.0144
- H3_null_exch_n95 tta_disagreement α = 0.0500: 0.0780 > 0.0638
- H3_null_exch_n95 tta_disagreement α = 0.0250: 0.0380 > 0.0349
- H3_null_exch_n95 ensemble_disagreement α = 0.0500: 0.0670 > 0.0638
- H3_null_exch_n95 ensemble_disagreement α = 0.0250: 0.0350 > 0.0349
- H3_null_exch_n95 ensemble_disagreement α = 0.0167: 0.0250 > 0.0248
- H3_null_nonexch_n95 ensemble_disagreement α = 0.0250: 0.0350 > 0.0349
- H3_null_nonexch_n95 ensemble_disagreement α = 0.0167: 0.0270 > 0.0248
- H3_null_ties_n250 ensemble_disagreement α = 0.0250: 0.0370 > 0.0349
- H3_null_ties_n250 ensemble_disagreement α = 0.0167: 0.0310 > 0.0248
- H3_null_ties_n250 ensemble_disagreement α = 0.0100: 0.0220 > 0.0163
- H3_null_bootstrap_t_n100 tta_disagreement α = 0.0500: 0.0867 > 0.0856

**Gate (p_bca):** 284 checks, 152 above α + 2 SE (≈ 6.5 expected by chance if exactly calibrated)
- H2_null_exch_continuous_n100 WT α = 0.0500: 0.0810 > 0.0638
- H2_null_exch_continuous_n100 WT α = 0.0250: 0.0520 > 0.0349
- H2_null_exch_continuous_n100 WT α = 0.0167: 0.0380 > 0.0248
- H2_null_exch_continuous_n100 WT α = 0.0100: 0.0300 > 0.0163
- H2_null_exch_continuous_n100 TC α = 0.0500: 0.0740 > 0.0638
- H2_null_exch_continuous_n100 TC α = 0.0250: 0.0440 > 0.0349
- H2_null_exch_continuous_n100 TC α = 0.0167: 0.0330 > 0.0248
- H2_null_exch_continuous_n100 TC α = 0.0100: 0.0260 > 0.0163
- H2_null_exch_continuous_n100 ET α = 0.0500: 0.0760 > 0.0638
- H2_null_exch_continuous_n100 ET α = 0.0250: 0.0440 > 0.0349
- H2_null_exch_continuous_n100 ET α = 0.0167: 0.0290 > 0.0248
- H2_null_exch_continuous_n100 ET α = 0.0100: 0.0170 > 0.0163
- H2_null_exch_f05_n100 WT α = 0.0500: 0.0870 > 0.0638
- H2_null_exch_f05_n100 WT α = 0.0250: 0.0560 > 0.0349
- H2_null_exch_f05_n100 WT α = 0.0167: 0.0400 > 0.0248
- H2_null_exch_f05_n100 WT α = 0.0100: 0.0300 > 0.0163
- H2_null_exch_f05_n100 TC α = 0.0500: 0.1000 > 0.0638
- H2_null_exch_f05_n100 TC α = 0.0250: 0.0640 > 0.0349
- H2_null_exch_f05_n100 TC α = 0.0167: 0.0490 > 0.0248
- H2_null_exch_f05_n100 TC α = 0.0100: 0.0320 > 0.0163
- H2_null_exch_f05_n100 ET α = 0.0500: 0.0730 > 0.0638
- H2_null_exch_f05_n100 ET α = 0.0250: 0.0540 > 0.0349
- H2_null_exch_f05_n100 ET α = 0.0167: 0.0370 > 0.0248
- H2_null_exch_f05_n100 ET α = 0.0100: 0.0250 > 0.0163
- H2_null_nonexch_hetero_n100 WT α = 0.0500: 0.0860 > 0.0638
- H2_null_nonexch_hetero_n100 WT α = 0.0250: 0.0510 > 0.0349
- H2_null_nonexch_hetero_n100 WT α = 0.0167: 0.0370 > 0.0248
- H2_null_nonexch_hetero_n100 WT α = 0.0100: 0.0300 > 0.0163
- H2_null_nonexch_hetero_n100 TC α = 0.0500: 0.0770 > 0.0638
- H2_null_nonexch_hetero_n100 TC α = 0.0250: 0.0410 > 0.0349
- H2_null_nonexch_hetero_n100 TC α = 0.0167: 0.0330 > 0.0248
- H2_null_nonexch_hetero_n100 TC α = 0.0100: 0.0190 > 0.0163
- H2_null_nonexch_hetero_n100 ET α = 0.0500: 0.1020 > 0.0638
- H2_null_nonexch_hetero_n100 ET α = 0.0250: 0.0490 > 0.0349
- H2_null_nonexch_hetero_n100 ET α = 0.0167: 0.0370 > 0.0248
- H2_null_nonexch_hetero_n100 ET α = 0.0100: 0.0250 > 0.0163
- H2_null_exch_continuous_n151 WT α = 0.0500: 0.0710 > 0.0638
- H2_null_exch_continuous_n151 WT α = 0.0250: 0.0430 > 0.0349
- H2_null_exch_continuous_n151 WT α = 0.0167: 0.0310 > 0.0248
- H2_null_exch_continuous_n151 WT α = 0.0100: 0.0250 > 0.0163
- H2_null_exch_continuous_n151 TC α = 0.0500: 0.0660 > 0.0638
- H2_null_exch_continuous_n151 TC α = 0.0250: 0.0350 > 0.0349
- H2_null_exch_continuous_n151 TC α = 0.0167: 0.0290 > 0.0248
- H2_null_exch_continuous_n151 TC α = 0.0100: 0.0170 > 0.0163
- H2_null_exch_continuous_n151 ET α = 0.0500: 0.0680 > 0.0638
- H2_null_exch_continuous_n151 ET α = 0.0250: 0.0420 > 0.0349
- H2_null_exch_continuous_n151 ET α = 0.0167: 0.0320 > 0.0248
- H2_null_exch_continuous_n151 ET α = 0.0100: 0.0210 > 0.0163
- H2_null_exch_f05_n151 WT α = 0.0500: 0.0870 > 0.0638
- H2_null_exch_f05_n151 WT α = 0.0250: 0.0540 > 0.0349
- H2_null_exch_f05_n151 WT α = 0.0167: 0.0300 > 0.0248
- H2_null_exch_f05_n151 WT α = 0.0100: 0.0270 > 0.0163
- H2_null_exch_f05_n151 TC α = 0.0500: 0.0840 > 0.0638
- H2_null_exch_f05_n151 TC α = 0.0250: 0.0470 > 0.0349
- H2_null_exch_f05_n151 TC α = 0.0167: 0.0340 > 0.0248
- H2_null_exch_f05_n151 TC α = 0.0100: 0.0240 > 0.0163
- H2_null_exch_f05_n151 ET α = 0.0500: 0.0820 > 0.0638
- H2_null_exch_f05_n151 ET α = 0.0250: 0.0540 > 0.0349
- H2_null_exch_f05_n151 ET α = 0.0167: 0.0400 > 0.0248
- H2_null_exch_f05_n151 ET α = 0.0100: 0.0200 > 0.0163
- H2_null_nonexch_hetero_n151 WT α = 0.0500: 0.0640 > 0.0638
- H2_null_nonexch_hetero_n151 WT α = 0.0100: 0.0170 > 0.0163
- H2_null_nonexch_hetero_n151 TC α = 0.0500: 0.0760 > 0.0638
- H2_null_nonexch_hetero_n151 TC α = 0.0250: 0.0390 > 0.0349
- H2_null_nonexch_hetero_n151 TC α = 0.0167: 0.0320 > 0.0248
- H2_null_nonexch_hetero_n151 TC α = 0.0100: 0.0170 > 0.0163
- H2_null_nonexch_hetero_n151 ET α = 0.0250: 0.0380 > 0.0349
- H2_null_exch_continuous_n250 WT α = 0.0500: 0.0610 > 0.0597
- H2_null_exch_continuous_n250 WT α = 0.0250: 0.0325 > 0.0320
- H2_null_exch_continuous_n250 WT α = 0.0167: 0.0235 > 0.0224
- H2_null_exch_continuous_n250 WT α = 0.0100: 0.0180 > 0.0144
- H2_null_exch_continuous_n250 TC α = 0.0500: 0.0600 > 0.0597
- H2_null_exch_continuous_n250 TC α = 0.0250: 0.0370 > 0.0320
- H2_null_exch_continuous_n250 TC α = 0.0167: 0.0230 > 0.0224
- H2_null_exch_continuous_n250 TC α = 0.0100: 0.0180 > 0.0144
- H2_null_exch_continuous_n250 ET α = 0.0500: 0.0675 > 0.0597
- H2_null_exch_f05_n250 WT α = 0.0500: 0.0635 > 0.0597
- H2_null_exch_f05_n250 WT α = 0.0167: 0.0245 > 0.0224
- H2_null_exch_f05_n250 WT α = 0.0100: 0.0145 > 0.0144
- H2_null_exch_f05_n250 TC α = 0.0500: 0.0605 > 0.0597
- H2_null_exch_f05_n250 TC α = 0.0250: 0.0340 > 0.0320
- H2_null_exch_f05_n250 TC α = 0.0167: 0.0260 > 0.0224
- H2_null_exch_f05_n250 TC α = 0.0100: 0.0165 > 0.0144
- H2_null_exch_f05_n250 ET α = 0.0500: 0.0670 > 0.0597
- H2_null_exch_f05_n250 ET α = 0.0250: 0.0405 > 0.0320
- H2_null_exch_f05_n250 ET α = 0.0167: 0.0275 > 0.0224
- H2_null_exch_f05_n250 ET α = 0.0100: 0.0190 > 0.0144
- H2_null_nonexch_hetero_n250 WT α = 0.0500: 0.0705 > 0.0597
- H2_null_nonexch_hetero_n250 WT α = 0.0250: 0.0410 > 0.0320
- H2_null_nonexch_hetero_n250 WT α = 0.0167: 0.0290 > 0.0224
- H2_null_nonexch_hetero_n250 WT α = 0.0100: 0.0205 > 0.0144
- H2_null_nonexch_hetero_n250 TC α = 0.0500: 0.0695 > 0.0597
- H2_null_nonexch_hetero_n250 TC α = 0.0250: 0.0365 > 0.0320
- H2_null_nonexch_hetero_n250 TC α = 0.0167: 0.0265 > 0.0224
- H2_null_nonexch_hetero_n250 TC α = 0.0100: 0.0175 > 0.0144
- H2_null_nonexch_hetero_n250 ET α = 0.0500: 0.0705 > 0.0597
- H2_null_nonexch_hetero_n250 ET α = 0.0250: 0.0395 > 0.0320
- H2_null_nonexch_hetero_n250 ET α = 0.0167: 0.0300 > 0.0224
- H2_null_nonexch_hetero_n250 ET α = 0.0100: 0.0195 > 0.0144
- H2_null_exch_f08_n250 WT α = 0.0500: 0.0930 > 0.0638
- H2_null_exch_f08_n250 WT α = 0.0250: 0.0550 > 0.0349
- H2_null_exch_f08_n250 WT α = 0.0167: 0.0430 > 0.0248
- H2_null_exch_f08_n250 WT α = 0.0100: 0.0280 > 0.0163
- H2_null_exch_f08_n250 TC α = 0.0500: 0.0970 > 0.0638
- H2_null_exch_f08_n250 TC α = 0.0250: 0.0610 > 0.0349
- H2_null_exch_f08_n250 TC α = 0.0167: 0.0450 > 0.0248
- H2_null_exch_f08_n250 TC α = 0.0100: 0.0310 > 0.0163
- H2_null_exch_f08_n250 ET α = 0.0500: 0.0920 > 0.0638
- H2_null_exch_f08_n250 ET α = 0.0250: 0.0510 > 0.0349
- H2_null_exch_f08_n250 ET α = 0.0167: 0.0390 > 0.0248
- H2_null_exch_f08_n250 ET α = 0.0100: 0.0250 > 0.0163
- H2_null_exch_perm_n250 WT α = 0.0500: 0.0700 > 0.0695
- H2_null_exch_perm_n250 ET α = 0.0500: 0.0700 > 0.0695
- H2_null_exch_perm_n250 ET α = 0.0167: 0.0300 > 0.0281
- H2_null_bootstrap_t_n100 WT α = 0.0500: 0.1000 > 0.0808
- H2_null_bootstrap_t_n100 WT α = 0.0250: 0.0600 > 0.0471
- H2_null_bootstrap_t_n100 WT α = 0.0167: 0.0500 > 0.0348
- H2_null_bootstrap_t_n100 WT α = 0.0100: 0.0250 > 0.0241
- H2_null_bootstrap_t_n100 TC α = 0.0500: 0.1100 > 0.0808
- H2_null_bootstrap_t_n100 TC α = 0.0250: 0.0550 > 0.0471
- H2_null_bootstrap_t_n100 TC α = 0.0167: 0.0450 > 0.0348
- H2_null_bootstrap_t_n100 TC α = 0.0100: 0.0350 > 0.0241
- H2_null_bootstrap_t_n100 ET α = 0.0500: 0.0950 > 0.0808
- H2_null_bootstrap_t_n100 ET α = 0.0250: 0.0600 > 0.0471
- H2_null_bootstrap_t_n100 ET α = 0.0167: 0.0350 > 0.0348
- H3_null_exch_n95 tta_disagreement α = 0.0500: 0.0850 > 0.0638
- H3_null_exch_n95 tta_disagreement α = 0.0250: 0.0430 > 0.0349
- H3_null_exch_n95 tta_disagreement α = 0.0167: 0.0300 > 0.0248
- H3_null_exch_n95 tta_disagreement α = 0.0100: 0.0200 > 0.0163
- H3_null_exch_n95 ensemble_disagreement α = 0.0500: 0.0760 > 0.0638
- H3_null_exch_n95 ensemble_disagreement α = 0.0250: 0.0460 > 0.0349
- H3_null_exch_n95 ensemble_disagreement α = 0.0167: 0.0290 > 0.0248
- H3_null_exch_n95 ensemble_disagreement α = 0.0100: 0.0200 > 0.0163
- H3_null_nonexch_n95 tta_disagreement α = 0.0167: 0.0260 > 0.0248
- H3_null_nonexch_n95 ensemble_disagreement α = 0.0250: 0.0370 > 0.0349
- H3_null_nonexch_n95 ensemble_disagreement α = 0.0167: 0.0320 > 0.0248
- H3_null_nonexch_n95 ensemble_disagreement α = 0.0100: 0.0210 > 0.0163
- H3_null_exch_n100 tta_disagreement α = 0.0500: 0.0730 > 0.0638
- H3_null_exch_n100 tta_disagreement α = 0.0250: 0.0350 > 0.0349
- H3_null_exch_n100 ensemble_disagreement α = 0.0167: 0.0260 > 0.0248
- H3_null_exch_n100 ensemble_disagreement α = 0.0100: 0.0170 > 0.0163
- H3_null_nonexch_n151 tta_disagreement α = 0.0500: 0.0700 > 0.0695
- H3_null_nonexch_n151 tta_disagreement α = 0.0250: 0.0400 > 0.0390
- H3_null_nonexch_n151 tta_disagreement α = 0.0167: 0.0300 > 0.0281
- H3_null_nonexch_n151 tta_disagreement α = 0.0100: 0.0220 > 0.0189
- H3_null_nonexch_n151 ensemble_disagreement α = 0.0250: 0.0400 > 0.0390
- H3_null_ties_n250 ensemble_disagreement α = 0.0500: 0.0700 > 0.0638
- H3_null_ties_n250 ensemble_disagreement α = 0.0250: 0.0380 > 0.0349
- H3_null_ties_n250 ensemble_disagreement α = 0.0167: 0.0310 > 0.0248
- H3_null_ties_n250 ensemble_disagreement α = 0.0100: 0.0240 > 0.0163
- H3_null_bootstrap_t_n100 tta_disagreement α = 0.0500: 0.1000 > 0.0856
- H3_null_bootstrap_t_n100 tta_disagreement α = 0.0250: 0.0533 > 0.0505

**Cost:** 35850 trials; 34.82 CPU-hours inside trials; wall 5.11 h with 7 workers.

| one analysis (single process) | seconds |
|---|---|
| n | 250 |
| resamples | 10000 |
| index_matrix | 0.015 |
| H2_candidate_fast_3_regions | 0.623 |
| H2_candidate_explicit_3_regions | 6.247 |
| H2_bca_jackknife_extra_3_regions | 0.001 |
| H2_permutation_1999_one_region | 0.228 |
| H3_candidate_fast_2_contrasts | 2.606 |
| H3_candidate_explicit_2_contrasts | 234.346 |
| H3_bca_jackknife_extra_2_contrasts | 0.087 |

### Pooled null calibration, all members (two-sided rejection rate ± trial-clustered SE)

| group | scenarios | trials | method | α = 0.05 | 0.025 | 0.0167 | 0.01 |
|---|---|---|---|---|---|---|---|
| H2 exchangeable nulls, failures <= 5% (n = 100-250) | 8 | 8700 | percentile | 0.0510 ± 0.0014 | 0.0274 ± 0.0010 | 0.0176 ± 0.0008 | 0.0112 ± 0.0007 |
| H2 exchangeable nulls, failures <= 5% (n = 100-250) | 8 | 8700 | BCa | 0.0717 ± 0.0016 | 0.0417 ± 0.0012 | 0.0299 ± 0.0011 | 0.0202 ± 0.0009 |
| H2 non-exchangeable nulls (n = 100-250, incl. the permutation sub-study) | 4 | 4500 | percentile | 0.0527 ± 0.0019 | 0.0284 ± 0.0014 | 0.0198 ± 0.0012 | 0.0125 ± 0.0010 |
| H2 non-exchangeable nulls (n = 100-250, incl. the permutation sub-study) | 4 | 4500 | BCa | 0.0723 ± 0.0022 | 0.0396 ± 0.0017 | 0.0290 ± 0.0014 | 0.0191 ± 0.0012 |
| H2 exchangeable null, 8% failures (n = 250) | 1 | 1000 | percentile | 0.0440 ± 0.0039 | 0.0183 ± 0.0025 | 0.0100 ± 0.0019 | 0.0053 ± 0.0013 |
| H2 exchangeable null, 8% failures (n = 250) | 1 | 1000 | BCa | 0.0940 ± 0.0054 | 0.0557 ± 0.0043 | 0.0423 ± 0.0037 | 0.0280 ± 0.0031 |
| H2 exchangeable nulls, 10-25% failures (n = 250) | 4 | 4000 | percentile | 0.0047 ± 0.0006 | 0.0019 ± 0.0004 | 0.0012 ± 0.0003 | 0.0005 ± 0.0002 |
| H2 exchangeable nulls, 10-25% failures (n = 250) | 4 | 4000 | BCa | 0.0143 ± 0.0011 | 0.0064 ± 0.0007 | 0.0039 ± 0.0006 | 0.0026 ± 0.0005 |
| H3 nulls, n = 95-100 | 5 | 3650 | percentile | 0.0581 ± 0.0029 | 0.0312 ± 0.0022 | 0.0199 ± 0.0017 | 0.0119 ± 0.0013 |
| H3 nulls, n = 95-100 | 5 | 3650 | BCa | 0.0674 ± 0.0031 | 0.0364 ± 0.0023 | 0.0266 ± 0.0020 | 0.0164 ± 0.0016 |
| H3 nulls, n = 151 | 2 | 1500 | percentile | 0.0563 ± 0.0043 | 0.0300 ± 0.0032 | 0.0203 ± 0.0027 | 0.0133 ± 0.0021 |
| H3 nulls, n = 151 | 2 | 1500 | BCa | 0.0613 ± 0.0045 | 0.0330 ± 0.0034 | 0.0227 ± 0.0028 | 0.0153 ± 0.0023 |
| H3 nulls, n = 250 (incl. ties) | 3 | 3000 | percentile | 0.0530 ± 0.0031 | 0.0262 ± 0.0022 | 0.0178 ± 0.0018 | 0.0105 ± 0.0014 |
| H3 nulls, n = 250 (incl. ties) | 3 | 3000 | BCa | 0.0567 ± 0.0032 | 0.0277 ± 0.0022 | 0.0197 ± 0.0019 | 0.0128 ± 0.0015 |

### Fraction with Dice < 0.5 (sensitivity measure), percentile inversion, H2 exchangeable nulls (its population gain is 0 by symmetry)

| scenario | trials | max member @0.05 | max member @0.0167 | Holm FWE (two-sided) |
|---|---|---|---|---|
| H2_null_exch_continuous_n100 | 1000 | 0.065 ± 0.008 ⚠ | 0.026 ± 0.005 ⚠ | 0.062 ± 0.008 |
| H2_null_exch_f05_n100 | 1000 | 0.072 ± 0.008 ⚠ | 0.024 ± 0.005 | 0.058 ± 0.007 |
| H2_null_exch_continuous_n151 | 1000 | 0.054 ± 0.007 | 0.020 ± 0.004 | 0.053 ± 0.007 |
| H2_null_exch_f05_n151 | 1000 | 0.064 ± 0.008 ⚠ | 0.028 ± 0.005 ⚠ | 0.068 ± 0.008 ⚠ |
| H2_null_exch_continuous_n250 | 2000 | 0.051 ± 0.005 | 0.018 ± 0.003 | 0.050 ± 0.005 |
| H2_null_exch_f05_n250 | 2000 | 0.050 ± 0.005 | 0.017 ± 0.003 | 0.044 ± 0.005 |
| H2_null_exch_f08_n250 | 1000 | 0.055 ± 0.007 | 0.025 ± 0.005 ⚠ | 0.055 ± 0.007 |
| H2_null_exch_f10_n250 | 1000 | 0.056 ± 0.007 | 0.022 ± 0.005 | 0.051 ± 0.007 |
| H2_null_exch_f12_n250 | 1000 | 0.057 ± 0.007 | 0.024 ± 0.005 | 0.057 ± 0.007 |
| H2_null_exch_f15_n250 | 1000 | 0.059 ± 0.007 | 0.024 ± 0.005 | 0.055 ± 0.007 |
| H2_null_exch_f25_n250 | 1000 | 0.064 ± 0.008 ⚠ | 0.017 ± 0.004 | 0.046 ± 0.007 |
| H2_null_exch_perm_n250 | 500 | 0.056 ± 0.010 | 0.024 ± 0.007 | 0.056 ± 0.010 |
| H2_null_bootstrap_t_n100 | 200 | 0.070 ± 0.018 | 0.025 ± 0.011 | 0.050 ± 0.015 |

### H2 gain condition of the intersection-union rule: all three regions' 95% CIs above 0 (non-inferiority not simulated)

| scenario | kind | trials | population θ (WT, TC, ET) | all three CIs above 0 |
|---|---|---|---|---|
| H2_null_nonexch_hetero_n100 | null | 1000 | +0.0000, +0.0000, +0.0000 | 0.000 ± 0.000 |
| H2_null_nonexch_hetero_n151 | null | 1000 | +0.0000, +0.0000, +0.0000 | 0.000 ± 0.000 |
| H2_null_nonexch_hetero_n250 | null | 2000 | +0.0000, +0.0000, +0.0000 | 0.000 ± 0.000 |
| H2_alt_gain1pt_n151 | alternative | 500 | +0.0100, +0.0100, +0.0100 | 0.000 ± 0.000 |
| H2_alt_gain1pt_n250 | alternative | 500 | +0.0100, +0.0100, +0.0100 | 0.000 ± 0.000 |
| H2_alt_gain2pt_n151 | alternative | 500 | +0.0200, +0.0200, +0.0200 | 0.018 ± 0.006 |
| H2_alt_gain2pt_n250 | alternative | 500 | +0.0200, +0.0200, +0.0200 | 0.028 ± 0.007 |
| H2_alt_gain3pt_n151 | alternative | 500 | +0.0300, +0.0300, +0.0300 | 0.086 ± 0.013 |
| H2_alt_gain3pt_n250 | alternative | 500 | +0.0300, +0.0300, +0.0300 | 0.162 ± 0.016 |
| H2_saturation_f00_n250 | saturation | 500 | +0.0200, +0.0200, +0.0200 | 0.986 ± 0.005 |
| H2_saturation_f05_n250 | saturation | 500 | +0.0608, +0.0529, +0.0439 | 0.944 ± 0.010 |
| H2_saturation_f08_n250 | saturation | 500 | +0.0745, +0.0638, +0.0504 | 0.966 ± 0.008 |
| H2_saturation_f10_n250 | saturation | 500 | +0.0667, +0.0561, +0.0428 | 0.962 ± 0.009 |
| H2_saturation_f12_n250 | saturation | 500 | +0.0003, +0.0011, +0.0004 | 0.818 ± 0.017 |
| H2_saturation_f15_n250 | saturation | 500 | +0.0000, +0.0000, +0.0000 | 0.062 ± 0.011 |
| H2_saturation_f25_n250 | saturation | 500 | +0.0000, +0.0000, +0.0000 | 0.000 ± 0.000 |

### Degenerate bootstrap distributions (every replicate equal; p = 1) and BCa statuses

| scenario | trials | degenerate (per member) | BCa not ok (per member) |
|---|---|---|---|
| H2_null_exch_f25_n250 | 1000 | {'WT': 588, 'TC': 592, 'ET': 601} | {'WT': 588, 'TC': 592, 'ET': 601} |
| H2_saturation_f25_n250 | 500 | {'WT': 14, 'TC': 12, 'ET': 14} | {'WT': 14, 'TC': 12, 'ET': 14} |

### Population check (seed 777; 200,000 patients for H2, 50,000 for H3; exchangeable scenarios omitted, θ = 0 by symmetry)

| scenario | kind | tuned θ (tuning sample) | θ, independent sample | fraction < 0.5 gain, independent |
|---|---|---|---|---|
| H2_null_nonexch_hetero_n100 | null | +0.0000, +0.0000, +0.0000 | -0.0009, -0.0004, +0.0012 | +0.0025, +0.0107, +0.0281 |
| H2_null_nonexch_hetero_n151 | null | +0.0000, +0.0000, +0.0000 | -0.0009, -0.0004, +0.0012 | +0.0025, +0.0107, +0.0281 |
| H2_null_nonexch_hetero_n250 | null | +0.0000, +0.0000, +0.0000 | -0.0009, -0.0004, +0.0012 | +0.0025, +0.0107, +0.0281 |
| H2_null_perm_n250 | null | +0.0000, +0.0000, +0.0000 | -0.0009, -0.0004, +0.0012 | +0.0025, +0.0107, +0.0281 |
| H2_null_bootstrap_t_n100 | null | +0.0002, +0.0004, -0.0008 | -0.0001, -0.0000, +0.0001 | +0.0000, +0.0001, +0.0000 |
| H2_alt_gain1pt_n151 | alternative | +0.0100, +0.0100, +0.0100 | +0.0097, +0.0096, +0.0109 | +0.0047, +0.0089, +0.0174 |
| H2_alt_gain1pt_n250 | alternative | +0.0100, +0.0100, +0.0100 | +0.0097, +0.0096, +0.0109 | +0.0047, +0.0089, +0.0174 |
| H2_alt_gain2pt_n151 | alternative | +0.0200, +0.0200, +0.0200 | +0.0197, +0.0196, +0.0208 | +0.0088, +0.0169, +0.0314 |
| H2_alt_gain2pt_n250 | alternative | +0.0200, +0.0200, +0.0200 | +0.0197, +0.0196, +0.0208 | +0.0088, +0.0169, +0.0314 |
| H2_alt_gain3pt_n151 | alternative | +0.0300, +0.0300, +0.0300 | +0.0297, +0.0296, +0.0308 | +0.0123, +0.0238, +0.0436 |
| H2_alt_gain3pt_n250 | alternative | +0.0300, +0.0300, +0.0300 | +0.0297, +0.0296, +0.0308 | +0.0123, +0.0238, +0.0436 |
| H2_saturation_f00_n250 | saturation | +0.0200, +0.0200, +0.0200 | +0.0197, +0.0202, +0.0198 | +0.0053, +0.0099, +0.0165 |
| H2_saturation_f05_n250 | saturation | +0.0608, +0.0529, +0.0439 | +0.0600, +0.0524, +0.0444 | +0.0127, +0.0166, +0.0224 |
| H2_saturation_f08_n250 | saturation | +0.0745, +0.0638, +0.0504 | +0.0754, +0.0633, +0.0513 | +0.0171, +0.0208, +0.0262 |
| H2_saturation_f10_n250 | saturation | +0.0667, +0.0561, +0.0428 | +0.0688, +0.0549, +0.0422 | +0.0201, +0.0235, +0.0287 |
| H2_saturation_f12_n250 | saturation | +0.0003, +0.0011, +0.0004 | +0.0001, +0.0000, +0.0000 | +0.0231, +0.0261, +0.0312 |
| H2_saturation_f15_n250 | saturation | +0.0000, +0.0000, +0.0000 | +0.0000, +0.0000, +0.0000 | +0.0276, +0.0303, +0.0349 |
| H2_saturation_f25_n250 | saturation | +0.0000, +0.0000, +0.0000 | +0.0000, +0.0000, +0.0000 | +0.0423, +0.0445, +0.0477 |
| H3_null_nonexch_n95 | null | +0.0000, -0.0004 | -0.0004, -0.0003 | — |
| H3_null_nonexch_n100 | null | +0.0000, -0.0004 | -0.0004, -0.0003 | — |
| H3_null_nonexch_n151 | null | +0.0000, -0.0004 | -0.0004, -0.0003 | — |
| H3_null_nonexch_n250 | null | +0.0000, -0.0004 | -0.0004, -0.0003 | — |
| H3_null_ties_n250 | null | +0.0001, +0.0003 | -0.0002, -0.0001 | — |
| H3_null_bootstrap_t_n100 | null | +0.0001, +0.0003 | -0.0001, -0.0001 | — |
| H3_alt_tta0.005_n95 | alternative | +0.0050, +0.0003 | +0.0048, -0.0001 | — |
| H3_alt_tta0.005_n250 | alternative | +0.0050, +0.0003 | +0.0048, -0.0001 | — |
| H3_alt_tta0.010_n95 | alternative | +0.0100, +0.0003 | +0.0098, -0.0001 | — |
| H3_alt_tta0.010_n250 | alternative | +0.0100, +0.0003 | +0.0098, -0.0001 | — |
| H3_alt_tta0.020_n95 | alternative | +0.0200, +0.0003 | +0.0199, -0.0001 | — |
| H3_alt_tta0.020_n250 | alternative | +0.0200, +0.0003 | +0.0199, -0.0001 | — |
