# Implementation Guide: From Requirements to a Submitted Paper

**Project:** BraTS 2021 3D U-Net brain tumor segmentation — sequence-level reliability study
**Prepared:** 2026-09-29
**Basis:** `PRD_Research.md` (research analysis) and `RRD_Research.md` (requirements). This document turns those into a day-by-day plan.
**Audience:** you, writing your first IEEE conference paper. The goal is not just "finish the project" — it's to produce a paper that survives a skeptical reviewer, because that is what separates a top-tier submission from an average one.

> **How to use this file.** Each week matches a gate in `RRD_Research.md` §18. Each task cites the requirement ID it satisfies (e.g. `EV-01`) so you can trace every action back to *why* it's required. Work through weeks in order — later weeks assume earlier gates passed. Where a step depends on a decision that isn't made yet (`D-01`–`D-10` in the RRD), it's flagged **[DECIDE]** — take it to the mentor before you build on top of it. Checkboxes are yours to tick in your own copy; this file doesn't track state for you.

---

## 0. Before You Write Any Code

Read `PRD_Research.md` §1, §19 and §27 again, slowly. The single most common way a first paper fails isn't bad code — it's discovering in week 7 that the test set was touched in week 2. Everything in this guide exists to prevent that one mistake and its cousins.

**Start a research log today.** One markdown file, `logs/research-log.md`, one dated entry per work session, three lines: what you did, what you found, what you'll do next. Not a diary — a paper trail. When your mentor asks "why did you choose σ=0.10 for noise level 2," the answer should be a `git blame`-able line, not a memory.

```markdown
## 2026-09-30
- Built HD95 BraTS-convention scorer, unit-tested on 4 synthetic cases (empty ref, empty pred, both empty, normal)
- Found: notebook's HD95 and this implementation disagree by 0.3mm on a real case — investigating
- Next: trace the discrepancy before touching any other file
```

Keep it. You'll mine it for your paper's "Implementation Details" section and your mentor updates.

---

## 1. Day 0 — Environment, Repository, and Tooling

Do this before Week 1 starts. It's boring and it's why disorganized projects don't reproduce.

### 1.1 Repository structure

```
project/
├── ml/                     # scripted package (exported from the notebook), RP-01
│   ├── data/                # loading, split logic
│   ├── augment/              # existing + degradation module (Week 2)
│   ├── models/                # UNet3D unchanged, MR-01
│   ├── train.py
│   └── eval/                  # the single evaluation script, EV-01
├── configs/                 # one YAML/JSON per run, RP-02
├── splits/                  # train/val/test CSVs, DR-02–DR-03
├── checkpoints/              # gitignored; SHA-256 manifest tracked, RP-05
├── results/                 # per-case CSVs, one per (model, condition), EV-06
├── figures/                  # generated, not hand-edited
├── prereg/                  # pre-registration file + deviation log, PR-01–PR-02
├── logs/                     # research log, run logs, access log
├── paper/                    # LaTeX source (start this in Week 1, not Week 8)
└── environment.lock          # exact package versions, RP-06
```

### 1.2 Tooling checklist

- [ ] `git init`, first commit is this skeleton. Tag every meaningful state (`git tag protocol-frozen`, `git tag m0-v1`, etc.) — tags are what `RP-05`/`RP-12` traceability actually means in practice.
- [ ] `environment.lock`: `pip freeze > environment.lock` on the actual Kaggle image, plus the Kaggle image tag itself. Re-generate it any time a package changes (`RP-06`).
- [ ] A lightweight experiment tracker. You don't need Weights & Biases if a CSV appended to per epoch time and loss serves the same purpose — but *something* has to log wall-clock epoch time, because the notebook doesn't (`CP-01`). A single `logs/run_<id>.csv` with columns `epoch, wall_time_s, train_loss, val_proxy_dice` is enough.
- [ ] A checkpoint manifest: `checkpoints/manifest.csv` with `run_id, epoch, sha256, val_proxy_dice, path`. Compute the SHA at save time, not after — `sha256sum checkpoint.pth`.
- [ ] Set up the paper skeleton now (§10.1) even though you won't write prose until Week 7–8. An empty LaTeX file with section headers is a target you fill in, not a blank page you face in Week 8.
- [ ] Reference manager: Zotero or a plain `paper/refs.bib`. Every reference in `PRD_Research.md` §30 goes in as you use it — don't leave BibTeX entry as a Week 8 task, it's a Week 1 task done incrementally.
- [ ] Decide **[DECIDE — D-08]** roughly which venue you're aiming for (ISBI / EMBC / BIBM / regional). You don't need the final answer today, but the page limit changes how much you can claim, and that shapes what you build. Check the current call for papers for the exact limit — these shift year to year and I haven't verified a specific number for this cycle.

---

## 2. Week 1 — Lock the Protocol (Gate G0)

**The rule for this week: no model touches the 250-case test set for any reason.** Everything here is about making that impossible to violate by accident later, not just promising not to do it on purpose.

> *Correction (2026-10-17):* the legacy 250 cases cannot serve as the untouched test set. They selected the legacy checkpoint and their per-case results were inspected, so they are exploratory and selection-contaminated. The proposed locked test set is a fresh internal hold-out of 250 from the 994 eligible legacy-training cases whose segmentation outcomes do not appear in the project's records (an outcome-unseen internal confirmatory hold-out; see `confirmatory_cohort_proposal.md` §2), with 151 of the legacy 250 as validation (`prereg_v1.md` §4, `confirmatory_cohort_proposal.md`; decision S13 approved 2026-10-17 by Jagadish Sunil Pednekar, seeds fixed; lists drawn ID-only on 2026-10-17, hashes in `docs/research/case_lists.json`). Read "`test_250`" below as "the locked confirmatory hold-out", and `train_850` / `val_151` as the lists produced by `ml.eval.caselists.confirmatory_partition`.

### Day 1 — Evaluation script skeleton (`EV-01`–`EV-04`)

Write `ml/eval/metrics.py` from scratch — don't adapt the notebook's version or the app's `MetricsService`; those two already disagree (`PRD §3.3`), and starting fresh forces you to make every convention explicit.

Implement, in this order:
1. Region derivation: WT = {1,2,4}, TC = {1,4}, ET = {4}, after mapping internal label 3 → BraTS 4 (`EV-04`).
2. Dice per region, with an explicit rule for empty reference / empty prediction (`EV-03` — the PRD doesn't give you this rule, you're writing it). The simplest defensible rule: both empty → Dice = 1; one empty, one not → Dice = 0.
3. HD95 per region using the **BraTS convention**: false positive against an empty reference → 374 mm; both empty → 0 mm (`EV-02`). This is the opposite of what the notebook does (NaN-and-exclude), so write it as if the notebook's version doesn't exist.

```python
def hd95_brats(pred_mask, gt_mask):
    pred_empty, gt_empty = not pred_mask.any(), not gt_mask.any()
    if pred_empty and gt_empty:
        return 0.0
    if gt_empty and not pred_empty:      # false positive on empty reference
        return 374.0
    if pred_empty and not gt_empty:      # missed a real lesion — decide this
        return 374.0                      # explicitly too; state the choice in prereg
    return _hd95_surface_distance(pred_mask, gt_mask)   # normal case
```

4. Lesion-wise Dice/HD95 per `[51]` — read that paper's methods section before implementing; it's the citation that justifies your convention, so implement what it actually says, not your guess at it.
   *(Update 2026-10-17: [51] only describes the metric briefly, so the definition was pinned to the official BraTS 2023 code at commit `a8c4f77` (S8). Lesion-wise HD95 uses that code's area-weighted surface distance (S8a, approved by Jagadish Sunil Pednekar, 2026-10-17), vendored from DeepMind `surface-distance` (Apache-2.0). It is implemented in `ml/eval/lesionwise.py` and checked against the official code on synthetic volumes. Step 3's whole-region HD95 keeps its own S12 convention; the two are separate metrics with separate labels. See `prereg_v1.md` §5 J.)*
5. Volume error (mL, signed and absolute) for WT and ET.

### Day 2 — Unit tests (`EV-05`)

Before running this on a single real case, test it on synthetic volumes where you know the answer by construction:
- A perfect sphere vs. itself → Dice = 1, HD95 = 0.
- Two non-overlapping spheres → Dice = 0, HD95 = their actual surface distance in mm. *(Corrected 2026-10-17: this line used to say "HD95 = 374". The 374 mm convention applies only when a mask is empty — Day 1's rule and the official BraTS code. Two non-empty masks always get a real distance, however far apart. See `prereg_v1.md` §5 A and `tests/test_metrics.py::test_regression_separated_spheres_score_their_distance_not_374`.)*
- Empty reference, non-empty prediction → check against your Day-1 rule.
- Empty reference, empty prediction → Dice = 1, HD95 = 0.
- A single-voxel object → make sure your HD95 surface-distance code doesn't crash on a degenerate surface.

Put these in `tests/test_metrics.py`, run them in CI if you set one up (a GitHub Actions workflow that runs `pytest` on push costs you twenty minutes now and catches regressions for the rest of the project). If CI is too much overhead, at minimum: run the suite yourself before every commit that touches `metrics.py`.

### Day 3 — Export the notebook; commit the splits (`RP-01`, `DR-02`–`DR-03`)

- Pull the training loop, data loading, and augmentation out of the notebook into `ml/`. Keep the notebook around for reference, but every future run happens from scripts — a monolithic notebook is not reproducible in the sense a reviewer means it.
- Write `splits/test_250.csv` — the existing 250 case IDs, exactly as split at seed 42. This is now frozen; nothing writes to it again except the evaluation script reading from it. *(Superseded 2026-10-17: the legacy 250 are not the test set (see the correction above). Case lists are pinned by SHA-256 manifest and kept outside git pending the licence review; see `prereg_v1.md` §4.)*
- Decide **[DECIDE — D-02]** the val split inside the 1,001 training cases (RRD proposes fixed 850/151). Write `splits/train_850.csv` and `splits/val_151.csv`, and add an assertion in code — not just a comment — that all three splits are pairwise disjoint.

### Day 4 — Re-score existing checkpoints; fix the README (`DR-04`, `RP-13`)

- Run your new `metrics.py` against the epoch-19 and epoch-28 checkpoints on the 250-case set. You will *not* get the README's 0.9288/0.8869/0.8429 numbers exactly, because your HD95 and Dice conventions differ from whatever produced those — that's expected, not a bug. Write down what you get and why it differs.
- Label every table row containing these numbers "selection-contaminated" from this point forward, in every document, including your own log.
- Rename the README's "Held-Out Validation" heading — that phrase is no longer true and a reviewer who reads your code (they might) will notice the mismatch between what the repo says and what the paper claims.

### Day 5 — Pre-registration and external data request (`PR-01`, `DR-05`)

This is the single highest-leverage document you'll write this month. Draft `prereg/prereg_v1.md` and get the mentor's sign-off before you tag it. It must fix, in writing, before any test-set run happens:

- H1–H4 and their falsification thresholds (`RRD §4.2`).
- Every degradation family, level, and numeric parameter (`DG-03` — you'll finalize the parameter table in Week 2, but the *rule* for how parameters are chosen goes here now).
- The failure threshold (Dice < 0.5 on ET or TC) and its sensitivity checks at 0.3 and 0.7, plus the empty-ET-reference rule (`FD-02`–`FD-03`).
- The non-inferiority margin: 1.0 Dice point (`ST-05`).
- Which conditions are "primary" vs. "exploratory" for multiple-comparison correction (`ST-04`).
- How seeds enter paired statistical tests (`ST-07`).

Git-tag this file the moment it's signed off (`git tag prereg-frozen`). That tag's timestamp is your evidence, in the paper and to reviewers, that nothing downstream was chosen after seeing results.

Separately: email/submit the BraTS-Africa data access request today (`DR-05`). It's flagged CRITICAL risk in `RRD §20` (`R-03`) precisely because it's the one dependency you don't control the timeline of. Starting it Day 5 of Week 1 instead of Week 3 buys you two extra weeks of runway.

### End of Week 1 — Gate G0 checklist

- [ ] `metrics.py` complete and unit-tested
- [ ] Split CSVs committed, disjointness asserted in code
- [ ] Existing checkpoints re-scored and labeled
- [ ] README corrected
- [ ] Pre-registration tagged
- [ ] BraTS-Africa access requested

If any box is unchecked, do not start training M0 in Week 2. A week's delay here is cheap; a contaminated result discovered in Week 7 is not.

---

## 3. Week 2 — Degradation Module and Baseline Training (Gate G1)

### Day 1–2 — Build the degradation module (`DG-01`–`DG-09`)

Write `ml/augment/degrade.py` as one module that both training-time augmentation and inference-time evaluation import — never two copies (`DG-07`), or they will drift apart the way the notebook and app HD95 implementations did.

Finalize the parameter table left open in the PRD (`DG-03` — the PRD lists 3 blur/low-res levels but gives only two factors, ×2 and ×4; pick a third, e.g. ×3, and write it down):

| Family | Levels | Parameters (fix these numbers in `prereg_v1.md`) |
|---|---|---|
| Absent | 1 | zero-fill |
| Noise | 3 | σ = 0.05 / 0.10 / 0.20 × brain SD |
| Blur/low-res | 3 | slice-direction downsample ×2 / ×3 / ×4, then upsample |
| Bias field | 3 | peak swing 0.3 / 0.5 / 0.8 |
| Ghosting | 3 | **[DECIDE]** — PRD gives no numbers; pick k-space ghost amplitude/period and record it |
| Contrast-absent | 1 | T1ce ← T1 |
| Swap | 2 | T2↔FLAIR, T1↔T1ce |

Two rules that are easy to get wrong and hard to catch later:

1. **Order of operations (`DG-05`):** degrade the raw image *before* the per-modality foreground z-score and bounding-box crop. If you degrade after normalization, the statistics the network was trained to expect are already gone in a way that has nothing to do with your experiment.
2. **Foreground preservation (`DG-04`):** every degradation must act only inside the existing brain mask; background voxels must stay exactly 0. Write a test that degrades a case and asserts `(background_voxels_before == background_voxels_after).all()`. If that test fails, your `voxel != 0` foreground definition in preprocessing silently breaks and every downstream number is meaningless.
3. **Determinism (`DG-06`):** seed each `(case_id, condition)` pair deterministically (e.g. hash of the two strings) so any degraded image can be exactly regenerated for debugging or a reviewer's request.

### Day 3 — Visual QC (`DG-08`)

Pick one fixed case. Render every level of every family on it. Look at each image. This step exists because it's the cheapest possible bug-catcher — a ghosting artifact that looks like noise, or a "bias field" that's actually flipping intensity sign, is obvious by eye and invisible in a Dice number. Save this panel; it becomes Figure F2 in the paper (`RRD §15`).

### Day 4–5 — Start M0 and B1 (`MR-02`, `MR-06`)

- Launch M0 (seed 0) under the *new* protocol — trained on `train_850`, selected on `val_151`, never touching `test_250`.
- Start the nnU-Net baseline B1 in parallel if your compute allows, budgeted per **[DECIDE — D-07]** (matched GPU-hours to M0, declared explicitly either way — `CP-04`).
- Log wall-clock epoch time from the first epoch (`CP-01`). By the end of this week you'll have a real number to replace the PRD's "~20 min/epoch" assumption — re-run the compute budget in `RRD §13.1` with it (`CP-02`) before you commit to Week 3–4's schedule. If the real number is worse than assumed, cut from the bottom of the priority list first: `B3` (Swin UNETR), then `M2` alone, before touching the minimal 8-run set (`M0`×3, `M3`×3, `M1`, `B1`).

### End of Week 2 — Gate G1 checklist

- [ ] Degradation module built, foreground-preservation test passing
- [ ] Parameter table finalized and added to `prereg_v1.md` as a dated addendum (`PR-02` — this counts as a pre-freeze addition if done before any test-set run, otherwise it's a logged deviation)
- [ ] Visual QC panel saved
- [ ] M0 training running, epoch time logged
- [ ] Compute budget re-estimated against measured epoch time

---

## 4. Week 3 — Robust Arms and External Data (Gate G2)

- Train **M1** (M0 + sequence dropout, one pre-registered `p` in 0.1–0.25) and **M3** (M0 + dropout + degradation augmentation). **[DECIDE — D-09]**: does M3 also train on swap and contrast-absent augmentation? The RRD's proposed default is yes, with the ablation arm (`M3 − swap augmentation`) removing it — settle this before M3's first epoch, because it decides which grid conditions later count as "seen" vs. "unseen" for that model (`MR-11`).
- Chase the BraTS-Africa request if it hasn't landed. If it's clearly not going to arrive in time, this is the moment to invoke `RRD` Gate G2's fallback: stage RHUH-GBM as backup (`DR-10`), or flag to the mentor that Direction 1's external claim may need to be dropped or the whole project reframed toward Direction 2 (`D-01`). Don't discover this in Week 6.
- Run the **non-inferiority pre-check**: once M0 and M3 have at least one seed each, compute (M3 − M0) Dice on the *validation* split only (never test) and sanity-check it's not obviously blowing past the 1.0-point margin. This isn't the real test (that happens on locked test data in Week 5 with all seeds) — it's an early warning so you're not surprised.

**End of week:** external access confirmed (or backup activated), M1 and M3 trained.

---

## 5. Week 4 — Seeds, TTA, and Uncertainty Signals

- Train seeds 1 and 2 for M0 and M3 (`MR-09`). This is your heaviest compute week — the RRD's derived estimate is ~40 GPU-hours against a ~30 GPU-hour/week assumed quota, so expect this to spill into Week 5's schedule. Budget for that now rather than discovering it mid-week.
- Implement TTA (sagittal flip + mild intensity perturbation, 4–8 passes) and 3-seed ensemble inference.
- Implement the four case-level signals in `ml/eval/uncertainty.py` (`FD-01`): mean foreground entropy + boundary band, TTA pairwise Dice, ensemble pairwise Dice, TTA volume variance.
- Set any detector threshold on the **validation** split only — never test, never external (`FD-08`). Write this as a hard assertion in code (the function that fits a threshold should refuse to accept a `test` or `external` split argument), not just a discipline you promise to keep.

---

## 6. Week 5 — Run the Grid and Statistics (Gate G3)

### Running the grid (`DG-02`, Part A/B of `PRD §12`)

- Run the full 55-condition grid on the fixed 100-case subset (`DR-11` — define this subset, stratified by tumor volume and ET presence, *before* this is the first time you touch it).
- Run clean and absent conditions on the full 250.
- Run the 15 non-empty-sequence subsets for M0 and M3 only, for qualitative comparison against `[27]` (`DG-10`) — don't claim to beat it, you're not trying to.

### Statistics (`ST-01`–`ST-11`)

```python
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

# paired, per region, per condition — case is the unit of analysis, never voxels (ST-01)
stat, p = wilcoxon(dice_m3_percase, dice_m0_percase)
hl_estimate = hodges_lehmann(dice_m3_percase - dice_m0_percase)   # write this helper once, reuse everywhere
ci_lo, ci_hi = bootstrap_ci(dice_m3_percase - dice_m0_percase, n_boot=10_000)

# Holm correction WITHIN the pre-registered primary-condition family only (ST-04)
_, p_adj, _, _ = multipletests(primary_pvalues, method='holm')
```

- Test **H1** (per-sequence sensitivity pattern) and **H2** (non-inferiority + worst-decile gain) against the thresholds you froze in Week 1. Record the outcome — supported, falsified, or inconclusive — in `prereg_v1.md`'s companion results file, however it comes out. A falsified H1 isn't a failed project; it's a result (`RRD §4.2`, "if falsified" column) — this is where "top 1%" and "average" papers diverge. A paper that reports "we hypothesized X, we found not-X, here's what that means" reads as more careful than one that quietly drops an inconvenient hypothesis.
- If H1 shows genuinely no per-sequence pattern *and* H2 shows no gain from robust training, this is `RRD` Gate G3's explicit trigger to pivot toward Direction 2 using the runs you already have (`PRD §23`). That's a legitimate outcome, not a failure of the plan — the plan accounted for it.

---

## 7. Week 6 — Failure Detection and External Evaluation (Gate G4)

- Run all four detectors against the pre-registered condition subset (`FD-06`) on test-clean, degraded, and external data.
- For every AUROC you report, report the positive count next to it (`FD-07`). **[DECIDE — D-10]**: below ~10 positive cases, flag the AUROC as unreliable or omit it rather than report a number built on 4 failures — this will come up on clean data, where a decent model has few Dice<0.5 cases by construction.

```python
from sklearn.metrics import roc_auc_score
n_pos = int(failure_labels.sum())
if n_pos < 10:
    auroc = None   # report "insufficient positives (n=%d)" instead of a number
else:
    auroc = roc_auc_score(failure_labels, detector_scores)
```

- Compute AURC (risk–coverage) and selective Dice at 80%/90% coverage (`FD-04`).
- Run the external clean evaluation and, separately, external failure detection — these are two different rows in Table T7/T8, don't collapse them.

---

## 8. Week 7 — Figures, Tables, and Analysis

This week you're not generating new experiments — you're turning what exists into things a reader can absorb in ten seconds. This is where papers win or lose reviewers who are skimming.

**Figure discipline that matters more than most first-time authors expect:**
- One consistent, colorblind-safe palette across every figure (`matplotlib`'s `viridis`/`cividis`, or `seaborn`'s `colorblind` palette). A reviewer who sees red/green ET/TC/WT coding in one figure and blue/orange in the next assumes sloppiness even if the numbers are fine.
- Vector output (PDF/SVG) for every figure that goes in the paper, never a raster PNG at 72dpi pretending to be print-ready.
- One consistent font and font size across all figures, matched to the paper's body text size — figures that need a magnifying glass at print size get skipped by reviewers.
- The heatmap (F3) and risk–coverage curves (F5) are your two most important figures — the PRD explicitly frames the whole contribution around them (`PRD §11`, `RRD §15`). Spend disproportionate time on these two; the qualitative panels (F7) can be simpler.
- Pick F7's qualitative examples by the pre-registered rule (predefined percentiles: best, median, worst) *before* looking at which examples would look most flattering (`DL-04`). Cherry-picked qualitative figures are one of the fastest ways an experienced reviewer loses trust in the rest of the paper.

**Table discipline:** every mean ± SD in T3/T6 needs the seed count next to it. Every Dice/HD95 pair needs its CI. If a table cell has no CI or seed count, a reviewer's first question will be "is this one run?" — answer it before they ask.

---

## 9. Week 8 — Write the Paper (Gate G5)

### 9.1 Paper skeleton (should already exist from Day 0 — now you fill it)

For a typical IEEE conference paper (verify the exact page limit for your chosen venue — these vary by year and by ISBI vs. EMBC vs. BIBM, and I haven't checked the current cycle's call for papers):

| Section | Rough share of body text | What goes in it |
|---|---|---|
| Abstract | ~150–200 words | Problem → gap → method → headline result (one number) → significance |
| Introduction | ~15% | Funnel: clinical motivation → the "missing ≠ degraded" distinction → what's known → your three questions (RQ1–RQ3) → contributions list (C1–C4 from `RRD §23`) |
| Related Work | ~15% | Organized by theme (missing-modality, uncertainty/failure detection, generalization) — not one paragraph per paper. This is where `PRD §5`'s literature-landscape table becomes prose |
| Method | ~20% | Architecture (one paragraph — it's unchanged, say so and move on), degradation module, robust-training arms, detection signals |
| Experimental Setup | ~10% | Locked split, external data, evaluation protocol, statistics |
| Results | ~25% | H1, H2, H3 each get their own subsection with the figure/table that answers it |
| Discussion / Limitations | ~10% | The five items from `PP-04`, stated plainly |
| Conclusion | ~5% | Restate the answered questions, not new claims |

### 9.2 Writing order (do not write in reading order)

First-time authors default to writing Introduction first and running out of steam by Results. Do it backwards:

1. **Results first.** You have the numbers; write what they show, tersely, table by table.
2. **Method second**, while the implementation is fresh.
3. **Related Work third** — by now you know exactly which papers your results actually engage with, so you cite precisely instead of padding.
4. **Introduction fourth** — you can now write an accurate funnel because you know exactly what the paper delivers.
5. **Abstract last**, always last. It's a compressed Results + Introduction, and compressing something you haven't finished writing produces vague abstracts, which is the single most common tell of a rushed first paper.

### 9.3 The claims audit (`RRD §17`, `CL-01`–`CL-11`)

Before you consider a draft done, go line by line through the paper and check every evaluative adjective — "robust," "accurate," "generalizes," "state-of-the-art," "outperforms" — against `RRD §17`'s evidence requirement. Delete or qualify anything that doesn't have the evidence next to it. This single pass is disproportionately responsible for whether reviewers trust the rest of the paper.

### 9.4 Positioning paragraph (`PP-02`)

Somewhere in your Related Work or Introduction, one explicit paragraph stating how this differs from `[28]` (absent FLAIR only) and `[34]` (whole-image corruption, no per-sequence analysis, no swaps, no intervention, no external validation) — this is the paragraph that pre-empts the single most likely reviewer objection ("isn't this just [34] with extra steps?"). Write it deliberately, don't bury the distinction in a related-work list.

---

## 10. Pre-Submission Checklist

- [ ] Every claim survives the `CL-01`–`CL-11` audit
- [ ] Every number in a table traces to a checkpoint SHA and a per-case CSV (`RP-12`)
- [ ] Limitations section covers all five items in `PP-04`
- [ ] Positioning paragraph vs. `[28]`/`[34]` is explicit, not implied
- [ ] Preprints (`[28]`, `[34]`, `[44]`) cited as preprints; `[36]` not cited at all (`PP-03`)
- [ ] Figures are vector, colorblind-safe, consistent font/palette
- [ ] Reproducibility package staged: evaluation script, degradation module, configs, split CSVs, per-case CSVs, lock file (`DL-02`)
- [ ] Anonymization done correctly if the venue is double-blind — strip author names/affiliations from the PDF metadata too, not just the title page
- [ ] Template compliance: correct IEEE class file, correct page limit, correct citation style for the venue — check the *current* call for papers, don't reuse a remembered limit from a prior year
- [ ] Full read-through out loud, or by someone who hasn't seen the project — you catch different errors reading vs. hearing
- [ ] Mentor sign-off on the final draft, with time left to act on their notes (don't ask for review the night before the deadline)

---

## 11. After You Submit

- Post to arXiv around submission time if the venue allows it (most IEEE medical-imaging venues do) — this timestamps your contribution and lets people cite it before the conference proceedings appear.
- If you get reviews back: read them once, close the laptop, come back the next day. A rebuttal written in the first angry hour is never your best rebuttal.
- If rejected: reviewer comments are free labor for your next draft. The most common outcome for a strong first paper is one rejection and a resubmission with the reviewers' objections addressed — that's normal, not a failure signal.

---

## 12. The Habits That Actually Separate Top-1% Papers

None of these are in the RRD because they're not requirements on the project — they're requirements on how you work.

1. **The test set is sacred, and you treat it that way from Day 1, not from when it's convenient.** Every gate in this guide exists to operationalize this one habit.
2. **You report the hypothesis you didn't confirm.** A paper that only shows wins reads as cherry-picked even when it isn't. `RRD §4.2`'s "if falsified" column exists so you write these sections *before* you know which way they'll go — commit to reporting the outcome now, while you're neutral about it.
3. **You get outside eyes early, not at the end.** Show your mentor the pre-registration file in Week 1, not the full draft in Week 8. Show a labmate your Week 5 statistics before you've built five weeks of figures on top of a possible bug.
4. **You write the related work section like you're arguing with the two closest papers, not summarizing fifty distant ones.** `[28]` and `[34]` are the papers a reviewer will reach for first; your positioning paragraph against them matters more than citing all 54 references evenly.
5. **You practice explaining the result out loud before you write it down.** If you can't say "we found that T1ce corruption disproportionately hurts ET/TC, here's the one number that shows it" in one breath, the writing won't be clear either — fix the understanding before you fix the prose.
6. **You budget compute pessimistically and revisit the budget with real numbers in Week 2, not Week 6** (`CP-02`). The RRD's derived estimate already runs ~20% over the PRD's original guess — assume it gets worse, not better, and cut from the bottom of the priority list early.
7. **Negative and null results get the same figure quality as positive ones.** A flat risk–coverage curve, drawn as carefully as a sloped one, tells a reader you didn't just stop looking once the story got boring.
8. **You reread `RRD` §17 (claims policy) the week before submission, not just once in Week 1.** Enthusiasm creeps back into the language as a paper comes together; the audit pass in §9.3 above is not optional even if you did it once already.

---

## 13. Tools and Libraries (reference)

| Need | Typical choice |
|---|---|
| Volumetric I/O | `nibabel`, `SimpleITK` |
| Augmentation / degradation primitives | `TorchIO` (has built-in blur, bias field, ghosting, noise transforms — check whether it covers your parameter ranges before writing your own from scratch) |
| nnU-Net baseline | `nnunetv2` pip package |
| Swin UNETR baseline (optional, `B3`) | MONAI's implementation |
| Statistics | `scipy.stats` (Wilcoxon, bootstrap), `statsmodels` (Holm correction) |
| Detection metrics | `scikit-learn` (`roc_auc_score`); AURC/risk–coverage is not in sklearn — you'll write this helper yourself, following `[33]`'s definition exactly |
| Figures | `matplotlib` + `seaborn`, colorblind-safe palettes, PDF/SVG export |
| Paper | LaTeX, IEEE conference class file (check the current template from the venue's own site for your target year), Overleaf for collaborative editing |
| References | Zotero or a hand-maintained `refs.bib`, DOIs included |
| Experiment logging | A CSV per run is sufficient at this scale; Weights & Biases if you want dashboards |

---

## 14. Quick Reference: Week → RRD Gate → Primary Requirement IDs

| Week | Gate | Primary requirement IDs touched |
|---|---|---|
| 1 | G0 | `EV-01`–`EV-06`, `DR-02`–`DR-05`, `DR-11`, `PR-01`, `RP-01`, `RP-04`, `RP-13`, `MR-13` |
| 2 | G1 | `DG-01`–`DG-09`, `MR-02`, `MR-06`, `CP-01` |
| 3 | G2 | `MR-03`, `MR-05`, `DR-05`, `MR-11`, `D-09` |
| 4 | — | `MR-09`, `FD-01`, `FD-08` |
| 5 | G3 | `DG-02`, `DG-10`, `ST-01`–`ST-07`, H1/H2 outcomes |
| 6 | G4 | `FD-02`–`FD-08` |
| 7 | — | `DL-04`, F1–F8, T1–T9 |
| 8 | G5 | `DL-02`–`DL-06`, `RP-*`, `CL-01`–`CL-11`, `PP-*` |

---

*Sources used for this document:* `RRD_Research.md` and `PRD_Research.md` only. No repository code, notebook, or external tooling documentation was checked while writing this guide — verify library names/APIs and the venue's current page limit before relying on them.
