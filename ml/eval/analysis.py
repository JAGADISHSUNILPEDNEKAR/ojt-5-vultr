"""Section-level analyses for RQ1-RQ3, written against the per-case schema.

None of these has genuine input yet (no M0-M3 grid, no detector outputs).
They are exercised by unit tests on synthetic per-case rows and run in the
notebook only when real files appear under ``PAPER_RESULTS_ROOT``.

Inputs are seed-averaged per-case rows (`ml.eval.results.seed_average`) for a
single cohort, so each case enters every statistic once.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.eval import detection, protocol, stats
from ml.eval.metrics import REGIONS, TAG_INFERENCE_FAILED, TAG_PRED_EMPTY, TAG_REF_EMPTY
from ml.eval.protocol import CLEAN, CONDITIONS_BY_ID


def _single_cohort(per_case: pd.DataFrame) -> None:
    if "cohort" in per_case.columns and per_case["cohort"].nunique() > 1:
        raise ValueError("analyse one cohort at a time; cases from different cohorts are not paired")


GRID_CONDITION_IDS = frozenset({CLEAN, *(c.condition_id for c in protocol.CONDITIONS)})  # clean and the 55-condition grid


def _grid_only(per_case: pd.DataFrame) -> None:
    """Tests run on the registered grid only; DG-10's sequence subsets are never tested (EVAL-1 Q6)."""
    outside = sorted(set(per_case["condition_id"]) - GRID_CONDITION_IDS)
    if outside:
        raise ValueError(f"{len(outside)} condition(s) outside the registered grid; DG-10 subsets are never tested (Q6)")


def condition_effects(
    per_case: pd.DataFrame,
    *,
    model_id: str,
    tail_threshold: float = 0.5,
    n_resamples: int = stats.DEFAULT_N_RESAMPLES,
    seed: int = stats.DEFAULT_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Paired degraded-vs-clean Dice per condition and region for one model (RQ1).

    Holm-Bonferroni is applied across the primary family only (all primary
    conditions x regions present); exploratory rows keep their raw p-value. A
    Wilcoxon test that is undefined because every difference is zero enters
    the Holm family as p = 1 (no evidence of a difference), so the family size
    does not shrink; such rows are flagged in `p_note`.
    """
    _single_cohort(per_case)
    _grid_only(per_case)
    sub = per_case[per_case["model_id"] == model_id]
    rows = []
    for region in REGIONS:
        reg = sub[sub["region"] == region]
        clean = reg[reg["condition_id"] == CLEAN].set_index("case_id")
        for cond_id, grp in reg[reg["condition_id"] != CLEAN].groupby("condition_id", sort=True):
            degraded = grp.set_index("case_id")
            paired = degraded.index.intersection(clean.index)
            cond = CONDITIONS_BY_ID[cond_id]
            row = {
                "model_id": model_id, "condition_id": cond_id, "family": cond.family, "sequence": cond.sequence,
                "level": cond.level, "primary": cond.primary, "region": region, "n_paired": len(paired),
                "n_degraded_without_clean": len(degraded.index.difference(clean.index)),
            }
            if len(paired):
                x = degraded.loc[paired, "dice"].to_numpy(float)
                y = clean.loc[paired, "dice"].to_numpy(float)
                cmp = stats.paired_comparison(x, y, n_resamples=n_resamples, seed=seed)
                # Seed-averaged rows carry no edge-case tags: report the counts
                # as unavailable rather than as zero.
                has_tags = "dice_tag" in degraded.columns
                tags = degraded.loc[paired, "dice_tag"] if has_tags else None
                row.update(
                    clean_median=float(np.median(y)), degraded_median=float(np.median(x)),
                    median_delta=float(np.median(x - y)), hl_delta=cmp["hodges_lehmann"],
                    hl_ci_low=cmp["hl_ci_low"], hl_ci_high=cmp["hl_ci_high"],
                    p_wilcoxon=cmp["pvalue"], n_zero_diff=cmp["n_zero"], p_note=cmp["status"],
                    n_degraded_below=int(np.count_nonzero(x < tail_threshold)),
                    n_ref_empty_pred_nonempty=int((tags == TAG_REF_EMPTY).sum()) if has_tags else np.nan,
                    n_pred_empty_ref_nonempty=int((tags == TAG_PRED_EMPTY).sum()) if has_tags else np.nan,
                    n_inference_failed=int((tags == TAG_INFERENCE_FAILED).sum()) if has_tags else np.nan,  # REG-12 P1
                )
            rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_holm_primary"] = np.nan
    fam = out["primary"] & out["n_paired"].gt(0)
    if fam.any():
        p_in = out.loc[fam, "p_wilcoxon"].fillna(1.0).to_numpy()
        out.loc[fam, "p_holm_primary"] = stats.holm_adjust(p_in)
    out["holm_family_size"] = int(fam.sum())
    return out


def arm_comparison(
    per_case: pd.DataFrame,
    *,
    model_a: str,
    model_b: str,
    tail_threshold: float = 0.5,
    n_resamples: int = stats.DEFAULT_N_RESAMPLES,
    seed: int = stats.DEFAULT_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """model_a − model_b on matched cases, per condition and region (RQ2).

    Also reports each arm's worst-decile mean and fraction below the tail
    threshold on exactly the matched cases, so tails are compared like for like.
    Holm-Bonferroni is applied across this contrast's primary rows only (§5 K: the
    23 primary conditions x 3 regions); clean and exploratory rows keep their raw
    p-value. An undefined Wilcoxon test enters the family as p = 1, as in
    `condition_effects`. Conditions outside the registered grid (DG-10's sequence
    subsets) are refused: they are never tested (EVAL-1 Q6).
    """
    _single_cohort(per_case)
    _grid_only(per_case)
    rows = []
    for (cond_id, region), grp in per_case[per_case["model_id"].isin([model_a, model_b])].groupby(["condition_id", "region"], sort=True):
        a = grp[grp["model_id"] == model_a].set_index("case_id")["dice"]
        b = grp[grp["model_id"] == model_b].set_index("case_id")["dice"]
        matched = a.index.intersection(b.index)
        row = {"condition_id": cond_id, "region": region, "model_a": model_a, "model_b": model_b,
               "n_matched": len(matched), "n_unmatched": len(a.index.symmetric_difference(b.index))}
        if len(matched):
            xa, xb = a[matched].to_numpy(float), b[matched].to_numpy(float)
            cmp = stats.paired_comparison(xa, xb, n_resamples=n_resamples, seed=seed)
            row.update(
                hl_delta=cmp["hodges_lehmann"], hl_ci_low=cmp["hl_ci_low"], hl_ci_high=cmp["hl_ci_high"],
                p_wilcoxon=cmp["pvalue"], p_note=cmp["status"],
                worst_decile_a=stats.worst_decile_mean(xa), worst_decile_b=stats.worst_decile_mean(xb),
                frac_below_a=stats.fraction_below(xa, tail_threshold), frac_below_b=stats.fraction_below(xb, tail_threshold),
            )
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["family"] = ["clean" if c == CLEAN else CONDITIONS_BY_ID[c].family for c in out["condition_id"]]
    out["primary"] = [c != CLEAN and CONDITIONS_BY_ID[c].primary for c in out["condition_id"]]
    out["p_holm_primary"] = np.nan
    fam = out["primary"] & out["n_matched"].gt(0)
    if fam.any():
        out.loc[fam, "p_holm_primary"] = stats.holm_adjust(out.loc[fam, "p_wilcoxon"].fillna(1.0).to_numpy())
    out["holm_family_size"] = int(fam.sum())
    return out


def non_inferiority_table(
    per_case: pd.DataFrame,
    *,
    model_new: str = "M3",
    model_ref: str = "M0",
    margin_points: float = -1.0,
    n_resamples: int = stats.DEFAULT_N_RESAMPLES,
    seed: int = stats.DEFAULT_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Clean-data non-inferiority per region, differences in Dice points (ST-05)."""
    _single_cohort(per_case)
    clean = per_case[per_case["condition_id"] == CLEAN]
    rows = []
    for region in REGIONS:
        reg = clean[clean["region"] == region]
        a = reg[reg["model_id"] == model_new].set_index("case_id")["dice"]
        b = reg[reg["model_id"] == model_ref].set_index("case_id")["dice"]
        matched = a.index.intersection(b.index)
        if not len(matched):
            rows.append({"region": region, "n": 0, "status": "no matched cases"})
            continue
        diff_points = 100.0 * (a[matched].to_numpy(float) - b[matched].to_numpy(float))
        rows.append({"region": region, **stats.non_inferiority(diff_points, margin_points, n_resamples=n_resamples, seed=seed), "status": "ok"})
    return pd.DataFrame(rows)


def detection_summary(
    per_case: pd.DataFrame,
    detector_scores: pd.DataFrame,
    *,
    thresholds=(0.3, 0.5, 0.7),
    coverages=(0.8, 0.9),
    min_positives: int = 10,
    case_quality: str | None = None,
    n_resamples: int = stats.DEFAULT_N_RESAMPLES,
    seed: int = stats.DEFAULT_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """AURC, AUROC per failure threshold, and selective Dice (RQ3).

    Case quality for AURC and selective Dice combines ET and TC Dice by
    `case_quality`: "min" (with it, risk > 1 − t exactly when the case fails
    at t) or "mean". The default is the protocol's `detection_case_quality`.
    risk = 1 − quality; the `selective_dice_*` columns hold mean case quality.

    One row per (model, condition, detector). Cases are matched between the
    per-case metrics and the detector scores; unmatched cases are counted.
    """
    _single_cohort(per_case)
    if case_quality is None:
        case_quality = protocol.param("detection_case_quality")
    if case_quality not in ("mean", "min"):
        raise ValueError("case_quality must be 'mean' or 'min'")
    keys = ["case_id", "model_id", "condition_id"]
    et_tc = per_case[per_case["region"].isin(["ET", "TC"])]
    quality = et_tc.groupby(keys)["dice"].agg(case_quality).rename("quality").reset_index()
    rows = []
    for (model_id, cond_id, det), scores in detector_scores.groupby(["model_id", "condition_id", "detector"], sort=True):
        merged = scores.merge(quality, on=keys, how="inner")
        n_unmatched = len(scores) - len(merged)
        case_ids = merged["case_id"]
        if merged.empty:
            rows.append({"model_id": model_id, "condition_id": cond_id, "detector": det, "n": 0, "n_unmatched": n_unmatched})
            continue
        score = merged["score"].to_numpy(float)
        risk = 1.0 - merged["quality"].to_numpy(float)
        row = {"model_id": model_id, "condition_id": cond_id, "detector": det, "n": len(merged), "n_unmatched": n_unmatched}
        aurc_ci = stats.bootstrap_statistic(lambda r_, s_: detection.aurc(r_, -s_), risk, score, n_resamples=n_resamples, seed=seed)
        row.update(aurc=aurc_ci.estimate, aurc_ci_low=aurc_ci.low, aurc_ci_high=aurc_ci.high)
        for cov in coverages:
            row[f"selective_dice_{int(round(cov * 100))}"] = detection.selective_dice(1.0 - risk, -score, cov)
        sub_cases = et_tc[et_tc["case_id"].isin(case_ids) & (et_tc["model_id"] == model_id) & (et_tc["condition_id"] == cond_id)]
        for t in thresholds:
            labels = detection.failure_table(sub_cases, t, keys=("case_id",)).set_index("case_id").loc[case_ids, "failed"].to_numpy()
            res = detection.auroc_with_rule(labels, score, min_positives=min_positives)
            row[f"n_pos_{t:g}"], row[f"n_neg_{t:g}"] = res["n_pos"], res["n_neg"]
            row[f"auroc_{t:g}"], row[f"auroc_status_{t:g}"] = res["auroc"], res["status"]
            if res["auroc"] is not None:
                ci = stats.bootstrap_statistic(detection.auroc_or_nan, labels, score, n_resamples=n_resamples, seed=seed)
                row[f"auroc_ci_low_{t:g}"], row[f"auroc_ci_high_{t:g}"] = ci.low, ci.high
        rows.append(row)
    return pd.DataFrame(rows)
