"""Paper figures: one style, one region palette, deterministic output.

Region colours are fixed by entity (WT / TC / ET), never by rank, and come
from the first three slots of a palette checked for colour-vision-deficiency
separation. ET's aqua is under 3:1 contrast on white, so every figure labels
regions in text as well as colour, and each figure has a matching table.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from ml.eval.metrics import REGIONS
from ml.eval.protocol import (
    CLEAN,
    CONDITIONS_BY_ID,
    FAMILY_LABELS,
    GRADED_FAMILIES,
    SEQUENCE_LABELS,
    SEQUENCES,
)

REGION_COLORS = {"WT": "#2a78d6", "TC": "#eb6834", "ET": "#1baf7a"}
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8985"
GRID = "#e4e3df"
WARNING_INK = "#8a1c1c"

# Diverging map for ΔDice: loss (warm) -> neutral grey at 0 -> gain (cool).
DELTA_CMAP = LinearSegmentedColormap.from_list("delta_dice", ["#b4441c", "#e9a27f", "#ecebe8", "#8fb6e8", "#1f5fae"])

HEATMAP_COLUMNS: tuple[tuple[str, int], ...] = (("absent", 1),) + tuple(
    (family, level) for family in GRADED_FAMILIES for level in (1, 2, 3)
)
OTHER_CONDITIONS: tuple[str, ...] = ("contrast_absent__t1ce", "swap__t2_flair", "swap__t1_t1ce")


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "svg.hashsalt": "paper-metrics",
        }
    )


def save_figure(fig, out_dir: Path, stem: str) -> list[Path]:
    """PNG (300 dpi) and vector PDF, with timestamps stripped so reruns are byte-stable."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png, pdf = out_dir / f"{stem}.png", out_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(pdf, bbox_inches="tight", metadata={"CreationDate": None, "Producer": None, "Creator": None})
    return [png, pdf]


def evidence_banner(fig, text: str, *, warning: bool = True) -> None:
    fig.text(0.01, 0.995, text, ha="left", va="top", fontsize=7.5, color=WARNING_INK if warning else INK_2, weight="bold" if warning else "normal")


def plot_dice_distributions(long: pd.DataFrame, *, title: str, cohort: str, evidence: str):
    """Per-case Dice for WT/TC/ET: every case drawn, box for quartiles, full 0-1 axis."""
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    rng = np.random.default_rng(0)
    labels = []
    for i, region in enumerate(REGIONS):
        vals = long.loc[long["region"] == region, "dice"].astype(float).to_numpy()
        ax.boxplot(
            [vals], positions=[i], widths=0.45, showfliers=False, patch_artist=True,
            boxprops={"facecolor": "none", "edgecolor": INK_2, "linewidth": 1},
            medianprops={"color": INK, "linewidth": 1.5},
            whiskerprops={"color": INK_2, "linewidth": 1}, capprops={"color": INK_2, "linewidth": 1},
        )
        ax.scatter(i + rng.uniform(-0.17, 0.17, vals.size), vals, s=7, color=REGION_COLORS[region], alpha=0.55, linewidths=0, zorder=3)
        median = float(np.median(vals))
        ax.text(i + 0.27, median, f"median {median:.3f}", va="center", fontsize=7.5, color=INK_2)
        labels.append(f"{region}\nn = {vals.size}")
    ax.axhline(0.5, color=INK_MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.text(-0.55, 0.51, "Dice = 0.5", ha="left", va="bottom", fontsize=7, color=INK_MUTED)
    ax.set_xticks(range(len(REGIONS)), labels)
    ax.set_xlim(-0.6, len(REGIONS) - 0.4)
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("Dice per case (unitless)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(f"{title}\n{cohort}", loc="left")
    evidence_banner(fig, evidence)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_hd95_conventions(summary: pd.DataFrame, *, title: str, cohort: str, evidence: str):
    """Mean HD95 per region under two empty-mask conventions, with bootstrap CIs.

    `summary` columns: region, convention, label, mean, ci_low, ci_high, n.
    """
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    conventions = list(dict.fromkeys(summary["convention"]))
    offsets = np.linspace(-0.15, 0.15, len(conventions))
    for region_idx, region in enumerate(REGIONS):
        for conv, off in zip(conventions, offsets):
            row = summary[(summary["region"] == region) & (summary["convention"] == conv)].iloc[0]
            y = region_idx + off
            filled = conv == conventions[-1]
            ax.errorbar(
                row["mean"], y, xerr=[[row["mean"] - row["ci_low"]], [row["ci_high"] - row["mean"]]],
                fmt="o", ms=6, color=REGION_COLORS[region], mfc=REGION_COLORS[region] if filled else "white",
                mew=1.5, elinewidth=1.2, capsize=0,
            )
            ax.text(row["ci_high"] + 0.4, y, f"{row['label']}: {row['mean']:.2f} mm (n = {int(row['n'])})", va="center", fontsize=7.5, color=INK_2)
    ax.set_yticks(range(len(REGIONS)), REGIONS)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.9)
    ax.set_xlabel("Mean HD95 (mm), 95% case-bootstrap CI")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(f"{title}\n{cohort}", loc="left")
    evidence_banner(fig, evidence)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def delta_dice_matrix(
    per_case: pd.DataFrame, *, model_id: str, region: str, statistic: str = "median"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Paired per-case ΔDice (condition − clean) aggregated per sequence × family/level.

    `per_case` must hold one value per case (seed-averaged). Only cases with
    both a clean and a degraded row enter a cell; each cell's case count is
    returned beside it. Returns (sequence matrix, its counts, other-conditions
    table) — contrast-absent and swaps have no single sequence row.
    """
    sub = per_case[(per_case["model_id"] == model_id) & (per_case["region"] == region)]
    clean = sub[sub["condition_id"] == CLEAN].set_index("case_id")["dice"]
    agg = {"median": np.median, "mean": np.mean}[statistic]
    cols = [f"{FAMILY_LABELS[f]} L{lvl}" if f in GRADED_FAMILIES else FAMILY_LABELS[f] for f, lvl in HEATMAP_COLUMNS]
    matrix = pd.DataFrame(np.nan, index=[SEQUENCE_LABELS[s] for s in SEQUENCES], columns=cols)
    counts = pd.DataFrame(0, index=matrix.index, columns=cols)
    other = []
    for cond_id, grp in sub[sub["condition_id"] != CLEAN].groupby("condition_id"):
        degraded = grp.set_index("case_id")["dice"]
        paired = degraded.index.intersection(clean.index)
        if not len(paired):
            continue
        value = float(agg((degraded[paired] - clean[paired]).to_numpy()))
        cond = CONDITIONS_BY_ID[cond_id]
        if cond.condition_id in OTHER_CONDITIONS:
            other.append({"condition_id": cond_id, "delta": value, "n": len(paired)})
            continue
        col = f"{FAMILY_LABELS[cond.family]} L{cond.level}" if cond.family in GRADED_FAMILIES else FAMILY_LABELS[cond.family]
        matrix.loc[SEQUENCE_LABELS[cond.sequence], col] = value
        counts.loc[SEQUENCE_LABELS[cond.sequence], col] = len(paired)
    return matrix, counts, pd.DataFrame(other, columns=["condition_id", "delta", "n"])


def plot_delta_heatmap(matrices: dict, *, title: str, cohort: str, evidence: str, limit: float = 0.5):
    """WT/TC/ET panels of median paired ΔDice, one symmetric colour scale for all.

    `matrices` maps region -> (matrix, counts) from `delta_dice_matrix`.
    Empty cells are drawn hatched and labelled "n/a", never filled in.
    """
    fig, axes = plt.subplots(len(matrices), 1, figsize=(7.4, 2.0 * len(matrices) + 0.8), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (region, (matrix, counts)) in zip(axes, matrices.items()):
        data = matrix.to_numpy(dtype=float)
        im = ax.imshow(np.ma.masked_invalid(data), cmap=DELTA_CMAP, vmin=-limit, vmax=limit, aspect="auto")
        for (r, c), v in np.ndenumerate(data):
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, hatch="///", edgecolor=GRID, linewidth=0))
                ax.text(c, r, "n/a", ha="center", va="center", fontsize=6.5, color=INK_MUTED)
            else:
                ax.text(c, r, f"{v:+.2f}\nn={int(counts.iat[r, c])}", ha="center", va="center", fontsize=6, color=INK)
        ax.set_yticks(range(matrix.shape[0]), matrix.index)
        ax.set_ylabel(region, rotation=0, ha="right", va="center", fontsize=10, color=REGION_COLORS[region], weight="bold")
    axes[-1].set_xticks(range(matrix.shape[1]), matrix.columns, rotation=45, ha="right")
    cbar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cbar.set_label("Median paired ΔDice (degraded − clean), Dice units")
    axes[0].set_title(f"{title}\n{cohort}", loc="left")
    evidence_banner(fig, evidence, warning=False)
    return fig


def plot_risk_coverage(curves: dict, *, title: str, cohort: str, evidence: str, n_cases: int):
    """Selective risk (1 − Dice) against coverage, one line per detector, plus the oracle."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    for color, (name, (coverage, risk, aurc_value)) in zip(palette, curves.items()):
        ax.plot(coverage, risk, color=color, linewidth=2, label=f"{name} (AURC {aurc_value:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Coverage (fraction of cases retained)")
    ax.set_ylabel("Selective risk, mean (1 − Dice)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title(f"{title}\n{cohort}, n = {n_cases}", loc="left")
    evidence_banner(fig, evidence, warning=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_mri_panel(slices: dict, ref_slice: np.ndarray, *, title: str, subtitle: str):
    """Four sequences and FLAIR with reference region outlines, one axial slice.

    `slices` maps sequence key -> 2-D array (already oriented for display).
    Each sequence is windowed to its own 0.5-99.5 percentile inside the brain.
    """
    fig, axes = plt.subplots(1, 5, figsize=(9.6, 2.5))
    for ax, seq in zip(axes, SEQUENCES):
        img = slices[seq]
        brain = img[img != 0]
        lo, hi = np.percentile(brain, [0.5, 99.5]) if brain.size else (0, 1)
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(SEQUENCE_LABELS[seq], fontsize=9)
    flair = slices["flair"]
    brain = flair[flair != 0]
    lo, hi = np.percentile(brain, [0.5, 99.5]) if brain.size else (0, 1)
    axes[-1].imshow(flair, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    # TC often shares its outer edge with ET (core inside an enhancing rim), so
    # it is drawn wider underneath ET to stay visible.
    for region, labels, width in (("WT", (1, 2, 4), 1.0), ("TC", (1, 4), 2.4), ("ET", (4,), 0.8)):
        mask = np.isin(ref_slice, labels)
        if mask.any():
            axes[-1].contour(mask, levels=[0.5], colors=[REGION_COLORS[region]], linewidths=width)
    axes[-1].set_title("FLAIR + reference", fontsize=9)
    handles = [plt.Line2D([], [], color=REGION_COLORS[r], linewidth=1.5, label=r) for r in REGIONS]
    axes[-1].legend(handles=handles, loc="lower right", fontsize=6.5, labelcolor="white", handlelength=1.2)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(f"{title}\n{subtitle}", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return fig
