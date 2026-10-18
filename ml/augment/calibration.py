"""Severity calibration and visual QC for the degradation families (RRD DG-03, DG-08).

Severity is measured where the network sees it: as the RMS change of the
per-sequence foreground z-score (the pipeline's normalisation), over the
clean brain mask. One number per (case, sequence, family, level) makes the
families comparable, and gives ghosting — the one family with no documented
levels — a rule: choose its intensity so its RMS change matches the noise
family's at the same level.

Calibration runs on training-split cases only. Confirmatory hold-out cases are
refused: `--heldout-split` must be the access guard's locked list, which is
hash-verified. This is a CPU-only parameter study on raw images: no model, no
inference, no test data.

    python -m ml.augment.calibration --case-dir ~/Downloads/BraTS2021_00003 \
        --train-split $PAPER_RESULTS_ROOT/case_lists/training.csv \
        --heldout-split $PAPER_RESULTS_ROOT/case_lists/confirmatory_holdout.csv --out results/protocol_qc

(Until 2026-10-17 the splits were the legacy `train_cases.csv` / `val_cases.csv`;
the 2026-10-17 partition replaced them, docs/research/case_lists.json.)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ml.augment import degrade
from ml.eval import protocol
from ml.eval.results import load_case_ids, sha256_file

GRADED = ("noise", "blur", "bias", "ghost")


def zscore(volume: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """The pipeline's per-sequence foreground z-score (notebook §8.3; backend preprocessing).

    Copied rather than imported so research code does not load the app
    package; `tests/test_augment.py` checks it against the backend function.
    """
    fg = volume != 0
    if not fg.any():
        return np.zeros_like(volume, dtype=np.float32)
    values = volume[fg]
    out = volume.astype(np.float32).copy()
    out[fg] = (values - float(values.mean())) / max(float(values.std()), eps)
    return out


def relative_rms_change(clean: np.ndarray, degraded: np.ndarray) -> float:
    """RMS of the change in z-scored intensities over the clean brain mask."""
    mask = clean != 0
    if not mask.any():
        return 0.0
    diff = zscore(degraded).astype(np.float64) - zscore(clean)
    return float(math.sqrt(np.mean(diff[mask] ** 2)))


def solve_ghost_intensity(volume: np.ndarray, target_rms: float, *, period: int, axis: int, restore_halfwidth: int, iterations: int = 30) -> dict:
    """Bisection for the intensity whose RMS change equals `target_rms`.

    Uses linearity: ghosting(x, a) = x − a·D with D = x − ghosting_kspace(x, 1),
    so D is computed once. Returns NaN intensity if even a = 1 falls short.
    """
    x = np.asarray(volume, dtype=np.float64)
    mask = x != 0
    change_at_one = x - degrade.ghosting_kspace(x, 1.0, period, axis, restore_halfwidth)

    def rms(a: float) -> float:
        out, _ = degrade._finalize(x - a * change_at_one, mask)
        return relative_rms_change(x, out)

    top = rms(1.0)
    if top < target_rms:
        return {"intensity": math.nan, "achieved_rms": top, "reachable": False}
    lo, hi = 0.0, 1.0
    for _ in range(iterations):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rms(mid) < target_rms else (lo, mid)
    a = (lo + hi) / 2
    return {"intensity": a, "achieved_rms": rms(a), "reachable": True}


def load_case(case_dir: Path) -> tuple[str, dict, np.ndarray, dict]:
    import nibabel as nib

    case_id = case_dir.name
    paths = {seq: case_dir / f"{case_id}_{seq}.nii.gz" for seq in (*protocol.SEQUENCES, "seg")}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{case_id}: missing {missing}")
    images = {seq: nib.load(p) for seq, p in paths.items()}
    zooms = {tuple(float(z) for z in img.header.get_zooms()[:3]) for img in images.values()}
    if zooms != {(1.0, 1.0, 1.0)}:
        raise ValueError(f"{case_id}: expected 1 mm isotropic, got {zooms}")
    volumes = {seq: np.asarray(images[seq].dataobj, dtype=np.float32) for seq in protocol.SEQUENCES}
    seg = np.asarray(images["seg"].dataobj)
    hashes = {str(p): sha256_file(p) for p in paths.values()}
    return case_id, volumes, seg, hashes


def severity_rows(case_id: str, volumes: dict) -> tuple[list[dict], list[dict]]:
    """Measured RMS change for every graded condition on one case, and the ghost calibration."""
    rows, ghost_rows = [], []
    noise_levels = protocol.param("noise_sigma_x_brain_sd")
    for seq in protocol.SEQUENCES:
        clean = volumes[seq]
        for level in (1, 2, 3):
            for model in ("gaussian", "rician"):
                rng = np.random.default_rng(degrade.derive_seed(case_id, f"noise__{seq}__l{level}"))
                fn = degrade.gaussian_noise if model == "gaussian" else degrade.rician_noise
                out, _ = fn(clean, noise_levels[level - 1], rng)
                rows.append({"case_id": case_id, "sequence": seq, "family": "noise" if model == "gaussian" else "noise_rician_alt",
                             "level": level, "parameter": noise_levels[level - 1], "rms_change": relative_rms_change(clean, out)})
            factor = protocol.param("blur_slice_downsample_factor")[level - 1]
            out, _ = degrade.low_resolution(clean, factor, protocol.param("blur_axis"))
            rows.append({"case_id": case_id, "sequence": seq, "family": "blur", "level": level, "parameter": factor,
                         "rms_change": relative_rms_change(clean, out)})
            swing = protocol.param("bias_field_peak_swing")[level - 1]
            rng = np.random.default_rng(degrade.derive_seed(case_id, f"bias__{seq}__l{level}"))
            out, _ = degrade.bias_field(clean, swing, rng, protocol.param("bias_field_order"))
            rows.append({"case_id": case_id, "sequence": seq, "family": "bias", "level": level, "parameter": swing,
                         "rms_change": relative_rms_change(clean, out)})
            target = next(r["rms_change"] for r in rows if r["sequence"] == seq and r["family"] == "noise" and r["level"] == level)
            solved = solve_ghost_intensity(
                clean, target, period=protocol.param("ghosting_period"), axis=protocol.param("ghosting_axis"),
                restore_halfwidth=protocol.param("ghosting_restore_halfwidth"),
            )
            ghost_rows.append({"case_id": case_id, "sequence": seq, "level": level, "target_rms": target, **solved})
    return rows, ghost_rows


def qc_figure(case_id: str, volumes: dict, seg: np.ndarray, seq: str, ghost_intensities: list[float]):
    """Clean and the three levels of each graded family for one sequence, one shared window per row."""
    import matplotlib.pyplot as plt

    from ml.eval.figures import apply_style

    apply_style()
    wt = np.isin(seg, (1, 2, 4))
    z = int(np.argmax(wt.sum(axis=(0, 1))))
    y = int(np.argmax(wt.sum(axis=(0, 2))))
    clean = volumes[seq]
    fig, axes = plt.subplots(4, 4, figsize=(8.6, 9.2))
    noise_levels = protocol.param("noise_sigma_x_brain_sd")
    for r, family in enumerate(GRADED):
        coronal = family == "blur"  # slice-direction (S-I) low resolution is only visible out of plane
        panels = [("clean", clean)]
        for level in (1, 2, 3):
            if family == "noise":
                rng = np.random.default_rng(degrade.derive_seed(case_id, f"noise__{seq}__l{level}"))
                out, _ = degrade.gaussian_noise(clean, noise_levels[level - 1], rng)
                label = f"L{level}: σ = {noise_levels[level - 1]:g} × brain SD"
            elif family == "blur":
                factor = protocol.param("blur_slice_downsample_factor")[level - 1]
                out, _ = degrade.low_resolution(clean, factor, protocol.param("blur_axis"))
                label = f"L{level}: ×{factor} slice thickness"
            elif family == "bias":
                swing = protocol.param("bias_field_peak_swing")[level - 1]
                rng = np.random.default_rng(degrade.derive_seed(case_id, f"bias__{seq}__l{level}"))
                out, _ = degrade.bias_field(clean, swing, rng, protocol.param("bias_field_order"))
                label = f"L{level}: peak-to-peak {swing:g}"
            else:
                a = ghost_intensities[level - 1]
                out, _ = degrade.ghosting(clean, a, protocol.param("ghosting_period"), protocol.param("ghosting_axis"), protocol.param("ghosting_restore_halfwidth"))
                label = f"L{level}: intensity {a:.3f}"
            panels.append((label, out))
        brain = clean[clean != 0]
        lo, hi = np.percentile(brain, [0.5, 99.5])
        for c, (label, vol) in enumerate(panels):
            ax = axes[r, c]
            img = vol[:, y, :].T if coronal else vol[:, :, z].T
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="lower" if coronal else "upper", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(label, fontsize=7.5)
        axes[r, 0].set_ylabel(f"{protocol.FAMILY_LABELS[family]}\n({'coronal' if coronal else 'axial'})", fontsize=8.5)
    fig.suptitle(
        f"Degradation QC, {protocol.SEQUENCE_LABELS[seq]} of {case_id} (training split)\n"
        f"CANDIDATE parameters, not approved; axial slice {z}, coronal slice {y}; each row shares the clean window",
        x=0.01, ha="left", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--case-dir", action="append", required=True, type=Path)
    parser.add_argument("--train-split", required=True, type=Path)
    parser.add_argument("--heldout-split", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--qc-case", help="case ID for the QC figures (default: the first case)")
    args = parser.parse_args(argv)

    train, heldout = set(load_case_ids(args.train_split)), set(load_case_ids(args.heldout_split))
    for case_dir in args.case_dir:
        cid = case_dir.expanduser().name
        if cid in heldout:
            raise SystemExit(f"{cid} is in the held-out 250-case set; calibration uses training-split cases only")
        if cid not in train:
            raise SystemExit(f"{cid} is not in the training split")

    out = args.out.expanduser()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    # Every case-data reader goes through the access guard (prereg_v1.md §11),
    # which checks these IDs against the hash-verified locked list and logs the decision.
    from ml.eval.runs import AccessDenied, LockedCaseList, check_case_access

    try:
        check_case_access(
            [d.expanduser().name for d in args.case_dir],
            purpose="severity calibration on training-split cases",
            log_path=out / "access_log.jsonl",
            locked=LockedCaseList.load(args.heldout_split),
            script="ml.augment.calibration",
        )
    except AccessDenied as exc:
        raise SystemExit(f"access refused: {exc}") from None
    all_rows, all_ghost, inputs, loaded = [], [], {}, {}
    for case_dir in args.case_dir:
        case_id, volumes, seg, hashes = load_case(case_dir.expanduser())
        inputs.update(hashes)
        rows, ghost_rows = severity_rows(case_id, volumes)
        all_rows += rows
        all_ghost += ghost_rows
        loaded[case_id] = (volumes, seg)
        print(f"{case_id}: {len(rows)} severity rows, {len(ghost_rows)} ghost calibrations")

    severity = pd.DataFrame(all_rows)
    ghost = pd.DataFrame(all_ghost)
    severity.to_csv(out / "severity_rms_by_case.csv", index=False)
    ghost.to_csv(out / "ghost_calibration_by_case.csv", index=False)

    summary = (
        severity.groupby(["family", "level", "parameter"])["rms_change"]
        .agg(n="count", median="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75), min="min", max="max")
        .reset_index()
    )
    ghost_summary = (
        ghost.groupby("level")
        .agg(n=("intensity", "size"), n_unreachable=("reachable", lambda s: int((~s.astype(bool)).sum())),
             intensity_median=("intensity", "median"), intensity_min=("intensity", "min"), intensity_max=("intensity", "max"),
             target_rms_median=("target_rms", "median"))
        .reset_index()
    )
    summary.to_csv(out / "severity_rms_summary.csv", index=False)
    ghost_summary.to_csv(out / "ghost_calibration_summary.csv", index=False)

    qc_case = args.qc_case or next(iter(loaded))
    volumes, seg = loaded[qc_case]
    candidates = [float(ghost_summary.set_index("level").at[lvl, "intensity_median"]) for lvl in (1, 2, 3)]
    for seq in protocol.SEQUENCES:
        import matplotlib.pyplot as plt

        from ml.eval.figures import save_figure

        fig = qc_figure(qc_case, volumes, seg, seq, candidates)
        save_figure(fig, out / "figures", f"qc_degradations_{qc_case}_{seq}")
        plt.close(fig)

    manifest = {
        "purpose": "severity calibration and visual QC of CANDIDATE degradation parameters (not approved)",
        "cases": sorted(loaded),
        "inputs": inputs,
        "train_split": {"file": str(args.train_split), "sha256": sha256_file(args.train_split)},
        "heldout_split": {"file": str(args.heldout_split), "sha256": sha256_file(args.heldout_split)},
        "parameters": {p.key: {"value": p.value, "status": p.status} for p in protocol.PARAMS if p.key.startswith(("noise", "blur", "bias", "ghosting"))},
        "ghost_intensity_candidates_from_median": candidates,
    }
    (out / "calibration_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(summary.to_string(index=False))
    print(ghost_summary.to_string(index=False))


if __name__ == "__main__":
    main()
