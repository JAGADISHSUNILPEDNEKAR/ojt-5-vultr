#!/usr/bin/env python3
"""Select the ROI context factor on VALIDATION data only.

``ClassifierRoiConfig.context_factor`` controls how much anatomy around the
tumour the classifier sees. It is not a free knob: among these three classes
the discriminative signal is substantially LOCATION (pituitary tumours are
sellar, meningiomas extra-axial, gliomas intra-axial), so a crop tight to the
lesion throws information away, while a crop that is too wide reintroduces the
skull — the very thing the ROI crop exists to exclude, and the largest
train/serve domain difference in this feature.

So the value is measured rather than asserted. Each candidate is trained with
identical settings and scored on validation macro F1. ``--skip-test`` is
passed to every run, so no held-out test number is computed, printed, or
available to influence the choice.

    python training/classification/sweep_context.py \
        --prepared-dir data/classification/prepared \
        --out-dir data/classification/runs/sweep \
        --epochs 12 --factors 1.4 2.0 2.8
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = Path(__file__).resolve().parent / "train.py"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--factors", type=float, nargs="+", default=[1.4, 2.0, 2.8])
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []

    for factor in args.factors:
        run_dir = args.out_dir / f"context_{factor:g}".replace(".", "p")
        print(f"\n{'=' * 70}\ncontext_factor = {factor}\n{'=' * 70}", flush=True)
        command = [
            sys.executable, str(TRAIN_SCRIPT),
            "--prepared-dir", str(args.prepared_dir),
            "--out-dir", str(run_dir),
            "--epochs", str(args.epochs),
            "--context-factor", str(factor),
            "--seed", str(args.seed),
            "--skip-test",
        ]
        completed = subprocess.run(command, cwd=REPO_ROOT)
        if completed.returncode != 0:
            print(f"  run for factor {factor} failed (exit {completed.returncode})")
            continue

        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        results.append(
            {
                "context_factor": factor,
                "val_macro_f1": metrics["val_metrics"]["macro_f1"],
                "val_balanced_accuracy": metrics["val_metrics"]["balanced_accuracy"],
                "val_accuracy": metrics["val_metrics"]["accuracy"],
                "val_patient_macro_f1": metrics["val_metrics_by_patient"]["macro_f1"],
                "epoch": metrics["epoch"],
                "run_dir": str(run_dir),
            }
        )

    if not results:
        raise SystemExit("every sweep run failed")

    results.sort(key=lambda r: r["val_macro_f1"], reverse=True)
    print(f"\n{'=' * 70}\nSWEEP RESULT — selection metric: validation macro F1\n{'=' * 70}")
    print(f"{'context':>9}{'val macroF1':>14}{'val balacc':>13}{'val acc':>10}{'patient F1':>13}{'epoch':>7}")
    for entry in results:
        print(
            f"{entry['context_factor']:>9.2f}{entry['val_macro_f1']:>14.4f}"
            f"{entry['val_balanced_accuracy']:>13.4f}{entry['val_accuracy']:>10.4f}"
            f"{entry['val_patient_macro_f1']:>13.4f}{entry['epoch']:>7}"
        )
    best = results[0]
    print(f"\nSelected context_factor = {best['context_factor']} "
          f"(validation macro F1 {best['val_macro_f1']:.4f})")
    print("No held-out test metric was computed for any run in this sweep.")

    (args.out_dir / "sweep.json").write_text(
        json.dumps(
            {
                "selection_metric": "validation macro F1",
                "epochs_per_run": args.epochs,
                "seed": args.seed,
                "test_split_touched": False,
                "results": results,
                "selected_context_factor": best["context_factor"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
