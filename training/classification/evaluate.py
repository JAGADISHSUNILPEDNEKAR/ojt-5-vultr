#!/usr/bin/env python3
"""Stage 4 — evaluate a trained checkpoint on a split.

    python training/classification/evaluate.py \
        --checkpoint models/classifier.pth \
        --prepared-dir data/classification/prepared \
        --split test

Separate from ``train.py`` so a checkpoint's held-out numbers can be
reproduced later, by someone who did not run the training, without touching
the optimiser or the RNG. It rebuilds the network through the PRODUCTION
loader (``load_classifier_checkpoint``), so a checkpoint that this script
scores is a checkpoint the API can actually serve.

Reports slice-level and patient-level metrics. Patient level is the honest
headline: the application classifies a CASE, aggregating several slices,
which is exactly what the patient-level aggregation reproduces.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.inference.classification.checkpoint import (  # noqa: E402
    load_classifier_checkpoint,
)
from app.inference.classification.config import (  # noqa: E402
    CLASS_KEYS,
    CLASSIFICATION_CONFIG,
)
from app.inference.classification.model import build_classifier  # noqa: E402
from dataset import FigshareRoiDataset  # noqa: E402
from metrics import aggregate_by_patient, classification_report, format_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--allow-synthetic-fixture", action="store_true",
                        help="Score a randomly-initialised fixture. Its numbers are meaningless.")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    info = load_classifier_checkpoint(
        args.checkpoint,
        model,
        CLASSIFICATION_CONFIG,
        device=device,
        allow_synthetic_fixture=args.allow_synthetic_fixture,
    )
    model.to(device).eval()

    print(f"checkpoint        {args.checkpoint}")
    print(f"  id              {info.sha256_12}")
    print(f"  model_version   {info.model_version}")
    print(f"  fingerprint OK  {info.fingerprint_verified}")
    print(f"  dataset         {info.dataset_version}")
    if info.synthetic_fixture:
        print("  WARNING: this is a randomly-initialised fixture. Metrics are meaningless.")

    dataset = FigshareRoiDataset(
        args.prepared_dir, args.split, CLASSIFICATION_CONFIG.roi, augment=False
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    probabilities: list[np.ndarray] = []
    truths: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, targets in loader:
            logits = model(inputs.to(device))
            probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            truths.append(targets.numpy())

    y_prob = np.concatenate(probabilities)
    y_true = np.concatenate(truths)
    y_pred = y_prob.argmax(axis=1)

    slice_report = classification_report(y_true, y_pred, y_prob, CLASS_KEYS, split=args.split)
    p_true, p_pred, p_prob, _ = aggregate_by_patient(y_true, y_prob, dataset.patient_ids)
    patient_report = classification_report(
        p_true, p_pred, p_prob, CLASS_KEYS, split=f"{args.split}-by-patient"
    )

    print(f"\n{args.split.upper()} (slice level)")
    print(format_report(slice_report))
    print(f"\n{args.split.upper()} (patient level) — matches how the application aggregates")
    print(format_report(patient_report))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "checkpoint_id": info.sha256_12,
                    "model_version": info.model_version,
                    "fingerprint_verified": info.fingerprint_verified,
                    "synthetic_fixture": info.synthetic_fixture,
                    "slice_level": slice_report,
                    "patient_level": patient_report,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
