#!/usr/bin/env python3
"""Write a randomly-initialised classifier checkpoint for the test suite.

    python backend/scripts/make_synthetic_classifier_checkpoint.py out.pth

The payload is a real ``tumour-type-classifier-v1`` file in every structural
respect — correct format tag, class ordering, fingerprint and config — so it
exercises the production loader faithfully. It additionally carries
``synthetic_fixture: True``, which ``load_classifier_checkpoint`` REFUSES
unless the caller passes ``allow_synthetic_fixture=True``.

That refusal is the point. A synthetic segmentation is a visibly geometric
blob a viewer can recognise as fake; a synthetic "Glioma - 94%" is
indistinguishable from a real prediction on screen. So this file can never be
served by the application, only loaded deliberately by a test.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.inference.classification.config import (  # noqa: E402
    CLASS_KEYS,
    CLASSIFICATION_CONFIG,
    DATASET_DOI,
    DATASET_LICENSE,
    DATASET_VERSION,
    LABEL_MAPPING_VERSION,
    PREPROCESSING_VERSION,
    classifier_compat_fingerprint,
)
from app.inference.classification.model import build_classifier  # noqa: E402


def build_payload(*, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    model = build_classifier(CLASSIFICATION_CONFIG.model)
    config = CLASSIFICATION_CONFIG
    return {
        "format": "tumour-type-classifier-v1",
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "compat_fingerprint": classifier_compat_fingerprint(config),
        "class_keys": list(CLASS_KEYS),
        "config": {
            "model": dict(vars(config.model)),
            "roi": dict(vars(config.roi)),
            "inference": dict(vars(config.inference)),
        },
        "model_version": f"synthetic-fixture-seed{seed}",
        "dataset_version": DATASET_VERSION,
        "dataset_doi": DATASET_DOI,
        "dataset_license": DATASET_LICENSE,
        "preprocessing_version": PREPROCESSING_VERSION,
        "label_mapping_version": LABEL_MAPPING_VERSION,
        "epoch": 0,
        "best_val_macro_f1": None,
        "val_metrics": None,
        "test_metrics": None,
        "training_config": {"note": "randomly initialised; never trained"},
        "synthetic_fixture": True,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(build_payload(seed=args.seed), args.output)
    print(f"wrote synthetic classifier fixture to {args.output}")
    print("It is REFUSED by the production loader; only tests may load it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
