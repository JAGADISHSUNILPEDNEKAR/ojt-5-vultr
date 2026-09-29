#!/usr/bin/env python3
"""Run the production classifier on a real case directory, outside the API.

    python backend/scripts/classify_case.py \
        --checkpoint models/classifier.pth \
        --case-dir  /path/to/case/input \
        --segmentation /path/to/segmentation.nii.gz

This exists for end-to-end verification: it uses exactly the service the API
uses (``TumourTypeClassificationService``), on exactly the files a case
directory holds, so a prediction it prints is a prediction the application
would produce for the same upload. It creates no job, writes nothing to the
database, and never fabricates a result — if the case cannot be classified it
says why and exits non-zero.

``--case-dir`` must contain ``t1ce.nii`` or ``t1ce.nii.gz``; the classifier
reads that modality only. ``--segmentation`` is the tumour mask the ROI is
cropped from, normally the 3D U-Net's output for this same case.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.inference.classification.service import (  # noqa: E402
    ClassificationError,
    TumourTypeClassificationService,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--segmentation", type=Path, required=True)
    parser.add_argument("--case-id", default="cli-case")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--json", action="store_true", help="Print the raw result payload.")
    parser.add_argument("--allow-synthetic-fixture", action="store_true",
                        help="Load a randomly-initialised fixture. Output is meaningless.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s %(message)s",
    )

    service = TumourTypeClassificationService(
        args.checkpoint,
        device_preference=args.device,
        allow_synthetic_fixture=args.allow_synthetic_fixture,
    )
    service.load()

    print(f"classifier      {service.model_version}")
    print(f"  checkpoint    {service.checkpoint_id}")
    print(f"  device        {service.device}")
    print(f"  architecture  ResNet-18, 2-channel ROI input")
    print(f"case            {args.case_dir}")
    print(f"segmentation    {args.segmentation}")

    try:
        result = service.classify(
            case_dir=args.case_dir,
            segmentation_path=args.segmentation,
            case_id=args.case_id,
        )
    except ClassificationError as exc:
        print(f"\nNOT CLASSIFIED: {exc}")
        return 2

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    prediction = result["prediction"]
    provenance = result["provenance"]
    print("\n── AI analysis ──────────────────────────────────────────────")
    print(f"  Model prediction     {prediction['label']}")
    print(f"  Model confidence     {prediction['confidence'] * 100:.1f}%")
    print("  All probabilities:")
    for entry in prediction["probabilities"]:
        bar = "#" * int(round(entry["probability"] * 40))
        print(f"    {entry['label']:<20}{entry['probability'] * 100:>6.1f}%  {bar}")
    print(f"\n  WHO grade            {result['who_grade']['status']}")
    print(f"  Benign / malignant   {result['benign_malignant']['status']}")
    print(f"\n  Modality read        {provenance['source_modality'].upper()}")
    print(f"  Slices aggregated    {provenance['slices_used']} {provenance['slice_indices']}")
    print(f"  ROI source           {provenance['roi_source']}")
    print(f"  Inference time       {provenance['inference_seconds']:.3f}s")
    print("\n  Per-slice probabilities:")
    for entry in result["per_slice"]:
        parts = "  ".join(f"{k}={v:.3f}" for k, v in entry["probabilities"].items())
        print(f"    slice {entry['slice_index']:>4} ({entry['tumour_pixels']:>6} px)  {parts}")
    print("\n  Warnings:")
    for warning in result["warnings"]:
        print(f"    - {warning}")
    print(
        "\n  AI-assisted analysis. A model prediction with a confidence, not a "
        "diagnosis,\n  and not clinically validated. Review by a qualified "
        "medical professional is required."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
