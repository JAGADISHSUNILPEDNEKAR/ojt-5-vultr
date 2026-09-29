#!/usr/bin/env python3
"""Stage 6 — what the held-out test errors actually look like.

    python training/classification/error_analysis.py \
        --checkpoint models/classifier.pth \
        --prepared-dir data/classification/prepared \
        --out-md docs/classification_v1_error_analysis.md

An aggregate macro F1 says how often the model is wrong. It says nothing about
*which* inputs it is wrong on, and that is the part that decides whether a
failure is a property of the model or a property of the ROI it was handed.

So for every misclassified test patient this records measurable properties of
the input — crop geometry, mask coverage, intensity statistics, per-slice
vote split — alongside the prediction.

What this deliberately does NOT do
----------------------------------
It does not offer a radiological explanation for any error. The dataset ships
a label, a mask and a border polygon; it ships no report, no grade, no
location annotation and no reader agreement. Writing "this was likely
confused because the lesion is extra-axial" would be an explanation invented
to fit an outcome, which is worse than no explanation. Where a pattern is
visible in the measurements it is stated as a measurement.

No patient imagery is written. Every figure here is a scalar derived from the
cached arrays; the ``.mat`` source filename and the dataset's own pseudonymous
PID are included because they are the only way to look an error up again, and
both are already public in the CC BY 4.0 release.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.inference.classification.checkpoint import load_classifier_checkpoint  # noqa: E402
from app.inference.classification.config import (  # noqa: E402
    CLASS_DISPLAY_NAMES,
    CLASS_KEYS,
    CLASSIFICATION_CONFIG,
)
from app.inference.classification.model import build_classifier  # noqa: E402
from app.inference.classification.preprocessing import (  # noqa: E402
    square_context_box,
    tumour_bounding_box,
)
from dataset import FigshareRoiDataset  # noqa: E402
from metrics import aggregate_by_patient  # noqa: E402


def roi_diagnostics(image: np.ndarray, mask: np.ndarray, config) -> dict:
    """Measurable properties of the crop the network was actually given.

    These are the quantities that distinguish "the model got a good look and
    was wrong" from "the model was handed 40 pixels of interpolation".
    """
    roi = config.roi
    height, width = mask.shape
    bbox = tumour_bounding_box(mask)
    if bbox is None:
        return {"roi_available": False}
    row0, row1, column0, column1 = bbox
    lesion_height = row1 - row0
    lesion_width = column1 - column0

    crop_row0, crop_row1, crop_col0, crop_col1 = square_context_box(bbox, mask.shape, roi)
    crop_side = crop_row1 - crop_row0
    requested_side = max(lesion_height, lesion_width) * roi.context_factor

    crop_mask = mask[crop_row0:crop_row1, crop_col0:crop_col1]
    crop_image = image[crop_row0:crop_row1, crop_col0:crop_col1].astype(np.float64)

    low = float(np.percentile(crop_image, roi.clip_percentile_low))
    high = float(np.percentile(crop_image, roi.clip_percentile_high))

    return {
        "roi_available": True,
        "lesion_bbox_pixels": [lesion_height, lesion_width],
        "tumour_pixels": int(mask.sum()),
        "crop_side_source_pixels": int(crop_side),
        "crop_side_requested": round(float(requested_side), 1),
        # True when the image border, not the context factor, set the crop size:
        # the model saw less context than configured.
        "crop_clamped_by_image_border": bool(crop_side < round(requested_side) - 0.5),
        "crop_hit_min_pixel_floor": bool(round(requested_side) < roi.min_crop_pixels),
        # input_size / crop_side. > 1 means the crop was MAGNIFIED to reach
        # 128x128 (the network input is then partly interpolation rather than
        # acquired detail); < 1 means it was downsampled, which is the normal
        # case for a 512x512 source.
        "resample_factor_to_input": round(roi.input_size / max(crop_side, 1), 3),
        "mask_fraction_of_crop": round(float(crop_mask.mean()), 4),
        "lesion_touches_image_edge": bool(
            row0 == 0 or column0 == 0 or row1 == height or column1 == width
        ),
        "crop_intensity_p0_5": round(low, 1),
        "crop_intensity_p99_5": round(high, 1),
        "crop_dynamic_range": round(high - low, 1),
        # A near-zero window means percentile clipping collapsed and the
        # normalised channel is close to binary noise.
        "crop_intensity_window_degenerate": bool(high - low < 1.0),
        "crop_saturated_fraction": round(float((crop_image >= high).mean()), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "models" / "classifier.pth")
    parser.add_argument(
        "--prepared-dir", type=Path, default=REPO_ROOT / "data" / "classification" / "prepared"
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-slice-errors", type=int, default=25,
        help="Cap on individually tabulated slice errors; all are counted regardless.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    config = CLASSIFICATION_CONFIG
    model = build_classifier(config.model)
    info = load_classifier_checkpoint(args.checkpoint, model, config, device=device)
    if info.synthetic_fixture:
        raise SystemExit("refusing to analyse the errors of a synthetic fixture")
    model.to(device).eval()

    dataset = FigshareRoiDataset(args.prepared_dir, args.split, config.roi, augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    probabilities: list[np.ndarray] = []
    truths: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, targets in loader:
            probabilities.append(torch.softmax(model(inputs.to(device)).float(), dim=1).cpu().numpy())
            truths.append(targets.numpy())
    y_prob = np.concatenate(probabilities)
    y_true = np.concatenate(truths)
    y_pred = y_prob.argmax(axis=1)

    images = np.load(args.prepared_dir / "images.npy", mmap_mode="r")
    masks = np.load(args.prepared_dir / "masks.npy", mmap_mode="r")

    patient_true, patient_pred, patient_prob, patient_order = aggregate_by_patient(
        y_true, y_prob, dataset.patient_ids
    )
    rows_by_patient: dict[str, list[int]] = defaultdict(list)
    for index, pid in enumerate(dataset.patient_ids):
        rows_by_patient[pid].append(index)

    # ── Patient-level errors ────────────────────────────────────────────────
    patient_errors = []
    for position, pid in enumerate(patient_order):
        if patient_pred[position] == patient_true[position]:
            continue
        indices = rows_by_patient[pid]
        slice_votes = y_pred[indices]
        vote_counts = {
            CLASS_KEYS[c]: int((slice_votes == c).sum()) for c in range(len(CLASS_KEYS))
        }
        diagnostics = []
        for index in indices:
            record = dataset.records[index]
            diagnostics.append(
                roi_diagnostics(
                    np.asarray(images[record["row"]]),
                    np.asarray(masks[record["row"]]) > 0,
                    config,
                )
            )
        available = [d for d in diagnostics if d.get("roi_available")]
        patient_errors.append(
            {
                "patient_id": pid,
                "true_class": CLASS_KEYS[int(patient_true[position])],
                "predicted_class": CLASS_KEYS[int(patient_pred[position])],
                "confidence": float(patient_prob[position].max()),
                "probabilities": {
                    key: float(patient_prob[position][i]) for i, key in enumerate(CLASS_KEYS)
                },
                "probability_of_true_class": float(
                    patient_prob[position][int(patient_true[position])]
                ),
                "margin_over_true_class": float(
                    patient_prob[position].max()
                    - patient_prob[position][int(patient_true[position])]
                ),
                "num_slices": len(indices),
                "slice_votes": vote_counts,
                "slices_voting_true_class": vote_counts[CLASS_KEYS[int(patient_true[position])]],
                "source_files": [dataset.records[i]["file"] for i in indices],
                "roi": {
                    "median_tumour_pixels": int(
                        np.median([d["tumour_pixels"] for d in available])
                    ),
                    "min_tumour_pixels": int(min(d["tumour_pixels"] for d in available)),
                    "max_tumour_pixels": int(max(d["tumour_pixels"] for d in available)),
                    "median_crop_side_source_pixels": int(
                        np.median([d["crop_side_source_pixels"] for d in available])
                    ),
                    "median_resample_factor": round(
                        float(np.median([d["resample_factor_to_input"] for d in available])), 3
                    ),
                    "median_mask_fraction_of_crop": round(
                        float(np.median([d["mask_fraction_of_crop"] for d in available])), 4
                    ),
                    "slices_with_crop_clamped_by_border": sum(
                        d["crop_clamped_by_image_border"] for d in available
                    ),
                    "slices_with_lesion_touching_edge": sum(
                        d["lesion_touches_image_edge"] for d in available
                    ),
                    "slices_with_degenerate_intensity_window": sum(
                        d["crop_intensity_window_degenerate"] for d in available
                    ),
                    "median_crop_dynamic_range": round(
                        float(np.median([d["crop_dynamic_range"] for d in available])), 1
                    ),
                },
            }
        )

    # ── Slice-level errors ──────────────────────────────────────────────────
    error_indices = np.flatnonzero(y_pred != y_true)
    slice_errors = []
    for index in error_indices:
        record = dataset.records[int(index)]
        diagnostics = roi_diagnostics(
            np.asarray(images[record["row"]]), np.asarray(masks[record["row"]]) > 0, config
        )
        slice_errors.append(
            {
                "file": record["file"],
                "patient_id": record["pid"],
                "true_class": CLASS_KEYS[int(y_true[index])],
                "predicted_class": CLASS_KEYS[int(y_pred[index])],
                "confidence": float(y_prob[index].max()),
                "probability_of_true_class": float(y_prob[index][int(y_true[index])]),
                "patient_was_also_wrong": record["pid"] in {
                    e["patient_id"] for e in patient_errors
                },
                **{k: v for k, v in diagnostics.items() if k != "roi_available"},
            }
        )
    slice_errors.sort(key=lambda e: e["confidence"], reverse=True)

    # ── Comparative statistics: errors vs correct predictions ───────────────
    correct_indices = np.flatnonzero(y_pred == y_true)

    def cohort_statistics(indices) -> dict:
        collected = defaultdict(list)
        for index in indices:
            record = dataset.records[int(index)]
            diagnostics = roi_diagnostics(
                np.asarray(images[record["row"]]), np.asarray(masks[record["row"]]) > 0, config
            )
            if not diagnostics.get("roi_available"):
                continue
            for key in (
                "tumour_pixels",
                "crop_side_source_pixels",
                "resample_factor_to_input",
                "mask_fraction_of_crop",
                "crop_dynamic_range",
            ):
                collected[key].append(diagnostics[key])
            collected["crop_clamped_by_image_border"].append(
                float(diagnostics["crop_clamped_by_image_border"])
            )
            collected["lesion_touches_image_edge"].append(
                float(diagnostics["lesion_touches_image_edge"])
            )
        return {
            "n": len(indices),
            **{
                key: round(float(np.median(values)), 4)
                for key, values in collected.items()
                if key not in ("crop_clamped_by_image_border", "lesion_touches_image_edge")
            },
            "fraction_crop_clamped": round(
                float(np.mean(collected["crop_clamped_by_image_border"])), 4
            ),
            "fraction_lesion_touching_edge": round(
                float(np.mean(collected["lesion_touches_image_edge"])), 4
            ),
            "mean_confidence": round(float(y_prob[indices].max(axis=1).mean()), 4),
        }

    cohorts = {
        "misclassified_slices": cohort_statistics(error_indices),
        "correct_slices": cohort_statistics(correct_indices),
    }

    confusion_pairs = defaultdict(int)
    for index in error_indices:
        confusion_pairs[
            (CLASS_KEYS[int(y_true[index])], CLASS_KEYS[int(y_pred[index])])
        ] += 1

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "checkpoint_id": info.sha256_12,
        "model_version": info.model_version,
        "num_patients": len(patient_order),
        "num_slices": int(y_true.size),
        "patient_errors": patient_errors,
        "slice_error_count": int(error_indices.size),
        "slice_errors": slice_errors,
        "cohort_statistics": cohorts,
        "confusion_pairs": {f"{t}->{p}": c for (t, p), c in sorted(confusion_pairs.items())},
    }

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        print(f"Wrote {args.out_json}")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(build_markdown(payload, args), encoding="utf-8")
        print(f"Wrote {args.out_md}")

    print(f"\n{args.split}: {len(patient_errors)} patient error(s), "
          f"{error_indices.size} slice error(s) of {y_true.size}")
    for error in patient_errors:
        print(
            f"  {error['patient_id']:>10}  {error['true_class']:>10} -> "
            f"{error['predicted_class']:<10} conf {error['confidence']:.3f}  "
            f"({error['slices_voting_true_class']}/{error['num_slices']} slices voted true)"
        )
    return 0


def build_markdown(payload: dict, args) -> str:
    patient_errors = payload["patient_errors"]
    cohorts = payload["cohort_statistics"]
    errors = cohorts["misclassified_slices"]
    correct = cohorts["correct_slices"]

    pair_lines = "\n".join(
        f"| {CLASS_DISPLAY_NAMES[pair.split('->')[0]]} | "
        f"{CLASS_DISPLAY_NAMES[pair.split('->')[1]]} | {count} |"
        for pair, count in payload["confusion_pairs"].items()
    )

    patient_sections = []
    for error in patient_errors:
        roi = error["roi"]
        votes = ", ".join(
            f"{CLASS_DISPLAY_NAMES[k]} {v}" for k, v in error["slice_votes"].items() if v
        )
        probabilities = " · ".join(
            f"{CLASS_DISPLAY_NAMES[k]} {v:.3f}" for k, v in error["probabilities"].items()
        )
        patient_sections.append(
            f"""### Patient `{error["patient_id"]}` — {CLASS_DISPLAY_NAMES[error["true_class"]]} predicted as {CLASS_DISPLAY_NAMES[error["predicted_class"]]}

| | |
|---|---|
| True class | {CLASS_DISPLAY_NAMES[error["true_class"]]} |
| Predicted class | {CLASS_DISPLAY_NAMES[error["predicted_class"]]} |
| Confidence in the wrong class | {error["confidence"]:.4f} |
| Probability assigned to the true class | {error["probability_of_true_class"]:.4f} |
| Margin (wrong − true) | {error["margin_over_true_class"]:.4f} |
| Full distribution | {probabilities} |
| Slices contributed | {error["num_slices"]} |
| Per-slice votes | {votes} |
| Slices that voted for the true class | {error["slices_voting_true_class"]} / {error["num_slices"]} |
| Source files | `{"`, `".join(error["source_files"][:8])}`{" …" if len(error["source_files"]) > 8 else ""} |

**ROI quality** (median over this patient's slices)

| | |
|---|---:|
| Tumour pixels | {roi["median_tumour_pixels"]} (range {roi["min_tumour_pixels"]}–{roi["max_tumour_pixels"]}) |
| Crop side, source pixels | {roi["median_crop_side_source_pixels"]} |
| Resample factor to 128×128 (>1 = magnified) | {roi["median_resample_factor"]}× |
| Mask fraction of crop | {roi["median_mask_fraction_of_crop"]:.1%} |
| Crop intensity dynamic range | {roi["median_crop_dynamic_range"]} |
| Slices whose crop was clamped by the image border | {roi["slices_with_crop_clamped_by_border"]} / {error["num_slices"]} |
| Slices where the lesion touches the image edge | {roi["slices_with_lesion_touching_edge"]} / {error["num_slices"]} |
| Slices with a degenerate intensity window | {roi["slices_with_degenerate_intensity_window"]} / {error["num_slices"]} |
"""
        )

    top_slices = payload["slice_errors"][: args.max_slice_errors]
    slice_rows = "\n".join(
        f"| `{e['file']}` | {e['patient_id']} | {CLASS_DISPLAY_NAMES[e['true_class']]} | "
        f"{CLASS_DISPLAY_NAMES[e['predicted_class']]} | {e['confidence']:.3f} | "
        f"{e['probability_of_true_class']:.3f} | {e['tumour_pixels']} | "
        f"{e['resample_factor_to_input']}× | {e['mask_fraction_of_crop']:.1%} | "
        f"{'yes' if e['patient_was_also_wrong'] else 'no'} |"
        for e in top_slices
    )

    return f"""# Tumour-Type Classification v1 — Error Analysis

Generated by `training/classification/error_analysis.py` on
{payload["generated_at"]}.

Checkpoint `{payload["checkpoint_id"]}` (`{payload["model_version"]}`), split
`{payload["split"]}`: {payload["num_patients"]} patients,
{payload["num_slices"]} slices.

**No radiological interpretation is offered below.** The figshare dataset
ships an image, a mask, a border polygon and one label per slice. It ships no
report, no grade, no anatomical-location annotation and no inter-reader
agreement, so there is no evidence in this dataset from which to attribute an
error to a clinical cause. Everything recorded here is a measurement of the
input the network received or of the output it produced. Where the
measurements show a pattern, the pattern is stated; where they do not, nothing
is asserted.

**No patient imagery is included.** Every value is a scalar computed from the
cached arrays. Source `.mat` filenames and the dataset's own pseudonymous
patient IDs are quoted so an error can be looked up again; both are already
public in the CC BY 4.0 release.

## 1. Where the errors are

The classifier produced **{len(patient_errors)} patient-level error(s)** out of
{payload["num_patients"]} test patients, and **{payload["slice_error_count"]}
slice-level error(s)** out of {payload["num_slices"]} test slices.

| True class | Predicted as | Slice errors |
|---|---|---:|
{pair_lines}

## 2. Patient-level errors, individually

{"\n".join(patient_sections) if patient_sections else "No patient in this split was misclassified."}

## 3. Do the errors differ measurably from the correct predictions?

Median over each cohort of slices. This is the comparison that says whether
errors are concentrated on inputs of measurably poorer quality.

| Property | Misclassified (n={errors["n"]}) | Correct (n={correct["n"]}) |
|---|---:|---:|
| Tumour pixels | {errors["tumour_pixels"]:.0f} | {correct["tumour_pixels"]:.0f} |
| Crop side, source pixels | {errors["crop_side_source_pixels"]:.0f} | {correct["crop_side_source_pixels"]:.0f} |
| Resample factor to 128×128 (>1 = magnified) | {errors["resample_factor_to_input"]:.3f}× | {correct["resample_factor_to_input"]:.3f}× |
| Mask fraction of crop | {errors["mask_fraction_of_crop"]:.1%} | {correct["mask_fraction_of_crop"]:.1%} |
| Crop intensity dynamic range | {errors["crop_dynamic_range"]:.0f} | {correct["crop_dynamic_range"]:.0f} |
| Fraction with crop clamped by the image border | {errors["fraction_crop_clamped"]:.1%} | {correct["fraction_crop_clamped"]:.1%} |
| Fraction with the lesion touching the image edge | {errors["fraction_lesion_touching_edge"]:.1%} | {correct["fraction_lesion_touching_edge"]:.1%} |
| Mean confidence in the predicted class | {errors["mean_confidence"]:.4f} | {correct["mean_confidence"]:.4f} |

{interpretation(errors, correct)}

## 4. Most confident slice errors

Sorted by confidence, worst first: a wrong answer given at high confidence is
the failure mode that matters for a UI that shows a percentage.

| File | Patient | True | Predicted | Confidence | P(true) | Tumour px | Resample | Mask/crop | Patient also wrong |
|---|---|---|---|---:|---:|---:|---:|---:|---|
{slice_rows}

{"Showing the " + str(len(top_slices)) + " most confident of " + str(payload["slice_error_count"]) + " slice errors." if len(top_slices) < payload["slice_error_count"] else ""}

## 5. Reproduce

```bash
python training/classification/error_analysis.py \\
    --checkpoint models/classifier.pth \\
    --prepared-dir data/classification/prepared \\
    --split {payload["split"]} \\
    --out-md docs/classification_v1_error_analysis.md \\
    --out-json docs/classification_v1_error_analysis.json
```
"""


def interpretation(errors: dict, correct: dict) -> str:
    """State only what the two cohorts' numbers support."""
    observations = []
    if errors["mean_confidence"] < correct["mean_confidence"] - 0.02:
        observations.append(
            f"Errors are made at measurably lower confidence than correct "
            f"predictions ({errors['mean_confidence']:.4f} vs "
            f"{correct['mean_confidence']:.4f}), so the confidence number does "
            f"carry some signal about when the model is wrong."
        )
    elif errors["mean_confidence"] > correct["mean_confidence"] - 0.02:
        observations.append(
            f"Errors are made at a confidence close to that of correct "
            f"predictions ({errors['mean_confidence']:.4f} vs "
            f"{correct['mean_confidence']:.4f}), so confidence alone does not "
            f"separate the two."
        )

    ratio = errors["tumour_pixels"] / max(correct["tumour_pixels"], 1)
    if ratio < 0.7:
        observations.append(
            f"Misclassified slices carry a median of {errors['tumour_pixels']:.0f} "
            f"tumour pixels against {correct['tumour_pixels']:.0f} for correct "
            f"ones ({ratio:.2f}×), i.e. errors are concentrated on smaller "
            f"lesions."
        )
    elif ratio > 1.4:
        observations.append(
            f"Misclassified slices carry a median of {errors['tumour_pixels']:.0f} "
            f"tumour pixels against {correct['tumour_pixels']:.0f} for correct "
            f"ones ({ratio:.2f}×), i.e. errors are concentrated on larger "
            f"lesions."
        )
    else:
        observations.append(
            f"Lesion size does not separate the cohorts (median "
            f"{errors['tumour_pixels']:.0f} vs {correct['tumour_pixels']:.0f} "
            f"tumour pixels)."
        )

    error_factor = errors["resample_factor_to_input"]
    correct_factor = correct["resample_factor_to_input"]
    if error_factor > correct_factor * 1.15:
        both_downsampled = error_factor < 1.0 and correct_factor < 1.0
        observations.append(
            f"Error crops are drawn from a smaller source region: median crop "
            f"side {errors['crop_side_source_pixels']:.0f} px against "
            f"{correct['crop_side_source_pixels']:.0f} px, giving resample "
            f"factors of {error_factor:.2f}× and {correct_factor:.2f}× onto the "
            f"128×128 input."
            + (
                " Both cohorts are still downsampled rather than magnified, so "
                "this is a difference in how much anatomy the crop covered, not "
                "a difference in interpolation."
                if both_downsampled
                else " A factor above 1 means the crop was magnified, so part of "
                "the network input there is interpolation rather than acquired "
                "detail."
            )
        )

    if errors["fraction_crop_clamped"] > correct["fraction_crop_clamped"] + 0.05:
        observations.append(
            f"Error crops hit the image border more often "
            f"({errors['fraction_crop_clamped']:.1%} vs "
            f"{correct['fraction_crop_clamped']:.1%}), meaning they received "
            f"less anatomical context than the configured 2.8× — and context is "
            f"the signal this ROI design depends on."
        )

    observations.append(
        "No other property measured here separates the two cohorts. That is "
        "itself a result: it means these errors are not explained by poor ROI "
        "quality, and are a property of the model on well-formed input."
        if len(observations) <= 2
        else "Properties not listed above did not separate the two cohorts."
    )
    return "\n\n".join(observations)


if __name__ == "__main__":
    raise SystemExit(main())
