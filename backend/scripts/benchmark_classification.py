#!/usr/bin/env python3
"""Latency and memory benchmark for the tumour-type classifier.

    python backend/scripts/benchmark_classification.py \
        --case-dir  /path/to/case_with_t1ce \
        --segmentation /path/to/segmentation.nii.gz \
        --repeats 12 \
        --out-json docs/classification_v1_benchmark.json

Measures the CLASSIFIER only. The 3-D U-Net is not loaded and not run: the
question this answers is "what does adding tumour-type classification cost a
job that was already going to segment", and folding segmentation time in would
hide that.

The classifier is the cheap half by a wide margin — the interesting figure is
that it is a rounding error next to segmentation, and this prints both so the
claim is checkable rather than asserted.

Stages timed separately, because they scale differently:

    model load          once per process, at startup, not per case
    volume read         nibabel I/O + decompression, scales with file size
    slice selection     tumour-area ranking over the mask, scales with volume
    ROI preprocessing   crop + resample + normalise, K x 128x128, fixed cost
    forward pass        ResNet-18 on a batch of K, fixed cost
    end-to-end classify the public `classify()` call, which is all of the above

Memory: peak resident set (`resource.getrusage`) and Python allocator peak
(`tracemalloc`) for CPU; `torch.mps` / `torch.cuda` driver counters for the
accelerator. RSS is reported as a delta over the pre-run baseline because the
absolute number is dominated by the interpreter and torch itself.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import resource
import statistics
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from app.inference.classification.config import (  # noqa: E402
    CLASS_KEYS,
    CLASSIFICATION_CONFIG,
)
from app.inference.classification.preprocessing import build_roi_input  # noqa: E402
from app.inference.classification.service import (  # noqa: E402
    TumourTypeClassificationService,
    axial_slice_axis,
)

# macOS reports ru_maxrss in bytes; Linux reports kilobytes.
RSS_SCALE = 1.0 if platform.system() == "Darwin" else 1024.0


def rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * RSS_SCALE)


def device_memory(device: torch.device) -> dict[str, int | None]:
    """Accelerator memory, or explicit nulls on CPU. Never a guessed number."""
    if device.type == "cuda":
        return {
            "allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        }
    if device.type == "mps":
        return {
            "allocated_bytes": int(torch.mps.current_allocated_memory())
            if hasattr(torch.mps, "current_allocated_memory")
            else None,
            "peak_allocated_bytes": None,  # torch.mps exposes no peak counter
            "reserved_bytes": int(torch.mps.driver_allocated_memory())
            if hasattr(torch.mps, "driver_allocated_memory")
            else None,
        }
    return {"allocated_bytes": None, "peak_allocated_bytes": None, "reserved_bytes": None}


def summarise(samples: list[float]) -> dict:
    """mean / median / p95, with p95 suppressed when too few samples exist.

    Reporting a p95 from five samples would be reporting the maximum with a
    percentile's name on it, so it is reported as null instead.
    """
    ordered = sorted(samples)
    result = {
        "n": len(samples),
        "mean_ms": round(statistics.fmean(samples) * 1000, 3),
        "median_ms": round(statistics.median(samples) * 1000, 3),
        "min_ms": round(ordered[0] * 1000, 3),
        "max_ms": round(ordered[-1] * 1000, 3),
        "stdev_ms": round(statistics.stdev(samples) * 1000, 3) if len(samples) > 1 else None,
        "p95_ms": None,
        "p95_note": None,
    }
    if len(samples) >= 20:
        index = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
        result["p95_ms"] = round(ordered[index] * 1000, 3)
    else:
        result["p95_note"] = (
            f"not reported: {len(samples)} samples is too few for a 95th "
            f"percentile to mean anything (max is {result['max_ms']} ms)"
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    repo_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--segmentation", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=repo_root / "models" / "classifier.pth")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--case-id", default="benchmark")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    print(f"case          {args.case_dir}")
    print(f"segmentation  {args.segmentation}")
    print(f"checkpoint    {args.checkpoint}")

    gc.collect()
    baseline_rss = rss_bytes()

    # ── Model load ──────────────────────────────────────────────────────────
    load_started = time.perf_counter()
    service = TumourTypeClassificationService(args.checkpoint, device_preference=args.device)
    service.load()
    load_seconds = time.perf_counter() - load_started
    device = service.device
    assert device is not None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(f"device        {device}")
    print(f"model load    {load_seconds * 1000:.1f} ms")
    after_load_rss = rss_bytes()

    # ── Stage decomposition, measured once with the internals exposed ───────
    stage_samples: dict[str, list[float]] = {
        "volume_read": [],
        "slice_selection_and_roi": [],
        "forward_pass": [],
    }
    end_to_end: list[float] = []
    predictions: list[dict] = []

    total_runs = args.warmup + args.repeats
    tracemalloc.start()
    for run in range(total_runs):
        is_warmup = run < args.warmup

        started = time.perf_counter()
        modality_path = service._resolve_modality(args.case_dir, args.case_id)
        image_volume, image_affine = service._load_canonical(modality_path, "t1ce")
        seg_volume, _ = service._load_canonical(args.segmentation, "segmentation")
        read_seconds = time.perf_counter() - started

        started = time.perf_counter()
        axis = axial_slice_axis(image_affine)
        inputs, slice_indices, _ = service._build_slice_inputs(
            image_volume, seg_volume > 0, axis
        )
        roi_seconds = time.perf_counter() - started

        batch = torch.from_numpy(np.stack(inputs)).to(device)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad():
            logits = service._model(batch)
            probabilities = torch.softmax(logits.float(), dim=1).cpu().numpy()
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        forward_seconds = time.perf_counter() - started
        del batch

        # The public entry point, timed as a whole — this is what the job queue
        # actually calls, including its own I/O and memory release.
        started = time.perf_counter()
        result = service.classify(
            case_dir=args.case_dir,
            segmentation_path=args.segmentation,
            case_id=args.case_id,
        )
        classify_seconds = time.perf_counter() - started

        if is_warmup:
            continue

        stage_samples["volume_read"].append(read_seconds)
        stage_samples["slice_selection_and_roi"].append(roi_seconds)
        stage_samples["forward_pass"].append(forward_seconds)
        end_to_end.append(classify_seconds)
        predictions.append(
            {
                "class_key": result["prediction"]["class_key"],
                "confidence": result["prediction"]["confidence"],
                "slices_used": result["provenance"]["slices_used"],
                "slice_indices": result["provenance"]["slice_indices"],
                "probabilities": {
                    entry["class_key"]: entry["probability"]
                    for entry in result["prediction"]["probabilities"]
                },
            }
        )
        mean_probability = probabilities.mean(axis=0)
        assert CLASS_KEYS[int(np.argmax(mean_probability))] == result["prediction"]["class_key"]

        print(
            f"  run {run - args.warmup + 1:>2}/{args.repeats}  "
            f"read {read_seconds * 1000:>7.1f}  roi {roi_seconds * 1000:>7.1f}  "
            f"fwd {forward_seconds * 1000:>7.1f}  classify {classify_seconds * 1000:>8.1f} ms",
            flush=True,
        )

    traced_current, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_rss = rss_bytes()

    # ── Determinism check ───────────────────────────────────────────────────
    labels = {p["class_key"] for p in predictions}
    confidences = [p["confidence"] for p in predictions]
    deterministic = len(labels) == 1 and (max(confidences) - min(confidences)) < 1e-6

    # ── Per-slice cost, isolated from I/O ───────────────────────────────────
    sample_input = np.stack(inputs)
    roi_only: list[float] = []
    reference_image = np.take(image_volume, slice_indices[0], axis=axis)
    reference_mask = np.take(seg_volume > 0, slice_indices[0], axis=axis)
    image_2d = np.ascontiguousarray(np.flipud(reference_image.T).astype(np.float32))
    mask_2d = np.ascontiguousarray(np.flipud(reference_mask.T).astype(np.uint8))
    for _ in range(max(args.repeats, 20)):
        started = time.perf_counter()
        build_roi_input(image_2d, mask_2d, CLASSIFICATION_CONFIG.roi)
        roi_only.append(time.perf_counter() - started)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "device": str(device),
            "torch_threads": torch.get_num_threads(),
        },
        "checkpoint": {
            "name": Path(args.checkpoint).name,
            "checkpoint_id": service.checkpoint_id,
            "model_version": service.model_version,
            "parameters": service._parameter_count,
        },
        "case": {
            # Names only. This artefact is committed, and an absolute path
            # from the machine that produced it would carry a home directory
            # and a scratch job id into the repository for no benefit.
            "case_name": Path(args.case_dir).name,
            "segmentation_name": Path(args.segmentation).name,
            "volume_shape": list(image_volume.shape),
            "tumour_voxels": int((seg_volume > 0).sum()),
            "axial_axis": int(axis),
            "slices_selected": len(inputs),
            "network_input_shape": list(sample_input.shape),
        },
        "model_load": {
            "seconds": round(load_seconds, 4),
            "milliseconds": round(load_seconds * 1000, 1),
            "note": "once per process at application startup, not per case",
        },
        "stages": {name: summarise(values) for name, values in stage_samples.items()},
        "roi_preprocessing_single_slice": summarise(roi_only),
        "end_to_end_classify": summarise(end_to_end),
        "memory": {
            "baseline_rss_bytes": baseline_rss,
            "after_model_load_rss_bytes": after_load_rss,
            "peak_rss_bytes": peak_rss,
            "model_load_rss_delta_bytes": after_load_rss - baseline_rss,
            "peak_rss_delta_over_baseline_bytes": peak_rss - baseline_rss,
            "tracemalloc_peak_bytes": int(traced_peak),
            "tracemalloc_current_bytes": int(traced_current),
            "device_memory": device_memory(device),
            "note": (
                "RSS is a high-water mark for the whole process, so it includes "
                "the interpreter and torch. The delta over baseline is the "
                "figure attributable to the classifier."
            ),
        },
        "determinism": {
            "repeats": len(predictions),
            "identical_label": len(labels) == 1,
            "predicted_labels": sorted(labels),
            "confidence_min": min(confidences),
            "confidence_max": max(confidences),
            "confidence_spread": max(confidences) - min(confidences),
            "deterministic": deterministic,
        },
        "prediction": predictions[0] if predictions else None,
    }

    print("\n── SUMMARY ──────────────────────────────────────────────────")
    print(f"  model load                 {payload['model_load']['milliseconds']:>9.1f} ms  (once per process)")
    for name, stats in payload["stages"].items():
        print(
            f"  {name:<26} {stats['median_ms']:>9.1f} ms  median   "
            f"(mean {stats['mean_ms']:.1f}, max {stats['max_ms']:.1f})"
        )
    roi_stats = payload["roi_preprocessing_single_slice"]
    print(f"  {'roi build, one slice':<26} {roi_stats['median_ms']:>9.3f} ms  median")
    e2e = payload["end_to_end_classify"]
    print(
        f"  {'end-to-end classify()':<26} {e2e['median_ms']:>9.1f} ms  median   "
        f"(mean {e2e['mean_ms']:.1f}, p95 {e2e['p95_ms']}, max {e2e['max_ms']:.1f})"
    )
    memory = payload["memory"]
    print(f"\n  RSS after model load       {memory['after_model_load_rss_bytes'] / 1e6:>9.1f} MB")
    print(f"  RSS delta for model load   {memory['model_load_rss_delta_bytes'] / 1e6:>9.1f} MB")
    print(f"  peak RSS delta             {memory['peak_rss_delta_over_baseline_bytes'] / 1e6:>9.1f} MB")
    print(f"  tracemalloc peak           {memory['tracemalloc_peak_bytes'] / 1e6:>9.1f} MB")
    print(f"  device memory              {memory['device_memory']}")
    print(f"\n  deterministic across {len(predictions)} runs: {deterministic}")
    if predictions:
        print(
            f"  prediction: {predictions[0]['class_key']} "
            f"@ {predictions[0]['confidence']:.4f} over "
            f"{predictions[0]['slices_used']} slices"
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        print(f"\nWrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
