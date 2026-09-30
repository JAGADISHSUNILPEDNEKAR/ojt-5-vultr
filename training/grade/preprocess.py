"""Build the deterministic ROI cache for the WHO-grade task.

Implements ``docs/grade_training_plan.md`` §3.2 against a resolved local
UCSF-PDGM tree. The cache is what every later grade experiment reads; the raw
142 GB package is never read again after this step, and never enters the
repository.

Why this does not import the released classifier's preprocessing
----------------------------------------------------------------
``backend/app/inference/classification/preprocessing.py`` already implements
this ROI geometry, and the plan says to reuse the *approach* — but §4 of the
plan ("If B is selected") also requires "a separate config module, a separate
checkpoint, a separate fingerprint, and **no import from
`app/inference/classification/`**". Importing production inference code into a
research pipeline would couple the deployed tumour-type model's geometry to an
unrelated experiment, so the geometry is restated here instead. The algorithm
is deliberately the same; the code is deliberately separate, and production is
left untouched.

Pipeline (identical at train and inference time for this task)
--------------------------------------------------------------
``` text
NIfTI (T1c, FLAIR, T2, T1, tumour segmentation)
  -> reorient to canonical RAS                         (nibabel, in memory)
  -> whole-tumour mask = segmentation > 0
  -> in-plane tumour bounding box  (see --box-mode)
  -> square it, scale by --context-factor, clamp to the slice
  -> crop every modality with that one box
  -> resample: bilinear for images, nearest for the mask
  -> per-crop percentile clip (0.5 / 99.5) -> min-max to [0, 1], per modality
  -> stack [T1c, FLAIR, T2, mask, T1] and write float16
```

Channel order is not arbitrary. ``docs/grade_task_definition.md`` and the phase
brief both fix the model's input as ``[T1c, FLAIR, T2, tumour mask]``; those are
channels 0-3, so ``array[:4]`` *is* the specified input. T1 is appended as
channel 4 because the plan's preprocessing line retains it for analysis. Adding
it changes nothing about the model specification, and the cache manifest records
``model_input_channels`` explicitly so a later reader cannot mistake the two.

``--context-factor`` defaults to 2.8 only because that is the released
classifier's swept value. It is **not** inherited as correct: the plan requires
it to be re-swept on validation data for grade, where the cue is enhancement and
necrosis inside the tumour rather than location. Re-running with a different
factor produces a different cache, and the factor is recorded in the manifest.

Usage
-----
    python training/grade/preprocess.py \\
        --dataset-root "/Volumes/Extreme SSD/UCSF-PDGM/raw" \\
        --out-dir      "/Volumes/Extreme SSD/UCSF-PDGM/preprocessed" \\
        [--context-factor 2.8] [--input-size 128] [--max-slices 20]
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import pathlib
import platform
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.grade.resolve_data import (  # noqa: E402
    MODALITY_SUFFIX,
    PACKAGE_DIR,
    package_study_id,
    sha256_file,
    verify_manifest_unchanged,
)

#: Cache channel order. The first four are the model's specified input.
CHANNELS = ("t1c", "flair", "t2", "mask", "t1")
MODEL_INPUT_CHANNELS = ("t1c", "flair", "t2", "mask")

#: Manifest column that supplies each image channel.
CHANNEL_COLUMN = {
    "t1c": "t1c_path",
    "flair": "flair_path",
    "t2": "t2_path",
    "t1": "t1_path",
}

CLIP_LOW = 0.5
CLIP_HIGH = 99.5
MIN_CROP_PIXELS = 32
#: A slice needs at least this many tumour voxels to be worth caching.
MIN_TUMOUR_PIXELS = 32


class PreprocessError(ValueError):
    """A study that cannot be preprocessed as specified."""


def tumour_bounding_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Inclusive-exclusive ``(row0, row1, col0, col1)`` of a 2-D mask."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return None
    row_idx = np.flatnonzero(rows)
    col_idx = np.flatnonzero(cols)
    return int(row_idx[0]), int(row_idx[-1] + 1), int(col_idx[0]), int(col_idx[-1] + 1)


def square_context_box(
    bbox: tuple[int, int, int, int],
    shape: tuple[int, int],
    *,
    context_factor: float,
    min_crop_pixels: int = MIN_CROP_PIXELS,
) -> tuple[int, int, int, int]:
    """Square the box, scale it for context, and slide it inside the image."""
    row0, row1, col0, col1 = bbox
    height, width = shape
    centre_row = (row0 + row1) / 2.0
    centre_col = (col0 + col1) / 2.0

    side = max(row1 - row0, col1 - col0) * float(context_factor)
    side = max(side, float(min_crop_pixels))
    side = min(side, float(min(height, width)))
    half = side / 2.0

    box_side = int(round(side))
    start_row = int(round(centre_row - half))
    start_col = int(round(centre_col - half))
    start_row = max(0, min(start_row, height - box_side))
    start_col = max(0, min(start_col, width - box_side))
    return start_row, start_row + box_side, start_col, start_col + box_side


def _resample(patch: np.ndarray, size: int, *, order: int) -> np.ndarray:
    """Resample a 2-D patch to ``(size, size)``.

    ``order=1`` bilinear for intensities, ``order=0`` nearest for the mask so
    the label stays binary and no interpolated half-voxel is invented.
    """
    from scipy.ndimage import zoom

    if patch.shape == (size, size):
        return patch.astype(np.float32)
    factors = (size / patch.shape[0], size / patch.shape[1])
    return zoom(patch.astype(np.float32), factors, order=order, grid_mode=False)


def normalise_intensity(patch: np.ndarray) -> np.ndarray:
    """Percentile-clip then min-max the crop to [0, 1]. Constant -> zeros."""
    values = patch.astype(np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    low = float(np.percentile(finite, CLIP_LOW))
    high = float(np.percentile(finite, CLIP_HIGH))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low, high = float(finite.min()), float(finite.max())
    if high <= low:
        return np.zeros_like(values, dtype=np.float32)
    clipped = np.clip(np.nan_to_num(values, nan=low), low, high)
    return ((clipped - low) / (high - low)).astype(np.float32)


def load_canonical(path: pathlib.Path) -> np.ndarray:
    """Load a NIfTI reoriented to canonical RAS, as a plain array."""
    import nibabel as nib

    image = nib.as_closest_canonical(nib.load(str(path)))
    return np.asanyarray(image.dataobj)


def select_slices(mask: np.ndarray, max_slices: int) -> list[int]:
    """Axial slice indices worth caching, deterministically.

    In canonical RAS the third axis is superior-inferior, so ``mask[:, :, k]``
    is an axial slice. Slices are ranked by tumour area only to find the
    qualifying set; the returned indices are evenly spaced through that set and
    sorted, so the choice does not depend on dict or sort stability.
    """
    areas = mask.reshape(-1, mask.shape[2]).sum(axis=0)
    qualifying = np.flatnonzero(areas >= MIN_TUMOUR_PIXELS)
    if qualifying.size == 0:
        return []
    if qualifying.size <= max_slices:
        return [int(k) for k in qualifying]
    picks = np.linspace(0, qualifying.size - 1, max_slices)
    return [int(qualifying[int(round(p))]) for p in picks]


def preprocess_study(
    paths: dict[str, pathlib.Path],
    *,
    context_factor: float,
    input_size: int,
    max_slices: int,
    box_mode: str,
) -> tuple[np.ndarray, dict]:
    """Return ``(array[n_slices, 5, size, size] float16, info)``."""
    segmentation = load_canonical(paths["segmentation"])
    labels = np.unique(segmentation)
    mask = (segmentation > 0).astype(np.uint8)
    if mask.sum() == 0:
        raise PreprocessError("segmentation is empty")

    volumes = {}
    for channel, column in CHANNEL_COLUMN.items():
        volume = load_canonical(paths[channel])
        if volume.shape != segmentation.shape:
            raise PreprocessError(
                f"{channel} shape {volume.shape} != segmentation {segmentation.shape}"
            )
        volumes[channel] = volume

    indices = select_slices(mask, max_slices)
    if not indices:
        raise PreprocessError(
            f"no axial slice reaches {MIN_TUMOUR_PIXELS} tumour voxels"
        )

    # One box per study keeps every slice of a patient on the same geometry,
    # which matters because the label is patient level and the slices are
    # aggregated. --box-mode slice reproduces the released classifier's
    # per-slice behaviour instead.
    if box_mode == "volume":
        projected = mask.any(axis=2)
        bbox = tumour_bounding_box(projected)
        if bbox is None:  # pragma: no cover - mask.sum()>0 already checked
            raise PreprocessError("empty in-plane projection")
        shared_box = square_context_box(
            bbox, projected.shape, context_factor=context_factor
        )
    else:
        shared_box = None

    stacked = np.empty(
        (len(indices), len(CHANNELS), input_size, input_size), dtype=np.float16
    )
    for position, index in enumerate(indices):
        mask_slice = mask[:, :, index]
        if shared_box is not None:
            box = shared_box
        else:
            bbox = tumour_bounding_box(mask_slice)
            if bbox is None:  # pragma: no cover - selected slices are non-empty
                raise PreprocessError(f"slice {index} unexpectedly empty")
            box = square_context_box(
                bbox, mask_slice.shape, context_factor=context_factor
            )
        row0, row1, col0, col1 = box

        for channel_index, channel in enumerate(CHANNELS):
            if channel == "mask":
                patch = mask_slice[row0:row1, col0:col1].astype(np.float32)
                resampled = _resample(patch, input_size, order=0)
                stacked[position, channel_index] = (resampled > 0.5).astype(np.float16)
            else:
                patch = volumes[channel][row0:row1, col0:col1, index]
                resampled = _resample(patch, input_size, order=1)
                stacked[position, channel_index] = normalise_intensity(
                    resampled
                ).astype(np.float16)

    info = {
        "slice_indices": indices,
        "n_slices": len(indices),
        "volume_shape": [int(v) for v in segmentation.shape],
        "segmentation_label_values": [int(v) for v in labels],
        "tumour_voxels": int(mask.sum()),
        "box": [int(v) for v in shared_box] if shared_box else "per-slice",
    }
    return stacked, info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-root", required=True, type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    parser.add_argument(
        "--manifest", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.csv"
    )
    parser.add_argument(
        "--lock", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.lock.json"
    )
    parser.add_argument("--context-factor", type=float, default=2.8)
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--max-slices", type=int, default=20)
    parser.add_argument(
        "--box-mode", choices=("volume", "slice"), default="volume"
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    manifest_hash = verify_manifest_unchanged(args.manifest, args.lock)
    with args.manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit:
        rows = rows[: args.limit]

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[dict] = []
    failures: list[dict] = []
    label_union: set[int] = set()

    for position, row in enumerate(rows, start=1):
        package_id = package_study_id(row["study_id"])
        folder = root / PACKAGE_DIR / f"{package_id}_nifti"
        paths = {
            "segmentation": folder / f"{package_id}_tumor_segmentation.nii.gz",
            **{
                channel: folder
                / f"{package_id}_{MODALITY_SUFFIX[column]}.nii.gz"
                for channel, column in CHANNEL_COLUMN.items()
            },
        }
        missing = [name for name, path in paths.items() if not path.is_file()]
        if missing:
            failures.append(
                {"study_id": row["study_id"], "reason": f"missing: {sorted(missing)}"}
            )
            continue
        try:
            stacked, info = preprocess_study(
                paths,
                context_factor=args.context_factor,
                input_size=args.input_size,
                max_slices=args.max_slices,
                box_mode=args.box_mode,
            )
        except (PreprocessError, OSError, ValueError) as exc:
            failures.append({"study_id": row["study_id"], "reason": str(exc)})
            continue

        label_union.update(info["segmentation_label_values"])
        split_dir = out_dir / row["dataset_split"]
        split_dir.mkdir(parents=True, exist_ok=True)
        target = split_dir / f"{row['study_id']}.npy"
        np.save(target, stacked)
        written.append(
            {
                "study_id": row["study_id"],
                "patient_id": row["patient_id"],
                "dataset_split": row["dataset_split"],
                "binary_grade": int(row["binary_grade"]),
                "original_who_grade": int(row["original_who_grade"]),
                "segmentation_exposure_status": row["segmentation_exposure_status"],
                "cache_file": str(target.relative_to(out_dir)),
                "sha256": sha256_file(target),
                **info,
            }
        )
        if position % 50 == 0 or position == len(rows):
            print(f"  {position}/{len(rows)} studies", flush=True)

    cache_bytes = sum(
        p.stat().st_size for p in out_dir.rglob("*.npy") if not p.name.startswith("._")
    )
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for module in ("numpy", "nibabel", "scipy"):
        try:
            import importlib.metadata as metadata

            versions[module] = metadata.version(module)
        except Exception:  # pragma: no cover
            versions[module] = "unknown"

    cache_manifest = {
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "dataset_root": str(root),
        "cache_dir": str(out_dir),
        "manifest": str(args.manifest.relative_to(REPO_ROOT)),
        "manifest_hash": manifest_hash,
        "manifest_changed": False,
        "software_versions": versions,
        "preprocessing": {
            "reorient": "nibabel.as_closest_canonical (RAS)",
            "context_factor": args.context_factor,
            "context_factor_note": (
                "inherited from the released tumour-type classifier's sweep; "
                "must be re-swept on validation for grade before it is trusted"
            ),
            "input_size": args.input_size,
            "max_slices_per_study": args.max_slices,
            "min_tumour_pixels_per_slice": MIN_TUMOUR_PIXELS,
            "min_crop_pixels": MIN_CROP_PIXELS,
            "box_mode": args.box_mode,
            "clip_percentiles": [CLIP_LOW, CLIP_HIGH],
            "normalisation": "per-crop percentile clip then min-max to [0,1]",
            "image_interpolation": "bilinear (order=1)",
            "mask_interpolation": "nearest (order=0), re-binarised at 0.5",
            "dtype": "float16",
            "deterministic": True,
            "determinism_note": (
                "no RNG is used anywhere in this module; slice selection is "
                "np.linspace over the qualifying indices"
            ),
        },
        "channels": {
            "order": list(CHANNELS),
            "model_input_channels": list(MODEL_INPUT_CHANNELS),
            "model_input_slice": "array[:, :4]",
            "t1_note": (
                "T1 is cached as channel 4 for analysis only; the model "
                "specification remains [T1c, FLAIR, T2, tumour mask]"
            ),
        },
        "modality_mapping": {
            channel: f"<STUDY>_{MODALITY_SUFFIX[column]}.nii.gz"
            for channel, column in CHANNEL_COLUMN.items()
        },
        "mask_mapping": {
            "source_file": "<STUDY>_tumor_segmentation.nii.gz",
            "rule": "mask = (segmentation > 0)",
            "meaning": "whole tumour: union of all delineated compartments",
            "observed_label_values": sorted(label_union),
            "compartments_not_separated": (
                "individual compartments are preserved in the raw file and are "
                "not collapsed here beyond the union used as the mask channel"
            ),
        },
        "counts": {
            "studies_attempted": len(rows),
            "studies_written": len(written),
            "studies_failed": len(failures),
            "patients_written": len({w["patient_id"] for w in written}),
            "slices_total": sum(w["n_slices"] for w in written),
            "cache_bytes": cache_bytes,
            "cache_gib": round(cache_bytes / 2**30, 3),
        },
        "by_split": {
            split: sum(1 for w in written if w["dataset_split"] == split)
            for split in sorted({w["dataset_split"] for w in written})
        },
        "failures": failures,
        "patient_ids": sorted({w["patient_id"] for w in written}),
        "studies": written,
    }
    manifest_path = out_dir / "cache_manifest.json"
    manifest_path.write_text(json.dumps(cache_manifest, indent=2) + "\n")

    print(f"studies written : {len(written)}/{len(rows)}")
    print(f"studies failed  : {len(failures)}")
    print(f"slices total    : {cache_manifest['counts']['slices_total']}")
    print(f"cache size      : {cache_manifest['counts']['cache_gib']} GiB")
    print(f"label values    : {sorted(label_union)}")
    print(f"wrote           : {manifest_path}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
