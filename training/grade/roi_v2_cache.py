"""Phase 24 ROI cache builder: one cache per pre-registered context factor.

Why this file exists instead of a flag on ``preprocess.py``
----------------------------------------------------------
Phase 21B's ``training/grade/preprocess.py`` built the frozen 2.8 cache and
wrote the provenance that ``docs/grade_cache_manifest.json`` records. That file
is the audit trail for every phase that came after it, so it is imported here
and not edited.

This module adds exactly one thing Phase 21B did not need: a **split filter**.
Phase 21B wrote train, val and test. Phase 24 must not be able to write, read or
even stat a test study, so the study list comes from
:func:`training.grade.features.load_rows`, which discards test rows before the
caller sees them and raises :class:`TestSplitAccessError` if ``"test"`` is asked
for. Passing ``--splits test`` therefore fails; it does not quietly succeed.
That is a structural guarantee rather than a promise: there is no code path in
this file that can reach the frozen split.

``load_rows`` also collapses each patient to its single non-follow-up study, so
the ``_FU`` repeat scans never enter a cache either.

The ROI fairness rule (phase brief §6)
--------------------------------------
Every candidate ROI is cut from the *same* binary whole-tumour mask
(``segmentation > 0``) by the *same* functions —
:func:`training.grade.preprocess.tumour_bounding_box` and
:func:`training.grade.preprocess.square_context_box` — with the context factor
as the only thing that changes. :func:`preprocess_study` is handed nothing but
file paths and geometry numbers, so it is structurally incapable of inspecting
the WHO grade, the split label, a classifier output or compartment identity.
The candidates differ in one scalar and nothing else.

The geometry, written out
-------------------------
For each study, in canonical RAS (``nibabel.as_closest_canonical``):

1. ``mask = segmentation > 0`` — the union of every delineated compartment.
2. Project the mask along the superior-inferior axis: ``mask.any(axis=2)``.
3. Take the inclusive-exclusive bounding box of that projection.
4. Centre ``= ((row0 + row1) / 2, (col0 + col1) / 2)``.
5. ``side = max(box height, box width) * context_factor``, then clamped below by
   ``MIN_CROP_PIXELS = 32`` and above by ``min(slice height, slice width)``.
6. ``box_side = round(side)``; the start corner is ``round(centre - side / 2)``
   slid inside the image with ``max(0, min(start, extent - box_side))``, so the
   box stays square and fully inside the slice instead of being zero-padded.
7. One box per *study* (``box_mode="volume"``), shared by all of that study's
   slices, because the label is patient level and the slices are averaged.
8. Crop, then resample to 128 x 128 — bilinear (``order=1``) for the three MRI
   channels, nearest (``order=0``) for the mask, which is then re-thresholded at
   0.5 so it stays exactly {0, 1}.
9. Per-crop intensity normalisation: clip to the 0.5/99.5 percentiles of the
   crop, then min-max to [0, 1].

Slice selection is unchanged from Phase 21B: axial slices holding at least 32
tumour voxels, at most 20 of them, evenly spaced through the qualifying set and
returned sorted, so the choice never depends on sort stability.

A tighter factor means a smaller crop upsampled to the same 128 x 128, so the
tumour occupies more pixels. That is the hypothesis under test, and it is why
the factor is the only free variable.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import platform
import sys
import time

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.grade.features import (  # noqa: E402
    FORBIDDEN_SPLIT,
    TestSplitAccessError,
    load_rows,
)
from training.grade.preprocess import (  # noqa: E402
    CHANNELS,
    CLIP_HIGH,
    CLIP_LOW,
    MIN_CROP_PIXELS,
    MIN_TUMOUR_PIXELS,
    PACKAGE_DIR,
    CHANNEL_COLUMN,
    MODALITY_SUFFIX,
    PreprocessError,
    package_study_id,
    preprocess_study,
)
from training.grade.resolve_data import verify_manifest_unchanged  # noqa: E402

#: The six candidate context factors, fixed by the phase brief §5. This tuple is
#: the pre-registration: no value may be added to it after a result is seen, and
#: a test asserts its exact contents.
CONTEXT_FACTORS = (1.25, 1.5, 1.75, 2.0, 2.5, 2.8)

#: Geometry held constant across all candidates.
INPUT_SIZE = 128
MAX_SLICES = 20
BOX_MODE = "volume"

#: Index of the binary whole-tumour channel inside the cached stack.
MASK_CHANNEL_INDEX = 3

#: Splits Phase 24 is allowed to materialise. ``test`` is absent by design.
ALLOWED_SPLITS = ("train", "val")


class CacheBuildError(RuntimeError):
    """A cache cannot be built as the pre-registration specifies."""


def factor_directory_name(context_factor: float) -> str:
    """Directory name for one candidate, e.g. ``1.25 -> 'cf_1p25'``.

    A literal ``.`` in a directory name invites a shell or glob accident, so the
    separator is spelled out. The mapping is injective over
    :data:`CONTEXT_FACTORS`, which a test checks.
    """
    return "cf_" + f"{float(context_factor):g}".replace(".", "p")


def assert_mask_channel_binary(stack: np.ndarray) -> None:
    """Fail loudly if the cached mask channel is not exactly {0, 1}.

    Phase brief §4: "A non-binary mask must cause an explicit failure." A mask
    that picked up an interpolated 0.5 would be a soft compartment hint, so this
    is checked on the array that is about to be written, not on a sample of it.
    """
    mask = np.asarray(stack[:, MASK_CHANNEL_INDEX], dtype=np.float32)
    unique = np.unique(mask)
    if not np.all(np.isin(unique, (0.0, 1.0))):
        raise CacheBuildError(
            f"mask channel is not binary; found values {unique[:10].tolist()}"
        )
    if mask.sum() <= 0:
        raise CacheBuildError("mask channel is empty after resampling")


def study_paths(dataset_root: pathlib.Path, study_id: str) -> dict:
    """The five NIfTI files of one study, by the released package layout.

    Derived from ``study_id`` exactly as Phase 21B derived them, so a cache
    built here is comparable to the frozen one.
    """
    package_id = package_study_id(study_id)
    folder = dataset_root / PACKAGE_DIR / f"{package_id}_nifti"
    return {
        "segmentation": folder / f"{package_id}_tumor_segmentation.nii.gz",
        **{
            channel: folder / f"{package_id}_{MODALITY_SUFFIX[column]}.nii.gz"
            for channel, column in CHANNEL_COLUMN.items()
        },
    }


def build_one_factor(
    records: list[dict],
    dataset_root: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    context_factor: float,
    progress: bool = True,
    authorised_splits: tuple[str, ...] = ALLOWED_SPLITS,
) -> dict:
    """Write the cache for a single context factor. Returns its manifest.

    ``authorised_splits`` defaults to the development splits, so every caller
    that existed before the final evaluation still refuses a test study exactly
    as it did. The final test evaluation passes the test split explicitly, and
    it is the only caller that may: the point of routing it through this
    function rather than a second builder is that the test crops are then cut
    by the same code, with the same geometry, as the crops the model trained on.
    """
    factor_dir = out_dir / factor_directory_name(context_factor)
    factor_dir.mkdir(parents=True, exist_ok=True)

    written: list[dict] = []
    failures: list[dict] = []
    label_union: set[int] = set()
    started = time.time()

    for position, row in enumerate(records, start=1):
        split = row["dataset_split"]
        if split not in authorised_splits:
            raise TestSplitAccessError(
                f"{row['study_id']} is a {split!r} study and this build "
                f"authorises only {authorised_splits}; refusing to cache it"
            )
        paths = study_paths(dataset_root, row["study_id"])
        missing = sorted(name for name, path in paths.items() if not path.is_file())
        if missing:
            failures.append({"study_id": row["study_id"], "reason": f"missing: {missing}"})
            continue
        try:
            stacked, info = preprocess_study(
                paths,
                context_factor=context_factor,
                input_size=INPUT_SIZE,
                max_slices=MAX_SLICES,
                box_mode=BOX_MODE,
            )
        except (PreprocessError, OSError, ValueError) as exc:
            failures.append({"study_id": row["study_id"], "reason": str(exc)})
            continue

        assert_mask_channel_binary(stacked)
        label_union.update(info["segmentation_label_values"])

        split_dir = factor_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        target = split_dir / f"{row['study_id']}.npy"
        np.save(target, stacked)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()

        mask = np.asarray(stacked[:, MASK_CHANNEL_INDEX], dtype=np.float32)
        written.append(
            {
                "study_id": row["study_id"],
                "patient_id": row["patient_id"],
                "dataset_split": split,
                "binary_grade": row["binary_grade"],
                "original_who_grade": row["original_who_grade"],
                "segmentation_exposure_status": row["segmentation_exposure_status"],
                "cache_file": f"{split}/{row['study_id']}.npy",
                "sha256": digest,
                "slice_indices": info["slice_indices"],
                "n_slices": info["n_slices"],
                "volume_shape": info["volume_shape"],
                "segmentation_label_values": info["segmentation_label_values"],
                "tumour_voxels": info["tumour_voxels"],
                "box": info["box"],
                "box_side": (info["box"][1] - info["box"][0]) if isinstance(info["box"], list) else None,
                # ROI tumour fraction: the share of the 128x128 crop that is
                # tumour, averaged over the study's cached slices. This is the
                # quantity the ROI hypothesis is about, and the failure analysis
                # reports it, so it is recorded at build time.
                "roi_tumour_fraction_mean": float(mask.mean()),
                "roi_tumour_fraction_max": float(mask.mean(axis=(1, 2)).max()),
            }
        )
        if progress and (position % 50 == 0 or position == len(records)):
            print(
                f"  cf={context_factor}: {position}/{len(records)} "
                f"({time.time() - started:.0f}s)",
                flush=True,
            )

    if failures:
        raise CacheBuildError(
            f"cf={context_factor}: {len(failures)} studies failed: {failures[:5]}"
        )

    # Splits are built in separate passes (train first, val only once the Stage C
    # conditions are known), so a later pass must not erase the earlier pass's
    # provenance. Entries for studies this pass did not touch are carried over;
    # entries it did rebuild are replaced by the fresh ones.
    manifest_path = factor_dir / "cache_manifest.json"
    carried: list[dict] = []
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        rebuilt = {entry["study_id"] for entry in written}
        carried = [
            entry
            for entry in previous.get("studies", [])
            if entry["study_id"] not in rebuilt
        ]
    written = sorted(written + carried, key=lambda e: e["study_id"])

    sides = [e["box_side"] for e in written if e["box_side"]]
    fractions = [e["roi_tumour_fraction_mean"] for e in written]
    manifest = {
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "phase": "24",
        "purpose": "ROI context-factor candidate for the Phase 24 train-only ROI search",
        "context_factor": float(context_factor),
        "preprocessing": {
            "reorient": "nibabel.as_closest_canonical (RAS)",
            "context_factor": float(context_factor),
            "input_size": INPUT_SIZE,
            "max_slices_per_study": MAX_SLICES,
            "min_tumour_pixels_per_slice": MIN_TUMOUR_PIXELS,
            "min_crop_pixels": MIN_CROP_PIXELS,
            "box_mode": BOX_MODE,
            "clip_percentiles": [CLIP_LOW, CLIP_HIGH],
            "normalisation": "per-crop percentile clip then min-max to [0, 1]",
            "mri_interpolation": "bilinear (scipy.ndimage.zoom order=1)",
            "mask_interpolation": "nearest (order=0), re-binarised at 0.5",
            "geometry_source": "training/grade/preprocess.py, imported unchanged",
        },
        "channels": {
            "order": list(CHANNELS),
            "model_input_channels": ["t1c", "flair", "t2", "mask"],
            "model_input_slice": "array[:, :4]",
            "mask_rule": "segmentation > 0 (whole tumour, compartment identity not exposed)",
        },
        "splits_written": sorted({e["dataset_split"] for e in written}),
        # Computed, not asserted. A hardcoded ``False`` would keep claiming the
        # test split was untouched even in a build that had just written it,
        # which is the one case where the claim has to be earned.
        "test_split_written": any(
            e["dataset_split"] == FORBIDDEN_SPLIT for e in written
        ),
        "counts": {
            "studies_written": len(written),
            "patients_written": len({e["patient_id"] for e in written}),
            "slices_total": int(sum(e["n_slices"] for e in written)),
            "by_split": {
                split: sum(1 for e in written if e["dataset_split"] == split)
                for split in sorted({e["dataset_split"] for e in written})
            },
        },
        "roi_geometry_summary": {
            "box_side_min": int(min(sides)) if sides else None,
            "box_side_median": float(np.median(sides)) if sides else None,
            "box_side_max": int(max(sides)) if sides else None,
            "roi_tumour_fraction_mean": float(np.mean(fractions)) if fractions else None,
            "roi_tumour_fraction_median": float(np.median(fractions)) if fractions else None,
        },
        "observed_segmentation_label_values": sorted(int(v) for v in label_union),
        "failures": failures,
        "studies": written,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return manifest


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
    parser.add_argument(
        "--context-factors",
        type=float,
        nargs="+",
        default=list(CONTEXT_FACTORS),
        help="candidates to build; must be a subset of the pre-registered six",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(ALLOWED_SPLITS),
        help="splits to materialise; 'test' is refused",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    unknown = sorted(set(args.splits) - set(ALLOWED_SPLITS))
    if unknown:
        raise TestSplitAccessError(
            f"Phase 24 may only cache {ALLOWED_SPLITS}; refused {unknown}"
        )
    off_protocol = [f for f in args.context_factors if f not in CONTEXT_FACTORS]
    if off_protocol:
        raise CacheBuildError(
            f"context factors {off_protocol} are not pre-registered; "
            f"the fixed candidate set is {CONTEXT_FACTORS} (phase brief §5)"
        )

    manifest_hash = verify_manifest_unchanged(args.manifest, args.lock)
    records = load_rows(args.manifest, splits=tuple(args.splits))
    if args.limit:
        records = records[: args.limit]

    by_split = {
        split: sum(1 for r in records if r["dataset_split"] == split)
        for split in sorted({r["dataset_split"] for r in records})
    }
    print(f"manifest hash : {manifest_hash}")
    print(f"studies       : {len(records)} {by_split}")
    print(f"factors       : {args.context_factors}")
    print(f"out dir       : {args.out_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    built = {}
    for context_factor in args.context_factors:
        print(f"building cf={context_factor} ...", flush=True)
        manifest = build_one_factor(
            records,
            args.dataset_root.resolve(),
            args.out_dir,
            context_factor=context_factor,
        )
        built[factor_directory_name(context_factor)] = {
            "context_factor": context_factor,
            "studies": manifest["counts"]["studies_written"],
            "slices": manifest["counts"]["slices_total"],
            "roi_tumour_fraction_mean": manifest["roi_geometry_summary"][
                "roi_tumour_fraction_mean"
            ],
            "box_side_median": manifest["roi_geometry_summary"]["box_side_median"],
        }
        print(f"  done: {built[factor_directory_name(context_factor)]}", flush=True)

    index_path = args.out_dir / "roi_cache_index.json"
    previous_index = (
        json.loads(index_path.read_text(encoding="utf-8"))
        if index_path.is_file()
        else {}
    )
    index = {
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "phase": "24",
        "manifest_hash": manifest_hash,
        "splits_written": sorted(
            set(by_split) | set(previous_index.get("splits_written", []))
        ),
        "test_split_written": False,
        "context_factors_preregistered": list(CONTEXT_FACTORS),
        "context_factors_built": sorted(
            set(args.context_factors)
            | set(previous_index.get("context_factors_built", []))
        ),
        "software_versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "factors": {**previous_index.get("factors", {}), **built},
    }
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print("wrote", index_path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
