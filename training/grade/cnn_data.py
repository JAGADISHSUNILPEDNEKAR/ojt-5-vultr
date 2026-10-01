"""ROI-cache input pipeline for the Phase 23 WHO-grade ResNet-18.

Every choice in this module is fixed by
``docs/grade_resnet18_preregistration.md``, written before the first validation
forward pass. This file implements that document; it does not decide anything.

What this module does **not** do
-------------------------------
It does not preprocess MRI. The ROI cache was built once in Phase 21B by
``training/grade/preprocess.py`` and is frozen: canonical RAS, one axial
bounding box per study, ``context_factor = 2.8``, 128 x 128, per-crop
percentile clip then min-max to [0, 1], at most 20 tumour-containing slices.
Re-deriving any of that here — especially against a validation score — is what
the phase brief forbids, so the cache is read and not touched.

The non-circularity guarantee
-----------------------------
The cache stores five channels, ``[t1c, flair, t2, mask, t1]``. The model input
is ``array[:, :4]`` — ``[T1c, FLAIR, T2, tumour mask]`` — and the mask channel
is ``segmentation > 0``, the *union* of every delineated compartment.

That is the whole point of the phase. WHO CNS 2021 grades an adult-type diffuse
glioma 4 on necrosis or microvascular proliferation, and Phase 22 §11.3 showed
that the two binary flags "does the segmentation contain a necrotic compartment"
and "does it contain an enhancing compartment" reproduce the 0.987 headline on
their own. A network handed those flags would be handed the answer. A single
binary ROI cannot express them: ``(seg > 0)`` is identical whether the tumour
is labelled ``{1}``, ``{2}``, ``{1, 2, 4}`` or anything else.
:func:`assert_no_compartment_channels` enforces that, and a test asserts it.

Channel 4 (``t1``) is cached for analysis and is never returned to the model.
No modality is silently dropped: T1c, FLAIR and T2 are all present, and T1's
exclusion is the specification in ``docs/grade_task_definition.md``.

The unit of observation is the patient
--------------------------------------
Slices are training samples. Patients are observations. Every slice of a
patient carries that patient's label and stays in that patient's split;
:func:`aggregate_to_patients` collapses slice probabilities to one number per
patient by the pre-registered **mean**, and every headline metric is computed
on that.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.grade.features import (  # noqa: E402
    FORBIDDEN_SPLIT,
    TestSplitAccessError,
    load_rows,
)

#: Channel order written by Phase 21B. Not a guess: asserted against the
#: cache manifest's own ``channels.order`` when that file is present.
CACHE_CHANNELS = ("t1c", "flair", "t2", "mask", "t1")

#: The model's input, fixed by docs/grade_task_definition.md and the phase
#: brief. Positions 0-3 of the cache, so the slice is a prefix, not a gather.
MODEL_INPUT_CHANNELS = ("t1c", "flair", "t2", "mask")
N_MODEL_CHANNELS = len(MODEL_INPUT_CHANNELS)

#: Index of the binary whole-tumour channel inside the model input.
MASK_CHANNEL_INDEX = 3
#: Indices of the MRI intensity channels inside the model input.
MRI_CHANNEL_INDICES = (0, 1, 2)

#: A cached slice must still hold at least this many mask pixels at 128 x 128.
#: Phase 21B already required >= 32 tumour voxels at native resolution, so this
#: is a guard against a resampling artefact, not a tuned threshold. Its trigger
#: count is reported; it is expected to be zero.
MIN_MASK_PIXELS_AFTER_RESAMPLE = 1

#: The mask is stored as float16 0/1 and re-binarised on load at this value.
MASK_BINARISE_AT = 0.5

#: Pre-registered patient aggregation. ``mean`` is primary; the others are
#: diagnostics that select nothing (pre-registration §8).
PRIMARY_AGGREGATION = "mean"
AGGREGATIONS = ("mean", "median", "max")

#: Augmentation ranges, pre-registration §11. Training split only.
ROTATION_DEGREES = 10.0
TRANSLATION_FRACTION = 0.08
SCALE_RANGE = (0.90, 1.10)
INTENSITY_GAIN_RANGE = (0.95, 1.05)
INTENSITY_OFFSET_RANGE = (-0.05, 0.05)


class CacheError(RuntimeError):
    """The ROI cache cannot be read as the pre-registration specifies."""


# --------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------


def _cache_provenance(cache_dir: pathlib.Path) -> dict:
    """Per-study entries of the Phase 21B cache manifest, if it is there.

    The manifest supplies tumour voxel counts and the shared box, which the
    failure analysis reports. It is optional so that a synthetic cache — the
    one the tests build — needs nothing but ``.npy`` files.
    """
    path = cache_dir / "cache_manifest.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    order = payload.get("channels", {}).get("order")
    if order is not None and tuple(order) != CACHE_CHANNELS:
        raise CacheError(
            f"cache channel order {tuple(order)} != expected {CACHE_CHANNELS}"
        )
    return {entry["study_id"]: entry for entry in payload.get("studies", [])}


def load_patient_index(
    manifest: pathlib.Path,
    cache_dir: pathlib.Path,
    *,
    splits: tuple[str, ...] = ("train", "val"),
) -> list[dict]:
    """One record per patient, for the requested development splits.

    Patient selection is delegated to :func:`features.load_rows`, which is
    already tested: it keeps the single non-follow-up study of each patient and
    **raises** if asked for the frozen test split. Phase 23 adds no second path
    to the manifest, so there is one place where the test split is refused.
    """
    if FORBIDDEN_SPLIT in splits:
        raise TestSplitAccessError(
            f"the {FORBIDDEN_SPLIT!r} split is frozen for Phase 23; see "
            "docs/grade_resnet18_preregistration.md §4"
        )
    rows = load_rows(manifest, splits=splits)
    provenance = _cache_provenance(cache_dir)

    records: list[dict] = []
    for row in rows:
        study_id = row["study_id"]
        path = cache_dir / row["dataset_split"] / f"{study_id}.npy"
        if not path.is_file():
            raise CacheError(f"no cached ROI for {study_id}: {path}")
        entry = provenance.get(study_id, {})
        records.append(
            {
                "patient_id": row["patient_id"],
                "study_id": study_id,
                "dataset_split": row["dataset_split"],
                "binary_grade": int(row["binary_grade"]),
                "original_who_grade": int(row["original_who_grade"]),
                "segmentation_exposure_status": row["segmentation_exposure_status"],
                "cache_path": path,
                "tumour_voxels": entry.get("tumour_voxels"),
                "box": entry.get("box"),
                "cached_slice_indices": entry.get("slice_indices"),
            }
        )
    records.sort(key=lambda r: r["patient_id"])
    return records


# --------------------------------------------------------------------------
# Loading one patient
# --------------------------------------------------------------------------


def assert_no_compartment_channels(stack: np.ndarray) -> None:
    """Refuse an input that carries more than a binary ROI.

    Two things are checked, both of which would break the experiment:

    * the model input must have exactly four channels, so no fifth channel
      (including T1, and including any per-compartment mask) can reach the
      network;
    * the mask channel must be binary. A mask holding ``{0, 1, 2, 4}`` would be
      the raw segmentation labels, which *are* the grade-defining compartment
      annotation, and feeding them in would reintroduce the circularity
      Phase 22 documented.
    """
    if stack.ndim != 4 or stack.shape[1] != N_MODEL_CHANNELS:
        raise CacheError(
            f"model input must be (n_slices, {N_MODEL_CHANNELS}, H, W), got "
            f"{stack.shape}"
        )
    values = np.unique(stack[:, MASK_CHANNEL_INDEX])
    if not np.all(np.isin(values, (0.0, 1.0))):
        raise CacheError(
            "mask channel is not binary: it holds "
            f"{values[:8].tolist()}. The ROI mask must be (segmentation > 0); "
            "per-compartment labels are grade-defining annotations and must "
            "never be an input (pre-registration §5)"
        )


def load_model_input(path: pathlib.Path) -> np.ndarray:
    """Read one cached study as ``(n_slices, 4, H, W)`` float32.

    The cache is float16 in [0, 1]. The mask is re-binarised at 0.5 rather than
    trusted, so a float16 round-trip cannot leave 0.9999 in a channel that the
    rest of the pipeline treats as a label.
    """
    raw = np.load(path)
    if raw.ndim != 4 or raw.shape[1] != len(CACHE_CHANNELS):
        raise CacheError(
            f"{path.name}: expected (n_slices, {len(CACHE_CHANNELS)}, H, W), "
            f"got {raw.shape}"
        )
    stack = raw[:, :N_MODEL_CHANNELS].astype(np.float32, copy=True)
    stack[:, MASK_CHANNEL_INDEX] = (
        stack[:, MASK_CHANNEL_INDEX] >= MASK_BINARISE_AT
    ).astype(np.float32)
    assert_no_compartment_channels(stack)
    return stack


def usable_slice_mask(stack: np.ndarray) -> np.ndarray:
    """Which cached slices still hold tumour after resampling to 128 x 128."""
    areas = (stack[:, MASK_CHANNEL_INDEX] > 0).reshape(stack.shape[0], -1).sum(axis=1)
    return areas >= MIN_MASK_PIXELS_AFTER_RESAMPLE


def load_split(records: list[dict]) -> dict:
    """Load every patient of an already-selected record list into memory.

    Kept as float16, the cache's own dtype: the development half of the cache
    is about 1 GiB that way, and casting a batch to float32 is cheaper than
    re-reading the volume every epoch. Nothing is normalised here — the
    train-fitted channel statistics are applied later, so this function cannot
    become a place where a validation statistic leaks in.
    """
    stacks: dict[str, np.ndarray] = {}
    dropped: list[dict] = []
    for record in records:
        stack = load_model_input(record["cache_path"])
        keep = usable_slice_mask(stack)
        if not keep.all():
            dropped.append(
                {
                    "study_id": record["study_id"],
                    "cached_slices": int(stack.shape[0]),
                    "dropped_slices": int((~keep).sum()),
                    "reason": (
                        "mask channel empty after resampling to "
                        f"{stack.shape[-1]} px"
                    ),
                }
            )
            stack = stack[keep]
        if stack.shape[0] == 0:
            raise CacheError(
                f"{record['study_id']}: no usable slice survives the mask guard"
            )
        stacks[record["patient_id"]] = stack.astype(np.float16)
        record["n_slices"] = int(stack.shape[0])
    return {"stacks": stacks, "dropped_slices": dropped}


# --------------------------------------------------------------------------
# Normalisation — one train-fitted statistic, and only one
# --------------------------------------------------------------------------


def channel_statistics(
    stacks: dict,
    records: list[dict],
    *,
    allowed_splits: tuple[str, ...] = ("train",),
) -> dict:
    """Per-channel mean and standard deviation over **training** slices only.

    Guarded rather than trusted: the function refuses a record list containing
    anything but train rows, so this statistic cannot be fitted on validation
    by a caller mistake. The mask channel is excluded on purpose — it is a
    label, not an intensity, and standardising it would give "no tumour here"
    a nonzero value.

    ``allowed_splits`` defaults to train alone, so every caller written before
    Phase 25 is guarded exactly as it was. Phase 25 widens it to ``("train",
    "val")`` because its cohort *is* train+val
    (``docs/grade_3class_exploratory_preregistration.md`` §3) and it re-fits
    these statistics on each cross-validation fold's own training patients —
    the same protection, enforced one level down. ``test`` is refused from
    either direction: it is not a default, and a caller that named it would
    have had to reach a frozen split that ``features.load_rows`` does not hand
    out.
    """
    if FORBIDDEN_SPLIT in allowed_splits:
        raise CacheError(
            f"channel statistics may never be fitted on the {FORBIDDEN_SPLIT!r} split"
        )
    offending = sorted({r["dataset_split"] for r in records} - set(allowed_splits))
    if offending:
        raise CacheError(
            f"channel statistics must be fitted on "
            f"{'+'.join(sorted(allowed_splits))} alone; got {offending} "
            "(pre-registration §7)"
        )
    totals = np.zeros(len(MRI_CHANNEL_INDICES), dtype=np.float64)
    squares = np.zeros(len(MRI_CHANNEL_INDICES), dtype=np.float64)
    count = 0
    for record in records:
        stack = stacks[record["patient_id"]].astype(np.float64)
        pixels = stack.shape[0] * stack.shape[2] * stack.shape[3]
        for position, channel in enumerate(MRI_CHANNEL_INDICES):
            values = stack[:, channel]
            totals[position] += float(values.sum())
            squares[position] += float(np.square(values).sum())
        count += pixels
    if count == 0:  # pragma: no cover - an empty train split is impossible here
        raise CacheError("no training pixels to fit channel statistics on")
    mean = totals / count
    variance = np.maximum(squares / count - mean**2, 0.0)
    std = np.sqrt(variance)
    std[std < 1e-6] = 1.0
    return {
        # Derived, not asserted. For every caller before Phase 25 the record
        # list is train-only and this is the literal "train" it always was;
        # a Phase 25 fold says so instead of claiming something it is not.
        "fitted_on": "+".join(sorted({r["dataset_split"] for r in records})),
        "n_train_patients": len(records),
        "n_pixels_per_channel": int(count),
        "channels": [MODEL_INPUT_CHANNELS[c] for c in MRI_CHANNEL_INDICES],
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "mask_channel": {
            "index": MASK_CHANNEL_INDEX,
            "standardised": False,
            "reason": (
                "the mask is a binary label, not an intensity; standardising it "
                "would map 'no tumour' to a nonzero value"
            ),
        },
    }


def apply_channel_statistics(stack: np.ndarray, statistics: dict) -> np.ndarray:
    """Standardise the MRI channels in place-safe fashion. Mask untouched."""
    out = np.asarray(stack, dtype=np.float32).copy()
    mean = np.asarray(statistics["mean"], dtype=np.float32)
    std = np.asarray(statistics["std"], dtype=np.float32)
    for position, channel in enumerate(MRI_CHANNEL_INDICES):
        out[:, channel] = (out[:, channel] - mean[position]) / std[position]
    return out


# --------------------------------------------------------------------------
# Augmentation — training split only
# --------------------------------------------------------------------------


def sample_augmentation(rng: np.random.Generator) -> dict:
    """Draw one transform from the pre-registered ranges.

    No left-right flip. A mirrored brain is not a physically realisable
    acquisition and laterality is real anatomy in this cohort, so flipping
    would manufacture an image that cannot occur (pre-registration §11).
    """
    return {
        "rotation_degrees": float(rng.uniform(-ROTATION_DEGREES, ROTATION_DEGREES)),
        "translate_rows": float(rng.uniform(-TRANSLATION_FRACTION, TRANSLATION_FRACTION)),
        "translate_cols": float(rng.uniform(-TRANSLATION_FRACTION, TRANSLATION_FRACTION)),
        "scale": float(rng.uniform(*SCALE_RANGE)),
        "intensity_gain": float(rng.uniform(*INTENSITY_GAIN_RANGE)),
        "intensity_offset": float(rng.uniform(*INTENSITY_OFFSET_RANGE)),
    }


def _affine_theta(parameters: dict):
    """The 2 x 3 matrix ``grid_sample`` needs for one sampled transform.

    ``grid_sample``'s theta maps *output* coordinates to *input* coordinates and
    the normalised coordinate range is [-1, 1] — so a translation of ``f`` in
    fraction-of-side units is ``2f`` here, and a zoom of ``z`` divides the
    rotation matrix rather than multiplying it.
    """
    import torch

    angle = np.deg2rad(parameters["rotation_degrees"])
    zoom = parameters["scale"]
    cos, sin = float(np.cos(angle)) / zoom, float(np.sin(angle)) / zoom
    return torch.tensor(
        [
            [cos, -sin, 2.0 * parameters["translate_cols"]],
            [sin, cos, 2.0 * parameters["translate_rows"]],
        ],
        dtype=torch.float32,
    )


def apply_augmentation_batch(batch: np.ndarray, parameters: list[dict]) -> np.ndarray:
    """Augment a whole ``(N, 4, H, W)`` batch in one pass.

    Mathematically identical to calling :func:`apply_augmentation` on each slice
    — ``grid_sample`` takes one theta per batch element, so batching changes the
    number of kernel launches and nothing else. It exists purely because 5 960
    separate calls per epoch cost about as much as the forward and backward pass
    combined. A test asserts the two paths agree.
    """
    import torch
    import torch.nn.functional as F

    if len(parameters) != batch.shape[0]:
        raise CacheError(
            f"{len(parameters)} transforms for {batch.shape[0]} slices"
        )
    tensor = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32))
    theta = torch.stack([_affine_theta(p) for p in parameters])
    grid = F.affine_grid(theta, list(tensor.shape), align_corners=False)

    images = F.grid_sample(
        tensor[:, list(MRI_CHANNEL_INDICES)],
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    mask = F.grid_sample(
        tensor[:, MASK_CHANNEL_INDEX : MASK_CHANNEL_INDEX + 1],
        grid,
        mode="nearest",
        padding_mode="zeros",
        align_corners=False,
    )

    gain = torch.tensor(
        [p["intensity_gain"] for p in parameters], dtype=torch.float32
    ).reshape(-1, 1, 1, 1)
    offset = torch.tensor(
        [p["intensity_offset"] for p in parameters], dtype=torch.float32
    ).reshape(-1, 1, 1, 1)

    out = torch.empty_like(tensor)
    out[:, list(MRI_CHANNEL_INDICES)] = images * gain + offset
    out[:, MASK_CHANNEL_INDEX] = (mask[:, 0] >= MASK_BINARISE_AT).to(out.dtype)
    return out.numpy()


def apply_augmentation(slice_stack: np.ndarray, parameters: dict) -> np.ndarray:
    """Apply one sampled transform to one ``(4, H, W)`` slice.

    The same affine map is applied to all four channels so the mask stays
    registered to the anatomy: bilinear for the MRI channels, nearest for the
    mask, which is then re-binarised. Intensity gain and offset touch the MRI
    channels only — scaling a binary label is meaningless, and the point of the
    intensity jitter is scanner variation, not label noise.

    The transform is applied on the **cache scale** ([0, 1], pre-normalisation),
    which is why gain and offset are expressed as fractions of that range.

    This is the reference implementation of the rule.
    :func:`apply_augmentation_batch` is what training actually calls, and a test
    holds the two to the same answer.
    """
    batch = np.asarray(slice_stack, dtype=np.float32)[None, ...]
    return apply_augmentation_batch(batch, [parameters])[0]


def augmentation_contract() -> dict:
    """The augmentation specification, for the config artefact."""
    return {
        "applied_to": "train only; validation preprocessing is deterministic",
        "rotation_degrees": [-ROTATION_DEGREES, ROTATION_DEGREES],
        "translation_fraction_of_roi_side": [
            -TRANSLATION_FRACTION,
            TRANSLATION_FRACTION,
        ],
        "scale": list(SCALE_RANGE),
        "intensity_gain": list(INTENSITY_GAIN_RANGE),
        "intensity_offset": list(INTENSITY_OFFSET_RANGE),
        "intensity_applied_to": "MRI channels only (0, 1, 2)",
        "geometric_interpolation": {
            "mri": "bilinear",
            "mask": "nearest, re-binarised at 0.5",
        },
        "padding": "zeros",
        "excluded": {
            "left_right_flip": (
                "a mirrored brain is not a physically realisable acquisition and "
                "laterality is genuine anatomy in this cohort"
            ),
            "elastic_deformation": "would alter clinically meaningful anatomy",
            "large_gamma_shifts": (
                "would change how enhancing tissue looks, which is the cue this "
                "experiment is testing for"
            ),
            "cutout_and_noise": "would create unrealistic MRI appearance",
        },
        "rng": "numpy default_rng seeded by (seed, epoch, sample_index)",
    }


# --------------------------------------------------------------------------
# Slice sampling
# --------------------------------------------------------------------------


def build_slice_table(records: list[dict], stacks: dict) -> list[dict]:
    """Flatten patients into ``(patient, slice)`` training samples.

    Every slice carries its patient's label. Because the record list came from
    one split, no patient can contribute a slice to another split — the
    property that makes the patient-level aggregation honest.
    """
    table: list[dict] = []
    for record in records:
        stack = stacks[record["patient_id"]]
        for position in range(stack.shape[0]):
            table.append(
                {
                    "patient_id": record["patient_id"],
                    "study_id": record["study_id"],
                    "dataset_split": record["dataset_split"],
                    "slice_position": position,
                    "label": record["binary_grade"],
                }
            )
    return table


def positive_weight(slice_table: list[dict]) -> float:
    """``n_negative / n_positive`` over training slices, for the loss.

    This is the whole of the class-imbalance handling: no resampling, so the
    epoch is deterministic and every slice is seen exactly once.
    """
    positives = sum(1 for row in slice_table if row["label"] == 1)
    negatives = len(slice_table) - positives
    if positives == 0:  # pragma: no cover - the train split has 238 positives
        raise CacheError("no positive training slices")
    return float(negatives / positives)


# --------------------------------------------------------------------------
# Patient aggregation
# --------------------------------------------------------------------------


def aggregate_to_patients(
    slice_table: list[dict],
    probabilities: np.ndarray,
    *,
    method: str = PRIMARY_AGGREGATION,
) -> dict:
    """Collapse slice probabilities to one probability per patient.

    ``mean`` is the pre-registered primary. ``median`` and ``max`` exist so the
    report can show what they would have given; they select nothing, and
    choosing between them after seeing validation scores is exactly the move
    pre-registration §8 forbids.

    Returns ``{"patient_ids": [...], "probability": array, "label": array,
    "n_slices": array}`` with patients in sorted order, so two calls on the
    same input line up element-wise.
    """
    if method not in AGGREGATIONS:
        raise CacheError(f"unknown aggregation {method!r}; expected {AGGREGATIONS}")
    probabilities = np.asarray(probabilities, dtype=np.float64).ravel()
    if probabilities.size != len(slice_table):
        raise CacheError(
            f"{probabilities.size} probabilities for {len(slice_table)} slices"
        )

    grouped: dict[str, list[float]] = {}
    labels: dict[str, int] = {}
    for row, probability in zip(slice_table, probabilities):
        patient = row["patient_id"]
        grouped.setdefault(patient, []).append(float(probability))
        previous = labels.setdefault(patient, int(row["label"]))
        if previous != int(row["label"]):  # pragma: no cover - guarded upstream
            raise CacheError(f"patient {patient} carries two different labels")

    reducer = {"mean": np.mean, "median": np.median, "max": np.max}[method]
    patients = sorted(grouped)
    return {
        "method": method,
        "patient_ids": patients,
        "probability": np.asarray(
            [float(reducer(grouped[p])) for p in patients], dtype=np.float64
        ),
        "label": np.asarray([labels[p] for p in patients], dtype=np.int64),
        "n_slices": np.asarray([len(grouped[p]) for p in patients], dtype=np.int64),
    }
