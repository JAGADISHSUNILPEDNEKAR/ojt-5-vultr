"""Guarded case access, preprocessing, patch sampling, baseline augmentation and caching.

Ported verbatim from the training notebook (§8.3 preprocessing, §9.2 patch
sampling, §10 augmentation, §11 dataset and cache), with four changes:

- **Access.** Every case read goes through `GuardedCaseSource`. It calls
  `ml.eval.runs.check_case_access` for *all* its case IDs before any file is
  opened, and refuses IDs it was not authorised for. Training, validation and
  development sources never pass an approval reference, so the locked hold-out
  is refused to them even after a freeze. Only confirmatory evaluation may pass
  one (`ml.eval.evaluate`).
- **Seeding (MR-13).** The legacy dataset reseeded each worker identically every
  epoch. Here each worker's RNG comes from `runtime.worker_seed(seed, epoch,
  worker_id)` (the register's proposed `worker_seeding`, B5), and so does the
  main process's when there are no workers.
- **Arms.** Sequence dropout (S4, approved) is applied last, so a dropped channel
  stays exactly 0 as `sequence_dropout_unit` requires. Degradation augmentation
  (M2, M3; `ml.train.degradation_sampler`, proposed) acts first, on the whole
  case, from its raw crop. It is refused until `DegradationAugmentation.
  require_resolved` passes: S10 approved, REG-10's key and a training-seed rule
  registered. `ml.train.run` refuses M2 and M3 as before.
- **Inputs (CODE-4 (d)).** Once a session's per-file table is verified against the
  training subset, `GuardedCaseSource.pin_reference` makes every later read check
  each file's SHA-256 against it, in `GuardedCaseSource.load` and in
  `PreprocessedCache.get`, before the case is used.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

from ml.eval.runs import AccessDenied, check_case_access, normalize_case_id
from ml.train import recipe
from ml.train.runtime import _seed_worker, worker_seed
from ml.train.degradation_sampler import DegradationSampler
from ml.train.sampler import DegradationAugmentation, SequenceDropout

MODALITY_ORDER = ("t1", "t1ce", "t2", "flair")
RAW_LABELS = (0, 1, 2, 4)
LABEL_MAP_RAW_TO_INTERNAL = {0: 0, 1: 1, 2: 2, 4: 3}
TRAINING_MODES = ("training", "validation", "development")  # never given an approval reference
CONFIRMATORY_MODE = "confirmatory_evaluation"


class InputMismatch(RuntimeError):
    """A case file differs from the session's verified per-file table (CODE-4 (d))."""


# -- guarded access -----------------------------------------------------------------

class GuardedCaseSource:
    """Reads BraTS-layout cases (`<root>/<id>/<id>_{t1,t1ce,t2,flair,seg}.nii.gz`), only after the guard allows them."""

    def __init__(self, data_root, case_ids, *, mode: str, purpose: str, log_path, locked=None,
                 approval_ref: str | None = None, cohort_label: str = "", script: str = ""):
        if mode not in (*TRAINING_MODES, CONFIRMATORY_MODE):
            raise ValueError(f"unknown mode {mode!r}")
        if approval_ref is not None and mode != CONFIRMATORY_MODE:
            raise ValueError(f"a {mode} source never takes an approval reference: the hold-out stays closed to it")
        self.data_root = Path(data_root).expanduser()
        self.mode = mode
        # the guard sees every ID before anything is read; it raises AccessDenied on any refusal
        self.access = check_case_access(list(case_ids), purpose=purpose, log_path=log_path, locked=locked,
                                        approval_ref=approval_ref, cohort_label=cohort_label, script=script)
        self.case_ids = tuple(sorted(normalize_case_id(c) for c in case_ids))
        self._authorised = frozenset(self.case_ids)
        self._reference = None  # the session's verified per-file table, once pinned (CODE-4 (d))

    def require_authorised(self, case_id: str) -> str:
        cid = normalize_case_id(case_id)
        if cid not in self._authorised:
            raise AccessDenied("case not in the set this source was authorised for")
        return cid

    def pin_reference(self, table: dict) -> None:
        """Check every later read against `table`, the session's per-file table verified against the training subset."""
        if self._reference is not None:
            raise ValueError("this source's reference is already pinned")
        sequences = {*MODALITY_ORDER, "seg"}
        if not all(isinstance(table.get(cid), dict) and set(table[cid]) == sequences for cid in self.case_ids):
            raise InputMismatch("the reference lacks some of this source's cases or files")
        self._reference = {cid: dict(table[cid]) for cid in self.case_ids}

    @property
    def reference_pinned(self) -> bool:
        return self._reference is not None

    def check_reference(self, case_id: str, hashes: dict) -> None:
        """Refuses files whose SHA-256 differs from the pinned reference; without one there is nothing to check."""
        cid = self.require_authorised(case_id)
        if self._reference is None:
            return
        differ = sum(1 for seq, digest in hashes.items() if self._reference[cid].get(seq) != digest)
        if differ:
            raise InputMismatch(f"{differ} file(s) of a case differ from the session's verified input table")

    def paths(self, case_id: str) -> dict:
        cid = self.require_authorised(case_id)
        return {seq: self.data_root / cid / f"{cid}_{seq}.nii.gz" for seq in (*MODALITY_ORDER, "seg")}

    def load(self, case_id: str, *, load_seg: bool = True) -> dict:
        """Raw float32 volumes, the raw segmentation, geometry and per-file SHA-256."""
        import nibabel as nib

        paths = self.paths(case_id)
        wanted = [*MODALITY_ORDER, *(["seg"] if load_seg else [])]
        missing = [s for s in wanted if not paths[s].is_file()]
        if missing:
            raise FileNotFoundError(f"case files missing for {missing}")
        hashes = {s: _sha256(paths[s]) for s in wanted}
        self.check_reference(case_id, hashes)  # CODE-4 (d): before the case is parsed or returned
        images = {s: nib.load(paths[s]) for s in wanted}
        affine, shape = images["t1"].affine, images["t1"].shape
        if any(img.shape != shape or not np.allclose(img.affine, affine) for img in images.values()):
            raise ValueError("the case's files differ in shape or affine")
        volumes = {s: np.asanyarray(images[s].dataobj, dtype=np.float32) for s in MODALITY_ORDER}
        seg = np.asanyarray(images["seg"].dataobj).astype(np.uint8) if load_seg else None
        return {"case_id": normalize_case_id(case_id), "volumes": volumes, "seg_raw": seg, "affine": affine,
                "original_shape": tuple(shape), "spacing": tuple(float(z) for z in images["t1"].header.get_zooms()[:3]),
                "sha256": hashes}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# -- §8.3 preprocessing -----------------------------------------------------------

def foreground_zscore_normalize(volume: np.ndarray, background_value: float = 0.0, eps: float = 1e-8):
    """Per-volume foreground-only z-score. Background voxels stay exactly at 0 in the
    normalized output — they are never shifted, since 0 remains the correct 'no signal'
    sentinel throughout the rest of the pipeline (cropping, patch padding)."""
    fg_mask = volume != background_value
    if not fg_mask.any():
        return np.zeros_like(volume, dtype=np.float32), 0.0, 1.0
    fg = volume[fg_mask]
    mean = float(fg.mean())
    std = max(float(fg.std()), eps)
    normalized = volume.astype(np.float32).copy()
    normalized[fg_mask] = (fg - mean) / std
    return normalized, mean, std


def compute_foreground_bbox(union_fg_mask: np.ndarray, margin: int = 4) -> tuple:
    coords = np.argwhere(union_fg_mask)
    if coords.size == 0:
        raise ValueError("Foreground mask is empty — cannot compute a bounding box.")
    mins = np.maximum(coords.min(axis=0) - margin, 0)
    maxs = np.minimum(coords.max(axis=0) + 1 + margin, union_fg_mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(mins, maxs))


def preprocess(volumes: dict, seg_raw: np.ndarray | None, config: recipe.PreprocessingConfig = recipe.PREPROCESSING) -> dict:
    """`load_and_preprocess_case` after the file reads: z-score, map labels, crop (no reorientation: uniform LPS)."""
    if not config.orientation_uniform_across_dataset:
        raise ValueError("the recipe assumes a uniform orientation; reorientation is not part of it")
    raw_volumes = [np.asarray(volumes[m], dtype=np.float32) for m in MODALITY_ORDER]
    norm_stats, normalized = {}, []
    for mod, vol in zip(MODALITY_ORDER, raw_volumes):
        norm_vol, mean, std = foreground_zscore_normalize(vol, config.background_value)
        normalized.append(norm_vol)
        norm_stats[mod] = {"mean": mean, "std": std}
    image = np.stack(normalized, axis=0)

    seg_internal = None
    if seg_raw is not None:
        unexpected = set(np.unique(seg_raw).tolist()) - set(RAW_LABELS)
        if unexpected:
            raise ValueError(f"unexpected raw segmentation labels {sorted(unexpected)}")
        seg_internal = np.zeros_like(seg_raw, dtype=np.int64)
        for raw, internal in LABEL_MAP_RAW_TO_INTERNAL.items():
            seg_internal[seg_raw == raw] = internal

    crop_bbox = None
    if config.crop_to_foreground:
        union_fg = np.any(np.stack(raw_volumes, axis=0) != config.background_value, axis=0)
        if union_fg.any():
            crop_bbox = compute_foreground_bbox(union_fg, config.crop_margin_voxels)
            image = image[(slice(None),) + crop_bbox]
            if seg_internal is not None:
                seg_internal = seg_internal[crop_bbox]
    return {"image": image, "seg_internal": seg_internal, "crop_bbox": crop_bbox,
            "original_shape": raw_volumes[0].shape, "norm_stats": norm_stats}


def raw_crop_case(volumes: dict, seg_raw: np.ndarray | None, config: recipe.PreprocessingConfig = recipe.PREPROCESSING) -> dict:
    """`preprocess`, plus the raw (pre-z-score) crop it came from, for training-time degradation (L-4).

    Everything outside the crop is background in all four sequences, so padding the raw crop back to
    `original_shape` restores each raw volume exactly.
    """
    pre = preprocess(volumes, seg_raw, config)
    bbox = pre["crop_bbox"] or tuple(slice(0, n) for n in pre["original_shape"])
    raw_crop = np.stack([np.asarray(volumes[m], dtype=np.float32)[bbox] for m in MODALITY_ORDER], axis=0)
    return {**pre, "crop_bbox": bbox, "raw_crop": raw_crop}


def _normalise_raw_crop(raw_crop: np.ndarray, config: recipe.PreprocessingConfig = recipe.PREPROCESSING) -> np.ndarray:
    """The normalised crop `preprocess` gives: the crop holds every foreground voxel, so per-channel z-scores match."""
    return np.stack([foreground_zscore_normalize(ch, config.background_value)[0] for ch in raw_crop], axis=0)


# -- §9.2 patch sampling -----------------------------------------------------------

def pad_to_min_size(image: np.ndarray, seg: np.ndarray, min_size):
    """image: (C,D,H,W), seg: (D,H,W). Symmetric zero-pad any axis smaller than min_size."""
    pads = []
    for dim, m in zip(image.shape[1:], min_size):
        total = max(m - dim, 0)
        pads.append((total // 2, total - total // 2))
    if all(p == (0, 0) for p in pads):
        return image, seg
    image_p = np.pad(image, [(0, 0)] + pads, mode="constant", constant_values=0.0)
    seg_p = np.pad(seg, pads, mode="constant", constant_values=0)
    return image_p, seg_p


def sample_patch(image: np.ndarray, seg: np.ndarray, patch_size, foreground_oversample_fraction: float,
                 rng: np.random.RandomState):
    """Returns (patch_image (C,*patch_size), patch_seg (*patch_size), used_foreground_anchor: bool).

    With probability `foreground_oversample_fraction`, the patch is centered (with jitter,
    clipped to stay in-bounds) on a randomly chosen foreground voxel — guaranteeing tumor
    presence in that draw. Otherwise the patch position is fully uniform random.
    """
    image, seg = pad_to_min_size(image, seg, patch_size)
    spatial_shape = image.shape[1:]

    use_anchor = rng.rand() < foreground_oversample_fraction
    if use_anchor:
        fg_coords = np.argwhere(seg != 0)
        use_anchor = fg_coords.size > 0  # fall back to random if this (padded) volume has no foreground at all

    if use_anchor:
        center = fg_coords[rng.randint(len(fg_coords))]
        starts = []
        for c, dim, p in zip(center, spatial_shape, patch_size):
            lo, hi = max(0, c - p + 1), min(c, dim - p)
            hi = max(hi, lo)
            starts.append(rng.randint(lo, hi + 1))
    else:
        starts = [rng.randint(0, dim - p + 1) for dim, p in zip(spatial_shape, patch_size)]

    sD, sH, sW = starts
    pD, pH, pW = patch_size
    patch_image = image[:, sD:sD + pD, sH:sH + pH, sW:sW + pW]
    patch_seg = seg[sD:sD + pD, sH:sH + pH, sW:sW + pW]
    assert patch_image.shape[1:] == tuple(patch_size) and patch_seg.shape == tuple(patch_size)
    return patch_image, patch_seg, use_anchor


# -- §10 baseline augmentation (every arm) -------------------------------------------

def make_random_affine(rotation_deg_range, scale_range, sagittal_axis: int, flip: bool, rng: np.random.RandomState):
    """Rotation is confined to the plane ORTHOGONAL to the sagittal axis — i.e. never a
    rotation that would tilt the brain onto its side across the L-R axis, matching the
    PRD's 'no anterior-posterior / superior-inferior flips' anatomical constraint."""
    angle = np.deg2rad(rng.uniform(*rotation_deg_range))
    scale = rng.uniform(*scale_range)
    axes = [a for a in range(3) if a != sagittal_axis]
    R = np.eye(3)
    c, s = np.cos(angle), np.sin(angle)
    R[axes[0], axes[0]], R[axes[0], axes[1]] = c, -s
    R[axes[1], axes[0]], R[axes[1], axes[1]] = s, c
    F = np.eye(3)
    if flip:
        F[sagittal_axis, sagittal_axis] = -1.0
    return F @ (np.eye(3) * scale) @ R


def apply_joint_affine(image: np.ndarray, seg: np.ndarray, matrix: np.ndarray):
    spatial_shape = np.array(image.shape[1:])
    center = (spatial_shape - 1) / 2.0
    offset = center - matrix @ center
    out_image = np.stack([
        ndi.affine_transform(image[c], matrix, offset=offset, order=1, mode="constant", cval=0.0)
        for c in range(image.shape[0])
    ])
    out_seg = ndi.affine_transform(seg.astype(np.float32), matrix, offset=offset, order=0, mode="constant", cval=0.0)
    return out_image.astype(np.float32), np.rint(out_seg).astype(seg.dtype)


def augment_intensity_shift(channel: np.ndarray, std: float, rng: np.random.RandomState):
    return channel + rng.normal(0, std)


def augment_gamma(channel: np.ndarray, gamma_range, rng: np.random.RandomState, eps: float = 1e-7):
    """Data is already z-scored (signed, can be negative), so gamma is applied on a
    rescaled-to-[0,1] copy and mapped back — a direct power on signed values is undefined."""
    gamma = rng.uniform(*gamma_range)
    c_min, c_max = channel.min(), channel.max()
    span = max(c_max - c_min, eps)
    unit = np.clip((channel - c_min) / span, 0, 1)
    return np.power(unit, gamma) * span + c_min


def augment_gaussian_noise(channel: np.ndarray, std: float, rng: np.random.RandomState):
    return channel + rng.normal(0, std, size=channel.shape).astype(channel.dtype)


class PatchAugmenter:
    """Spatial ops share ONE affine transform across every image channel and the seg
    mask, so they can never diverge. Intensity ops are image-only, per-channel."""
    def __init__(self, aug_config: recipe.AugmentationRecipe = recipe.AUGMENTATION,
                 sagittal_axis: int = recipe.PREPROCESSING.sagittal_axis_index):
        if tuple(aug_config.allowed_flip_axes) != ("sagittal",):
            raise ValueError("the recipe flips along the sagittal axis only")
        self.cfg = aug_config
        self.sagittal_axis = sagittal_axis

    def __call__(self, image: np.ndarray, seg: np.ndarray, rng: np.random.RandomState):
        image, seg = image.copy(), seg.copy()
        do_flip = rng.rand() < self.cfg.flip_probability
        do_rotate = rng.rand() < self.cfg.rotation_probability
        do_scale = rng.rand() < self.cfg.scale_probability
        if do_flip or do_rotate or do_scale:
            angle_range = self.cfg.rotation_deg_range if do_rotate else (0.0, 0.0)
            scale_range = self.cfg.scale_range if do_scale else (1.0, 1.0)
            matrix = make_random_affine(angle_range, scale_range, self.sagittal_axis, do_flip, rng)
            image, seg = apply_joint_affine(image, seg, matrix)
        if rng.rand() < self.cfg.intensity_shift_probability:
            for c in range(image.shape[0]):
                image[c] = augment_intensity_shift(image[c], self.cfg.intensity_shift_std, rng)
        if rng.rand() < self.cfg.gamma_probability:
            for c in range(image.shape[0]):
                image[c] = augment_gamma(image[c], self.cfg.gamma_range, rng)
        if rng.rand() < self.cfg.gaussian_noise_probability:
            for c in range(image.shape[0]):
                image[c] = augment_gaussian_noise(image[c], self.cfg.gaussian_noise_std, rng)
        return image.astype(np.float32), seg.astype(np.int64)


# -- §11 cache and dataset -----------------------------------------------------------

def preprocessing_fingerprint(config: recipe.PreprocessingConfig = recipe.PREPROCESSING) -> str:
    """Notebook §11.1 `_preprocessing_fingerprint`: changes when any preprocessing field does."""
    return hashlib.sha256(json.dumps(asdict(config), sort_keys=True, default=str).encode()).hexdigest()[:12]


class PreprocessedCache:
    """Preprocessed cases on disk, keyed by case, preprocessing fingerprint and input-file hashes.

    The cache lives outside git and holds case-derived arrays, so it is read only
    through an authorised `GuardedCaseSource`; a stale entry (different fingerprint
    or input hashes) is rebuilt, never reused.
    """

    def __init__(self, cache_dir, source: GuardedCaseSource):
        self.dir = Path(cache_dir).expanduser()
        self.source = source

    def get(self, case_id: str) -> dict:
        paths = self.source.paths(case_id)  # refuses an unauthorised ID before anything is read
        cid = self.source.require_authorised(case_id)
        key = {"case_id": cid, "preprocessing": preprocessing_fingerprint(), "inputs": {s: _sha256(p) for s, p in paths.items()}}
        self.source.check_reference(cid, key["inputs"])  # CODE-4 (d): before the cache or the files are used
        path = self.dir / f"{cid}_{preprocessing_fingerprint()}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                if json.loads(str(z["key"])) == key:
                    return {"image": z["image"], "seg_internal": z["seg_internal"]}
        raw = self.source.load(cid)
        pre = preprocess(raw["volumes"], raw["seg_raw"])
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, image=pre["image"], seg_internal=pre["seg_internal"], key=np.array(json.dumps(key, sort_keys=True)))
        os.replace(tmp, path)
        return {"image": pre["image"], "seg_internal": pre["seg_internal"]}

    def get_raw_crop(self, case_id: str) -> dict:
        """As `get`, plus the raw crop for training-time degradation (L-4).

        The entry has its own file, so M0 and M1 entries are untouched. The normalised image is recomputed from the
        raw crop by the same z-score `preprocess` uses.
        """
        paths = self.source.paths(case_id)
        cid = self.source.require_authorised(case_id)
        key = {"case_id": cid, "preprocessing": preprocessing_fingerprint(), "inputs": {s: _sha256(p) for s, p in paths.items()},
               "content": "raw_crop"}
        self.source.check_reference(cid, key["inputs"])
        path = self.dir / f"{cid}_{preprocessing_fingerprint()}_rawcrop.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                if json.loads(str(z["key"])) == key:
                    bbox = tuple(slice(int(a), int(b)) for a, b in z["crop_bbox"])
                    return {"image": _normalise_raw_crop(z["raw_crop"]), "seg_internal": z["seg_internal"], "raw_crop": z["raw_crop"],
                            "crop_bbox": bbox, "original_shape": tuple(int(n) for n in z["original_shape"])}
        raw = self.source.load(cid)
        case = raw_crop_case(raw["volumes"], raw["seg_raw"])
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, raw_crop=case["raw_crop"], seg_internal=case["seg_internal"],
                 crop_bbox=np.array([[s.start, s.stop] for s in case["crop_bbox"]], dtype=np.int64),
                 original_shape=np.array(case["original_shape"], dtype=np.int64), key=np.array(json.dumps(key, sort_keys=True)))
        os.replace(tmp, path)
        return {k: case[k] for k in ("image", "seg_internal", "raw_crop", "crop_bbox", "original_shape")}


class PatchDataset(torch.utils.data.Dataset):
    """Foreground-oversampled patches for training (augmented) or patch-level validation monitoring.

    One draw per case per epoch by default (`epoch_length`), as in the legacy run.
    Never used for reported metrics: those come from `ml.eval.evaluate`.
    """

    def __init__(self, source: GuardedCaseSource, *, augment: bool, cache: PreprocessedCache | None = None,
                 patch_size=recipe.PATCH.selected_size, epoch_length: int | None = None,
                 dropout: SequenceDropout | None = None, degradation: DegradationAugmentation | None = None,
                 arm: str = "M0"):
        if source.mode not in TRAINING_MODES:
            raise ValueError("a patch dataset reads training or validation cases only")
        if (dropout is not None or degradation is not None) and not augment:
            raise ValueError("dropout and degradation augmentation are training-only (never at validation or test)")
        if degradation is not None and arm not in ("M2", "M3"):
            raise ValueError("degradation augmentation is for M2 and M3 only")
        if arm in ("M2", "M3") and augment and degradation is None:
            raise ValueError(f"{arm} trains with degradation augmentation (S10)")
        if arm in ("M1", "M3") and augment and dropout is None:
            raise ValueError(f"{arm} trains with sequence dropout")
        # refused while any S10 decision is open (UnresolvedDecision); nothing is defaulted
        self.degrader = DegradationSampler.from_augmentation(degradation, arm) if degradation is not None else None
        self.degradation = degradation
        self.last_degradation = None  # the record of the most recent sample's degradation, for logs and tests
        self.source, self.cache, self.augment = source, cache, augment
        self.patch_size = tuple(patch_size)
        self.epoch_length = epoch_length or len(source.case_ids)
        self.augmenter = PatchAugmenter() if augment else None
        self.dropout = dropout
        self.rng = np.random.RandomState(0)  # replaced at every epoch by `seed_epoch` / the worker init

    def seed_epoch(self, seed: int, epoch: int, worker_id: int = 0) -> None:
        self.rng = np.random.RandomState(worker_seed(seed, epoch, worker_id) % 2**32)

    def __len__(self):
        return self.epoch_length

    def _case(self, case_id):
        if self.degrader is not None:  # M2 and M3 degrade the raw crop (L-4)
            if self.cache is not None:
                return self.cache.get_raw_crop(case_id)
            raw = self.source.load(case_id)
            return raw_crop_case(raw["volumes"], raw["seg_raw"])
        if self.cache is not None:
            return self.cache.get(case_id)
        raw = self.source.load(case_id)
        return preprocess(raw["volumes"], raw["seg_raw"])

    def __getitem__(self, idx: int):
        case_id = self.source.case_ids[idx % len(self.source.case_ids)]
        case = self._case(case_id)
        image = case["image"]
        if self.degrader is not None:  # first, on the whole case: graded on the raw crop, structural on the channels
            image, self.last_degradation = self.degrader(case, case_id, self.rng)
        image, seg, _ = sample_patch(image, case["seg_internal"], self.patch_size,
                                     recipe.PATCH.foreground_oversample_fraction, self.rng)
        if self.augment:
            image, seg = self.augmenter(image, seg, self.rng)
        if self.dropout is not None:
            image = SequenceDropout.apply(image, self.dropout.sample(self.rng))  # last: dropped channels stay 0
        return torch.from_numpy(np.ascontiguousarray(image)).float(), torch.from_numpy(np.ascontiguousarray(seg)).long(), case_id


def _init_dataset_worker(worker_id: int, *, seed: int, epoch: int) -> None:
    _seed_worker(worker_id, seed=seed, epoch=epoch)
    info = torch.utils.data.get_worker_info()
    if info is not None:
        info.dataset.seed_epoch(seed, epoch, worker_id)


def make_loader(dataset: PatchDataset, *, seed: int, epoch: int, shuffle: bool, batch_size: int = recipe.OPTIM.batch_size,
                num_workers: int = 0) -> torch.utils.data.DataLoader:
    """One loader per epoch, so every epoch (and every worker) gets its own seeded stream."""
    import functools

    dataset.seed_epoch(seed, epoch, 0)
    generator = torch.Generator().manual_seed(worker_seed(seed, epoch, 0))
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                                       generator=generator, drop_last=shuffle,
                                       worker_init_fn=functools.partial(_init_dataset_worker, seed=seed, epoch=epoch))
