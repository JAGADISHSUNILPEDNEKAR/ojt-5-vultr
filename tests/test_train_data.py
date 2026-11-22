"""Guarded case access, preprocessing, patches, augmentation, dropout and cache (synthetic NIfTI cases)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ml.eval import runs
from ml.train import data as d
from ml.train.sampler import DegradationAugmentation, SequenceDropout, UnresolvedDecision
from tests._synthetic import SYN_LOCKED, SYN_TRAIN, SYN_VAL, synthetic_root, syn_locked, write_case  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


def _source(root, ids, locked, log, mode="training"):
    return d.GuardedCaseSource(root, ids, mode=mode, purpose=f"unit test ({mode})", log_path=log, locked=locked)


def _reference():
    spec = importlib.util.spec_from_file_location("notebook_reference", REPO / "backend" / "scripts" / "notebook_reference.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["notebook_reference"] = module
    spec.loader.exec_module(module)
    return module


# -- access ------------------------------------------------------------------------

def test_the_guard_runs_before_any_read_and_refuses_the_locked_list(syn_locked, tmp_path):
    log = tmp_path / "access.jsonl"
    # the hold-out case files do not even exist: a refusal (not FileNotFoundError) proves nothing was read
    with pytest.raises(runs.AccessDenied, match="locked"):
        _source(tmp_path / "nowhere", SYN_TRAIN + SYN_LOCKED[:1], syn_locked, log)
    entry = json.loads(log.read_text().splitlines()[-1])
    assert entry["decision"] == "refused" and "BraTS2021" not in log.read_text()
    with pytest.raises(ValueError, match="never takes an approval reference"):
        d.GuardedCaseSource(tmp_path, SYN_TRAIN, mode="training", purpose="t", log_path=log, locked=syn_locked,
                            approval_ref="prereg-frozen-v1")


def test_a_source_reads_only_the_cases_it_was_authorised_for(synthetic_root, syn_locked, tmp_path):
    src = _source(synthetic_root, SYN_TRAIN, syn_locked, tmp_path / "log.jsonl")
    case = src.load(SYN_TRAIN[0])
    assert set(case["volumes"]) == set(d.MODALITY_ORDER) and case["spacing"] == (1.0, 1.0, 1.0)
    with pytest.raises(runs.AccessDenied):
        src.load(SYN_VAL[0])  # exists on disk, but not authorised for this source


# -- preprocessing (parity with the independent transcription) -------------------------

def test_preprocessing_matches_the_independent_notebook_transcription(synthetic_root, syn_locked, tmp_path):
    ref = _reference()
    src = _source(synthetic_root, SYN_TRAIN, syn_locked, tmp_path / "log.jsonl")
    raw = src.load(SYN_TRAIN[0])
    ours = d.preprocess(raw["volumes"], raw["seg_raw"])
    paths = src.paths(SYN_TRAIN[0])
    theirs = ref.load_and_preprocess_case({f"{s}_path": paths[s] for s in (*d.MODALITY_ORDER, "seg")}, ref.make_config())
    assert np.array_equal(ours["image"], theirs["image"]) and np.array_equal(ours["seg_internal"], theirs["seg_internal"])
    assert ours["crop_bbox"] == theirs["crop_bbox"] and ours["norm_stats"] == theirs["norm_stats"]
    assert set(np.unique(ours["seg_internal"])) <= {0, 1, 2, 3}


# -- patches and augmentation ------------------------------------------------------

def test_patch_sampling_oversamples_foreground_at_the_recipe_rate():
    rs = np.random.RandomState(0)
    image = np.zeros((4, 40, 40, 40), np.float32)
    seg = np.zeros((40, 40, 40), np.int64)
    seg[2:5, 2:5, 2:5] = 3
    anchors = [d.sample_patch(image, seg, (16, 16, 16), 0.66, rs)[2] for _ in range(3000)]
    assert np.mean(anchors) == pytest.approx(0.66, abs=0.03)
    small = d.sample_patch(image[:, :8], seg[:8], (16, 16, 16), 0.66, rs)  # padded up to the patch size
    assert small[0].shape == (4, 16, 16, 16)


def test_augmenter_flips_along_the_sagittal_axis_only_and_is_seeded():
    from dataclasses import replace

    from ml.train import recipe

    flip_only = replace(recipe.AUGMENTATION, flip_probability=1.0, rotation_probability=0.0, scale_probability=0.0,
                        intensity_shift_probability=0.0, gamma_probability=0.0, gaussian_noise_probability=0.0)
    rs = np.random.RandomState(1)
    image = rs.rand(4, 10, 12, 14).astype(np.float32)
    seg = (rs.rand(10, 12, 14) > 0.7).astype(np.int64)
    out_image, out_seg = d.PatchAugmenter(flip_only, sagittal_axis=0)(image, seg, np.random.RandomState(0))
    assert np.allclose(out_image, image[:, ::-1]) and np.array_equal(out_seg, seg[::-1])
    a = d.PatchAugmenter()(image, seg, np.random.RandomState(5))
    b = d.PatchAugmenter()(image, seg, np.random.RandomState(5))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


# -- dataset, arms and seeding -----------------------------------------------------

def test_dataset_streams_are_seeded_per_epoch_and_dropout_zeroes_whole_channels(synthetic_root, syn_locked, tmp_path):
    src = _source(synthetic_root, SYN_TRAIN, syn_locked, tmp_path / "log.jsonl")
    ds = d.PatchDataset(src, augment=True, patch_size=(16, 16, 16), dropout=SequenceDropout(0.5), arm="M1")
    batches = lambda epoch: [b for b in d.make_loader(ds, seed=3, epoch=epoch, shuffle=True)]
    first, again, other = batches(0), batches(0), batches(1)
    assert all(torch.equal(x[0], y[0]) and x[2] == y[2] for x, y in zip(first, again))
    assert not all(torch.equal(x[0], y[0]) for x, y in zip(first, other))
    image = first[0][0][0]
    assert image.shape == (4, 16, 16, 16) and first[0][1].shape == (1, 16, 16, 16)
    zeroed = [c for c in range(4) if not image[c].any()]
    assert len(zeroed) < 4  # never all four


def test_arm_rules_dropout_only_in_training_and_degradation_blocked(synthetic_root, syn_locked, tmp_path):
    train = _source(synthetic_root, SYN_TRAIN, syn_locked, tmp_path / "log.jsonl")
    val = _source(synthetic_root, SYN_VAL, syn_locked, tmp_path / "log.jsonl", mode="validation")
    with pytest.raises(ValueError, match="training-only"):
        d.PatchDataset(val, augment=False, dropout=SequenceDropout(0.2), arm="M1")
    with pytest.raises(ValueError, match="trains with sequence dropout"):
        d.PatchDataset(train, augment=True, arm="M1")
    for arm in ("M2", "M3"):
        with pytest.raises(ValueError, match="trains with degradation augmentation .S10."):
            d.PatchDataset(train, augment=True, arm=arm, dropout=SequenceDropout(0.2) if arm == "M3" else None)
    with pytest.raises(UnresolvedDecision, match="randomness is not specified"):  # a setting the register states must still be given
        d.PatchDataset(train, augment=True, degradation=DegradationAugmentation(graded_probability=0.5), arm="M2")
    d.PatchDataset(train, augment=True, degradation=DegradationAugmentation.from_protocol("M2"), arm="M2")  # G1-M3: the registered settings build
    with pytest.raises(ValueError, match="M2 and M3 only"):
        d.PatchDataset(train, augment=True, degradation=DegradationAugmentation(graded_probability=0.5), arm="M0")


# -- cache -------------------------------------------------------------------------

def test_cache_reuses_valid_entries_and_rebuilds_stale_ones(synthetic_root, syn_locked, tmp_path, monkeypatch):
    src = _source(synthetic_root, SYN_TRAIN, syn_locked, tmp_path / "log.jsonl")
    cache = d.PreprocessedCache(tmp_path / "cache", src)
    built = cache.get(SYN_TRAIN[0])
    loads = []
    real_load = src.load
    monkeypatch.setattr(src, "load", lambda cid, **kw: loads.append(cid) or real_load(cid, **kw))
    hit = cache.get(SYN_TRAIN[0])
    assert loads == [] and np.array_equal(hit["image"], built["image"])  # served from the cache
    write_case(synthetic_root, SYN_TRAIN[0], seed=99)  # inputs change: the entry is stale
    cache.get(SYN_TRAIN[0])
    assert loads == [SYN_TRAIN[0]]
    with pytest.raises(runs.AccessDenied):
        cache.get(SYN_VAL[0])
