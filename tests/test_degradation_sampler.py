"""M2/M3 training-time degradation sampler (L-4). Synthetic volumes only; no training, nothing approved.

The central property: a graded degradation drawn in training reproduces the test-time path,
`preprocess(apply_condition(raw))`, bit for bit, starting from the cached raw crop.
"""

import numpy as np
import pytest
import torch

from ml.augment import degrade
from ml.eval import protocol
from ml.train import data as d
from ml.train import degradation_sampler as ds
from ml.train import sampler as sm
from ml.train import trainer
from ml.train.config import RunConfig
from ml.train.recipe import ModelConfig
from ml.train.sampler import DegradationAugmentation, SequenceDropout, UnresolvedDecision
from tests._synthetic import SYN_TRAIN, syn_locked, write_case  # noqa: F401

SHAPE = (52, 56, 48)  # axis 1 divisible by the ghosting period (4); a zero border, so the crop is strictly smaller
GRADED = [ds.graded_condition_id(f, s, lv) for f in ds.GRADED_FAMILIES for s in ds.SEQUENCES for lv in ds.GRADED_LEVELS]
PATCH = (16, 16, 16)


def _volumes(seed=0, shape=SHAPE, extra_t1ce=False):
    """Four raw sequences sharing one brain mask (two-valued, with a tumour), surrounded by zero border."""
    rs = np.random.RandomState(seed)
    grid = np.ogrid[tuple(slice(0, n) for n in shape)]
    brain = sum(((g - n / 2) / (n / 2 - 10)) ** 2 for g, n in zip(grid, shape)) <= 1
    tumour = sum(((g - n / 2 - 2) / 5) ** 2 for g, n in zip(grid, shape)) <= 1
    vols = {}
    for i, seq in enumerate(ds.SEQUENCES):
        v = np.where(brain, np.where(rs.rand(*shape) < 0.5, 100.0 + 20 * i, 300.0 + 20 * i), 0.0).astype(np.float32)
        v[tumour & brain] += 150.0
        vols[seq] = v
    if extra_t1ce:  # t1ce alone has foreground at the edge: the union crop then depends on t1ce
        vols["t1ce"][2:4, 2:4, 2:4] = 77.0
    seg = np.where(tumour & brain, 4, 0).astype(np.uint8)
    return vols, seg


def _sampler(arm="M3", rule="exclusive", seed_rule="case_condition", p=0.5, q=3 / 32):
    return ds.DegradationSampler(arm=arm, graded_probability=p, structural_probability=q if arm == "M3" else None,
                                 combination_rule=rule if arm == "M3" else None, seed_rule=seed_rule)


def _strict_crop(case, shape=SHAPE):
    return all(s.start > 0 and s.stop < n for s, n in zip(case["crop_bbox"], shape))


# -- the test-time path, exactly ------------------------------------------------------------

def test_every_graded_condition_reproduces_the_test_time_path_bit_for_bit():
    vols, seg = _volumes()
    case = d.raw_crop_case(vols, seg)
    assert _strict_crop(case) and case["raw_crop"].shape == (4, *case["image"].shape[1:])
    sampler = _sampler(seed_rule="case_condition")
    for cid in GRADED:
        image, record = sampler.apply(case, "case-x", ds.Plan(cid, None, None))
        expected = d.preprocess(degrade.apply_condition(vols, cid, "case-x")[0], seg)["image"]
        assert image.dtype == np.float32 and np.array_equal(image, expected), cid
        if cid.startswith(("noise", "bias")):
            assert record["seed"] == degrade.derive_seed("case-x", cid)
        changed = [i for i in range(4) if not np.array_equal(image[i], case["image"][i])]
        assert changed == [ds.SEQUENCES.index(protocol.CONDITIONS_BY_ID[cid].sequence)] or cid.startswith(("blur", "ghost")) and not changed, cid


def test_sample_stream_seeding_is_reproducible_and_gives_fresh_realisations():
    vols, seg = _volumes(1)
    case = d.raw_crop_case(vols, seg)
    sampler = _sampler(seed_rule="sample_stream")
    cid = "noise__t2__l2"
    a, rec_a = sampler.apply(case, "case-x", ds.Plan(cid, None, 11))
    b, _ = sampler.apply(case, "case-x", ds.Plan(cid, None, 11))
    c, _ = sampler.apply(case, "case-x", ds.Plan(cid, None, 12))
    assert np.array_equal(a, b) and not np.array_equal(a, c) and rec_a["seed"] == 11
    expected = d.preprocess(degrade.apply_condition(vols, cid, "case-x", rng=np.random.default_rng(11))[0], seg)["image"]
    assert np.array_equal(a, expected)


def test_structural_conditions_reproduce_the_test_time_path():
    vols, seg = _volumes(2)
    case = d.raw_crop_case(vols, seg)
    for cid in ds.STRUCTURAL_CONDITIONS:
        expected = d.preprocess(degrade.apply_condition(vols, cid, "case-x")[0], seg)["image"]
        assert np.array_equal(ds.apply_structural(case["image"], cid), expected), cid
        image, record = _sampler().apply(case, "case-x", ds.Plan(None, cid, None))
        assert np.array_equal(image, expected) and record["structural"] == cid and record["graded"] is None


def test_contrast_absent_can_crop_differently_at_test_time_but_the_shared_voxels_agree():
    vols, seg = _volumes(3, extra_t1ce=True)
    case = d.raw_crop_case(vols, seg)  # training: the union crop includes t1ce's extra voxels
    test_time = d.preprocess(degrade.apply_condition(vols, "contrast_absent__t1ce", "case-x")[0], seg)
    assert test_time["crop_bbox"] != case["crop_bbox"]  # at test time t1ce is replaced, so the union is smaller
    trained = ds.apply_structural(case["image"], "contrast_absent__t1ce")
    full = np.zeros((4, *SHAPE), np.float32)
    full[(slice(None),) + case["crop_bbox"]] = trained
    assert np.array_equal(full[(slice(None),) + test_time["crop_bbox"]], test_time["image"])


def test_apply_condition_is_unchanged_by_default_and_uses_a_supplied_generator():
    vols, _ = _volumes(4)
    for cid in ("noise__t1__l1", "bias__flair__l3"):
        default, rec = degrade.apply_condition(vols, cid, "c")
        same, rec_same = degrade.apply_condition(vols, cid, "c", rng=np.random.default_rng(degrade.derive_seed("c", cid)))
        assert all(np.array_equal(default[s], same[s]) for s in default)
        assert rec["seed"] == degrade.derive_seed("c", cid) and "rng" not in rec
        assert rec_same["seed"] is None and rec_same["rng"] == "supplied"
    for cid in ("blur__t2__l2", "ghost__t1ce__l1"):  # deterministic families ignore the generator
        a, _ = degrade.apply_condition(vols, cid, "c")
        b, _ = degrade.apply_condition(vols, cid, "c", rng=np.random.default_rng(5))
        assert all(np.array_equal(a[s], b[s]) for s in a)


# -- plans ------------------------------------------------------------------------------

def _plans(sampler, n, seed=0):
    rng = np.random.RandomState(seed)
    return [sampler.draw(rng) for _ in range(n)]


def _within(observed, n, p, z=4.5):
    return abs(observed - n * p) <= z * np.sqrt(n * p * (1 - p)) + 1


def test_exclusive_plans_follow_the_probabilities_and_never_combine():
    n, p, q = 40_000, 0.5, 3 / 32
    plans = _plans(_sampler(rule="exclusive", seed_rule="sample_stream", p=p, q=q), n)
    graded = [x for x in plans if x.graded]
    structural = [x for x in plans if x.structural]
    assert not any(x.graded and x.structural for x in plans)
    assert _within(len(graded), n, p) and _within(len(structural), n, q) and _within(n - len(graded) - len(structural), n, 1 - p - q)
    for i, values in ((0, ds.GRADED_FAMILIES), (1, ds.SEQUENCES)):
        for v in values:
            assert _within(sum(x.graded.split("__")[i] == v for x in graded), len(graded), 1 / len(values)), v
    for lv in ds.GRADED_LEVELS:
        assert _within(sum(x.graded.endswith(f"__l{lv}") for x in graded), len(graded), 1 / 3)
    for cid in ds.STRUCTURAL_CONDITIONS:
        assert _within(sum(x.structural == cid for x in structural), len(structural), 1 / 3)
    assert all(isinstance(x.seed, int) and 0 <= x.seed < 2**63 for x in graded)
    assert all(x.seed is None for x in plans if not x.graded)


def test_independent_plans_can_combine_and_m2_never_draws_structural():
    n, p, q = 40_000, 0.5, 3 / 32
    plans = _plans(_sampler(rule="independent", p=p, q=q), n, seed=1)
    assert _within(sum(bool(x.graded and x.structural) for x in plans), n, p * q)
    assert _within(sum(bool(x.structural) for x in plans), n, q)
    m2 = _plans(_sampler(arm="M2", p=p), n, seed=2)
    assert not any(x.structural for x in m2) and _within(sum(bool(x.graded) for x in m2), n, p)
    assert all(x.seed is None for x in plans)  # case_condition: the seed is derived from the case, not drawn


def test_plans_are_reproducible_from_the_worker_seed():
    s = _sampler(seed_rule="sample_stream")
    assert _plans(s, 200, seed=7) == _plans(s, 200, seed=7) != _plans(s, 200, seed=8)


# -- nothing defaulted ----------------------------------------------------------------------

def test_every_setting_is_explicit_and_invalid_settings_are_refused():
    with pytest.raises(TypeError):
        ds.DegradationSampler(arm="M3", graded_probability=0.5, structural_probability=0.1, combination_rule="exclusive")
    bad = [
        dict(arm="M0", graded_probability=0.5, structural_probability=None, combination_rule=None, seed_rule="sample_stream"),
        dict(arm="M2", graded_probability=0.5, structural_probability=0.1, combination_rule=None, seed_rule="sample_stream"),
        dict(arm="M2", graded_probability=0.5, structural_probability=None, combination_rule="exclusive", seed_rule="sample_stream"),
        dict(arm="M3", graded_probability=0.5, structural_probability=0.1, combination_rule=None, seed_rule="sample_stream"),
        dict(arm="M3", graded_probability=0.5, structural_probability=None, combination_rule="exclusive", seed_rule="sample_stream"),
        dict(arm="M3", graded_probability=0.0, structural_probability=0.1, combination_rule="exclusive", seed_rule="sample_stream"),
        dict(arm="M3", graded_probability=1.5, structural_probability=0.1, combination_rule="exclusive", seed_rule="sample_stream"),
        dict(arm="M3", graded_probability=0.95, structural_probability=0.1, combination_rule="exclusive", seed_rule="sample_stream"),
        dict(arm="M3", graded_probability=0.5, structural_probability=0.1, combination_rule="mixed", seed_rule="sample_stream"),
        dict(arm="M3", graded_probability=0.5, structural_probability=0.1, combination_rule="exclusive", seed_rule="fixed"),
        dict(arm="M3", graded_probability=True, structural_probability=0.1, combination_rule="exclusive", seed_rule="sample_stream"),
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            ds.DegradationSampler(**kw)
    ds.DegradationSampler(arm="M3", graded_probability=0.95, structural_probability=0.1, combination_rule="independent",
                          seed_rule="sample_stream")  # independent draws may exceed 1 together


def test_the_gate_opens_only_for_the_registered_settings():
    m2 = DegradationAugmentation(0.5, None, None, "sample_stream")
    m3 = DegradationAugmentation(0.5, 3 / 32, "exclusive", "sample_stream")
    assert m2.blockers("M2") == [] and m3.blockers("M3") == []  # OA-54 to OA-57, entered under G1-M3
    for other, expected in ((DegradationAugmentation(0.5, 0.1, "exclusive", "sample_stream"), "differs from the register"),
                            (DegradationAugmentation(0.5, 3 / 32, "independent", "sample_stream"), "degradation_combination_rule in the register is 'exclusive', not 'independent'"),
                            (DegradationAugmentation(0.5, 3 / 32, "exclusive", "case_condition"), "degradation_training_seed_rule in the register is 'sample_stream', not 'case_condition'"),
                            (DegradationAugmentation(0.25, 3 / 32, "exclusive", "sample_stream"), "differs from the register's degradation_aug_probability")):
        assert any(expected in b for b in other.blockers("M3")), expected
        with pytest.raises(UnresolvedDecision):
            ds.DegradationSampler.from_augmentation(other, "M3")
    assert DegradationAugmentation().blockers("M0") == DegradationAugmentation().blockers("M1") == []
    ds.DegradationSampler.from_augmentation(m3, "M3")  # the registered settings build
    for bad in (dict(graded_probability=0.0), dict(graded_probability=2), dict(swap_contrast_absent_probability=1.0),
                dict(combination_rule="mixed"), dict(training_seed_rule="fixed"),
                dict(graded_probability=0.95, swap_contrast_absent_probability=0.1, combination_rule="exclusive")):
        with pytest.raises(ValueError):
            DegradationAugmentation(**bad)


def _approve(monkeypatch, *, p_text="per training sample of M2 and M3, with probability 0.5 apply exactly one graded degradation",
             q=3 / 32, rule="exclusive", seed_rule="sample_stream"):
    """A simulated register in which every S10 decision is approved with the given values (tests only)."""
    values = {"degradation_aug_probability": p_text, "m3_swap_contrast_absent_aug_probability": q,
              sm.COMBINATION_RULE_KEY: rule, sm.TRAINING_SEED_RULE_KEY: seed_rule}
    monkeypatch.setattr(sm.protocol, "PARAMS_BY_KEY", {**protocol.PARAMS_BY_KEY, **{k: object() for k in values}})
    monkeypatch.setattr(sm.protocol, "review_status", lambda k: "APPROVED" if k in values else protocol.review_status(k))
    monkeypatch.setattr(sm.protocol, "param", lambda k: values[k] if k in values else protocol.param(k))


def test_the_gate_opens_only_when_every_value_matches_the_register(monkeypatch):
    m3 = DegradationAugmentation(0.5, 3 / 32, "exclusive", "sample_stream")
    _approve(monkeypatch)
    assert m3.blockers("M3") == [] and DegradationAugmentation(0.5, None, None, "sample_stream").blockers("M2") == []
    assert ds.DegradationSampler.from_augmentation(m3, "M3").describe()["combination_rule"] == "exclusive"
    assert "differs from the register's degradation_aug_probability" in " ".join(DegradationAugmentation(0.25, 3 / 32, "exclusive", "sample_stream").blockers("M3"))
    assert "differs from the register (S10)" in " ".join(DegradationAugmentation(0.5, 0.1, "exclusive", "sample_stream").blockers("M3"))
    assert "is 'exclusive', not 'independent'" in " ".join(DegradationAugmentation(0.5, 3 / 32, "independent", "sample_stream").blockers("M3"))
    assert "is 'sample_stream', not 'case_condition'" in " ".join(DegradationAugmentation(0.5, 3 / 32, "exclusive", "case_condition").blockers("M3"))
    assert "takes no combination rule" in " ".join(DegradationAugmentation(0.5, None, "exclusive", "sample_stream").blockers("M2"))


# -- contract ---------------------------------------------------------------------------

def test_a_degradation_that_breaks_the_contract_is_refused(monkeypatch):
    vols, seg = _volumes(5)
    case = d.raw_crop_case(vols, seg)
    real = degrade.apply_condition

    def leaks_outside(volumes, cid, case_id, *, rng=None):
        out, rec = real(volumes, cid, case_id, rng=rng)
        out["t1"][0, 0, 0] = 5.0
        return out, rec

    def changes_mask(volumes, cid, case_id, *, rng=None):
        out, rec = real(volumes, cid, case_id, rng=rng)
        bbox = case["crop_bbox"]
        inner = tuple(slice(s.start, s.start + 1) for s in bbox)
        out["t1"][inner] = 9.0  # a background voxel inside the crop becomes brain
        return out, rec

    for fake, message in ((leaks_outside, "outside the crop"), (changes_mask, "brain mask")):
        monkeypatch.setattr(ds.degrade, "apply_condition", fake)
        with pytest.raises(ds.DegradationContractError, match=message):
            _sampler().apply(case, "case-x", ds.Plan("noise__t1__l1", None, None))


# -- the dataset --------------------------------------------------------------------------

@pytest.fixture
def padded_root(tmp_path):
    """Synthetic cases on disk with a zero border, so the training crop is strictly smaller than the volume."""
    import nibabel as nib

    root = tmp_path / "data"
    for k, cid in enumerate(SYN_TRAIN):
        case_dir = write_case(root, cid, seed=k)
        for f in case_dir.glob("*.nii.gz"):
            img = nib.load(f)
            nib.save(nib.Nifti1Image(np.pad(np.asarray(img.dataobj), 8), img.affine), f)
    return root


def _train_source(root, locked, log):
    return d.GuardedCaseSource(root, SYN_TRAIN, mode="training", purpose="unit test (L-4)", log_path=log, locked=locked)


def _items(ds_, n, seed=3, epoch=0):
    ds_.seed_epoch(seed, epoch)
    out = []
    for i in range(n):
        image, seg, cid = ds_[i]
        out.append((image, seg, cid, ds_.last_degradation))
    return out


def test_m3_dataset_applies_plans_before_patching_and_dropout_last(padded_root, syn_locked, tmp_path, monkeypatch):
    monkeypatch.setattr(DegradationAugmentation, "require_resolved", lambda self, arm: None)  # approval simulated
    aug = DegradationAugmentation(0.5, 3 / 32, "exclusive", "sample_stream")
    train = _train_source(padded_root, syn_locked, tmp_path / "log.jsonl")
    m3 = d.PatchDataset(train, augment=True, arm="M3", dropout=SequenceDropout(0.2), degradation=aug, patch_size=PATCH)
    items = _items(m3, 60)
    records = [r for *_, r in items]
    assert {(r["graded"] is not None, r["structural"] is not None) for r in records} == {(True, False), (False, True), (False, False)}
    for image, seg, cid, record in items:
        assert image.shape == (4, *PATCH) and seg.shape == PATCH
        zeroed = [c for c in range(4) if not image[c].any()]
        assert len(zeroed) < 4  # dropout last: whole channels, never all four
    again = _items(m3, 60)
    assert all(torch.equal(a[0], b[0]) and a[3] == b[3] for a, b in zip(items, again))  # seeded per epoch
    assert any(not torch.equal(a[0], b[0]) for a, b in zip(items, _items(m3, 60, epoch=1)))


def test_the_raw_crop_cache_matches_the_uncached_path_and_leaves_m0_entries_alone(padded_root, syn_locked, tmp_path, monkeypatch):
    monkeypatch.setattr(DegradationAugmentation, "require_resolved", lambda self, arm: None)
    aug = DegradationAugmentation(0.5, None, None, "case_condition")
    train = _train_source(padded_root, syn_locked, tmp_path / "log.jsonl")
    cache = d.PreprocessedCache(tmp_path / "cache", train)
    cached = d.PatchDataset(train, augment=True, arm="M2", degradation=aug, cache=cache, patch_size=PATCH)
    plain = d.PatchDataset(train, augment=True, arm="M2", degradation=aug, patch_size=PATCH)
    a, b = _items(cached, 6), _items(plain, 6)
    assert all(torch.equal(x[0], y[0]) and x[3] == y[3] for x, y in zip(a, b))
    assert all(p.name.endswith("_rawcrop.npz") for p in (tmp_path / "cache").iterdir())
    c1 = cache.get_raw_crop(SYN_TRAIN[0])  # from the file now
    full = cache.get(SYN_TRAIN[0])  # the M0/M1 entry, built separately
    assert np.array_equal(c1["image"], full["image"]) and np.array_equal(c1["seg_internal"], full["seg_internal"])
    assert sum(not p.name.endswith("_rawcrop.npz") for p in (tmp_path / "cache").iterdir()) == 1


def test_m0_and_m1_datasets_draw_exactly_as_before(padded_root, syn_locked, tmp_path):
    train = _train_source(padded_root, syn_locked, tmp_path / "log.jsonl")
    m1 = d.PatchDataset(train, augment=True, arm="M1", dropout=SequenceDropout(0.2), patch_size=PATCH)
    assert m1.degrader is None and m1.degradation is None
    m1.seed_epoch(4, 0)
    got = m1[0]
    rng = np.random.RandomState(__import__("ml.train.runtime", fromlist=["worker_seed"]).worker_seed(4, 0, 0) % 2**32)
    case = d.preprocess(train.load(SYN_TRAIN[0])["volumes"], train.load(SYN_TRAIN[0])["seg_raw"])
    image, seg, _ = d.sample_patch(case["image"], case["seg_internal"], PATCH, d.recipe.PATCH.foreground_oversample_fraction, rng)
    image, seg = m1.augmenter(image, seg, rng)
    image = SequenceDropout.apply(image, SequenceDropout(0.2).sample(rng))
    assert torch.equal(got[0], torch.from_numpy(np.ascontiguousarray(image)).float()) and m1.last_degradation is None


def test_the_trainer_refuses_a_dataset_whose_degradation_differs_from_the_configuration(padded_root, syn_locked, tmp_path, monkeypatch):
    monkeypatch.setattr(DegradationAugmentation, "require_resolved", lambda self, arm: None)
    train = _train_source(padded_root, syn_locked, tmp_path / "log.jsonl")
    ds_m2 = d.PatchDataset(train, augment=True, arm="M2", degradation=DegradationAugmentation(0.5, None, None, "sample_stream"),
                           patch_size=PATCH)
    config = RunConfig("M2", 0, "development", epochs=1, degradation=DegradationAugmentation(0.5, None, None, "case_condition"))
    with pytest.raises(trainer.TrainingError, match="degradation augmentation does not match"):
        trainer.train(config, run_dir=tmp_path / "run", train_dataset=ds_m2, model_config=ModelConfig(base_channels=2, max_channels=4, num_stages=2))
    assert not (tmp_path / "run").exists()


def test_a_dataset_item_is_the_documented_composition_in_order(padded_root, syn_locked, tmp_path, monkeypatch):
    """degrade the whole case first, then sample the patch, then the baseline augmentation (no dropout for M2)."""
    from ml.train.runtime import worker_seed

    monkeypatch.setattr(DegradationAugmentation, "require_resolved", lambda self, arm: None)
    aug = DegradationAugmentation(1.0, None, None, "case_condition")  # p = 1: every sample is degraded
    train = _train_source(padded_root, syn_locked, tmp_path / "log.jsonl")
    m2 = d.PatchDataset(train, augment=True, arm="M2", degradation=aug, patch_size=PATCH)
    m2.seed_epoch(9, 0)
    got_image, got_seg, cid = m2[0]
    rng = np.random.RandomState(worker_seed(9, 0, 0) % 2**32)
    raw = train.load(cid)
    case = d.raw_crop_case(raw["volumes"], raw["seg_raw"])
    sampler = ds.DegradationSampler(arm="M2", graded_probability=1.0, structural_probability=None, combination_rule=None,
                                    seed_rule="case_condition")
    image, record = sampler(case, cid, rng)
    assert record == m2.last_degradation and record["graded"] is not None
    assert not np.array_equal(image, case["image"]) or record["graded"].startswith(("blur", "ghost"))
    image, seg, _ = d.sample_patch(image, case["seg_internal"], PATCH, d.recipe.PATCH.foreground_oversample_fraction, rng)
    image, seg = m2.augmenter(image, seg, rng)
    assert torch.equal(got_image, torch.from_numpy(np.ascontiguousarray(image)).float())
    assert torch.equal(got_seg, torch.from_numpy(np.ascontiguousarray(seg)).long())
