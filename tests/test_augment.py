"""Degradation primitives: invariants, closed forms, determinism (RRD DG-04 to DG-07)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from ml.augment import calibration, degrade
from ml.eval import protocol


def _brain(shape=(24, 24, 20), seed=0):
    """Synthetic 'sequence': positive intensities inside an ellipsoid, exact zeros outside."""
    rng = np.random.default_rng(seed)
    grid = np.meshgrid(*[np.linspace(-1, 1, s) for s in shape], indexing="ij")
    inside = sum(g**2 for g in grid) < 0.7
    vol = np.zeros(shape, np.float32)
    vol[inside] = rng.uniform(100, 1000, inside.sum())
    return vol


INTENSITY_FAMILIES = {
    "gaussian": lambda v, rng: degrade.gaussian_noise(v, 0.2, rng),
    "rician": lambda v, rng: degrade.rician_noise(v, 0.2, rng),
    "low_res": lambda v, rng: degrade.low_resolution(v, 3, axis=2),
    "bias": lambda v, rng: degrade.bias_field(v, 0.8, rng),
    "ghost": lambda v, rng: degrade.ghosting(v, 0.7, 4, axis=1),
}


@pytest.mark.parametrize("name", sorted(INTENSITY_FAMILIES))
def test_background_grid_and_foreground_preserved(name):
    vol = _brain()
    out, nudged = INTENSITY_FAMILIES[name](vol, np.random.default_rng(1))
    assert out.shape == vol.shape and out.dtype == np.float32
    assert np.all(out[vol == 0] == 0), "background must stay exactly 0"
    assert np.array_equal(out != 0, vol != 0), "the non-zero (normalisation) set must not change"
    assert np.all(np.isfinite(out)) and nudged >= 0


@pytest.mark.parametrize("name", ["gaussian", "rician", "bias"])
def test_seeded_families_are_deterministic(name):
    vol = _brain()
    a, _ = INTENSITY_FAMILIES[name](vol, np.random.default_rng(7))
    b, _ = INTENSITY_FAMILIES[name](vol, np.random.default_rng(7))
    c, _ = INTENSITY_FAMILIES[name](vol, np.random.default_rng(8))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_seed_derivation_is_stable_and_distinct():
    s = degrade.derive_seed("BraTS2021_00003", "noise__t1ce__l3")
    assert s == degrade.derive_seed("BraTS2021_00003", "noise__t1ce__l3")
    assert s != degrade.derive_seed("BraTS2021_00003", "noise__t1ce__l2")
    assert s != degrade.derive_seed("BraTS2021_00005", "noise__t1ce__l3")
    assert 0 <= s < 2**64


def test_gaussian_noise_sigma_is_relative_to_brain_sd():
    vol = _brain(shape=(40, 40, 40))
    out, _ = degrade.gaussian_noise(vol, 0.1, np.random.default_rng(3))
    mask = vol != 0
    measured = np.std((out - vol)[mask].astype(np.float64))
    assert measured == pytest.approx(0.1 * vol[mask].std(), rel=0.03)


def test_exact_zero_inside_brain_is_nudged_not_dropped():
    vol = np.zeros((4, 4, 4), np.float32)
    vol[1:3, 1:3, 1:3] = 5.0
    out, nudged = degrade._finalize(np.where(vol != 0, 0.0, 0.0), vol != 0)  # every brain voxel lands on 0
    assert nudged == 8 and np.all(out[vol != 0] > 0)


def test_low_resolution_factor_one_is_identity_and_constant_brain_stays_constant():
    vol = _brain()
    out, _ = degrade.low_resolution(vol, 1)
    assert np.allclose(out, vol)
    flat = np.where(vol != 0, 500.0, 0.0).astype(np.float32)
    out, _ = degrade.low_resolution(flat, 4, axis=2)
    assert np.allclose(out[flat != 0], 500.0), "masked averaging must not darken edge slices"


def test_low_resolution_averages_along_the_slice_axis_only():
    vol = np.ones((6, 6, 12), np.float32)
    vol[:, :, 5] = 13.0  # one bright slice
    out, _ = degrade.low_resolution(vol, 3, axis=2)
    assert np.allclose(out[:, :, 4], out[:, :, 4][0, 0])  # in-plane uniform
    assert out[:, :, 5].max() < 13.0 and out[:, :, 3].min() > 1.0  # spread across the block
    assert np.allclose(out[:, :, 0], 1.0)  # far from the bright slice


def test_bias_field_peak_to_peak_equals_swing():
    vol = _brain(shape=(30, 30, 30))
    out, _ = degrade.bias_field(vol, 0.5, np.random.default_rng(2))
    mask = vol != 0
    ratio = out[mask].astype(np.float64) / vol[mask]
    assert ratio.max() - ratio.min() == pytest.approx(0.5, abs=1e-4)
    assert ratio.min() >= 0.75 - 1e-4 and ratio.max() <= 1.25 + 1e-4
    with pytest.raises(ValueError):
        degrade.bias_field(vol, 2.0, np.random.default_rng(0))


def test_ghosting_matches_closed_form():
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 1, (5, 24, 3))
    a, g, n = 0.6, 4, 24
    expected = x - (a / g) * sum(np.roll(x, j * n // g, axis=1) for j in range(g)) + a * x.mean(axis=1, keepdims=True)
    assert np.allclose(degrade.ghosting_kspace(x, a, g, axis=1), expected)


def test_ghosting_impulse_creates_replicas_every_n_over_period():
    x = np.zeros((1, 24, 1))
    x[0, 3, 0] = 1.0
    out = degrade.ghosting_kspace(x, 1.0, 4, axis=1)[0, :, 0]
    for pos in (9, 15, 21):  # 3 + 6k
        assert out[pos] == pytest.approx(-0.25 + 1 / 24)


def test_ghosting_is_linear_in_intensity_and_zero_intensity_is_identity():
    x = _brain()
    change = x - degrade.ghosting_kspace(x, 1.0, 4, axis=1)
    assert np.allclose(degrade.ghosting_kspace(x, 0.3, 4, axis=1), x - 0.3 * change)
    assert np.allclose(degrade.ghosting_kspace(x, 0.0, 4, axis=1), x)
    with pytest.raises(ValueError, match="divide"):
        degrade.ghosting_kspace(x, 0.5, 5, axis=1)


def _case():
    return {seq: _brain(seed=i) for i, seq in enumerate(protocol.SEQUENCES)}


def test_apply_condition_structural_families():
    vols = _case()
    out, rec = degrade.apply_condition(vols, "absent__flair", "c1")
    assert not out["flair"].any() and np.array_equal(out["t1"], vols["t1"])
    out, _ = degrade.apply_condition(vols, "contrast_absent__t1ce", "c1")
    assert np.array_equal(out["t1ce"], vols["t1"])
    out, _ = degrade.apply_condition(vols, "swap__t2_flair", "c1")
    assert np.array_equal(out["t2"], vols["flair"]) and np.array_equal(out["flair"], vols["t2"])
    out, rec = degrade.apply_condition(vols, "noise__t1ce__l2", "c1")
    assert rec["seed"] == degrade.derive_seed("c1", "noise__t1ce__l2")
    assert np.array_equal(out["t1"], vols["t1"]) and not np.array_equal(out["t1ce"], vols["t1ce"])


def test_every_benchmark_condition_runs_or_is_blocked_by_an_open_parameter():
    vols = _case()  # axis-1 length 24 is divisible by the ghosting period
    ran, blocked = 0, []
    for cond in protocol.CONDITIONS:
        try:
            out, rec = degrade.apply_condition(vols, cond.condition_id, "case-x")
        except LookupError:
            blocked.append(cond.condition_id)
            assert cond.parameter_status == protocol.STATUS_OPEN
            continue
        ran += 1
        assert set(out) == set(protocol.SEQUENCES)
        for seq in protocol.SEQUENCES:
            assert out[seq].shape == vols[seq].shape
            if cond.family not in ("absent", "swap", "contrast_absent"):
                assert np.array_equal(out[seq] != 0, vols[seq] != 0)
        again, _ = degrade.apply_condition(vols, cond.condition_id, "case-x")
        assert all(np.array_equal(out[s], again[s]) for s in protocol.SEQUENCES), "must be deterministic"
    assert ran + len(blocked) == 55


def test_absent_raw_zero_fill_equals_zeroed_normalised_channel():
    assert not calibration.zscore(np.zeros((4, 4, 4), np.float32)).any()


def test_apply_condition_refuses_unresolved_parameters(monkeypatch):
    unresolved = protocol.ProtocolParam("noise_model", None, protocol.STATUS_OPEN, "test")
    monkeypatch.setitem(protocol.PARAMS_BY_KEY, "noise_model", unresolved)
    with pytest.raises(LookupError, match="open"):
        degrade.apply_condition(_case(), "noise__t2__l1", "c1")
    degrade.apply_condition(_case(), "absent__t2", "c1")  # conditions that do not need it still run


def test_zscore_matches_backend_preprocessing():
    backend = Path(__file__).resolve().parents[1] / "backend"
    sys.path.insert(0, str(backend))
    try:
        from app.inference.brats.preprocessing import foreground_zscore_normalize
    except Exception as exc:  # pragma: no cover - depends on the backend environment
        pytest.skip(f"backend not importable: {exc}")
    finally:
        sys.path.remove(str(backend))
    for vol in (_brain(), np.zeros((3, 3, 3), np.float32), np.full((3, 3, 3), 7.0, np.float32)):
        assert np.array_equal(calibration.zscore(vol), foreground_zscore_normalize(vol)[0])


def test_relative_rms_and_ghost_solver():
    vol = _brain(shape=(24, 24, 24))
    assert calibration.relative_rms_change(vol, vol) == 0.0
    solved = calibration.solve_ghost_intensity(vol, 0.1, period=4, axis=1, restore_halfwidth=0)
    assert solved["reachable"] and solved["achieved_rms"] == pytest.approx(0.1, abs=1e-4)
    out, _ = degrade.ghosting(vol, solved["intensity"], 4, axis=1)
    assert calibration.relative_rms_change(vol, out) == pytest.approx(0.1, abs=1e-4)
    assert not calibration.solve_ghost_intensity(vol, 50.0, period=4, axis=1, restore_halfwidth=0)["reachable"]
