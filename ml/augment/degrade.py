"""Per-sequence MRI degradations for the benchmark (RRD DG-01 to DG-09).

Contract shared by every intensity degradation (noise, low resolution, bias
field, ghosting):

- **Input domain:** one raw sequence volume in BraTS intensity units
  (skull-stripped, co-registered, 1 mm grid), *before* the pipeline's per-case
  foreground z-score and crop (DG-05).
- **Brain mask:** the sequence's own non-zero voxels. This is exactly the set
  the pipeline's z-score treats as foreground, so preserving it preserves the
  normalisation domain (DG-04).
- **Output:** same shape and grid, float32, background exactly 0, non-zero set
  unchanged. A foreground voxel that lands on exactly 0.0 is moved to the
  smallest positive float32 and counted, so it cannot silently drop out of the
  foreground.
- **Determinism:** randomness comes only from a generator seeded by
  `derive_seed(case_id, condition_id)` (DG-06). Low resolution and ghosting
  use no randomness at all.

Parameters are passed in explicitly. The study's candidate values live in
`ml.eval.protocol` with their approval status; `apply_condition` refuses to
run a condition whose parameters are still unresolved.
"""

from __future__ import annotations

import hashlib
from typing import Mapping

import numpy as np

from ml.eval import protocol

SEED_SALT = "brats-degradation-v1"
_TINY = np.nextafter(np.float32(0), np.float32(1))


def derive_seed(case_id: str, condition_id: str, salt: str = SEED_SALT) -> int:
    """64-bit seed from SHA-256 of salt|case|condition: stable across runs and machines."""
    digest = hashlib.sha256(f"{salt}|{case_id}|{condition_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def brain_mask(volume: np.ndarray) -> np.ndarray:
    return np.asarray(volume) != 0


def _finalize(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int]:
    out = np.where(mask, values, 0.0).astype(np.float32)
    landed_on_zero = mask & (out == 0)
    out[landed_on_zero] = _TINY
    return out, int(landed_on_zero.sum())


def _check_volume(volume: np.ndarray) -> np.ndarray:
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError(f"expected one 3-D sequence volume, got shape {volume.shape}")
    if not np.all(np.isfinite(volume)):
        raise ValueError("volume contains non-finite values")
    return volume.astype(np.float64)


def foreground_sd(volume: np.ndarray) -> float:
    """Population SD of the brain-mask intensities (the noise reference scale)."""
    mask = brain_mask(volume)
    return float(np.asarray(volume, dtype=np.float64)[mask].std()) if mask.any() else 0.0


def gaussian_noise(volume: np.ndarray, rel_sigma: float, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Additive Gaussian noise inside the brain, σ = rel_sigma × the sequence's brain SD."""
    v = _check_volume(volume)
    mask = brain_mask(v)
    sigma = rel_sigma * foreground_sd(v)
    noisy = v.copy()
    noisy[mask] += rng.normal(0.0, sigma, size=int(mask.sum()))
    return _finalize(noisy, mask)


def rician_noise(volume: np.ndarray, rel_sigma: float, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Rician (magnitude) noise inside the brain: sqrt((x + n1)² + n2²), n ~ N(0, σ²).

    Kept as the alternative to `gaussian_noise`. Its premise — x is a
    noise-free magnitude signal — does not hold for BraTS inputs, which are
    already noisy, interpolated onto a 1 mm grid, and occasionally negative.
    """
    v = _check_volume(volume)
    mask = brain_mask(v)
    sigma = rel_sigma * foreground_sd(v)
    x = v[mask]
    n1, n2 = rng.normal(0.0, sigma, size=(2, x.size))
    noisy = v.copy()
    noisy[mask] = np.sqrt((x + n1) ** 2 + n2**2)
    return _finalize(noisy, mask)


def _block_means(values: np.ndarray, factor: int, axis: int) -> tuple[np.ndarray, np.ndarray]:
    n = values.shape[axis]
    starts = np.arange(0, n, factor)
    lengths = np.minimum(factor, n - starts)
    sums = np.add.reduceat(values, starts, axis=axis)
    shape = [1] * values.ndim
    shape[axis] = len(starts)
    return sums / lengths.reshape(shape), starts + (lengths - 1) / 2.0


def _linear_upsample(blocks: np.ndarray, centers: np.ndarray, n: int, axis: int) -> np.ndarray:
    pos = np.interp(np.arange(n), centers, np.arange(len(centers)))  # clamped at both ends
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, len(centers) - 1)
    w = pos - i0
    shape = [1] * blocks.ndim
    shape[axis] = n
    w = w.reshape(shape)
    return np.take(blocks, i0, axis=axis) * (1 - w) + np.take(blocks, i1, axis=axis) * w


def low_resolution(volume: np.ndarray, factor: int, axis: int = 2) -> tuple[np.ndarray, int]:
    """Thick-slice acquisition along `axis`: block-average `factor` slices, linearly re-interpolate to the 1 mm grid.

    Masked (normalised-convolution) averaging: only brain voxels enter each
    block mean, so the skull-stripped zero background does not darken edge
    slices. Deterministic; `factor = 1` is the identity.
    """
    if int(factor) != factor or factor < 1:
        raise ValueError("factor must be a positive integer")
    v = _check_volume(volume)
    mask = brain_mask(v)
    num, centers = _block_means(v * mask, int(factor), axis)
    den, _ = _block_means(mask.astype(np.float64), int(factor), axis)
    n = v.shape[axis]
    num_up = _linear_upsample(num, centers, n, axis)
    den_up = _linear_upsample(den, centers, n, axis)
    out = np.divide(num_up, den_up, out=np.zeros_like(num_up), where=den_up > 0)
    return _finalize(out, mask)


def _polynomial_terms(order: int) -> list[tuple[int, int, int]]:
    return [(i, j, k) for i in range(order + 1) for j in range(order + 1) for k in range(order + 1) if 1 <= i + j + k <= order]


def bias_field(volume: np.ndarray, swing: float, rng: np.random.Generator, order: int = 3) -> tuple[np.ndarray, int]:
    """Smooth multiplicative field with a swing of exactly ±`swing` over the brain ([34]'s definition).

    g = Σ c·x^i·y^j·z^k over terms of total degree 1..order, coordinates in
    [−1, 1] per axis, c ~ U(−1, 1). The field is 1 + 2·swing·(g − mid)/range, so
    over the brain it spans [1 − swing, 1 + swing], as [34]'s field does; [34]
    draws smoothed noise instead of a polynomial. Requires 0 ≤ swing < 1 so the
    field stays positive and no brain voxel can change sign or vanish.
    """
    if not 0 <= swing < 1:
        raise ValueError("swing must be in [0, 1)")
    v = _check_volume(volume)
    mask = brain_mask(v)
    axes = [np.linspace(-1.0, 1.0, s) for s in v.shape]
    terms = _polynomial_terms(order)
    g = np.zeros(v.shape)
    for (i, j, k), c in zip(terms, rng.uniform(-1.0, 1.0, size=len(terms))):
        g += c * (axes[0] ** i)[:, None, None] * (axes[1] ** j)[None, :, None] * (axes[2] ** k)[None, None, :]
    lo, hi = float(g[mask].min()), float(g[mask].max())
    field = np.ones_like(g) if hi - lo < 1e-12 else 1.0 + 2.0 * swing * (g - (lo + hi) / 2.0) / (hi - lo)
    return _finalize(v * field, mask)


def ghosting_kspace(volume: np.ndarray, intensity: float, period: int, axis: int = 1, restore_halfwidth: int = 0) -> np.ndarray:
    """Periodic k-space line attenuation along the phase-encoding `axis` (no masking).

    Lines whose centred index k satisfies k ≡ 0 (mod period) and |k| >
    restore_halfwidth are multiplied by (1 − intensity). With N divisible by
    `period` and restore_halfwidth = 0 this equals, per line along `axis`,

        x − (intensity/period) · Σ_{j=0}^{period−1} roll(x, j·N/period) + intensity · mean(x)

    i.e. displaced, attenuated replicas ("ghosts") every N/period voxels, with
    each line's mean intensity kept. The modulation is symmetric, so the
    result is real.
    """
    if not 0 <= intensity <= 1:
        raise ValueError("intensity must be in [0, 1]")
    n = volume.shape[axis]
    if period < 2 or n % period:
        raise ValueError(f"period must be >= 2 and divide the axis length {n}")
    k = np.rint(np.fft.fftfreq(n, d=1.0 / n)).astype(int)
    attenuate = (k % period == 0) & (np.abs(k) > restore_halfwidth)
    shape = [1] * volume.ndim
    shape[axis] = n
    spectrum = np.fft.fft(np.asarray(volume, dtype=np.float64), axis=axis)
    spectrum *= np.where(attenuate, 1.0 - intensity, 1.0).reshape(shape)
    return np.fft.ifft(spectrum, axis=axis).real


def ghosting(volume: np.ndarray, intensity: float, period: int, axis: int = 1, restore_halfwidth: int = 0) -> tuple[np.ndarray, int]:
    """Motion-like ghosting, then the brain mask is re-applied.

    Ghost energy that falls outside the brain is discarded, mirroring a real
    acquisition where ghosts in the background are removed by the
    skull-stripping that produced the BraTS images.
    """
    v = _check_volume(volume)
    return _finalize(ghosting_kspace(v, intensity, period, axis, restore_halfwidth), brain_mask(v))


def _param_level(key: str, level: int):
    values = protocol.param(key)
    return values[level - 1]


def apply_condition(volumes: Mapping[str, np.ndarray], condition_id: str, case_id: str, *,
                    rng: np.random.Generator | None = None) -> tuple[dict, dict]:
    """Apply one benchmark condition to a case's four raw sequences.

    Returns new volumes (unaffected sequences are copied unchanged) and a
    provenance record. Raises `LookupError` if any parameter the condition
    needs is still unresolved in `ml.eval.protocol`.

    `rng`: by default (None), the noise and bias families draw from
    `derive_seed(case_id, condition_id)` (DG-06, `degradation_seed`), exactly as
    evaluation does. Training-time augmentation may pass its own generator
    instead (`ml.train.degradation_sampler`); the record then says so, and its
    `seed` is None. Every other family ignores `rng`.
    """
    missing = set(protocol.SEQUENCES) - set(volumes)
    if missing:
        raise ValueError(f"missing sequences {sorted(missing)}")
    out = {seq: np.array(vol, dtype=np.float32, copy=True) for seq, vol in volumes.items()}
    record: dict = {"case_id": case_id, "condition_id": condition_id, "seed": None, "n_foreground_nudged": 0}
    if condition_id == protocol.CLEAN:
        return out, record
    cond = protocol.CONDITIONS_BY_ID[condition_id]
    if cond.family == "absent":
        out[cond.sequence] = np.zeros_like(out[cond.sequence])
    elif cond.family == "contrast_absent":
        out["t1ce"] = out["t1"].copy()
    elif cond.family == "swap":
        a, b = cond.sequence.split("<->")
        out[a], out[b] = out[b].copy(), out[a].copy()
    else:
        target = out[cond.sequence]
        seed = derive_seed(case_id, condition_id) if rng is None else None
        if rng is None:
            rng = np.random.default_rng(seed)
        else:
            record["rng"] = "supplied"
        if cond.family == "noise":
            model = protocol.param("noise_model")
            fn = {"gaussian": gaussian_noise, "rician": rician_noise}[model]
            out[cond.sequence], nudged = fn(target, _param_level("noise_sigma_x_brain_sd", cond.level), rng)
            record["seed"] = seed
        elif cond.family == "blur":
            out[cond.sequence], nudged = low_resolution(target, _param_level("blur_slice_downsample_factor", cond.level), protocol.param("blur_axis"))
        elif cond.family == "bias":
            out[cond.sequence], nudged = bias_field(target, _param_level("bias_field_peak_swing", cond.level), rng, protocol.param("bias_field_order"))
            record["seed"] = seed
        elif cond.family == "ghost":
            out[cond.sequence], nudged = ghosting(
                target, _param_level("ghosting_intensity", cond.level), protocol.param("ghosting_period"),
                protocol.param("ghosting_axis"), protocol.param("ghosting_restore_halfwidth"),
            )
        else:  # pragma: no cover - the registry has no other families
            raise ValueError(f"unhandled family {cond.family}")
        record["n_foreground_nudged"] = nudged
    record["parameter"] = cond.parameter
    return out, record
