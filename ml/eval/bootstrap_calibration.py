"""Synthetic calibration study of the PROPOSED bootstrap inference for H2 and H3 (not approved; not used by `hypotheses`).

Candidate procedure (`docs/research/bootstrap_pvalue_proposal.md`, as corrected after review):

- **p-value.** A two-sided p-value from percentile-interval inversion: p = min(1, 2 min(P-, P+)), with
  P- = (1 + #{θ* <= 0}) / (B + 1) and P+ = (1 + #{θ* >= 0}) / (B + 1).
- **Resampling.** Whole patients, so pairs and conditions stay together. B = 10,000, seed 0, one shared
  B x n index matrix per hypothesis, with its SHA-256 recorded.
- **Decision.** A claim needs θ̂ > 0, and Holm runs over the approved families (3 regions for H2's
  per-region claims, 2 contrasts for H3).

Alternatives evaluated: BCa inversion (patient jackknife), nested bootstrap-t (reduced scale), and the
within-patient arm-swap permutation test (H2).

Everything is synthetic. The bootstrap statistics are computed from per-patient resampling counts on data
sorted once; `tests/test_bootstrap_calibration.py` shows they equal the reference implementations
(`hypotheses._worst_decile_gain`, `detection.aurc`) on explicitly resampled data, ties included.

    OMP_NUM_THREADS=1 python -m ml.eval.bootstrap_calibration --profile full --workers 7 --benchmark --out results.json

Completed trials are appended to `<out>.rows.jsonl`; `--resume` continues an interrupted run from it, and
`--tables results.json` prints the report tables (`docs/research/bootstrap_calibration_report.md`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np
from scipy import special
from scipy.stats import norm

from ml.eval import stats

B_FINAL = 10_000
SEED_FINAL = 0
ALPHAS = (0.05, 0.025, 0.05 / 3, 0.01)
MIN_N = {"H2": 100, "H3": 30}  # proposed minimum sample sizes (decision 5, PROPOSED)
N_CONDITIONS = {"H2": 23, "H3": 24}
REGIONS = ("WT", "TC", "ET")


# -- the candidate procedure ---------------------------------------------------------

def index_matrix(n: int, n_resamples: int = B_FINAL, seed: int = SEED_FINAL) -> np.ndarray:
    """B x n patient indices; row b equals the b-th sequential draw of `hypotheses.patient_cluster_bootstrap`."""
    return np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))


def index_matrix_sha256(idx: np.ndarray) -> str:
    header = f"{idx.shape[0]}x{idx.shape[1]}|".encode()
    return hashlib.sha256(header + np.ascontiguousarray(idx, dtype="<i8").tobytes()).hexdigest()


def resample_counts(idx: np.ndarray) -> np.ndarray:
    """How often each patient appears in each resample: (B, n) int32."""
    b, n = idx.shape
    flat = (idx + n * np.arange(b)[:, None]).ravel()
    return np.bincount(flat, minlength=b * n).reshape(b, n).astype(np.int32)


def percentile_inversion(theta_hat: float, boots: np.ndarray, confidence: float = 0.95) -> dict:
    """The candidate two-sided p-value, its percentile CI, the tie mass and a status.

    p < α implies the (1 - α) percentile interval excludes 0 (linear interpolation, any B); the converse can
    fail by about one replicate. A degenerate bootstrap distribution (all replicates equal) gets p = 1.
    """
    boots = np.asarray(boots, dtype=float)
    b = boots.size
    n_le, n_ge = int(np.sum(boots <= 0)), int(np.sum(boots >= 0))
    lo, hi = np.quantile(boots, [(1 - confidence) / 2, 1 - (1 - confidence) / 2])
    degenerate = bool(np.all(boots == boots[0]))
    p = 1.0 if degenerate else min(1.0, 2.0 * min((1 + n_le) / (b + 1), (1 + n_ge) / (b + 1)))
    return {"theta_hat": float(theta_hat), "p": p, "ci_low": float(lo), "ci_high": float(hi),
            "tie_mass": float(np.mean(boots == 0)), "status": "degenerate" if degenerate else "ok"}


def bca_inversion(theta_hat: float, boots: np.ndarray, jackknife: np.ndarray, confidence: float = 0.95) -> dict:
    """BCa interval and the two-sided p-value from inverting it (mid-ties, +0.5 continuity)."""
    boots = np.asarray(boots, dtype=float)
    b = boots.size
    if np.all(boots == boots[0]):
        return {"p": 1.0, "ci_low": float(boots[0]), "ci_high": float(boots[0]), "z0": math.nan, "a": math.nan, "status": "degenerate"}
    clip = lambda q: min(max(q, 0.5 / (b + 1)), 1 - 0.5 / (b + 1))  # noqa: E731
    z0 = norm.ppf(clip((np.sum(boots < theta_hat) + 0.5 * np.sum(boots == theta_hat) + 0.5) / (b + 1)))
    d = jackknife.mean() - jackknife
    denom = 6.0 * float(np.sum(d ** 2)) ** 1.5
    a = float(np.sum(d ** 3)) / denom if denom > 0 else 0.0

    def level(beta):
        zb = norm.ppf(beta)
        return norm.cdf(z0 + (z0 + zb) / (1 - a * (z0 + zb)))

    lo, hi = np.quantile(boots, [level((1 - confidence) / 2), level(1 - (1 - confidence) / 2)])
    w = norm.ppf(clip((np.sum(boots < 0) + 0.5 * np.sum(boots == 0) + 0.5) / (b + 1))) - z0
    if 1 + a * w <= 0:
        return {"p": 1.0, "ci_low": float(lo), "ci_high": float(hi), "z0": float(z0), "a": a, "status": "bca_breakdown"}
    beta = norm.cdf(w / (1 + a * w) - z0)
    return {"p": float(min(1.0, 2 * min(beta, 1 - beta))), "ci_low": float(lo), "ci_high": float(hi),
            "z0": float(z0), "a": a, "status": "ok"}


def eligibility_status(hypothesis: str, n: int) -> str:
    """Proposed minimum sample sizes (decision 5, PROPOSED): below them no p-value is reported."""
    return "ok" if n >= MIN_N[hypothesis] else "insufficient patients"


def holm_directional(p_values, estimates, alpha: float = 0.05) -> list[bool]:
    """A member is supported when its estimate is > 0 and its Holm-adjusted p < alpha."""
    adjusted = stats.holm_adjust(np.asarray(p_values, dtype=float))
    return [bool(est > 0 and q < alpha) for est, q in zip(estimates, adjusted)]


# -- statistics, fast and exact under resampling counts ---------------------------------

class WorstDecileGain:
    """θ = mean over conditions of WD(new) - WD(ref); cube: patients x conditions x (ref, new)."""

    def __init__(self, cube: np.ndarray):
        self.cube = np.asarray(cube, dtype=float)
        self.n, self.c = self.cube.shape[:2]
        self.k = max(1, math.ceil(self.n / 10))
        cols = self.cube.reshape(self.n, -1).T  # (2C, n), column order (c, arm)
        self.order = np.argsort(cols, axis=1, kind="stable")
        self.sorted = np.take_along_axis(cols, self.order, axis=1)

    def _wd_from_counts(self, counts: np.ndarray, k: int) -> np.ndarray:
        """Mean of the k smallest resampled values per column. Only the lowest-ranked patients can enter
        it, so the first `head` sorted patients are tried first; rows they do not fill are redone in full."""
        head = min(self.n, 3 * k + 10)
        out = np.empty((counts.shape[0], self.sorted.shape[0]))
        for j in range(self.sorted.shape[0]):
            w = counts[:, self.order[j, :head]]
            cum = np.cumsum(w, axis=1)
            taken = np.minimum(cum, k) - np.minimum(cum - w, k)
            out[:, j] = taken @ self.sorted[j, :head] / k
            short = np.flatnonzero(cum[:, -1] < k)
            if short.size:
                w = counts[short][:, self.order[j]]
                cum = np.cumsum(w, axis=1)
                out[short, j] = (np.minimum(cum, k) - np.minimum(cum - w, k)) @ self.sorted[j] / k
        return out.reshape(counts.shape[0], self.c, 2)

    def estimate(self) -> float:
        wd = self.sorted[:, : self.k].mean(axis=1).reshape(self.c, 2)
        return float((wd[:, 1] - wd[:, 0]).mean())

    def bootstrap(self, counts: np.ndarray, chunk: int = 2000) -> np.ndarray:
        out = np.empty(counts.shape[0])
        for s in range(0, counts.shape[0], chunk):
            wd = self._wd_from_counts(counts[s:s + chunk], self.k)
            out[s:s + chunk] = (wd[:, :, 1] - wd[:, :, 0]).mean(axis=1)
        return out

    def jackknife(self) -> np.ndarray:
        k = max(1, math.ceil((self.n - 1) / 10))
        rank = np.empty_like(self.order)
        np.put_along_axis(rank, self.order, np.arange(self.n)[None, :].repeat(self.order.shape[0], 0), axis=1)
        prefix = np.concatenate([np.zeros((self.sorted.shape[0], 1)), np.cumsum(self.sorted, axis=1)], axis=1)
        within = rank < k  # (2C, n): patient i among the k smallest
        drop = prefix[:, k + 1][:, None] - np.take_along_axis(self.sorted, rank, axis=1)
        wd = np.where(within, drop, prefix[:, k][:, None]) / k  # (2C, n)
        wd = wd.T.reshape(self.n, self.c, 2)
        return (wd[:, :, 1] - wd[:, :, 0]).mean(axis=1)

    def permutation(self, swaps: np.ndarray) -> np.ndarray:
        """Within-patient arm swap (rows of `swaps`: which patients swap arms), recomputing both worst deciles."""
        ref, new = self.cube[:, :, 0], self.cube[:, :, 1]
        out = np.zeros(swaps.shape[0])
        for c in range(self.c):
            a = np.where(swaps, new[None, :, c], ref[None, :, c])
            b = np.where(swaps, ref[None, :, c], new[None, :, c])
            wa = np.partition(a, self.k - 1, axis=1)[:, : self.k].mean(axis=1)
            wb = np.partition(b, self.k - 1, axis=1)[:, : self.k].mean(axis=1)
            out += (wb - wa) / self.c
        return out


class FractionBelowGain:
    """Sensitivity measure: mean over conditions of [fraction Dice < t (ref) - fraction Dice < t (new)]; > 0 favours new."""

    def __init__(self, cube: np.ndarray, threshold: float = 0.5):
        below = (np.asarray(cube) < threshold).astype(float)
        self.g = (below[:, :, 0] - below[:, :, 1]).mean(axis=1)  # one value per patient
        self.n = self.g.size

    def estimate(self) -> float:
        return float(self.g.mean())

    def bootstrap(self, counts: np.ndarray) -> np.ndarray:
        return counts @ self.g / self.n

    def jackknife(self) -> np.ndarray:
        return (self.g.sum() - self.g) / (self.n - 1)


class WeightedAURC:
    """AURC under per-patient multiplicities, with the approved tie rule (block-averaged risk)."""

    def __init__(self, risk: np.ndarray, score: np.ndarray):
        n, c = risk.shape
        conf = -np.asarray(score, dtype=float).ravel()
        order = np.argsort(-conf, kind="stable")
        self.risk = np.asarray(risk, dtype=float).ravel()[order]
        self.patient = np.repeat(np.arange(n), c)[order]
        sorted_conf = conf[order]
        self.starts = np.flatnonzero(np.r_[True, np.diff(sorted_conf) != 0])
        self.block = np.cumsum(np.r_[False, np.diff(sorted_conf) != 0])
        self.has_ties = self.starts.size < sorted_conf.size
        self.total = n * c
        self.harmonic = np.r_[0.0, np.cumsum(1.0 / np.arange(1, self.total + 1))]

    def from_counts(self, counts: np.ndarray) -> np.ndarray:
        mi = counts[:, self.patient]
        cum = np.cumsum(mi, axis=1)
        kb = cum - mi  # items before this one, in confidence order
        dh = self.harmonic[cum] - self.harmonic[kb]
        m = mi.astype(float)
        mr = m * self.risk
        if self.has_ties:
            sm = np.add.reduceat(m, self.starts, axis=1)
            smr = np.add.reduceat(mr, self.starts, axis=1)
            r = np.divide(smr, sm, out=np.zeros_like(smr), where=sm > 0)[:, self.block]
            mr = m * r
        else:
            r = self.risk
        s_before = np.cumsum(mr, axis=1) - mr
        # rows of a jackknife hold (n - 1) c items, hence the per-row total
        return (s_before * dh + r * (m - kb * dh)).sum(axis=1) / cum[:, -1]


class AURCDifference:
    """θ = AURC(baseline) - AURC(detector); > 0 favours the detector. `baseline` may be a shared WeightedAURC."""

    def __init__(self, risk: np.ndarray, baseline, detector: np.ndarray, *, baseline_boots: np.ndarray | None = None):
        self.n = risk.shape[0]
        self.base = baseline if isinstance(baseline, WeightedAURC) else WeightedAURC(risk, baseline)
        self.det = WeightedAURC(risk, detector)
        self._base_boots = baseline_boots

    def _diff(self, counts):
        return self.base.from_counts(counts) - self.det.from_counts(counts)

    def estimate(self) -> float:
        return float(self._diff(np.ones((1, self.n), dtype=np.int32))[0])

    def bootstrap(self, counts: np.ndarray, chunk: int = 250) -> np.ndarray:
        if self._base_boots is not None and self._base_boots.shape[0] == counts.shape[0]:
            det = np.concatenate([self.det.from_counts(counts[s:s + chunk]) for s in range(0, counts.shape[0], chunk)])
            return self._base_boots - det
        return np.concatenate([self._diff(counts[s:s + chunk]) for s in range(0, counts.shape[0], chunk)])

    def jackknife(self) -> np.ndarray:
        eye = 1 - np.eye(self.n, dtype=np.int32)
        return np.concatenate([self._diff(eye[s:s + 100]) for s in range(0, self.n, 100)])


def nested_bootstrap_t(stat, counts_outer: np.ndarray, idx_outer: np.ndarray, inner: int, seed: int) -> dict:
    """Symmetric bootstrap-t p-value with a nested-bootstrap SE for every outer resample (reduced scale)."""
    rng = np.random.default_rng(seed)
    theta = stat.estimate()
    outer = stat.bootstrap(counts_outer)
    se = float(np.std(outer, ddof=1))
    n = idx_outer.shape[1]
    t_star = np.empty(outer.size)
    for b in range(outer.size):
        inner_idx = idx_outer[b][rng.integers(0, n, size=(inner, n))]
        sb = float(np.std(stat.bootstrap(resample_counts(inner_idx)), ddof=1))
        t_star[b] = (outer[b] - theta) / sb if sb > 0 else 0.0
    t = theta / se if se > 0 else 0.0
    return {"p": float((1 + np.sum(np.abs(t_star) >= abs(t))) / (outer.size + 1)), "theta_hat": theta}


# -- synthetic data ------------------------------------------------------------------

def _expit(x):
    return special.expit(x)


@dataclass(frozen=True)
class H2Spec:
    """Seed-averaged Dice for 3 regions x 23 conditions x (M0, M3); patient random effects; zero-Dice failures."""

    failure_rate: float = 0.05  # target per-arm fraction of Dice = 0 (M0), averaged over regions and conditions
    m3_failure_scale: float = 1.0  # M3's arm-specific failure rate relative to M0's
    delta: tuple = (0.0, 0.0, 0.0)  # M3 latent shift per region (WT, TC, ET)
    tau: float = 0.0  # SD of the patient-specific M3 effect (heterogeneity)
    sigma_ref: float = 0.35
    sigma_new: float = 0.35

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        c = N_CONDITIONS["H2"]
        offsets = np.linspace(-0.6, 0.9, c)
        regions = np.array([0.6, 0.2, -0.2])
        u = rng.normal(size=(n, 1, 1))
        z = rng.normal(size=(n, 1, 1))
        eta = 1.3 + regions[None, :, None] + offsets[None, None, :] + 0.8 * u + 0.5 * rng.normal(size=(n, 3, c))
        ref = _expit(eta + self.sigma_ref * rng.normal(size=(n, 3, c)))
        new = _expit(eta + np.asarray(self.delta)[None, :, None] + self.tau * z + self.sigma_new * rng.normal(size=(n, 3, c)))
        if self.failure_rate > 0:
            p_shared = np.clip(0.6 * self.failure_rate * np.exp(-0.7 * u - 0.245), 0, 0.95)
            p_arm = 1 - (1 - self.failure_rate) / (1 - 0.6 * self.failure_rate)
            shared = rng.random((n, 3, c)) < p_shared
            ref = np.where(shared | (rng.random((n, 3, c)) < p_arm), 0.0, ref)
            new = np.where(shared | (rng.random((n, 3, c)) < p_arm * self.m3_failure_scale), 0.0, new)
        return np.stack([ref, new], axis=-1)  # (n, 3, C, 2)


@dataclass(frozen=True)
class H3Spec:
    """Risk = 1 - Dice over 24 conditions; entropy (baseline), TTA and ensemble scores = risk + noise."""

    failure_rate: float = 0.12
    noise: dict = field(default_factory=lambda: {"entropy": ("normal", 0.30), "tta_disagreement": ("normal", 0.30),
                                                   "ensemble_disagreement": ("normal", 0.30)})
    patient_sd: float = 0.10
    tie_grid: float = 0.0  # > 0 rounds scores to this grid (ties)

    def sample(self, rng: np.random.Generator, n: int):
        c = N_CONDITIONS["H3"]
        offsets = np.linspace(-0.8, 1.0, c)
        u = rng.normal(size=(n, 1))
        dice = _expit(1.4 + offsets[None, :] + 0.8 * u + 0.7 * rng.normal(size=(n, c)))
        fail = rng.random((n, c)) < np.clip(self.failure_rate * np.exp(-0.7 * u - 0.245), 0, 0.95)
        dice = np.where(fail, rng.uniform(0, 0.15, size=(n, c)), dice)
        risk = 1 - dice
        scores = {}
        for name in ("entropy", "tta_disagreement", "ensemble_disagreement"):
            kind, sd = self.noise[name]
            if kind == "normal":
                e = rng.normal(size=(n, c))
            elif kind == "t3":
                e = rng.standard_t(3, size=(n, c)) / math.sqrt(3.0)
            elif kind == "hetero":  # condition-dependent noise, mean variance 1
                e = rng.normal(size=(n, c)) * np.sqrt(np.linspace(0.4, 1.6, c))[None, :]
            else:
                raise ValueError(kind)
            s = risk + self.patient_sd * rng.normal(size=(n, 1)) + sd * e
            scores[name] = np.round(s / self.tie_grid) * self.tie_grid if self.tie_grid > 0 else s
        return risk, scores


# -- population values (large synthetic samples) and tuning --------------------------------

def population_h2(spec: H2Spec, n: int = 100_000, seed: int = 12345) -> dict:
    cube = spec.sample(np.random.default_rng(seed), n)
    out = {}
    for r, region in enumerate(REGIONS):
        out[region] = {"theta": WorstDecileGain(cube[:, r]).estimate(), "fraction_below_gain": FractionBelowGain(cube[:, r]).estimate(),
                       "zero_rate_ref": float(np.mean(cube[:, r, :, 0] == 0)), "zero_rate_new": float(np.mean(cube[:, r, :, 1] == 0))}
    return out


def tune_h2_delta(spec: H2Spec, targets=(0.0, 0.0, 0.0), n: int = 100_000, seed: int = 12345, iters: int = 30) -> tuple:
    """Per-region M3 shift making the population worst-decile gain equal `targets` (common random numbers)."""
    rng_cube = None
    deltas = []
    for r in range(3):
        lo, hi = -1.5, 1.5
        for _ in range(iters):
            mid = (lo + hi) / 2
            trial = list(spec.delta)
            trial[r] = mid
            cube = replace(spec, delta=tuple(trial)).sample(np.random.default_rng(seed), n)[:, r]
            theta = WorstDecileGain(cube).estimate()
            lo, hi = (mid, hi) if theta < targets[r] else (lo, mid)
        deltas.append((lo + hi) / 2)
    del rng_cube
    return tuple(deltas)


def population_h3(spec: H3Spec, n: int = 20_000, seed: int = 54321) -> dict:
    risk, scores = spec.sample(np.random.default_rng(seed), n)
    ones = np.ones((1, n), dtype=np.int32)
    aurc = {k: float(WeightedAURC(risk, s).from_counts(ones)[0]) for k, s in scores.items()}
    return {"aurc": aurc, "theta_tta": aurc["entropy"] - aurc["tta_disagreement"],
            "theta_ensemble": aurc["entropy"] - aurc["ensemble_disagreement"]}


def tune_h3_sd(spec: H3Spec, detector: str, target_theta: float, n: int = 20_000, seed: int = 54321, iters: int = 25) -> float:
    """Noise SD of `detector` making its population AURC difference to entropy equal `target_theta`."""
    lo, hi = 0.01, 1.5
    key = "theta_tta" if detector == "tta_disagreement" else "theta_ensemble"
    for _ in range(iters):
        mid = (lo + hi) / 2
        noise = dict(spec.noise)
        noise[detector] = (spec.noise[detector][0], mid)
        theta = population_h3(replace(spec, noise=noise), n, seed)[key]
        lo, hi = (mid, hi) if theta > target_theta else (lo, mid)  # more noise -> worse detector -> smaller theta
    return (lo + hi) / 2


# -- one simulated trial -------------------------------------------------------------

def h2_trial(spec: H2Spec, n: int, seed: int, counts: np.ndarray, *, permutations: int = 0, nested: tuple | None = None,
             idx: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed)
    cube = spec.sample(rng, n)
    out = {"regions": {}}
    for r, region in enumerate(REGIONS):
        wd = WorstDecileGain(cube[:, r])
        theta, boots = wd.estimate(), wd.bootstrap(counts)
        pct = percentile_inversion(theta, boots)
        bca = bca_inversion(theta, boots, wd.jackknife())
        fb = FractionBelowGain(cube[:, r])
        fb_pct = percentile_inversion(fb.estimate(), fb.bootstrap(counts))
        row = {"theta_hat": theta, "p_pct": pct["p"], "ci_low": pct["ci_low"], "ci_high": pct["ci_high"], "tie_mass": pct["tie_mass"],
               "status": pct["status"], "p_bca": bca["p"], "bca_status": bca["status"],
               "fb_hat": fb_pct["theta_hat"], "p_fb": fb_pct["p"],
               "zero_rate_ref": float(np.mean(cube[:, r, :, 0] == 0)), "zero_rate_new": float(np.mean(cube[:, r, :, 1] == 0))}
        if permutations and region == "ET":
            perm = wd.permutation(rng.random((permutations, n)) < 0.5)
            row["p_perm"] = float((1 + np.sum(np.abs(perm) >= abs(theta))) / (permutations + 1))
        if nested and region == "ET":
            row["p_boot_t"] = nested_bootstrap_t(wd, counts[: nested[0]], idx[: nested[0]], nested[1], seed + 1)["p"]
        out["regions"][region] = row
    rows = [out["regions"][r] for r in REGIONS]
    out["family_supported"] = holm_directional([x["p_pct"] for x in rows], [x["theta_hat"] for x in rows])
    out["family_supported_bca"] = holm_directional([x["p_bca"] for x in rows], [x["theta_hat"] for x in rows])
    return out


def h3_trial(spec: H3Spec, n: int, seed: int, counts: np.ndarray, *, nested: tuple | None = None, idx: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed)
    risk, scores = spec.sample(rng, n)
    out = {"contrasts": {}}
    base = WeightedAURC(risk, scores["entropy"])
    base_boots = np.concatenate([base.from_counts(counts[s:s + 250]) for s in range(0, counts.shape[0], 250)])
    for det in ("tta_disagreement", "ensemble_disagreement"):
        diff = AURCDifference(risk, base, scores[det], baseline_boots=base_boots)
        theta, boots = diff.estimate(), diff.bootstrap(counts)
        pct = percentile_inversion(theta, boots)
        bca = bca_inversion(theta, boots, diff.jackknife())
        row = {"theta_hat": theta, "p_pct": pct["p"], "ci_low": pct["ci_low"], "ci_high": pct["ci_high"], "tie_mass": pct["tie_mass"],
               "status": pct["status"], "p_bca": bca["p"], "bca_status": bca["status"]}
        if nested and det == "tta_disagreement":
            row["p_boot_t"] = nested_bootstrap_t(diff, counts[: nested[0]], idx[: nested[0]], nested[1], seed + 1)["p"]
        out["contrasts"][det] = row
    rows = list(out["contrasts"].values())
    out["family_supported"] = holm_directional([x["p_pct"] for x in rows], [x["theta_hat"] for x in rows])
    out["family_supported_bca"] = holm_directional([x["p_bca"] for x in rows], [x["theta_hat"] for x in rows])
    return out


# -- scenarios and the runner ----------------------------------------------------------

@dataclass(frozen=True)
class Scenario:
    name: str
    hypothesis: str  # "H2" | "H3"
    kind: str  # "null" | "alternative" | "saturation"
    n: int
    trials: int
    spec: object
    note: str = ""
    permutations: int = 0
    nested: tuple | None = None  # (outer B, inner B) for the bootstrap-t sub-study
    resamples: int = B_FINAL


def trial_seed(base_seed: int, name: str, trial: int) -> int:
    """A trial's data seed, fixed by the scenario's name (so `--only` and resuming do not change it)."""
    return int.from_bytes(hashlib.sha256(f"{base_seed}|{name}|{trial}".encode()).digest()[:8], "little")


def _run_chunk(args):
    scenario, seeds = args
    idx = index_matrix(scenario.n, scenario.resamples, SEED_FINAL)
    counts = resample_counts(idx)
    rows = []
    for s in seeds:
        t0 = time.perf_counter()
        if scenario.hypothesis == "H2":
            r = h2_trial(scenario.spec, scenario.n, s, counts, permutations=scenario.permutations, nested=scenario.nested, idx=idx)
        else:
            r = h3_trial(scenario.spec, scenario.n, s, counts, nested=scenario.nested, idx=idx)
        r["seconds"], r["seed"] = time.perf_counter() - t0, s
        rows.append(r)
    return scenario.name, rows


def run(scenarios: list, workers: int = 1, base_seed: int = 20261017, chunk: int = 25, log=print,
        sink=None, done: dict | None = None) -> dict:
    """Run every scenario's trials. `done` holds rows already computed (by scenario); `sink(name, rows)` sees each chunk."""
    results = {sc.name: list((done or {}).get(sc.name, [])) for sc in scenarios}
    jobs = []
    for sc in scenarios:
        have = {r["seed"] for r in results[sc.name]}
        seeds = [s for s in (trial_seed(base_seed, sc.name, t) for t in range(sc.trials)) if s not in have]
        jobs += [(sc, seeds[j:j + chunk]) for j in range(0, len(seeds), chunk)]
    started = time.perf_counter()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_chunk, j) for j in jobs]
            for done, f in enumerate(as_completed(futures), start=1):
                name, rows = f.result()
                results[name].extend(rows)
                if sink:
                    sink(name, rows)
                if done % 20 == 0 or done == len(futures):
                    log(f"{done}/{len(futures)} chunks, {time.perf_counter() - started:.0f}s")
    else:
        for j in jobs:
            name, rows = _run_chunk(j)
            results[name].extend(rows)
            if sink:
                sink(name, rows)
    for sc in scenarios:
        results[sc.name].sort(key=lambda r: r["seed"])
    return results


def benchmark(n: int = 250, b: int = B_FINAL, seed: int = 1) -> dict:
    """Single-process cost of one analysis (one synthetic data set), in seconds."""
    from ml.eval import detection, hypotheses

    def timed(fn):
        t0 = time.perf_counter()
        fn()
        return round(time.perf_counter() - t0, 3)

    idx = index_matrix(n, b)
    counts = resample_counts(idx)
    cube = H2Spec(failure_rate=0.05).sample(np.random.default_rng(seed), n)
    risk, scores = H3Spec().sample(np.random.default_rng(seed), n)
    wds = [WorstDecileGain(cube[:, r]) for r in range(3)]

    def h3_fast():
        base = WeightedAURC(risk, scores["entropy"])
        bb = np.concatenate([base.from_counts(counts[s:s + 250]) for s in range(0, b, 250)])
        for det in ("tta_disagreement", "ensemble_disagreement"):
            AURCDifference(risk, base, scores[det], baseline_boots=bb).bootstrap(counts)

    def h3_explicit():
        for i in idx:
            ref = detection.aurc(risk[i].ravel(), -scores["entropy"][i].ravel())
            for det in ("tta_disagreement", "ensemble_disagreement"):
                ref - detection.aurc(risk[i].ravel(), -scores[det][i].ravel())

    return {
        "n": n, "resamples": b,
        "index_matrix": timed(lambda: resample_counts(index_matrix(n, b))),
        "H2_candidate_fast_3_regions": timed(lambda: [w.bootstrap(counts) for w in wds]),
        "H2_candidate_explicit_3_regions": timed(lambda: [[hypotheses._worst_decile_gain(cube[i, r]) for i in idx] for r in range(3)]),
        "H2_bca_jackknife_extra_3_regions": timed(lambda: [w.jackknife() for w in wds]),
        "H2_permutation_1999_one_region": timed(lambda: wds[2].permutation(np.random.default_rng(0).random((1999, n)) < 0.5)),
        "H3_candidate_fast_2_contrasts": timed(h3_fast),
        "H3_candidate_explicit_2_contrasts": timed(h3_explicit),
        "H3_bca_jackknife_extra_2_contrasts": timed(lambda: [AURCDifference(risk, scores["entropy"], scores[d]).jackknife()
                                                             for d in ("tta_disagreement", "ensemble_disagreement")]),
    }


def _rate(x: np.ndarray) -> dict:
    r = len(x)
    p = float(np.mean(x)) if r else math.nan
    return {"rate": p, "mc_se": math.sqrt(p * (1 - p) / r) if r else math.nan, "trials": r}


def summarise(scenario: Scenario, rows: list) -> dict:
    out = {"scenario": scenario.name, "hypothesis": scenario.hypothesis, "kind": scenario.kind, "n": scenario.n,
           "trials": len(rows), "resamples": scenario.resamples, "note": scenario.note,
           "seconds_per_trial": float(np.mean([r["seconds"] for r in rows])), "members": {}}
    members = REGIONS if scenario.hypothesis == "H2" else ("tta_disagreement", "ensemble_disagreement")
    key = "regions" if scenario.hypothesis == "H2" else "contrasts"
    for m in members:
        rr = [r[key][m] for r in rows]
        theta = np.array([x["theta_hat"] for x in rr])
        entry = {"theta_hat_mean": float(theta.mean()), "theta_hat_sd": float(theta.std()),
                 "tie_mass_mean": float(np.mean([x["tie_mass"] for x in rr])),
                 "degenerate": int(sum(x["status"] == "degenerate" for x in rr)), "methods": {}}
        methods = ["p_pct", "p_bca"] + [k for k in ("p_perm", "p_boot_t", "p_fb") if k in rr[0]]
        for meth in methods:
            p = np.array([x[meth] for x in rr])
            est = np.array([x["fb_hat"] if meth == "p_fb" else x["theta_hat"] for x in rr])
            entry["methods"][meth] = {
                **{f"reject_two_sided@{a:.4f}": _rate(p < a) for a in ALPHAS},
                **{f"claim_directional@{a:.4f}": _rate((p < a) & (est > 0)) for a in ALPHAS},
            }
        ci_excl = np.array([(x["ci_low"] > 0) or (x["ci_high"] < 0) for x in rr])
        pp = np.array([x["p_pct"] for x in rr])
        entry["ci_check"] = {"p_below_0.05_but_ci_includes_0": int(np.sum((pp < 0.05) & ~ci_excl)),
                             "ci_excludes_0_but_p_at_least_0.05": int(np.sum(ci_excl & (pp >= 0.05)))}
        if scenario.hypothesis == "H2":
            entry["zero_rate_ref"] = float(np.mean([x["zero_rate_ref"] for x in rr]))
            entry["zero_rate_new"] = float(np.mean([x["zero_rate_new"] for x in rr]))
        out["members"][m] = entry
    fam = np.array([any(r["family_supported"]) for r in rows])
    fam_bca = np.array([any(r["family_supported_bca"]) for r in rows])
    out["family_any_supported"] = {"percentile": _rate(fam), "bca": _rate(fam_bca)}
    return out


def default_scenarios(profile: str = "full") -> list:
    """The pre-specified study. `quick` keeps the structure with tiny trial counts (for tests)."""
    scale = {"full": 1.0, "quick": 0.0}[profile]
    t = lambda full, quick=4: max(quick, int(full * scale)) if scale else quick  # noqa: E731
    res = B_FINAL if profile == "full" else 199
    h2_cont = H2Spec(failure_rate=0.0)
    h2_typ = H2Spec(failure_rate=0.05)
    hetero = H2Spec(failure_rate=0.05, sigma_new=0.7, tau=0.3)
    hetero = replace(hetero, delta=tune_h2_delta(hetero, n=50_000 if profile == "full" else 5_000))
    sc = []
    for n in (100, 151, 250):
        sc.append(Scenario(f"H2_null_exch_continuous_n{n}", "H2", "null", n, t(2000 if n == 250 else 1000), h2_cont, "exchangeable arms, no failures", resamples=res))
        sc.append(Scenario(f"H2_null_exch_f05_n{n}", "H2", "null", n, t(2000 if n == 250 else 1000), h2_typ, "exchangeable arms, 5% zero-Dice", resamples=res))
        sc.append(Scenario(f"H2_null_nonexch_hetero_n{n}", "H2", "null", n, t(2000 if n == 250 else 1000), hetero,
                           "M3 noisier (sigma 0.7) with heterogeneous patient effects (tau 0.3); shift tuned so population theta = 0", resamples=res))
    for f in (0.08, 0.10, 0.12, 0.15, 0.25):
        sc.append(Scenario(f"H2_null_exch_f{int(f * 100):02d}_n250", "H2", "null", 250, t(1000), H2Spec(failure_rate=f),
                           f"exchangeable arms, {int(f * 100)}% zero-Dice (saturation regime check)", resamples=res))
    sc.append(Scenario("H2_null_perm_n250", "H2", "null", 250, t(500), hetero, "non-exchangeable null with the arm-swap permutation (ET)",
                       permutations=1999 if profile == "full" else 99, resamples=res))
    sc.append(Scenario("H2_null_exch_perm_n250", "H2", "null", 250, t(500), h2_typ, "exchangeable null with the arm-swap permutation (ET)",
                       permutations=1999 if profile == "full" else 99, resamples=res))
    sc.append(Scenario("H2_null_bootstrap_t_n100", "H2", "null", 100, t(200), h2_typ, "nested bootstrap-t sub-study (ET; outer 1,999, inner 50)",
                       nested=(1999, 50) if profile == "full" else (49, 5), resamples=res))
    for gain in (0.01, 0.02, 0.03):
        spec = replace(h2_typ, delta=tune_h2_delta(h2_typ, targets=(gain,) * 3, n=50_000 if profile == "full" else 5_000))
        for n in (151, 250):
            sc.append(Scenario(f"H2_alt_gain{int(gain * 100)}pt_n{n}", "H2", "alternative", n, t(500), spec,
                               f"population worst-decile gain {gain:.2f} per region, 5% zero-Dice", resamples=res))
    base_alt = H2Spec(failure_rate=0.0)
    base_alt = replace(base_alt, delta=tune_h2_delta(base_alt, targets=(0.02,) * 3, n=50_000 if profile == "full" else 5_000))
    for f in (0.0, 0.05, 0.08, 0.10, 0.12, 0.15, 0.25):
        spec = replace(base_alt, failure_rate=f, m3_failure_scale=0.6)
        sc.append(Scenario(f"H2_saturation_f{int(f * 100):02d}_n250", "H2", "saturation", 250, t(500), spec,
                           f"fixed M3 mechanism (shift for a 2-point gain without failures; M3 arm-specific failures x0.6), {int(f * 100)}% zero-Dice", resamples=res))
    h3_exch = H3Spec()
    sd_t3 = tune_h3_sd(replace(h3_exch, noise={**h3_exch.noise, "tta_disagreement": ("t3", 0.3)}), "tta_disagreement", 0.0,
                       n=20_000 if profile == "full" else 2_000)
    sd_het = tune_h3_sd(replace(h3_exch, noise={**h3_exch.noise, "ensemble_disagreement": ("hetero", 0.3)}), "ensemble_disagreement", 0.0,
                        n=20_000 if profile == "full" else 2_000)
    h3_nonexch = replace(h3_exch, noise={"entropy": ("normal", 0.30), "tta_disagreement": ("t3", sd_t3), "ensemble_disagreement": ("hetero", sd_het)})
    for n in (95, 100, 151, 250):
        sc.append(Scenario(f"H3_null_exch_n{n}", "H3", "null", n, t(1000), h3_exch, "three exchangeable detectors (global null)", resamples=res))
        sc.append(Scenario(f"H3_null_nonexch_n{n}", "H3", "null", n, t(1000 if n in (95, 250) else 500), h3_nonexch,
                           "TTA t3 noise, ensemble condition-dependent noise; SDs tuned so population AURC equals entropy's", resamples=res))
    sc.append(Scenario("H3_null_ties_n250", "H3", "null", 250, t(1000), replace(h3_exch, tie_grid=0.05), "exchangeable, scores rounded to 0.05 (ties)", resamples=res))
    sc.append(Scenario("H3_null_bootstrap_t_n100", "H3", "null", 100, t(150), h3_exch, "nested bootstrap-t sub-study (TTA; outer 999, inner 30)",
                       nested=(999, 30) if profile == "full" else (49, 5), resamples=res))
    for gain in (0.005, 0.01, 0.02):
        sd = tune_h3_sd(h3_exch, "tta_disagreement", gain, n=20_000 if profile == "full" else 2_000)
        spec = replace(h3_exch, noise={**h3_exch.noise, "tta_disagreement": ("normal", sd)})
        for n in (95, 250):
            sc.append(Scenario(f"H3_alt_tta{gain:.3f}_n{n}", "H3", "alternative", n, t(500), spec,
                               f"population AURC difference {gain:.3f} (TTA vs entropy); ensemble null", resamples=res))
    return sc


# -- report tables (read back from <out> and <out>.rows.jsonl) ---------------------------------

def load_results(path: str) -> tuple[dict, dict]:
    with open(path) as fh:
        report = json.load(fh)
    rows: dict = {}
    with open(path + ".rows.jsonl") as fh:
        for line in fh:
            rec = json.loads(line)
            rows.setdefault(rec["scenario"], []).extend(rec["rows"])
    for v in rows.values():
        v.sort(key=lambda r: r["seed"])
    return report, rows


def _members(hypothesis: str):
    return (REGIONS, "regions") if hypothesis == "H2" else (("tta_disagreement", "ensemble_disagreement"), "contrasts")


def _cell(x: np.ndarray, gate: float | None = None) -> str:
    r, p = len(x), float(np.mean(x))
    se = math.sqrt(p * (1 - p) / r)
    flag = " ⚠" if gate is not None and p > gate + 2 * math.sqrt(gate * (1 - gate) / r) else ""
    return f"{p:.3f} ± {se:.3f}{flag}"


def _family(rs: list, method: str, members, key, alpha: float = 0.05, directional: bool = True) -> np.ndarray:
    out = []
    for r in rs:
        p = np.array([r[key][m][method] for m in members])
        est = np.array([r[key][m]["fb_hat" if method == "p_fb" else "theta_hat"] for m in members])
        adj = stats.holm_adjust(p)
        out.append(bool(np.any((adj < alpha) & ((est > 0) if directional else True))))
    return np.array(out)


def gate_checks(report: dict, rows: dict, method: str = "p_pct") -> dict:
    """Acceptance (review §8.5): two-sided rejection rate <= alpha + 2 MC SE in every null scenario, member and alpha."""
    checks, failures = 0, []
    for sc in report["scenarios"]:
        if sc["kind"] != "null":
            continue
        members, key = _members(sc["hypothesis"])
        rs = rows[sc["scenario"]]
        for m in members:
            if method not in rs[0][key][m]:
                continue
            p = np.array([r[key][m][method] for r in rs])
            for a in ALPHAS:
                checks += 1
                rate, bound = float(np.mean(p < a)), a + 2 * math.sqrt(a * (1 - a) / len(p))
                if rate > bound:
                    failures.append({"scenario": sc["scenario"], "member": m, "alpha": a, "rate": rate, "bound": bound})
    return {"method": method, "checks": checks, "exceedances": failures,
            "expected_exceedances_if_exact": checks * (1 - norm.cdf(2.0))}


def render_tables(path: str) -> str:
    report, rows = load_results(path)
    scs = {s["scenario"]: s for s in report["scenarios"]}
    lines = []
    w = lines.append

    def header(cols):
        w("| " + " | ".join(cols) + " |")
        w("|" + "---|" * len(cols))

    # 1. null calibration, candidate method
    for hyp in ("H2", "H3"):
        members, key = _members(hyp)
        w(f"\n### Null calibration, {hyp}, percentile inversion (two-sided rejection rate ± MC SE; ⚠ = above α + 2 SE)\n")
        short = [m.split("_")[0].upper() if hyp == "H3" else m for m in members]
        header(["scenario", "n", "trials", "population θ"] + [f"{s} @0.05" for s in short]
               + ["max member @0.025", "max member @0.0167", "max member @0.01", "Holm FWE (claim)", "Holm FWE (two-sided)",
                  "mean θ̂ (member farthest from 0) ± MC SE", "tie mass"])
        for name, sc in scs.items():
            if sc["hypothesis"] != hyp or sc["kind"] != "null":
                continue
            rs = rows[name]
            pop = sc["population"]
            theta = ", ".join(f"{pop[m]['theta']:+.4f}" for m in members) if hyp == "H2" else f"{pop['theta_tta']:+.4f}, {pop['theta_ensemble']:+.4f}"
            cells = [_cell(np.array([r[key][m]["p_pct"] for r in rs]) < 0.05, 0.05) for m in members]
            worst = []
            for a in ALPHAS[1:]:
                rates = [np.array([r[key][m]["p_pct"] for r in rs]) < a for m in members]
                worst.append(_cell(max(rates, key=np.mean), a))
            tie = max(sc["members"][m]["tie_mass_mean"] for m in members)
            big = max(members, key=lambda m: abs(sc["members"][m]["theta_hat_mean"]))
            bias = f"{sc['members'][big]['theta_hat_mean']:+.4f} ± {sc['members'][big]['theta_hat_sd'] / math.sqrt(len(rs)):.4f}"
            w(f"| {name} | {sc['n']} | {len(rs)} | {theta} | " + " | ".join(cells + worst)
              + f" | {_cell(_family(rs, 'p_pct', members, key), 0.05)} | {_cell(_family(rs, 'p_pct', members, key, directional=False), 0.05)}"
              + f" | {bias} | {tie:.3f} |")

    # 2. alternatives on the same null trials
    w("\n### Alternatives on the same null trials (rejection rate at α = 0.05 / 0.0167, two-sided; H2: ET, H3: TTA)\n")
    header(["scenario", "trials", "percentile", "BCa", "BCa breakdowns", "permutation (sharp null)", "bootstrap-t (nested)"])
    for name, sc in scs.items():
        if sc["kind"] != "null":
            continue
        members, key = _members(sc["hypothesis"])
        m = "ET" if sc["hypothesis"] == "H2" else "tta_disagreement"
        rs = rows[name]

        def two(method):
            if method not in rs[0][key][m]:
                return "—"
            p = np.array([r[key][m][method] for r in rs])
            return f"{_cell(p < 0.05, 0.05)} / {_cell(p < 0.05 / 3, 0.05 / 3)}"
        brk = sum(r[key][m]["bca_status"] != "ok" for r in rs)
        w(f"| {name} | {len(rs)} | {two('p_pct')} | {two('p_bca')} | {brk} | {two('p_perm')} | {two('p_boot_t')} |")

    # 3. power
    for hyp in ("H2", "H3"):
        members, key = _members(hyp)
        w(f"\n### Power, {hyp} (directional claim: estimate > 0 and p < α; Holm over the family at 0.05)\n")
        header(["scenario", "n", "trials", "population θ"] + [f"{m} p<0.05" for m in members]
               + ["family: any claim (percentile)", "family: any claim (BCa)", f"95% CI covers population θ ({members[-1] if hyp == 'H2' else 'TTA'})"])
        for name, sc in scs.items():
            if sc["hypothesis"] != hyp or sc["kind"] != "alternative":
                continue
            rs = rows[name]
            pop = sc["population"]
            theta = ", ".join(f"{pop[m]['theta']:+.4f}" for m in members) if hyp == "H2" else f"{pop['theta_tta']:+.4f}, {pop['theta_ensemble']:+.4f}"
            cells = [_cell(np.array([(r[key][m]["p_pct"] < 0.05) and r[key][m]["theta_hat"] > 0 for r in rs])) for m in members]
            cm = "ET" if hyp == "H2" else "tta_disagreement"
            target = pop["ET"]["theta"] if hyp == "H2" else pop["theta_tta"]
            cover = np.array([r[key][cm]["ci_low"] <= target <= r[key][cm]["ci_high"] for r in rs])
            w(f"| {name} | {sc['n']} | {len(rs)} | {theta} | " + " | ".join(cells)
              + f" | {_cell(_family(rs, 'p_pct', members, key))} | {_cell(_family(rs, 'p_bca', members, key))} | {_cell(cover)} |")

    # 4. saturation
    w("\n### H2 saturation sweep (fixed M3 mechanism; n = 250): worst decile vs the fraction with Dice < 0.5\n")
    header(["scenario", "trials", "zero rate M0 / M3 (ET)", "population θ (WT, TC, ET)", "mean θ̂ ET", "tie mass ET",
            "ET claim, worst decile", "ET claim, fraction < 0.5", "population fraction gain ET",
            "family claim, worst decile", "family claim, fraction < 0.5"])
    for name, sc in scs.items():
        if sc["kind"] != "saturation":
            continue
        rs = rows[name]
        pop, mem = sc["population"], sc["members"]["ET"]
        wd = np.array([(r["regions"]["ET"]["p_pct"] < 0.05) and r["regions"]["ET"]["theta_hat"] > 0 for r in rs])
        fb = np.array([(r["regions"]["ET"]["p_fb"] < 0.05) and r["regions"]["ET"]["fb_hat"] > 0 for r in rs])
        w(f"| {name} | {len(rs)} | {mem['zero_rate_ref']:.3f} / {mem['zero_rate_new']:.3f} | "
          + ", ".join(f"{pop[m]['theta']:+.4f}" for m in REGIONS)
          + f" | {mem['theta_hat_mean']:+.4f} | {mem['tie_mass_mean']:.3f} | {_cell(wd)} | {_cell(fb)} | {pop['ET']['fraction_below_gain']:+.4f} | "
          + f"{_cell(_family(rs, 'p_pct', REGIONS, 'regions'))} | {_cell(_family(rs, 'p_fb', REGIONS, 'regions'))} |")

    # 5. CI correspondence, gate, cost
    pairs = [(sc["members"][m]["ci_check"]) for sc in scs.values() for m in sc["members"]]
    w(f"\n**p / CI correspondence (all {sum(len(rows[s]) for s in scs)} trials × members):** "
      f"p < 0.05 with a CI including 0: {sum(x['p_below_0.05_but_ci_includes_0'] for x in pairs)}; "
      f"CI excluding 0 with p ≥ 0.05: {sum(x['ci_excludes_0_but_p_at_least_0.05'] for x in pairs)}.")
    for meth in ("p_pct", "p_bca"):
        g = gate_checks(report, rows, meth)
        w(f"\n**Gate ({meth}):** {g['checks']} checks, {len(g['exceedances'])} above α + 2 SE "
          f"(≈ {g['expected_exceedances_if_exact']:.1f} expected by chance if exactly calibrated)"
          + "".join(f"\n- {e['scenario']} {e['member']} α = {e['alpha']:.4f}: {e['rate']:.4f} > {e['bound']:.4f}" for e in g["exceedances"]))
    gw = report["generated_with"]
    w(f"\n**Cost:** {sum(len(v) for v in rows.values())} trials; {gw['cpu_seconds_in_trials'] / 3600:.2f} CPU-hours inside trials; "
      f"wall {gw['wall_seconds'] / 3600:.2f} h with {gw['workers']} workers.")
    if report.get("benchmark"):
        w("\n| one analysis (single process) | seconds |\n|---|---|")
        for k, v in report["benchmark"].items():
            w(f"| {k} | {v} |")
    w(supplementary_tables(report, rows))
    return "\n".join(lines)


def _clustered(ind: np.ndarray) -> str:
    """Rate over (trials x members) indicators; the SE treats each trial as a cluster (members share patients)."""
    per_trial = ind.mean(axis=1)
    se = per_trial.std(ddof=1) / math.sqrt(len(per_trial)) if len(per_trial) > 1 else math.nan
    return f"{per_trial.mean():.4f} ± {se:.4f}"


def supplementary_tables(report: dict, rows: dict) -> str:
    """Pooled null calibration, the fraction-below sensitivity measure, H2's all-regions gain condition, degeneracy."""
    scs = {s["scenario"]: s for s in report["scenarios"]}
    lines = []
    w = lines.append
    high_f = ("_f08_", "_f10_", "_f12_", "_f15_", "_f25_")
    groups = [
        ("H2 exchangeable nulls, failures <= 5% (n = 100-250)",
         lambda s: s["hypothesis"] == "H2" and s["kind"] == "null" and "nonexch" not in s["scenario"]
         and s["scenario"] != "H2_null_perm_n250" and not any(f in s["scenario"] for f in high_f)),
        ("H2 non-exchangeable nulls (n = 100-250, incl. the permutation sub-study)",
         lambda s: s["scenario"].startswith("H2_null_nonexch") or s["scenario"] == "H2_null_perm_n250"),
        ("H2 exchangeable null, 8% failures (n = 250)", lambda s: "_f08_" in s["scenario"] and s["kind"] == "null"),
        ("H2 exchangeable nulls, 10-25% failures (n = 250)",
         lambda s: s["kind"] == "null" and any(f in s["scenario"] for f in high_f[1:])),
        ("H3 nulls, n = 95-100", lambda s: s["hypothesis"] == "H3" and s["kind"] == "null" and s["n"] <= 100),
        ("H3 nulls, n = 151", lambda s: s["hypothesis"] == "H3" and s["kind"] == "null" and s["n"] == 151),
        ("H3 nulls, n = 250 (incl. ties)", lambda s: s["hypothesis"] == "H3" and s["kind"] == "null" and s["n"] == 250),
    ]
    w("\n### Pooled null calibration, all members (two-sided rejection rate ± trial-clustered SE)\n")
    w("| group | scenarios | trials | method | α = 0.05 | 0.025 | 0.0167 | 0.01 |")
    w("|---|---|---|---|---|---|---|---|")
    for label, pick in groups:
        names = [n for n, s in scs.items() if pick(s)]
        if not names:
            continue  # a partial run (`--only`) may not cover the group
        hyp = scs[names[0]]["hypothesis"]
        members, key = _members(hyp)
        rs = [r for n in names for r in rows[n]]
        for meth in ("p_pct", "p_bca"):
            p = np.array([[r[key][m][meth] for m in members] for r in rs])
            cells = [_clustered(p < a) for a in ALPHAS]
            w(f"| {label} | {len(names)} | {len(rs)} | {'percentile' if meth == 'p_pct' else 'BCa'} | " + " | ".join(cells) + " |")

    w("\n### Fraction with Dice < 0.5 (sensitivity measure), percentile inversion, H2 exchangeable nulls (its population gain is 0 by symmetry)\n")
    w("| scenario | trials | max member @0.05 | max member @0.0167 | Holm FWE (two-sided) |")
    w("|---|---|---|---|---|")
    for name, sc in scs.items():
        if sc["hypothesis"] != "H2" or sc["kind"] != "null" or "nonexch" in name or name == "H2_null_perm_n250":
            continue
        rs = rows[name]
        rates = {a: max((np.array([r["regions"][m]["p_fb"] for r in rs]) < a for m in REGIONS), key=np.mean) for a in (0.05, 0.05 / 3)}
        w(f"| {name} | {len(rs)} | {_cell(rates[0.05], 0.05)} | {_cell(rates[0.05 / 3], 0.05 / 3)} | "
          f"{_cell(_family(rs, 'p_fb', REGIONS, 'regions', directional=False), 0.05)} |")

    w("\n### H2 gain condition of the intersection-union rule: all three regions' 95% CIs above 0 (non-inferiority not simulated)\n")
    w("| scenario | kind | trials | population θ (WT, TC, ET) | all three CIs above 0 |")
    w("|---|---|---|---|---|")
    for name, sc in scs.items():
        if sc["hypothesis"] != "H2" or (sc["kind"] == "null" and "nonexch" not in name):
            continue  # exchangeable nulls: the condition is checked by the null tables above
        rs = rows[name]
        allpos = np.array([all(r["regions"][m]["ci_low"] > 0 for m in REGIONS) for r in rs])
        theta = ", ".join(f"{sc['population'][m]['theta']:+.4f}" for m in REGIONS)
        w(f"| {name} | {sc['kind']} | {len(rs)} | {theta} | {_cell(allpos)} |")

    w("\n### Degenerate bootstrap distributions (every replicate equal; p = 1) and BCa statuses\n")
    w("| scenario | trials | degenerate (per member) | BCa not ok (per member) |")
    w("|---|---|---|---|")
    for name, sc in scs.items():
        members, key = _members(sc["hypothesis"])
        deg = {m: sc["members"][m]["degenerate"] for m in members}
        bad = {m: sum(r[key][m]["bca_status"] != "ok" for r in rows[name]) for m in members}
        if any(deg.values()) or any(bad.values()):
            w(f"| {name} | {len(rows[name])} | {deg} | {bad} |")
    return "\n".join(lines)


def population_check(path: str, n_h2: int = 200_000, n_h3: int = 50_000, seed: int = 777) -> str:
    """Population θ of every tuned scenario, recomputed on a larger sample with a seed not used for tuning."""
    report, _ = load_results(path)
    lines = ["| scenario | kind | tuned θ (tuning sample) | θ, independent sample | fraction < 0.5 gain, independent |", "|---|---|---|---|---|"]
    for sc in report["scenarios"]:
        if "exch_" in sc["scenario"] and "nonexch" not in sc["scenario"]:
            continue  # exchangeable arms or detectors: θ = 0 by symmetry
        spec = sc["spec"]
        if sc["hypothesis"] == "H2":
            pop = population_h2(H2Spec(**{**spec, "delta": tuple(spec["delta"])}), n=n_h2, seed=seed)
            old = ", ".join(f"{sc['population'][r]['theta']:+.4f}" for r in REGIONS)
            new = ", ".join(f"{pop[r]['theta']:+.4f}" for r in REGIONS)
            fb = ", ".join(f"{pop[r]['fraction_below_gain']:+.4f}" for r in REGIONS)
        else:
            pop = population_h3(H3Spec(**{**spec, "noise": {k: tuple(v) for k, v in spec["noise"].items()}}), n=n_h3, seed=seed)
            old = f"{sc['population']['theta_tta']:+.4f}, {sc['population']['theta_ensemble']:+.4f}"
            new, fb = f"{pop['theta_tta']:+.4f}, {pop['theta_ensemble']:+.4f}", "—"
        lines.append(f"| {sc['scenario']} | {sc['kind']} | {old} | {new} | {fb} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Synthetic calibration of the PROPOSED H2/H3 bootstrap inference")
    parser.add_argument("--profile", choices=("full", "quick"), default="full")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--only", nargs="*", help="run only scenarios whose names start with these prefixes")
    parser.add_argument("--out", help="results JSON (completed trials go to <out>.rows.jsonl)")
    parser.add_argument("--tables", metavar="RESULTS_JSON", help="print the report tables for a finished run and exit")
    parser.add_argument("--population-check", metavar="RESULTS_JSON", help="recompute tuned population values with an independent seed")
    parser.add_argument("--resume", action="store_true", help="reuse the trials already in <out>.rows.jsonl")
    parser.add_argument("--benchmark", action="store_true", help="also time one analysis at n = 250, single process")
    args = parser.parse_args(argv)
    if args.tables:
        print(render_tables(args.tables))
        return 0
    if args.population_check:
        print(population_check(args.population_check))
        return 0
    if not args.out:
        parser.error("--out is required unless --tables is given")
    started = time.perf_counter()
    scenarios = default_scenarios(args.profile)
    if args.only:
        scenarios = [s for s in scenarios if s.name.startswith(tuple(args.only))]
    rows_path = args.out + ".rows.jsonl"
    done: dict = {}
    if args.resume and os.path.exists(rows_path):
        with open(rows_path) as fh:
            for line in fh:
                rec = json.loads(line)
                done.setdefault(rec["scenario"], []).extend(rec["rows"])
    elif os.path.exists(rows_path):
        os.remove(rows_path)
    bench = benchmark(b=B_FINAL if args.profile == "full" else 199) if args.benchmark else None
    with open(rows_path, "a") as sink_fh:
        def sink(name, chunk_rows):
            sink_fh.write(json.dumps({"scenario": name, "rows": chunk_rows}) + "\n")
            sink_fh.flush()

        rows = run(scenarios, workers=args.workers, log=lambda m: print(m, flush=True), sink=sink, done=done)
    pops = {}
    for s in scenarios:
        if s.hypothesis == "H2":
            pops[s.name] = population_h2(s.spec, n=50_000 if args.profile == "full" else 5_000)
        else:
            pops[s.name] = population_h3(s.spec, n=20_000 if args.profile == "full" else 2_000)
    report = {
        "generated_with": {"profile": args.profile, "workers": args.workers, "b_final": B_FINAL, "seed_final": SEED_FINAL,
                           "numpy": np.__version__, "wall_seconds": time.perf_counter() - started, "resumed": bool(done),
                           "cpu_seconds_in_trials": float(sum(r["seconds"] for v in rows.values() for r in v))},
        "benchmark": bench,
        "index_matrix_sha256": {str(n): index_matrix_sha256(index_matrix(n, scenarios[0].resamples)) for n in sorted({s.n for s in scenarios})},
        "scenarios": [{**summarise(s, rows[s.name]), "population": pops[s.name], "spec": asdict(s.spec)} for s in scenarios],
    }
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    print(f"wrote {args.out} in {time.perf_counter() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
