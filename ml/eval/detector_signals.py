"""H3 detector signals from supplied predictions: the mechanism only (work-plan item L-2; proposed).

Per case and per region (WT, TC, ET), this module computes the components of two signals:

- **entropy:** Shannon entropy, in nats, of a supplied softmax map, summed over the voxels of
  a predicted region, optionally widened by a band. With several members, their probabilities
  are first combined by a method the caller names; that gives the predictive entropy.
- **pairwise Dice disagreement:** among member predictions the caller supplies, as seed
  models (`ensemble_disagreement`) or TTA passes (`tta_disagreement`).

It is separate from failure labels, AUROC/AURC and threshold fitting (`ml.eval.detection`),
the bootstrap and p-values (`ml.eval.stats`), calibration, and the hypothesis tests
(`ml.eval.hypotheses`). It imports none of them, and does not read the protocol register.

**No undecided choice has a default.** Each one is a keyword-only argument without a
default. Leaving it out raises TypeError; passing None, or a value outside the allowed set,
raises DetectorConfigError. The choices:
- which members, and so how many;
- how member probabilities are combined;
- the prediction whose regions the entropy is summed in;
- the band width and its connectivity;
- what an empty predicted region gives;
- what a pair of members that both predict a region empty gives;
- which regions are combined, and how.

They correspond to register entries that were not approved when this module was written:
`entropy_signal`, `entropy_band_voxels`, `ensemble_size`, `tta_passes` and `tta_disagreement`.
The values are passed in once decided, and every output row records the configuration used.

**Not here:**
- TTA pass generation (`tta_transforms`);
- the TC-volume signal;
- the case-level H3 input table (`results.DETECTOR_COLUMNS`), which needs the region
  combination, the H3 model and seed membership decided.

Only the signal store (`publish_signal_table`, `read_published_signals`) touches files.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import secrets
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.special import entr

from ml.eval import metrics

SIGNAL_IMPL_VERSION = "detector_signals.v1"

# Channel order of `inference.predict_case(..., return_probs=True)`: internal classes 0-3 = raw BraTS 0, 1, 2, 4.
INTERNAL_CLASSES = ("background", "necrotic_core", "edema", "enhancing")
N_CLASSES = len(INTERNAL_CLASSES)
MAX_ENTROPY_NATS = math.log(N_CLASSES)
PROBABILITY_ATOL = 1e-4  # numerical tolerance of the validity checks; not a methodological parameter

ENTROPY = "entropy"
DISAGREEMENT_SIGNALS = ("tta_disagreement", "ensemble_disagreement")
SIGNALS = (ENTROPY, *DISAGREEMENT_SIGNALS)  # names as in protocol.DETECTORS
AGGREGATION_METHODS = ("arithmetic_mean", "geometric_mean")
REGION_COMBINATIONS = ("mean", "max")
EMPTY_POLICIES = ("refuse", "undefined")  # or a number, assigned as the value
BAND_CONNECTIVITIES = (1, 2, 3)  # scipy.ndimage.generate_binary_structure(3, c): 6-, 18- or 26-neighbourhood
MEMBER_SEPARATOR = ";"
# Member IDs are unambiguous and survive a CSV round trip: a letter first, then letters, digits, "_", "." or "-";
# never a word CSV readers turn into a missing value, a number or a boolean; never two IDs differing only by case.
MEMBER_ID_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*")
RESERVED_MEMBER_IDS = frozenset({"na", "nan", "nat", "null", "none", "inf", "infinity", "true", "false"})
AGGREGATE_LABELS = "<aggregate>"  # region_labels_from value: labels predicted from the combined probabilities
RAW_FROM_INTERNAL = np.array([0, 1, 2, 4], dtype=np.uint8)

STATUS_OK = "ok"
STATUS_UNDEFINED_EMPTY_REGION = "undefined_empty_region"
STATUS_ASSIGNED_EMPTY_REGION = "assigned_empty_region"
STATUS_UNDEFINED_BOTH_EMPTY = "undefined_both_empty_pairs"
STATUS_ASSIGNED_BOTH_EMPTY = "assigned_both_empty_pairs"
STATUSES = (STATUS_OK, STATUS_UNDEFINED_EMPTY_REGION, STATUS_ASSIGNED_EMPTY_REGION, STATUS_UNDEFINED_BOTH_EMPTY,
            STATUS_ASSIGNED_BOTH_EMPTY)

CASE_KEYS = ("case_id", "cohort", "condition_id")
SIGNAL_KEY_COLUMNS = [*CASE_KEYS, "members", "signal", "region"]
SIGNAL_COLUMNS = SIGNAL_KEY_COLUMNS + ["value", "status", "n_voxels", "n_region_voxels", "n_members", "n_pairs",
                                       "n_both_empty_pairs", "config"]
# n_voxels: entropy rows, the voxels averaged over (region plus band); disagreement rows, the union of the members' regions.
# n_region_voxels: entropy rows, the predicted region itself; disagreement rows, the smallest member's region
# (0 means some member predicts the region empty). `members` lists the member IDs, sorted, joined by MEMBER_SEPARATOR.
_VALUE_TOL = 1e-3


class DetectorConfigError(ValueError):
    """An undecided choice was not supplied, or was supplied outside its allowed set."""


class DetectorInputError(ValueError):
    """Probabilities, labels or members are missing, malformed or inconsistent."""


class SignalUndefined(ValueError):
    """The signal is undefined for this case, and the supplied policy is to refuse."""


# -- validation ------------------------------------------------------------------------

def validate_probabilities(probs, *, spatial_shape=None) -> np.ndarray:
    """Check one softmax map of shape (4, D, H, W) and return it as float64.

    Every value must be finite and in [0, 1], and the classes must sum to 1 at every voxel,
    within PROBABILITY_ATOL. Raises DetectorInputError.
    """
    if probs is None:
        raise DetectorInputError("probabilities missing")
    p = np.asarray(probs)
    if p.ndim != 4 or p.shape[0] != N_CLASSES:
        raise DetectorInputError(f"probabilities must have shape ({N_CLASSES}, D, H, W); got {p.shape}")
    if p.size == 0:
        raise DetectorInputError("probabilities are empty")
    if not np.issubdtype(p.dtype, np.floating):
        raise DetectorInputError(f"probabilities must be floating point; got {p.dtype}")
    if spatial_shape is not None and tuple(p.shape[1:]) != tuple(spatial_shape):
        raise DetectorInputError(f"probability grid {tuple(p.shape[1:])} differs from {tuple(spatial_shape)}")
    p = np.asarray(p, dtype=np.float64)
    if not np.isfinite(p).all():
        raise DetectorInputError("probabilities hold non-finite values")
    if (p < 0).any() or (p > 1 + PROBABILITY_ATOL).any():
        raise DetectorInputError("probabilities outside [0, 1]")
    if np.abs(p.sum(axis=0) - 1.0).max() > PROBABILITY_ATOL:
        raise DetectorInputError(f"class probabilities do not sum to 1 (tolerance {PROBABILITY_ATOL})")
    return p


def _check_labels(labels, *, spatial_shape=None) -> np.ndarray:
    if labels is None:
        raise DetectorInputError("prediction labels missing")
    lab = np.asarray(labels)
    if lab.ndim != 3 or lab.size == 0:
        raise DetectorInputError(f"prediction labels must be a non-empty (D, H, W) volume; got shape {lab.shape}")
    if not np.issubdtype(lab.dtype, np.integer):
        raise DetectorInputError(f"prediction labels must be integers; got {lab.dtype}")
    if spatial_shape is not None and tuple(lab.shape) != tuple(spatial_shape):
        raise DetectorInputError(f"label grid {tuple(lab.shape)} differs from {tuple(spatial_shape)}")
    try:
        metrics.check_raw_brats(lab)
    except ValueError as exc:
        raise DetectorInputError(str(exc)) from exc
    return lab


def _region(labels: np.ndarray, region: str) -> np.ndarray:
    """Region mask of labels already checked as raw BraTS (avoids re-checking per region)."""
    return np.isin(labels, metrics.REGION_LABELS[region])


def _check_members(members, expected_members, *, minimum: int) -> list[str]:
    """The members named, all present, none extra; returned sorted so results do not depend on input order."""
    if expected_members is None or isinstance(expected_members, (str, bytes)) or not isinstance(expected_members, Sequence):
        raise DetectorConfigError("expected_members must list the member IDs explicitly")
    expected = list(expected_members)
    if len(expected) < minimum:
        raise DetectorConfigError(f"at least {minimum} members are needed; {len(expected)} named")
    if not all(member_id_ok(m) for m in expected):
        raise DetectorConfigError("member IDs must be non-empty strings that start with a letter and use only letters, digits, "
                                  f"'_', '.' or '-', and must not be one of {sorted(RESERVED_MEMBER_IDS)} in any case")
    if len({m.lower() for m in expected}) != len(expected):
        raise DetectorConfigError("expected_members holds duplicates (IDs differing only by case count as duplicates)")
    if not isinstance(members, Mapping):
        raise DetectorInputError("member inputs must be a mapping of member ID to array")
    missing = sorted(m for m in expected if members.get(m) is None)
    if missing:
        raise DetectorInputError(f"missing member input(s): {missing}")
    extra = sorted(set(members) - set(expected))
    if extra:
        raise DetectorInputError(f"member input(s) not in expected_members: {extra}")
    return sorted(expected)


def member_id_ok(member_id) -> bool:
    """Whether a member ID is unambiguous and survives a CSV round trip (MEMBER_ID_PATTERN, RESERVED_MEMBER_IDS)."""
    return (isinstance(member_id, str) and MEMBER_ID_PATTERN.fullmatch(member_id) is not None
            and member_id.lower() not in RESERVED_MEMBER_IDS)


def _check_labels_from(labels: np.ndarray, probs: np.ndarray, source: str) -> None:
    """The labels must be this distribution's prediction: its argmax, with voxels possibly set to 0 by a component filter."""
    raw = RAW_FROM_INTERNAL[np.argmax(probs, axis=0)]
    bad = int(((labels != raw) & (labels != 0)).sum())
    if bad:
        raise DetectorInputError(f"region_labels are not the prediction of {source}: {bad} voxel(s) disagree with its argmax "
                                 "outside connected-component removals")


def _check_policy(policy, *, name: str, low: float, high: float):
    if isinstance(policy, str):
        if policy not in EMPTY_POLICIES:
            raise DetectorConfigError(f"{name} must be one of {EMPTY_POLICIES} or a number in [{low}, {high}]; got {policy!r}")
        return policy
    if isinstance(policy, bool) or not isinstance(policy, (int, float, np.integer, np.floating)):
        raise DetectorConfigError(f"{name} must be supplied explicitly: one of {EMPTY_POLICIES} or a number in [{low}, {high}]")
    value = float(policy)
    if not (math.isfinite(value) and low <= value <= high):
        raise DetectorConfigError(f"{name} = {policy!r} is outside [{low}, {high}]")
    return value


def _check_band(band_voxels, band_connectivity) -> None:
    if isinstance(band_voxels, bool) or not isinstance(band_voxels, (int, np.integer)) or band_voxels < 0:
        raise DetectorConfigError("band_voxels must be a non-negative integer, supplied explicitly")
    if band_voxels == 0:
        if band_connectivity is not None:
            raise DetectorConfigError("band_connectivity applies only to a band wider than 0 voxels; pass None")
    elif band_connectivity not in BAND_CONNECTIVITIES:
        raise DetectorConfigError(f"band_connectivity must be one of {BAND_CONNECTIVITIES} when band_voxels > 0")


def _band(mask: np.ndarray, band_voxels: int, band_connectivity) -> np.ndarray:
    if band_voxels == 0 or not mask.any():
        return mask
    structure = ndi.generate_binary_structure(3, band_connectivity)
    return ndi.binary_dilation(mask, structure=structure, iterations=int(band_voxels))


# -- entropy ---------------------------------------------------------------------------

def voxel_entropy(probs) -> np.ndarray:
    """Shannon entropy in nats per voxel, -sum_c p log p with 0 log 0 = 0; values in [0, log 4]."""
    return entr(validate_probabilities(probs)).sum(axis=0)


def aggregate_probabilities(members: Mapping[str, np.ndarray], *, expected_members: Sequence[str], method: str) -> np.ndarray:
    """Combine member softmax maps into one (classes, D, H, W) distribution by the named method.

    `arithmetic_mean`: the mean of the members' probabilities.
    `geometric_mean`: the normalised geometric mean.
    Members are combined in sorted ID order, so the result does not depend on the mapping's order.
    """
    if method not in AGGREGATION_METHODS:
        raise DetectorConfigError(f"method must be one of {AGGREGATION_METHODS}, supplied explicitly; got {method!r}")
    ids = _check_members(members, expected_members, minimum=2)
    first = validate_probabilities(members[ids[0]])
    shape = first.shape[1:]
    if method == "arithmetic_mean":
        acc = first.copy()
        for m in ids[1:]:
            acc += validate_probabilities(members[m], spatial_shape=shape)
        return acc / len(ids)
    with np.errstate(divide="ignore"):
        acc = np.log(first)
        for m in ids[1:]:
            acc += np.log(validate_probabilities(members[m], spatial_shape=shape))
    g = np.exp(acc / len(ids))
    z = g.sum(axis=0)
    if (z <= 0).any():
        raise DetectorInputError("geometric mean undefined: at some voxel every class has probability 0 in some member")
    return g / z


@dataclass(frozen=True)
class RegionEntropy:
    """Entropy components of one region. They are sums and counts only; turning them into a value needs a policy."""

    region: str
    entropy_sum: float  # nats, over the voxels of the predicted region, widened by the band
    n_voxels: int  # voxels summed over
    n_region_voxels: int  # voxels of the predicted region itself, before any band


def entropy_components(probs, region_labels, *, band_voxels: int, band_connectivity) -> dict[str, RegionEntropy]:
    """Per region (WT, TC, ET): entropy summed inside the region of `region_labels`, widened by the band.

    `region_labels` (raw BraTS labels) is the prediction whose regions are used. For one model it is
    usually that model's own prediction; for several, the caller chooses it, because this module does not.
    """
    _check_band(band_voxels, band_connectivity)
    lab = _check_labels(region_labels)
    h = entr(validate_probabilities(probs, spatial_shape=lab.shape)).sum(axis=0)
    out = {}
    for region in metrics.REGIONS:
        own = _region(lab, region)
        mask = _band(own, band_voxels, band_connectivity)
        out[region] = RegionEntropy(region, float(h[mask].sum(dtype=np.float64)), int(mask.sum()), int(own.sum()))
    return out


def mean_entropy(component: RegionEntropy, *, empty_region) -> tuple[float, str]:
    """Mean entropy of one region, with an explicit treatment of an empty predicted region.

    `empty_region`:
    - "refuse": raise SignalUndefined;
    - "undefined": return NaN, with status undefined_empty_region;
    - a number in [0, log 4]: return it, with status assigned_empty_region.
    """
    policy = _check_policy(empty_region, name="empty_region", low=0.0, high=MAX_ENTROPY_NATS)
    if component.n_voxels > 0:
        return component.entropy_sum / component.n_voxels, STATUS_OK
    if policy == "refuse":
        raise SignalUndefined(f"predicted {component.region} is empty: entropy is undefined, and the policy is to refuse")
    if policy == "undefined":
        return math.nan, STATUS_UNDEFINED_EMPTY_REGION
    return policy, STATUS_ASSIGNED_EMPTY_REGION


# -- disagreement ----------------------------------------------------------------------

@dataclass(frozen=True)
class RegionPairwiseDice:
    """Pairwise Dice of one region among members, in sorted member order; NaN where both members predict it empty."""

    region: str
    members: tuple[str, ...]
    pair_dice: tuple[float, ...]
    both_empty: tuple[bool, ...]
    member_voxels: tuple[int, ...]
    union_voxels: int


def pairwise_dice_components(predictions: Mapping[str, np.ndarray], *, expected_members: Sequence[str]) -> dict[str, RegionPairwiseDice]:
    """Per region (WT, TC, ET): the Dice of every pair of member predictions (raw BraTS labels)."""
    ids = _check_members(predictions, expected_members, minimum=2)
    labels, shape = {}, None
    for m in ids:
        labels[m] = _check_labels(predictions[m], spatial_shape=shape)
        shape = labels[m].shape
    out = {}
    for region in metrics.REGIONS:
        masks = {m: _region(labels[m], region) for m in ids}
        sizes = {m: int(masks[m].sum()) for m in ids}
        dice, empty = [], []
        for a, b in combinations(ids, 2):
            if sizes[a] == 0 and sizes[b] == 0:
                dice.append(math.nan)
                empty.append(True)
            else:
                inter = int(np.logical_and(masks[a], masks[b]).sum())
                dice.append(2.0 * inter / (sizes[a] + sizes[b]))
                empty.append(False)
        union = int(np.logical_or.reduce([masks[m] for m in ids]).sum())
        out[region] = RegionPairwiseDice(region, tuple(ids), tuple(dice), tuple(empty), tuple(sizes[m] for m in ids), union)
    return out


def mean_pairwise_disagreement(component: RegionPairwiseDice, *, both_empty_pair) -> tuple[float, str]:
    """1 - mean pairwise Dice, with an explicit treatment of pairs in which both members predict the region empty.

    `both_empty_pair`:
    - "refuse": raise SignalUndefined if any such pair exists;
    - "undefined": return NaN, with status undefined_both_empty_pairs;
    - a number in [0, 1]: use it as those pairs' Dice, with status assigned_both_empty_pairs.
    """
    policy = _check_policy(both_empty_pair, name="both_empty_pair", low=0.0, high=1.0)
    dice = np.array(component.pair_dice, dtype=np.float64)
    empty = np.array(component.both_empty, dtype=bool)
    status = STATUS_OK
    if empty.any():
        if policy == "refuse":
            raise SignalUndefined(f"{int(empty.sum())} member pair(s) both predict {component.region} empty, and the policy is to refuse")
        if policy == "undefined":
            return math.nan, STATUS_UNDEFINED_BOTH_EMPTY
        dice = np.where(empty, policy, dice)
        status = STATUS_ASSIGNED_BOTH_EMPTY
    return float(1.0 - dice.mean()), status


# -- combining regions -----------------------------------------------------------------

def combine_regions(values: Mapping[str, float], *, regions: Sequence[str], method: str) -> float:
    """One number from several regions' values, by the named method ("mean" or "max"); refuses undefined values."""
    if method not in REGION_COMBINATIONS:
        raise DetectorConfigError(f"method must be one of {REGION_COMBINATIONS}, supplied explicitly; got {method!r}")
    if regions is None or isinstance(regions, str) or not isinstance(regions, Sequence):
        raise DetectorConfigError("regions must be listed explicitly, e.g. ('ET', 'TC')")
    regs = sorted(regions)
    if not regs or len(set(regs)) != len(regs) or any(r not in metrics.REGIONS for r in regs):
        raise DetectorConfigError(f"regions must be distinct members of {metrics.REGIONS}; got {list(regions)}")
    missing = [r for r in regs if r not in values]
    if missing:
        raise DetectorInputError(f"no value for region(s) {missing}")
    v = np.array([float(values[r]) for r in regs], dtype=np.float64)
    if not np.isfinite(v).all():
        raise SignalUndefined("an undefined region value cannot be combined; resolve the empty-region or both-empty policy first")
    return float(v.mean() if method == "mean" else v.max())


# -- per-case rows ---------------------------------------------------------------------

def _case_key(case: Mapping) -> dict:
    if not isinstance(case, Mapping):
        raise DetectorInputError(f"case must be a mapping with {list(CASE_KEYS)}")
    missing = [k for k in CASE_KEYS if not isinstance(case.get(k), str) or not case.get(k).strip()]
    if missing:
        raise DetectorInputError(f"case lacks {missing}")
    return {k: case[k] for k in CASE_KEYS}


def _config_json(config: dict) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def entropy_rows(case: Mapping, *, probabilities: Mapping[str, np.ndarray], expected_members: Sequence[str], aggregation,
                 region_labels, region_labels_from: str, band_voxels: int, band_connectivity, empty_region) -> list[dict]:
    """One row per region: the mean entropy of the members' (combined) softmax inside `region_labels`' regions.

    `aggregation` must be None for exactly one member, and one of AGGREGATION_METHODS for more.
    `region_labels_from` names whose prediction `region_labels` is:
    - a member ID (for one member, that member);
    - AGGREGATE_LABELS, for labels predicted from the combined probabilities.
    The labels are checked against that distribution's argmax (allowing voxels removed by a component filter),
    and the source is recorded in the configuration.
    """
    key = _case_key(case)
    _check_band(band_voxels, band_connectivity)
    policy = _check_policy(empty_region, name="empty_region", low=0.0, high=MAX_ENTROPY_NATS)
    ids = _check_members(probabilities, expected_members, minimum=1)
    allowed_sources = ids if len(ids) == 1 else [*ids, AGGREGATE_LABELS]
    if region_labels_from not in allowed_sources:
        raise DetectorConfigError(f"region_labels_from must name the source of region_labels, one of {allowed_sources}; "
                                  f"got {region_labels_from!r}")
    if len(ids) == 1:
        if aggregation is not None:
            raise DetectorConfigError("aggregation applies only to two or more members; pass None for one")
        probs = validate_probabilities(probabilities[ids[0]])
    else:
        probs = aggregate_probabilities(probabilities, expected_members=expected_members, method=aggregation)
    labels = _check_labels(region_labels, spatial_shape=probs.shape[1:])
    if len(ids) == 1 or region_labels_from == AGGREGATE_LABELS:
        source = probs  # the single member's probabilities, or the combined ones
    else:
        source = validate_probabilities(probabilities[region_labels_from])
    _check_labels_from(labels, source, region_labels_from)
    config = _config_json({"aggregation": aggregation, "band_voxels": int(band_voxels), "band_connectivity": band_connectivity,
                           "empty_region": policy, "region_labels_from": region_labels_from, "signal_impl": SIGNAL_IMPL_VERSION})
    rows = []
    for region, comp in entropy_components(probs, labels, band_voxels=band_voxels, band_connectivity=band_connectivity).items():
        value, status = mean_entropy(comp, empty_region=policy)
        rows.append({**key, "members": MEMBER_SEPARATOR.join(ids), "signal": ENTROPY, "region": region, "value": value,
                     "status": status, "n_voxels": comp.n_voxels, "n_region_voxels": comp.n_region_voxels, "n_members": len(ids),
                     "n_pairs": 0, "n_both_empty_pairs": 0, "config": config})
    return rows


def disagreement_rows(case: Mapping, *, signal: str, predictions: Mapping[str, np.ndarray], expected_members: Sequence[str],
                      both_empty_pair) -> list[dict]:
    """One row per region: 1 - mean pairwise Dice among the members' predictions.

    `signal` says what the members are: seed models (`ensemble_disagreement`) or TTA passes (`tta_disagreement`).
    """
    key = _case_key(case)
    if signal not in DISAGREEMENT_SIGNALS:
        raise DetectorConfigError(f"signal must be one of {DISAGREEMENT_SIGNALS}; got {signal!r}")
    policy = _check_policy(both_empty_pair, name="both_empty_pair", low=0.0, high=1.0)
    config = _config_json({"both_empty_pair": policy, "signal_impl": SIGNAL_IMPL_VERSION})
    rows = []
    for region, comp in pairwise_dice_components(predictions, expected_members=expected_members).items():
        value, status = mean_pairwise_disagreement(comp, both_empty_pair=policy)
        rows.append({**key, "members": MEMBER_SEPARATOR.join(comp.members), "signal": signal, "region": region, "value": value,
                     "status": status, "n_voxels": comp.union_voxels, "n_region_voxels": int(min(comp.member_voxels)),
                     "n_members": len(comp.members), "n_pairs": len(comp.pair_dice), "n_both_empty_pairs": int(sum(comp.both_empty)),
                     "config": config})
    return rows


# -- table -----------------------------------------------------------------------------

def validate_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Integrity checks on signal rows, in the same issue format as `results.validate_per_case`. Nothing is dropped."""
    issues: list[tuple[str, str, int, str]] = []

    def add(check, severity, mask_or_n, detail=""):
        n = int(mask_or_n.sum()) if hasattr(mask_or_n, "sum") else int(mask_or_n)
        issues.append((check, severity if n else "ok", n, detail))

    missing = [c for c in SIGNAL_COLUMNS if c not in df.columns]
    add("required columns present", "error", len(missing), ", ".join(missing))
    if missing:
        return pd.DataFrame(issues, columns=["check", "severity", "n", "detail"])
    add("duplicate (case, cohort, condition, members, signal, region) keys", "error", df.duplicated(SIGNAL_KEY_COLUMNS))
    add("empty case_id", "error", df["case_id"].astype(str).str.strip().eq(""))
    add("unknown signal", "error", ~df["signal"].isin(SIGNALS))
    add("unknown region", "error", ~df["region"].isin(metrics.REGIONS))
    add("unknown status", "error", ~df["status"].isin(STATUSES))
    value = pd.to_numeric(df["value"], errors="coerce")
    counts = {c: pd.to_numeric(df[c], errors="coerce") for c in ("n_voxels", "n_region_voxels", "n_members", "n_pairs", "n_both_empty_pairs")}
    bad = pd.Series(False, index=df.index)
    for v in counts.values():
        bad |= ~np.isfinite(v) | (v < 0) | (v != np.floor(v))
    add("counts not non-negative integers", "error", bad)
    listed = df["members"].astype(str).str.split(MEMBER_SEPARATOR)
    add("members disagree with n_members", "error", listed.map(len) != counts["n_members"])
    add("members not a sorted list of valid, distinct member IDs", "error",
        ~listed.map(lambda ids: all(member_id_ok(m) for m in ids) and ids == sorted(ids) and len({m.lower() for m in ids}) == len(ids)))
    undefined = df["status"].isin({STATUS_UNDEFINED_EMPTY_REGION, STATUS_UNDEFINED_BOTH_EMPTY})
    add("undefined status with a value, or a value missing", "error", undefined != value.isna())
    ent = df["signal"].eq(ENTROPY)
    add("entropy outside [0, log 4]", "error", ent & value.notna() & ((value < -_VALUE_TOL) | (value > MAX_ENTROPY_NATS + _VALUE_TOL)))
    add("entropy rows: status disagrees with the voxel count", "error",
        ent & (df["status"].eq(STATUS_OK) != counts["n_voxels"].gt(0)))
    add("entropy rows with a disagreement status", "error", ent & df["status"].isin({STATUS_UNDEFINED_BOTH_EMPTY, STATUS_ASSIGNED_BOTH_EMPTY}))
    dis = df["signal"].isin(DISAGREEMENT_SIGNALS)
    nm, npairs, nboth = counts["n_members"], counts["n_pairs"], counts["n_both_empty_pairs"]
    add("disagreement rows: fewer than 2 members or wrong pair count", "error", dis & ((nm < 2) | (npairs != nm * (nm - 1) / 2)))
    add("disagreement outside [0, 1]", "error", dis & value.notna() & ((value < 0) | (value > 1)))
    add("disagreement rows: status disagrees with the both-empty pair count", "error",
        dis & (df["status"].eq(STATUS_OK) != nboth.eq(0)) | dis & (nboth > npairs))
    add("disagreement rows with an entropy status", "error", dis & df["status"].isin({STATUS_UNDEFINED_EMPTY_REGION, STATUS_ASSIGNED_EMPTY_REGION}))
    configs = {c: _parse_config(c) for c in df["config"].astype(str).unique()}
    cfg = df["config"].astype(str).map(configs)
    add("configuration not of this implementation, or keys wrong for the signal", "error",
        pd.Series([_config_problem(s, c) for s, c in zip(df["signal"], cfg)], index=df.index))
    add("status disagrees with the policy in the configuration", "error",
        pd.Series([_status_problem(s, st, v, n, c) for s, st, v, n, c in zip(df["signal"], df["status"], value, counts["n_members"], cfg)],
                  index=df.index))
    mixed = df.groupby(["signal", "members"])["config"].nunique()
    add("more than one configuration per signal and member set in one table", "error", int((mixed > 1).sum()),
        ", ".join(s for s, _ in mixed[mixed > 1].index))
    across = df.groupby("signal")["config"].nunique()
    add("signals whose configuration differs between member sets (allowed; each set is consistent)", "info",
        int((across > 1).sum()), ", ".join(across[across > 1].index))
    add("rows with an undefined value (kept, never dropped)", "info", undefined)
    return pd.DataFrame(issues, columns=["check", "severity", "n", "detail"])


_ENTROPY_CONFIG_KEYS = frozenset({"aggregation", "band_voxels", "band_connectivity", "empty_region", "region_labels_from", "signal_impl"})
_DISAGREEMENT_CONFIG_KEYS = frozenset({"both_empty_pair", "signal_impl"})


def _parse_config(text: str):
    try:
        cfg = json.loads(text)
    except (TypeError, ValueError):
        return None
    return cfg if isinstance(cfg, dict) else None


def _config_problem(signal, cfg) -> bool:
    if cfg is None or cfg.get("signal_impl") != SIGNAL_IMPL_VERSION:
        return True
    expected = _ENTROPY_CONFIG_KEYS if signal == ENTROPY else _DISAGREEMENT_CONFIG_KEYS if signal in DISAGREEMENT_SIGNALS else None
    return expected is None or set(cfg) != expected


def _status_problem(signal, status, value, n_members, cfg) -> bool:
    """A row's status must be what its configuration's policy produces; aggregation must match the member count."""
    if cfg is None:
        return True
    if signal == ENTROPY:
        policy = cfg.get("empty_region")
        if (n_members == 1) != (cfg.get("aggregation") is None):
            return True
        undefined, assigned = STATUS_UNDEFINED_EMPTY_REGION, STATUS_ASSIGNED_EMPTY_REGION
    else:
        policy = cfg.get("both_empty_pair")
        undefined, assigned = STATUS_UNDEFINED_BOTH_EMPTY, STATUS_ASSIGNED_BOTH_EMPTY
    if status == undefined:
        return policy != "undefined"
    if status == assigned:
        if isinstance(policy, bool) or not isinstance(policy, (int, float)):
            return True
        # entropy: the assigned number is the row's value; disagreement: it is the Dice given to both-empty pairs
        return signal == ENTROPY and not (math.isfinite(value) and value == float(policy))
    return False


# -- publication -----------------------------------------------------------------------
#
# A signal store is a directory of immutable generations and one pointer:
#   gen-<sha>.csv            the table; <sha> is the SHA-256 of its bytes (content-addressed)
#   gen-<sha>.manifest.json  its manifest, a deterministic summary that can be recomputed from the table
#   CURRENT.json             the published generation: both file names, both hashes, and the previous generation
#
# Generation files appear only complete. Each is written to a hidden temporary file and flushed, then hard-linked to
# its final name; the link fails rather than overwrite. Generation files are never replaced or deleted.
# Publication is one atomic replacement of CURRENT.json. A reader trusts nothing it has not hashed:
# - the pointer names the manifest's hash;
# - the table's name is its own hash;
# - the manifest must equal the one recomputed from the table bytes it hashed;
# - the rows must pass `validate_signals`.
# Any mismatch raises StoreIntegrityError. An interruption at any step leaves CURRENT.json naming the previous
# complete generation, or nothing before the first publication. An unpublished generation's files are complete but
# unreferenced, and temporary files are never read.

STORE_FORMAT = "detector_signals.store.v1"
POINTER_NAME = "CURRENT.json"
_GENERATION = re.compile(r"[0-9a-f]{64}")
_TEXT_COLUMNS = [*CASE_KEYS, "members", "signal", "region", "status", "config"]


class PublicationError(RuntimeError):
    """Publication refused or interrupted; the previously published generation, if any, is unchanged."""


class StoreIntegrityError(RuntimeError):
    """A pointer, manifest or table fails verification; nothing is returned."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _table_name(generation: str) -> str:
    return f"gen-{generation}.csv"


def _manifest_name(generation: str) -> str:
    return f"gen-{generation}.manifest.json"


def _as_table(rows) -> pd.DataFrame:
    table = pd.DataFrame(rows if isinstance(rows, pd.DataFrame) else list(rows))
    for c in SIGNAL_COLUMNS:
        if c not in table.columns:
            table[c] = np.nan
    return table[SIGNAL_COLUMNS]


def _table_bytes(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False, lineterminator="\n").encode("utf-8")


def _parse_table(data: bytes) -> pd.DataFrame:
    """Parse exactly the bytes that were hashed: text columns stay text, floats round-trip exactly."""
    return pd.read_csv(io.BytesIO(data), dtype={c: str for c in _TEXT_COLUMNS}, keep_default_na=False,
                       na_values={"value": [""]}, float_precision="round_trip")


def _manifest(table: pd.DataFrame, generation: str) -> dict:
    """Deterministic summary of a parsed table: no timestamps, paths or case IDs."""
    return {
        "store_format": STORE_FORMAT,
        "signal_impl": SIGNAL_IMPL_VERSION,
        "table": _table_name(generation),
        "output_sha256": generation,
        "columns": list(table.columns),
        "n_rows": int(len(table)),
        "rows_by_signal": {s: int(n) for s, n in table["signal"].value_counts().sort_index().items()},
        "configs": {f"{s} [{m}]": json.loads(c) for (s, m), c in table.groupby(["signal", "members"])["config"].first().items()},
        "statuses": {s: int(n) for s, n in table["status"].value_counts().sort_index().items()},
    }


def _manifest_bytes(manifest: dict) -> bytes:
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _fsync_dir(directory: Path) -> None:
    """Best effort: some filesystems refuse a directory fsync. Readers verify hashes, so a lost flush is detected, not trusted."""
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _write_temporary(directory: Path, stem: str, data: bytes) -> Path:
    """A hidden, flushed temporary file holding `data`; removed again if anything fails before it is returned."""
    tmp = directory / f".{stem}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
    except BaseException:
        _remove(tmp)
        raise
    return tmp


def _remove(path) -> None:
    if path is not None:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


def _create_immutable(path: Path, data: bytes) -> None:
    """Create `path` holding exactly `data`, complete or not at all; never replace an existing file."""
    tmp = None
    try:
        tmp = _write_temporary(path.parent, path.name, data)
        try:
            os.link(tmp, path)
        except FileExistsError:
            if _sha256(path.read_bytes()) != _sha256(data):
                raise PublicationError(f"{path.name} already exists with different content; it is never replaced") from None
        _fsync_dir(path.parent)
    finally:
        _remove(tmp)


def _read_pointer(store: Path):
    """The parsed pointer and its raw bytes, or (None, None) before the first publication."""
    try:
        raw = (store / POINTER_NAME).read_bytes()
    except FileNotFoundError:
        return None, None
    try:
        pointer = json.loads(raw)
    except ValueError as exc:
        raise StoreIntegrityError(f"{POINTER_NAME} is not valid JSON") from exc
    if not isinstance(pointer, dict) or pointer.get("store_format") != STORE_FORMAT:
        raise StoreIntegrityError(f"{POINTER_NAME} is not a {STORE_FORMAT} pointer")
    generation = pointer.get("generation")
    if not isinstance(generation, str) or not _GENERATION.fullmatch(generation):
        raise StoreIntegrityError(f"{POINTER_NAME} names no valid generation")
    if pointer.get("table") != _table_name(generation) or pointer.get("manifest") != _manifest_name(generation):
        raise StoreIntegrityError(f"{POINTER_NAME} names files that are not its generation's")
    if not isinstance(pointer.get("manifest_sha256"), str) or not _GENERATION.fullmatch(pointer["manifest_sha256"]):
        raise StoreIntegrityError(f"{POINTER_NAME} carries no valid manifest hash")
    return pointer, raw


def _verified_generation(store: Path, generation: str, manifest_sha256=None):
    """Read and verify one generation; returns (table, manifest) or raises StoreIntegrityError."""
    if not isinstance(generation, str) or not _GENERATION.fullmatch(generation):
        raise StoreIntegrityError(f"not a generation ID: {generation!r}")
    try:
        data = (store / _table_name(generation)).read_bytes()
        manifest_raw = (store / _manifest_name(generation)).read_bytes()
    except FileNotFoundError as exc:
        raise StoreIntegrityError(f"generation file missing: {Path(exc.filename).name}") from exc
    if _sha256(data) != generation:
        raise StoreIntegrityError("table bytes do not match the generation's hash")
    if manifest_sha256 is not None and _sha256(manifest_raw) != manifest_sha256:
        raise StoreIntegrityError("manifest bytes do not match the hash the pointer records")
    try:
        manifest = json.loads(manifest_raw)
        table = _parse_table(data)
    except ValueError as exc:
        raise StoreIntegrityError(f"generation cannot be parsed: {exc}") from exc
    if list(table.columns) != SIGNAL_COLUMNS:
        raise StoreIntegrityError("table columns are not the signal table's")
    if manifest != _manifest(table, generation):
        raise StoreIntegrityError("manifest differs from the one recomputed from the table")
    issues = validate_signals(table)
    errors = issues[(issues["severity"] == "error") & (issues["n"] > 0)]
    if not errors.empty:
        raise StoreIntegrityError("published rows fail validation: " + "; ".join(errors["check"]))
    return table, manifest


def publish_signal_table(rows, store) -> dict:
    """Validate the rows, write them as a new immutable generation of `store`, then publish it; returns the pointer.

    - **Validation failure:** nothing is written, not even the directory.
    - **Interruption at any step:** the previous generation stays published.
    - **Refused:** a store whose current pointer fails verification, and a pointer changed by someone else while
      publishing (one writer per store is assumed; this only detects a race).
    - **Identical content:** publishing the current generation again changes nothing.
    """
    table = _as_table(rows)
    issues = validate_signals(table)
    errors = issues[(issues["severity"] == "error") & (issues["n"] > 0)]
    if not errors.empty:
        raise DetectorInputError("validation failed; nothing written: " + "; ".join(errors["check"]))
    data = _table_bytes(table)
    generation = _sha256(data)
    manifest = _manifest(_parse_table(data), generation)
    manifest_raw = _manifest_bytes(manifest)
    store = Path(store)
    store.mkdir(parents=True, exist_ok=True)
    current, current_raw = _read_pointer(store)
    if current is not None:
        _verified_generation(store, current["generation"], current["manifest_sha256"])  # never publish over a corrupt store
        if current["generation"] == generation:
            return current
    _create_immutable(store / _table_name(generation), data)
    _create_immutable(store / _manifest_name(generation), manifest_raw)
    _verified_generation(store, generation, _sha256(manifest_raw))
    pointer = {
        "store_format": STORE_FORMAT,
        "generation": generation,
        "table": _table_name(generation),
        "manifest": _manifest_name(generation),
        "manifest_sha256": _sha256(manifest_raw),
        "previous": current["generation"] if current else None,
        "sequence": (current["sequence"] + 1) if current else 1,
    }
    tmp = None
    try:
        tmp = _write_temporary(store, POINTER_NAME, _manifest_bytes(pointer))
        _, now_raw = _read_pointer(store)
        if now_raw != current_raw:
            raise PublicationError(f"{POINTER_NAME} changed while publishing; nothing published (one writer per store)")
        os.replace(tmp, store / POINTER_NAME)
        tmp = None
        _fsync_dir(store)
    finally:
        _remove(tmp)
    return pointer


def read_published_signals(store, *, generation=None):
    """The published table and its manifest, after verifying both; or, with `generation`, that older generation.

    Raises StoreIntegrityError on any mismatch, and FileNotFoundError when nothing has been published.
    """
    store = Path(store)
    if generation is not None:
        return _verified_generation(store, generation)
    pointer, _ = _read_pointer(store)
    if pointer is None:
        raise FileNotFoundError(f"nothing published in {store.name}: no {POINTER_NAME}")
    return _verified_generation(store, pointer["generation"], pointer["manifest_sha256"])
