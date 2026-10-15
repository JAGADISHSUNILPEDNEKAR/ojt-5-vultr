"""Input similarity: does this study resemble the data the model was evaluated on?

The segmentation model's known failure domain is BraTS-SSA, and that domain is
**geometrically identical** to the training domain — same 240×240×155 grid, same
1.0 mm spacing, same skull stripping. A geometry guard cannot see it. What does
differ is acquisition quality, which shows up as tissue contrast.

The statistic is the **bulk fraction** of the foreground intensity
distribution, per modality:

    bulk_fraction = IQR / (p95 − p5)

how much of the distribution's spread sits in its central half. Lower tissue
contrast moves mass out of the bulk and into the tails, so the ratio falls.
Being a ratio of two spreads it is invariant to any affine rescaling of
intensity (to within float rounding), so it cannot be moved by a scanner's
gain, by rescale factors in the header, or by the per-case z-score the model's
own preprocessing applies. That is the point: it measures distribution shape,
which is what the acquisition changes, and nothing else.

This is an **indicative** comparison against a small reference set, not a
validated out-of-distribution detector, and it never gates a job. See
docs/input_domain_check.md for the measured evidence and its limits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

# Modalities the statistic is computed over, in a fixed order.
DOMAIN_MODALITIES: tuple[str, ...] = ("t1", "t1ce", "t2", "flair")

REFERENCE_PATH = Path(__file__).resolve().parents[3] / "docs" / "input_domain_reference.json"


@dataclass(frozen=True)
class ModalityFeatures:
    """Distribution-shape features of one modality's brain foreground."""

    bulk_fraction: float
    brain_fraction: float


def modality_features(volume: np.ndarray) -> ModalityFeatures:
    """Bulk fraction and brain fraction of a single modality volume.

    Foreground is ``volume != 0``, matching the definition the model's own
    preprocessing uses for normalization. A volume with too few foreground
    voxels to form percentiles, or with no spread at all, yields a NaN bulk
    fraction rather than a fabricated number.
    """
    foreground = volume[volume != 0]
    brain_fraction = float(foreground.size / volume.size) if volume.size else 0.0

    if foreground.size < 100:
        return ModalityFeatures(bulk_fraction=float("nan"), brain_fraction=brain_fraction)

    p5, p25, p75, p95 = (float(v) for v in np.percentile(foreground, [5, 25, 75, 95]))
    spread = p95 - p5
    if not spread > 0.0:
        return ModalityFeatures(bulk_fraction=float("nan"), brain_fraction=brain_fraction)

    return ModalityFeatures(
        bulk_fraction=(p75 - p25) / spread,
        brain_fraction=brain_fraction,
    )


def case_features(volumes: dict[str, np.ndarray]) -> dict[str, ModalityFeatures]:
    """Features for every modality present, keyed by modality."""
    return {
        modality: modality_features(volumes[modality])
        for modality in DOMAIN_MODALITIES
        if modality in volumes
    }


@lru_cache(maxsize=1)
def load_reference() -> dict | None:
    """The committed reference statistics, or None when they are not present.

    A missing reference is not an error: the check reports that it could not be
    made rather than inventing a comparison.
    """
    try:
        return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@dataclass(frozen=True)
class DomainAssessment:
    """How this study's distribution shape compares to the reference set."""

    status: str
    mean_bulk_fraction: float | None
    per_modality: dict[str, float]
    reference_range: list[float] | None
    reference_n: int | None
    comparison_domain: str | None
    comparison_range: list[float] | None
    detail: str

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "mean_bulk_fraction": self.mean_bulk_fraction,
            "per_modality_bulk_fraction": self.per_modality,
            "reference_range": self.reference_range,
            "reference_n": self.reference_n,
            "comparison_domain": self.comparison_domain,
            "comparison_range": self.comparison_range,
            "detail": self.detail,
        }


_UNAVAILABLE_DETAIL = (
    "No input-similarity comparison was made for this study, so nothing is "
    "claimed about how well it matches the data the model was evaluated on."
)


def assess(volumes: dict[str, np.ndarray]) -> DomainAssessment:
    """Compare a case's distribution shape against the committed reference.

    Four statuses, and none of them gates the job:

    * ``below_reference``   — the statistic is under the reference range. On the
      studies measured so far this is where every BraTS-SSA study fell, so it
      raises the likelihood that this study resembles the degradation domain.
    * ``within_reference``  — inside the range. Not a clean bill of health: the
      check has not been shown to catch every shifted study.
    * ``above_reference``   — over the range. Unmeasured territory; the
      degradation domain sat below, not above.
    * ``not_available``     — no reference, or the statistic could not be formed.
    """
    reference = load_reference()
    features = case_features(volumes)

    usable = {
        modality: f.bulk_fraction
        for modality, f in features.items()
        if np.isfinite(f.bulk_fraction)
    }

    if reference is None or not usable:
        return DomainAssessment(
            status="not_available",
            mean_bulk_fraction=None,
            per_modality={m: round(v, 6) for m, v in usable.items()},
            reference_range=None,
            reference_n=None,
            comparison_domain=None,
            comparison_range=None,
            detail=_UNAVAILABLE_DETAIL,
        )

    # Every modality the reference was built over must be present, or the mean
    # would be taken over a different set of modalities than the range describes.
    if set(usable) != set(DOMAIN_MODALITIES):
        missing = sorted(set(DOMAIN_MODALITIES) - set(usable))
        return DomainAssessment(
            status="not_available",
            mean_bulk_fraction=None,
            per_modality={m: round(v, 6) for m, v in usable.items()},
            reference_range=None,
            reference_n=None,
            comparison_domain=None,
            comparison_range=None,
            detail=(
                "The reference range is defined over all four modalities, and "
                f"{', '.join(missing)} could not be measured for this study, so no "
                "comparison was made."
            ),
        )

    mean_bulk = float(np.mean([usable[m] for m in DOMAIN_MODALITIES]))
    ref_block = reference.get("reference", {})
    cmp_block = reference.get("comparison", {})
    low, high = reference.get("observed_separation", {}).get("reference_range", [None, None])
    reference_n = ref_block.get("n")
    comparison_domain = cmp_block.get("domain")
    comparison_range = reference.get("observed_separation", {}).get("comparison_range")

    if low is None or high is None:
        status, detail = "not_available", _UNAVAILABLE_DETAIL
    elif mean_bulk < low:
        status = "below_reference"
        detail = (
            f"This study's intensity distribution is narrower than every one of the "
            f"{reference_n} reference studies ({ref_block.get('domain')}). Lower tissue "
            f"contrast is the direction in which this model's measured degradation "
            f"domain ({comparison_domain}) sits, and all "
            f"{cmp_block.get('n')} of those studies fell below this range too. Treat the "
            f"segmentation and every prediction derived from it as less reliable on this "
            f"study. This is an indicative similarity check from a small reference set, "
            f"not a validated detector, and it is not a verdict about this study."
        )
    elif mean_bulk > high:
        status = "above_reference"
        detail = (
            f"This study's intensity distribution is wider than every one of the "
            f"{reference_n} reference studies. The measured degradation domain sat "
            f"below the reference range rather than above it, so nothing has been "
            f"measured about studies in this direction and no reliability claim is "
            f"made either way."
        )
    else:
        status = "within_reference"
        detail = (
            f"This study's intensity distribution sits inside the range of the "
            f"{reference_n} reference studies. That is not a clean bill of health: the "
            f"check compares distribution shape only, the reference set is small, and "
            f"it has not been shown to catch every shifted study."
        )

    return DomainAssessment(
        status=status,
        mean_bulk_fraction=round(mean_bulk, 6),
        per_modality={m: round(usable[m], 6) for m in DOMAIN_MODALITIES},
        reference_range=[low, high] if low is not None else None,
        reference_n=reference_n,
        comparison_domain=comparison_domain,
        comparison_range=comparison_range,
        detail=detail,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Slot plausibility
# ─────────────────────────────────────────────────────────────────────────────
#
# The highest-severity silent failure in the application: a reader uploads
# T1ce into the T2 slot and gets a confident, completely invalid segmentation
# with no warning at all. Slot-based identity is the honest design — the slots
# are the reader's declaration and this check never overrides one — but a
# declaration that contradicts the images should not pass in silence.
#
# What the check is
# -----------------
# Five ordering relations between the four volumes, each one a physical fact
# about brain MRI rather than a fitted threshold. The volumes are
# co-registered, so they can be compared voxel for voxel; each is
# percentile-normalised to [0, 1] first, which makes every relation invariant
# to intensity scaling, to scanner gain and to the per-case z-score the
# model's own preprocessing applies.
#
# A relation either holds or it inverts. There is no tuned margin and nothing
# was fitted, so there is no threshold to overfit to fifteen studies.
#
# What it catches, measured
# -------------------------
# Every study on local disk (7 × BraTS 2021, 6 × BraTS-SSA, 2 × BraTS 2024
# post-treatment) was evaluated in its correct assignment and in all 23 wrong
# permutations of its four slots — 360 evaluations. See
# docs/slot_plausibility_check.md.
#
#     correct assignments flagged          0 of 15
#     single-pair swaps caught            61 of 90
#       T1ce <-> T2    15 of 15     <- the failure this check exists for
#       T2   <-> FLAIR 15 of 15
#       T1   <-> T2    15 of 15
#       T1   <-> FLAIR 10 of 15
#       T1ce <-> FLAIR  5 of 15
#       T1   <-> T1ce    1 of 15     <- effectively invisible
#
# The blind spot is not incidental and it is stated wherever the result is:
# T1 and T1ce differ only where contrast enhances, which is a small fraction
# of voxels, so no relation over whole-volume intensity ordering can separate
# them. A `plausible` result is the absence of a contradiction, never a
# confirmation that the slots are right.

#: Minimum voxels in the shared four-modality foreground. Below this the
#: percentiles the relations rest on are not stable enough to assert anything.
SLOT_MIN_SHARED_VOXELS = 10_000

#: Quantile defining "the brightest voxels of a slot" for the conditional
#: relations. The top 2%: large enough to be a population rather than noise,
#: small enough to be dominated by CSF and lesion rather than by white matter.
SLOT_BRIGHT_QUANTILE = 98.0

#: What each relation asserts, in the reader's language. The ``catches`` note
#: is measured, not claimed — see the table above.
SLOT_RELATIONS: tuple[dict[str, str], ...] = (
    {
        "id": "t2_bright_tail",
        "asserts": (
            "The T2 slot has the most prominent bright tail of the T1, T2 and "
            "FLAIR slots, because CSF is brightest on T2."
        ),
    },
    {
        "id": "flair_suppresses_csf",
        "asserts": (
            "The brightest voxels of the T2 slot are darker in the FLAIR slot "
            "than FLAIR's own brightest voxels are in T2, because FLAIR "
            "suppresses CSF and T2 does not."
        ),
    },
    {
        "id": "t1_pair_coheres",
        "asserts": (
            "The T1 and T1ce slots agree with each other more closely than the "
            "T1 slot agrees with the T2 slot, because T1 and T1ce are the same "
            "weighting with and without contrast."
        ),
    },
    {
        "id": "t1ce_pair_coheres",
        "asserts": (
            "The T1 and T1ce slots agree with each other more closely than the "
            "T1ce slot agrees with the T2 slot, for the same reason."
        ),
    },
    {
        "id": "csf_dark_on_t1",
        "asserts": (
            "The brightest voxels of the T2 slot are darker in the T1 slot than "
            "the brightest voxels of the FLAIR slot are, because CSF is bright "
            "on T2 and dark on T1."
        ),
    },
)

#: Measured detection per single-pair swap, over the 15 local studies. Shipped
#: as a constant because `docs/` is not in the deployment image; the artifact
#: it is copied from is asserted against it in
#: `tests/test_slot_plausibility.py`.
SLOT_SWAP_DETECTION: tuple[dict[str, Any], ...] = (
    {"swap": ("t1ce", "t2"), "caught": 15, "of": 15},
    {"swap": ("t2", "flair"), "caught": 15, "of": 15},
    {"swap": ("t1", "t2"), "caught": 15, "of": 15},
    {"swap": ("t1", "flair"), "caught": 10, "of": 15},
    {"swap": ("t1ce", "flair"), "caught": 5, "of": 15},
    {"swap": ("t1", "t1ce"), "caught": 1, "of": 15},
)

SLOT_EVIDENCE = (
    "Measured on the 15 studies available locally (7 BraTS 2021, 6 BraTS-SSA, "
    "2 BraTS 2024 post-treatment), each evaluated in its correct slot "
    "assignment and in all 23 wrong permutations. No correct assignment was "
    "flagged and 61 of 90 single-pair swaps were caught. Fifteen studies are "
    "too few to claim a detection rate for a new case; this states what the "
    "check did on the studies it was built against."
)

#: The blind spot, stated with every result including a passing one.
SLOT_BLIND_SPOT = (
    "This check cannot see a T1/T1ce swap: the two differ only where contrast "
    "enhances, and in testing a swap between them was caught in 1 of 15 "
    "studies. A T1ce/FLAIR swap was caught in 5 of 15. Nothing here confirms "
    "that the slots are right — it reports only that no relationship it "
    "measures was contradicted."
)

#: Ships with the warning, in the same view. The client renders this rather
#: than its own wording, as it does CORRECTION_NOTE, so the two cannot drift.
SLOT_PLAUSIBILITY_NOTE = (
    "The intensity relationships in these four volumes do not match what this "
    "slot assignment usually looks like. Nothing has been changed and nothing "
    "has been reassigned — the slots are as you declared them. Please confirm "
    "each file is in the correct slot before relying on this segmentation. A "
    "swapped sequence produces a confident and completely invalid result."
)

_SLOT_UNAVAILABLE_DETAIL = (
    "No slot-plausibility check was made for this study, so nothing is claimed "
    "about whether the four volumes are in the slots they were declared in."
)

_SLOT_PLAUSIBLE_DETAIL = (
    "Every intensity relationship this check measures holds for the declared "
    "slot assignment."
)


def _slot_normalised(
    volumes: dict[str, np.ndarray],
) -> dict[str, np.ndarray] | None:
    """The four slots as [0, 1] arrays over their shared foreground.

    Returns None when the four volumes cannot be compared voxel for voxel:
    a missing or differently-shaped slot, a shared foreground too small for
    stable percentiles, or a slot with no spread. Comparison of a flat or
    tiny population is refused rather than reported.

    Normalising on p1-p99 of the *shared* mask is what makes every relation
    below scale-free: a slot can be scaled by any positive factor and the
    normalised array is unchanged to within float rounding.
    """
    if set(volumes) != set(DOMAIN_MODALITIES):
        return None

    shapes = {volumes[m].shape for m in DOMAIN_MODALITIES}
    if len(shapes) != 1:
        return None

    mask = np.ones(volumes[DOMAIN_MODALITIES[0]].shape, dtype=bool)
    for modality in DOMAIN_MODALITIES:
        mask &= volumes[modality] != 0
    if int(mask.sum()) < SLOT_MIN_SHARED_VOXELS:
        return None

    out: dict[str, np.ndarray] = {}
    for modality in DOMAIN_MODALITIES:
        foreground = volumes[modality][mask].astype(np.float64)
        low, high = (float(v) for v in np.percentile(foreground, [1, 99]))
        if not high > low:
            return None
        out[modality] = np.clip((foreground - low) / (high - low), 0.0, 1.0)
    return out


def slot_relation_margins(volumes: dict[str, np.ndarray]) -> dict[str, float] | None:
    """Signed margin of each relation in :data:`SLOT_RELATIONS`.

    Positive means the relation holds for the declared assignment. The sign is
    the whole statistic — there is no fitted threshold anywhere in this check.
    Returns None when the volumes cannot be compared; see
    :func:`_slot_normalised`.
    """
    slots = _slot_normalised(volumes)
    if slots is None:
        return None

    def tail(modality: str) -> float:
        p1, p50, p99 = (float(v) for v in np.percentile(slots[modality], [1, 50, 99]))
        return (p99 - p50) / max(p50 - p1, 1e-6)

    def brightest_of(modality: str) -> np.ndarray:
        threshold = float(np.percentile(slots[modality], SLOT_BRIGHT_QUANTILE))
        return slots[modality] >= threshold

    def conditional(bright_in: str, measured_in: str) -> float:
        """Median value in ``measured_in`` of the brightest voxels of ``bright_in``."""
        return float(np.median(slots[measured_in][brightest_of(bright_in)]))

    def correlation(a: str, b: str) -> float:
        return float(np.corrcoef(slots[a], slots[b])[0, 1])

    t2_bright_on_flair = conditional("t2", "flair")
    flair_bright_on_t2 = conditional("flair", "t2")
    t2_bright_on_t1 = conditional("t2", "t1")
    flair_bright_on_t1 = conditional("flair", "t1")
    t1_t1ce = correlation("t1", "t1ce")

    return {
        "t2_bright_tail": tail("t2") - max(tail("t1"), tail("flair")),
        "flair_suppresses_csf": flair_bright_on_t2 - t2_bright_on_flair,
        "t1_pair_coheres": t1_t1ce - correlation("t1", "t2"),
        "t1ce_pair_coheres": t1_t1ce - correlation("t1ce", "t2"),
        "csf_dark_on_t1": flair_bright_on_t1 - t2_bright_on_t1,
    }


@dataclass(frozen=True)
class SlotAssessment:
    """Whether the four volumes look like the slots they were declared in.

    A warning, never a gate and never a reassignment. ``status`` is
    ``"implausible"`` when at least one measured relation inverted,
    ``"plausible"`` when none did, and ``"not_available"`` when the volumes
    could not be compared. ``plausible`` is the absence of a contradiction and
    says so: see :data:`SLOT_BLIND_SPOT`.
    """

    status: str
    margins: dict[str, float]
    failed: list[str]
    detail: str
    note: str | None

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "margins": self.margins,
            "failed_relations": self.failed,
            "relations": [dict(entry) for entry in SLOT_RELATIONS],
            "swap_detection": [
                {"swap": list(entry["swap"]), "caught": entry["caught"], "of": entry["of"]}
                for entry in SLOT_SWAP_DETECTION
            ],
            "evidence": SLOT_EVIDENCE,
            "blind_spot": SLOT_BLIND_SPOT,
            "detail": self.detail,
            "note": self.note,
        }


def assess_slots(volumes: dict[str, np.ndarray]) -> SlotAssessment:
    """Check the declared slot assignment against the images.

    Never gates, never reassigns, never alters a volume. A check that cannot
    run reports ``not_available`` rather than the reassuring ``plausible``,
    because an absent check is not a passing one.
    """
    margins = slot_relation_margins(volumes)
    if margins is None:
        return SlotAssessment(
            status="not_available",
            margins={},
            failed=[],
            detail=_SLOT_UNAVAILABLE_DETAIL,
            note=None,
        )

    failed = [name for name, margin in margins.items() if not margin > 0.0]
    rounded = {name: round(margin, 6) for name, margin in margins.items()}

    if not failed:
        return SlotAssessment(
            status="plausible",
            margins=rounded,
            failed=[],
            detail=_SLOT_PLAUSIBLE_DETAIL,
            note=None,
        )

    asserted = {entry["id"]: entry["asserts"] for entry in SLOT_RELATIONS}
    inverted = "; ".join(asserted[name] for name in failed if name in asserted)
    return SlotAssessment(
        status="implausible",
        margins=rounded,
        failed=failed,
        detail=(
            f"{len(failed)} of {len(margins)} intensity relationships did not hold "
            f"for the declared slot assignment. Expected, and contradicted: {inverted}"
        ),
        note=SLOT_PLAUSIBILITY_NOTE,
    )
