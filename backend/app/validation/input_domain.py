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
