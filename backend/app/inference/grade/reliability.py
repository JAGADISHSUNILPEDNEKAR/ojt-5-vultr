"""How much weight this study's grade probability can carry.

The grade ensemble returns one number and the product turns it into one of two
strings at a threshold of 0.5. That step throws away two things a reader needs,
and this module puts them back. Neither changes the grade, the group or the
probability; both are read-only descriptions of a number already computed.

1. Whether the ensemble agrees with itself
------------------------------------------
The primary model is the arithmetic mean of three seeds' patient probabilities
(pre-registration §10 — not a majority vote, and that choice is locked). But
the mean can land on one side of the threshold while most of its members sit
on the other. Measured on BraTS-Africa studies on 2026-10-02:

    BraTS-SSA-00040   mean 0.5176   seeds 0.4106 / 0.7762 / 0.3660
    BraTS-SSA-00018   mean 0.5944   seeds 0.2292 / 0.8662 / 0.6879

For `00040`, **two of the three models predict grade 2-3** and the product
displayed "WHO CNS Grade 4". The mean is the locked output and stays the
output; what is wrong is presenting it as settled while the ensemble is split.
Seed disagreement is used here only to qualify, never to overturn.

2. Whether a probability of that size has ever been right
---------------------------------------------------------
From the model's own calibration record
(`docs/grade_resnet18_roi_v2_calibration.json`, 75 inner-split patients):

    bin        n    predicted   actually grade 4
    0.9-1.0   49      0.970         0.959
    0.8-0.9   10      0.873         0.700
    0.7-0.8    6      0.757         0.500
    0.6-0.7    2      0.623         0.500
    0.5-0.6    0        --        never measured

Only the top bin is trustworthy. Below 0.8 the model's observed accuracy was a
coin flip, and between 0.5 and 0.6 — where the two Africa studies above land —
it has no calibration patients at all. The bins are small (n = 1, 2, 6) and
come from the inner calibration subset rather than the test split, so this is
indicative, not a measured error rate, and it says so wherever it is shown.
"""

from __future__ import annotations

from typing import Any

#: Observed grade-4 rate per predicted-probability bin, from the 75-patient
#: inner calibration subset. ``observed`` is None where the bin is empty.
#: Copied from docs/grade_resnet18_roi_v2_calibration.json; the sample size is
#: carried with every entry so no bin can be quoted without it.
CALIBRATION_BINS: tuple[dict[str, Any], ...] = (
    {"lower": 0.0, "upper": 0.1, "n": 3, "predicted": 0.049, "observed": 0.0},
    {"lower": 0.1, "upper": 0.2, "n": 1, "predicted": 0.136, "observed": 0.0},
    {"lower": 0.2, "upper": 0.3, "n": 1, "predicted": 0.205, "observed": 0.0},
    {"lower": 0.3, "upper": 0.4, "n": 2, "predicted": 0.339, "observed": 0.5},
    {"lower": 0.4, "upper": 0.5, "n": 1, "predicted": 0.490, "observed": 1.0},
    {"lower": 0.5, "upper": 0.6, "n": 0, "predicted": None, "observed": None},
    {"lower": 0.6, "upper": 0.7, "n": 2, "predicted": 0.623, "observed": 0.5},
    {"lower": 0.7, "upper": 0.8, "n": 6, "predicted": 0.757, "observed": 0.5},
    {"lower": 0.8, "upper": 0.9, "n": 10, "predicted": 0.873, "observed": 0.7},
    {"lower": 0.9, "upper": 1.0, "n": 49, "predicted": 0.970, "observed": 0.959},
)

CALIBRATION_SOURCE = (
    "75-patient inner calibration subset (not the test split). Bin counts are "
    "small, so these are indicative of where the model is trustworthy, not a "
    "measured error rate for this study."
)

#: The locked test-split operating point (98 patients, opened once).
#: `docs/grade_resnet18_roi_v2_final_test_result.md`.
OPERATING_POINT: dict[str, Any] = {
    "test_patients": 98,
    "sensitivity_grade_4": 0.9747,
    "specificity_grade_2_3": 0.4737,
    "predicted_grade_4_rate": 87 / 98,
    "test_prevalence_grade_4": 79 / 98,
    "training_patients_grade_4": 396,
    "training_patients_lower_grade": 99,
    "summary": (
        "On its own 98-patient test split this model returned grade 4 for 87 "
        "of 98 studies and identified fewer than half of the grade 2/3 "
        "patients (specificity 0.47, sensitivity 0.97). It was trained on 396 "
        "grade-4 against 99 lower-grade patients. Grade 4 is its majority "
        "answer, so a grade-4 result carries less information than a grade "
        "2-3 one."
    ),
}

UNRESOLVED_MESSAGE = (
    "The three models in this ensemble do not agree on which side of the "
    "decision threshold this study falls: {minority} of {total} predict "
    "{other_group}. The reported group is the mean of their probabilities, "
    "which is the locked output and is unchanged — but it is one threshold "
    "crossing away from the opposite answer, and should not be read as a "
    "settled call."
)

DECISIVE_MESSAGE = (
    "All {total} models in the ensemble place this study on the same side of "
    "the decision threshold."
)


def _as_probability(value: object) -> float | None:
    """A real number in [0, 1], or None.

    Strict on type on purpose. A stored probability arrives from JSON and must
    already be a number; accepting ``"0.5"`` would let a malformed record
    render as a confident grade rather than surface as unknown. ``bool`` is an
    ``int`` subclass, so it is excluded explicitly.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    p = float(value)
    if p != p or not 0.0 <= p <= 1.0:  # p != p catches NaN
        return None
    return p


def calibration_bin_for(probability: object) -> dict[str, Any] | None:
    """The calibration bin this probability falls in, or None if unusable."""
    p = _as_probability(probability)
    if p is None:
        return None
    for entry in CALIBRATION_BINS:
        # The top bin is closed at 1.0 so p == 1.0 lands somewhere.
        if entry["lower"] <= p < entry["upper"] or (p == 1.0 and entry["upper"] == 1.0):
            return dict(entry)
    return None


def reliability_for(
    probability: object,
    grade_group: object,
    per_model: object = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Describe how much weight this study's probability can carry.

    Defensive: anything unparsable yields a block with ``status: "unknown"``
    rather than an exception or a confident-looking default, because this is
    read from a stored blob an earlier version of the app may have written.

    Never alters the grade, the group or the probability.
    """
    p = _as_probability(probability)
    if p is None:
        return {"status": "unknown", "operating_point": dict(OPERATING_POINT)}

    block: dict[str, Any] = {
        "status": "decisive",
        "probability": p,
        "threshold": threshold,
        "distance_from_threshold": abs(p - threshold),
        "calibration_bin": calibration_bin_for(p),
        "calibration_source": CALIBRATION_SOURCE,
        "operating_point": dict(OPERATING_POINT),
    }

    seeds: list[dict[str, Any]] = []
    if isinstance(per_model, list):
        for entry in per_model:
            if not isinstance(entry, dict):
                continue
            sp = _as_probability(entry.get("probability_grade_4"))
            if sp is None:
                continue
            seeds.append({"seed": entry.get("seed"), "probability_grade_4": sp})

    if len(seeds) < 2:
        # Nothing to disagree. Report the bin and the operating point only.
        return block

    above = [s for s in seeds if s["probability_grade_4"] >= threshold]
    below = [s for s in seeds if s["probability_grade_4"] < threshold]
    unanimous = not (above and below)
    block["seed_agreement"] = {
        "unanimous": unanimous,
        "total": len(seeds),
        "above_threshold": len(above),
        "below_threshold": len(below),
        "per_seed": seeds,
        "spread": max(s["probability_grade_4"] for s in seeds)
        - min(s["probability_grade_4"] for s in seeds),
    }

    if unanimous:
        block["message"] = DECISIVE_MESSAGE.format(total=len(seeds))
        return block

    is_four = str(grade_group) == "4"
    minority = len(below) if is_four else len(above)
    block["status"] = "unresolved"
    block["message"] = UNRESOLVED_MESSAGE.format(
        minority=minority,
        total=len(seeds),
        other_group="grade 2-3" if is_four else "grade 4",
    )
    return block
