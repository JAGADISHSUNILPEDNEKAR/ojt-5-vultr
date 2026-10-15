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

Because the bins are that small, a bare observed rate reads as more than it is:
"50% were grade 4" from six patients is three patients. So every bin is
classified by how much evidence stands behind it — ``none``, ``thin`` or
``measured`` — and carries the sentence that states it, built here rather than
in the client. A client that phrases an empty bin itself can phrase it as a
percentage, and "0% accurate" or "100% accurate" from zero patients is worse
than no panel at all. The threshold between thin and measured is
:data:`MIN_PATIENTS_FOR_A_RATE`.

The bins describe the **uncalibrated** probability, which is the one the API
serves: the artifact's temperature scaling is recorded as secondary and
selects nothing, so the pre-scaling bin table is the one that describes the
number on screen.
"""

from __future__ import annotations

import json
from pathlib import Path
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

#: Where the bin table above comes from. The shipped value is a committed copy
#: rather than a read of this file at import time, because ``docs/`` is not part
#: of the deployment image — the Dockerfile copies ``backend/app`` and
#: ``models`` and nothing else, so a table that loaded itself from here would
#: silently empty itself in production, which is the exact failure this module
#: exists to prevent. The copy cannot drift unnoticed either:
#: ``tests/test_grade_reliability.py`` reads the artifact and asserts every
#: bound, count and observed rate in :data:`CALIBRATION_BINS` against it.
CALIBRATION_ARTIFACT_PATH = (
    Path(__file__).resolve().parents[4]
    / "docs"
    / "grade_resnet18_roi_v2_calibration.json"
)

#: Patients in the inner calibration subset. Derived from the bins rather than
#: restated, so the count beside a bin and the cohort it is a fraction of can
#: never disagree.
CALIBRATION_PATIENTS = sum(int(entry["n"]) for entry in CALIBRATION_BINS)

#: The best-populated bin, which the support bar is drawn relative to. A bar
#: scaled to the largest band says "this band against the best this model has",
#: which is the comparison a reader needs; scaling to the whole cohort would
#: make even the trustworthy top bin look like a sliver.
LARGEST_BIN_N = max(int(entry["n"]) for entry in CALIBRATION_BINS)

#: Below this many patients, a bin's observed rate is a count wearing a
#: percentage sign: one patient moves it by 100/n points, so at n = 9 a single
#: patient is worth 11 points and at n = 2 it is 50. Bins under it report their
#: counts and are marked thin. Only 0.8-0.9 (n = 10) and 0.9-1.0 (n = 49) clear
#: it, which is the same conclusion the module docstring reaches in prose.
MIN_PATIENTS_FOR_A_RATE = 10

#: Exact copy for an empty bin. The opening sentence is fixed wording: an empty
#: bin must never reach a reader as a percentage, and "no evaluation patients in
#: this probability band" is the phrasing the client renders verbatim.
EMPTY_BIN_STATEMENT = (
    "No evaluation patients in this probability band. This model's accuracy "
    "between {lower}% and {upper}% has not been measured."
)

THIN_BIN_STATEMENT = (
    "{observed_patients} of {n} evaluation patients in the {lower}-{upper}% band "
    "{verb} grade 4. One patient moves that fraction by {swing} points, so it "
    "describes those {n} patients and is not an accuracy for this band."
)

#: A bin of one. Kept separate rather than pluralised, because "1 of 1
#: evaluation patients" is the kind of sentence that reads as a typo and
#: invites a reader to discount the whole block.
SINGLE_PATIENT_BIN_STATEMENT = (
    "The one evaluation patient in the {lower}-{upper}% band {verb} grade 4. A "
    "single patient is the whole band, so this is not an accuracy for it."
)

MEASURED_BIN_STATEMENT = (
    "{observed_patients} of {n} evaluation patients in the {lower}-{upper}% band "
    "were grade 4 ({observed}%)."
)

#: A bin with patients but no recorded outcome. Not reachable from the shipped
#: table, where every populated bin has its rate; present because the bin row
#: is read as data and a missing rate must not become a fabricated one.
UNRECORDED_BIN_STATEMENT = (
    "{n} evaluation patient{plural} fell in the {lower}-{upper}% band, and how "
    "many of them were grade 4 is not recorded in this model's calibration "
    "artifact."
)

#: Ships with the readout, in the same view. The client renders this rather
#: than its own wording, exactly as it does ``CORRECTION_NOTE``, so the two
#: cannot drift.
CALIBRATION_SUPPORT_NOTE = (
    "The probability above is the ensemble's output. The bar beside it is how "
    "much evaluation data supports a probability in that band. Where the count "
    "is zero, this model's accuracy at this probability has not been measured — "
    "the number is not wrong, it is unverified. A probability near the decision "
    "threshold with no evaluation support behind it should not be read as a "
    "borderline case; it should be read as a case this model was not evaluated "
    "on."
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


def calibration_artifact_bins() -> tuple[dict[str, Any], ...] | None:
    """The bin table as the committed calibration artifact states it.

    Never called at request time and never used to build
    :data:`CALIBRATION_BINS`. It exists so a test can prove the shipped copy
    and the artifact agree. Returns None when the artifact is not present,
    which is the normal case inside the deployment image — a missing artifact
    is a reason not to assert parity, never a reason to serve no bins.

    Reads ``calibration_subset.ece.bin_detail``: the bins measured *before*
    temperature scaling, which are the ones that describe the probability the
    API actually serves.
    """
    try:
        record = json.loads(CALIBRATION_ARTIFACT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    detail = (
        record.get("calibration_subset", {}).get("ece", {}).get("bin_detail")
    )
    if not isinstance(detail, list):
        return None
    return tuple(
        {
            "lower": entry.get("lower"),
            "upper": entry.get("upper"),
            "n": entry.get("count"),
            "predicted": entry.get("mean_predicted"),
            "observed": entry.get("observed_positive_rate"),
        }
        for entry in detail
        if isinstance(entry, dict)
    )


def support_for(n: object) -> str:
    """How much evidence stands behind a bin of ``n`` patients.

    ``"none"`` for an empty bin, ``"thin"`` below
    :data:`MIN_PATIENTS_FOR_A_RATE`, ``"measured"`` at or above it. An
    unreadable count is treated as empty: nothing is the honest reading of a
    number that cannot be read, and it is the tier that promises least.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        return "none"
    return "thin" if n < MIN_PATIENTS_FOR_A_RATE else "measured"


def _with_support(entry: dict[str, Any]) -> dict[str, Any]:
    """A copy of a bin row carrying its evidential support and its sentence.

    The sentence is built here, server-side, for the reason
    ``CORRECTION_NOTE`` is: the empty bin is the one a reader most needs
    stated in words, and it is also the one a client is most likely to render
    as "0%". ``support_bar`` is the bar's width as a fraction of the
    best-populated bin — a number to draw, not a statistic.
    """
    row = dict(entry)
    raw_n = row.get("n")
    n = raw_n if isinstance(raw_n, int) and not isinstance(raw_n, bool) and raw_n > 0 else 0
    row["n"] = n
    observed = _as_probability(row.get("observed"))
    if n == 0:
        # A rate cannot outlive its sample. If the count did not survive
        # reading, neither does anything derived from it: a client that reads
        # `observed` straight off the row must not find 0.7 beside n = 0.
        observed = None
        row["observed"] = None
        row["predicted"] = None
    lower = round(float(row["lower"]) * 100)
    upper = round(float(row["upper"]) * 100)
    support = support_for(n)

    row["support"] = support
    row["support_bar"] = round(n / LARGEST_BIN_N, 4) if LARGEST_BIN_N else 0.0
    # The count, not the rate, is what a bin this size actually measured.
    row["observed_patients"] = round(n * observed) if observed is not None else None
    plural = "" if n == 1 else "s"

    if support == "none":
        row["support_statement"] = EMPTY_BIN_STATEMENT.format(lower=lower, upper=upper)
    elif observed is None:
        row["support_statement"] = UNRECORDED_BIN_STATEMENT.format(
            n=n, plural=plural, lower=lower, upper=upper
        )
    elif n == 1:
        row["support_statement"] = SINGLE_PATIENT_BIN_STATEMENT.format(
            verb="was" if row["observed_patients"] == 1 else "was not",
            lower=lower,
            upper=upper,
        )
    elif support == "thin":
        row["support_statement"] = THIN_BIN_STATEMENT.format(
            observed_patients=row["observed_patients"],
            n=n,
            verb="was" if row["observed_patients"] == 1 else "were",
            lower=lower,
            upper=upper,
            swing=round(100 / n),
        )
    else:
        row["support_statement"] = MEASURED_BIN_STATEMENT.format(
            observed_patients=row["observed_patients"],
            n=n,
            lower=lower,
            upper=upper,
            observed=round(observed * 100),
        )
    return row


def calibration_bin_for(probability: object) -> dict[str, Any] | None:
    """The calibration bin this probability falls in, or None if unusable.

    The row carries its own evidential support: how many evaluation patients
    populate the bin, how many of them were grade 4, and the sentence that
    states it. See :func:`_with_support`.
    """
    p = _as_probability(probability)
    if p is None:
        return None
    for entry in CALIBRATION_BINS:
        # The top bin is closed at 1.0 so p == 1.0 lands somewhere.
        if entry["lower"] <= p < entry["upper"] or (p == 1.0 and entry["upper"] == 1.0):
            return _with_support(entry)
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
        "calibration_patients": CALIBRATION_PATIENTS,
        "calibration_note": CALIBRATION_SUPPORT_NOTE,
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
