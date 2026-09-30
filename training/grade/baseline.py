"""Steps 0-2 of the WHO-grade escalation ladder: majority, logistic, boosted.

``docs/grade_training_plan.md`` §6 fixes the ladder and the rule for climbing
it, both written before any number existed::

    Step 0   majority-class constant      balanced accuracy = 0.500 by construction
    Step 1   L2 logistic regression on the segmentation-derived features
    Step 2   gradient boosting on the same features
    Step 3   ROI 2-D CNN  -- a separate phase, gated on what steps 0-2 show

This module implements steps 0-2 and computes the gate. It does not build the
CNN and contains no torch import.

The test split does not exist as far as this module is concerned
----------------------------------------------------------------
It reads only ``feature_table_train.parquet`` and ``feature_table_val.parquet``,
which ``training/grade/features.py`` produced without opening a test volume.
:func:`load_table` refuses a table containing a test row, so even a
mis-generated file cannot get a test patient into a fit or a metric.

What is fitted on what
----------------------
============================  ==========================================
object                        fitted on
============================  ==========================================
standardiser (mean, scale)    **train only**
class weights                 **train only** (from the train label counts)
model coefficients / trees    **train only**
regularisation strength ``C`` validation balanced accuracy
gradient-boosting depth       validation balanced accuracy
decision threshold            validation balanced accuracy
============================  ==========================================

Selecting the hyperparameter *and* the threshold on the same validation set is
what the phase brief specifies, and it makes the reported validation number
optimistic. Rather than leave that as a footnote, the run measures it: it
records the spread of validation balanced accuracy across the whole predefined
grid (so the reader can see how much the choice could possibly have bought),
and it repeats the selection by 5-fold cross-validation **inside the training
split** and reports whether the two procedures pick the same configuration.

Usage
-----
    python training/grade/baseline.py \\
        --experiment-dir "/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_baselines"
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import pathlib
import platform
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.grade.features import (  # noqa: E402
    CONTEXT_FEATURES,
    FEATURE_SUBSETS,
    FORBIDDEN_SPLIT,
    MODEL_FEATURES,
    TestSplitAccessError,
    check_no_overlap,
    to_arrays,
)
from training.grade.metrics import (  # noqa: E402
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    binary_report,
    ci_half_width,
    expected_calibration_error,
)
from training.grade.resolve_data import verify_manifest_unchanged  # noqa: E402

#: The one seed for every fit in this module. Recorded in every artefact.
SEED = 20240517

#: Predefined, and small. docs §9 and §10 of the phase brief both forbid an
#: open-ended search; these grids are the entire search space.
LOGISTIC_C_GRID = (0.01, 0.1, 1.0, 10.0)
GBM_MAX_DEPTH_GRID = (1, 2)
CLASS_WEIGHT_GRID = (None, "balanced")

#: Everything about the boosted model that is *not* searched. Conservative on
#: purpose: 298 training patients with 60 in the negative class cannot support
#: a deep ensemble, and the point of step 2 is a comparison against step 1,
#: not a leaderboard entry.
GBM_FIXED = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "min_samples_leaf": 10,
    "max_features": None,
}

#: Candidate decision thresholds. A fixed grid rather than every observed
#: probability, so the choice cannot chase a single validation patient.
THRESHOLD_GRID = tuple(np.round(np.arange(0.05, 0.96, 0.01), 2))

#: Folds for the train-internal cross-check of hyperparameter selection.
CV_FOLDS = 5


class BaselineError(RuntimeError):
    """The experiment cannot be run as specified."""


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------


def load_table(path: pathlib.Path) -> list[dict]:
    """Read one feature table, refusing anything carrying a test patient."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(path).to_pylist()
    else:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = [dict(r) for r in csv.DictReader(handle)]
        for row in rows:
            for key, value in list(row.items()):
                if key in ("original_who_grade", "binary_grade"):
                    row[key] = int(value)
                elif key in MODEL_FEATURES or key in CONTEXT_FEATURES:
                    row[key] = float(value)
    offending = sorted({r["dataset_split"] for r in rows} - {"train", "val"})
    if offending:
        raise TestSplitAccessError(
            f"{path.name} carries rows from {offending}; the {FORBIDDEN_SPLIT!r} "
            "split is frozen for this phase"
        )
    patients = [r["patient_id"] for r in rows]
    if len(set(patients)) != len(patients):
        duplicates = sorted({p for p in patients if patients.count(p) > 1})
        raise BaselineError(f"{path.name} has repeated patients: {duplicates}")
    return rows


# --------------------------------------------------------------------------
# Class weights — derived from train, formula recorded
# --------------------------------------------------------------------------


def balanced_class_weights(y_train: np.ndarray) -> dict:
    """scikit-learn's ``class_weight="balanced"``, computed explicitly.

    ``w_c = n_samples / (n_classes * n_samples_of_class_c)``, over the
    **training** labels only. Written out rather than left implicit so the
    numbers in the report can be checked by hand.
    """
    counts = np.bincount(y_train, minlength=2)
    n = int(y_train.size)
    weights = {int(c): float(n / (2 * counts[c])) for c in (0, 1) if counts[c] > 0}
    return {
        "formula": "w_c = n_train / (n_classes * n_train_of_class_c)",
        "fitted_on": "train",
        "n_train": n,
        "class_counts": {"0_grade_2_3": int(counts[0]), "1_grade_4": int(counts[1])},
        "weights": weights,
    }


# --------------------------------------------------------------------------
# Threshold — chosen on validation, as the phase brief requires
# --------------------------------------------------------------------------


def select_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Threshold maximising balanced accuracy. Ties go to the one nearest 0.5.

    The tie-break matters: with 20 validation negatives, long plateaus of equal
    balanced accuracy are common, and picking the plateau edge would be a
    choice made by one patient.
    """
    from sklearn.metrics import balanced_accuracy_score

    best_threshold, best_score = 0.5, -1.0
    for threshold in THRESHOLD_GRID:
        score = float(balanced_accuracy_score(y_true, (y_prob >= threshold).astype(int)))
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12
            and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        ):
            best_threshold, best_score = float(threshold), score
    return best_threshold, best_score


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


def fit_logistic(X_train, y_train, *, C: float, class_weight):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    # The scaler lives inside the pipeline, so it can only ever see the data
    # passed to .fit() — which is the training split and nothing else.
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logistic",
                LogisticRegression(
                    penalty="l2",
                    C=C,
                    class_weight=class_weight,
                    solver="lbfgs",
                    max_iter=10_000,
                    random_state=SEED,
                ),
            ),
        ]
    ).fit(X_train, y_train)


def fit_gbm(X_train, y_train, *, max_depth: int, class_weight):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.utils.class_weight import compute_sample_weight

    model = GradientBoostingClassifier(
        max_depth=max_depth, random_state=SEED, **GBM_FIXED
    )
    sample_weight = (
        compute_sample_weight("balanced", y_train) if class_weight == "balanced" else None
    )
    # Trees are scale-invariant, so no standardiser: adding one would imply a
    # train-fitted statistic this model does not need.
    return model.fit(X_train, y_train, sample_weight=sample_weight)


def _configurations(kind: str):
    if kind == "logistic":
        for C in LOGISTIC_C_GRID:
            for weight in CLASS_WEIGHT_GRID:
                yield {"C": C, "class_weight": weight}
    elif kind == "gbm":
        for depth in GBM_MAX_DEPTH_GRID:
            for weight in CLASS_WEIGHT_GRID:
                yield {"max_depth": depth, "class_weight": weight}
    else:  # pragma: no cover
        raise ValueError(kind)


def _fit(kind: str, X, y, config: dict):
    return fit_logistic(X, y, **config) if kind == "logistic" else fit_gbm(X, y, **config)


def sweep(kind: str, X_train, y_train, X_val, y_val) -> list[dict]:
    """Fit every configuration of the predefined grid and score it on validation."""
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    results = []
    for config in _configurations(kind):
        model = _fit(kind, X_train, y_train, config)
        probability = model.predict_proba(X_val)[:, 1]
        threshold, balanced = select_threshold(y_val, probability)
        results.append(
            {
                "config": dict(config),
                "val_balanced_accuracy": balanced,
                "val_balanced_accuracy_at_default_threshold": float(
                    balanced_accuracy_score(y_val, (probability >= 0.5).astype(int))
                ),
                "val_roc_auc": float(roc_auc_score(y_val, probability)),
                "selected_threshold": threshold,
            }
        )
    return results


def cross_validated_choice(kind: str, X_train, y_train) -> dict:
    """What 5-fold CV *inside train* would have picked, as a cross-check.

    This does not choose the reported model — the phase brief specifies
    validation-based selection and that is what is used. This runs alongside
    it so the report can say whether the validation choice is corroborated by
    a procedure that never looked at validation at all.

    The loop is written out rather than delegated to ``cross_val_score``
    because the boosted model takes its class weights as a ``fit`` argument
    rather than a constructor argument. ``clone()`` would drop them, and the
    class-weight axis of this grid would silently compare a configuration
    against itself. Here every fold refits from scratch through the same
    :func:`_fit` used for the reported models, so the weights are recomputed
    from that fold's training portion alone.
    """
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold

    folds = list(
        StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED).split(
            X_train, y_train
        )
    )
    scored = []
    for config in _configurations(kind):
        scores = []
        for fit_index, score_index in folds:
            model = _fit(kind, X_train[fit_index], y_train[fit_index], config)
            probability = model.predict_proba(X_train[score_index])[:, 1]
            # A fixed 0.5 here, not a per-fold optimised threshold: this is a
            # cross-check on the configuration, and letting it tune a threshold
            # on the held-out fold would reintroduce the selection optimism it
            # exists to measure.
            scores.append(
                float(
                    balanced_accuracy_score(
                        y_train[score_index], (probability >= 0.5).astype(int)
                    )
                )
            )
        array = np.asarray(scores)
        scored.append(
            {
                "config": dict(config),
                "cv_balanced_accuracy_mean": float(array.mean()),
                "cv_balanced_accuracy_std": float(array.std()),
                "per_fold": [float(s) for s in array],
            }
        )
    best = max(scored, key=lambda r: r["cv_balanced_accuracy_mean"])
    return {
        "folds": CV_FOLDS,
        "seed": SEED,
        "scoring": "balanced_accuracy at a fixed 0.5 threshold",
        "note": (
            "diagnostic only; the reported model is selected on validation as the "
            "phase brief specifies. Standardisation and class weights are refitted "
            "inside every fold, so no fold sees another fold's statistics."
        ),
        "grid": scored,
        "best_config": best["config"],
    }


# --------------------------------------------------------------------------
# Interpretation
# --------------------------------------------------------------------------


def logistic_coefficients(pipeline, feature_names) -> list[dict]:
    """Coefficients on the standardised scale, with their odds ratios.

    Because the standardiser precedes the model, the fitted coefficient *is*
    the standardised coefficient: the log-odds change per one training-set
    standard deviation of that feature. The raw-scale coefficient is recovered
    by dividing by that standard deviation, and both are reported.
    """
    scaler = pipeline.named_steps["scaler"]
    model = pipeline.named_steps["logistic"]
    coefficients = model.coef_.ravel()
    out = []
    for index, name in enumerate(feature_names):
        standardised = float(coefficients[index])
        scale = float(scaler.scale_[index])
        out.append(
            {
                "feature": name,
                "standardised_coefficient": standardised,
                "raw_scale_coefficient": standardised / scale if scale else None,
                "odds_ratio_per_train_sd": float(np.exp(standardised)),
                "direction": (
                    "towards grade 4"
                    if standardised > 0
                    else "towards grade 2/3" if standardised < 0 else "none"
                ),
                "train_mean": float(scaler.mean_[index]),
                "train_sd": scale,
            }
        )
    out.sort(key=lambda r: abs(r["standardised_coefficient"]), reverse=True)
    return out


def permutation_importances(model, X_val, y_val, feature_names, *, scoring: str) -> list[dict]:
    """Permutation importance on validation, for the boosted model.

    Computed on validation because impurity importance is measured on the data
    the trees were grown on and is biased towards high-cardinality features.
    Validation is also the split the threshold and depth were chosen on, so
    these numbers describe the fitted model rather than estimating anything
    out of sample; the report says so.
    """
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        model,
        X_val,
        y_val,
        scoring=scoring,
        n_repeats=50,
        random_state=SEED,
        n_jobs=1,
    )
    out = [
        {
            "feature": name,
            "mean_decrease": float(result.importances_mean[index]),
            "std": float(result.importances_std[index]),
        }
        for index, name in enumerate(feature_names)
    ]
    out.sort(key=lambda r: r["mean_decrease"], reverse=True)
    return out


def univariate_auc(X, y, feature_names) -> list[dict]:
    """ROC-AUC of each single feature, for the dominant-feature sanity check.

    Reported as ``max(auc, 1 - auc)`` with the direction attached, so a feature
    that separates the classes in the negative direction is not hidden by a
    value below 0.5.
    """
    from sklearn.metrics import roc_auc_score

    out = []
    for index, name in enumerate(feature_names):
        column = X[:, index]
        if np.allclose(column, column[0]):
            out.append({"feature": name, "auc": 0.5, "direction": "constant"})
            continue
        raw = float(roc_auc_score(y, column))
        out.append(
            {
                "feature": name,
                "auc": max(raw, 1.0 - raw),
                "signed_auc": raw,
                "direction": "higher -> grade 4" if raw >= 0.5 else "lower -> grade 4",
            }
        )
    out.sort(key=lambda r: r["auc"], reverse=True)
    return out


# --------------------------------------------------------------------------
# Serialisation
# --------------------------------------------------------------------------


def save_model(model, path: pathlib.Path, payload: dict) -> dict:
    """Persist a fitted estimator with the contract needed to reuse it."""
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"estimator": model, **payload}
    joblib.dump(bundle, path)
    import hashlib

    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


# --------------------------------------------------------------------------
# Sanity checks — §17 of the phase brief, run before any result is believed
# --------------------------------------------------------------------------


def sanity_checks(
    train_rows, val_rows, X_train, y_train, X_val, y_val, best_logistic
) -> dict:
    """Try to explain away the headline result before accepting it.

    Every entry answers one of the alternative explanations the phase brief
    lists. None of them is decided by a threshold in code; they are measured
    and written down for a reader to judge.
    """
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    train_auc = univariate_auc(X_train, y_train, MODEL_FEATURES)
    val_auc = univariate_auc(X_val, y_val, MODEL_FEATURES)
    strongest = train_auc[0]["feature"]
    index = MODEL_FEATURES.index(strongest)
    size_index = MODEL_FEATURES.index("log_wt_volume_ml")

    def single_feature(column_index: int) -> dict:
        model = fit_logistic(
            X_train[:, [column_index]], y_train, C=1.0, class_weight="balanced"
        )
        probability = model.predict_proba(X_val[:, [column_index]])[:, 1]
        threshold, balanced = select_threshold(y_val, probability)
        return {
            "feature": MODEL_FEATURES[column_index],
            "val_balanced_accuracy": balanced,
            "val_roc_auc": float(roc_auc_score(y_val, probability)),
            "selected_threshold": threshold,
        }

    # Duplicate patients would inflate any estimate; exact feature-vector
    # collisions would mean two rows of the same scan.
    seen: dict[tuple, list[str]] = {}
    for row, vector in zip(train_rows + val_rows, np.vstack([X_train, X_val])):
        seen.setdefault(tuple(np.round(vector, 9)), []).append(row["patient_id"])
    collisions = {str(k): v for k, v in seen.items() if len(v) > 1}

    # Brain volume is deliberately not a model feature. Measure whether it
    # would have carried signal, because that is the age-proxy confounder.
    brain_train = np.asarray([r["brain_volume_ml"] for r in train_rows])
    brain_auc = float(roc_auc_score(y_train, brain_train))

    exposure_train = np.asarray(
        [1 if r["segmentation_exposure_status"] == "exposed" else 0 for r in train_rows]
    )

    return {
        "dominant_single_feature": {
            "question": "is the result carried by one feature?",
            "strongest_on_train": strongest,
            "train_univariate_auc": train_auc[:5],
            "val_univariate_auc": val_auc[:5],
            "logistic_on_that_feature_alone": single_feature(index),
            "full_model_val_balanced_accuracy": best_logistic,
        },
        "segmentation_size_alone": {
            "question": "is the result just 'bigger tumours are grade 4'?",
            "logistic_on_log_wt_volume_only": single_feature(size_index),
        },
        "brain_volume_confounder": {
            "question": "would a non-tumour patient covariate have worked as well?",
            "train_univariate_auc_of_brain_volume": brain_auc,
            "status": "brain_volume_ml is a context column, not a model input",
            "reading": (
                "an AUC meaningfully above 0.5 here indicates an age/atrophy "
                "association with grade in this cohort, which is a property of "
                "the population rather than of the tumour"
            ),
        },
        "duplicate_or_repeated_patients": {
            "question": "are any two rows the same scan?",
            "identical_feature_vectors": collisions,
            "n_collisions": len(collisions),
        },
        "follow_up_leakage": {
            "question": "can two scans of one patient sit in one split?",
            "control": (
                "one baseline (non-follow-up) study per patient; the six _FU studies "
                "are never measured"
            ),
            "train_patients": len(train_rows),
            "val_patients": len(val_rows),
            "unique_train_patients": len({r["patient_id"] for r in train_rows}),
            "unique_val_patients": len({r["patient_id"] for r in val_rows}),
        },
        "class_imbalance": {
            "question": "is the result explained by predicting the majority?",
            "train_positive_prevalence": float(y_train.mean()),
            "val_positive_prevalence": float(y_val.mean()),
            "majority_balanced_accuracy": 0.5,
            "reading": (
                "balanced accuracy is the primary metric precisely so that the "
                "majority strategy scores 0.500 rather than 0.798"
            ),
        },
        "segmentation_unet_exposure": {
            "question": "does exposure to the deployed U-Net explain the signal?",
            "train_exposed": int(exposure_train.sum()),
            "train_unexposed": int((1 - exposure_train).sum()),
            "exposed_that_are_grade_4": int(((exposure_train == 1) & (y_train == 1)).sum()),
            "confound": (
                "every exposed patient in the audited population is grade 4, so "
                "exposure and label are collinear and no independent effect of "
                "exposure is estimable from this data"
            ),
        },
        "compartment_annotation_circularity": feature_subset_ablation(
            train_rows, val_rows
        ),
        "acquisition_and_site": {
            "question": "could scanner or site effects carry the signal?",
            "status": "not estimable",
            "reason": (
                "UCSF-PDGM is single-institution and the delivered metadata carries "
                "no scanner, field-strength or site column, so there is no variable "
                "to stratify on. Every intensity feature is nevertheless a ratio "
                "against the same subject's own normal brain, which removes "
                "between-scan gain differences by construction."
            ),
        },
        "preprocessing_artefacts": {
            "question": "could the measurement pipeline itself create the signal?",
            "controls": [
                "all 397 studies pass the same code path; no per-split branch exists",
                "geometry re-verified per study (RAS, 1 mm isotropic, shared affine)",
                "feature extraction re-run end to end and compared byte for byte",
                "no population statistic is used during extraction",
            ],
        },
    }


def feature_subset_ablation(train_rows, val_rows) -> dict:
    """How much of the result survives without the annotator's compartments?

    This is the analysis the CNN gate turns on. The full feature set knows
    which voxels the neuroradiologist called necrosis and which they called
    enhancing tumour — and WHO CNS 2021 grades an adult-type diffuse glioma 4
    partly *because* it shows necrosis or microvascular proliferation. So the
    full set is close to restating a piece of the grading criterion, and a
    high score with it is much weaker evidence than it looks.

    The ROI cache a CNN would read carries only ``segmentation > 0``. The
    ``compartment_free`` subset is therefore the honest estimate of what is
    recoverable without that annotation, and the gap between the two is the
    size of the circularity.

    One fixed configuration (C = 1.0, balanced weights) is used for every
    subset so the comparison is between feature sets rather than between
    searches. The threshold is still chosen on validation, identically for
    each subset.
    """
    from sklearn.metrics import roc_auc_score

    results = {}
    for name, names in FEATURE_SUBSETS.items():
        X_train, y_train, _ = to_arrays(train_rows, names)
        X_val, y_val, _ = to_arrays(val_rows, names)
        model = fit_logistic(X_train, y_train, C=1.0, class_weight="balanced")
        probability = model.predict_proba(X_val)[:, 1]
        threshold, balanced = select_threshold(y_val, probability)
        results[name] = {
            "n_features": len(names),
            "features": list(names),
            "val_balanced_accuracy": balanced,
            "val_roc_auc": float(roc_auc_score(y_val, probability)),
            "selected_threshold": threshold,
        }
    return {
        "question": (
            "how much of the result depends on the expert having separated "
            "necrosis and enhancing tumour into their own compartments?"
        ),
        "model": "L2 logistic regression, C=1.0, balanced class weights, fitted on train",
        "subsets": results,
        "circularity_gap": {
            "definition": (
                "best compartment-aware subset minus compartment_free, on the "
                "same fixed configuration. Comparing against the *best* "
                "compartment-aware subset rather than against 'all' is "
                "deliberate: at a fixed C = 1.0 the 22-feature set is diluted "
                "by 13 weak columns, so 'all' understates what the compartment "
                "annotation is worth."
            ),
            "best_compartment_aware_subset": max(
                ("all", "compartment_only", "presence_flags_only"),
                key=lambda k: results[k]["val_balanced_accuracy"],
            ),
            "balanced_accuracy": float(
                max(
                    results[k]["val_balanced_accuracy"]
                    for k in ("all", "compartment_only", "presence_flags_only")
                )
                - results["compartment_free"]["val_balanced_accuracy"]
            ),
            "roc_auc": float(
                max(
                    results[k]["val_roc_auc"]
                    for k in ("all", "compartment_only", "presence_flags_only")
                )
                - results["compartment_free"]["val_roc_auc"]
            ),
        },
        "headline_reproduced_by_two_flags": {
            "presence_flags_only_balanced_accuracy": results["presence_flags_only"][
                "val_balanced_accuracy"
            ],
            "reading": (
                "two binary indicators — does the segmentation contain an "
                "enhancing compartment, does it contain a necrotic one — are on "
                "their own worth as much on this validation set as the whole "
                "22-feature model. Every other feature is, at this sample size, "
                "decoration on top of that."
            ),
        },
        "why_this_matters": (
            "WHO CNS 2021 assigns grade 4 to an adult-type diffuse glioma showing "
            "necrosis or microvascular proliferation. The segmentation's necrotic "
            "and enhancing compartments are the imaging expression of those two "
            "criteria, so a model given them is partly being handed the answer. "
            "compartment_free is the subset that is not."
        ),
    }


# --------------------------------------------------------------------------
# Exposure-stratified validation performance
# --------------------------------------------------------------------------


def exposure_breakdown(val_rows, y_val, y_pred, y_prob) -> dict:
    """Validation performance split by U-Net exposure, with the caveat attached."""
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    strata = {}
    for status in ("exposed", "unexposed"):
        index = np.asarray(
            [i for i, r in enumerate(val_rows) if r["segmentation_exposure_status"] == status]
        )
        if index.size == 0:
            strata[status] = {"n": 0, "estimable": False}
            continue
        true, pred, prob = y_val[index], y_pred[index], y_prob[index]
        positives, negatives = int(true.sum()), int((1 - true).sum())
        entry = {
            "n": int(index.size),
            "grade_4": positives,
            "grade_2_3": negatives,
            "accuracy": float((true == pred).mean()),
            "sensitivity": float(pred[true == 1].mean()) if positives else None,
            "specificity": float(1 - pred[true == 0].mean()) if negatives else None,
        }
        if positives and negatives:
            entry["balanced_accuracy"] = float(balanced_accuracy_score(true, pred))
            entry["roc_auc"] = float(roc_auc_score(true, prob))
            entry["estimable"] = True
        else:
            entry["balanced_accuracy"] = None
            entry["roc_auc"] = None
            entry["estimable"] = False
            entry["reason"] = (
                f"the {status} validation stratum holds only "
                f"{'grade 4' if negatives == 0 else 'grade 2/3'} patients, so a "
                "balance-aware metric has no second class to average over"
            )
        strata[status] = entry
    return {
        "split": "val",
        "strata": strata,
        "interpretation_limit": (
            "Exposure is perfectly confounded with the label in this cohort: all "
            "260 U-Net-exposed patients are grade 4 and no grade-2/3 patient is "
            "exposed. A difference between the strata therefore cannot be "
            "attributed to segmentation-model exposure rather than to grade, and "
            "this comparison neither demonstrates nor rules out segmentation bias."
        ),
    }


# --------------------------------------------------------------------------
# The gate on the CNN phase
# --------------------------------------------------------------------------


def escalation_decision(reports: dict) -> dict:
    """Apply the rule fixed in docs/grade_training_plan.md §6, unmodified.

    "A more complex model replaces a simpler one only if its validation
    balanced accuracy exceeds the simpler model's by more than the 95 % CI
    half-width of the simpler model's estimate. Ties go to the simpler model."

    The rule was written before any number existed. It is applied here exactly
    as written, including when it says no.
    """
    ladder = ["majority", "logistic_regression", "gradient_boosting"]
    point = {
        name: reports[name]["metrics"]["balanced_accuracy"]["point"] for name in ladder
    }
    half = {
        name: ci_half_width(reports[name]["metrics"]["balanced_accuracy"])
        for name in ladder
    }

    steps = []
    incumbent = ladder[0]
    for challenger in ladder[1:]:
        margin = point[challenger] - point[incumbent]
        bar = half[incumbent]
        clears = bar is not None and margin > bar
        steps.append(
            {
                "incumbent": incumbent,
                "challenger": challenger,
                "incumbent_balanced_accuracy": point[incumbent],
                "challenger_balanced_accuracy": point[challenger],
                "margin": float(margin),
                "bar_ci_half_width_of_incumbent": bar,
                "challenger_replaces_incumbent": bool(clears),
            }
        )
        if clears:
            incumbent = challenger
    return {
        "rule": (
            "a more complex model replaces a simpler one only if its validation "
            "balanced accuracy exceeds the simpler model's by more than the 95 % "
            "CI half-width of the simpler model's estimate; ties go to the simpler "
            "model (docs/grade_training_plan.md §6, fixed before any number existed)"
        ),
        "evaluated_on": "validation",
        "steps": steps,
        "surviving_model": incumbent,
        "cnn_gate": {
            "question": "do steps 0-2 justify building the ROI 2-D CNN?",
            "signal_over_majority": steps[0]["challenger_replaces_incumbent"]
            or steps[1]["challenger_replaces_incumbent"],
            "decided_using": "validation only; the test split was not opened",
            "note": (
                "this records the evidence. Whether to spend the next phase on the "
                "CNN is a decision written into docs/grade_baseline_results.md, not "
                "an automatic consequence of this flag."
            ),
        },
    }


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def run(experiment_dir: pathlib.Path, manifest_hash: str) -> dict:
    """Fit steps 0-2, evaluate on validation, and write every artefact."""
    train_rows = load_table(experiment_dir / "feature_table_train.parquet")
    val_rows = load_table(experiment_dir / "feature_table_val.parquet")
    check_no_overlap({"train": train_rows, "val": val_rows})

    X_train, y_train, train_patients = to_arrays(train_rows)
    X_val, y_val, val_patients = to_arrays(val_rows)
    if set(train_patients) & set(val_patients):  # pragma: no cover - checked above
        raise BaselineError("train and validation share a patient")

    weights = balanced_class_weights(y_train)
    reports: dict = {}
    artefacts: dict = {}
    details: dict = {}

    # ---- step 0: majority ------------------------------------------------
    majority_class = int(np.bincount(y_train).argmax())
    train_prevalence = float(y_train.mean())
    majority_pred = np.full(y_val.shape, majority_class, dtype=int)
    majority_prob = np.full(y_val.shape, train_prevalence, dtype=float)
    reports["majority"] = binary_report(
        y_val,
        majority_pred,
        majority_prob,
        split="val",
        model="majority",
        threshold=0.5,
    )
    details["majority"] = {
        "rule": "predict the training-majority class for every patient",
        "majority_class_from_train": majority_class,
        "predicted_label": "grade 4",
        "constant_probability": train_prevalence,
        "probability_source": "training positive prevalence; it carries no per-patient information",
        "what_this_is_not": (
            "not a model capable of grading tumours. It is the floor every other "
            "number must clear, and it is why balanced accuracy rather than "
            "accuracy is the primary metric: this rule scores "
            f"{float((majority_pred == y_val).mean()):.3f} accuracy and 0.500 "
            "balanced accuracy."
        ),
    }

    # ---- steps 1 and 2 ---------------------------------------------------
    for kind, name in (("logistic", "logistic_regression"), ("gbm", "gradient_boosting")):
        grid = sweep(kind, X_train, y_train, X_val, y_val)
        best = max(grid, key=lambda r: (r["val_balanced_accuracy"], -abs(r["selected_threshold"] - 0.5)))
        model = _fit(kind, X_train, y_train, best["config"])
        probability = model.predict_proba(X_val)[:, 1]
        threshold = best["selected_threshold"]
        prediction = (probability >= threshold).astype(int)

        reports[name] = binary_report(
            y_val, prediction, probability, split="val", model=name, threshold=threshold
        )
        reports[name]["at_default_threshold_0.5"] = binary_report(
            y_val,
            (probability >= 0.5).astype(int),
            probability,
            split="val",
            model=name,
            threshold=0.5,
            with_intervals=False,
        )["metrics"]
        reports[name]["calibration_preliminary"] = expected_calibration_error(
            y_val, probability
        )

        cross_check = cross_validated_choice(kind, X_train, y_train)
        spread = [r["val_balanced_accuracy"] for r in grid]
        details[name] = {
            "selected_config": best["config"],
            "selection_metric": "validation balanced accuracy at the validation-selected threshold",
            "grid": grid,
            "grid_size": len(grid),
            "selection_optimism": {
                "best_val_balanced_accuracy": float(max(spread)),
                "worst_val_balanced_accuracy": float(min(spread)),
                "range": float(max(spread) - min(spread)),
                "reading": (
                    "the most the hyperparameter choice could have bought on this "
                    "validation set. A small range means the reported number is not "
                    "mostly a product of the selection."
                ),
            },
            "train_internal_cross_check": cross_check,
            "cross_check_agrees": cross_check["best_config"] == best["config"],
            "threshold": {
                "value": threshold,
                "selected_on": "validation",
                "criterion": "maximise balanced accuracy; ties resolved towards 0.5",
                "grid": [float(t) for t in (THRESHOLD_GRID[0], THRESHOLD_GRID[-1])],
                "grid_step": 0.01,
            },
            "class_weighting": {
                "used": best["config"]["class_weight"],
                **weights,
                "materially_changes_validation_performance": _weighting_effect(grid),
            },
            "fitted_on": "train only (298 patients)",
            "seed": SEED,
        }

        if kind == "logistic":
            details[name]["coefficients"] = logistic_coefficients(model, MODEL_FEATURES)
            scaler = model.named_steps["scaler"]
            artefacts["scaler"] = save_model(
                scaler,
                experiment_dir / "scaler.joblib",
                {
                    "kind": "StandardScaler",
                    "fitted_on": "train only",
                    "feature_order": list(MODEL_FEATURES),
                    "mean": scaler.mean_.tolist(),
                    "scale": scaler.scale_.tolist(),
                    "manifest_hash": manifest_hash,
                    "seed": SEED,
                },
            )
        else:
            details[name]["impurity_importance"] = sorted(
                (
                    {"feature": f, "importance": float(v)}
                    for f, v in zip(MODEL_FEATURES, model.feature_importances_)
                ),
                key=lambda r: r["importance"],
                reverse=True,
            )
            details[name]["permutation_importance_val"] = {
                "roc_auc": permutation_importances(
                    model, X_val, y_val, MODEL_FEATURES, scoring="roc_auc"
                ),
                "balanced_accuracy": permutation_importances(
                    model, X_val, y_val, MODEL_FEATURES, scoring="balanced_accuracy"
                ),
                "n_repeats": 50,
                "seed": SEED,
                "caveat": (
                    "computed on the same validation patients that chose the depth "
                    "and the threshold, so it describes this fitted model rather "
                    "than estimating importance out of sample"
                ),
            }

        artefacts[name] = save_model(
            model,
            experiment_dir / f"{'logistic' if kind == 'logistic' else 'gbm'}_model.joblib",
            {
                "kind": kind,
                "config": best["config"],
                "fixed_parameters": GBM_FIXED if kind == "gbm" else {"penalty": "l2", "solver": "lbfgs"},
                "feature_order": list(MODEL_FEATURES),
                "threshold": threshold,
                "threshold_selected_on": "validation",
                "class_weights_from_train": weights,
                "seed": SEED,
                "manifest_hash": manifest_hash,
                "trained_on": "train split only, 298 patients",
                "test_split_seen": False,
            },
        )
        details[name]["predictions_val"] = {
            "patient_id": val_patients,
            "probability_grade_4": [float(p) for p in probability],
            "predicted": [int(p) for p in prediction],
            "true_binary": [int(v) for v in y_val],
            "true_who_grade": [int(r["original_who_grade"]) for r in val_rows],
        }
        if name == "gradient_boosting":
            details[name]["exposure_breakdown"] = exposure_breakdown(
                val_rows, y_val, prediction, probability
            )
        else:
            details[name]["exposure_breakdown"] = exposure_breakdown(
                val_rows, y_val, prediction, probability
            )

    checks = sanity_checks(
        train_rows,
        val_rows,
        X_train,
        y_train,
        X_val,
        y_val,
        reports["logistic_regression"]["metrics"]["balanced_accuracy"]["point"],
    )
    decision = escalation_decision(reports)

    return {
        "reports": reports,
        "details": details,
        "sanity_checks": checks,
        "escalation": decision,
        "class_weights": weights,
        "counts": {
            "train_patients": len(train_rows),
            "val_patients": len(val_rows),
            "train_grade_4": int(y_train.sum()),
            "train_grade_2_3": int((1 - y_train).sum()),
            "val_grade_4": int(y_val.sum()),
            "val_grade_2_3": int((1 - y_val).sum()),
        },
        "artefacts": artefacts,
    }


def _weighting_effect(grid: list[dict]) -> dict:
    """Whether class weighting moved validation balanced accuracy at all."""
    weighted = [r for r in grid if r["config"]["class_weight"] == "balanced"]
    plain = [r for r in grid if r["config"]["class_weight"] is None]
    best_weighted = max(r["val_balanced_accuracy"] for r in weighted)
    best_plain = max(r["val_balanced_accuracy"] for r in plain)
    return {
        "best_with_balanced_weights": best_weighted,
        "best_without": best_plain,
        "difference": float(best_weighted - best_plain),
        "compared_on": "validation, across the predefined grid",
    }


def _versions() -> dict:
    import importlib.metadata as metadata

    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for module in ("numpy", "scipy", "scikit-learn", "joblib", "pyarrow"):
        try:
            versions[module] = metadata.version(module)
        except Exception:  # pragma: no cover
            versions[module] = "unknown"
    return versions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment-dir", required=True, type=pathlib.Path)
    parser.add_argument(
        "--manifest", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.csv"
    )
    parser.add_argument(
        "--lock", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.lock.json"
    )
    parser.add_argument(
        "--mirror-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "docs",
        help=(
            "where to copy the small machine-readable reports. Models and feature "
            "tables stay in the experiment directory; the JSON reports are "
            "auditable artefacts and belong in the repo. Pass an empty string to skip."
        ),
    )
    args = parser.parse_args()

    manifest_hash = verify_manifest_unchanged(args.manifest, args.lock)
    experiment_dir = args.experiment_dir
    outcome = run(experiment_dir, manifest_hash)

    config = {
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "phase": "WHO CNS 2021 grade baselines (majority, logistic, gradient boosting)",
        "manifest": "docs/grade_manifest.csv",
        "manifest_hash": manifest_hash,
        "seed": SEED,
        "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED},
        "splits_used": ["train", "val"],
        "test_split": {
            "loaded": False,
            "inspected": False,
            "metrics_calculated": False,
            "note": "frozen; opened once, later, after model selection is finalised",
        },
        "model_features": list(MODEL_FEATURES),
        "n_model_features": len(MODEL_FEATURES),
        "grids": {
            "logistic_C": list(LOGISTIC_C_GRID),
            "gbm_max_depth": list(GBM_MAX_DEPTH_GRID),
            "class_weight": list(CLASS_WEIGHT_GRID),
            "threshold": {"low": 0.05, "high": 0.95, "step": 0.01},
        },
        "gbm_fixed_parameters": GBM_FIXED,
        "cross_validation_folds": CV_FOLDS,
        "software_versions": _versions(),
        "counts": outcome["counts"],
    }
    (experiment_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )

    validation_metrics = {
        "generated_utc": config["generated_utc"],
        "split": "val",
        "manifest_hash": manifest_hash,
        "primary_metric": "balanced_accuracy",
        "models": outcome["reports"],
        "test_metrics_calculated": False,
    }
    (experiment_dir / "validation_metrics.json").write_text(
        json.dumps(validation_metrics, indent=2) + "\n"
    )

    results = {
        "generated_utc": config["generated_utc"],
        "manifest_hash": manifest_hash,
        "seed": SEED,
        "counts": outcome["counts"],
        "class_weights": outcome["class_weights"],
        "comparison": _comparison_table(outcome["reports"]),
        "models": outcome["details"],
        "sanity_checks": outcome["sanity_checks"],
        "escalation": outcome["escalation"],
        "artefacts": outcome["artefacts"],
        "test_split": config["test_split"],
    }
    (experiment_dir / "baseline_results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )

    if args.mirror_dir and str(args.mirror_dir):
        args.mirror_dir.mkdir(parents=True, exist_ok=True)
        for source, target in (
            (results, "grade_baseline_results.json"),
            (validation_metrics, "grade_baseline_validation_metrics.json"),
            (config, "grade_baseline_config.json"),
        ):
            (args.mirror_dir / target).write_text(json.dumps(source, indent=2) + "\n")

    print(f"manifest hash : {manifest_hash}")
    print(f"train {outcome['counts']['train_patients']} / val {outcome['counts']['val_patients']}")
    print()
    header = f"{'model':<22}{'bal acc':>22}{'sens':>20}{'spec':>20}{'ROC-AUC':>22}"
    print(header)
    print("-" * len(header))
    for name, report in outcome["reports"].items():
        m = report["metrics"]
        print(
            f"{name:<22}"
            f"{_fmt(m['balanced_accuracy']):>22}"
            f"{_fmt(m['sensitivity']):>20}"
            f"{_fmt(m['specificity']):>20}"
            f"{_fmt(m['roc_auc']):>22}"
        )
    print()
    for step in outcome["escalation"]["steps"]:
        verdict = "replaces" if step["challenger_replaces_incumbent"] else "does NOT replace"
        print(
            f"  {step['challenger']} {verdict} {step['incumbent']}: "
            f"margin {step['margin']:+.4f} vs bar {step['bar_ci_half_width_of_incumbent']:.4f}"
        )
    print(f"  surviving model: {outcome['escalation']['surviving_model']}")
    print()
    print(f"wrote {experiment_dir / 'baseline_results.json'}")
    print(f"wrote {experiment_dir / 'validation_metrics.json'}")
    print(f"wrote {experiment_dir / 'experiment_config.json'}")
    if args.mirror_dir and str(args.mirror_dir):
        print(f"mirrored JSON reports into {args.mirror_dir}")
    print("test split: not loaded, not inspected, no metrics calculated")
    return 0


def _comparison_table(reports: dict) -> list[dict]:
    """§15's table: one row per model, point estimate and interval per metric."""
    wanted = ("balanced_accuracy", "sensitivity", "specificity", "f1", "roc_auc", "pr_auc")
    table = []
    for name, report in reports.items():
        row = {"model": name, "threshold": report["threshold"]}
        for metric in wanted:
            interval = report["metrics"][metric]
            row[metric] = {
                "point": interval["point"],
                "lower": interval.get("lower"),
                "upper": interval.get("upper"),
                "method": interval.get("method"),
            }
        table.append(row)
    return table


def _fmt(interval: dict) -> str:
    if interval.get("point") is None:
        return "n/a"
    if interval.get("lower") is None:
        return f"{interval['point']:.3f}"
    return f"{interval['point']:.3f} [{interval['lower']:.3f}-{interval['upper']:.3f}]"


if __name__ == "__main__":
    sys.exit(main())
