"""Phase 23: the pre-registered 2-D ResNet-18 grade experiment, end to end.

Implements ``docs/grade_resnet18_preregistration.md``. Every number this module
reports is patient-level and validation-only; the test split is never opened.

The question, stated once
------------------------
Does an image-based CNN that sees MRI voxels and a **binary** whole-tumour ROI —
and is structurally unable to see the grade-defining compartment annotation —
provide reproducible patient-level grading signal beyond the non-circular
classical baseline?

The reference is **not** Phase 22's headline 0.987. That figure is reproduced by
two compartment-presence flags which are the imaging expression of the WHO CNS
2021 grade-4 criteria themselves. The reference is the ``compartment_free``
ablation, ~0.930 balanced accuracy / ~0.940 ROC-AUC, recomputed here with
confidence intervals and with **no re-selection of anything**.

Order of operations, which is the point
--------------------------------------
``` text
1  recompute the reference baseline           (no tuning; CI half-width only)
2  train the three pre-registered configs     (validation-selected checkpoint)
3  freeze the checkpoint
4  evaluate: metrics, intervals               <- the headline
5  calibration, exposure, failure analysis    <- after the freeze, never before
6  train-only 5-fold cross-validation         <- separate, cannot feed back
7  apply the escalation rule as written
```

Steps 5 and 6 come after step 3 on purpose. Inspecting errors and then changing
the model would make step 4 no longer a held-out number, and the
pre-registration says that any error-driven change starts a new experiment.

Usage
-----
    python training/grade/resnet18.py \\
        --cache-dir       "/Volumes/Extreme SSD/UCSF-PDGM/preprocessed" \\
        --baseline-dir    "/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_baselines" \\
        --experiment-dir  "/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_resnet18"
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import pathlib
import platform
import sys
import time

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.grade.baseline import fit_logistic, load_table  # noqa: E402
from training.grade.cnn_data import (  # noqa: E402
    AGGREGATIONS,
    MODEL_INPUT_CHANNELS,
    N_MODEL_CHANNELS,
    PRIMARY_AGGREGATION,
    aggregate_to_patients,
    apply_channel_statistics,
    apply_augmentation_batch,
    augmentation_contract,
    build_slice_table,
    channel_statistics,
    load_patient_index,
    load_split,
    positive_weight,
    sample_augmentation,
)
from training.grade.cnn_model import (  # noqa: E402
    build_resnet18,
    describe_model,
    load_checkpoint,
    save_checkpoint,
)
from training.grade.features import FEATURE_SUBSETS, to_arrays  # noqa: E402
from training.grade.metrics import (  # noqa: E402
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    binary_report,
    ci_half_width,
    expected_calibration_error,
)
from training.grade.resolve_data import verify_manifest_unchanged  # noqa: E402

#: The project-wide grade seed, unchanged from Phase 22.
SEED = 20240517

#: Fixed, not tuned. Phase 22 tuned its threshold on validation and recorded
#: that as optimism; the CNN does not get that advantage, and 0.5 is also what
#: Phase 22's own search picked for ``compartment_free``.
THRESHOLD = 0.5

#: The entire search space. Ordered by increasing capacity, which is also the
#: tie-break order of the checkpoint-selection rule.
CONFIGURATIONS = (
    {
        "name": "frozen_trunk",
        "trainable_scope": "conv1_bn1_layer4_fc",
        "learning_rate": 3e-4,
    },
    {"name": "full_lr1e-4", "trainable_scope": "all", "learning_rate": 1e-4},
    {"name": "full_lr3e-4", "trainable_scope": "all", "learning_rate": 3e-4},
)

#: Shared across every configuration. Pre-registration §10.
TRAINING = {
    "optimizer": "AdamW",
    "betas": [0.9, 0.999],
    "weight_decay": 1e-4,
    "batch_size": 32,
    "max_epochs": 25,
    "scheduler": "CosineAnnealingLR(T_max=max_epochs, eta_min=0)",
    "grad_clip_norm": 1.0,
    "loss": "BCEWithLogitsLoss(pos_weight = n_neg_train_slices / n_pos_train_slices)",
    "early_stopping_patience": 6,
    "early_stopping_metric": "patient-level validation balanced accuracy @ 0.5",
    "dataloader_workers": 0,
}

#: Two configurations within this many points of balanced accuracy count as a
#: tie, and a tie goes to the earlier — simpler — configuration.
TIE_TOLERANCE = 0.010

#: Folds for the train-only stability check. Never mixed with the primary run.
CV_FOLDS = 5

#: The reference baseline: Phase 22's ``compartment_free`` ablation, copied
#: exactly. Nothing about it is re-selected here.
REFERENCE = {
    "model": "logistic_regression",
    "feature_subset": "compartment_free",
    "C": 1.0,
    "class_weight": "balanced",
    "threshold": 0.5,
    "source": "docs/grade_baseline_results.json sanity_checks."
    "compartment_annotation_circularity.subsets.compartment_free",
}


class ExperimentError(RuntimeError):
    """The experiment cannot be run as pre-registered."""


# --------------------------------------------------------------------------
# Step 1 — the reference baseline, with the interval the rule needs
# --------------------------------------------------------------------------


def reference_baseline(baseline_dir: pathlib.Path) -> dict:
    """Recompute Phase 22's ``compartment_free`` logistic, with intervals.

    Phase 22 reported this ablation as point estimates only, and the escalation
    rule needs the 95 % CI half-width of the incumbent. So the *same* fitted
    configuration is rebuilt from the *same* feature tables — C, class weights,
    feature subset and threshold all copied from Phase 22, none re-selected —
    purely to attach an interval to a number that already exists.

    ``load_table`` refuses a table containing a test row, so this step cannot
    reach the frozen split either.
    """
    train_rows = load_table(baseline_dir / "feature_table_train.parquet")
    val_rows = load_table(baseline_dir / "feature_table_val.parquet")
    features = FEATURE_SUBSETS[REFERENCE["feature_subset"]]

    X_train, y_train, _ = to_arrays(train_rows, features)
    X_val, y_val, _ = to_arrays(val_rows, features)
    model = fit_logistic(
        X_train, y_train, C=REFERENCE["C"], class_weight=REFERENCE["class_weight"]
    )
    probability = model.predict_proba(X_val)[:, 1]
    prediction = (probability >= REFERENCE["threshold"]).astype(int)

    report = binary_report(
        y_val,
        prediction,
        probability,
        split="val",
        model="logistic_compartment_free",
        threshold=REFERENCE["threshold"],
    )
    balanced = report["metrics"]["balanced_accuracy"]
    return {
        "configuration": dict(REFERENCE),
        "n_features": len(features),
        "features": list(features),
        "report": report,
        "balanced_accuracy": balanced["point"],
        "roc_auc": report["metrics"]["roc_auc"]["point"],
        "ci_half_width_balanced_accuracy": ci_half_width(balanced),
        "status": (
            "reference validation performance on 99 patients, not proven "
            "achievable performance"
        ),
        "why_not_the_0987_result": (
            "Phase 22 §11.3: has_enhancing and has_necrosis alone reproduce "
            "0.987 on this validation set, and they are the imaging expression "
            "of the WHO CNS 2021 grade-4 criteria, so a model given them is "
            "partly handed the answer. compartment_free is the non-circular "
            "subset and is the only legitimate comparison here."
        ),
    }


# --------------------------------------------------------------------------
# Batching — written out rather than delegated, so it stays deterministic
# --------------------------------------------------------------------------


def make_batch(
    slice_table: list[dict],
    stacks: dict,
    indices,
    statistics: dict,
    *,
    augment: bool,
    epoch: int,
) -> np.ndarray:
    """Assemble one ``(N, 4, H, W)`` float32 batch.

    Augmentation happens on the cache scale ([0, 1]) and standardisation after
    it, which is the order the pre-registration states: the intensity gain and
    offset are fractions of the cache range, and applying them after
    standardisation would make them mean something else.

    The per-sample generator is seeded by ``(SEED, epoch, slice index)`` so the
    augmentation is a pure function of where a sample sits, not of how many
    samples were drawn before it.
    """
    first = stacks[slice_table[indices[0]]["patient_id"]]
    batch = np.empty(
        (len(indices), N_MODEL_CHANNELS, first.shape[2], first.shape[3]),
        dtype=np.float32,
    )
    for position, index in enumerate(indices):
        row = slice_table[index]
        batch[position] = stacks[row["patient_id"]][row["slice_position"]]
    if augment:
        # One generator per sample, seeded by where the sample sits rather than
        # by how many were drawn before it, so the batch order cannot change
        # what any individual sample looks like.
        parameters = [
            sample_augmentation(np.random.default_rng([SEED, epoch, int(index)]))
            for index in indices
        ]
        batch = apply_augmentation_batch(batch, parameters)
    return apply_channel_statistics(batch, statistics)


def _predict_slices(
    model, slice_table, stacks, statistics, *, device, batch_size
) -> np.ndarray:
    """Slice probabilities for a whole split, deterministically and in order."""
    import torch

    model.eval()
    out: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(slice_table), batch_size):
            indices = list(range(start, min(start + batch_size, len(slice_table))))
            batch = make_batch(
                slice_table, stacks, indices, statistics, augment=False, epoch=0
            )
            logits = model(torch.from_numpy(batch).to(device)).reshape(-1)
            out.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def _patient_scores(slice_table, probabilities) -> dict:
    """Patient-level aggregation plus the balanced accuracy used for selection."""
    from sklearn.metrics import balanced_accuracy_score

    aggregated = aggregate_to_patients(
        slice_table, probabilities, method=PRIMARY_AGGREGATION
    )
    prediction = (aggregated["probability"] >= THRESHOLD).astype(int)
    aggregated["prediction"] = prediction
    aggregated["balanced_accuracy"] = float(
        balanced_accuracy_score(aggregated["label"], prediction)
    )
    return aggregated


# --------------------------------------------------------------------------
# Step 2 — training one pre-registered configuration
# --------------------------------------------------------------------------


def train_configuration(
    configuration: dict,
    *,
    train_table: list[dict],
    train_stacks: dict,
    eval_table: list[dict],
    eval_stacks: dict,
    statistics: dict,
    device,
    pretrained: bool,
    max_epochs: int,
    patience: int,
    fixed_epochs: int | None = None,
    progress: bool = True,
) -> dict:
    """Train one configuration and return its history and best epoch.

    ``fixed_epochs`` turns off early stopping and best-epoch selection, which is
    what the cross-validation check needs: choosing a stopping point on a
    held-out fold would tune on the thing being measured.
    """
    import torch

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = build_resnet18(
        in_channels=N_MODEL_CHANNELS,
        pretrained=pretrained,
        trainable_scope=configuration["trainable_scope"],
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=configuration["learning_rate"],
        betas=tuple(TRAINING["betas"]),
        weight_decay=TRAINING["weight_decay"],
    )
    epochs = fixed_epochs if fixed_epochs is not None else max_epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=0.0
    )
    weight = positive_weight(train_table)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([weight], dtype=torch.float32, device=device)
    )
    labels = np.asarray([row["label"] for row in train_table], dtype=np.float32)
    batch_size = TRAINING["batch_size"]

    history: list[dict] = []
    best = {"epoch": None, "balanced_accuracy": -1.0, "state": None}
    since_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.default_rng([SEED, epoch]).permutation(len(train_table))
        started = time.time()
        total_loss, seen = 0.0, 0
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch = make_batch(
                train_table, train_stacks, indices, statistics, augment=True, epoch=epoch
            )
            target = torch.from_numpy(labels[indices]).to(device).reshape(-1, 1)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(torch.from_numpy(batch).to(device)), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, TRAINING["grad_clip_norm"])
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(indices)
            seen += len(indices)
        scheduler.step()

        probabilities = _predict_slices(
            model, eval_table, eval_stacks, statistics, device=device,
            batch_size=batch_size,
        )
        scores = _patient_scores(eval_table, probabilities)
        entry = {
            "epoch": epoch,
            "train_loss": total_loss / max(seen, 1),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "eval_patient_balanced_accuracy": scores["balanced_accuracy"],
            "eval_patient_mean_probability": float(scores["probability"].mean()),
            "seconds": round(time.time() - started, 1),
        }
        try:
            from sklearn.metrics import roc_auc_score

            entry["eval_patient_roc_auc"] = float(
                roc_auc_score(scores["label"], scores["probability"])
            )
        except ValueError:  # pragma: no cover - both classes are present
            entry["eval_patient_roc_auc"] = None
        history.append(entry)
        if progress:
            print(
                f"  [{configuration['name']}] epoch {epoch:2d}/{epochs} "
                f"loss {entry['train_loss']:.4f} "
                f"patient BA {entry['eval_patient_balanced_accuracy']:.4f} "
                f"({entry['seconds']}s)",
                flush=True,
            )

        if fixed_epochs is not None:
            continue
        # Strictly greater: a tie keeps the earlier epoch, as the rule says.
        if scores["balanced_accuracy"] > best["balanced_accuracy"] + 1e-12:
            best = {
                "epoch": epoch,
                "balanced_accuracy": scores["balanced_accuracy"],
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
            since_improvement = 0
        else:
            since_improvement += 1
            if since_improvement >= patience:
                if progress:
                    print(
                        f"  [{configuration['name']}] early stop at epoch {epoch} "
                        f"(no improvement for {patience} epochs)",
                        flush=True,
                    )
                break

    return {
        "configuration": dict(configuration),
        "pos_weight": weight,
        "epochs_run": len(history),
        "history": history,
        "best_epoch": best["epoch"],
        "best_balanced_accuracy": (
            best["balanced_accuracy"] if best["epoch"] is not None else None
        ),
        "best_state": best["state"],
        "final_model": model,
    }


# --------------------------------------------------------------------------
# Step 3 — the checkpoint-selection rule, applied as written
# --------------------------------------------------------------------------


def select_checkpoint(runs: list[dict]) -> dict:
    """Pick one configuration and epoch. Validation only, rule first.

    The rule, from pre-registration §13: highest patient-level validation
    balanced accuracy; and if two configurations are within
    :data:`TIE_TOLERANCE`, the earlier — simpler — configuration wins rather
    than the more favourable fluctuation.
    """
    scored = [
        {
            "configuration": run["configuration"]["name"],
            "order": position,
            "best_epoch": run["best_epoch"],
            "best_balanced_accuracy": run["best_balanced_accuracy"],
        }
        for position, run in enumerate(runs)
    ]
    leader = max(scored, key=lambda r: r["best_balanced_accuracy"])
    tied = [
        entry
        for entry in scored
        if entry["best_balanced_accuracy"]
        >= leader["best_balanced_accuracy"] - TIE_TOLERANCE
    ]
    chosen = min(tied, key=lambda r: r["order"])
    return {
        "rule": (
            "highest patient-level validation balanced accuracy at a fixed 0.5 "
            f"threshold; configurations within {TIE_TOLERANCE} of the leader are "
            "a tie and the tie goes to the earlier (simpler) configuration; "
            "within a configuration, ties go to the earlier epoch "
            "(docs/grade_resnet18_preregistration.md §13)"
        ),
        "candidates": scored,
        "leader_by_raw_score": leader["configuration"],
        "tie_tolerance": TIE_TOLERANCE,
        "tied_with_leader": [entry["configuration"] for entry in tied],
        "selected_configuration": chosen["configuration"],
        "selected_epoch": chosen["best_epoch"],
        "selected_balanced_accuracy": chosen["best_balanced_accuracy"],
        "simpler_model_preferred_over_leader": chosen["configuration"]
        != leader["configuration"],
        "decided_using": "validation only; the test split was not opened",
    }


# --------------------------------------------------------------------------
# Step 5 — calibration, after the freeze
# --------------------------------------------------------------------------


def fit_temperature(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    """One scalar temperature, fitted by NLL on **train** patient probabilities.

    Fitting on train rather than validation is the pre-registered choice: a
    temperature fitted on validation would make the reported calibration a
    measurement of its own training data. The headline probabilities stay
    uncalibrated; this is a labelled secondary.
    """
    from scipy.optimize import minimize_scalar

    probability = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-6, 1 - 1e-6)
    logit = np.log(probability / (1.0 - probability))
    y = np.asarray(labels, dtype=np.float64)

    def negative_log_likelihood(temperature: float) -> float:
        scaled = logit / temperature
        # log(1 + exp(-|z|)) form, so a large |z| cannot overflow.
        return float(
            np.mean(np.logaddexp(0.0, scaled) - y * scaled)
        )

    result = minimize_scalar(
        negative_log_likelihood, bounds=(0.05, 20.0), method="bounded"
    )
    temperature = float(result.x)
    return {
        "temperature": temperature,
        "fitted_on": "train patient-level aggregated probabilities",
        "fitted_with": "NLL minimisation, bounded Brent on [0.05, 20]",
        "train_nll_before": negative_log_likelihood(1.0),
        "train_nll_after": negative_log_likelihood(temperature),
        "n_train_patients": int(y.size),
        "validation_used_to_fit": False,
        "test_used_to_fit": False,
    }


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    probability = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-6, 1 - 1e-6)
    logit = np.log(probability / (1.0 - probability)) / temperature
    return 1.0 / (1.0 + np.exp(-logit))


def brier_score(labels, probabilities) -> float:
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(probabilities, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def calibration_report(val_scores: dict, train_scores: dict) -> dict:
    """ECE, Brier and reliability, uncalibrated and temperature-scaled."""
    temperature = fit_temperature(train_scores["probability"], train_scores["label"])
    scaled = apply_temperature(val_scores["probability"], temperature["temperature"])
    uncalibrated = expected_calibration_error(
        val_scores["label"], val_scores["probability"]
    )
    calibrated = expected_calibration_error(val_scores["label"], scaled)
    return {
        "split": "val",
        "unit": "patient",
        "aggregation": PRIMARY_AGGREGATION,
        "headline_probabilities_are": "uncalibrated",
        "uncalibrated": {
            "ece": uncalibrated["ece"],
            "brier": brier_score(val_scores["label"], val_scores["probability"]),
            "bins": uncalibrated["bins"],
            "binning": uncalibrated["binning"],
            "reliability": uncalibrated["bin_detail"],
        },
        "temperature_scaling": temperature,
        "calibrated_secondary": {
            "ece": calibrated["ece"],
            "brier": brier_score(val_scores["label"], scaled),
            "reliability": calibrated["bin_detail"],
            "status": (
                "secondary; the headline metrics in metrics.json are computed on "
                "the uncalibrated probabilities"
            ),
        },
    }


# --------------------------------------------------------------------------
# Step 5 — exposure and failures, after the freeze
# --------------------------------------------------------------------------


def exposure_breakdown(records: list[dict], scores: dict) -> dict:
    """Validation performance by U-Net exposure, with the confound attached."""
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    by_patient = {r["patient_id"]: r for r in records}
    status = np.asarray(
        [by_patient[p]["segmentation_exposure_status"] for p in scores["patient_ids"]]
    )
    strata = {}
    for name in ("exposed", "unexposed"):
        index = np.flatnonzero(status == name)
        if index.size == 0:  # pragma: no cover - both strata are populated
            strata[name] = {"n": 0, "estimable": False}
            continue
        true = scores["label"][index]
        prediction = scores["prediction"][index]
        probability = scores["probability"][index]
        positives, negatives = int(true.sum()), int((1 - true).sum())
        entry = {
            "n": int(index.size),
            "grade_4": positives,
            "grade_2_3": negatives,
            "accuracy": float((true == prediction).mean()),
            "sensitivity": float(prediction[true == 1].mean()) if positives else None,
            "specificity": (
                float(1 - prediction[true == 0].mean()) if negatives else None
            ),
        }
        if positives and negatives:
            entry["balanced_accuracy"] = float(balanced_accuracy_score(true, prediction))
            entry["roc_auc"] = float(roc_auc_score(true, probability))
            entry["estimable"] = True
        else:
            entry["balanced_accuracy"] = None
            entry["roc_auc"] = None
            entry["estimable"] = False
            entry["reason"] = (
                f"the {name} validation stratum holds only "
                f"{'grade 4' if negatives == 0 else 'grade 2/3'} patients, so a "
                "balance-aware metric has no second class to average over"
            )
        strata[name] = entry
    return {
        "split": "val",
        "audited_population": {
            "exposed": 260,
            "unexposed": 235,
            "exposed_that_are_grade_4": 260,
        },
        "strata": strata,
        "interpretation_limit": (
            "Exposure is perfectly collinear with the target: all 260 exposed "
            "patients in the audited population are grade 4. No exposure-"
            "stratified result here is causal, a balanced accuracy for the "
            "exposed stratum is not meaningful, and the unexposed stratum does "
            "not demonstrate generalisation."
        ),
    }


def failure_analysis(records: list[dict], scores: dict, stacks: dict) -> dict:
    """Every misclassified validation patient, and what they have in common.

    Run **after** the checkpoint is frozen. Reading this and then changing the
    model would make the frozen evaluation no longer held out; the
    pre-registration says such a change starts a new experiment.
    """
    by_patient = {r["patient_id"]: r for r in records}
    rows: list[dict] = []
    for position, patient in enumerate(scores["patient_ids"]):
        record = by_patient[patient]
        stack = stacks[patient]
        mask_fraction = float((stack[:, 3] > 0).astype(np.float32).mean())
        rows.append(
            {
                "patient_id": patient,
                "study_id": record["study_id"],
                "true_binary_grade": int(scores["label"][position]),
                "true_original_who_grade": record["original_who_grade"],
                "predicted_binary_grade": int(scores["prediction"][position]),
                "probability": float(scores["probability"][position]),
                "number_of_slices": int(scores["n_slices"][position]),
                "roi_tumour_voxels": record["tumour_voxels"],
                "roi_box_side_px": (
                    int(record["box"][1] - record["box"][0])
                    if isinstance(record["box"], list)
                    else None
                ),
                "mean_mask_fraction_of_roi": mask_fraction,
                "exposure_status": record["segmentation_exposure_status"],
                "correct": int(scores["label"][position])
                == int(scores["prediction"][position]),
            }
        )

    errors = [r for r in rows if not r["correct"]]
    correct = [r for r in rows if r["correct"]]

    def summarise(subset: list[dict], key: str) -> dict:
        values = [r[key] for r in subset if r[key] is not None]
        if not values:
            return {"n": 0}
        array = np.asarray(values, dtype=np.float64)
        return {
            "n": int(array.size),
            "median": float(np.median(array)),
            "min": float(array.min()),
            "max": float(array.max()),
        }

    borderline = [r for r in errors if abs(r["probability"] - THRESHOLD) < 0.10]
    return {
        "split": "val",
        "threshold": THRESHOLD,
        "n_patients": len(rows),
        "n_misclassified": len(errors),
        "false_negatives_grade_4_called_2_3": sum(
            1 for r in errors if r["true_binary_grade"] == 1
        ),
        "false_positives_grade_2_3_called_4": sum(
            1 for r in errors if r["true_binary_grade"] == 0
        ),
        "misclassified": sorted(errors, key=lambda r: r["probability"]),
        "patterns": {
            "tumour_voxels": {
                "misclassified": summarise(errors, "roi_tumour_voxels"),
                "correct": summarise(correct, "roi_tumour_voxels"),
                "question": "are the errors the small tumours?",
            },
            "mask_fraction_of_roi": {
                "misclassified": summarise(errors, "mean_mask_fraction_of_roi"),
                "correct": summarise(correct, "mean_mask_fraction_of_roi"),
                "question": "are the errors the tumours that barely fill the ROI?",
            },
            "slices_per_patient": {
                "misclassified": summarise(errors, "number_of_slices"),
                "correct": summarise(correct, "number_of_slices"),
                "question": "are the errors the patients with fewer slices to average?",
            },
            "borderline_probability": {
                "definition": f"|p - {THRESHOLD}| < 0.10",
                "n_misclassified_that_are_borderline": len(borderline),
                "patient_ids": [r["patient_id"] for r in borderline],
                "reading": (
                    "a borderline error is a ranking that is nearly right and a "
                    "threshold that is nearly wrong; a confident error is not"
                ),
            },
            "exposure": {
                status: sum(1 for r in errors if r["exposure_status"] == status)
                for status in ("exposed", "unexposed")
            },
        },
        "protocol_note": (
            "produced after the checkpoint was frozen and after the headline "
            "metrics were computed. No model change was made on the basis of "
            "this analysis; per pre-registration §17 such a change would start a "
            "new experiment rather than revise this one."
        ),
    }


# --------------------------------------------------------------------------
# Step 6 — train-only cross-validation, kept separate
# --------------------------------------------------------------------------


def cross_validate(
    configuration: dict,
    records: list[dict],
    stacks: dict,
    *,
    epochs: int,
    device,
    pretrained: bool,
    progress: bool = True,
) -> dict:
    """5-fold patient-level CV inside the 298 training patients. Diagnostic only.

    Deliberately weaker than the primary experiment, in three ways that all push
    the same direction: a fixed epoch count rather than early stopping, a fixed
    0.5 threshold, and channel statistics refitted inside every fold. Each of
    those would otherwise let a fold tune on the data it is scored against.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    labels = np.asarray([r["binary_grade"] for r in records], dtype=np.int64)
    folds = list(
        StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED).split(
            np.zeros((len(records), 1)), labels
        )
    )
    results = []
    for number, (fit_index, score_index) in enumerate(folds, start=1):
        fit_records = [records[i] for i in fit_index]
        score_records = [records[i] for i in score_index]
        statistics = channel_statistics(stacks, fit_records)
        fit_table = build_slice_table(fit_records, stacks)
        score_table = build_slice_table(score_records, stacks)
        if progress:
            print(
                f"  CV fold {number}/{CV_FOLDS}: "
                f"{len(fit_records)} fit / {len(score_records)} score patients",
                flush=True,
            )
        run = train_configuration(
            configuration,
            train_table=fit_table,
            train_stacks=stacks,
            eval_table=score_table,
            eval_stacks=stacks,
            statistics=statistics,
            device=device,
            pretrained=pretrained,
            max_epochs=epochs,
            patience=TRAINING["early_stopping_patience"],
            fixed_epochs=epochs,
            progress=progress,
        )
        probabilities = _predict_slices(
            run["final_model"],
            score_table,
            stacks,
            statistics,
            device=device,
            batch_size=TRAINING["batch_size"],
        )
        scores = _patient_scores(score_table, probabilities)
        results.append(
            {
                "fold": number,
                "fit_patients": len(fit_records),
                "score_patients": len(score_records),
                "balanced_accuracy": scores["balanced_accuracy"],
                "roc_auc": float(roc_auc_score(scores["label"], scores["probability"])),
                "accuracy": float((scores["label"] == scores["prediction"]).mean()),
            }
        )
        del run

    balanced = np.asarray([r["balanced_accuracy"] for r in results])
    auc = np.asarray([r["roc_auc"] for r in results])
    return {
        "purpose": "stability estimate; diagnostic only",
        "data": "the 298 training patients only; validation and test not used",
        "folds": CV_FOLDS,
        "seed": SEED,
        "configuration": dict(configuration),
        "epochs_per_fold": epochs,
        "threshold": THRESHOLD,
        "aggregation": PRIMARY_AGGREGATION,
        "no_early_stopping": True,
        "channel_statistics_refitted_per_fold": True,
        "per_fold": results,
        "balanced_accuracy_mean": float(balanced.mean()),
        "balanced_accuracy_std": float(balanced.std()),
        "roc_auc_mean": float(auc.mean()),
        "roc_auc_std": float(auc.std()),
        "cannot_feed_back": (
            "the primary train/validation experiment was frozen before this ran "
            "and is not revised by it (pre-registration §15)"
        ),
    }


# --------------------------------------------------------------------------
# Step 7 — the escalation rule
# --------------------------------------------------------------------------


def escalation_decision(reference: dict, cnn_report: dict) -> dict:
    """Apply ``grade_training_plan.md`` §6 against the non-circular baseline."""
    incumbent = reference["balanced_accuracy"]
    bar = reference["ci_half_width_balanced_accuracy"]
    challenger = cnn_report["metrics"]["balanced_accuracy"]["point"]
    margin = challenger - incumbent
    satisfied = bar is not None and margin > bar
    return {
        "rule": (
            "the CNN replaces the simpler model only if its validation balanced "
            "accuracy exceeds the simpler model's by more than the 95 % CI "
            "half-width of the simpler model's estimate; ties go to the simpler "
            "model (docs/grade_training_plan.md §6)"
        ),
        "reference_model": "logistic regression on the 13 compartment-free features",
        "reference_is_non_circular": True,
        "reference_balanced_accuracy": incumbent,
        "reference_roc_auc": reference["roc_auc"],
        "reference_ci_half_width": bar,
        "cnn_balanced_accuracy": challenger,
        "cnn_roc_auc": cnn_report["metrics"]["roc_auc"]["point"],
        "difference": float(margin),
        "criterion": f"difference > {bar}",
        "criterion_satisfied": bool(satisfied),
        "conclusion": (
            "the CNN clears the pre-committed bar against the non-circular "
            "baseline on validation"
            if satisfied
            else "the CNN does NOT clear the pre-committed bar; it is not "
            "declared superior to the compartment-free classical baseline"
        ),
        "evaluated_on": "validation",
        "test_split_used": False,
        "caveat": (
            "both sides of this comparison are validation estimates on the same "
            "99 patients, 20 of them negative. The reference is reference "
            "validation performance, not proven achievable performance."
        ),
    }


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def _device(requested: str):
    import torch

    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():  # pragma: no cover - no CUDA on this machine
        return torch.device("cuda")
    return torch.device("cpu")  # pragma: no cover


def _versions() -> dict:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for module in ("numpy", "scipy", "scikit-learn", "torch", "torchvision"):
        try:
            import importlib.metadata as metadata

            versions[module] = metadata.version(module)
        except Exception:  # pragma: no cover
            versions[module] = "unknown"
    return versions


def _repo_relative(path: pathlib.Path) -> str:
    """Repo-relative if it is inside the repo, absolute otherwise.

    The real run reads ``docs/grade_manifest.csv``; a smoke run points
    ``--manifest`` at a scratch copy, and a crash while writing the config
    after training has finished would throw away an hour of compute.
    """
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _write_json(path: pathlib.Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_jsonable) + "\n")


def _jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pathlib.Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value)}")  # pragma: no cover


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=pathlib.Path("/Volumes/Extreme SSD/UCSF-PDGM/preprocessed"),
    )
    parser.add_argument(
        "--baseline-dir",
        type=pathlib.Path,
        default=pathlib.Path(
            "/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_baselines"
        ),
    )
    parser.add_argument(
        "--experiment-dir",
        type=pathlib.Path,
        default=pathlib.Path(
            "/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_resnet18"
        ),
    )
    parser.add_argument(
        "--manifest", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.csv"
    )
    parser.add_argument(
        "--lock", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.lock.json"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-epochs", type=int, default=TRAINING["max_epochs"])
    parser.add_argument(
        "--patience", type=int, default=TRAINING["early_stopping_patience"]
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="build the network without ImageNet weights; recorded in the config",
    )
    parser.add_argument("--skip-cv", action="store_true")
    parser.add_argument(
        "--docs-dir", type=pathlib.Path, default=REPO_ROOT / "docs",
        help="where the small committed JSON mirrors are written",
    )
    args = parser.parse_args()

    manifest_hash = verify_manifest_unchanged(args.manifest, args.lock)
    device = _device(args.device)
    pretrained = not args.no_pretrained
    experiment_dir = args.experiment_dir
    experiment_dir.mkdir(parents=True, exist_ok=True)
    started = _dt.datetime.now(_dt.timezone.utc)

    print(f"device          : {device}")
    print(f"manifest hash   : {manifest_hash}")

    # -- Step 0: the frozen split, and nothing from test ---------------------
    records = load_patient_index(args.manifest, args.cache_dir, splits=("train", "val"))
    train_records = [r for r in records if r["dataset_split"] == "train"]
    val_records = [r for r in records if r["dataset_split"] == "val"]
    if (len(train_records), len(val_records)) != (298, 99):
        raise ExperimentError(
            f"expected 298 train / 99 val patients, got {len(train_records)} / "
            f"{len(val_records)}; the frozen split must not have changed"
        )
    print(f"patients        : train {len(train_records)} · val {len(val_records)}")

    loaded_train = load_split(train_records)
    loaded_val = load_split(val_records)
    stacks = {**loaded_train["stacks"], **loaded_val["stacks"]}
    dropped = loaded_train["dropped_slices"] + loaded_val["dropped_slices"]
    statistics = channel_statistics(stacks, train_records)
    train_table = build_slice_table(train_records, stacks)
    val_table = build_slice_table(val_records, stacks)
    print(f"slices          : train {len(train_table)} · val {len(val_table)}")

    # -- Step 1: the reference baseline -------------------------------------
    print("reference baseline (compartment-free logistic, no re-selection) ...")
    reference = reference_baseline(args.baseline_dir)
    print(
        f"  BA {reference['balanced_accuracy']:.4f} "
        f"(CI half-width {reference['ci_half_width_balanced_accuracy']:.4f}) · "
        f"AUC {reference['roc_auc']:.4f}"
    )

    # -- Step 2: the three pre-registered configurations --------------------
    runs = []
    for configuration in CONFIGURATIONS:
        print(f"training {configuration['name']} ...")
        runs.append(
            train_configuration(
                configuration,
                train_table=train_table,
                train_stacks=stacks,
                eval_table=val_table,
                eval_stacks=stacks,
                statistics=statistics,
                device=device,
                pretrained=pretrained,
                max_epochs=args.max_epochs,
                patience=args.patience,
            )
        )

    # -- Step 3: freeze one checkpoint --------------------------------------
    selection = select_checkpoint(runs)
    print(
        f"selected        : {selection['selected_configuration']} "
        f"epoch {selection['selected_epoch']} "
        f"(BA {selection['selected_balanced_accuracy']:.4f})"
    )
    chosen_run = next(
        r
        for r in runs
        if r["configuration"]["name"] == selection["selected_configuration"]
    )
    model = build_resnet18(
        in_channels=N_MODEL_CHANNELS,
        pretrained=False,
        trainable_scope=chosen_run["configuration"]["trainable_scope"],
    )
    model.load_state_dict(chosen_run["best_state"], strict=True)
    model = model.to(device)

    description = describe_model(
        model,
        pretrained=pretrained,
        trainable_scope=chosen_run["configuration"]["trainable_scope"],
    )
    checkpoint_path = experiment_dir / "best_checkpoint.pth"
    contract = save_checkpoint(
        model,
        checkpoint_path,
        {
            "phase": "23",
            "task": "WHO CNS 2021 grade 4 vs grade 2/3",
            "configuration": chosen_run["configuration"],
            "trainable_scope": chosen_run["configuration"]["trainable_scope"],
            "selected_epoch": selection["selected_epoch"],
            "threshold": THRESHOLD,
            "aggregation": PRIMARY_AGGREGATION,
            "channel_statistics": statistics,
            "manifest_hash": manifest_hash,
            "seed": SEED,
            "research_only": True,
            "not_for_production": (
                "research experiment; not integrated into the served application "
                "and not exposed through the API"
            ),
        },
    )

    # -- Step 4: the headline evaluation ------------------------------------
    reloaded, _ = load_checkpoint(checkpoint_path, map_location="cpu")
    reloaded = reloaded.to(device)
    val_slice_probabilities = _predict_slices(
        reloaded, val_table, stacks, statistics, device=device,
        batch_size=TRAINING["batch_size"],
    )
    val_scores = _patient_scores(val_table, val_slice_probabilities)
    report = binary_report(
        val_scores["label"],
        val_scores["prediction"],
        val_scores["probability"],
        split="val",
        model="resnet18_4channel",
        threshold=THRESHOLD,
    )
    print(
        f"validation      : BA {report['metrics']['balanced_accuracy']['point']:.4f} "
        f"· AUC {report['metrics']['roc_auc']['point']:.4f}"
    )

    train_slice_probabilities = _predict_slices(
        reloaded, train_table, stacks, statistics, device=device,
        batch_size=TRAINING["batch_size"],
    )
    train_scores = _patient_scores(train_table, train_slice_probabilities)

    # Secondary aggregations and a validation-tuned threshold: reported, and
    # used for nothing. Both are here so the report can say what they would
    # have given rather than leaving the reader to wonder.
    from sklearn.metrics import balanced_accuracy_score

    secondary = {
        "note": (
            "diagnostics only. The primary aggregation (mean) and the primary "
            "threshold (0.5) were fixed in the pre-registration and neither of "
            "these alternatives selected anything."
        ),
        "aggregations": {
            method: {
                "balanced_accuracy": float(
                    balanced_accuracy_score(
                        aggregate_to_patients(
                            val_table, val_slice_probabilities, method=method
                        )["label"],
                        (
                            aggregate_to_patients(
                                val_table, val_slice_probabilities, method=method
                            )["probability"]
                            >= THRESHOLD
                        ).astype(int),
                    )
                )
            }
            for method in AGGREGATIONS
        },
        "slice_level_balanced_accuracy": float(
            balanced_accuracy_score(
                [row["label"] for row in val_table],
                (val_slice_probabilities >= THRESHOLD).astype(int),
            )
        ),
        "slice_level_note": (
            "not a headline number: slices of one patient are not independent "
            "observations, and a slice-level metric silently multiplies the "
            "sample size by about 20"
        ),
    }
    best_threshold, best_threshold_ba = THRESHOLD, -1.0
    for candidate in np.round(np.arange(0.05, 0.96, 0.01), 2):
        value = float(
            balanced_accuracy_score(
                val_scores["label"],
                (val_scores["probability"] >= candidate).astype(int),
            )
        )
        if value > best_threshold_ba + 1e-12:
            best_threshold, best_threshold_ba = float(candidate), value
    secondary["validation_tuned_threshold"] = {
        "threshold": best_threshold,
        "balanced_accuracy": best_threshold_ba,
        "status": (
            "sensitivity analysis only. The reported result uses the fixed 0.5 "
            "threshold; tuning a threshold on the same 99 patients the result is "
            "reported on is the optimism Phase 22 documented."
        ),
    }

    # -- Step 5: calibration, exposure, failures ----------------------------
    calibration = calibration_report(val_scores, train_scores)
    exposure = exposure_breakdown(val_records, val_scores)
    failures = failure_analysis(val_records, val_scores, stacks)
    print(
        f"calibration     : ECE {calibration['uncalibrated']['ece']:.4f} "
        f"· Brier {calibration['uncalibrated']['brier']:.4f}"
    )
    print(f"misclassified   : {failures['n_misclassified']} validation patients")

    # -- Step 6: train-only cross-validation --------------------------------
    cross_validation = {
        "status": "skipped by --skip-cv",
    }
    if not args.skip_cv:
        print("train-only 5-fold cross-validation (diagnostic) ...")
        cross_validation = cross_validate(
            chosen_run["configuration"],
            train_records,
            stacks,
            epochs=selection["selected_epoch"],
            device=device,
            pretrained=pretrained,
        )
        print(
            f"  CV BA {cross_validation['balanced_accuracy_mean']:.4f} "
            f"± {cross_validation['balanced_accuracy_std']:.4f}"
        )

    # -- Step 7: the escalation rule ----------------------------------------
    escalation = escalation_decision(reference, report)
    print(f"escalation      : criterion satisfied = {escalation['criterion_satisfied']}")

    # -- Artefacts -----------------------------------------------------------
    test_split = {
        "loaded": False,
        "listed": False,
        "inspected": False,
        "predictions_calculated": False,
        "metrics_calculated": False,
        "used_for_any_selection": False,
        "enforcement": (
            "load_patient_index refuses the 'test' string and delegates to "
            "features.load_rows, which raises TestSplitAccessError; "
            "baseline.load_table refuses a feature table containing a test row"
        ),
    }
    config = {
        "generated_utc": started.isoformat(),
        "phase": "23 — 2-D ResNet-18, WHO CNS 2021 grade 4 vs grade 2/3",
        "pre_registration": "docs/grade_resnet18_preregistration.md",
        "research_only": True,
        "production_integration": None,
        "manifest": _repo_relative(args.manifest),
        "manifest_hash": manifest_hash,
        "seed": SEED,
        "device": str(device),
        "counts": {
            "train_patients": len(train_records),
            "val_patients": len(val_records),
            "train_slices": len(train_table),
            "val_slices": len(val_table),
            "train_grade_4": sum(1 for r in train_records if r["binary_grade"] == 1),
            "train_grade_2_3": sum(1 for r in train_records if r["binary_grade"] == 0),
            "val_grade_4": sum(1 for r in val_records if r["binary_grade"] == 1),
            "val_grade_2_3": sum(1 for r in val_records if r["binary_grade"] == 0),
        },
        "input": {
            "cache_dir": str(args.cache_dir),
            "cache_channels_available": 5,
            "model_input_channels": list(MODEL_INPUT_CHANNELS),
            "model_input_slice": "array[:, :4]",
            "mask_semantics": "binary whole tumour, segmentation > 0",
            "compartment_channels_provided": None,
            "compartment_presence_flags_provided": None,
            "t1_provided_to_model": False,
            "non_circularity": (
                "a single binary ROI cannot express which compartments the "
                "segmentation contains, so the network cannot receive the "
                "grade-defining annotation that made Phase 22's 0.987 circular"
            ),
        },
        "roi_and_slices": {
            "source": "Phase 21B cache, frozen; not regenerated for this phase",
            "orientation": "canonical RAS",
            "voxel_spacing": "native 1 mm iso UCSF-PDGM grid, not resampled",
            "slice_plane": "axial (third RAS axis)",
            "tumour_centring": "one box per study, centred on the whole-tumour projection",
            "context_factor": 2.8,
            "padding": "none; the box is slid inside the slice",
            "resize": "128 x 128, bilinear images / nearest mask re-binarised at 0.5",
            "min_tumour_voxels_per_slice": 32,
            "max_slices_per_study": 20,
            "slice_selection": "np.linspace over the qualifying indices, sorted",
            "normalisation": "per-crop 0.5/99.5 percentile clip then min-max to [0,1]",
            "slices_dropped_by_the_resample_guard": dropped,
        },
        "channel_statistics": statistics,
        "augmentation": augmentation_contract(),
        "architecture": description,
        "training": {**TRAINING, "max_epochs_used": args.max_epochs,
                     "patience_used": args.patience, "seed": SEED},
        "configurations_searched": [dict(c) for c in CONFIGURATIONS],
        "threshold": {
            "value": THRESHOLD,
            "tuned": False,
            "reason": (
                "fixed in advance. Phase 22 tuned its threshold on the same 99 "
                "validation patients it reported on; this phase does not."
            ),
        },
        "aggregation": {
            "primary": PRIMARY_AGGREGATION,
            "definition": "arithmetic mean of sigmoid outputs over the patient's cached slices",
            "fixed_before_training": True,
            "bootstrap_unit": "patient",
        },
        "determinism": {
            "seed": SEED,
            "seeded": ["weight init", "shuffling", "augmentation", "bootstrap", "CV folds"],
            "caveat": (
                "Apple MPS kernels are not guaranteed bit-reproducible, so a "
                "re-run may differ in the last decimals even with every seed "
                "fixed. Data selection, slice order and augmentation are exactly "
                "reproducible."
            ),
        },
        "software_versions": _versions(),
        "test_split": test_split,
    }

    history = {
        "configurations": [
            {
                "configuration": run["configuration"],
                "pos_weight": run["pos_weight"],
                "epochs_run": run["epochs_run"],
                "best_epoch": run["best_epoch"],
                "best_patient_balanced_accuracy": run["best_balanced_accuracy"],
                "per_epoch": run["history"],
            }
            for run in runs
        ],
        "selection": selection,
    }
    metrics = {
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "manifest_hash": manifest_hash,
        "unit": "patient",
        "split": "val",
        "primary_metric": "patient-level balanced accuracy",
        "threshold": THRESHOLD,
        "aggregation": PRIMARY_AGGREGATION,
        "confidence_intervals": {
            "proportions": "Wilson score, 95 %",
            "non_proportions": (
                f"patient-level percentile bootstrap, {BOOTSTRAP_SAMPLES} samples, "
                f"seed {BOOTSTRAP_SEED}, 95 %"
            ),
            "resampling_unit": "patient; slices are never bootstrapped",
        },
        "resnet18": report,
        "reference_baseline": reference,
        "escalation": escalation,
        "secondary_diagnostics": secondary,
        "cross_validation_train_only": cross_validation,
        "exposure": exposure,
        "selection": selection,
        "checkpoint_contract": contract,
        "test_split": test_split,
    }

    _write_json(experiment_dir / "experiment_config.json", config)
    _write_json(experiment_dir / "training_history.json", history)
    _write_json(experiment_dir / "metrics.json", metrics)
    _write_json(experiment_dir / "calibration.json", calibration)
    _write_json(experiment_dir / "failure_analysis.json", failures)
    _write_json(experiment_dir / "cross_validation.json", cross_validation)

    with (experiment_dir / "validation_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ["patient_id", "study_id", "slice_position", "true_binary_grade", "probability"]
        )
        for row, probability in zip(val_table, val_slice_probabilities):
            writer.writerow(
                [
                    row["patient_id"],
                    row["study_id"],
                    row["slice_position"],
                    row["label"],
                    f"{probability:.6f}",
                ]
            )

    by_patient = {r["patient_id"]: r for r in val_records}
    with (experiment_dir / "patient_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "patient_id",
                "study_id",
                "dataset_split",
                "true_binary_grade",
                "true_original_who_grade",
                "n_slices",
                "aggregation",
                "probability",
                "predicted_binary_grade",
                "exposure_status",
            ]
        )
        for position, patient in enumerate(val_scores["patient_ids"]):
            record = by_patient[patient]
            writer.writerow(
                [
                    patient,
                    record["study_id"],
                    "val",
                    int(val_scores["label"][position]),
                    record["original_who_grade"],
                    int(val_scores["n_slices"][position]),
                    PRIMARY_AGGREGATION,
                    f"{val_scores['probability'][position]:.6f}",
                    int(val_scores["prediction"][position]),
                    record["segmentation_exposure_status"],
                ]
            )

    docs = args.docs_dir
    _write_json(docs / "grade_resnet18_config.json", config)
    _write_json(docs / "grade_resnet18_training_history.json", history)
    _write_json(docs / "grade_resnet18_metrics.json", metrics)
    _write_json(docs / "grade_resnet18_calibration.json", calibration)
    _write_json(docs / "grade_resnet18_failure_analysis.json", failures)

    print(f"artefacts       : {experiment_dir}")
    print(f"docs mirrors    : {docs}")
    print("test split      : not loaded, not inspected, no metrics")
    return 0


if __name__ == "__main__":
    sys.exit(main())
