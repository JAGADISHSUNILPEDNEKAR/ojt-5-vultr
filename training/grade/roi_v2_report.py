"""Phase 24 analysis: turn the raw Stage A/C artefacts into the frozen record.

This module does the arithmetic the pre-registration asks for and nothing more.
It never trains a selection decision: :func:`training.grade.roi_v2.select_roi`
and :func:`training.grade.roi_v2.stage_b_epoch` decide, this reports what they
decided and attaches intervals to it.

The one thing here that touches a model is the **train-only calibration**
(§16). Phase 23 fitted temperature scaling on probabilities from a model that
had already memorised the data it was being calibrated on, which is why its
calibration numbers were meaningless. The replacement never lets a model see its
own calibration set: the 298 training patients are split, a model is fitted on
the larger part under the *same* frozen protocol, and the temperature is fitted
on the held-out part. The validation split plays no role, and calibration cannot
move any selection decision.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.grade import roi_v2  # noqa: E402
from training.grade.cnn_data import (  # noqa: E402
    MRI_CHANNEL_INDICES,
    MASK_CHANNEL_INDEX,
    build_slice_table,
    channel_statistics,
    load_patient_index,
    load_split,
)
from training.grade.metrics import (  # noqa: E402
    binary_report,
    ci_half_width,
    expected_calibration_error,
)
from training.grade.resnet18 import reference_baseline  # noqa: E402
from training.grade.roi_v2_cache import CONTEXT_FACTORS, factor_directory_name  # noqa: E402
from training.grade.resolve_data import verify_manifest_unchanged  # noqa: E402

DOCS = REPO_ROOT / "docs"

#: Phase 23's frozen headline, quoted for comparison and never recomputed.
PHASE23 = {
    "balanced_accuracy": 0.9180379746835443,
    "roc_auc": 0.9474683544303798,
    "selected_epoch": 5,
    "context_factor": 2.8,
    "checkpoint_selected_on": "patient-level validation balanced accuracy",
    "seeds": 1,
    "source": "docs/grade_resnet18_metrics.json",
}


def load_cells(out_dir: pathlib.Path) -> list[dict]:
    """Every Stage A cell written so far, sorted for a stable report."""
    paths = sorted((out_dir / "cv_results").glob("cf_*_seed*.json"))
    cells = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    if not cells:
        raise roi_v2.ExperimentError(f"no Stage A cells under {out_dir / 'cv_results'}")
    return cells


def stage_a_summary(cells: list[dict]) -> dict:
    """The ROI search table plus the decision the pre-registered rule makes.

    The decision is computed on :data:`roi_v2.SELECTION_SEED` alone. That is not
    a convenience: under Amendment 1 only two candidates received all three
    seeds, so a mean over every cell on disk would compare a three-seed estimate
    against five one-seed estimates and could reorder the table purely on how
    much compute each candidate received. What that unbalanced recomputation
    would have given is reported anyway, under
    ``unbalanced_recomputation_not_the_decision``, so the difference is on the
    record rather than hidden.
    """
    selection_cells = [
        c for c in cells if int(c["seed"]) == roi_v2.SELECTION_SEED
    ]
    decision = roi_v2.select_roi(selection_cells)
    decision["selection_seed"] = roi_v2.SELECTION_SEED
    decision["equal_footing"] = (
        f"every candidate contributed {roi_v2.CV_FOLDS} folds at seed "
        f"{roi_v2.SELECTION_SEED}; no candidate had more compute than another"
    )
    decision["frozen_by"] = (
        "Amendment 1, recorded before the seed-extension cells existed"
    )
    selected = decision["selected_context_factor"]

    # Reported, and explicitly not used to decide anything.
    all_cells_decision = roi_v2.select_roi(cells)
    decision["unbalanced_recomputation_not_the_decision"] = {
        "what_it_is": (
            "select_roi re-run over every cell on disk, where 1.25 and 2.8 carry "
            "three seeds and the other four carry one"
        ),
        "would_have_selected": all_cells_decision["selected_context_factor"],
        "why_it_does_not_govern": (
            "it is not an equal-footing comparison, and Amendment 1 froze the ROI "
            "choice on the seed every candidate ran before these cells existed. "
            "Re-selecting on it would be choosing the ROI after seeing which "
            "candidates happened to receive more compute"
        ),
        "per_factor": all_cells_decision["per_factor"],
    }
    coverage = {}
    for factor in CONTEXT_FACTORS:
        seeds = sorted(
            int(c["seed"]) for c in cells if float(c["context_factor"]) == factor
        )
        coverage[str(factor)] = {"seeds_completed": seeds, "n_seeds": len(seeds)}
    complete = all(v["n_seeds"] == len(roi_v2.SEEDS) for v in coverage.values())
    return {
        "stage": "A — train-only ROI selection",
        "data": "the 298 training patients only; validation and test never loaded",
        "folds": roi_v2.CV_FOLDS,
        "epoch_budget": roi_v2.EPOCH_BUDGET,
        "checkpoint_rule": (
            "highest patient-level ROC-AUC on the fold's own held-out portion; "
            "ties to the earlier epoch (pre-registration §8)"
        ),
        "coverage": coverage,
        "design_complete": complete,
        "seed_extension": {
            "clause": "Amendment 1 (§10 computational-cost fallback)",
            "factors_with_all_three_seeds": sorted(
                float(f)
                for f, v in coverage.items()
                if v["n_seeds"] == len(roi_v2.SEEDS)
            ),
            "factors_with_one_seed": sorted(
                float(f) for f, v in coverage.items() if v["n_seeds"] == 1
            ),
            "role": (
                "seed stability for the two Stage C conditions; explicitly barred "
                "from re-opening the ROI choice"
            ),
            "per_factor_all_seeds": {
                str(factor): {
                    "seeds": sorted(
                        int(c["seed"])
                        for c in cells
                        if float(c["context_factor"]) == factor
                    ),
                    "roc_auc_per_seed": [
                        c["roc_auc_mean"]
                        for c in sorted(
                            (c for c in cells if float(c["context_factor"]) == factor),
                            key=lambda c: c["seed"],
                        )
                    ],
                    "balanced_accuracy_per_seed": [
                        c["balanced_accuracy_mean"]
                        for c in sorted(
                            (c for c in cells if float(c["context_factor"]) == factor),
                            key=lambda c: c["seed"],
                        )
                    ],
                }
                for factor in sorted(
                    {float(c["context_factor"]) for c in cells}
                )
            },
        },
        "decision": decision,
        "selected_context_factor": selected,
        "stage_b_epoch": roi_v2.stage_b_epoch(selection_cells, selected),
        "stability": {
            str(factor): roi_v2.stability_report(cells, factor)
            for factor in CONTEXT_FACTORS
            if any(float(c["context_factor"]) == factor for c in cells)
        },
    }


# --------------------------------------------------------------------------
# Stage C reporting
# --------------------------------------------------------------------------


def condition_report(payload: dict, *, model_name: str) -> dict:
    """Full metric set with intervals for one Stage C condition."""
    ensemble = payload["ensemble"]
    labels = np.asarray(ensemble["label"], dtype=int)
    probability = np.asarray(ensemble["probability"], dtype=np.float64)
    prediction = np.asarray(ensemble["prediction"], dtype=int)
    report = binary_report(
        labels,
        prediction,
        probability,
        split="val",
        model=model_name,
        threshold=roi_v2.THRESHOLD,
    )
    per_seed = [
        {
            "seed": entry["seed"],
            "balanced_accuracy": entry["balanced_accuracy"],
            "roc_auc": entry["roc_auc"],
        }
        for entry in payload["per_seed"]
    ]
    ba = np.asarray([e["balanced_accuracy"] for e in per_seed], dtype=np.float64)
    auc = np.asarray([e["roc_auc"] for e in per_seed], dtype=np.float64)
    return {
        "context_factor": payload["context_factor"],
        "role": payload["role"],
        "final_epochs": payload["final_epochs"],
        "aggregation": roi_v2.PRIMARY_AGGREGATION,
        "threshold": roi_v2.THRESHOLD,
        "primary_model": "mean of the three seeds' patient probabilities",
        "report": report,
        "per_seed": per_seed,
        "seed_spread": {
            "balanced_accuracy_mean": float(ba.mean()),
            "balanced_accuracy_std": float(ba.std(ddof=0)),
            "balanced_accuracy_range": [float(ba.min()), float(ba.max())],
            "roc_auc_mean": float(auc.mean()),
            "roc_auc_std": float(auc.std(ddof=0)),
            "roc_auc_range": [float(auc.min()), float(auc.max())],
        },
        "evaluated_on": "validation (99 patients), once",
        "test_split_used": False,
    }


def escalation(reference: dict, report: dict) -> dict:
    """The existing rule, reused verbatim. No new threshold is invented."""
    incumbent = reference["balanced_accuracy"]
    bar = reference["ci_half_width_balanced_accuracy"]
    challenger = report["report"]["metrics"]["balanced_accuracy"]["point"]
    margin = challenger - incumbent
    satisfied = bar is not None and margin > bar
    return {
        "rule": (
            "the CNN replaces the simpler model only if its validation balanced "
            "accuracy exceeds the simpler model's by more than the 95 % CI "
            "half-width of the simpler model's estimate; ties go to the simpler "
            "model (docs/grade_training_plan.md §6, reused unchanged)"
        ),
        "rule_origin": "Phase 22/23; not re-derived for Phase 24",
        "reference_model": "logistic regression on the 13 compartment-free features",
        "reference_is_non_circular": True,
        "reference_balanced_accuracy": incumbent,
        "reference_roc_auc": reference["roc_auc"],
        "reference_ci_half_width": bar,
        "criterion": f"CNN balanced accuracy > {incumbent + bar}" if bar else None,
        "cnn_balanced_accuracy": challenger,
        "cnn_roc_auc": report["report"]["metrics"]["roc_auc"]["point"],
        "difference": float(margin),
        "criterion_satisfied": bool(satisfied),
        "conclusion": (
            "the CNN clears the pre-committed bar against the non-circular baseline"
            if satisfied
            else "the CNN does NOT clear the pre-committed bar; it is not declared "
            "superior to the compartment-free classical baseline"
        ),
        "roc_auc_alone_is_not_sufficient": (
            "balanced accuracy is the primary clinical-performance metric; a higher "
            "ROC-AUC does not establish superiority (pre-registration §13)"
        ),
        "evaluated_on": "validation",
        "test_split_used": False,
    }


def phase23_comparison(report: dict) -> dict:
    """Both metrics, side by side, with no cherry-picking."""
    ba = report["report"]["metrics"]["balanced_accuracy"]["point"]
    auc = report["report"]["metrics"]["roc_auc"]["point"]
    return {
        "phase23": dict(PHASE23),
        "phase24": {
            "balanced_accuracy": ba,
            "roc_auc": auc,
            "context_factor": report["context_factor"],
            "final_epochs": report["final_epochs"],
            "checkpoint_selected_on": "train-only cross-validated ROC-AUC",
            "seeds": len(roi_v2.SEEDS),
        },
        "balanced_accuracy_difference": float(ba - PHASE23["balanced_accuracy"]),
        "roc_auc_difference": float(auc - PHASE23["roc_auc"]),
        "both_metrics_reported": True,
        "caveat": (
            "Phase 23's checkpoint was chosen on the same 99 patients it is scored "
            "on, so its 0.9180 is optimistic for that split; Phase 24's checkpoint "
            "rule never saw them. The comparison favours Phase 23 and is reported "
            "that way rather than adjusted"
        ),
    }


def failure_analysis(payload: dict, cache_dir: pathlib.Path) -> dict:
    """Patterns behind the errors. Observational only — nothing is tuned on it."""
    ensemble = payload["ensemble"]
    patients = list(ensemble["patient_ids"])
    labels = np.asarray(ensemble["label"], dtype=int)
    probability = np.asarray(ensemble["probability"], dtype=np.float64)
    prediction = np.asarray(ensemble["prediction"], dtype=int)
    by_patient = {r["patient_id"]: r for r in payload["val_records"]}

    records = load_patient_index(
        DOCS / "grade_manifest.csv", cache_dir, splits=("val",)
    )
    loaded = load_split(records)
    stacks = loaded["stacks"]

    rows = []
    for index, patient in enumerate(patients):
        stack = np.asarray(stacks[patient], dtype=np.float32)
        mask = stack[:, MASK_CHANNEL_INDEX] > 0.5
        inside = {}
        for position, channel in enumerate(MRI_CHANNEL_INDICES):
            values = stack[:, channel][mask]
            inside[["t1c", "flair", "t2"][position]] = (
                float(values.mean()) if values.size else None
            )
        meta = by_patient.get(patient, {})
        truth, predicted = int(labels[index]), int(prediction[index])
        rows.append(
            {
                "patient_id": patient,
                "label": truth,
                "prediction": predicted,
                "probability": float(probability[index]),
                "confidence": float(abs(probability[index] - 0.5) * 2),
                "outcome": (
                    "true_positive" if truth == 1 and predicted == 1
                    else "true_negative" if truth == 0 and predicted == 0
                    else "false_negative" if truth == 1 else "false_positive"
                ),
                "original_who_grade": meta.get("original_who_grade"),
                "tumour_voxels": meta.get("tumour_voxels"),
                "n_cached_slices": int(stack.shape[0]),
                "roi_tumour_fraction": float(mask.mean()),
                "mean_intensity_inside_mask": inside,
                "segmentation_exposure_status": meta.get(
                    "segmentation_exposure_status"
                ),
            }
        )

    def _group(name: str) -> dict:
        members = [r for r in rows if r["outcome"] == name]
        if not members:
            return {"n": 0}
        return {
            "n": len(members),
            "patient_ids": [r["patient_id"] for r in members],
            "median_tumour_voxels": float(
                np.median([r["tumour_voxels"] for r in members if r["tumour_voxels"]])
            )
            if any(r["tumour_voxels"] for r in members)
            else None,
            "median_roi_tumour_fraction": float(
                np.median([r["roi_tumour_fraction"] for r in members])
            ),
            "median_n_slices": float(np.median([r["n_cached_slices"] for r in members])),
            "median_probability": float(np.median([r["probability"] for r in members])),
            "median_confidence": float(np.median([r["confidence"] for r in members])),
            "original_who_grades": sorted(
                {r["original_who_grade"] for r in members if r["original_who_grade"]}
            ),
            "exposure": {
                status: sum(
                    1 for r in members if r["segmentation_exposure_status"] == status
                )
                for status in sorted(
                    {r["segmentation_exposure_status"] for r in members}
                )
            },
        }

    return {
        "performed_after": "the Stage C evaluation was frozen",
        "used_for_tuning": False,
        "groups": {
            name: _group(name)
            for name in (
                "true_positive", "true_negative", "false_positive", "false_negative"
            )
        },
        "per_patient": rows,
        "dropped_slices": loaded["dropped_slices"],
        "note": (
            "descriptive only. Any hypothesis suggested here is recorded as a "
            "Phase 25 proposal and is not acted on in this phase "
            "(pre-registration §17)"
        ),
    }


# --------------------------------------------------------------------------
# Train-only calibration (§16)
# --------------------------------------------------------------------------


def train_only_calibration(
    *,
    context_factor: float,
    cache_root: pathlib.Path,
    manifest: pathlib.Path,
    final_epochs: int,
    device,
    val_payload: dict,
    inner_fraction: float = 0.25,
    seed: int = 20240517,
) -> dict:
    """Fit a temperature on held-out TRAINING patients, then apply it to val.

    The model that produces the calibration probabilities is fitted on the inner
    training portion only, so it has never seen the patients its temperature is
    estimated from. That is the whole difference from Phase 23, whose temperature
    was fitted on a model's own training data and therefore measured nothing.

    Neither the validation split nor the test split is used to fit anything here.
    """
    import torch
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import train_test_split

    factor_dir = cache_root / factor_directory_name(context_factor)
    train_records = load_patient_index(manifest, factor_dir, splits=("train",))
    labels = [r["binary_grade"] for r in train_records]
    inner_fit, inner_calibration = train_test_split(
        train_records,
        test_size=inner_fraction,
        stratify=labels,
        random_state=seed,
        shuffle=True,
    )
    loaded = load_split(train_records)
    stacks = loaded["stacks"]
    statistics = channel_statistics(stacks, inner_fit)
    fit_table = build_slice_table(inner_fit, stacks)
    calibration_table = build_slice_table(inner_calibration, stacks)

    run = roi_v2.train_run(
        train_table=fit_table,
        train_stacks=stacks,
        eval_table=None,
        eval_stacks=None,
        statistics=statistics,
        device=device,
        seed=seed,
        epochs=final_epochs,
        schedule_epochs=roi_v2.EPOCH_BUDGET,
        progress=True,
        tag=f"calib cf={context_factor} ",
    )
    probabilities = roi_v2.predict_slices(
        run["model"], calibration_table, stacks, statistics,
        device=device, batch_size=roi_v2.TRAINING["batch_size"],
    )
    scores = roi_v2.patient_scores(calibration_table, probabilities)
    y = np.asarray(scores["label"], dtype=np.float64)
    p = np.clip(np.asarray(scores["probability"], dtype=np.float64), 1e-6, 1 - 1e-6)
    logit = torch.tensor(np.log(p / (1 - p)), dtype=torch.float64)
    target = torch.tensor(y, dtype=torch.float64)

    log_temperature = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=200)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def closure():
        optimizer.zero_grad()
        loss = loss_fn(logit / torch.exp(log_temperature), target)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(torch.exp(log_temperature).detach().item())

    def apply(values: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(values, dtype=np.float64), 1e-6, 1 - 1e-6)
        z = np.log(clipped / (1 - clipped)) / temperature
        return 1.0 / (1.0 + np.exp(-z))

    ensemble = val_payload["ensemble"]
    val_labels = np.asarray(ensemble["label"], dtype=int)
    raw = np.asarray(ensemble["probability"], dtype=np.float64)
    calibrated = apply(raw)

    def _brier(y_true, y_prob):
        return float(np.mean((np.asarray(y_prob) - np.asarray(y_true)) ** 2))

    return {
        "procedure": (
            "temperature scaling fitted on a held-out inner subset of the 298 "
            "training patients, from a model fitted only on the remaining inner "
            "training portion"
        ),
        "differs_from_phase23": (
            "Phase 23 fitted the temperature on probabilities from a model that had "
            "already memorised the same patients, so its temperature measured "
            "nothing. Here the calibration patients are unseen by the model that "
            "produces their probabilities"
        ),
        "validation_used_to_fit": False,
        "test_used_to_fit": False,
        "may_change_model_selection": False,
        "inner_split": {
            "fit_patients": len(inner_fit),
            "calibration_patients": len(inner_calibration),
            "fraction": inner_fraction,
            "seed": seed,
            "stratified_on": "binary_grade",
        },
        "temperature": temperature,
        "calibration_subset": {
            "brier": _brier(y, p),
            "ece": expected_calibration_error(y, p),
            "brier_after": _brier(y, apply(p)),
            "ece_after": expected_calibration_error(y, apply(p)),
        },
        "validation_applied": {
            "brier_before": _brier(val_labels, raw),
            "brier_after": _brier(val_labels, calibrated),
            "ece_before": expected_calibration_error(val_labels, raw),
            "ece_after": expected_calibration_error(val_labels, calibrated),
            # Reported so a reader can confirm the claim below: temperature
            # scaling is monotone, so at a fixed 0.5 threshold it cannot move a
            # single prediction, and therefore cannot move any decision.
            "balanced_accuracy_before": float(
                balanced_accuracy_score(val_labels, (raw >= 0.5).astype(int))
            ),
            "balanced_accuracy_after": float(
                balanced_accuracy_score(val_labels, (calibrated >= 0.5).astype(int))
            ),
        },
        "status": "secondary; reported, and selects nothing",
    }


def _write(path: pathlib.Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(roi_v2._jsonable(payload), indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    parser.add_argument("--cache-root", required=True, type=pathlib.Path)
    parser.add_argument(
        "--manifest", type=pathlib.Path, default=DOCS / "grade_manifest.csv"
    )
    parser.add_argument(
        "--lock", type=pathlib.Path, default=DOCS / "grade_manifest.lock.json"
    )
    parser.add_argument("--baseline-dir", type=pathlib.Path, default=None)
    parser.add_argument("--stage-c", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    manifest_hash = verify_manifest_unchanged(args.manifest, args.lock)
    cells = load_cells(args.out_dir)
    summary = stage_a_summary(cells)
    summary["manifest_hash"] = manifest_hash
    summary["generated_utc"] = dt.datetime.now(dt.UTC).isoformat()
    _write(DOCS / "grade_resnet18_roi_v2_cv_results.json", summary)
    print(f"Stage A: {len(cells)} cells, complete={summary['design_complete']}")
    print(f"  selected context factor : {summary['selected_context_factor']}")
    print(f"  Stage B epochs          : {summary['stage_b_epoch']['final_epochs']}")
    for row in summary["decision"]["per_factor"]:
        print(
            f"  cf={row['context_factor']:<5} "
            f"CV AUC {row['cv_roc_auc_mean']:.4f}+-{row['cv_roc_auc_std']:.4f}  "
            f"CV BA {row['cv_balanced_accuracy_mean']:.4f}+-"
            f"{row['cv_balanced_accuracy_std']:.4f}  "
            f"seed-sd {row['seed_variation_roc_auc_std']:.4f}  "
            f"n={row['n_runs']}"
        )

    if not args.stage_c:
        return 0

    baseline_dir = args.baseline_dir
    reference = reference_baseline(baseline_dir)
    conditions = {}
    for path in sorted((args.out_dir / "predictions").glob("stage_c_cf_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        factor = payload["context_factor"]
        report = condition_report(
            payload, model_name=f"resnet18_roi_v2_cf{factor}"
        )
        report["escalation"] = escalation(reference, report)
        report["phase23_comparison"] = phase23_comparison(report)
        report["exposure"] = roi_v2.exposure_breakdown(
            payload["val_records"],
            payload["ensemble"]["patient_ids"],
            payload["ensemble"]["label"],
            payload["ensemble"]["prediction"],
        )
        conditions[str(factor)] = report
        print(
            f"Stage C cf={factor}: BA "
            f"{report['report']['metrics']['balanced_accuracy']['point']:.4f} "
            f"AUC {report['report']['metrics']['roc_auc']['point']:.4f}"
        )

    metrics = {
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "phase": roi_v2.PHASE,
        "manifest_hash": manifest_hash,
        "unit": "patient",
        "split": "val (99 patients)",
        "primary_metric": "balanced_accuracy",
        "threshold": roi_v2.THRESHOLD,
        "aggregation": roi_v2.PRIMARY_AGGREGATION,
        "confidence_intervals": {
            "bootstrap_samples": 2000,
            "bootstrap_seed": 20240517,
            "resampling_unit": "patient",
            "proportions": "Wilson score, 95 %",
        },
        "selected_context_factor": summary["selected_context_factor"],
        "conditions": conditions,
        "reference_baseline": {
            "configuration": reference["configuration"],
            "n_features": reference["n_features"],
            "balanced_accuracy": reference["balanced_accuracy"],
            "roc_auc": reference["roc_auc"],
            "ci_half_width_balanced_accuracy": reference[
                "ci_half_width_balanced_accuracy"
            ],
            "why_not_the_0987_result": reference["why_not_the_0987_result"],
        },
        "test_split": {
            "opened": False,
            "metrics_calculated": False,
            "used_for_any_selection": False,
        },
    }
    _write(DOCS / "grade_resnet18_roi_v2_metrics.json", metrics)

    selected = summary["selected_context_factor"]
    selected_payload_path = (
        args.out_dir / "predictions" / f"stage_c_{factor_directory_name(selected)}.json"
    )
    if selected_payload_path.is_file():
        payload = json.loads(selected_payload_path.read_text(encoding="utf-8"))
        _write(
            DOCS / "grade_resnet18_roi_v2_failure_analysis.json",
            failure_analysis(
                payload, args.cache_root / factor_directory_name(selected)
            ),
        )
        if args.calibrate:
            calibration = train_only_calibration(
                context_factor=selected,
                cache_root=args.cache_root,
                manifest=args.manifest,
                final_epochs=summary["stage_b_epoch"]["final_epochs"],
                device=roi_v2._device(args.device),
                val_payload=payload,
            )
            _write(DOCS / "grade_resnet18_roi_v2_calibration.json", calibration)
            print(f"calibration temperature {calibration['temperature']:.4f}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
