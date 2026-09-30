"""Phase 24 — WHO-grade ROI optimisation and robust CNN experiment.

This module implements ``docs/grade_resnet18_roi_v2_preregistration.md``, which
was committed before the first training step here ran. It decides nothing; every
constant below is a quotation from that document, and where the pre-registration
fixes a rule the rule is applied as written even when the outcome is unfavourable.

What is new relative to Phase 23
--------------------------------
Three things, and deliberately nothing else:

1. **The ROI is a variable.** Six pre-registered context factors are compared on
   the 298 training patients alone. Phase 23's 2.8 is one of the six and is the
   reference condition, not the default.
2. **Checkpoints are selected on ROC-AUC**, computed on a fold's own held-out
   portion, never on the 99-patient validation split. Phase 23 selected on
   balanced accuracy at a fixed 0.5 threshold and then showed that metric to be
   the unstable one; :data:`SELECTION_METRIC` is the correction.
3. **Three seeds**, so run-to-run spread is measured rather than assumed. Phase 23
   had one run per configuration and therefore no way to say whether a difference
   was a result or noise.

The architecture, optimiser, learning rate, augmentation, aggregation rule and
escalation formula are inherited unchanged. This phase tests an ROI hypothesis;
it does not shop for a better model.

Where the validation split is, and is not
-----------------------------------------
Stages A and B never read it. ``load_patient_index`` is called with
``splits=("train",)`` for everything up to and including the final fit, so the
99 validation patients are not merely unused — they are not loaded. Stage C loads
them once, scores the two conditions the pre-registration names, and stops. The
test split is unreachable from this file: every path to the manifest goes through
``features.load_rows``, which raises on a test request.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import platform
import subprocess
import sys
import time

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.grade.cnn_data import (  # noqa: E402
    AGGREGATIONS,
    MASK_CHANNEL_INDEX,
    MRI_CHANNEL_INDICES,
    N_MODEL_CHANNELS,
    PRIMARY_AGGREGATION,
    aggregate_to_patients,
    apply_augmentation_batch,
    apply_channel_statistics,
    assert_no_compartment_channels,
    build_slice_table,
    channel_statistics,
    load_patient_index,
    load_split,
    positive_weight,
    sample_augmentation,
)
from training.grade.cnn_model import build_resnet18  # noqa: E402
from training.grade.features import (  # noqa: E402
    FORBIDDEN_SPLIT,
    TestSplitAccessError,
)
from training.grade.roi_v2_cache import CONTEXT_FACTORS, factor_directory_name  # noqa: E402
from training.grade.resolve_data import verify_manifest_unchanged  # noqa: E402

# --------------------------------------------------------------------------
# The pre-registration, as constants
# --------------------------------------------------------------------------

PHASE = "24"

#: Pre-registration §9. Exactly three, fixed before any result was seen.
SEEDS = (20240517, 20240518, 20240519)

#: Amendment 1. Under the §10 cost clause only two of the six ROI candidates
#: received all three seeds, so a mean taken over "every cell on disk" would
#: compare a three-seed estimate against five one-seed estimates and move the
#: ranking by nothing but how much compute each candidate happened to get. The
#: ROI decision is therefore made on the one seed every candidate ran, which is
#: the only equal-footing comparison available, and the amendment froze it there
#: before the extension cells existed.
SELECTION_SEED = 20240517

#: Pre-registration §10, Stage A.
CV_FOLDS = 5

#: The frozen split sizes. Stage C refuses to run against anything else, so a
#: mis-pointed cache or a regenerated manifest fails loudly instead of quietly
#: evaluating a different cohort. Tests patch these to exercise the code path on
#: a synthetic cache; nothing in the experiment changes them.
EXPECTED_TRAIN_PATIENTS = 298
EXPECTED_VAL_PATIENTS = 99

#: Pre-registration §7. A declared compute budget, not a tuned quantity; the
#: distribution of selected epochs is reported so a reader can see whether it
#: was binding.
EPOCH_BUDGET = 15

#: Pre-registration §8. Balanced accuracy is recorded every epoch and selects
#: nothing; this is the correction to Phase 23's defect.
SELECTION_METRIC = "roc_auc"

#: Pre-registration §11. Fixed, never tuned.
THRESHOLD = 0.5

#: Pre-registration §10. Two factors within this margin are a tie, and the tie
#: goes to the LARGER factor — the incumbent direction — so a tie cannot
#: manufacture support for this phase's own hypothesis.
ROI_TIE_TOLERANCE = 0.005

#: Pre-registration §7. Inherited from the Phase 23 selected configuration and
#: not re-searched.
CONFIGURATION = {
    "name": "frozen_trunk",
    "trainable_scope": "conv1_bn1_layer4_fc",
    "learning_rate": 3e-4,
}

TRAINING = {
    "optimizer": "AdamW",
    "betas": (0.9, 0.999),
    "weight_decay": 1e-4,
    "batch_size": 32,
    "grad_clip_norm": 1.0,
    "loss": "BCEWithLogitsLoss(pos_weight = n_neg_train_slices / n_pos_train_slices)",
    "scheduler": "CosineAnnealingLR(T_max=EPOCH_BUDGET, eta_min=0)",
    "epoch_budget": EPOCH_BUDGET,
    "early_stopping": (
        "none; the full budget is always run and the checkpoint is chosen by "
        f"{SELECTION_METRIC} over all epochs (pre-registration §8)"
    ),
}


class ExperimentError(RuntimeError):
    """The experiment cannot be run as pre-registered."""


# --------------------------------------------------------------------------
# Batching — seed is an argument here, not a module global
# --------------------------------------------------------------------------


def make_batch(
    slice_table: list[dict],
    stacks: dict,
    indices,
    statistics: dict,
    *,
    augment: bool,
    epoch: int,
    seed: int,
) -> np.ndarray:
    """Assemble one ``(N, 4, H, W)`` float32 batch.

    Phase 23's equivalent read a module-level ``SEED``. Phase 24 varies the seed
    by design, so it is a parameter: a global would have silently given all three
    "seeds" the same augmentation stream and turned the stability measurement
    into a measurement of weight initialisation alone.

    Order is augment-then-standardise, as in Phase 23: the gain and offset are
    fractions of the cache's [0, 1] range, and applying them after
    standardisation would make them mean something else.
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
        parameters = [
            sample_augmentation(np.random.default_rng([seed, epoch, int(index)]))
            for index in indices
        ]
        batch = apply_augmentation_batch(batch, parameters)
    return apply_channel_statistics(batch, statistics)


def predict_slices(model, slice_table, stacks, statistics, *, device, batch_size):
    """Slice probabilities for a table, deterministically and in order."""
    import torch

    model.eval()
    out: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(slice_table), batch_size):
            indices = list(range(start, min(start + batch_size, len(slice_table))))
            batch = make_batch(
                slice_table, stacks, indices, statistics,
                augment=False, epoch=0, seed=0,
            )
            logits = model(torch.from_numpy(batch).to(device)).reshape(-1)
            out.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def patient_scores(slice_table, probabilities, *, method: str = PRIMARY_AGGREGATION):
    """Patient-level aggregation plus the two metrics the phase tracks."""
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    aggregated = aggregate_to_patients(slice_table, probabilities, method=method)
    prediction = (aggregated["probability"] >= THRESHOLD).astype(int)
    aggregated["prediction"] = prediction
    aggregated["balanced_accuracy"] = float(
        balanced_accuracy_score(aggregated["label"], prediction)
    )
    try:
        aggregated["roc_auc"] = float(
            roc_auc_score(aggregated["label"], aggregated["probability"])
        )
    except ValueError:  # pragma: no cover - both classes present in every fold
        aggregated["roc_auc"] = None
    return aggregated


# --------------------------------------------------------------------------
# One training run
# --------------------------------------------------------------------------


def train_run(
    *,
    train_table: list[dict],
    train_stacks: dict,
    eval_table: list[dict] | None,
    eval_stacks: dict | None,
    statistics: dict,
    device,
    seed: int,
    epochs: int,
    schedule_epochs: int | None = None,
    pretrained: bool = True,
    keep_state: bool = False,
    progress: bool = True,
    tag: str = "",
) -> dict:
    """Train one model for the full budget and report every epoch.

    There is no early stopping. The whole budget is always run and the
    checkpoint is chosen afterwards by :data:`SELECTION_METRIC` over the
    recorded history, which is what makes the selection rule auditable: the
    history contains every epoch the rule could have chosen, not just the ones
    that happened to arrive before a patience counter expired.

    ``eval_table=None`` is Stage B, where the model is fitted on all 298 training
    patients and there is nothing held out to score. The epoch count is then
    fixed in advance from Stage A and no per-epoch selection happens.

    ``schedule_epochs`` is the cosine schedule's ``T_max``, which defaults to
    ``epochs`` but must be set explicitly in Stage B. The reason is subtle and
    would otherwise invalidate the comparison: a Stage A checkpoint chosen at
    epoch 4 was produced under ``T_max = 15``, where the learning rate has barely
    decayed. Refitting for 4 epochs under ``T_max = 4`` would anneal the learning
    rate to zero over those same 4 epochs — a different optimisation trajectory
    wearing the same epoch number. Stage B therefore keeps ``T_max`` at the Stage
    A budget and simply stops early, so its first N epochs are the schedule
    Stage A actually selected on.
    """
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))

    model = build_resnet18(
        in_channels=N_MODEL_CHANNELS,
        pretrained=pretrained,
        trainable_scope=CONFIGURATION["trainable_scope"],
    ).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=CONFIGURATION["learning_rate"],
        betas=tuple(TRAINING["betas"]),
        weight_decay=TRAINING["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=(schedule_epochs if schedule_epochs is not None else epochs),
        eta_min=0.0,
    )
    weight = positive_weight(train_table)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([weight], dtype=torch.float32, device=device)
    )
    labels = np.asarray([row["label"] for row in train_table], dtype=np.float32)
    batch_size = TRAINING["batch_size"]

    history: list[dict] = []
    states: dict[int, dict] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.default_rng([seed, epoch]).permutation(len(train_table))
        started = time.time()
        total_loss, seen = 0.0, 0
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch = make_batch(
                train_table, train_stacks, indices, statistics,
                augment=True, epoch=epoch, seed=seed,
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

        entry = {
            "epoch": epoch,
            "train_loss": total_loss / max(seen, 1),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "seconds": round(time.time() - started, 1),
        }
        if eval_table is not None:
            probabilities = predict_slices(
                model, eval_table, eval_stacks, statistics,
                device=device, batch_size=batch_size,
            )
            scores = patient_scores(eval_table, probabilities)
            entry["eval_patient_balanced_accuracy"] = scores["balanced_accuracy"]
            entry["eval_patient_roc_auc"] = scores["roc_auc"]
            entry["eval_patient_mean_probability"] = float(scores["probability"].mean())
        if keep_state:
            states[epoch] = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        history.append(entry)
        if progress:
            extra = (
                f" AUC {entry['eval_patient_roc_auc']:.4f}"
                f" BA {entry['eval_patient_balanced_accuracy']:.4f}"
                if eval_table is not None
                else ""
            )
            print(
                f"  {tag}epoch {epoch:2d}/{epochs} loss {entry['train_loss']:.4f}"
                f"{extra} ({entry['seconds']}s)",
                flush=True,
            )

    return {
        "history": history,
        "pos_weight": weight,
        "epochs_run": len(history),
        "states": states,
        "model": model,
    }


def select_epoch(history: list[dict]) -> dict:
    """Pre-registration §8: highest patient-level ROC-AUC, ties to the earlier epoch.

    Strict ``>`` is what makes "ties go to the earlier epoch" true rather than
    merely intended.
    """
    best = None
    for entry in history:
        value = entry.get(f"eval_patient_{SELECTION_METRIC}")
        if value is None:
            continue
        if best is None or value > best[f"eval_patient_{SELECTION_METRIC}"] + 1e-12:
            best = entry
    if best is None:
        raise ExperimentError("no epoch carries the selection metric")
    return best


# --------------------------------------------------------------------------
# Stage A — train-only ROI selection
# --------------------------------------------------------------------------


def cv_folds(records: list[dict], seed: int) -> list:
    """Patient-level stratified 5-fold split of the 298 training patients.

    Stratified on the binary target so grade proportions are preserved in every
    fold, and keyed on the seed so that each seed sees a different partition:
    the reported spread is then genuine run-to-run variability rather than the
    variability of one fixed partition under three initialisations.
    """
    from sklearn.model_selection import StratifiedKFold

    offending = sorted({r["dataset_split"] for r in records} - {"train"})
    if offending:
        raise ExperimentError(
            f"cross-validation must run on train alone; got {offending} "
            "(pre-registration §10)"
        )
    labels = np.asarray([r["binary_grade"] for r in records], dtype=np.int64)
    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros((len(records), 1)), labels))


def stage_a_one_cell(
    records: list[dict],
    stacks: dict,
    *,
    context_factor: float,
    seed: int,
    device,
    epochs: int = EPOCH_BUDGET,
    progress: bool = True,
) -> dict:
    """One (context factor, seed) cell: all five folds, checkpoint by ROC-AUC."""
    folds = cv_folds(records, seed)
    per_fold: list[dict] = []
    for number, (fit_index, score_index) in enumerate(folds, start=1):
        fit_records = [records[i] for i in fit_index]
        score_records = [records[i] for i in score_index]
        # Fitted inside the fold, on the fitting portion only: a statistic taken
        # over the whole training split would let each fold peek at the patients
        # it is about to be scored on.
        statistics = channel_statistics(stacks, fit_records)
        fit_table = build_slice_table(fit_records, stacks)
        score_table = build_slice_table(score_records, stacks)
        if progress:
            print(
                f" cf={context_factor} seed={seed} fold {number}/{CV_FOLDS}: "
                f"{len(fit_records)} fit / {len(score_records)} score patients",
                flush=True,
            )
        run = train_run(
            train_table=fit_table,
            train_stacks=stacks,
            eval_table=score_table,
            eval_stacks=stacks,
            statistics=statistics,
            device=device,
            seed=seed,
            epochs=epochs,
            progress=progress,
            tag=f"cf={context_factor} s={seed} f{number} ",
        )
        chosen = select_epoch(run["history"])
        per_fold.append(
            {
                "fold": number,
                "fit_patients": len(fit_records),
                "score_patients": len(score_records),
                "score_positives": int(sum(r["binary_grade"] for r in score_records)),
                "selected_epoch": chosen["epoch"],
                "selected_roc_auc": chosen["eval_patient_roc_auc"],
                "selected_balanced_accuracy": chosen["eval_patient_balanced_accuracy"],
                "final_epoch_roc_auc": run["history"][-1]["eval_patient_roc_auc"],
                "final_epoch_balanced_accuracy": run["history"][-1][
                    "eval_patient_balanced_accuracy"
                ],
                "epoch_budget": epochs,
                "budget_was_binding": chosen["epoch"] == epochs,
                "history": run["history"],
            }
        )
        del run

    auc = np.asarray([f["selected_roc_auc"] for f in per_fold], dtype=np.float64)
    ba = np.asarray([f["selected_balanced_accuracy"] for f in per_fold], dtype=np.float64)
    return {
        "context_factor": float(context_factor),
        "seed": int(seed),
        "folds": CV_FOLDS,
        "epoch_budget": epochs,
        "selection_metric": SELECTION_METRIC,
        "threshold": THRESHOLD,
        "aggregation": PRIMARY_AGGREGATION,
        "per_fold": per_fold,
        "roc_auc_mean": float(auc.mean()),
        "roc_auc_std": float(auc.std(ddof=0)),
        "balanced_accuracy_mean": float(ba.mean()),
        "balanced_accuracy_std": float(ba.std(ddof=0)),
        "selected_epochs": [f["selected_epoch"] for f in per_fold],
        "data": "the 298 training patients only; validation and test not loaded",
    }


def select_roi(cells: list[dict]) -> dict:
    """Pre-registration §10: highest mean CV ROC-AUC; ties go to the LARGER factor.

    The tie-break direction is the point. 2.8 is the incumbent, so breaking ties
    toward the larger factor means a statistical dead heat is resolved *against*
    H1. A rule that broke ties toward the tighter ROI would let noise alone
    produce the phase's preferred conclusion.
    """
    by_factor: dict[float, list[dict]] = {}
    for cell in cells:
        by_factor.setdefault(float(cell["context_factor"]), []).append(cell)

    summary = []
    for factor in sorted(by_factor):
        group = by_factor[factor]
        per_seed_auc = np.asarray([c["roc_auc_mean"] for c in group], dtype=np.float64)
        per_seed_ba = np.asarray(
            [c["balanced_accuracy_mean"] for c in group], dtype=np.float64
        )
        all_fold_auc = np.asarray(
            [f["selected_roc_auc"] for c in group for f in c["per_fold"]],
            dtype=np.float64,
        )
        all_fold_ba = np.asarray(
            [f["selected_balanced_accuracy"] for c in group for f in c["per_fold"]],
            dtype=np.float64,
        )
        summary.append(
            {
                "context_factor": factor,
                "seeds": sorted(int(c["seed"]) for c in group),
                "n_runs": int(all_fold_auc.size),
                "cv_roc_auc_mean": float(all_fold_auc.mean()),
                "cv_roc_auc_std": float(all_fold_auc.std(ddof=0)),
                "cv_balanced_accuracy_mean": float(all_fold_ba.mean()),
                "cv_balanced_accuracy_std": float(all_fold_ba.std(ddof=0)),
                "per_seed_roc_auc_mean": [float(v) for v in per_seed_auc],
                "per_seed_balanced_accuracy_mean": [float(v) for v in per_seed_ba],
                "seed_variation_roc_auc_std": float(per_seed_auc.std(ddof=0)),
                "seed_variation_balanced_accuracy_std": float(per_seed_ba.std(ddof=0)),
                "seed_range_roc_auc": [
                    float(per_seed_auc.min()),
                    float(per_seed_auc.max()),
                ],
                "selected_epochs": sorted(
                    e for c in group for e in c["selected_epochs"]
                ),
                "budget_binding_runs": int(
                    sum(f["budget_was_binding"] for c in group for f in c["per_fold"])
                ),
            }
        )

    best = max(summary, key=lambda s: s["cv_roc_auc_mean"])
    tied = [
        s
        for s in summary
        if best["cv_roc_auc_mean"] - s["cv_roc_auc_mean"] <= ROI_TIE_TOLERANCE
    ]
    selected = max(tied, key=lambda s: s["context_factor"])
    return {
        "rule": (
            "highest mean patient-level ROC-AUC over the 15 fold x seed runs of "
            f"each context factor; factors within {ROI_TIE_TOLERANCE} are a tie "
            "and the tie goes to the LARGER (incumbent) factor "
            "(pre-registration §10)"
        ),
        "decided_using": "the 298 training patients only; validation not used",
        "per_factor": summary,
        "leader_by_raw_score": best["context_factor"],
        "tie_tolerance": ROI_TIE_TOLERANCE,
        "tied_with_leader": [s["context_factor"] for s in tied],
        "selected_context_factor": selected["context_factor"],
        "selected_by_tie_break": selected["context_factor"] != best["context_factor"],
        "phase23_reference_factor": 2.8,
    }


def stage_b_epoch(cells: list[dict], context_factor: float) -> dict:
    """Pre-registration §10 Stage B: median selected epoch, .5 rounds DOWN."""
    epochs = sorted(
        e
        for c in cells
        if float(c["context_factor"]) == float(context_factor)
        for e in c["selected_epochs"]
    )
    if not epochs:
        raise ExperimentError(f"no Stage A epochs recorded for cf={context_factor}")
    median = float(np.median(epochs))
    # .5 rounds down so the earlier epoch wins, matching the §8 tie rule.
    chosen = int(np.floor(median))
    chosen = max(1, chosen)
    return {
        "rule": (
            "median of the Stage A ROC-AUC-selected epochs for the selected ROI, "
            "rounded down on a .5 tie so the earlier epoch wins "
            "(pre-registration §10)"
        ),
        "context_factor": float(context_factor),
        "stage_a_selected_epochs": epochs,
        "median": median,
        "final_epochs": chosen,
        "decided_using": "Stage A train-only cross-validation; validation not used",
    }


# --------------------------------------------------------------------------
# Stage C — the one-time external development validation
# --------------------------------------------------------------------------


def stage_c_condition(
    *,
    context_factor: float,
    role: str,
    cache_root: pathlib.Path,
    manifest: pathlib.Path,
    final_epochs: int,
    device,
    checkpoint_dir: pathlib.Path | None = None,
    progress: bool = True,
) -> dict:
    """Fit on all 298 training patients (3 seeds), then score the 99 once.

    Both halves live in one function on purpose. The fit and the single scoring
    pass are the same event: there is no point between them at which a result
    could be inspected and a choice revisited, because the epoch count arrived
    from Stage A and the aggregation and threshold arrived from the
    pre-registration.
    """
    factor_dir = cache_root / factor_directory_name(context_factor)
    train_records = load_patient_index(manifest, factor_dir, splits=("train",))
    val_records = load_patient_index(manifest, factor_dir, splits=("val",))
    if (
        len(train_records) != EXPECTED_TRAIN_PATIENTS
        or len(val_records) != EXPECTED_VAL_PATIENTS
    ):
        raise ExperimentError(
            f"split integrity: {len(train_records)} train / {len(val_records)} val "
            f"patients; expected {EXPECTED_TRAIN_PATIENTS} / {EXPECTED_VAL_PATIENTS}"
        )
    overlap = {r["patient_id"] for r in train_records} & {
        r["patient_id"] for r in val_records
    }
    if overlap:
        raise ExperimentError(f"{len(overlap)} patients appear in both splits")

    train_loaded = load_split(train_records)
    val_loaded = load_split(val_records)
    train_stacks, val_stacks = train_loaded["stacks"], val_loaded["stacks"]
    for stack in list(train_stacks.values())[:5] + list(val_stacks.values())[:5]:
        assert_no_compartment_channels(np.asarray(stack, dtype=np.float32))

    statistics = channel_statistics(train_stacks, train_records)
    train_table = build_slice_table(train_records, train_stacks)
    val_table = build_slice_table(val_records, val_stacks)

    per_seed = []
    probability_stack = []
    for seed in SEEDS:
        if progress:
            print(
                f" Stage C cf={context_factor} seed={seed}: "
                f"fitting {len(train_records)} patients for {final_epochs} epochs",
                flush=True,
            )
        run = train_run(
            train_table=train_table,
            train_stacks=train_stacks,
            eval_table=None,
            eval_stacks=None,
            statistics=statistics,
            device=device,
            seed=seed,
            epochs=final_epochs,
            schedule_epochs=EPOCH_BUDGET,
            progress=progress,
            tag=f"cf={context_factor} s={seed} ",
        )
        probabilities = predict_slices(
            run["model"], val_table, val_stacks, statistics,
            device=device, batch_size=TRAINING["batch_size"],
        )
        scores = patient_scores(val_table, probabilities)
        probability_stack.append(scores["probability"])
        per_seed.append(
            {
                "seed": int(seed),
                "final_epochs": final_epochs,
                "balanced_accuracy": scores["balanced_accuracy"],
                "roc_auc": scores["roc_auc"],
                "history": run["history"],
            }
        )
        if checkpoint_dir is not None:
            from training.grade.cnn_model import save_checkpoint

            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            save_checkpoint(
                run["model"],
                checkpoint_dir
                / f"{factor_directory_name(context_factor)}_seed{seed}.pth",
                {
                    "phase": PHASE,
                    "role": role,
                    "context_factor": float(context_factor),
                    "seed": int(seed),
                    "final_epochs": final_epochs,
                    "configuration": dict(CONFIGURATION),
                    "channel_statistics": statistics,
                    "input_channel_order": ["t1c", "flair", "t2", "mask"],
                    "mask_semantics": "binary whole tumour, segmentation > 0",
                    "not_an_input": [
                        "has_enhancing", "has_necrosis", "per-compartment masks", "t1",
                    ],
                    "threshold": THRESHOLD,
                    "aggregation": PRIMARY_AGGREGATION,
                    "production_use": "research only; who_grade remains not_implemented",
                },
            )
        del run

    # Pre-registration §10: the primary model is the 3-seed probability mean.
    ensemble_probability = np.mean(np.vstack(probability_stack), axis=0)
    reference = aggregate_to_patients(
        val_table, np.zeros(len(val_table)), method=PRIMARY_AGGREGATION
    )
    labels = reference["label"]
    patient_ids = reference["patient_ids"]
    n_slices = reference["n_slices"]
    prediction = (ensemble_probability >= THRESHOLD).astype(int)

    diagnostics = {}
    for method in AGGREGATIONS:
        if method == PRIMARY_AGGREGATION:
            continue
        diagnostics[method] = "recorded per seed only; selects nothing"

    return {
        "context_factor": float(context_factor),
        "role": role,
        "final_epochs": final_epochs,
        "schedule_epochs": EPOCH_BUDGET,
        "schedule_note": (
            "the cosine T_max stays at the Stage A budget so Stage B's first "
            "final_epochs epochs follow the same learning-rate trajectory Stage A "
            "selected on"
        ),
        "seeds": list(SEEDS),
        "per_seed": per_seed,
        "ensemble": {
            "rule": "arithmetic mean of the three seeds' patient probabilities",
            "patient_ids": patient_ids,
            "probability": ensemble_probability,
            "prediction": prediction,
            "label": labels,
            "n_slices": n_slices,
        },
        "n_val_patients": len(val_records),
        "val_records": val_records,
        "val_dropped_slices": val_loaded["dropped_slices"],
        "train_dropped_slices": train_loaded["dropped_slices"],
        "channel_statistics": statistics,
        "aggregation_diagnostics": diagnostics,
        "evaluated_on": "validation (99 patients), once",
        "test_split_used": False,
    }


# --------------------------------------------------------------------------
# Reporting helpers
# --------------------------------------------------------------------------


def stability_report(cells: list[dict], context_factor: float) -> dict:
    """H2: is ROC-AUC steadier across epochs than balanced accuracy?

    Measured on the same runs, so the comparison is paired: for each fold the
    epoch-to-epoch standard deviation and mean absolute successive difference of
    each metric are computed over the recorded history, then averaged. Nothing
    is selected on this; it is the evidence for or against the secondary
    hypothesis.
    """
    ba_std, auc_std, ba_jump, auc_jump = [], [], [], []
    for cell in cells:
        if float(cell["context_factor"]) != float(context_factor):
            continue
        for fold in cell["per_fold"]:
            ba = np.asarray(
                [e["eval_patient_balanced_accuracy"] for e in fold["history"]],
                dtype=np.float64,
            )
            auc = np.asarray(
                [e["eval_patient_roc_auc"] for e in fold["history"]], dtype=np.float64
            )
            ba_std.append(float(ba.std(ddof=0)))
            auc_std.append(float(auc.std(ddof=0)))
            ba_jump.append(float(np.abs(np.diff(ba)).mean()))
            auc_jump.append(float(np.abs(np.diff(auc)).mean()))
    if not ba_std:
        raise ExperimentError(f"no Stage A history for cf={context_factor}")
    return {
        "context_factor": float(context_factor),
        "n_runs": len(ba_std),
        "balanced_accuracy_epoch_std_mean": float(np.mean(ba_std)),
        "roc_auc_epoch_std_mean": float(np.mean(auc_std)),
        "balanced_accuracy_mean_abs_successive_change": float(np.mean(ba_jump)),
        "roc_auc_mean_abs_successive_change": float(np.mean(auc_jump)),
        "roc_auc_is_steadier_by_std": bool(np.mean(auc_std) < np.mean(ba_std)),
        "roc_auc_is_steadier_by_successive_change": bool(
            np.mean(auc_jump) < np.mean(ba_jump)
        ),
        "measured_on": "Stage A train-only cross-validation histories",
    }


def exposure_breakdown(records: list[dict], patient_ids, labels, predictions) -> dict:
    """Counts always; metrics only where they are mathematically estimable.

    Exposure is perfectly correlated with grade 4 in this cohort, so an exposed
    subgroup has no negatives and an unexposed subgroup has few positives.
    Specificity on a subgroup with no negatives is not a small number, it is
    undefined, and it is reported as ``null`` rather than as zero.
    """
    status = {r["patient_id"]: r["segmentation_exposure_status"] for r in records}
    out = {}
    for group in sorted({v for v in status.values()}):
        index = [i for i, p in enumerate(patient_ids) if status.get(p) == group]
        y = np.asarray([labels[i] for i in index], dtype=int)
        p = np.asarray([predictions[i] for i in index], dtype=int)
        positives, negatives = int((y == 1).sum()), int((y == 0).sum())
        out[group] = {
            "patients": len(index),
            "positives": positives,
            "negatives": negatives,
            "sensitivity": (
                float(((p == 1) & (y == 1)).sum() / positives) if positives else None
            ),
            "specificity": (
                float(((p == 0) & (y == 0)).sum() / negatives) if negatives else None
            ),
            "sensitivity_estimable": bool(positives),
            "specificity_estimable": bool(negatives),
        }
    return {
        "groups": out,
        "confound": (
            "segmentation exposure is perfectly correlated with grade 4 in the "
            "audited population: every exposed patient is grade 4 and no grade-2/3 "
            "patient is exposed"
        ),
        "interpretation": (
            "these numbers are descriptive only. Because exposure and the target "
            "coincide, a difference between the groups cannot be attributed to "
            "exposure rather than to grade, and this analysis neither proves nor "
            "disproves segmentation bias"
        ),
        "causal_claim": None,
    }


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, OSError):  # pragma: no cover
        return None


def _versions() -> dict:
    import torch
    import torchvision

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(torch.backends.mps.is_available()),
    }


def _device(requested: str):
    import torch

    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items() if not k.startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, pathlib.Path):
        return str(value)
    return value


def _write_json(path: pathlib.Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", required=True, choices=("a", "c"))
    parser.add_argument("--cache-root", required=True, type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    parser.add_argument(
        "--manifest", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.csv"
    )
    parser.add_argument(
        "--lock", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.lock.json"
    )
    parser.add_argument("--context-factors", type=float, nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--final-epochs", type=int, default=None)
    parser.add_argument("--role", default="selected")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=EPOCH_BUDGET)
    args = parser.parse_args()

    manifest_hash = verify_manifest_unchanged(args.manifest, args.lock)
    device = _device(args.device)
    factors = args.context_factors or list(CONTEXT_FACTORS)
    off_protocol = [f for f in factors if f not in CONTEXT_FACTORS]
    if off_protocol:
        raise ExperimentError(
            f"context factors {off_protocol} are not pre-registered (§6)"
        )
    off_seed = [s for s in args.seeds if s not in SEEDS]
    if off_seed:
        raise ExperimentError(f"seeds {off_seed} are not pre-registered (§9)")

    print(f"phase           : {PHASE}")
    print(f"manifest hash   : {manifest_hash}")
    print(f"device          : {device}")
    print(f"stage           : {args.stage}")
    print(f"context factors : {factors}")
    print(f"seeds           : {args.seeds}", flush=True)

    if args.stage == "a":
        for context_factor in factors:
            factor_dir = args.cache_root / factor_directory_name(context_factor)
            records = load_patient_index(args.manifest, factor_dir, splits=("train",))
            if len(records) != 298:
                raise ExperimentError(
                    f"expected 298 training patients, got {len(records)}"
                )
            loaded = load_split(records)
            stacks = loaded["stacks"]
            for stack in list(stacks.values())[:5]:
                assert_no_compartment_channels(np.asarray(stack, dtype=np.float32))
            for seed in args.seeds:
                target = (
                    args.out_dir
                    / "cv_results"
                    / f"{factor_directory_name(context_factor)}_seed{seed}.json"
                )
                if target.is_file():
                    print(f"skip (exists): {target.name}", flush=True)
                    continue
                started = time.time()
                cell = stage_a_one_cell(
                    records, stacks,
                    context_factor=context_factor, seed=seed,
                    device=device, epochs=args.epochs,
                )
                cell["manifest_hash"] = manifest_hash
                cell["git_commit"] = _git_commit()
                cell["versions"] = _versions()
                cell["device"] = str(device)
                cell["wall_seconds"] = round(time.time() - started, 1)
                cell["dropped_slices"] = loaded["dropped_slices"]
                _write_json(target, cell)
                print(
                    f"wrote {target.name}: AUC {cell['roc_auc_mean']:.4f} "
                    f"BA {cell['balanced_accuracy_mean']:.4f} "
                    f"({cell['wall_seconds']}s)",
                    flush=True,
                )
            del stacks, loaded

    elif args.stage == "c":
        if args.final_epochs is None:
            raise ExperimentError("--final-epochs is required for stage c")
        if len(factors) != 1:
            raise ExperimentError("stage c runs exactly one condition at a time")
        context_factor = factors[0]
        started = time.time()
        result = stage_c_condition(
            context_factor=context_factor,
            role=args.role,
            cache_root=args.cache_root,
            manifest=args.manifest,
            final_epochs=args.final_epochs,
            device=device,
            checkpoint_dir=args.out_dir / "checkpoints",
        )
        result["manifest_hash"] = manifest_hash
        result["git_commit"] = _git_commit()
        result["versions"] = _versions()
        result["device"] = str(device)
        result["wall_seconds"] = round(time.time() - started, 1)
        target = (
            args.out_dir
            / "predictions"
            / f"stage_c_{factor_directory_name(context_factor)}.json"
        )
        payload = dict(result)
        payload["val_records"] = [
            {
                k: v
                for k, v in r.items()
                if k in ("patient_id", "study_id", "binary_grade",
                         "original_who_grade", "segmentation_exposure_status",
                         "tumour_voxels", "n_slices")
            }
            for r in result["val_records"]
        ]
        _write_json(target, payload)
        print(f"wrote {target}", flush=True)
        for entry in result["per_seed"]:
            print(
                f"  seed {entry['seed']}: BA {entry['balanced_accuracy']:.4f} "
                f"AUC {entry['roc_auc']:.4f}",
                flush=True,
            )

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
