"""Phase 25 — exploratory 3-class WHO CNS grade (2 / 3 / 4).

This module implements ``docs/grade_3class_exploratory_preregistration.md``,
which was committed before the first training step here ran. It decides
nothing; every constant below is a quotation from that document.

What this phase asks
--------------------
The released model is binary — grade 4 vs grade 2-3 — because the frozen test
split holds 11 grade-2 and 8 grade-3 patients, and a recall measured at n=8 is
uninformative. That is a fact about the *test split*. This phase asks the
question that fact leaves open, on the 80 lower-grade **development** patients
where the sample is ten times larger:

    Is there any signal at all that separates grade 2 from grade 3?

:func:`auc_two_vs_three` is that question as one number, and §7.3 of the
pre-registration fixes in advance what each possible answer obliges the product
to do. A null result is an expected, publishable outcome.

What makes the out-of-fold estimate honest
------------------------------------------
Three structural choices, all of which cost accuracy and are made anyway:

1. **The epoch is fixed at 8 before the first fit** (§4.1). Phase 24's Stage A
   legitimately chose an epoch on each fold's held-out portion because those
   folds served *selection*. Here the out-of-fold predictions are the headline
   measurement, so nothing may be chosen on them. The per-epoch curve is still
   recorded, labelled post-hoc, and selects nothing.
2. **Class weights are computed per fold, on that fold's training slices only.**
   A weight derived from held-out rows leaks their class frequencies.
3. **Patients are split, never slices**, so no model is scored on a slice from
   a patient it trained on.

The test split is unreachable from this file: every path to the manifest goes
through ``features.load_rows``, which raises on a test request.

Usage
-----
    python training/grade/three_class.py cv    --cache-dir ... --out-dir ...
    python training/grade/three_class.py refit --cache-dir ... --out-dir ...

``cv`` must complete and its results be committed before ``refit`` runs.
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
    N_MODEL_CHANNELS,
    apply_augmentation_batch,
    apply_channel_statistics,
    assert_no_compartment_channels,
    channel_statistics,
    load_patient_index,
    load_split,
    sample_augmentation,
)
from training.grade.cnn_model import build_resnet18, save_checkpoint  # noqa: E402
from training.grade.features import FORBIDDEN_SPLIT, TestSplitAccessError  # noqa: E402
from training.grade.resolve_data import verify_manifest_unchanged  # noqa: E402
from training.grade.roi_v2 import CONFIGURATION, TRAINING  # noqa: E402

# --------------------------------------------------------------------------
# The pre-registration, as constants
# --------------------------------------------------------------------------

PHASE = "25"
EXPERIMENT = "grade_3class_exploratory"

#: Pre-registration §3. The cohort is train + validation; test is not opened.
DEVELOPMENT_SPLITS = ("train", "val")
EXPECTED_DEVELOPMENT_PATIENTS = 397

#: Pre-registration §3. The cohort composition, asserted rather than trusted.
EXPECTED_BY_GRADE = {2: 45, 3: 35, 4: 317}

#: Pre-registration §3.1. Inherited from the Phase 24 Stage A lock, not re-searched.
CONTEXT_FACTOR = 1.75

#: Pre-registration §5.
CV_FOLDS = 5
REPEAT_SEEDS = (20240517, 20240518, 20240519)

#: Pre-registration §4.1. Fixed before the first fit. The full budget is run
#: with ``T_max = EPOCH_BUDGET`` and this epoch is the one scored.
EPOCH_BUDGET = 15
REPORTED_EPOCH = 8

#: The label vocabulary. Index i of every probability vector is ``GRADES[i]``.
#: Written down because an off-by-one here would silently relabel the output.
GRADES = (2, 3, 4)
N_CLASSES = len(GRADES)
GRADE_TO_INDEX = {grade: index for index, grade in enumerate(GRADES)}

#: Pre-registration §7.1. Bootstrap methodology, inherited from
#: ``grade_task_definition.md`` §6.1 rather than chosen here.
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20240517

#: Pre-registration §7.3. The thresholds the decision rule turns on.
SEPARATION_AUC_THRESHOLD = 0.70


class ExperimentError(RuntimeError):
    """The experiment cannot be run as pre-registered."""


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def load_development_records(manifest: pathlib.Path, cache_dir: pathlib.Path) -> list[dict]:
    """The 397 development patients, with the cohort composition asserted.

    ``load_patient_index`` already refuses the test split. The assertions here
    are about the *other* failure: a cache or manifest that silently describes
    a different cohort than the pre-registration counted, which would produce
    plausible numbers for the wrong population.
    """
    records = load_patient_index(manifest, cache_dir, splits=DEVELOPMENT_SPLITS)

    leaked = sorted({r["dataset_split"] for r in records} - set(DEVELOPMENT_SPLITS))
    if leaked:
        raise TestSplitAccessError(
            f"records carry non-development splits {leaked}; Phase 25 reads "
            f"{DEVELOPMENT_SPLITS} only (pre-registration §3)"
        )
    if len(records) != EXPECTED_DEVELOPMENT_PATIENTS:
        raise ExperimentError(
            f"expected {EXPECTED_DEVELOPMENT_PATIENTS} development patients, "
            f"got {len(records)} (pre-registration §3)"
        )

    by_grade: dict[int, int] = {}
    for record in records:
        by_grade[record["original_who_grade"]] = by_grade.get(record["original_who_grade"], 0) + 1
    if by_grade != EXPECTED_BY_GRADE:
        raise ExperimentError(
            f"cohort composition {dict(sorted(by_grade.items()))} is not the "
            f"pre-registered {EXPECTED_BY_GRADE} (pre-registration §3)"
        )
    return records


def build_slice_table(records: list[dict], stacks: dict) -> list[dict]:
    """Flatten patients into ``(patient, slice)`` samples carrying the 3-class label.

    ``cnn_data.build_slice_table`` writes ``binary_grade`` into ``label``; this
    phase needs the grade index, so the table is built here rather than
    post-processed. The patient's grade is attached too, so a reader of the
    table never has to re-derive 2/3/4 from an index.
    """
    table: list[dict] = []
    for record in records:
        stack = stacks[record["patient_id"]]
        grade = int(record["original_who_grade"])
        if grade not in GRADE_TO_INDEX:
            raise ExperimentError(
                f"{record['patient_id']} carries WHO grade {grade}, which is "
                f"outside the declared vocabulary {GRADES}"
            )
        for position in range(stack.shape[0]):
            table.append(
                {
                    "patient_id": record["patient_id"],
                    "study_id": record["study_id"],
                    "dataset_split": record["dataset_split"],
                    "slice_position": position,
                    "label": GRADE_TO_INDEX[grade],
                    "who_grade": grade,
                }
            )
    return table


def class_weights(slice_table: list[dict]) -> np.ndarray:
    """``n / (n_classes * n_c)`` over the given slices — §4's formula, verbatim.

    Called with a fold's TRAINING slices only. Computing it over the whole
    cohort would leak the held-out fold's class frequencies into the loss.
    """
    counts = np.zeros(N_CLASSES, dtype=np.float64)
    for row in slice_table:
        counts[row["label"]] += 1
    if (counts == 0).any():
        absent = [GRADES[i] for i, c in enumerate(counts) if c == 0]
        raise ExperimentError(f"no training slices for WHO grade(s) {absent}")
    return len(slice_table) / (N_CLASSES * counts)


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

    Identical to Phase 24's, including the augment-then-standardise order: the
    gain and offset are fractions of the cache's [0, 1] range, and applying them
    after standardisation would make them mean something else.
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


def predict_slices(model, slice_table, stacks, statistics, *, device, batch_size) -> np.ndarray:
    """``(n_slices, 3)`` softmax probabilities, deterministically and in order."""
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
            logits = model(torch.from_numpy(batch).to(device))
            probabilities = torch.softmax(logits, dim=1)
            out.append(probabilities.detach().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def aggregate_to_patients(slice_table: list[dict], probabilities: np.ndarray) -> dict:
    """Pre-registration §6: arithmetic mean of the slice softmax vectors.

    Returns patients in sorted order so that two calls on the same input line
    up element-wise. ``probability`` rows sum to 1 by construction, because a
    mean of simplex points is a simplex point.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (len(slice_table), N_CLASSES):
        raise ExperimentError(
            f"expected ({len(slice_table)}, {N_CLASSES}) probabilities, "
            f"got {probabilities.shape}"
        )

    grouped: dict[str, list[np.ndarray]] = {}
    labels: dict[str, int] = {}
    for row, vector in zip(slice_table, probabilities):
        patient = row["patient_id"]
        grouped.setdefault(patient, []).append(vector)
        previous = labels.setdefault(patient, int(row["label"]))
        if previous != int(row["label"]):  # pragma: no cover - guarded upstream
            raise ExperimentError(f"patient {patient} carries two different labels")

    patients = sorted(grouped)
    return {
        "patient_ids": patients,
        "probability": np.asarray(
            [np.mean(grouped[p], axis=0) for p in patients], dtype=np.float64
        ),
        "label": np.asarray([labels[p] for p in patients], dtype=np.int64),
        "n_slices": np.asarray([len(grouped[p]) for p in patients], dtype=np.int64),
    }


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
    epochs: int = EPOCH_BUDGET,
    schedule_epochs: int = EPOCH_BUDGET,
    pretrained: bool = True,
    keep_epochs: tuple[int, ...] = (REPORTED_EPOCH,),
    keep_states: bool = False,
    progress: bool = True,
    tag: str = "",
) -> dict:
    """Train one model for the full budget, keeping the states §4.1 names.

    ``keep_epochs`` is the set of epochs whose out-of-fold predictions are
    retained. It defaults to the single pre-registered epoch. Passing the full
    range records the post-hoc sensitivity curve; it still selects nothing,
    because the caller reports epoch 8 regardless.

    ``keep_states`` is separate from it, and off by default, because weights
    and predictions are wanted by different callers. Cross-validation needs
    predictions only; the refit needs one state and no predictions. Holding a
    ResNet-18 state dict for each of 15 epochs is ~675 MB per fold, which is
    the difference between the sensitivity curve running and the machine
    swapping.

    ``schedule_epochs`` stays at the full budget even when fewer epochs are
    run, for the reason Phase 24 documented: refitting for 8 epochs under
    ``T_max = 8`` would anneal the learning rate to zero over those same 8
    epochs — a different optimisation trajectory wearing the same epoch number.
    """
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))

    model = build_resnet18(
        in_channels=N_MODEL_CHANNELS,
        pretrained=pretrained,
        trainable_scope=CONFIGURATION["trainable_scope"],
        out_features=N_CLASSES,
    ).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=CONFIGURATION["learning_rate"],
        betas=tuple(TRAINING["betas"]),
        weight_decay=TRAINING["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=schedule_epochs, eta_min=0.0
    )
    weights = class_weights(train_table)
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )
    labels = np.asarray([row["label"] for row in train_table], dtype=np.int64)
    batch_size = TRAINING["batch_size"]

    history: list[dict] = []
    states: dict[int, dict] = {}
    predictions: dict[int, np.ndarray] = {}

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
            target = torch.from_numpy(labels[indices]).to(device)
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
        if epoch in keep_epochs:
            if eval_table is not None:
                predictions[epoch] = predict_slices(
                    model, eval_table, eval_stacks, statistics,
                    device=device, batch_size=batch_size,
                )
            if keep_states:
                states[epoch] = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
        history.append(entry)
        if progress:
            print(
                f"  {tag}epoch {epoch:2d}/{epochs} loss {entry['train_loss']:.4f} "
                f"({entry['seconds']}s)",
                flush=True,
            )

    return {
        "history": history,
        "class_weights": weights.tolist(),
        "epochs_run": len(history),
        "states": states,
        "predictions": predictions,
        "model": model,
    }


# --------------------------------------------------------------------------
# Cross-validation
# --------------------------------------------------------------------------


def cv_folds(records: list[dict], seed: int) -> list:
    """Patient-level stratified 5-fold split, stratified on the 3-class grade.

    Stratifying on the finer label is what keeps 35 grade-3 patients from
    landing 10-in-one-fold-and-2-in-another, which with this sample size would
    dominate the fold-to-fold spread.
    """
    from sklearn.model_selection import StratifiedKFold

    offending = sorted({r["dataset_split"] for r in records} - set(DEVELOPMENT_SPLITS))
    if offending:
        raise ExperimentError(
            f"cross-validation must run on {DEVELOPMENT_SPLITS}; got {offending}"
        )
    labels = np.asarray(
        [GRADE_TO_INDEX[r["original_who_grade"]] for r in records], dtype=np.int64
    )
    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros((len(records), 1)), labels))


def run_one_repeat(
    records: list[dict],
    stacks: dict,
    *,
    seed: int,
    device,
    keep_epochs: tuple[int, ...],
    progress: bool = True,
) -> dict:
    """One 5-fold pass: every patient scored exactly once, by a model that did
    not see it.

    Channel statistics are recomputed from each fold's **training** patients.
    Reusing one cohort-wide standardisation would carry the held-out patients'
    intensity distribution into the model's input scaling — a small leak, but a
    real one, and this phase's whole value is that its out-of-fold number is
    clean.
    """
    folds = cv_folds(records, seed)
    out_of_fold: dict[int, dict[str, np.ndarray]] = {e: {} for e in keep_epochs}
    fold_reports: list[dict] = []

    for fold_index, (train_positions, eval_positions) in enumerate(folds, start=1):
        train_records = [records[i] for i in train_positions]
        eval_records = [records[i] for i in eval_positions]

        train_table = build_slice_table(train_records, stacks)
        eval_table = build_slice_table(eval_records, stacks)
        statistics = channel_statistics(
            stacks, train_records, allowed_splits=DEVELOPMENT_SPLITS
        )

        if progress:
            print(
                f"seed {seed} fold {fold_index}/{CV_FOLDS}: "
                f"{len(train_records)} train / {len(eval_records)} eval patients, "
                f"{len(train_table)} / {len(eval_table)} slices",
                flush=True,
            )

        run = train_run(
            train_table=train_table,
            train_stacks=stacks,
            eval_table=eval_table,
            eval_stacks=stacks,
            statistics=statistics,
            device=device,
            seed=seed,
            # Stopping at the last epoch anyone reads is free: training is
            # sequential, so epochs beyond it cannot alter the weights it
            # already produced. ``schedule_epochs`` stays at the full budget,
            # which is what actually fixes the learning-rate trajectory.
            epochs=max(keep_epochs),
            schedule_epochs=EPOCH_BUDGET,
            keep_epochs=keep_epochs,
            progress=progress,
            tag=f"s{seed} f{fold_index} ",
        )

        for epoch, slice_probabilities in run["predictions"].items():
            aggregated = aggregate_to_patients(eval_table, slice_probabilities)
            for position, patient in enumerate(aggregated["patient_ids"]):
                out_of_fold[epoch][patient] = aggregated["probability"][position]

        fold_reports.append(
            {
                "fold": fold_index,
                "train_patients": len(train_records),
                "eval_patients": len(eval_records),
                "train_slices": len(train_table),
                "eval_slices": len(eval_table),
                "class_weights": run["class_weights"],
                "history": run["history"],
                "eval_by_grade": {
                    str(grade): sum(
                        1 for r in eval_records if r["original_who_grade"] == grade
                    )
                    for grade in GRADES
                },
            }
        )
        del run

    truth = {r["patient_id"]: GRADE_TO_INDEX[r["original_who_grade"]] for r in records}
    packed: dict[int, dict] = {}
    for epoch, by_patient in out_of_fold.items():
        missing = sorted(set(truth) - set(by_patient))
        if missing:
            raise ExperimentError(
                f"seed {seed} epoch {epoch}: {len(missing)} patients were never "
                f"scored out-of-fold, e.g. {missing[:5]}"
            )
        patients = sorted(by_patient)
        packed[epoch] = {
            "patient_ids": patients,
            "probability": np.asarray([by_patient[p] for p in patients], dtype=np.float64),
            "label": np.asarray([truth[p] for p in patients], dtype=np.int64),
        }
    return {"seed": seed, "folds": fold_reports, "out_of_fold": packed}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """95 % Wilson score interval — the method §7.1 fixes for proportions."""
    if total == 0:
        return [float("nan"), float("nan")]
    phat = successes / total
    denominator = 1.0 + z * z / total
    centre = (phat + z * z / (2 * total)) / denominator
    margin = (
        z * np.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total))
    ) / denominator
    return [float(max(0.0, centre - margin)), float(min(1.0, centre + margin))]


def classification_report(label: np.ndarray, probability: np.ndarray) -> dict:
    """Every §7.1 metric, from one set of patient-level probability vectors."""
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    prediction = probability.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        label, prediction, labels=list(range(N_CLASSES)), zero_division=0
    )

    per_grade = {}
    for index, grade in enumerate(GRADES):
        correct = int(((prediction == index) & (label == index)).sum())
        predicted = int((prediction == index).sum())
        actual = int((label == index).sum())
        try:
            ovr_auc = float(roc_auc_score((label == index).astype(int), probability[:, index]))
        except ValueError:  # pragma: no cover - every grade is present
            ovr_auc = None
        per_grade[str(grade)] = {
            "support": actual,
            "predicted": predicted,
            "precision": float(precision[index]),
            "precision_ci": wilson_interval(correct, predicted),
            "recall": float(recall[index]),
            "recall_ci": wilson_interval(correct, actual),
            "f1": float(f1[index]),
            "roc_auc_ovr": ovr_auc,
        }

    correct_total = int((prediction == label).sum())
    return {
        "n_patients": int(len(label)),
        "accuracy": float(accuracy_score(label, prediction)),
        "accuracy_ci": wilson_interval(correct_total, len(label)),
        "balanced_accuracy": float(balanced_accuracy_score(label, prediction)),
        "macro_f1": float(f1_score(label, prediction, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(label, prediction, average="weighted", zero_division=0)
        ),
        "macro_roc_auc_ovr": float(
            roc_auc_score(label, probability, multi_class="ovr", average="macro")
        ),
        "per_grade": per_grade,
        "confusion_matrix": {
            "order": [f"grade_{g}" for g in GRADES],
            "rows_are": "actual",
            "columns_are": "predicted",
            "matrix": confusion_matrix(
                label, prediction, labels=list(range(N_CLASSES))
            ).tolist(),
        },
    }


def auc_two_vs_three(label: np.ndarray, probability: np.ndarray) -> dict:
    """Pre-registration §7.2 — the question of §1, as one number.

    Restricted to the lower-grade patients, ``s = P(3) / (P(2) + P(3))`` scored
    against the true grade-2/grade-3 label. Conditioning away grade 4 is what
    makes this a measurement of the 2-vs-3 distinction rather than of how far
    each patient sits from grade 4.
    """
    from sklearn.metrics import roc_auc_score

    index_2, index_3 = GRADE_TO_INDEX[2], GRADE_TO_INDEX[3]
    lower = (label == index_2) | (label == index_3)
    if lower.sum() == 0:
        raise ExperimentError("no lower-grade patients to score")

    truth = (label[lower] == index_3).astype(int)
    pair = probability[lower][:, [index_2, index_3]]
    denominator = pair.sum(axis=1)
    # A patient whose mass is entirely on grade 4 carries no 2-vs-3 preference.
    # 0.5 is the neutral score, and it is recorded rather than dropped so the
    # denominator of this measurement stays all 80 lower-grade patients.
    score = np.where(denominator > 0, pair[:, 1] / np.where(denominator > 0, denominator, 1), 0.5)

    point = float(roc_auc_score(truth, score))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        picks = rng.integers(0, len(truth), len(truth))
        if len(np.unique(truth[picks])) < 2:
            continue
        draws.append(roc_auc_score(truth[picks], score[picks]))
    interval = (
        [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
        if draws
        else [float("nan"), float("nan")]
    )

    excludes_chance = not (interval[0] <= 0.5 <= interval[1])
    if not excludes_chance:
        verdict = "NO_SEPARATION"
    elif point >= SEPARATION_AUC_THRESHOLD:
        verdict = "SEPARATION"
    else:
        verdict = "WEAK_SEPARATION"

    return {
        "definition": "ROC-AUC of P(3)/(P(2)+P(3)) against the grade-2/grade-3 "
        "label, restricted to lower-grade patients",
        "n_patients": int(lower.sum()),
        "n_grade_2": int((label == index_2).sum()),
        "n_grade_3": int((label == index_3).sum()),
        "auc": point,
        "ci_95": interval,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "degenerate_patients": int((denominator <= 0).sum()),
        "ci_excludes_chance": bool(excludes_chance),
        "threshold": SEPARATION_AUC_THRESHOLD,
        "verdict": verdict,
        "verdict_meaning": {
            "NO_SEPARATION": "the 95 % CI contains 0.5; the 3-class block is not shipped",
            "WEAK_SEPARATION": "CI excludes 0.5 but the point estimate is below "
            f"{SEPARATION_AUC_THRESHOLD}; ship as exploratory with this interval displayed",
            "SEPARATION": f"CI excludes 0.5 and the point estimate is at least "
            f"{SEPARATION_AUC_THRESHOLD}; ship as exploratory and record as grounds "
            "for a future confirmatory phase",
        }[verdict],
    }


def collapsed_binary_report(label: np.ndarray, probability: np.ndarray) -> dict:
    """Pre-registration §7.4 — what the 3-class head costs on the released task.

    ``P(grade 4)`` is read straight off the 3-class vector, and the predicted
    group is ``argmax`` collapsed, so this is the same model's opinion rather
    than a second model.
    """
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    index_4 = GRADE_TO_INDEX[4]
    truth = (label == index_4).astype(int)
    probability_4 = probability[:, index_4]
    prediction = (probability.argmax(axis=1) == index_4).astype(int)

    true_positive = int(((prediction == 1) & (truth == 1)).sum())
    true_negative = int(((prediction == 0) & (truth == 0)).sum())
    positives = int(truth.sum())
    negatives = int(len(truth) - positives)
    return {
        "note": "out-of-fold, 397 development patients; NOT comparable to the "
        "Phase 24 held-out test figures, which describe a different cohort",
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "roc_auc": float(roc_auc_score(truth, probability_4)),
        "sensitivity_grade_4": true_positive / positives if positives else None,
        "sensitivity_ci": wilson_interval(true_positive, positives),
        "specificity_grade_2_3": true_negative / negatives if negatives else None,
        "specificity_ci": wilson_interval(true_negative, negatives),
        "n_grade_4": positives,
        "n_grade_2_3": negatives,
    }


def bootstrap_interval(label: np.ndarray, probability: np.ndarray, metric: str) -> list[float]:
    """95 % patient-level percentile bootstrap, 2,000 resamples at seed 20240517."""
    from sklearn.metrics import balanced_accuracy_score, f1_score

    reducer = {
        "balanced_accuracy": lambda y, p: balanced_accuracy_score(y, p.argmax(axis=1)),
        "macro_f1": lambda y, p: f1_score(
            y, p.argmax(axis=1), average="macro", zero_division=0
        ),
    }[metric]

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        picks = rng.integers(0, len(label), len(label))
        if len(np.unique(label[picks])) < N_CLASSES:
            continue
        draws.append(reducer(label[picks], probability[picks]))
    if not draws:  # pragma: no cover - every resample holds all three grades
        return [float("nan"), float("nan")]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def no_information_floor(label: np.ndarray) -> dict:
    """What a constant "grade 4" prediction scores. §7.1 prints this next to the headline."""
    index_4 = GRADE_TO_INDEX[4]
    constant = np.full(len(label), index_4, dtype=np.int64)
    from sklearn.metrics import accuracy_score, balanced_accuracy_score

    return {
        "rule": "always predict WHO CNS grade 4",
        "accuracy": float(accuracy_score(label, constant)),
        "balanced_accuracy": float(balanced_accuracy_score(label, constant)),
    }


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, OSError):  # pragma: no cover
        return None


def _versions() -> dict:
    import sklearn
    import torch

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "sklearn": sklearn.__version__,
    }


def _device(requested: str):
    import torch

    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():  # pragma: no cover - no CUDA on this machine
        return torch.device("cuda")
    return torch.device("cpu")


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pathlib.Path):
        return str(value)
    return value


def _write_json(path: pathlib.Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}", flush=True)


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------


def stage_cv(args) -> dict:
    """Repeated stratified cross-validation — pre-registration §5."""
    manifest_hash = verify_manifest_unchanged(args.manifest, args.lock)
    records = load_development_records(args.manifest, args.cache_dir)
    device = _device(args.device)

    print(f"manifest hash : {manifest_hash}")
    print(f"patients      : {len(records)} {EXPECTED_BY_GRADE}")
    print(f"device        : {device}")
    print(f"reported epoch: {REPORTED_EPOCH} (fixed before the first fit, §4.1)")

    keep_epochs = (
        tuple(range(1, EPOCH_BUDGET + 1)) if args.sensitivity_curve else (REPORTED_EPOCH,)
    )

    loaded = load_split(records)
    stacks = loaded["stacks"]
    for stack in list(stacks.values())[:5]:
        assert_no_compartment_channels(np.asarray(stack, dtype=np.float32))

    started = time.time()
    repeats = [
        run_one_repeat(
            records, stacks, seed=seed, device=device,
            keep_epochs=keep_epochs, progress=True,
        )
        for seed in REPEAT_SEEDS
    ]

    # §5: the primary out-of-fold prediction is the mean of the three repeats'
    # probability vectors. Renormalised because a mean of simplex points is
    # already a simplex point only up to float error.
    patients = repeats[0]["out_of_fold"][REPORTED_EPOCH]["patient_ids"]
    label = repeats[0]["out_of_fold"][REPORTED_EPOCH]["label"]
    for repeat in repeats[1:]:
        if repeat["out_of_fold"][REPORTED_EPOCH]["patient_ids"] != patients:
            raise ExperimentError("repeats disagree on the patient order")
    stacked = np.stack(
        [r["out_of_fold"][REPORTED_EPOCH]["probability"] for r in repeats], axis=0
    )
    primary = stacked.mean(axis=0)
    primary = primary / primary.sum(axis=1, keepdims=True)

    report = classification_report(label, primary)
    report["balanced_accuracy_ci"] = bootstrap_interval(label, primary, "balanced_accuracy")
    report["macro_f1_ci"] = bootstrap_interval(label, primary, "macro_f1")

    per_repeat = [
        {
            "seed": repeat["seed"],
            **{
                k: classification_report(
                    repeat["out_of_fold"][REPORTED_EPOCH]["label"],
                    repeat["out_of_fold"][REPORTED_EPOCH]["probability"],
                )[k]
                for k in ("balanced_accuracy", "macro_f1", "accuracy", "macro_roc_auc_ovr")
            },
            "auc_2_vs_3": auc_two_vs_three(
                repeat["out_of_fold"][REPORTED_EPOCH]["label"],
                repeat["out_of_fold"][REPORTED_EPOCH]["probability"],
            )["auc"],
        }
        for repeat in repeats
    ]

    sensitivity = None
    if args.sensitivity_curve:
        sensitivity = []
        for epoch in range(1, EPOCH_BUDGET + 1):
            epoch_stack = np.stack(
                [r["out_of_fold"][epoch]["probability"] for r in repeats], axis=0
            ).mean(axis=0)
            epoch_stack = epoch_stack / epoch_stack.sum(axis=1, keepdims=True)
            sensitivity.append(
                {
                    "epoch": epoch,
                    "balanced_accuracy": classification_report(label, epoch_stack)[
                        "balanced_accuracy"
                    ],
                    "auc_2_vs_3": auc_two_vs_three(label, epoch_stack)["auc"],
                }
            )

    results = {
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "phase": PHASE,
        "experiment": EXPERIMENT,
        "stage": "cv",
        "status": "EXPLORATORY — not a released claim, test split never opened",
        "preregistration": "docs/grade_3class_exploratory_preregistration.md",
        "commit": _git_commit(),
        "versions": _versions(),
        "device": str(device),
        "seconds": round(time.time() - started, 1),
        "data": {
            "manifest_sha256": manifest_hash,
            "cache_dir": str(args.cache_dir),
            "context_factor": CONTEXT_FACTOR,
            "splits": list(DEVELOPMENT_SPLITS),
            "patients": len(records),
            "patients_by_grade": {str(k): v for k, v in sorted(EXPECTED_BY_GRADE.items())},
            "slices": sum(int(s.shape[0]) for s in stacks.values()),
            # `grade_task_definition.md` §6.4 requires the count of patients
            # contributing no usable slice. It is zero or the run would have
            # raised in `load_split`; the dropped-slice list is what remains to
            # report.
            "dropped_slices": loaded["dropped_slices"],
            "test_split_opened": False,
        },
        "design": {
            "folds": CV_FOLDS,
            "repeat_seeds": list(REPEAT_SEEDS),
            "total_fits": CV_FOLDS * len(REPEAT_SEEDS),
            "epoch_budget": EPOCH_BUDGET,
            "reported_epoch": REPORTED_EPOCH,
            "epoch_selection": "none; fixed at 8 before the first fit (§4.1)",
            "aggregation": "arithmetic mean of slice softmax vectors, then argmax (§6)",
            "primary_prediction": "mean of the three repeats' patient probability vectors (§5)",
        },
        "no_information_floor": no_information_floor(label),
        "out_of_fold": report,
        "auc_2_vs_3": auc_two_vs_three(label, primary),
        "collapsed_binary": collapsed_binary_report(label, primary),
        "per_repeat": per_repeat,
        "post_hoc_sensitivity_curve": sensitivity,
        "post_hoc_sensitivity_note": (
            "recorded so a reader can see whether epoch 8 was lucky; it selects "
            "nothing and no number from it is the result (§4.1)"
        ),
        "folds_detail": [
            {"seed": repeat["seed"], "folds": repeat["folds"]} for repeat in repeats
        ],
    }

    _write_json(args.out_dir / "cv_results.json", results)
    _write_json(
        args.out_dir / "out_of_fold_predictions.json",
        {
            "patient_ids": patients,
            "label_index": label.tolist(),
            "who_grade": [GRADES[i] for i in label],
            "probability": primary.tolist(),
            "probability_order": [f"grade_{g}" for g in GRADES],
        },
    )

    verdict = results["auc_2_vs_3"]
    print()
    print(f"  macro recall (balanced accuracy) {report['balanced_accuracy']:.4f} "
          f"{report['balanced_accuracy_ci']}")
    print(f"  macro F1                         {report['macro_f1']:.4f}")
    print(f"  AUC(2 vs 3)                      {verdict['auc']:.4f} {verdict['ci_95']}")
    print(f"  VERDICT                          {verdict['verdict']}")
    return results


def stage_refit(args) -> dict:
    """The three served models — pre-registration §8.1.

    Refit on all 397 development patients. These are scored on no held-out
    data, because none is left; their reported performance is the §7
    cross-validated performance and nothing else.
    """
    cv_path = args.out_dir / "cv_results.json"
    if not cv_path.is_file():
        raise ExperimentError(
            f"{cv_path} does not exist; §10 requires the cross-validation to "
            "complete and its results to be committed before the refit runs"
        )
    cv_results = json.loads(cv_path.read_text(encoding="utf-8"))
    if cv_results["auc_2_vs_3"]["verdict"] == "NO_SEPARATION":
        print(
            "NOTE: the cross-validation returned NO_SEPARATION. §7.3 forbids "
            "shipping the 3-class block; these checkpoints are a research "
            "artefact only and must not be wired into the API.",
            flush=True,
        )

    manifest_hash = verify_manifest_unchanged(args.manifest, args.lock)
    records = load_development_records(args.manifest, args.cache_dir)
    device = _device(args.device)

    loaded = load_split(records)
    stacks = loaded["stacks"]
    for stack in list(stacks.values())[:5]:
        assert_no_compartment_channels(np.asarray(stack, dtype=np.float32))

    table = build_slice_table(records, stacks)
    statistics = channel_statistics(
        stacks, records, allowed_splits=DEVELOPMENT_SPLITS
    )
    checkpoint_dir = args.out_dir / "checkpoints"

    written = []
    for seed in REPEAT_SEEDS:
        print(f"refit seed {seed} on {len(records)} patients / {len(table)} slices", flush=True)
        run = train_run(
            train_table=table,
            train_stacks=stacks,
            eval_table=None,
            eval_stacks=None,
            statistics=statistics,
            device=device,
            seed=seed,
            epochs=REPORTED_EPOCH,
            schedule_epochs=EPOCH_BUDGET,
            keep_epochs=(REPORTED_EPOCH,),
            keep_states=True,
            progress=True,
            tag=f"refit s{seed} ",
        )
        import torch

        model = run["model"]
        model.load_state_dict(run["states"][REPORTED_EPOCH])
        path = checkpoint_dir / f"three_class_cf_1p75_seed{seed}.pth"
        contract = save_checkpoint(
            model,
            path,
            {
                "phase": PHASE,
                "experiment": EXPERIMENT,
                "status": "EXPLORATORY",
                "task": "WHO CNS 2021 grade, 3-class (2 / 3 / 4)",
                "grade_order": list(GRADES),
                "grading_edition": "WHO CNS 2021 (doi:10.1093/neuonc/noab106)",
                "dataset": "UCSF-PDGM v5",
                "dataset_doi": "10.7937/tcia.bdgf-8v37",
                "dataset_license": "CC BY 4.0",
                "manifest_sha256": manifest_hash,
                "context_factor": CONTEXT_FACTOR,
                "roi_size": 128,
                "max_slices": 20,
                "min_tumour_pixels_per_slice": 32,
                "trainable_scope": CONFIGURATION["trainable_scope"],
                "epoch": REPORTED_EPOCH,
                "schedule_t_max": EPOCH_BUDGET,
                "seed": seed,
                "class_weights": run["class_weights"],
                "fitted_on": f"all {len(records)} development patients (train+val)",
                "held_out_data": "none — performance is the cross-validated "
                "figure in docs/grade_3class_exploratory_results.md",
                "test_split_used": False,
                "channel_statistics": {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in statistics.items()
                },
                "commit": _git_commit(),
            },
        )
        digest = __import__("hashlib").sha256(path.read_bytes()).hexdigest()
        written.append({"seed": seed, "path": str(path), "sha256": digest})
        print(f"  wrote {path} ({digest[:12]})", flush=True)
        del run, model
        if device.type == "mps":
            torch.mps.empty_cache()

    payload = {
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "phase": PHASE,
        "experiment": EXPERIMENT,
        "stage": "refit",
        "status": "EXPLORATORY — not a released claim, test split never opened",
        "commit": _git_commit(),
        "versions": _versions(),
        "fitted_on": {
            "patients": len(records),
            "slices": len(table),
            "splits": list(DEVELOPMENT_SPLITS),
            "by_grade": {str(k): v for k, v in sorted(EXPECTED_BY_GRADE.items())},
        },
        "epoch": REPORTED_EPOCH,
        "schedule_t_max": EPOCH_BUDGET,
        "ensemble_aggregation": "arithmetic mean of the three seeds' softmax vectors",
        "checkpoints": written,
        "reported_performance": "the cross-validated figures of cv_results.json; "
        "these models are scored on no held-out data",
        "cv_verdict": cv_results["auc_2_vs_3"]["verdict"],
    }
    _write_json(args.out_dir / "refit_record.json", payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["cv", "refit"])
    parser.add_argument("--cache-dir", required=True, type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    parser.add_argument(
        "--manifest", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.csv"
    )
    parser.add_argument(
        "--lock", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.lock.json"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--sensitivity-curve",
        action="store_true",
        help="also record the post-hoc per-epoch out-of-fold curve (§4.1); it "
        "selects nothing and costs memory for 15 epochs of predictions",
    )
    args = parser.parse_args()

    if FORBIDDEN_SPLIT in str(args.cache_dir).split("/")[-1:]:
        raise TestSplitAccessError(f"refusing a cache directory named {args.cache_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    {"cv": stage_cv, "refit": stage_refit}[args.stage](args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
