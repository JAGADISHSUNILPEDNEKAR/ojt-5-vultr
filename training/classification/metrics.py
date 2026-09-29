"""Classification metrics. Accuracy alone is never reported on its own.

The dataset is imbalanced (glioma is roughly twice meningioma), so plain
accuracy flatters a model that leans on the majority class. Every report
produced here therefore carries balanced accuracy, macro F1 and the full
per-class breakdown alongside it, plus the confusion matrix and one-vs-rest
ROC-AUC / PR-AUC.

The same function produces validation and test reports; which one it is
travels in the report's ``split`` field so a validation number can never be
mistaken for a held-out test number.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_keys: tuple[str, ...] | list[str],
    *,
    split: str,
) -> dict:
    """Full metric set for one split.

    Args:
        y_true: (N,) integer class indices.
        y_pred: (N,) predicted class indices.
        y_prob: (N, C) predicted probabilities, rows summing to 1.
        class_keys: canonical class names in model-output order.
        split: "val" or "test" — recorded so the two can never be conflated.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64)
    num_classes = len(class_keys)
    labels = list(range(num_classes))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    per_class = {}
    for index, key in enumerate(class_keys):
        entry = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        # One-vs-rest AUCs are only defined when the split actually contains
        # both positives and negatives for that class. Report null, not 0.0.
        binary_true = (y_true == index).astype(int)
        if binary_true.min() != binary_true.max():
            entry["roc_auc_ovr"] = float(roc_auc_score(binary_true, y_prob[:, index]))
            entry["pr_auc"] = float(average_precision_score(binary_true, y_prob[:, index]))
        else:
            entry["roc_auc_ovr"] = None
            entry["pr_auc"] = None
            entry["auc_undefined_reason"] = (
                "only one class present in this split for this label"
            )
        per_class[key] = entry

    present = set(np.unique(y_true).tolist())
    if len(present) == num_classes:
        macro_roc_auc = float(
            roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=labels)
        )
        weighted_roc_auc = float(
            roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted", labels=labels)
        )
    else:
        macro_roc_auc = None
        weighted_roc_auc = None

    return {
        "split": split,
        "num_samples": int(y_true.size),
        "class_keys": list(class_keys),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "macro_roc_auc_ovr": macro_roc_auc,
        "weighted_roc_auc_ovr": weighted_roc_auc,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "confusion_matrix_rows": "true",
        "confusion_matrix_cols": "predicted",
    }


def aggregate_by_patient(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Collapse per-slice probabilities to one prediction per patient.

    Slice-level metrics overstate what the product does: the application
    classifies a CASE, and it aggregates several slices before answering.
    Patient-level metrics are the honest headline, so both are reported.
    Aggregation is the mean probability — the same rule the production
    service uses across its top-K slices.
    """
    order: list[str] = []
    prob_sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    truths: dict[str, int] = {}

    for index, pid in enumerate(patient_ids):
        if pid not in prob_sums:
            prob_sums[pid] = np.zeros(y_prob.shape[1], dtype=np.float64)
            counts[pid] = 0
            truths[pid] = int(y_true[index])
            order.append(pid)
        prob_sums[pid] += y_prob[index]
        counts[pid] += 1

    patient_prob = np.stack([prob_sums[p] / counts[p] for p in order])
    patient_true = np.array([truths[p] for p in order], dtype=int)
    patient_pred = patient_prob.argmax(axis=1)
    return patient_true, patient_pred, patient_prob, order


def format_report(report: dict) -> str:
    """Human-readable block for the training log and the final summary."""
    lines = [
        f"  split                {report['split']}  (n={report['num_samples']})",
        f"  accuracy             {report['accuracy']:.4f}",
        f"  balanced accuracy    {report['balanced_accuracy']:.4f}",
        f"  macro F1             {report['macro_f1']:.4f}",
        f"  weighted F1          {report['weighted_f1']:.4f}",
    ]
    if report["macro_roc_auc_ovr"] is not None:
        lines.append(f"  macro ROC-AUC (ovr)  {report['macro_roc_auc_ovr']:.4f}")
    lines.append(f"  {'class':<14}{'prec':>8}{'recall':>8}{'F1':>8}{'AUC':>8}{'n':>7}")
    for key, entry in report["per_class"].items():
        auc = entry["roc_auc_ovr"]
        auc_text = f"{auc:>8.4f}" if auc is not None else f"{'n/a':>8}"
        lines.append(
            f"  {key:<14}{entry['precision']:>8.4f}{entry['recall']:>8.4f}"
            f"{entry['f1']:>8.4f}{auc_text}{entry['support']:>7}"
        )
    lines.append("  confusion matrix (rows = true, cols = predicted):")
    header = "".join(f"{k[:9]:>11}" for k in report["class_keys"])
    lines.append(f"    {'':<14}{header}")
    for key, row in zip(report["class_keys"], report["confusion_matrix"]):
        lines.append(f"    {key:<14}" + "".join(f"{v:>11}" for v in row))
    return "\n".join(lines)
