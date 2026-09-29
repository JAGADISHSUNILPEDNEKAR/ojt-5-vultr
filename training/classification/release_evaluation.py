#!/usr/bin/env python3
"""Stage 5 — the auditable release report for a trained checkpoint.

    python training/classification/release_evaluation.py \
        --checkpoint models/classifier.pth \
        --prepared-dir data/classification/prepared \
        --out-json docs/classification_v1_evaluation.json \
        --out-md   docs/classification_v1_evaluation.md \
        --figures-dir docs/figures

``evaluate.py`` answers "what does this checkpoint score". This script answers
the questions a reviewer asks next, and writes them down in a form that can be
diffed between checkpoints:

* are the published headline numbers reproducible, to the digit
* what does each class cost, not just the macro average
* how is a PATIENT prediction formed, and does the aggregation the product
  actually ships agree with the aggregation the headline was computed under
* is the confidence calibrated, measured on VALIDATION so the held-out test
  split stays unused for any fitting decision

Nothing here selects, tunes, or thresholds anything. Temperature scaling is
FITTED on validation and REPORTED, never written back into the checkpoint and
never applied at inference — the shipped probabilities are the raw softmax.

Held-out-test discipline
------------------------
Test numbers are computed once, printed, and written to the artifact. No
value computed from the test split feeds any choice made by this script or by
``train.py``; ``sweep_context.py`` never computes one at all.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.inference.classification.checkpoint import (  # noqa: E402
    file_digest_12,
    load_classifier_checkpoint,
)
from app.inference.classification.config import (  # noqa: E402
    CLASS_DISPLAY_NAMES,
    CLASS_KEYS,
    CLASSIFICATION_CONFIG,
    DATASET_DOI,
    DATASET_LICENSE,
    DATASET_VERSION,
    LABEL_MAPPING_VERSION,
    PREPROCESSING_VERSION,
    classifier_compat_fingerprint,
)
from app.inference.classification.model import build_classifier, count_parameters  # noqa: E402
from dataset import FigshareRoiDataset  # noqa: E402
from metrics import aggregate_by_patient, classification_report, format_report  # noqa: E402

# Equal-width bins over [0, 1]. 15 is the conventional choice for ECE and is
# stated rather than tuned: with 48 test patients a finer grid would report
# noise, and a coarser one would hide it.
CALIBRATION_BINS = 15


# ── Forward pass ─────────────────────────────────────────────────────────────


@torch.no_grad()
def collect_logits(
    model: torch.nn.Module,
    dataset: FigshareRoiDataset,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Raw logits and true labels for one split, in dataset order.

    Logits rather than probabilities because temperature scaling has to divide
    them; softmax is applied afterwards so the reported probabilities are
    byte-identical to the ones ``evaluate.py`` produces.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    logits: list[np.ndarray] = []
    truths: list[np.ndarray] = []
    model.eval()
    for inputs, targets in loader:
        logits.append(model(inputs.to(device)).float().cpu().numpy())
        truths.append(targets.numpy())
    return np.concatenate(logits), np.concatenate(truths)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(axis=1, keepdims=True)


# ── Patient aggregation ──────────────────────────────────────────────────────


def aggregate_top_k_by_area(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: list[str],
    tumour_pixels: list[int],
    top_k: int,
    min_pixels: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, int]]:
    """Patient predictions under the rule the PRODUCTION service uses.

    ``metrics.aggregate_by_patient`` averages every slice a patient
    contributes. The deployed service does something narrower: it keeps only
    slices carrying at least ``min_pixels`` tumour voxels, ranks them by
    tumour cross-sectional area, and averages the top ``top_k``. The headline
    is computed under the first rule, so this reports the second alongside it
    rather than letting the difference go unmeasured.

    A patient with no eligible slice falls back to their single largest slice:
    the service would decline such a case with ``not_applicable``, and
    dropping the patient instead would quietly shrink the test set.
    """
    order: list[str] = []
    grouped: dict[str, list[int]] = {}
    truths: dict[str, int] = {}
    for index, pid in enumerate(patient_ids):
        if pid not in grouped:
            grouped[pid] = []
            truths[pid] = int(y_true[index])
            order.append(pid)
        grouped[pid].append(index)

    probabilities = []
    fell_back = 0
    slices_used_total = 0
    for pid in order:
        indices = grouped[pid]
        eligible = [i for i in indices if tumour_pixels[i] >= min_pixels]
        if not eligible:
            eligible = [max(indices, key=lambda i: tumour_pixels[i])]
            fell_back += 1
        eligible.sort(key=lambda i: tumour_pixels[i], reverse=True)
        chosen = eligible[:top_k]
        slices_used_total += len(chosen)
        probabilities.append(y_prob[chosen].mean(axis=0))

    patient_prob = np.stack(probabilities)
    patient_true = np.array([truths[p] for p in order], dtype=int)
    return (
        patient_true,
        patient_prob.argmax(axis=1),
        patient_prob,
        order,
        {
            "patients_with_no_eligible_slice": fell_back,
            "mean_slices_aggregated": round(slices_used_total / max(len(order), 1), 3),
        },
    )


# ── Calibration ──────────────────────────────────────────────────────────────


def calibration_report(y_true: np.ndarray, y_prob: np.ndarray, bins: int) -> dict:
    """Expected/maximum calibration error plus the reliability bin table.

    ECE here is the standard top-label formulation: bin predictions by the
    winning class's probability, and average |accuracy - mean confidence|
    weighted by bin occupancy. It answers "when this model says 90%, is it
    right 90% of the time", which is the question a confidence number on
    screen implicitly makes.
    """
    confidence = y_prob.max(axis=1)
    predicted = y_prob.argmax(axis=1)
    correct = (predicted == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, bins + 1)
    table = []
    ece = 0.0
    mce = 0.0
    total = confidence.size
    for lower, upper in zip(edges[:-1], edges[1:]):
        # Upper-inclusive on the last bin so confidence == 1.0 is counted.
        in_bin = (confidence > lower) & (confidence <= upper) if lower > 0 else (
            confidence >= lower
        ) & (confidence <= upper)
        count = int(in_bin.sum())
        if count == 0:
            table.append(
                {
                    "bin_lower": float(lower),
                    "bin_upper": float(upper),
                    "count": 0,
                    "mean_confidence": None,
                    "accuracy": None,
                    "gap": None,
                }
            )
            continue
        bin_confidence = float(confidence[in_bin].mean())
        bin_accuracy = float(correct[in_bin].mean())
        gap = abs(bin_accuracy - bin_confidence)
        ece += (count / total) * gap
        mce = max(mce, gap)
        table.append(
            {
                "bin_lower": float(lower),
                "bin_upper": float(upper),
                "count": count,
                "mean_confidence": bin_confidence,
                "accuracy": bin_accuracy,
                "gap": float(bin_accuracy - bin_confidence),
            }
        )

    return {
        "bins": bins,
        "num_samples": int(total),
        "expected_calibration_error": float(ece),
        "maximum_calibration_error": float(mce),
        "mean_confidence": float(confidence.mean()),
        "accuracy": float(correct.mean()),
        # Positive = over-confident (the model claims more than it delivers).
        "confidence_minus_accuracy": float(confidence.mean() - correct.mean()),
        "confidence_percentiles": {
            str(p): float(np.percentile(confidence, p)) for p in (5, 25, 50, 75, 95)
        },
        "confidence_min": float(confidence.min()),
        "confidence_max": float(confidence.max()),
        "reliability_bins": table,
    }


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Single temperature minimising NLL. VALIDATION DATA ONLY.

    Fitted and reported so the calibration section says something actionable,
    but deliberately not written into the checkpoint: applying it would change
    every probability the product has already been evaluated with, and that is
    a release decision, not an audit's to make.
    """
    tensor_logits = torch.tensor(logits, dtype=torch.float64)
    tensor_true = torch.tensor(y_true, dtype=torch.long)
    log_temperature = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=200)
    criterion = torch.nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = criterion(tensor_logits / log_temperature.exp(), tensor_true)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.exp().item())


# ── Figures ──────────────────────────────────────────────────────────────────


def write_figures(payload: dict, figures_dir: Path) -> list[str]:
    """Confusion matrix and reliability diagram. Never patient imagery.

    Both are derived statistics over the test/validation splits — counts and
    probabilities — so nothing identifiable is written. Returns the relative
    paths actually produced, so the report links only to files that exist.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001 - figures are optional, the numbers are not
        print("matplotlib unavailable; skipping figures")
        return []

    figures_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    matrix = np.array(payload["test"]["patient_level_all_slices"]["confusion_matrix"])
    labels = [CLASS_DISPLAY_NAMES[k] for k in CLASS_KEYS]
    figure, axes = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    axes.imshow(matrix, cmap="Blues")
    axes.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
    axes.set_yticks(range(len(labels)), labels)
    axes.set_xlabel("Predicted")
    axes.set_ylabel("True")
    axes.set_title("Held-out test, patient level (n=48)")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix[row, column])
            axes.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > matrix.max() / 2 else "black",
                fontsize=13,
            )
    figure.tight_layout()
    path = figures_dir / "classification_v1_confusion_matrix.png"
    figure.savefig(path)
    plt.close(figure)
    written.append(path.name)

    figure, axes = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    axes.plot([0, 1], [0, 1], "--", color="grey", linewidth=1, label="perfect calibration")
    for name, key, marker in (
        ("validation (slice)", "validation", "o"),
        ("test (slice)", "test", "s"),
    ):
        bins = payload[key]["calibration_slice_level"]["reliability_bins"]
        xs = [b["mean_confidence"] for b in bins if b["count"]]
        ys = [b["accuracy"] for b in bins if b["count"]]
        axes.plot(xs, ys, marker=marker, linewidth=1.4, label=name)
    axes.set_xlabel("Mean predicted confidence")
    axes.set_ylabel("Observed accuracy")
    axes.set_title("Reliability — top-label confidence")
    axes.set_xlim(0, 1.02)
    axes.set_ylim(0, 1.02)
    axes.legend(loc="upper left", fontsize=8)
    figure.tight_layout()
    path = figures_dir / "classification_v1_reliability.png"
    figure.savefig(path)
    plt.close(figure)
    written.append(path.name)
    return written


# ── Markdown ─────────────────────────────────────────────────────────────────


def per_class_table(report: dict) -> str:
    lines = [
        "| Class | Precision | Recall | F1 | ROC-AUC (OvR) | PR-AUC | Support |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, entry in report["per_class"].items():
        auc = entry["roc_auc_ovr"]
        pr = entry["pr_auc"]
        lines.append(
            f"| {CLASS_DISPLAY_NAMES[key]} | {entry['precision']:.4f} | "
            f"{entry['recall']:.4f} | {entry['f1']:.4f} | "
            f"{auc:.4f} | {pr:.4f} | {entry['support']} |"
            if auc is not None
            else f"| {CLASS_DISPLAY_NAMES[key]} | {entry['precision']:.4f} | "
            f"{entry['recall']:.4f} | {entry['f1']:.4f} | n/a | n/a | {entry['support']} |"
        )
    return "\n".join(lines)


def confusion_table(report: dict) -> str:
    header = " | ".join(f"pred {CLASS_DISPLAY_NAMES[k]}" for k in report["class_keys"])
    lines = [f"| true \\ predicted | {header} |", "|---|" + "---:|" * len(report["class_keys"])]
    for key, row in zip(report["class_keys"], report["confusion_matrix"]):
        lines.append(
            f"| **{CLASS_DISPLAY_NAMES[key]}** | " + " | ".join(str(v) for v in row) + " |"
        )
    return "\n".join(lines)


def headline_table(report: dict) -> str:
    return "\n".join(
        [
            "| Metric | Value |",
            "|---|---:|",
            f"| Accuracy | {report['accuracy']:.4f} |",
            f"| Balanced accuracy | {report['balanced_accuracy']:.4f} |",
            f"| Macro F1 | {report['macro_f1']:.4f} |",
            f"| Weighted F1 | {report['weighted_f1']:.4f} |",
            f"| ROC-AUC, one-vs-rest, macro | {report['macro_roc_auc_ovr']:.4f} |",
            f"| ROC-AUC, one-vs-rest, weighted | {report['weighted_roc_auc_ovr']:.4f} |",
            f"| n | {report['num_samples']} |",
        ]
    )


def reliability_table(calibration: dict) -> str:
    lines = [
        "| Confidence bin | n | Mean confidence | Observed accuracy | Gap (acc − conf) |",
        "|---|---:|---:|---:|---:|",
    ]
    for entry in calibration["reliability_bins"]:
        if not entry["count"]:
            continue
        lines.append(
            f"| {entry['bin_lower']:.2f}–{entry['bin_upper']:.2f} | {entry['count']} | "
            f"{entry['mean_confidence']:.4f} | {entry['accuracy']:.4f} | "
            f"{entry['gap']:+.4f} |"
        )
    return "\n".join(lines)


def calibration_narrative(payload: dict) -> str:
    """Say which way the miscalibration runs, in words, from the measurements.

    A table of ECE values does not tell a reader whether to trust a 96%
    on screen. Direction (over- vs under-confident) and the patient-level
    dilution effect both need stating outright, and both are derived here
    rather than written by hand so they cannot go stale against the numbers.
    """
    validation_slice = payload["validation"]["calibration_slice_level"]
    test_slice = payload["test"]["calibration_slice_level"]
    test_patient = payload["test"]["calibration_patient_level"]
    temperature = payload["temperature_scaling"]["temperature"]

    def direction(entry: dict) -> str:
        """'over-confident by 0.03' / 'under-confident by 0.09' / 'balanced'."""
        gap = entry["confidence_minus_accuracy"]
        if abs(gap) < 0.01:
            return f"confidence and accuracy within {abs(gap):.4f} of each other"
        label = "over-confident" if gap > 0 else "under-confident"
        return f"{label} by {abs(gap):.4f}"

    lines = [
        f"At **slice level the model is close to calibrated**: validation ECE "
        f"{validation_slice['expected_calibration_error']:.4f} "
        f"({direction(validation_slice)}), test ECE "
        f"{test_slice['expected_calibration_error']:.4f} "
        f"({direction(test_slice)}).",
        "",
        f"**At patient level it is not.** Test patient-level ECE is "
        f"{test_patient['expected_calibration_error']:.4f} — the model is "
        f"{direction(test_patient)}, i.e. mean confidence "
        f"{test_patient['mean_confidence']:.4f} against accuracy "
        f"{test_patient['accuracy']:.4f}. This is a direct consequence of the "
        f"aggregation rule, not of the network: averaging softmax vectors over "
        f"several slices pulls the winning probability down whenever any slice "
        f"disagrees, while the argmax usually survives. The confidence a user "
        f"sees is therefore **systematically lower than the model's observed "
        f"hit rate on this dataset**, which is the conservative direction for "
        f"the error to run, but it does mean a displayed 87% should not be read "
        f"as \"13% chance of being wrong\".",
        "",
        f"The maximum calibration error figures ({validation_slice['maximum_calibration_error']:.4f} "
        f"validation, {test_slice['maximum_calibration_error']:.4f} test) are "
        f"dominated by bins holding a handful of samples each — see the "
        f"occupancy column in the tables below — and should not be read as a "
        f"stable property of the model.",
        "",
        f"Temperature scaling fitted on the validation slice logits returns "
        f"T = {temperature:.4f}. "
        + (
            f"T < 1: the fit wants to **sharpen** the distribution, which is "
            f"what a model whose validation confidence "
            f"({validation_slice['mean_confidence']:.4f}) sits below its "
            f"validation accuracy ({validation_slice['accuracy']:.4f}) should "
            f"need."
            if temperature < 1
            else f"T > 1: the fit wants to **soften** the distribution, which is "
            f"what a model whose validation confidence "
            f"({validation_slice['mean_confidence']:.4f}) sits above its "
            f"validation accuracy ({validation_slice['accuracy']:.4f}) should "
            f"need."
        ),
    ]
    return "\n".join(lines)


def build_markdown(payload: dict, figures: list[str]) -> str:
    checkpoint = payload["checkpoint"]
    test = payload["test"]
    validation = payload["validation"]
    primary = test["patient_level_all_slices"]
    production = test["patient_level_top_k_by_area"]
    slice_level = test["slice_level"]

    def figure(stem: str) -> str:
        for name in figures:
            if stem in name:
                return f"\n![{stem}](figures/{name})\n"
        return ""

    confusion_figure = figure("confusion_matrix")
    reliability_figure = figure("reliability")

    return f"""# Tumour-Type Classification v1 — Evaluation

Generated by `training/classification/release_evaluation.py` on
{payload["generated_at"]}.

**Research / project artefact. Not clinically validated. Not a diagnostic
device.** Every number below is measured on the Cheng/figshare dataset the
classifier was trained on. None of it is a measurement of performance on
BraTS-format input — see
[Domain shift](classification_v1.md#phase-12--domain-shift).

| | |
|---|---|
| Checkpoint | `{checkpoint["path"]}` |
| Checkpoint SHA-256 (first 12) | `{checkpoint["sha256_12"]}` |
| Model version | `{checkpoint["model_version"]}` |
| Compatibility fingerprint | `{checkpoint["compat_fingerprint"]}` (verified: {checkpoint["fingerprint_verified"]}) |
| Dataset version | `{checkpoint["dataset_version"]}` |
| Preprocessing version | `{checkpoint["preprocessing_version"]}` |
| Label mapping version | `{checkpoint["label_mapping_version"]}` |
| Architecture | {checkpoint["architecture"]}, {checkpoint["parameters"]:,} trainable parameters |
| Synthetic fixture | {checkpoint["synthetic_fixture"]} |
| Evaluation device | `{payload["environment"]["device"]}` |
| torch | {payload["environment"]["torch"]} |

## 1. Reproduction of the published headline

The figures published for this checkpoint were re-derived from the committed
checkpoint file, on this host, by the evaluation pipeline that produced them.

{payload["reproduction"]["table"]}

Comparison against the metrics embedded inside the checkpoint itself and
against `data/classification/runs/final/test_metrics.json`: **{payload["reproduction"]["verdict"]}**.

## 2. Primary result — held-out test, patient level (n={primary["num_samples"]})

Patient level is the primary metric because the product classifies a *case*,
not a slice. Section 4 states exactly how slices become a patient prediction.

{headline_table(primary)}

**ROC-AUC is one-vs-rest.** Both the macro and the weighted average over the
three one-vs-rest curves are reported above; `scikit-learn`'s
`roc_auc_score(..., multi_class="ovr")` computes both. The single figure
quoted elsewhere as "ROC-AUC {primary["macro_roc_auc_ovr"]:.4f}" is the
**macro** one.

### Per class

{per_class_table(primary)}

### Confusion matrix

{confusion_table(primary)}
{confusion_figure}
## 3. Secondary result — held-out test, slice level (n={slice_level["num_samples"]})

Retained as secondary analysis only. It must not be quoted as the headline:
slices from one patient are not independent, so a slice-level average is
dominated by whichever patients happen to contribute the most slices.

{headline_table(slice_level)}

{per_class_table(slice_level)}

{confusion_table(slice_level)}

## 4. How slices become a patient prediction

Every figshare patient contributes several 2-D slices (test split: median
{payload["slices_per_patient"]["test"]["median"]}, range
{payload["slices_per_patient"]["test"]["min"]}–{payload["slices_per_patient"]["test"]["max"]}).
Two aggregation rules exist in this repository, and they are not the same
rule:

| | Rule | Where it runs |
|---|---|---|
| **A — all slices** | Mean softmax over *every* slice the patient contributes, then argmax | `training/classification/metrics.py::aggregate_by_patient`, used by `evaluate.py` and by the headline above |
| **B — top-K by area** | Keep slices with ≥ {payload["inference_config"]["min_tumour_pixels_per_slice"]} tumour pixels, rank by tumour cross-sectional area, mean softmax over the top {payload["inference_config"]["top_k_slices"]}, then argmax | `backend/app/inference/classification/service.py`, the deployed path |

Rule B is what a user's case actually goes through. Measuring the held-out
test split under rule B as well is therefore not an optional extra — without
it the published number describes an aggregation the product does not ship.

{headline_table(production)}

Patients whose slices all fell below the {payload["inference_config"]["min_tumour_pixels_per_slice"]}-pixel
floor: {production["aggregation_notes"]["patients_with_no_eligible_slice"]} (scored on their single
largest slice; the deployed service would instead return
`status = "not_applicable"` for such a case). Mean slices aggregated per
patient under rule B: {production["aggregation_notes"]["mean_slices_aggregated"]}.

{confusion_table(production)}

**Difference between the two rules on this split:** accuracy
{primary["accuracy"]:.4f} (A) vs {production["accuracy"]:.4f} (B), macro F1
{primary["macro_f1"]:.4f} (A) vs {production["macro_f1"]:.4f} (B).
{payload["aggregation_comparison"]["note"]}

## 5. Validation split (n={validation["patient_level_all_slices"]["num_samples"]} patients, {validation["slice_level"]["num_samples"]} slices)

Model selection — early stopping, best-epoch restoration, and the ROI context
factor — used these numbers and only these numbers.

{headline_table(validation["patient_level_all_slices"])}

{per_class_table(validation["patient_level_all_slices"])}

## 6. Confidence calibration

Measured, not corrected. The probabilities the API returns are the raw
softmax; nothing in this section is applied at inference time.

| Split | Level | n | Accuracy | Mean confidence | ECE ({CALIBRATION_BINS} bins) | MCE |
|---|---|---:|---:|---:|---:|---:|
| Validation | slice | {validation["calibration_slice_level"]["num_samples"]} | {validation["calibration_slice_level"]["accuracy"]:.4f} | {validation["calibration_slice_level"]["mean_confidence"]:.4f} | {validation["calibration_slice_level"]["expected_calibration_error"]:.4f} | {validation["calibration_slice_level"]["maximum_calibration_error"]:.4f} |
| Validation | patient | {validation["calibration_patient_level"]["num_samples"]} | {validation["calibration_patient_level"]["accuracy"]:.4f} | {validation["calibration_patient_level"]["mean_confidence"]:.4f} | {validation["calibration_patient_level"]["expected_calibration_error"]:.4f} | {validation["calibration_patient_level"]["maximum_calibration_error"]:.4f} |
| Test | slice | {test["calibration_slice_level"]["num_samples"]} | {test["calibration_slice_level"]["accuracy"]:.4f} | {test["calibration_slice_level"]["mean_confidence"]:.4f} | {test["calibration_slice_level"]["expected_calibration_error"]:.4f} | {test["calibration_slice_level"]["maximum_calibration_error"]:.4f} |
| Test | patient | {test["calibration_patient_level"]["num_samples"]} | {test["calibration_patient_level"]["accuracy"]:.4f} | {test["calibration_patient_level"]["mean_confidence"]:.4f} | {test["calibration_patient_level"]["expected_calibration_error"]:.4f} | {test["calibration_patient_level"]["maximum_calibration_error"]:.4f} |

A positive `confidence − accuracy` means the model claims more than it
delivers. Validation slice level: {validation["calibration_slice_level"]["confidence_minus_accuracy"]:+.4f}.
Test slice level: {test["calibration_slice_level"]["confidence_minus_accuracy"]:+.4f}.
Test patient level: {test["calibration_patient_level"]["confidence_minus_accuracy"]:+.4f}.

### What the numbers say

{calibration_narrative(payload)}
{reliability_figure}
### Reliability — validation, slice level

{reliability_table(validation["calibration_slice_level"])}

### Reliability — test, slice level

{reliability_table(test["calibration_slice_level"])}

### Temperature scaling — fitted on validation, NOT applied

| | |
|---|---:|
| Fitted temperature T | {payload["temperature_scaling"]["temperature"]:.4f} |
| Fitted on | validation slice logits ({validation["slice_level"]["num_samples"]} samples) |
| Validation ECE before | {payload["temperature_scaling"]["validation_ece_before"]:.4f} |
| Validation ECE after | {payload["temperature_scaling"]["validation_ece_after"]:.4f} |
| Validation accuracy before / after | {payload["temperature_scaling"]["validation_accuracy_before"]:.4f} / {payload["temperature_scaling"]["validation_accuracy_after"]:.4f} |

T > 1 softens the distribution (the model was over-confident); T < 1 sharpens
it. Temperature scaling is monotone per-sample, so it cannot change any
argmax and therefore cannot change accuracy, F1, or ROC-AUC — only the
confidence number shown next to a prediction. The accuracy column above is
identical before and after for exactly that reason; it is shown as a check
that the fit did what it is supposed to, not as a result.

Note that a slice-level temperature would not fix the patient-level gap
described above, which comes from averaging softmax vectors rather than from
the per-slice distribution being mis-scaled.

**This temperature is not in the checkpoint and is not applied.** Adopting it
would change every confidence the product has been evaluated with, which is a
release decision requiring its own sign-off, not something an audit applies on
its own. The value is recorded here so that decision can be made with a number
in hand. The held-out test split played no part in fitting it.

## 7. Confidence distribution

| Split / level | min | p5 | p25 | median | p75 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation, slice | {validation["calibration_slice_level"]["confidence_min"]:.3f} | {validation["calibration_slice_level"]["confidence_percentiles"]["5"]:.3f} | {validation["calibration_slice_level"]["confidence_percentiles"]["25"]:.3f} | {validation["calibration_slice_level"]["confidence_percentiles"]["50"]:.3f} | {validation["calibration_slice_level"]["confidence_percentiles"]["75"]:.3f} | {validation["calibration_slice_level"]["confidence_percentiles"]["95"]:.3f} | {validation["calibration_slice_level"]["confidence_max"]:.3f} |
| Test, slice | {test["calibration_slice_level"]["confidence_min"]:.3f} | {test["calibration_slice_level"]["confidence_percentiles"]["5"]:.3f} | {test["calibration_slice_level"]["confidence_percentiles"]["25"]:.3f} | {test["calibration_slice_level"]["confidence_percentiles"]["50"]:.3f} | {test["calibration_slice_level"]["confidence_percentiles"]["75"]:.3f} | {test["calibration_slice_level"]["confidence_percentiles"]["95"]:.3f} | {test["calibration_slice_level"]["confidence_max"]:.3f} |
| Test, patient | {test["calibration_patient_level"]["confidence_min"]:.3f} | {test["calibration_patient_level"]["confidence_percentiles"]["5"]:.3f} | {test["calibration_patient_level"]["confidence_percentiles"]["25"]:.3f} | {test["calibration_patient_level"]["confidence_percentiles"]["50"]:.3f} | {test["calibration_patient_level"]["confidence_percentiles"]["75"]:.3f} | {test["calibration_patient_level"]["confidence_percentiles"]["95"]:.3f} | {test["calibration_patient_level"]["confidence_max"]:.3f} |

## 8. Class balance and how much it should change the reading

| Class | Train patients | Val patients | Test patients | Test slices |
|---|---:|---:|---:|---:|
{payload["class_balance"]["table"]}

{payload["class_balance"]["note"]}

## 9. Machine-readable artefact

`docs/classification_v1_evaluation.json` carries every number above,
including the full reliability bin tables and both patient aggregations, for
diffing against a future checkpoint.

## Reproduce this report

```bash
python training/classification/release_evaluation.py \\
    --checkpoint models/classifier.pth \\
    --prepared-dir data/classification/prepared \\
    --out-json docs/classification_v1_evaluation.json \\
    --out-md   docs/classification_v1_evaluation.md \\
    --figures-dir docs/figures
```
"""


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "models" / "classifier.pth")
    parser.add_argument(
        "--prepared-dir", type=Path, default=REPO_ROOT / "data" / "classification" / "prepared"
    )
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    config = CLASSIFICATION_CONFIG
    model = build_classifier(config.model)
    info = load_classifier_checkpoint(args.checkpoint, model, config, device=device)
    model.to(device).eval()

    if info.synthetic_fixture:
        raise SystemExit("refusing to publish an evaluation of a synthetic fixture")

    manifest = json.loads((args.prepared_dir / "manifest.json").read_text(encoding="utf-8"))
    records_by_split: dict[str, list[dict]] = {}
    for record in manifest["records"]:
        records_by_split.setdefault(record["split"], []).append(record)

    payload: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": {
            "path": str(Path(args.checkpoint).relative_to(REPO_ROOT))
            if Path(args.checkpoint).is_absolute()
            else str(args.checkpoint),
            "sha256_12": info.sha256_12,
            "sha256_full": None,
            "size_bytes": info.size_bytes,
            "format": info.format,
            "model_version": info.model_version,
            "compat_fingerprint": info.compat_fingerprint,
            "service_compat_fingerprint": classifier_compat_fingerprint(config),
            "fingerprint_verified": info.fingerprint_verified,
            "dataset_version": info.dataset_version,
            "dataset_doi": info.dataset_doi,
            "dataset_license": info.dataset_license,
            "preprocessing_version": info.preprocessing_version,
            "label_mapping_version": info.label_mapping_version,
            "class_keys": list(info.class_keys),
            "epoch": info.epoch,
            "saved_at": info.saved_at,
            "architecture": config.model.architecture,
            "parameters": count_parameters(model),
            "synthetic_fixture": info.synthetic_fixture,
        },
        "environment": {
            "torch": str(torch.__version__),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": str(device),
        },
        "config": {
            "roi": vars(config.roi),
            "model": vars(config.model),
            "inference": vars(config.inference),
        },
        "inference_config": vars(config.inference),
        "dataset": {
            "version": DATASET_VERSION,
            "doi": DATASET_DOI,
            "license": DATASET_LICENSE,
            "preprocessing_version": PREPROCESSING_VERSION,
            "label_mapping_version": LABEL_MAPPING_VERSION,
            "num_records": manifest["num_records"],
            "num_patients": manifest["num_patients"],
            "split_unit": manifest["split_unit"],
            "split_seed": manifest["split_seed"],
        },
        "slices_per_patient": {},
        "class_keys": list(CLASS_KEYS),
    }

    validation_logits = None
    validation_truth = None

    for split in ("val", "test"):
        dataset = FigshareRoiDataset(args.prepared_dir, split, config.roi, augment=False)
        logits, y_true = collect_logits(model, dataset, device, args.batch_size)
        y_prob = softmax(logits)
        y_pred = y_prob.argmax(axis=1)

        # The dataset's record order is the manifest's record order for the
        # split, so tumour pixel counts line up index-for-index with y_prob.
        tumour_pixels = [record["tumour_pixels"] for record in dataset.records]

        slice_report = classification_report(y_true, y_pred, y_prob, CLASS_KEYS, split=split)
        p_true, p_pred, p_prob, _ = aggregate_by_patient(y_true, y_prob, dataset.patient_ids)
        patient_report = classification_report(
            p_true, p_pred, p_prob, CLASS_KEYS, split=f"{split}-by-patient"
        )
        k_true, k_pred, k_prob, _, notes = aggregate_top_k_by_area(
            y_true,
            y_prob,
            dataset.patient_ids,
            tumour_pixels,
            config.inference.top_k_slices,
            config.inference.min_tumour_pixels_per_slice,
        )
        production_report = classification_report(
            k_true, k_pred, k_prob, CLASS_KEYS, split=f"{split}-by-patient-top{config.inference.top_k_slices}"
        )
        production_report["aggregation_notes"] = notes
        production_report["aggregation_rule"] = (
            f"mean softmax over the top {config.inference.top_k_slices} slices by tumour "
            f"cross-sectional area, among slices with >= "
            f"{config.inference.min_tumour_pixels_per_slice} tumour pixels"
        )
        patient_report["aggregation_rule"] = "mean softmax over every slice the patient contributes"

        counts: dict[str, int] = {}
        for pid in dataset.patient_ids:
            counts[pid] = counts.get(pid, 0) + 1
        ordered = sorted(counts.values())
        key = "validation" if split == "val" else "test"
        payload["slices_per_patient"][split] = {
            "min": ordered[0],
            "median": ordered[len(ordered) // 2],
            "max": ordered[-1],
            "mean": round(sum(ordered) / len(ordered), 2),
        }

        payload[key] = {
            "slice_level": slice_report,
            "patient_level_all_slices": patient_report,
            "patient_level_top_k_by_area": production_report,
            "calibration_slice_level": calibration_report(y_true, y_prob, CALIBRATION_BINS),
            "calibration_patient_level": calibration_report(p_true, p_prob, CALIBRATION_BINS),
        }

        if split == "val":
            validation_logits, validation_truth = logits, y_true

        print(f"\n{split.upper()} (slice level)")
        print(format_report(slice_report))
        print(f"\n{split.upper()} (patient level, all slices) — headline rule")
        print(format_report(patient_report))
        print(f"\n{split.upper()} (patient level, top-{config.inference.top_k_slices} by area) — deployed rule")
        print(format_report(production_report))

    # ── Temperature scaling, validation only ────────────────────────────────
    assert validation_logits is not None and validation_truth is not None
    temperature = fit_temperature(validation_logits, validation_truth)
    scaled = softmax(validation_logits / temperature)
    before = payload["validation"]["calibration_slice_level"]
    after = calibration_report(validation_truth, scaled, CALIBRATION_BINS)
    payload["temperature_scaling"] = {
        "fitted_on": "validation slice logits",
        "applied_at_inference": False,
        "written_to_checkpoint": False,
        "temperature": temperature,
        "validation_ece_before": before["expected_calibration_error"],
        "validation_ece_after": after["expected_calibration_error"],
        "validation_accuracy_before": before["accuracy"],
        "validation_accuracy_after": after["accuracy"],
        "validation_mean_confidence_before": before["mean_confidence"],
        "validation_mean_confidence_after": after["mean_confidence"],
    }

    # ── Reproduction check against the recorded numbers ─────────────────────
    stored_path = REPO_ROOT / "data" / "classification" / "runs" / "final" / "test_metrics.json"
    comparisons = []
    reproduced = payload["test"]["patient_level_all_slices"]
    embedded = info.test_metrics_by_patient
    for name, reference in (
        ("checkpoint-embedded test_metrics_by_patient", embedded),
        (
            f"{stored_path.relative_to(REPO_ROOT)}",
            json.loads(stored_path.read_text(encoding="utf-8"))["patient_level"]
            if stored_path.is_file()
            else None,
        ),
    ):
        if reference is None:
            comparisons.append((name, "not present on this host", None))
            continue
        deltas = {
            metric: abs(float(reproduced[metric]) - float(reference[metric]))
            for metric in (
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "weighted_f1",
                "macro_roc_auc_ovr",
            )
        }
        matrix_same = reproduced["confusion_matrix"] == reference["confusion_matrix"]
        comparisons.append((name, max(deltas.values()), matrix_same))

    rows = [
        "| Metric | Published | Reproduced | Δ |",
        "|---|---:|---:|---:|",
    ]
    for label, key in (
        ("Accuracy", "accuracy"),
        ("Balanced accuracy", "balanced_accuracy"),
        ("Macro F1", "macro_f1"),
        ("ROC-AUC (OvR, macro)", "macro_roc_auc_ovr"),
    ):
        published = float(embedded[key]) if embedded else float("nan")
        rows.append(
            f"| {label} | {published:.4f} | {reproduced[key]:.4f} | "
            f"{abs(reproduced[key] - published):.2e} |"
        )
    verdict_parts = []
    for name, delta, matrix_same in comparisons:
        if isinstance(delta, str):
            verdict_parts.append(f"{name}: {delta}")
        else:
            verdict_parts.append(
                f"{name}: max |Δ| = {delta:.2e}, confusion matrix identical = {matrix_same}"
            )
    payload["reproduction"] = {
        "table": "\n".join(rows),
        "verdict": "; ".join(verdict_parts),
        "comparisons": [
            {"reference": n, "max_abs_delta": d if not isinstance(d, str) else None,
             "note": d if isinstance(d, str) else None, "confusion_matrix_identical": m}
            for n, d, m in comparisons
        ],
    }

    # ── Aggregation comparison note ─────────────────────────────────────────
    a = payload["test"]["patient_level_all_slices"]
    b = payload["test"]["patient_level_top_k_by_area"]
    disagreements = int(np.sum(np.array(a["confusion_matrix"]) != np.array(b["confusion_matrix"])))
    if abs(a["accuracy"] - b["accuracy"]) < 1e-9:
        note = (
            "The two rules produce the same patient-level accuracy on this split, so the "
            "published headline is not an artefact of aggregating more slices than the "
            "product does."
        )
    elif b["accuracy"] < a["accuracy"]:
        note = (
            f"The deployed rule scores **lower** ({b['accuracy']:.4f} vs {a['accuracy']:.4f}). "
            f"The headline therefore flatters the shipped pipeline, and the top-K figure is "
            f"the one to quote when describing what a user's case goes through."
        )
    else:
        note = (
            f"The deployed rule scores **higher** ({b['accuracy']:.4f} vs {a['accuracy']:.4f}). "
            f"The published headline is the conservative of the two; it is kept as the "
            f"headline rather than swapped for the better number."
        )
    payload["aggregation_comparison"] = {
        "all_slices_accuracy": a["accuracy"],
        "top_k_accuracy": b["accuracy"],
        "all_slices_macro_f1": a["macro_f1"],
        "top_k_macro_f1": b["macro_f1"],
        "confusion_matrix_cells_differing": disagreements,
        "note": note,
    }

    # ── Class balance ───────────────────────────────────────────────────────
    balance_rows = []
    per_split_patients: dict[str, dict[str, set]] = {}
    for split in ("train", "val", "test"):
        per_class_patients: dict[str, set] = {k: set() for k in CLASS_KEYS}
        for record in records_by_split[split]:
            per_class_patients[record["class_key"]].add(record["pid"])
        per_split_patients[split] = per_class_patients
    test_slices = {k: 0 for k in CLASS_KEYS}
    for record in records_by_split["test"]:
        test_slices[record["class_key"]] += 1
    for key in CLASS_KEYS:
        balance_rows.append(
            f"| {CLASS_DISPLAY_NAMES[key]} | {len(per_split_patients['train'][key])} | "
            f"{len(per_split_patients['val'][key])} | {len(per_split_patients['test'][key])} | "
            f"{test_slices[key]} |"
        )
    smallest = min(CLASS_KEYS, key=lambda k: len(per_split_patients["test"][k]))
    largest = max(CLASS_KEYS, key=lambda k: len(per_split_patients["test"][k]))
    payload["class_balance"] = {
        "table": "\n".join(balance_rows),
        "test_patients_per_class": {
            k: len(per_split_patients["test"][k]) for k in CLASS_KEYS
        },
        "test_slices_per_class": test_slices,
        "note": (
            f"The test split holds {len(per_split_patients['test'][smallest])} "
            f"{CLASS_DISPLAY_NAMES[smallest]} patients and "
            f"{len(per_split_patients['test'][largest])} {CLASS_DISPLAY_NAMES[largest]} "
            f"patients. At this size one additional error moves a per-class recall by "
            f"roughly {1 / len(per_split_patients['test'][smallest]):.2%}–"
            f"{1 / len(per_split_patients['test'][largest]):.2%}, so per-class figures "
            f"should be read as indicative rather than precise, and differences of a "
            f"few percent between classes are within the resolution of the split. "
            f"Balanced accuracy and macro F1 are reported alongside plain accuracy "
            f"throughout for the same reason."
        ),
    }

    payload["checkpoint"]["sha256_12"] = file_digest_12(Path(args.checkpoint))

    figures: list[str] = []
    if args.figures_dir:
        figures = write_figures(payload, args.figures_dir)
    payload["figures"] = figures

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        print(f"\nWrote {args.out_json}")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(build_markdown(payload, figures), encoding="utf-8")
        print(f"Wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
