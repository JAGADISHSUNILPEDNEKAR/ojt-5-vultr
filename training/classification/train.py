#!/usr/bin/env python3
"""Stage 3 — train the tumour-type classifier.

    python training/classification/train.py \
        --prepared-dir data/classification/prepared \
        --out-dir data/classification/runs/baseline

Pipeline: cached slices -> patient-level split (already fixed by stage 1) ->
augmented ROI crops -> ResNet-18 -> validation each epoch -> checkpoint on best
validation macro F1 -> early stopping.

Choices that are NOT defaults-by-habit
--------------------------------------
class weighting     the split is imbalanced (glioma ~2x meningioma) and the
                    headline metric is macro F1, so the loss is weighted by
                    inverse class frequency. ``--no-class-weights`` turns it
                    off for an A/B.
label smoothing     0.05. Small, and it matters here because a few patients
                    carry slices of more than one annotated class.
mixed precision     NOT enabled. The training device on this project is Apple
                    MPS, where autocast coverage is partial and the observed
                    speedup did not justify the numerical risk. On CUDA pass
                    ``--amp`` to switch it on.
early stopping      on validation macro F1, patience 8, restoring the best
                    weights — not on loss, which is dominated by the majority
                    class.
frozen stem warmup  the first ``--freeze-epochs`` epochs train only the head,
                    so the randomly-initialised classifier does not send large
                    gradients through pretrained features it has not yet
                    learned to use.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.inference.classification.config import (  # noqa: E402
    CLASS_KEYS,
    DATASET_DOI,
    DATASET_LICENSE,
    DATASET_VERSION,
    LABEL_MAPPING_VERSION,
    PREPROCESSING_VERSION,
    ClassificationConfig,
    ClassifierRoiConfig,
    classifier_compat_fingerprint,
)
from app.inference.classification.model import (  # noqa: E402
    build_classifier,
    count_parameters,
    load_imagenet_weights,
)
from dataset import AugmentationConfig, FigshareRoiDataset  # noqa: E402
from metrics import aggregate_by_patient, classification_report, format_report  # noqa: E402

IMAGENET_RESNET18_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


def plain(value):
    """Coerce a payload value to something ``weights_only=True`` can unpickle.

    The production loader reads checkpoints with ``weights_only=True`` and
    never falls back to unsafe unpickling, so the metadata written here must
    contain only plain types. ``torch.__version__`` is the trap: it is a
    ``TorchVersion``, not a ``str``, and a checkpoint carrying one is
    unloadable by the very service it was trained for.
    """
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    # Rebuild primitives rather than passing them through: TorchVersion is a
    # str SUBCLASS, so an isinstance check would wave it past unchanged and
    # the checkpoint would still be unloadable under weights_only=True.
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    return str(value)


def resolve_device(preference: str) -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fetch_imagenet_state_dict(cache_dir: Path) -> dict[str, torch.Tensor]:
    """Download (once) and read the torchvision ImageNet ResNet-18 weights.

    Fetched directly rather than through torchvision so the repository gains
    no dependency it would otherwise not need. Training-time only.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "resnet18-f37072fd.pth"
    if not path.exists():
        print(f"Downloading ImageNet ResNet-18 weights -> {path}")
        with urlopen(IMAGENET_RESNET18_URL, timeout=300) as response:
            path.write_bytes(response.read())
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    split: str,
    patient_ids: list[str],
) -> tuple[dict, dict, np.ndarray]:
    """Slice-level and patient-level reports for one split."""
    model.eval()
    probabilities: list[np.ndarray] = []
    truths: list[np.ndarray] = []
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        logits = model(inputs)
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        truths.append(targets.numpy())

    y_prob = np.concatenate(probabilities)
    y_true = np.concatenate(truths)
    y_pred = y_prob.argmax(axis=1)

    slice_report = classification_report(y_true, y_pred, y_prob, CLASS_KEYS, split=split)
    p_true, p_pred, p_prob, _ = aggregate_by_patient(y_true, y_prob, patient_ids)
    patient_report = classification_report(
        p_true, p_pred, p_prob, CLASS_KEYS, split=f"{split}-by-patient"
    )
    return slice_report, patient_report, y_prob


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--context-factor", type=float, default=None,
                        help="Override ClassifierRoiConfig.context_factor (sweeps only).")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--amp", action="store_true", help="CUDA only.")
    # Default 0 (load in-process). Multiprocess DataLoader workers deadlock
    # and then die with "pickle data was truncated" on the macOS + Python 3.14
    # + torch 2.14 stack this model was trained on. Sample construction costs
    # ~5 ms, so in-process loading keeps the GPU fed regardless; raise this on
    # a Linux/CUDA host where the workers behave.
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--skip-test", action="store_true",
                        help="Do not touch the held-out test split. Used by sweeps, so "
                             "a hyperparameter is never chosen with test numbers in view.")
    parser.add_argument("--max-minutes", type=float, default=None,
                        help="Stop after this wall-clock budget, keeping the best checkpoint.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    config = ClassificationConfig()
    if args.context_factor is not None:
        config = ClassificationConfig(
            roi=ClassifierRoiConfig(
                input_size=config.roi.input_size,
                context_factor=args.context_factor,
                min_crop_pixels=config.roi.min_crop_pixels,
                in_channels=config.roi.in_channels,
                clip_percentile_low=config.roi.clip_percentile_low,
                clip_percentile_high=config.roi.clip_percentile_high,
            ),
            model=config.model,
            inference=config.inference,
        )
    fingerprint = classifier_compat_fingerprint(config)

    print(f"device={device}  context_factor={config.roi.context_factor}  fingerprint={fingerprint}")

    augmentation = AugmentationConfig()
    train_set = FigshareRoiDataset(
        args.prepared_dir, "train", config.roi, augment=True, aug=augmentation, seed=args.seed
    )
    val_set = FigshareRoiDataset(args.prepared_dir, "val", config.roi, augment=False)
    test_set = FigshareRoiDataset(args.prepared_dir, "test", config.roi, augment=False)

    counts = train_set.class_counts()
    print(f"train slices {len(train_set)}  val {len(val_set)}  test {len(test_set)}")
    print(f"train class counts: {dict(zip(CLASS_KEYS, counts.tolist()))}")

    loader_kwargs = {"num_workers": args.workers, "pin_memory": device.type == "cuda"}
    if args.workers > 0:
        loader_kwargs["persistent_workers"] = True
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              drop_last=len(train_set) > args.batch_size, **loader_kwargs)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    model = build_classifier(config.model)
    transfer_info = None
    if not args.no_pretrained:
        transfer_info = load_imagenet_weights(
            model, fetch_imagenet_state_dict(REPO_ROOT / "data" / "classification" / "weights")
        )
        print(f"ImageNet transfer: {transfer_info}")
    model.to(device)
    print(f"parameters: {count_parameters(model):,}")

    if args.no_class_weights:
        class_weight = None
    else:
        # Inverse frequency, normalised to mean 1 so the loss scale (and thus
        # a comparable learning rate) is unchanged by switching this on.
        weights = counts.sum() / (len(CLASS_KEYS) * np.maximum(counts, 1))
        class_weight = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)
        print(f"class weights: {dict(zip(CLASS_KEYS, [round(float(w), 4) for w in class_weight]))}")

    criterion = nn.CrossEntropyLoss(weight=class_weight, label_smoothing=args.label_smoothing)
    head_parameters = list(model.fc.parameters())
    head_ids = {id(p) for p in head_parameters}
    trunk_parameters = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": trunk_parameters, "lr": args.lr},
            {"params": head_parameters, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_macro_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    best_val_reports: tuple[dict, dict] | None = None
    epochs_without_improvement = 0
    history: list[dict] = []
    started = time.perf_counter()
    stop_reason = "completed all epochs"

    for epoch in range(1, args.epochs + 1):
        freeze_trunk = epoch <= args.freeze_epochs and not args.no_pretrained
        for parameter in trunk_parameters:
            parameter.requires_grad_(not freeze_trunk)

        model.train()
        epoch_loss = 0.0
        seen = 0
        epoch_start = time.perf_counter()
        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    loss = criterion(model(inputs), targets)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss = criterion(model(inputs), targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            epoch_loss += float(loss.item()) * inputs.size(0)
            seen += inputs.size(0)
        scheduler.step()

        train_loss = epoch_loss / max(seen, 1)
        val_slice, val_patient, _ = evaluate(model, val_loader, device, "val", val_set.patient_ids)
        macro_f1 = val_slice["macro_f1"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "trunk_frozen": freeze_trunk,
                "lr": scheduler.get_last_lr(),
                "val_macro_f1": macro_f1,
                "val_accuracy": val_slice["accuracy"],
                "val_balanced_accuracy": val_slice["balanced_accuracy"],
                "val_patient_macro_f1": val_patient["macro_f1"],
                "seconds": round(time.perf_counter() - epoch_start, 1),
            }
        )
        marker = ""
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            best_val_reports = (val_slice, val_patient)
            epochs_without_improvement = 0
            marker = "  <- best"
        else:
            epochs_without_improvement += 1
        print(
            f"epoch {epoch:>3}/{args.epochs}  loss {train_loss:.4f}  "
            f"val macroF1 {macro_f1:.4f}  acc {val_slice['accuracy']:.4f}  "
            f"balacc {val_slice['balanced_accuracy']:.4f}  "
            f"[{history[-1]['seconds']:.0f}s]{marker}",
            flush=True,
        )

        if epochs_without_improvement >= args.patience:
            stop_reason = f"early stopping: no val macro-F1 gain for {args.patience} epochs"
            print(stop_reason)
            break
        if args.max_minutes and (time.perf_counter() - started) / 60.0 >= args.max_minutes:
            stop_reason = f"wall-clock budget of {args.max_minutes} min reached"
            print(stop_reason)
            break

    if best_state is None:
        raise SystemExit("training produced no checkpoint")
    model.load_state_dict(best_state)
    total_seconds = time.perf_counter() - started

    assert best_val_reports is not None
    val_slice, val_patient = best_val_reports
    print(f"\nRestored best epoch {best_epoch} (val macro F1 {best_macro_f1:.4f})")
    print("\nVALIDATION (slice level) — used for model selection")
    print(format_report(val_slice))
    print("\nVALIDATION (patient level)")
    print(format_report(val_patient))

    if args.skip_test:
        test_slice = None
        test_patient = None
        print("\nHELD-OUT TEST: skipped (--skip-test). No test number informed this run.")
    else:
        test_slice, test_patient, _ = evaluate(
            model, test_loader, device, "test", test_set.patient_ids
        )
        print("\nHELD-OUT TEST (slice level) — never used for any selection decision")
        print(format_report(test_slice))
        print("\nHELD-OUT TEST (patient level)")
        print(format_report(test_patient))

    model_version = f"tumour-type-resnet18-ep{best_epoch}-f1{best_macro_f1:.3f}"
    payload = {
        "format": "tumour-type-classifier-v1",
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "compat_fingerprint": fingerprint,
        "class_keys": list(CLASS_KEYS),
        "model_config": plain(vars(config.model)),
        "config": plain(
            {
                "model": vars(config.model),
                "roi": vars(config.roi),
                "inference": vars(config.inference),
            }
        ),
        "model_version": model_version,
        "dataset_version": DATASET_VERSION,
        "dataset_doi": DATASET_DOI,
        "dataset_license": DATASET_LICENSE,
        "preprocessing_version": PREPROCESSING_VERSION,
        "label_mapping_version": LABEL_MAPPING_VERSION,
        "epoch": best_epoch,
        "best_val_macro_f1": float(best_macro_f1),
        "val_metrics": plain(val_slice),
        "val_metrics_by_patient": plain(val_patient),
        "test_metrics": plain(test_slice),
        "test_metrics_by_patient": plain(test_patient),
        "training_config": plain(
            {
                **vars(args),
                "augmentation": augmentation.to_dict(),
                "class_weights": None if class_weight is None else class_weight.cpu().tolist(),
                "imagenet_transfer": transfer_info,
                "device": str(device),
                "amp": use_amp,
                "stop_reason": stop_reason,
                "total_train_seconds": round(total_seconds, 1),
                "torch_version": str(torch.__version__),
            }
        ),
        "history": plain(history),
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    checkpoint_path = args.out_dir / "classifier.pth"
    torch.save(payload, checkpoint_path)

    report_payload = {k: v for k, v in payload.items() if k != "model_state_dict"}
    (args.out_dir / "metrics.json").write_text(
        json.dumps(report_payload, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nSaved {checkpoint_path} ({checkpoint_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Saved {args.out_dir / 'metrics.json'}")
    print(f"Total training wall clock: {total_seconds / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
