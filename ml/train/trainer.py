"""The training loop (notebook §15.5, §18.3–18.4) with timing, checkpoints, deterministic resume and run history.

Ported from the notebook, with these changes, each from a protocol decision or requirement:

- **No early stopping and no best-epoch checkpoint.** The reported checkpoint is
  the final epoch for every arm (S6). Patch-level validation, if given, is logged
  for monitoring only.
- **Epoch budget.** It comes from the run configuration. A confirmatory run is
  refused until D2 and every other decision the arm depends on are approved
  (`RunConfig.require_confirmatory_ready`), and until its case lists hash to the
  drawn lists in `docs/research/case_lists.json`.
- **Checkpoints.** One per epoch, hashed into the manifest. Resuming restores the
  model, optimiser, scheduler, scaler and every RNG, re-derives the next epoch's
  data streams from (seed, epoch), and appends a resume event to the run history.
- **Timing (CP-01).** `epochs.csv` records the per-epoch wall time, learning rate,
  losses, device and peak accelerator memory.
- **Run directory.** It holds the configuration (with its SHA-256), the
  environment lock and the run record.
"""

from __future__ import annotations

import csv
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from ml.eval import caselists
from ml.eval.runs import RunRecord, RunStatus
from ml.train import recipe
from ml.train.checkpoints import load_checkpoint, read_manifest, record_resume, save_checkpoint
from ml.train.config import RunConfig
from ml.train.data import PatchDataset, make_loader
from ml.train.loss import CompoundLoss, soft_dice_loss_foreground_mean
from ml.train.model import UNet3D
from ml.train.optim import build_lr_scheduler, build_optimizer
from ml.train.runtime import environment_lock, seed_everything

REPO_ROOT = Path(__file__).resolve().parents[2]
CASE_LISTS_MANIFEST = REPO_ROOT / "docs" / "research" / "case_lists.json"
EPOCH_COLUMNS = ["epoch", "lr", "train_loss", "train_ce", "train_dice_loss", "n_batches", "global_step", "wall_time_s",
                 "device", "amp", "peak_memory_mb", "checkpoint_sha256", "proxy_val_loss", "proxy_val_mean_soft_dice"]


class TrainingError(RuntimeError):
    """A run could not start or resume safely."""


# -- one step (notebook §15.5) --------------------------------------------------------

def amp_enabled(device: torch.device) -> bool:
    return bool(recipe.OPTIM.amp) and device.type == "cuda"


def autocast_context(device: torch.device):
    return torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled(device) else nullcontext()


def forward_backward_step(model, batch, loss_fn, device, scaler, grad_accum_steps: int) -> dict:
    image, seg, case_ids = batch
    image, seg = image.to(device, non_blocking=True), seg.to(device, non_blocking=True)
    with autocast_context(device):
        logits = model(image)
        loss, components = loss_fn(logits, seg)
    scaler.scale(loss / grad_accum_steps).backward()
    return {"loss": loss.item(), **components}


def is_optimizer_step_boundary(micro_batch_idx_1based: int, n_batches_in_epoch: int, accum_steps: int) -> bool:
    """True on every accum_steps-th micro-batch, AND on the final micro-batch of the
    epoch even off-boundary -- otherwise a trailing partial group's gradients are
    accumulated and then silently discarded by the next epoch's zero_grad()."""
    return (micro_batch_idx_1based % accum_steps == 0) or (micro_batch_idx_1based == n_batches_in_epoch)


def maybe_optimizer_step(model, optimizer, scaler, grad_clip_norm):
    if grad_clip_norm is not None:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device, grad_accum_steps: int, grad_clip_norm) -> dict:
    model.train()
    n_batches = len(loader)
    running_loss = running_ce = running_dice = 0.0
    for micro_idx, batch in enumerate(loader, start=1):
        step = forward_backward_step(model, batch, loss_fn, device, scaler, grad_accum_steps)
        running_loss += step["loss"]
        running_ce += step["ce"]
        running_dice += step["dice"]
        if is_optimizer_step_boundary(micro_idx, n_batches, grad_accum_steps):
            maybe_optimizer_step(model, optimizer, scaler, grad_clip_norm)
    return {"train_loss": running_loss / n_batches, "train_ce": running_ce / n_batches,
            "train_dice_loss": running_dice / n_batches, "n_batches": n_batches}


def run_proxy_validation(model, loader, loss_fn, device, num_classes: int) -> dict:
    """Patch-level monitoring only (S6): never used to choose a checkpoint."""
    model.eval()
    total_loss = total_soft_dice = 0.0
    n = 0
    with torch.no_grad():
        for image, seg, _ in loader:
            image, seg = image.to(device), seg.to(device)
            with autocast_context(device):
                logits = model(image)
                loss, _ = loss_fn(logits, seg)
            total_loss += loss.item()
            total_soft_dice += 1.0 - soft_dice_loss_foreground_mean(logits.float(), seg, num_classes).item()
            n += 1
    model.train()
    return {"proxy_val_loss": total_loss / n, "proxy_val_mean_soft_dice": total_soft_dice / n}


# -- run directory ------------------------------------------------------------------

def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
    tmp.replace(path)


def _load_record(path: Path) -> RunRecord:
    d = json.loads(path.read_text())
    return RunRecord(run_id=d["run_id"], model_id=d["model_id"], seed=d["seed"], config_sha256=d["config_sha256"],
                     case_list_sha256=d["case_list_sha256"], status=RunStatus(d["status"]), retry_of=d["retry_of"],
                     history=d["history"])


def _peak_memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**20
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    return math.nan


def _list_hashes(train_dataset: PatchDataset, val_dataset: PatchDataset | None) -> dict:
    out = {"training": caselists.case_list_sha256(train_dataset.source.case_ids)}
    if val_dataset is not None:
        out["validation"] = caselists.case_list_sha256(val_dataset.source.case_ids)
    return out


def _check_confirmatory_inputs(config: RunConfig, train_dataset, val_dataset, model_config, hashes: dict) -> None:
    """A confirmatory run uses the recipe exactly, the drawn case lists exactly, and reads checked against the training subset."""
    problems = []
    if model_config != recipe.MODEL or train_dataset.patch_size != tuple(recipe.PATCH.selected_size):
        problems.append("the model or patch size differs from the recipe")
    if train_dataset.source.mode != "training" or (val_dataset is not None and val_dataset.source.mode != "validation"):
        problems.append("sources must be the training and validation modes")
    drawn = json.loads(CASE_LISTS_MANIFEST.read_text())["lists"]
    for part, digest in hashes.items():
        if digest != drawn[part]["sha256"]:
            problems.append(f"the {part} cases differ from the drawn {part} list (docs/research/case_lists.json)")
    if not train_dataset.source.reference_pinned or (val_dataset is not None and not val_dataset.source.reference_pinned):
        problems.append("the sources' reads are not checked against the training subset (CODE-4)")
    if problems:
        raise TrainingError("confirmatory inputs refused: " + "; ".join(problems))


def train(config: RunConfig, *, run_dir, train_dataset: PatchDataset, val_dataset: PatchDataset | None = None,
          device: str = "cpu", num_workers: int = 0, model_config: recipe.ModelConfig = recipe.MODEL,
          stop_after_epoch: int | None = None) -> dict:
    """Train (or resume) one run in `run_dir`. Returns the final (S6) checkpoint and its SHA-256.

    `stop_after_epoch` ends this session after that epoch with the run still RUNNING
    (a time-limited session); calling `train` again on the same directory resumes it.
    """
    config.require_confirmatory_ready()  # refuses before any file is written or any case is read
    if config.epochs is None:
        raise TrainingError("set epochs explicitly: the epoch budget (D2) is undecided, so there is no default")
    if (train_dataset.dropout is not None) != (config.arm in ("M1", "M3")) or not train_dataset.augment:
        raise TrainingError(f"the training dataset does not match arm {config.arm} (augmentation / sequence dropout)")
    expected = config.degradation if config.arm in ("M2", "M3") else None
    if getattr(train_dataset, "degradation", None) != expected:
        raise TrainingError(f"the training dataset's degradation augmentation does not match the run configuration ({config.arm})")
    hashes = _list_hashes(train_dataset, val_dataset)
    if config.purpose == "confirmatory":
        _check_confirmatory_inputs(config, train_dataset, val_dataset, model_config, hashes)

    device = torch.device(device)
    run_dir = Path(run_dir)
    ck_dir, record_path, config_path = run_dir / "checkpoints", run_dir / "run_record.json", run_dir / "config.json"
    manifest, epochs_path = ck_dir / "manifest.csv", run_dir / "epochs.csv"
    config_doc = {"config": config.as_dict(), "config_sha256": config.sha256(), "case_list_sha256": hashes,
                  "model_config": asdict(model_config), "patch_size": list(train_dataset.patch_size)}
    resuming = record_path.exists()
    if resuming:
        stored = json.loads(config_path.read_text())
        if (stored["config_sha256"], stored["case_list_sha256"], stored["model_config"], stored["patch_size"]) != (
                config_doc["config_sha256"], hashes, config_doc["model_config"], config_doc["patch_size"]):
            raise TrainingError("this directory holds a run with a different configuration or case lists; use a new run directory")
        record = _load_record(record_path)
        if record.status is not RunStatus.RUNNING:
            raise TrainingError(f"run {record.run_id} is {record.status.value}; only a RUNNING run can resume (a retry is a new run)")
    else:
        ck_dir.mkdir(parents=True, exist_ok=False)
        run_id = f"{config.purpose}-{config.arm}-s{config.seed}-{config.sha256()[:8]}"
        record = RunRecord(run_id, config.arm, config.seed, config.sha256(), hashes)
        _write_json(config_path, config_doc)
        _write_json(run_dir / "environment.json", environment_lock())
        record.transition(RunStatus.RUNNING)
        _write_json(record_path, record.as_dict())

    seed_everything(config.seed)
    model = UNet3D(model_config).to(device)
    optimizer = build_optimizer(model)
    scheduler = build_lr_scheduler(optimizer, epochs=config.epochs)
    scaler = torch.amp.GradScaler(device=device.type, enabled=amp_enabled(device))
    start_epoch, global_step = 0, 0
    rows = read_manifest(manifest)
    if rows:
        last = max(rows, key=lambda r: int(r["epoch"]))
        meta = load_checkpoint(ck_dir / last["file"], manifest_path=manifest, model=model, optimizer=optimizer,
                               scheduler=scheduler, scaler=scaler, model_config=model_config, restore_rng=True)
        start_epoch, global_step = meta["epoch"] + 1, meta["global_step"]
        record_resume(record, checkpoint_sha256=meta["sha256"], epoch=meta["epoch"], global_step=global_step)
        _write_json(record_path, record.as_dict())
    if start_epoch >= config.epochs:
        raise TrainingError(f"nothing to train: epoch {start_epoch} of {config.epochs}")

    loss_fn = CompoundLoss(model_config.num_classes)
    last_row = None
    try:
        for epoch in range(start_epoch, config.epochs):
            started = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            loader = make_loader(train_dataset, seed=config.seed, epoch=epoch, shuffle=True, num_workers=num_workers)
            lr_used = scheduler.get_last_lr()[0]
            stats = train_one_epoch(model, loader, loss_fn, optimizer, scaler, device,
                                    recipe.OPTIM.grad_accum_steps, recipe.OPTIM.grad_clip_norm)
            global_step += stats["n_batches"]
            scheduler.step()
            row = {"epoch": epoch, "lr": lr_used, **stats, "global_step": global_step, "device": device.type,
                   "amp": amp_enabled(device), "proxy_val_loss": math.nan, "proxy_val_mean_soft_dice": math.nan}
            if val_dataset is not None:
                val_loader = make_loader(val_dataset, seed=config.seed, epoch=epoch, shuffle=False, num_workers=num_workers)
                row.update(run_proxy_validation(model, val_loader, loss_fn, device, model_config.num_classes))
            saved = save_checkpoint(ck_dir / f"epoch_{epoch:04d}.pt", run_id=record.run_id, manifest_path=manifest,
                                    model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, epoch=epoch,
                                    global_step=global_step, model_config=model_config, loader_state={"next_epoch": epoch + 1})
            row.update(checkpoint_sha256=saved["sha256"], wall_time_s=time.perf_counter() - started,
                       peak_memory_mb=_peak_memory_mb(device))
            new = not epochs_path.exists()
            with open(epochs_path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=EPOCH_COLUMNS)
                if new:
                    writer.writeheader()
                writer.writerow({k: row[k] for k in EPOCH_COLUMNS})
            last_row = row
            if stop_after_epoch is not None and epoch >= stop_after_epoch and epoch < config.epochs - 1:
                return {"run_id": record.run_id, "status": record.status.value, "stopped_after_epoch": epoch}
    except Exception as exc:
        record.transition(RunStatus.FAILED, reason=f"{type(exc).__name__}: {exc}")
        _write_json(record_path, record.as_dict())
        raise
    record.transition(RunStatus.COMPLETED, reason="final epoch reached (S6)")
    _write_json(record_path, record.as_dict())
    return {"run_id": record.run_id, "status": record.status.value, "config_sha256": config.sha256(),
            "final_checkpoint": str(ck_dir / f"epoch_{config.epochs - 1:04d}.pt"),
            "final_checkpoint_sha256": last_row["checkpoint_sha256"] if last_row else None,
            "epochs_completed": config.epochs, "global_step": global_step}
