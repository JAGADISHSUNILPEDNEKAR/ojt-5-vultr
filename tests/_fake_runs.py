"""Synthetic run directories for manifest, allowlist and entry-point tests: real checkpoints of an untrained tiny model,
no training.

`fake_run` writes what `ml.train.trainer` and `ml.train.run` leave in a run directory (config, environment lock, run
record, checkpoint manifest, `epochs.csv`, sessions, run manifest) for the synthetic cases of `tests._synthetic`.
`fake_trainer` stands in for `trainer.train` under `ml.train.run.main`: it writes what the trainer writes for one
saved epoch, then completes, fails, is interrupted or refuses, so the entry point's session handling is tested on
every outcome without training a model.
"""

import csv
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ml.eval.caselists import case_list_sha256
from ml.eval.runs import RunRecord, RunStatus
from ml.train import manifest
from ml.train.checkpoints import read_manifest, record_resume, save_checkpoint
from ml.train.config import RunConfig
from ml.train.data import GuardedCaseSource
from ml.train.model import UNet3D
from ml.train.optim import build_lr_scheduler, build_optimizer
from ml.train.recipe import ModelConfig
from ml.train.runtime import config_sha256
from ml.train.trainer import EPOCH_COLUMNS, TrainingError
from tests._synthetic import SYN_TRAIN, SYN_VAL

TINY = ModelConfig(base_channels=2, max_channels=4, num_stages=2)
HASHES = {"training": case_list_sha256(SYN_TRAIN), "validation": case_list_sha256(SYN_VAL)}


def _write_config(run_dir, doc: dict, config_sha: str) -> None:
    (run_dir / "config.json").write_text(json.dumps({"config": doc, "config_sha256": config_sha, "case_list_sha256": HASHES,
                                                     "model_config": asdict(TINY), "patch_size": [16, 16, 16]}))
    (run_dir / "environment.json").write_text(json.dumps({"python": "test"}))


def _save_epochs(run_dir, record: RunRecord, epochs: int, *, nan_loss=False) -> None:
    """Checkpoints of an untrained tiny model, and their `epochs.csv` rows."""
    torch.manual_seed(0)
    model = UNet3D(TINY)
    optimizer = build_optimizer(model)
    scheduler = build_lr_scheduler(optimizer, epochs=epochs)
    scaler = torch.amp.GradScaler(device="cpu", enabled=False)
    ck = run_dir / "checkpoints"
    ck.mkdir()  # the trainer creates it; save_checkpoint does not
    for epoch in range(epochs):
        save_checkpoint(ck / f"epoch_{epoch:04d}.pt", run_id=record.run_id, manifest_path=ck / "manifest.csv", model=model,
                        optimizer=optimizer, scheduler=scheduler, scaler=scaler, epoch=epoch, global_step=epoch + 1, model_config=TINY)
    with open(run_dir / "epochs.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=EPOCH_COLUMNS)
        writer.writeheader()
        for epoch in range(epochs):
            loss = float("nan") if nan_loss and epoch == epochs - 1 else 1.0 - 0.1 * epoch
            writer.writerow({"epoch": epoch, "lr": 1e-4, "train_loss": loss, "train_ce": 0.5, "train_dice_loss": 0.5, "n_batches": 3,
                             "global_step": epoch + 1, "wall_time_s": 1.0, "device": "cpu", "amp": False, "peak_memory_mb": 0.0,
                             "checkpoint_sha256": "x", "proxy_val_loss": 0.9, "proxy_val_mean_soft_dice": 0.1})


def _write_record(run_dir, record: RunRecord) -> None:
    (run_dir / "run_record.json").write_text(json.dumps(record.as_dict()))


def fake_run(run_dir, root, locked, *, purpose="confirmatory", arm="M0", seed=0, epochs=2, status="COMPLETED",
             sessions=1, gpu_names=None, approve=True, nan_loss=False, budget=None):
    """A finished (or interrupted) synthetic run. Returns (run_dir, final checkpoint path).

    `approve` writes every dependency as APPROVED, with the epoch budget equal to `epochs` unless `budget` is given,
    as the trainer would record a run started after those approvals.
    """
    run_dir.mkdir(parents=True)
    log = run_dir / "access_log.jsonl"
    sources = [GuardedCaseSource(root, SYN_TRAIN, mode="training", purpose="test", log_path=log, locked=locked),
               GuardedCaseSource(root, SYN_VAL, mode="validation", purpose="test", log_path=log, locked=locked)]
    cfg = RunConfig(arm, seed, purpose, epochs=epochs)
    doc = json.loads(json.dumps(cfg.as_dict(), default=str))
    if approve:
        for dep in doc["protocol"]["dependencies"].values():
            dep["status"] = "APPROVED"
        doc["protocol"]["dependencies"]["epoch_budget"]["value"] = epochs if budget is None else budget
    config_sha = config_sha256(doc)
    _write_config(run_dir, doc, config_sha)
    record = RunRecord(f"{purpose}-{arm}-s{seed}", arm, seed, config_sha, HASHES)
    record.transition(RunStatus.RUNNING, when="2026-10-23T00:00:00+00:00")
    _save_epochs(run_dir, record, epochs, nan_loss=nan_loss)

    table_sha = manifest.table_sha256(manifest.input_hashes(sources))
    first = read_manifest(run_dir / "checkpoints" / "manifest.csv")[0]
    for i in range(sessions):  # as in ml.train.run: the session is recorded as it starts, then the trainer resumes
        manifest.record_session(run_dir, provider="test", device="cpu", git={"commit": "0123abc", "clean": True}, sources=sources,
                                inputs_sha256=table_sha, dependencies=cfg.dependencies())
        if i:
            record_resume(record, checkpoint_sha256=first["sha256"], epoch=0, global_step=1)
    if gpu_names:  # what each session's accelerator reported
        lines = (run_dir / manifest.SESSIONS_NAME).read_text().splitlines()
        rewritten = [json.dumps({**json.loads(line), "gpu": {"gpu_name": name, "device_index": 0}}, sort_keys=True) for line, name in zip(lines, gpu_names)]
        (run_dir / manifest.SESSIONS_NAME).write_text("\n".join(rewritten) + "\n")

    if status in ("COMPLETED", "INVALIDATED"):
        record.transition(RunStatus.COMPLETED, reason="final epoch reached (S6)", when="2026-10-23T09:00:00+00:00")
    if status == "INVALIDATED":
        record.transition(RunStatus.INVALIDATED, reason="test", when="2026-10-23T10:00:00+00:00")
    _write_record(run_dir, record)
    manifest.write(run_dir, manifest.build(run_dir, validation_configured=True))
    return run_dir, run_dir / "checkpoints" / f"epoch_{epochs - 1:04d}.pt"


def fake_trainer(outcome: str, calls: list | None = None):
    """A stand-in for `trainer.train`: "complete", "fail", "interrupt" or "refuse" (before touching the run)."""
    def train(config, *, run_dir, train_dataset, val_dataset=None, device="cpu", num_workers=0, stop_after_epoch=None):
        if calls is not None:
            calls.append({"arm": config.arm, "purpose": config.purpose, "epochs": config.epochs, "val": val_dataset is not None})
        run_dir = Path(run_dir)
        if outcome == "refuse":
            raise TrainingError("refused before touching the run")
        _write_config(run_dir, json.loads(json.dumps(config.as_dict(), default=str)), config.sha256())
        record = RunRecord(f"{config.purpose}-{config.arm}-s{config.seed}", config.arm, config.seed, config.sha256(), HASHES)
        record.transition(RunStatus.RUNNING)
        _write_record(run_dir, record)
        _save_epochs(run_dir, record, 1)
        if outcome == "interrupt":
            raise KeyboardInterrupt  # what the TP-1 cap's SIGINT does: the trainer leaves the run RUNNING
        if outcome == "fail":
            record.transition(RunStatus.FAILED, reason="RuntimeError: boom")
            _write_record(run_dir, record)
            raise RuntimeError("boom")
        record.transition(RunStatus.COMPLETED, reason="final epoch reached (S6)")
        _write_record(run_dir, record)
        return {"run_id": record.run_id, "status": record.status.value, "final_checkpoint": str(run_dir / "checkpoints" / "epoch_0000.pt")}
    return train
