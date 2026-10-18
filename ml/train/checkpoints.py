"""Checkpoint provenance: hashed when saved, verified when loaded, resumes recorded (checklist items 4–5).

Every checkpoint carries the model, optimiser, scheduler and AMP-scaler states,
the epoch and step, the notebook's compatibility fingerprint, every RNG state
and the data-loader position. Its SHA-256 goes into an append-only manifest when
it is saved; loading refuses a file that is not in the manifest, has changed
since, or was built for different weights. Payloads use only types that
`torch.load(weights_only=True)` accepts.
"""

from __future__ import annotations

import csv
import hashlib
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from ml.eval.runs import RunRecord
from ml.train.recipe import MODEL, PATCH, PREPROCESSING, ModelConfig, compat_fingerprint

MANIFEST_COLUMNS = ["run_id", "epoch", "global_step", "sha256", "file", "compat_fingerprint", "saved_at"]


class CheckpointError(RuntimeError):
    """A checkpoint failed verification and was not loaded."""


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _rng_state() -> dict:
    name, keys, pos, has_gauss, cached = np.random.get_state()
    version, internal, gauss = random.getstate()
    return {
        "torch": torch.get_rng_state(),
        "cuda": list(torch.cuda.get_rng_state_all()) if torch.cuda.is_available() else [],
        "numpy": {"name": name, "keys": torch.from_numpy(keys.astype(np.int64)), "pos": int(pos),
                  "has_gauss": int(has_gauss), "cached_gaussian": float(cached)},
        "python": {"version": version, "internal": torch.tensor(internal, dtype=torch.int64), "gauss": gauss},
    }


def _restore_rng(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    n = state["numpy"]
    np.random.set_state((n["name"], n["keys"].numpy().astype(np.uint32), n["pos"], n["has_gauss"], n["cached_gaussian"]))
    p = state["python"]
    random.setstate((p["version"], tuple(int(v) for v in p["internal"].tolist()), p["gauss"]))


def read_manifest(manifest_path: Path) -> list[dict]:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return []
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save_checkpoint(path, *, run_id: str, manifest_path, model, optimizer, scheduler, scaler, epoch: int, global_step: int,
                    model_config: ModelConfig = MODEL, loader_state: dict | None = None) -> dict:
    """Write atomically, hash, and append to the manifest. Returns the manifest row."""
    path, manifest_path = Path(path), Path(manifest_path)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else {},
        "epoch": int(epoch),
        "global_step": int(global_step),
        "compat_fingerprint": compat_fingerprint(model_config, PATCH.selected_size, PREPROCESSING),
        "rng": _rng_state(),
        "loader_state": dict(loader_state or {}),
        "run_id": run_id,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    row = {"run_id": run_id, "epoch": str(epoch), "global_step": str(global_step), "sha256": sha256_file(path),
           "file": path.name, "compat_fingerprint": payload["compat_fingerprint"], "saved_at": payload["saved_at"]}
    new = not manifest_path.exists()
    with open(manifest_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    return row


def load_checkpoint(path, *, manifest_path, model, optimizer=None, scheduler=None, scaler=None,
                    model_config: ModelConfig = MODEL, restore_rng: bool = False) -> dict:
    """Verify against the manifest and the fingerprint, then restore. Returns the payload's metadata and SHA-256."""
    path = Path(path)
    digest = sha256_file(path)
    if not any(r["sha256"] == digest and r["file"] == path.name for r in read_manifest(manifest_path)):
        raise CheckpointError(f"{path.name} is not in the checkpoint manifest, or changed after it was saved")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    expected = compat_fingerprint(model_config, PATCH.selected_size, PREPROCESSING)
    if payload["compat_fingerprint"] != expected:
        raise CheckpointError(f"{path.name} was saved for different weights (fingerprint {payload['compat_fingerprint']} != {expected})")
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None and payload["scaler_state_dict"]:
        scaler.load_state_dict(payload["scaler_state_dict"])
    if restore_rng:
        _restore_rng(payload["rng"])
    return {"sha256": digest, **{k: payload[k] for k in ("run_id", "epoch", "global_step", "compat_fingerprint", "loader_state", "saved_at")}}


def record_resume(record: RunRecord, *, checkpoint_sha256: str, epoch: int, global_step: int, when: str | None = None) -> None:
    """Every resume becomes an event in the run's history (time, checkpoint SHA, epoch, step)."""
    record.history.append({"event": "resume", "checkpoint_sha256": checkpoint_sha256, "epoch": int(epoch),
                           "global_step": int(global_step), "at": when or datetime.now(timezone.utc).isoformat()})
