"""Seeding, worker seeding, configuration hashes and the environment lock (RRD MR-13, RP-06).

`seed_everything` is the notebook's §1.3 `set_global_seed`. `worker_seed` is the
register's proposed `worker_seeding` rule (seed + 1000 x epoch + worker_id, B5,
PROPOSED); it fixes MR-13, where the legacy run reseeded workers identically
every epoch.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys

import numpy as np
import torch


def seed_everything(seed: int, *, full_determinism: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU, CUDA). `full_determinism` also forces deterministic cuDNN."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(full_determinism)
    torch.backends.cudnn.benchmark = not bool(full_determinism)


def worker_seed(seed: int, epoch: int, worker_id: int) -> int:
    """seed + 1000 x epoch + worker_id: a different stream for every worker and every epoch."""
    return seed + 1000 * epoch + worker_id


def _seed_worker(worker_id: int, *, seed: int, epoch: int) -> None:
    s = worker_seed(seed, epoch, worker_id)
    random.seed(s)
    np.random.seed(s % 2**32)
    torch.manual_seed(s)


def worker_init_fn(seed: int, epoch: int):
    """A picklable `DataLoader(worker_init_fn=...)` for one epoch; rebuild the loader each epoch."""
    return functools.partial(_seed_worker, seed=seed, epoch=epoch)


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_sha256(obj) -> str:
    """SHA-256 of the canonical JSON of a run configuration (recorded in the run record)."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def environment_lock() -> dict:
    """Interpreter, platform, accelerator and every installed package, with a hash (RRD RP-06)."""
    packages = sorted({f"{d.metadata['Name'].lower()}=={d.version}" for d in importlib.metadata.distributions() if d.metadata["Name"]})
    lock = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "mps_available": bool(torch.backends.mps.is_available()),
        "packages": packages,
    }
    lock["packages_sha256"] = hashlib.sha256("\n".join(packages).encode("utf-8")).hexdigest()
    return lock
