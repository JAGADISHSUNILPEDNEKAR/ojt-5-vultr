"""The run manifest: one `run_manifest.json` per training run (confirmatory pipeline checklist item 14; RRD RP-06).

It links a run's configuration, inputs, access decisions, environment, sessions and checkpoints:

- **Written** by `ml.train.run` at the end of every session that changed the run, whatever its outcome.
- **Read** by `ml.eval.allowlist` before a checkpoint may be used for confirmatory evaluation.
- **Shape** fixed by `run_manifest.schema.json` next to this module; `validate` checks it without third-party packages.
- **Sessions.** Each session that changed the run (started, resumed, trained, completed or failed it) appends one
  line to `sessions.jsonl`: the time, the provider, the GPU identity, the git state, the decision IDs of the run's
  dependencies, the input-file hash and the guard's decisions. The line is held as pending while the trainer runs,
  so a session killed outright is counted at the next start. Each resume event is matched to the session it happened
  in, so a resumed session on a different GPU shows up in the manifest.
- **Losses.** The trainer has no non-finite-loss check of its own, so `losses_finite` checks `epochs.csv`: the training
  losses always, the proxy-validation columns only when a validation set was configured (the trainer writes them as
  NaN otherwise).

It records hashes and counts, never case IDs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch

from ml.eval import protocol
from ml.eval.runs import RunStatus
from ml.train import recipe
from ml.train.checkpoints import read_manifest, sha256_file

SCHEMA_PATH = Path(__file__).with_name("run_manifest.schema.json")
SCHEMA_VERSION = "1"
MANIFEST_NAME, SESSIONS_NAME, INPUTS_NAME = "run_manifest.json", "sessions.jsonl", "inputs.json"
PENDING_NAME = "session_pending.json"
TRAIN_LOSS_COLUMNS = ("train_loss", "train_ce", "train_dice_loss")
VALIDATION_COLUMNS = ("proxy_val_loss", "proxy_val_mean_soft_dice")
FINAL_STATUSES = {RunStatus.COMPLETED.value, RunStatus.FAILED.value, RunStatus.INVALIDATED.value}


class ManifestError(RuntimeError):
    """A run manifest could not be built, or does not match its schema."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def recipe_sha256(recipe_dict: dict | None = None) -> str:
    """SHA-256 of the recipe as `json.dumps(sort_keys=True, default=str)`, the definition the `training_recipe` proposal pins."""
    return hashlib.sha256(json.dumps(recipe.as_dict() if recipe_dict is None else recipe_dict, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def gpu_identity(device: str) -> dict:
    """The accelerator this session trains on. The environment lock records only CUDA versions, not the GPU."""
    out = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return {**out, "gpu_name": dev.type, "device_index": -1}
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    out.update(gpu_name=props.name, device_index=index, compute_capability=f"{props.major}.{props.minor}",
               total_memory_bytes=int(props.total_memory))
    if torch.version.cuda:
        out["cuda"] = torch.version.cuda
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", str(index)],
                                capture_output=True, text=True, timeout=20).stdout.strip()
        if driver:
            out["driver"] = driver
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def git_state(repo_root) -> dict:
    """HEAD and whether the working tree is clean (no tracked or untracked changes)."""
    def git(*args):
        return subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "clean": git("status", "--porcelain") == ""}


def input_hashes(sources) -> dict:
    """Per-file SHA-256 of every file the sources may read, keyed by case and sequence (case IDs stay in the run directory)."""
    from ml.train.data import _sha256

    table = {}
    for source in sources:
        for cid in source.case_ids:
            table[cid] = {seq: _sha256(p) for seq, p in source.paths(cid).items()}
    return table


def table_sha256(table: dict) -> str:
    return hashlib.sha256(json.dumps(table, sort_keys=True).encode("utf-8")).hexdigest()


def _epoch_rows(epochs_csv) -> list:
    try:
        with open(epochs_csv, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    except FileNotFoundError:  # killed before the first epoch's row was written
        return []


def losses_finite(epochs_csv, *, validation_configured: bool, through_epoch: int | None = None) -> bool:
    """Every logged loss is finite; with `through_epoch`, epochs 0 to that epoch are also each logged exactly once.

    A session killed between saving a checkpoint and writing its `epochs.csv` row leaves that epoch's losses
    unrecorded, so they cannot count as finite.
    """
    columns = TRAIN_LOSS_COLUMNS + (VALIDATION_COLUMNS if validation_configured else ())
    rows = _epoch_rows(epochs_csv)
    try:
        if through_epoch is not None and sorted(int(r["epoch"]) for r in rows) != list(range(through_epoch + 1)):
            return False
        return bool(rows) and all(math.isfinite(float(r[c])) for r in rows for c in columns)
    except (KeyError, ValueError):
        return False


def session_entry(*, provider: str, device: str, git: dict, sources, inputs_sha256: str, dependencies) -> dict:
    """This session, as it starts: taken after the guard allowed the sources and before training."""
    return {"session_id": uuid.uuid4().hex, "at": _now(), "provider": provider, "gpu": gpu_identity(device), "git_commit": git["commit"],
            "git_clean": git["clean"], "register_sha256": protocol.register_sha256(),
            "decisions": {k: protocol.PARAMS_BY_KEY[k].decision or None for k in dependencies},
            "inputs_sha256": inputs_sha256,
            "access": [{**source.access, "source_mode": source.mode} for source in sources]}


def run_state(run_dir) -> dict:
    """What a session can change: the run history, the saved checkpoints and the epoch rows."""
    run_dir = Path(run_dir)
    record, epochs = run_dir / "run_record.json", run_dir / "epochs.csv"
    return {"history": len(json.loads(record.read_text())["history"]) if record.exists() else 0,
            "checkpoints": len(read_manifest(run_dir / "checkpoints" / "manifest.csv")),
            "epoch_rows": max(0, len(epochs.read_text().splitlines()) - 1) if epochs.exists() else 0}


def _acted_pending(run_dir):
    """The pending session, if the run changed after it opened; otherwise None."""
    path = Path(run_dir) / PENDING_NAME
    if not path.exists():
        return None
    pending = json.loads(path.read_text())
    return pending["session"] if run_state(run_dir) != pending["state_before"] else None


def read_sessions(run_dir) -> list:
    path = Path(run_dir) / SESSIONS_NAME
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _append_session(run_dir, session: dict) -> None:
    """Rewrite `sessions.jsonl` with `session` added, atomically; a session already there (by its ID) is not added twice."""
    sessions = read_sessions(run_dir)
    if any(s.get("session_id") == session["session_id"] for s in sessions):
        return
    path = Path(run_dir) / SESSIONS_NAME
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(s, sort_keys=True, default=str) + "\n" for s in [*sessions, session]))
    tmp.replace(path)


def settle_session(run_dir) -> bool:
    """Close the pending session: add it to `sessions.jsonl` if the run changed during it, and drop it either way.

    Called at the end of a session and again at the start of the next, so a session killed outright (a time limit,
    an out-of-memory kill) is still counted. A session the trainer refused before touching the run (a different
    configuration, a finished run) leaves no line. A kill between the two steps is safe: the line is written
    atomically and never twice. Returns whether the session counted.
    """
    path = Path(run_dir) / PENDING_NAME
    if not path.exists():
        return False
    session = _acted_pending(run_dir)
    if session is not None:
        _append_session(run_dir, session)
    path.unlink()
    return session is not None


def open_session(run_dir, session: dict) -> None:
    """Record `session` as pending, before the trainer runs; `settle_session` decides whether it counts."""
    settle_session(run_dir)
    path = Path(run_dir) / PENDING_NAME
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"state_before": run_state(run_dir), "session": session}, sort_keys=True, default=str) + "\n")
    tmp.replace(path)


def record_session(run_dir, **kw) -> dict:
    """Add a session unconditionally (for tests and tools that write run directories themselves)."""
    session = session_entry(**kw)
    _append_session(run_dir, session)
    return session


def _pair_resumes(resumes: list, sessions: list) -> dict:
    """{resume index: session index}: each resume happened in the latest session that started before it, one per session."""
    starts = [datetime.fromisoformat(s["at"]) for s in sessions]
    paired = {}
    for k, event in enumerate(resumes):
        at = datetime.fromisoformat(event["at"])
        before = [i for i, t in enumerate(starts) if t <= at]
        if not before:
            raise ManifestError("a resume event has no recorded session")
        if before[-1] in paired.values():
            raise ManifestError("two resume events fall in one session")
        paired[k] = before[-1]
    return paired


def build(run_dir, *, validation_configured: bool) -> dict:
    """The manifest of `run_dir` as it stands now. Raises `ManifestError` if no epoch has been saved yet."""
    run_dir = Path(run_dir)
    cfg_doc = json.loads((run_dir / "config.json").read_text())
    cfg = cfg_doc["config"]
    record = json.loads((run_dir / "run_record.json").read_text())
    sessions = read_sessions(run_dir)
    pending = _acted_pending(run_dir)
    if pending is not None and all(s.get("session_id") != pending["session_id"] for s in sessions):
        sessions.append(pending)  # a session killed before it could close
    ck_manifest = run_dir / "checkpoints" / "manifest.csv"
    rows = read_manifest(ck_manifest)
    if not sessions or not rows:
        raise ManifestError("no session or no saved epoch yet: nothing to describe")
    resumes = [h for h in record["history"] if h.get("event") == "resume"]
    paired = _pair_resumes(resumes, sessions)
    # a later session without a resume event restarted a run that had no checkpoint yet, so the weights come from the
    # last such session and the resumes after it: that session is the venue
    unpaired = [i for i in range(len(sessions)) if i not in paired.values()]
    if not unpaired:
        raise ManifestError("every recorded session is a resume: the session that started the run is missing")
    lineage_start = max(unpaired)
    if any(i < lineage_start for i in paired.values()):
        raise ManifestError("a resume event precedes the session that started the run's checkpoints")
    if len({s["inputs_sha256"] for s in sessions}) != 1:
        raise ManifestError("the input files changed between sessions")
    if any(s["register_sha256"] != cfg["protocol"]["register_sha256"] for s in sessions):
        raise ManifestError("the register changed during the run")
    transitions = [h for h in record["history"] if "to" in h]  # status transitions; resume events go to `resumes`
    final = max(rows, key=lambda r: int(r["epoch"]))
    first, venue = sessions[0], sessions[lineage_start]
    model_config = recipe.ModelConfig(**cfg_doc["model_config"])
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": record["run_id"], "model_id": record["model_id"], "seed": record["seed"],
        "purpose": cfg["purpose"], "epochs": cfg["epochs"], "status": record["status"],
        "history": transitions,
        "retry_of": record.get("retry_of"),
        "config_sha256": cfg_doc["config_sha256"], "register_sha256": cfg["protocol"]["register_sha256"],
        "dependencies": {k: {"status": v["status"], "decision": first["decisions"].get(k)}
                         for k, v in cfg["protocol"]["dependencies"].items()},
        "recipe": {"as_dict_sha256": recipe_sha256(cfg["recipe"]),
                   "compat_fingerprint": recipe.compat_fingerprint(model_config, recipe.PATCH.selected_size, recipe.PREPROCESSING)},
        "case_lists": cfg_doc["case_list_sha256"],
        "inputs_sha256": first["inputs_sha256"],
        "access_log": [a for s in sessions for a in s["access"]],
        "environment_sha256": sha256_file(run_dir / "environment.json"),
        "venue": {"provider": venue["provider"], **venue["gpu"]},
        "checkpoint_manifest_sha256": sha256_file(ck_manifest),
        "final_checkpoint": {"file": final["file"], "sha256": final["sha256"], "epoch": int(final["epoch"]),
                             "global_step": int(final["global_step"]), "compat_fingerprint": final["compat_fingerprint"]},
        "git_commit": first["git_commit"],
        "git_clean": all(s["git_clean"] for s in sessions) and len({s["git_commit"] for s in sessions}) == 1,
        "started_at": first["at"],
        "ended_at": transitions[-1]["at"] if record["status"] in FINAL_STATUSES and transitions else None,
        "resumes": [{"at": e["at"], "checkpoint_sha256": e["checkpoint_sha256"], "global_step": e["global_step"],
                     "gpu_name": sessions[paired[k]]["gpu"]["gpu_name"]} for k, e in enumerate(resumes)],
        "losses_finite": losses_finite(run_dir / "epochs.csv", validation_configured=validation_configured, through_epoch=int(final["epoch"])),
        "validation_configured": validation_configured,
    }


# -- the schema subset this module uses, checked without third-party packages --------------------------------------

_TYPES = {"string": str, "integer": int, "boolean": bool, "object": dict, "array": list, "null": type(None)}


def _check(value, schema: dict, root: dict, where: str, problems: list) -> None:
    if "$ref" in schema:
        schema = root["$defs"][schema["$ref"].split("/")[-1]]
    if "type" in schema:
        kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        ok = any(isinstance(value, _TYPES[k]) and not (k == "integer" and isinstance(value, bool)) for k in kinds)
        if not ok:
            problems.append(f"{where}: expected {'/'.join(kinds)}")
            return
    if "const" in schema and value != schema["const"]:
        problems.append(f"{where}: must be {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{where}: not one of {schema['enum']}")
    if isinstance(value, str):
        if "pattern" in schema and not re.search(schema["pattern"], value):
            problems.append(f"{where}: does not match {schema['pattern']}")
        if len(value) < schema.get("minLength", 0):
            problems.append(f"{where}: too short")
    if isinstance(value, int) and not isinstance(value, bool) and "minimum" in schema and value < schema["minimum"]:
        problems.append(f"{where}: below {schema['minimum']}")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                problems.append(f"{where}.{key}: missing")
        props = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in props:
                _check(item, props[key], root, f"{where}.{key}", problems)
            elif extra is False:
                problems.append(f"{where}.{key}: not allowed")
            elif isinstance(extra, dict):
                _check(item, extra, root, f"{where}.{key}", problems)
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            problems.append(f"{where}: fewer than {schema['minItems']} items")
        for i, item in enumerate(value):
            if "items" in schema:
                _check(item, schema["items"], root, f"{where}[{i}]", problems)


def validate(manifest: dict) -> list[str]:
    """Every way `manifest` departs from `run_manifest.schema.json` (an empty list when it conforms)."""
    schema = json.loads(SCHEMA_PATH.read_text())
    problems: list[str] = []
    _check(manifest, schema, schema, "manifest", problems)
    return problems


def write(run_dir, manifest: dict) -> Path:
    problems = validate(manifest)
    if problems:
        raise ManifestError("the run manifest does not match its schema: " + "; ".join(problems))
    path = Path(run_dir) / MANIFEST_NAME
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)
    return path
