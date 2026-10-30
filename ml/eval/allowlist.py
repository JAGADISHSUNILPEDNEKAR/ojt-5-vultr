"""The confirmatory checkpoint allowlist (plan step R2; RRD MR-12, RP-05; prereg §11).

A checkpoint may be used for confirmatory evaluation only if `confirmatory_checkpoint` accepts it. Its bytes must
re-hash to the final epoch, at the approved epoch budget, of a COMPLETED and never-invalidated confirmatory run of a
planned arm and seed. Its run directory must be self-consistent: `config.json` re-hashes to the hash its run record
and manifest carry. Its run manifest (`ml.train.manifest`) must show all of:

- the recipe's weights;
- finite losses, with validation configured;
- the drawn case lists, input files whose table is the training subset's (`ml.eval.subset`, CODE-4), and no
  request overlapping the locked list;
- one GPU throughout;
- every dependency APPROVED;
- a clean tree and an intact environment lock.

Missing or malformed metadata is a refusal, never a pass.

`load_confirmatory_model` is the only way to obtain a model that `ml.eval.evaluate` accepts for a confirmatory
evaluation. It registers the model with a fingerprint of its weights, and `verified_checkpoint` refuses a model
whose weights have changed since. Five known non-protocol checkpoint files (four hashes),
and an unprovenanced earlier version of models/best_model.pth in git history (CODE-4), are also refused by hash.
None of them is deleted or modified. Like the access guard, this guards against mistakes, not deliberate code
changes.
"""

from __future__ import annotations

import hashlib
import json
import weakref
from pathlib import Path

from ml.eval import subset
from ml.train import manifest, recipe
from ml.train.checkpoints import load_checkpoint, read_manifest, sha256_file
from ml.train.config import PLANNED_SEEDS
from ml.train.runtime import config_sha256

CONFIRMATORY_ARMS = ("M0", "M1", "M3")
DENYLIST = {
    "bba425f88b6312df2a003fc9b620f4efa016cd923b273ae7fcb2fba32b4f9fbf": "the legacy epoch-28 checkpoint (prereg §2; not M0)",
    "d76e9365aea31d72948a13fe09ad021a4ef50d92c679ac871db67045b58f537e": "an unrecorded full-state checkpoint",
    "be9a774516e38525e4cecdd73d82e61b338af907c0ad27a66700edabeb3ed2f5": "an unrecorded full-state checkpoint (three copies)",
    "7fa1d9b5504be1a589b52339f93da46fc518a72cebfa50f53389d302192f7589": "the Kaggle export's weights",
    "daebd45d19f8a54d2849ebccc1d1a9974476d2d8b9196aede3f461c5cb106fcf": "an unprovenanced earlier models/best_model.pth (git history)",
}
_LOADED = weakref.WeakKeyDictionary()  # model -> (checkpoint SHA-256, weights fingerprint when loaded)


class CheckpointRefused(PermissionError):
    """A checkpoint is not allowed for confirmatory evaluation."""


def _drawn_hashes() -> dict:
    from ml.train.trainer import CASE_LISTS_MANIFEST

    lists = json.loads(CASE_LISTS_MANIFEST.read_text())["lists"]
    return {"training": lists["training"]["sha256"], "validation": lists["validation"]["sha256"]}


def confirmatory_checkpoint(path, run_dir, *, model_config: recipe.ModelConfig = recipe.MODEL) -> str:
    """The checkpoint's SHA-256, if it may be used for confirmatory evaluation; otherwise `CheckpointRefused`."""
    path = Path(path)
    try:
        return _check(path, Path(run_dir), model_config)
    except CheckpointRefused:
        raise
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OSError) as exc:
        raise CheckpointRefused(f"{path.name}: the run's metadata is missing or malformed ({type(exc).__name__})") from None


def _check(path: Path, run_dir: Path, model_config: recipe.ModelConfig) -> str:
    def refuse(reason: str):
        raise CheckpointRefused(f"{path.name}: {reason}")

    if not path.is_file():
        refuse("no such file")
    digest = sha256_file(path)
    if digest in DENYLIST:
        refuse(f"{DENYLIST[digest]} is never confirmatory")
    try:
        m = json.loads((run_dir / manifest.MANIFEST_NAME).read_text())
        record = json.loads((run_dir / "run_record.json").read_text())
        cfg_doc = json.loads((run_dir / "config.json").read_text())
    except (OSError, ValueError):
        refuse("the run has no readable run manifest, run record or config")
    problems = manifest.validate(m)
    if problems:
        refuse("the run manifest does not match its schema: " + "; ".join(problems[:3]))
    cfg = cfg_doc["config"]
    if not (config_sha256(cfg) == cfg_doc["config_sha256"] == record["config_sha256"] == m["config_sha256"]):
        refuse("its config.json does not re-hash to the configuration its run record and manifest name")
    if (record["run_id"], record["model_id"], record["seed"]) != (m["run_id"], m["model_id"], m["seed"]):
        refuse("its run record and run manifest describe different runs")
    if m["purpose"] != "confirmatory" or cfg["purpose"] != "confirmatory":
        refuse(f"the run is {m['purpose']}, not confirmatory")
    transitions = [h for h in record["history"] if "to" in h]
    if record["status"] != "COMPLETED" or m["status"] != "COMPLETED" or not transitions or transitions[-1]["to"] != "COMPLETED":
        refuse(f"the run is {record['status']}, not COMPLETED")
    if any(h["to"] == "INVALIDATED" for h in transitions):
        refuse("the run was invalidated")
    if m["model_id"] not in CONFIRMATORY_ARMS or m["seed"] not in PLANNED_SEEDS[m["model_id"]]:
        refuse(f"{m['model_id']} seed {m['seed']} is not a planned confirmatory arm and seed")
    budget = cfg["protocol"]["dependencies"]["epoch_budget"]["value"]
    if isinstance(budget, bool) or not isinstance(budget, int) or m["epochs"] != budget or cfg["epochs"] != budget:
        refuse(f"it trained for {m['epochs']} epochs, not the approved epoch budget ({budget})")
    final = m["final_checkpoint"]
    if final["sha256"] != digest or final["file"] != path.name:
        refuse("it is not the run's final checkpoint, or its bytes changed")
    if final["epoch"] != m["epochs"] - 1:
        refuse(f"epoch {final['epoch']} is not the final epoch {m['epochs'] - 1} of the fixed budget (S6)")
    ck_manifest = run_dir / "checkpoints" / "manifest.csv"
    if not ck_manifest.is_file() or sha256_file(ck_manifest) != m["checkpoint_manifest_sha256"]:
        refuse("the checkpoint manifest is missing or changed")
    if not any(r["sha256"] == digest and r["file"] == path.name and int(r["epoch"]) == final["epoch"] for r in read_manifest(ck_manifest)):
        refuse("it is not in the checkpoint manifest at the final epoch")
    expected = recipe.compat_fingerprint(model_config, recipe.PATCH.selected_size, recipe.PREPROCESSING)
    if final["compat_fingerprint"] != expected or m["recipe"]["compat_fingerprint"] != expected:
        refuse("it was trained for different weights than the recipe's")
    if not m["validation_configured"] or not m["losses_finite"] or not manifest.losses_finite(
            run_dir / "epochs.csv", validation_configured=True, through_epoch=final["epoch"]):
        refuse("its losses are not all finite or not all logged, or validation was not configured")
    drawn = _drawn_hashes()
    if m["case_lists"] != drawn:
        refuse("its case lists are not the drawn lists")
    try:
        reference = subset.require_reference()
    except subset.SubsetRefused as exc:
        refuse(str(exc))
    if m["inputs_sha256"] != reference.table_sha256:
        refuse("its input files are not the training subset's (docs/research/training_subset.json)")
    for entry in m["access_log"]:
        if entry["n_overlap_locked"] != 0 or entry["decision"] != "allowed_disjoint":
            refuse("a guard decision of the run overlapped the locked list or was not allowed as disjoint")
        if entry["source_mode"] in drawn and entry["request_sha256"] != drawn[entry["source_mode"]]:
            refuse(f"its {entry['source_mode']} requests were not the drawn {entry['source_mode']} list")
    if {e["source_mode"] for e in m["access_log"]} != {"training", "validation"}:
        refuse("its access log lacks a training or a validation decision")
    if any(r["gpu_name"] != m["venue"]["gpu_name"] for r in m["resumes"]):
        refuse("it was trained on more than one GPU type")
    open_ = sorted(k for k, v in m["dependencies"].items() if v["status"] != "APPROVED")
    if open_:
        refuse(f"{len(open_)} dependencies were not APPROVED when it trained: {open_}")
    if not m["git_clean"]:
        refuse("it was trained from a modified tree, or across commits")
    env = run_dir / "environment.json"
    if not env.is_file() or sha256_file(env) != m["environment_sha256"]:
        refuse("the environment lock is missing or changed")
    return digest


def weights_fingerprint(model) -> str:
    """SHA-256 over the model's parameters and buffers, by name, wherever the model lives."""
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(tensor.detach().to("cpu").contiguous().numpy().tobytes())
    return h.hexdigest()


def load_confirmatory_model(path, run_dir, *, model_config: recipe.ModelConfig = recipe.MODEL, device: str = "cpu"):
    """The allowed checkpoint's model, in eval mode and registered for confirmatory evaluation. Returns (model, SHA-256)."""
    from ml.train.model import UNet3D

    digest = confirmatory_checkpoint(path, run_dir, model_config=model_config)
    model = UNet3D(model_config)
    meta = load_checkpoint(Path(path), manifest_path=Path(run_dir) / "checkpoints" / "manifest.csv", model=model, model_config=model_config)
    if meta["sha256"] != digest:
        raise CheckpointRefused(f"{Path(path).name}: changed while it was being loaded")
    model.to(device).eval()
    _LOADED[model] = (digest, weights_fingerprint(model))
    return model, digest


def verified_checkpoint(model) -> str:
    """The SHA-256 of the allowed checkpoint `model` was loaded from, if it is unchanged and in eval mode."""
    try:
        digest, fingerprint = _LOADED[model]
    except (KeyError, TypeError):
        raise CheckpointRefused("the model was not loaded through the confirmatory checkpoint allowlist "
                                "(ml.eval.allowlist.load_confirmatory_model)") from None
    if model.training:
        raise CheckpointRefused("the allowlisted model is in training mode")
    if weights_fingerprint(model) != fingerprint:
        raise CheckpointRefused("the allowlisted model's weights changed after it was loaded")
    return digest
