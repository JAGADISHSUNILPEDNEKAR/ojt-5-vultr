"""Phase 24 Stage B — fit the locked model on the 298 training patients.

This is the last computation before the final test, and it reads **training
patients only**. There is no held-out data here: nothing is scored, nothing is
selected, nothing is tuned. The ROI, the epoch, the schedule, the threshold and
the seed policy all arrived from the completed Stage A cross-validation and the
pre-registration before this module existed, and they are imported from
:mod:`training.grade.final_test` rather than restated, so there is exactly one
definition of the lock in the repository.

Why this module exists at all
-----------------------------
``roi_v2.main`` offers stages ``a`` and ``c``. Stage C fits on train and then
scores the 99 development-validation patients in the same call, so it cannot be
used to prepare a model while validation is closed. ``final_test.main`` offers
``cache`` and ``evaluate``, and its fit is fused into
``final_test_evaluation`` alongside the single test-scoring pass. Neither
entry point can fit the locked model without also opening a held-out split.
This module is that missing train-only step, and it adds no capability beyond
it: it cannot reach ``val`` or ``test``, by construction (:func:`_load_train`).

What it guarantees
------------------
- Checkpoints are never overwritten. An existing artifact is **verified**
  against its recorded hash and contract, not silently replaced.
- Every field the Phase 24 audit requires is written next to the weights:
  commit, configuration hash, manifest hash, ROI, target and reached epoch,
  per-epoch training loss, checkpoint hash, architecture and preprocessing
  identifiers, cohort sizes, timestamp and environment.
- The locked ROI and epoch are re-derived from the 18 Stage A cells on disk
  (``final_test.verify_stage_a``) before a single weight is initialised, so a
  Stage B model can never be fitted against a lock the data no longer supports.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - CLI convenience
    sys.path.insert(0, str(REPO_ROOT))

from training.grade.cnn_data import (  # noqa: E402
    assert_no_compartment_channels,
    build_slice_table,
    channel_statistics,
    load_patient_index,
    load_split,
)
from training.grade.cnn_model import load_checkpoint, save_checkpoint  # noqa: E402
from training.grade.resolve_data import verify_manifest_unchanged  # noqa: E402
from training.grade import roi_v2  # noqa: E402
from training.grade.final_test import LOCK, verify_lock, verify_stage_a  # noqa: E402
from training.grade.roi_v2_cache import factor_directory_name  # noqa: E402

#: Stage B fits on this split and no other. This is a constant, not a
#: parameter: there is no CLI flag that can widen it.
TRAIN_ONLY = ("train",)

#: ``role`` recorded in each checkpoint contract, so a reader can tell these
#: apart from the Stage C checkpoints (fitted, then scored on validation) and
#: from anything the final-test step may later write.
ROLE = "stage_b_final_model"


class StageBError(RuntimeError):
    """Stage B cannot be run as locked."""


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configuration_hash() -> tuple[str, dict]:
    """A stable digest of every frozen knob this fit depends on."""
    config = {
        "architecture": "resnet18",
        "initialisation": "IMAGENET1K_V1",
        "trainable_scope": roi_v2.CONFIGURATION["trainable_scope"],
        "learning_rate": roi_v2.CONFIGURATION["learning_rate"],
        "optimizer": roi_v2.TRAINING["optimizer"],
        "betas": list(roi_v2.TRAINING["betas"]),
        "weight_decay": roi_v2.TRAINING["weight_decay"],
        "batch_size": roi_v2.TRAINING["batch_size"],
        "grad_clip_norm": roi_v2.TRAINING["grad_clip_norm"],
        "loss": roi_v2.TRAINING["loss"],
        "scheduler": roi_v2.TRAINING["scheduler"],
        "schedule_epochs": LOCK["schedule_epochs"],
        "final_epochs": LOCK["final_epochs"],
        "context_factor": LOCK["context_factor"],
        "threshold": LOCK["threshold"],
        "aggregation": LOCK["aggregation"],
        "in_channels": ["t1c", "flair", "t2", "mask"],
        "early_stopping": roi_v2.TRAINING["early_stopping"],
    }
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest(), config


def _load_train(manifest: pathlib.Path, factor_dir: pathlib.Path) -> dict:
    """The 298 training patients. The split is hard-coded; val and test cannot
    be requested from here."""
    records = load_patient_index(manifest, factor_dir, splits=TRAIN_ONLY)
    if len(records) != roi_v2.EXPECTED_TRAIN_PATIENTS:
        raise StageBError(
            f"{len(records)} training patients, expected "
            f"{roi_v2.EXPECTED_TRAIN_PATIENTS}; Stage B stops"
        )
    if any(r["dataset_split"] != "train" for r in records):
        raise StageBError("a non-training record reached the Stage B cohort")
    if any("_FU" in r["study_id"] for r in records):
        raise StageBError("a follow-up study reached the Stage B cohort")
    ids = [r["patient_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise StageBError("a duplicate patient reached the Stage B cohort")

    loaded = load_split(records)
    stacks = loaded["stacks"]
    for stack in list(stacks.values())[:5]:
        assert_no_compartment_channels(np.asarray(stack, dtype=np.float32))
    return {"records": records, "stacks": stacks, "loaded": loaded}


def verify_existing(
    path: pathlib.Path, record_path: pathlib.Path, seed: int, manifest_hash: str
) -> dict:
    """Confirm an artifact already on disk is the one its record describes.

    An existing checkpoint is never overwritten, so it has to be checked
    instead: the bytes must hash to what the record claims, and the contract
    travelling inside the weights must still be the locked one. A checkpoint
    that fails either test stops Stage B rather than being reused or replaced.
    """
    record = json.loads(record_path.read_text(encoding="utf-8"))
    actual = _sha256(path)
    if actual != record["checkpoint_sha256"]:
        raise StageBError(
            f"{path.name} is on disk but its SHA-256 {actual} does not match the "
            f"recorded {record['checkpoint_sha256']}; refusing to overwrite or "
            "trust it"
        )
    _, contract = load_checkpoint(path)
    expected = {
        "role": ROLE,
        "context_factor": LOCK["context_factor"],
        "seed": int(seed),
        "epochs": LOCK["final_epochs"],
        "manifest_sha256": manifest_hash,
    }
    mismatched = {
        k: (contract.get(k), v) for k, v in expected.items() if contract.get(k) != v
    }
    if mismatched:
        raise StageBError(
            f"{path.name} carries a contract that is not the lock: {mismatched}"
        )
    record["verified_utc"] = dt.datetime.now(dt.UTC).isoformat()
    record["verified"] = True
    record["refitted"] = False
    return record


def fit_one_seed(
    *,
    seed: int,
    data: dict,
    statistics: dict,
    device,
    out_dir: pathlib.Path,
    manifest_hash: str,
    provenance: dict,
    progress: bool = True,
) -> dict:
    """Fit one locked realisation and freeze it. Scores nothing."""
    factor_name = factor_directory_name(LOCK["context_factor"])
    checkpoint_dir = out_dir / "checkpoints"
    record_dir = out_dir / "stage_b"
    checkpoint = checkpoint_dir / f"stage_b_{factor_name}_seed{seed}.pth"
    record_path = record_dir / f"stage_b_{factor_name}_seed{seed}.json"

    if checkpoint.is_file():
        if not record_path.is_file():
            raise StageBError(
                f"{checkpoint} exists without its record {record_path}; refusing "
                "to overwrite an artifact that cannot be verified"
            )
        print(f"  seed {seed}: checkpoint exists — verifying, not refitting", flush=True)
        return verify_existing(checkpoint, record_path, seed, manifest_hash)

    config_hash, config = configuration_hash()
    train_table = build_slice_table(data["records"], data["stacks"])
    started = time.time()
    run = roi_v2.train_run(
        train_table=train_table,
        train_stacks=data["stacks"],
        eval_table=None,          # Stage B: nothing is held out and nothing is scored
        eval_stacks=None,
        statistics=statistics,
        device=device,
        seed=seed,
        epochs=LOCK["final_epochs"],
        schedule_epochs=LOCK["schedule_epochs"],
        progress=progress,
        tag=f"stage B cf={LOCK['context_factor']} s={seed} ",
    )
    wall = round(time.time() - started, 1)

    contract = save_checkpoint(
        run["model"],
        checkpoint,
        {
            "phase": LOCK["phase"],
            "role": ROLE,
            "context_factor": LOCK["context_factor"],
            "seed": int(seed),
            "epochs": LOCK["final_epochs"],
            "schedule_epochs": LOCK["schedule_epochs"],
            "configuration_sha256": config_hash,
            "manifest_sha256": manifest_hash,
            "fitted_on": f"{len(data['records'])} training patients, train split only",
            "evaluated_on": None,
        },
    )

    record = {
        "seed": int(seed),
        "git_commit": roi_v2._git_commit(),
        "configuration_sha256": config_hash,
        "configuration": config,
        "manifest_sha256": manifest_hash,
        "context_factor": LOCK["context_factor"],
        "target_epoch": LOCK["final_epochs"],
        "epochs_reached": run["epochs_run"],
        "schedule_epochs": LOCK["schedule_epochs"],
        "early_stopping": roi_v2.TRAINING["early_stopping"],
        "train_loss_per_epoch": [
            {k: e[k] for k in ("epoch", "train_loss", "learning_rate", "seconds")}
            for e in run["history"]
        ],
        "pos_weight": run["pos_weight"],
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "checkpoint_contract": contract,
        "model_architecture": "resnet18_4ch_imagenet1k_v1_conv1_bn1_layer4_fc",
        "preprocessing_id": (
            f"roi_v2_cf{LOCK['context_factor']}_volume_box_128_"
            "clip0.5-99.5_minmax_mask_unstandardised"
        ),
        "n_train_patients": len(data["records"]),
        "n_train_slices": len(train_table),
        "dropped_slices": data["loaded"]["dropped_slices"],
        "channel_statistics_sha256": hashlib.sha256(
            json.dumps(roi_v2._jsonable(statistics), sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "validation_used": False,
        "test_used": False,
        "scored_anything": False,
        "refitted": True,
        "device": str(device),
        "versions": roi_v2._versions(),
        "wall_seconds": wall,
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "provenance": provenance,
    }
    record_dir.mkdir(parents=True, exist_ok=True)
    record_path.write_text(
        json.dumps(roi_v2._jsonable(record), indent=2), encoding="utf-8"
    )
    del run
    print(
        f"  seed {seed}: wrote {checkpoint.name} "
        f"({record['checkpoint_sha256'][:16]}…, {wall}s)",
        flush=True,
    )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-root", required=True, type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    parser.add_argument(
        "--manifest", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.csv"
    )
    parser.add_argument(
        "--lock", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.lock.json"
    )
    parser.add_argument(
        "--lock-document",
        type=pathlib.Path,
        default=REPO_ROOT / "docs/grade_resnet18_roi_v2_final_model_lock.md",
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    manifest_hash = verify_manifest_unchanged(args.manifest, args.lock)
    if manifest_hash != LOCK["manifest_sha256"]:
        raise StageBError(
            f"manifest hash {manifest_hash} is not the locked "
            f"{LOCK['manifest_sha256']}; Stage B stops (§22)"
        )
    provenance = verify_lock(args.lock_document, args.manifest, args.lock)
    stage_a = verify_stage_a(args.out_dir)
    config_hash, _ = configuration_hash()
    device = roi_v2._device(args.device)

    print(f"phase            : {LOCK['phase']} STAGE B (train-only, scores nothing)")
    print(f"manifest hash    : {manifest_hash}")
    print(f"lock document    : {provenance['lock_document']}")
    print(f"configuration    : {config_hash}")
    print(f"context factor   : {LOCK['context_factor']} "
          f"(re-derived from Stage A: {stage_a['roi_decision']['selected_context_factor']})")
    print(f"final epochs     : {LOCK['final_epochs']} "
          f"(re-derived from Stage A: {stage_a['stage_b_epoch']['final_epochs']})")
    print(f"schedule T_max   : {LOCK['schedule_epochs']}")
    print(f"seeds            : {LOCK['seeds']}")
    print(f"device           : {device}", flush=True)

    factor_dir = args.cache_root / factor_directory_name(LOCK["context_factor"])
    data = _load_train(args.manifest, factor_dir)
    statistics = channel_statistics(data["stacks"], data["records"])
    print(f"cohort           : {len(data['records'])} training patients", flush=True)

    records = []
    for seed in LOCK["seeds"]:
        records.append(
            fit_one_seed(
                seed=seed, data=data, statistics=statistics, device=device,
                out_dir=args.out_dir, manifest_hash=manifest_hash,
                provenance=provenance,
            )
        )

    summary = {
        "phase": LOCK["phase"],
        "stage": "B",
        "lock": dict(LOCK),
        "configuration_sha256": config_hash,
        "manifest_sha256": manifest_hash,
        "git_commit": roi_v2._git_commit(),
        "stage_a_verification": {
            "selected_context_factor": stage_a["roi_decision"]["selected_context_factor"],
            "rule": stage_a["roi_decision"]["rule"],
            "stage_b_epoch": stage_a["stage_b_epoch"]["final_epochs"],
        },
        "seeds": [
            {
                "seed": r["seed"],
                "checkpoint_path": r["checkpoint_path"],
                "checkpoint_sha256": r["checkpoint_sha256"],
                "epochs_reached": r.get("epochs_reached"),
                "final_train_loss": (
                    r["train_loss_per_epoch"][-1]["train_loss"]
                    if r.get("train_loss_per_epoch") else None
                ),
            }
            for r in records
        ],
        "validation_used": False,
        "test_used": False,
        "test_cache_created": False,
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "versions": roi_v2._versions(),
        "device": str(device),
    }
    target = args.out_dir / "stage_b" / "stage_b_summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(roi_v2._jsonable(summary), indent=2), encoding="utf-8")
    print(f"\nwrote {target}")
    print("Stage B complete. No held-out split was read. The final test remains closed.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
