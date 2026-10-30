"""Training loop: outputs, timing, checkpoints, deterministic resume and the confirmatory gate (synthetic only)."""

import csv
import json
import math

import pytest
import torch

from ml.eval.runs import RunStatus
from ml.train import config as rc
from ml.train import data as d
from ml.train import trainer
from ml.train.checkpoints import read_manifest
from ml.train.recipe import ModelConfig
from tests._synthetic import SYN_TRAIN, SYN_VAL, synthetic_root, syn_locked  # noqa: F401

TINY = ModelConfig(base_channels=2, max_channels=4, num_stages=2)
PATCH = (16, 16, 16)


def _datasets(root, locked, log, arm="M0"):
    from ml.train.sampler import SequenceDropout

    train = d.PatchDataset(d.GuardedCaseSource(root, SYN_TRAIN, mode="development", purpose="test training", log_path=log, locked=locked),
                           augment=True, patch_size=PATCH, dropout=SequenceDropout(0.2) if arm == "M1" else None, arm=arm)
    val = d.PatchDataset(d.GuardedCaseSource(root, SYN_VAL, mode="validation", purpose="test monitoring", log_path=log, locked=locked),
                         augment=False, patch_size=PATCH)
    return train, val


def _run(run_dir, root, locked, log, epochs=2, **kw):
    train_ds, val_ds = _datasets(root, locked, log)
    cfg = rc.RunConfig("M0", 0, "development", epochs=epochs)
    return trainer.train(cfg, run_dir=run_dir, train_dataset=train_ds, val_dataset=val_ds, model_config=TINY, **kw)


def _final_weights(run_dir, epochs=2):
    payload = torch.load(run_dir / "checkpoints" / f"epoch_{epochs - 1:04d}.pt", map_location="cpu", weights_only=True)
    return payload["model_state_dict"]


def test_a_development_run_writes_config_environment_timing_checkpoints_and_history(synthetic_root, syn_locked, tmp_path):
    out = _run(tmp_path / "run", synthetic_root, syn_locked, tmp_path / "log.jsonl")
    run = tmp_path / "run"
    assert out["status"] == "COMPLETED" and out["final_checkpoint"].endswith("epoch_0001.pt")
    stored = json.loads((run / "config.json").read_text())
    assert stored["config_sha256"] == rc.RunConfig("M0", 0, "development", epochs=2).sha256()
    assert stored["config"]["protocol"]["dependencies"]["epoch_budget"]["status"] == "APPROVED"
    assert "packages" in json.loads((run / "environment.json").read_text())
    rows = list(csv.DictReader(open(run / "epochs.csv")))
    assert [r["epoch"] for r in rows] == ["0", "1"] and all(float(r["wall_time_s"]) > 0 for r in rows)
    assert float(rows[1]["lr"]) < float(rows[0]["lr"])  # polynomial decay
    assert all(math.isfinite(float(r["proxy_val_loss"])) for r in rows)  # monitoring only (S6)
    manifest = read_manifest(run / "checkpoints" / "manifest.csv")
    assert [m["epoch"] for m in manifest] == ["0", "1"] and manifest[1]["sha256"] == out["final_checkpoint_sha256"]
    record = json.loads((run / "run_record.json").read_text())
    assert record["status"] == "COMPLETED" and [h["to"] for h in record["history"]] == ["RUNNING", "COMPLETED"]


def test_an_interrupted_run_resumes_to_the_same_weights_as_an_uninterrupted_one(synthetic_root, syn_locked, tmp_path):
    log = tmp_path / "log.jsonl"
    _run(tmp_path / "straight", synthetic_root, syn_locked, log)
    stopped = _run(tmp_path / "resumed", synthetic_root, syn_locked, log, stop_after_epoch=0)
    assert stopped["status"] == "RUNNING" and stopped["stopped_after_epoch"] == 0
    _run(tmp_path / "resumed", synthetic_root, syn_locked, log)
    a, b = _final_weights(tmp_path / "straight"), _final_weights(tmp_path / "resumed")
    assert all(torch.equal(a[k], b[k]) for k in a)  # bit-identical after resume
    straight = list(csv.DictReader(open(tmp_path / "straight" / "epochs.csv")))
    resumed = list(csv.DictReader(open(tmp_path / "resumed" / "epochs.csv")))
    assert [r["train_loss"] for r in straight] == [r["train_loss"] for r in resumed]
    history = json.loads((tmp_path / "resumed" / "run_record.json").read_text())["history"]
    assert [h.get("event") for h in history].count("resume") == 1 and history[-1]["to"] == "COMPLETED"


def test_confirmatory_runs_are_refused_before_anything_is_written(synthetic_root, syn_locked, tmp_path):
    train_ds, val_ds = _datasets(synthetic_root, syn_locked, tmp_path / "log.jsonl")
    with pytest.raises(rc.ConfirmatoryBlocked, match=r"epochs 2 is not the approved epoch budget \(30\)"):  # REG-1
        trainer.train(rc.RunConfig("M0", 0, "confirmatory", epochs=2), run_dir=tmp_path / "run",
                      train_dataset=train_ds, val_dataset=val_ds, model_config=TINY)
    assert not (tmp_path / "run").exists()
    with pytest.raises(trainer.TrainingError, match="set epochs explicitly"):
        trainer.train(rc.RunConfig("M0", 0, "development"), run_dir=tmp_path / "run", train_dataset=train_ds, model_config=TINY)


def test_confirmatory_inputs_must_be_the_recipe_and_the_drawn_lists(synthetic_root, syn_locked, tmp_path):
    train_ds, val_ds = _datasets(synthetic_root, syn_locked, tmp_path / "log.jsonl")
    hashes = trainer._list_hashes(train_ds, val_ds)
    with pytest.raises(trainer.TrainingError) as err:
        trainer._check_confirmatory_inputs(rc.RunConfig("M0", 0, "confirmatory", epochs=2), train_ds, val_ds, TINY, hashes)
    message = str(err.value)
    assert "differs from the recipe" in message and "differ from the drawn training list" in message


def test_a_directory_cannot_be_reused_for_a_different_configuration_or_a_finished_run(synthetic_root, syn_locked, tmp_path):
    log = tmp_path / "log.jsonl"
    _run(tmp_path / "run", synthetic_root, syn_locked, log, epochs=2, stop_after_epoch=0)
    with pytest.raises(trainer.TrainingError, match="different configuration"):
        _run(tmp_path / "run", synthetic_root, syn_locked, log, epochs=3)
    _run(tmp_path / "run", synthetic_root, syn_locked, log, epochs=2)
    with pytest.raises(trainer.TrainingError, match="only a RUNNING run can resume"):
        _run(tmp_path / "run", synthetic_root, syn_locked, log, epochs=2)


def test_the_dataset_must_match_the_arm(synthetic_root, syn_locked, tmp_path):
    train_ds, _ = _datasets(synthetic_root, syn_locked, tmp_path / "log.jsonl", arm="M0")
    with pytest.raises(trainer.TrainingError, match="does not match arm M1"):
        trainer.train(rc.RunConfig("M1", 0, "development", epochs=1), run_dir=tmp_path / "run", train_dataset=train_ds, model_config=TINY)
