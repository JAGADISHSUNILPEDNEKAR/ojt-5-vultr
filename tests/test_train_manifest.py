"""The run manifest: its fields, its schema, the finite-loss check and the session record (synthetic runs, no training)."""

import csv
import json

import pytest

from ml.train import manifest
from tests._fake_runs import HASHES, fake_run
from tests._synthetic import synthetic_root, syn_locked  # noqa: F401

TIME_FIELDS = ("started_at", "ended_at", "resumes", "history", "access_log")


def test_the_recipe_hash_is_the_value_the_training_recipe_proposal_pins():
    # REG-6 proposes `training_recipe` with this SHA-256 of recipe.as_dict(); a recipe change must show up here
    assert manifest.recipe_sha256() == "d5afd0b2b16944fe744ef477099cce6ebc1edd1484779f49eba4c4a67fae5a6b"


def test_a_manifest_round_trips_and_matches_its_schema(synthetic_root, syn_locked, tmp_path):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    m = json.loads((run_dir / manifest.MANIFEST_NAME).read_text())
    assert manifest.validate(m) == []
    assert m == json.loads(json.dumps(manifest.build(run_dir, validation_configured=True)))  # rebuilding changes nothing
    assert m["ended_at"] == m["history"][-1]["at"]  # the completion time, not the time of writing
    assert m["final_checkpoint"]["file"] == final.name and m["final_checkpoint"]["epoch"] == m["epochs"] - 1
    assert m["case_lists"] == HASHES and m["losses_finite"] and m["validation_configured"]
    assert {e["source_mode"] for e in m["access_log"]} == {"training", "validation"}
    assert all(e["n_overlap_locked"] == 0 for e in m["access_log"])
    assert m["venue"]["gpu_name"] == "cpu" and m["venue"]["device_index"] == -1
    assert "BraTS2021_" not in json.dumps(m)  # hashes and counts, never case IDs


def test_the_schema_check_rejects_missing_extra_and_mistyped_fields(synthetic_root, syn_locked, tmp_path):
    run_dir, _ = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    m = json.loads((run_dir / manifest.MANIFEST_NAME).read_text())
    assert any("venue.gpu_name: missing" in p for p in manifest.validate({**m, "venue": {"provider": "x", "device_index": 0}}))
    assert any("note: not allowed" in p for p in manifest.validate({**m, "note": "x"}))
    assert any("losses_finite: expected boolean" in p for p in manifest.validate({**m, "losses_finite": "yes"}))
    overlap = [dict(m["access_log"][0], n_overlap_locked=1)]
    assert any("n_overlap_locked: must be 0" in p for p in manifest.validate({**m, "access_log": overlap}))
    with pytest.raises(manifest.ManifestError):
        manifest.write(run_dir, {**m, "note": "x"})


def test_the_bundled_schema_agrees_with_a_full_json_schema_validator(synthetic_root, syn_locked, tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    run_dir, _ = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    schema = json.loads(manifest.SCHEMA_PATH.read_text())
    jsonschema.Draft202012Validator(schema).validate(json.loads((run_dir / manifest.MANIFEST_NAME).read_text()))


def test_losses_finite_allows_validation_placeholders_only_without_validation(tmp_path):
    path = tmp_path / "epochs.csv"

    def write(train_loss, val_loss):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["train_loss", "train_ce", "train_dice_loss", "proxy_val_loss", "proxy_val_mean_soft_dice"])
            w.writeheader()
            w.writerow({"train_loss": train_loss, "train_ce": 0.5, "train_dice_loss": 0.5, "proxy_val_loss": val_loss, "proxy_val_mean_soft_dice": val_loss})

    write(1.0, float("nan"))  # the trainer writes NaN here when no validation set is given
    assert manifest.losses_finite(path, validation_configured=False)
    assert not manifest.losses_finite(path, validation_configured=True)
    write(float("nan"), 0.9)
    assert not manifest.losses_finite(path, validation_configured=False)
    write(float("inf"), 0.9)
    assert not manifest.losses_finite(path, validation_configured=True)


def test_an_unlogged_epoch_is_not_counted_as_finite(synthetic_root, syn_locked, tmp_path):
    # killed after a checkpoint was saved and before its epochs.csv row was written
    run_dir, _ = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    epochs = run_dir / "epochs.csv"
    epochs.write_text("".join(epochs.read_text().splitlines(keepends=True)[:-1]))
    assert manifest.build(run_dir, validation_configured=True)["losses_finite"] is False
    epochs.unlink()  # killed before the first row: building must not crash
    assert manifest.build(run_dir, validation_configured=True)["losses_finite"] is False


def test_a_resumed_run_has_the_same_manifest_as_an_uninterrupted_one_except_session_times(synthetic_root, syn_locked, tmp_path):
    a, _ = fake_run(tmp_path / "straight", synthetic_root, syn_locked)
    b, _ = fake_run(tmp_path / "resumed", synthetic_root, syn_locked, sessions=2)
    ma, mb = (json.loads((r / manifest.MANIFEST_NAME).read_text()) for r in (a, b))
    # checkpoints embed their save time (`saved_at`), so their hashes are time-derived too: weights, not file hashes,
    # are what a resumed run reproduces (tests/test_trainer.py compares the weights)
    time_derived = TIME_FIELDS + ("checkpoint_manifest_sha256", "final_checkpoint")
    assert {k: v for k, v in ma.items() if k not in time_derived} == {k: v for k, v in mb.items() if k not in time_derived}
    strip = lambda f: {k: v for k, v in f.items() if k != "sha256"}
    assert strip(ma["final_checkpoint"]) == strip(mb["final_checkpoint"])
    assert ma["resumes"] == [] and len(mb["resumes"]) == 1 and mb["resumes"][0]["gpu_name"] == "cpu"
    assert len(mb["access_log"]) == 2 * len(ma["access_log"])  # one guard decision per source per session


def test_each_session_records_its_own_gpu(synthetic_root, syn_locked, tmp_path):
    run_dir, _ = fake_run(tmp_path / "run", synthetic_root, syn_locked, sessions=2, gpu_names=("Tesla T4", "Tesla P100-PCIE-16GB"))
    m = json.loads((run_dir / manifest.MANIFEST_NAME).read_text())
    assert m["venue"]["gpu_name"] == "Tesla T4" and m["resumes"][0]["gpu_name"] == "Tesla P100-PCIE-16GB"


def test_a_session_that_did_not_change_the_run_leaves_no_line(synthetic_root, syn_locked, tmp_path):
    run_dir, _ = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    lines = (run_dir / manifest.SESSIONS_NAME).read_text()
    manifest.open_session(run_dir, {"at": "x"})  # e.g. a resume the trainer refused for a different configuration
    assert not manifest.settle_session(run_dir)
    assert (run_dir / manifest.SESSIONS_NAME).read_text() == lines and not (run_dir / manifest.PENDING_NAME).exists()


def test_a_session_killed_before_it_closed_still_counts(synthetic_root, syn_locked, tmp_path):
    run_dir, _ = fake_run(tmp_path / "run", synthetic_root, syn_locked, status="RUNNING")
    first = json.loads((run_dir / manifest.SESSIONS_NAME).read_text())
    manifest.open_session(run_dir, {**first, "session_id": "s2", "at": manifest._now(), "gpu": {"gpu_name": "Tesla P100-PCIE-16GB", "device_index": 0}})
    record_path = run_dir / "run_record.json"
    record = json.loads(record_path.read_text())  # the trainer resumes; then the session is killed (no settle)
    record["history"].append({"event": "resume", "checkpoint_sha256": "a" * 64, "epoch": 1, "global_step": 2, "at": manifest._now()})
    record_path.write_text(json.dumps(record))
    m = manifest.build(run_dir, validation_configured=True)
    assert [r["gpu_name"] for r in m["resumes"]] == ["Tesla P100-PCIE-16GB"] and len(m["access_log"]) == 4
    assert manifest.settle_session(run_dir)  # what the next session does first
    assert (run_dir / manifest.SESSIONS_NAME).read_text().count("\n") == 2
    assert manifest.build(run_dir, validation_configured=True)["resumes"] == m["resumes"]


def test_a_restart_before_any_checkpoint_is_the_venue(synthetic_root, syn_locked, tmp_path):
    # the first session was killed before it saved a checkpoint; the next one trained from scratch on another GPU
    run_dir, _ = fake_run(tmp_path / "run", synthetic_root, syn_locked, gpu_names=("Tesla T4",))
    path = run_dir / manifest.SESSIONS_NAME
    killed = {**json.loads(path.read_text()), "session_id": "s0", "at": "2026-01-01T00:00:00+00:00",
              "gpu": {"gpu_name": "Tesla P100-PCIE-16GB", "device_index": 0}}
    path.write_text(json.dumps(killed) + "\n" + path.read_text())
    m = manifest.build(run_dir, validation_configured=True)
    assert m["venue"]["gpu_name"] == "Tesla T4" and m["resumes"] == [] and m["started_at"] == killed["at"]
    assert len(m["access_log"]) == 4  # both sessions' guard decisions are kept


def test_a_kill_between_recording_and_closing_a_session_never_counts_it_twice(synthetic_root, syn_locked, tmp_path):
    run_dir, _ = fake_run(tmp_path / "run", synthetic_root, syn_locked, status="RUNNING")
    first = json.loads((run_dir / manifest.SESSIONS_NAME).read_text())
    second = {**first, "session_id": "s2", "at": manifest._now()}
    manifest.open_session(run_dir, second)
    record_path = run_dir / "run_record.json"
    record = json.loads(record_path.read_text())
    record["history"].append({"event": "resume", "checkpoint_sha256": "a" * 64, "epoch": 1, "global_step": 2, "at": manifest._now()})
    record_path.write_text(json.dumps(record))
    manifest._append_session(run_dir, second)  # settle_session's first step; killed before it removes the pending file
    assert len(manifest.build(run_dir, validation_configured=True)["access_log"]) == 4
    assert manifest.settle_session(run_dir)  # the next start
    assert [s["session_id"] for s in manifest.read_sessions(run_dir)] == [first["session_id"], "s2"]


def test_a_register_change_during_a_run_is_not_described(synthetic_root, syn_locked, tmp_path):
    run_dir, _ = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    path = run_dir / manifest.SESSIONS_NAME
    path.write_text(json.dumps({**json.loads(path.read_text()), "register_sha256": "f" * 64}) + "\n")
    with pytest.raises(manifest.ManifestError, match="register changed"):
        manifest.build(run_dir, validation_configured=True)


def test_no_manifest_is_built_before_a_saved_epoch(synthetic_root, syn_locked, tmp_path):
    run_dir, _ = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    (run_dir / "checkpoints" / "manifest.csv").unlink()
    with pytest.raises(manifest.ManifestError, match="no saved epoch"):
        manifest.build(run_dir, validation_configured=True)
