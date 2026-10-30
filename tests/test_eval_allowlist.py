"""The confirmatory checkpoint allowlist and its use by confirmatory evaluation (synthetic runs, no training)."""

import json
import shutil

import pytest
import torch

from ml.eval import allowlist, subset
from ml.eval import evaluate as ev
from ml.train.config import ARMS, RunConfig
from ml.train.data import GuardedCaseSource
from ml.train.model import UNet3D
from ml.train.runtime import config_sha256
from tests._fake_runs import HASHES, TINY, fake_run
from tests._synthetic import SYN_TRAIN, SYN_VAL, file_table, synthetic_root, syn_locked, write_subset_reference  # noqa: F401


@pytest.fixture
def drawn(monkeypatch, synthetic_root, tmp_path):
    """The synthetic lists play the drawn lists, and the synthetic cases the training subset (CODE-4)."""
    monkeypatch.setattr(allowlist, "_drawn_hashes", lambda: HASHES)
    reference = write_subset_reference(tmp_path / "training_subset.json", file_table(synthetic_root, SYN_TRAIN + SYN_VAL))
    monkeypatch.setattr(subset, "TRAINING_SUBSET_PATH", reference)


def _refused(path, run_dir, match):
    with pytest.raises(allowlist.CheckpointRefused, match=match):
        allowlist.confirmatory_checkpoint(path, run_dir, model_config=TINY)


def _edit_json(path, change):
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


def test_the_final_checkpoint_of_a_completed_confirmatory_run_is_accepted(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    assert allowlist.confirmatory_checkpoint(final, run_dir, model_config=TINY) == allowlist.sha256_file(final)


def test_a_non_final_epoch_is_refused(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, _ = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    _refused(run_dir / "checkpoints" / "epoch_0000.pt", run_dir, "not the run's final checkpoint")


def test_a_changed_byte_is_refused(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    data = bytearray(final.read_bytes())
    data[-1] ^= 0xFF
    final.write_bytes(bytes(data))
    _refused(final, run_dir, "not the run's final checkpoint, or its bytes changed")


def test_a_development_run_is_refused(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked, purpose="development")
    _refused(final, run_dir, "development, not confirmatory")


def test_an_invalidated_run_is_refused(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked, status="INVALIDATED")
    _refused(final, run_dir, "INVALIDATED, not COMPLETED")


def test_an_invalidation_hidden_by_an_edited_status_is_refused(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked, status="INVALIDATED")
    _edit_json(run_dir / "run_record.json", lambda r: r.update(status="COMPLETED"))
    _edit_json(run_dir / "run_manifest.json", lambda m: m.update(status="COMPLETED"))
    _refused(final, run_dir, "not COMPLETED|invalidated")


def test_a_denylisted_checkpoint_is_refused_by_hash(synthetic_root, syn_locked, drawn, tmp_path, monkeypatch):
    assert {"bba425f88b6312df2a003fc9b620f4efa016cd923b273ae7fcb2fba32b4f9fbf", "d76e9365aea31d72948a13fe09ad021a4ef50d92c679ac871db67045b58f537e",
            "be9a774516e38525e4cecdd73d82e61b338af907c0ad27a66700edabeb3ed2f5", "7fa1d9b5504be1a589b52339f93da46fc518a72cebfa50f53389d302192f7589",
            "daebd45d19f8a54d2849ebccc1d1a9974476d2d8b9196aede3f461c5cb106fcf"} == set(allowlist.DENYLIST)  # the last: CODE-4 (c)
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    monkeypatch.setitem(allowlist.DENYLIST, allowlist.sha256_file(final), "a test entry")
    _refused(final, run_dir, "never confirmatory")


def test_a_non_finite_loss_is_refused(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked, nan_loss=True)
    _refused(final, run_dir, "losses are not all finite")


def test_an_unlogged_epoch_is_refused(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    epochs = run_dir / "epochs.csv"
    epochs.write_text("".join(epochs.read_text().splitlines(keepends=True)[:-1]))  # the manifest predates the loss
    _refused(final, run_dir, "not all logged")


def test_a_run_on_two_gpu_types_is_refused(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked, sessions=2, gpu_names=("Tesla T4", "Tesla P100-PCIE-16GB"))
    _refused(final, run_dir, "more than one GPU type")


def test_open_dependencies_and_undrawn_lists_are_refused(synthetic_root, syn_locked, tmp_path, monkeypatch):
    run_dir, final = fake_run(tmp_path / "open", synthetic_root, syn_locked, approve=False)
    monkeypatch.setattr(allowlist, "_drawn_hashes", lambda: HASHES)
    _refused(final, run_dir, "not the approved epoch budget|dependencies were not APPROVED")
    other, final2 = fake_run(tmp_path / "approved", synthetic_root, syn_locked)
    monkeypatch.setattr(allowlist, "_drawn_hashes", lambda: {"training": "0" * 64, "validation": "1" * 64})
    _refused(final2, other, "not the drawn lists")


def test_a_run_shorter_than_the_approved_budget_is_refused(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked, epochs=2, budget=30)
    _refused(final, run_dir, r"trained for 2 epochs, not the approved epoch budget \(30\)")


def test_an_edited_config_is_refused(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked, approve=False)
    # editing the decisions' statuses by hand breaks the config's hash (since REG-4 none of M0's is open, so each is flipped)
    _edit_json(run_dir / "config.json", lambda d: [v.update(status="PROPOSED" if v.get("status") == "APPROVED" else "APPROVED")
                                                   for v in d["config"]["protocol"]["dependencies"].values()])
    _refused(final, run_dir, "does not re-hash")


@pytest.mark.parametrize("damage", ["manifest_json", "record_field", "manifest_field", "checkpoint_row"])
def test_missing_or_malformed_metadata_is_a_refusal_not_a_crash(synthetic_root, syn_locked, drawn, tmp_path, damage):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    if damage == "manifest_json":
        (run_dir / "run_manifest.json").write_text("{not json")
    elif damage == "record_field":
        _edit_json(run_dir / "run_record.json", lambda r: r.pop("status"))
    elif damage == "manifest_field":
        _edit_json(run_dir / "run_manifest.json", lambda m: m.pop("final_checkpoint"))
    else:
        path = run_dir / "checkpoints" / "manifest.csv"
        path.write_text(path.read_text().replace(",1,", ",one,"))
    with pytest.raises(allowlist.CheckpointRefused):
        allowlist.confirmatory_checkpoint(final, run_dir, model_config=TINY)


def test_a_checkpoint_outside_its_run_directory_is_refused(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _refused(shutil.copy(final, elsewhere / final.name), elsewhere, "no readable run manifest")


@pytest.mark.parametrize("arm", ARMS)
def test_a_config_re_hashes_after_its_json_round_trip(arm):
    # the allowlist re-hashes config.json; that is sound only if the trainer's JSON round trip keeps the hash
    cfg = RunConfig(arm, 0, "development", epochs=3)
    assert config_sha256(json.loads(json.dumps(cfg.as_dict(), default=str))) == cfg.sha256()


def _eval_setup(synthetic_root, syn_locked, tmp_path):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked)
    src = GuardedCaseSource(synthetic_root, SYN_VAL, mode="validation", purpose="test", log_path=tmp_path / "log.jsonl", locked=syn_locked)
    digest = allowlist.sha256_file(final)
    spec = ev.EvaluationSpec(cohort="validation", model_id="M0", seed=0, purpose="confirmatory", conditions=("clean",), checkpoint_sha256=digest)
    return run_dir, final, src, digest, spec


def test_confirmatory_evaluation_needs_a_model_loaded_through_the_allowlist(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, final, src, digest, spec = _eval_setup(synthetic_root, syn_locked, tmp_path)
    with pytest.raises(ev.ConfirmatoryEvaluationBlocked, match="not loaded through the confirmatory checkpoint allowlist"):
        ev.evaluate(src, UNet3D(TINY), spec, out_csv=tmp_path / "x.csv")  # a declared hash alone is not enough
    no_hash = ev.EvaluationSpec(cohort="validation", model_id="M0", seed=0, purpose="confirmatory", conditions=("clean",), checkpoint_sha256=None)
    with pytest.raises(ev.ConfirmatoryEvaluationBlocked, match="not loaded through the confirmatory checkpoint allowlist"):
        ev.evaluate(src, UNet3D(TINY), no_hash, out_csv=tmp_path / "x.csv")  # nor is a missing hash on both sides
    stamped = UNet3D(TINY)
    stamped.confirmatory_checkpoint_sha256 = digest  # an attribute that merely looks right is not enough either
    with pytest.raises(ev.ConfirmatoryEvaluationBlocked, match="not loaded through the confirmatory checkpoint allowlist"):
        ev.evaluate(src, stamped, spec, out_csv=tmp_path / "x.csv")
    model, sha = allowlist.load_confirmatory_model(final, run_dir, model_config=TINY)
    assert sha == digest and allowlist.verified_checkpoint(model) == digest
    with pytest.raises(ev.ConfirmatoryEvaluationBlocked, match="not the allowlisted checkpoint"):
        ev.evaluate(src, model, no_hash, out_csv=tmp_path / "x.csv")
    with pytest.raises(ev.ConfirmatoryEvaluationBlocked) as blocked:  # still refused: the protocol is not frozen
        ev.evaluate(src, model, spec, out_csv=tmp_path / "x.csv")
    assert "allowlist" not in str(blocked.value) and "not frozen" in str(blocked.value)
    reloaded = torch.load(final, map_location="cpu", weights_only=True)["model_state_dict"]
    assert all(torch.equal(reloaded[k], v) for k, v in model.state_dict().items())


def test_an_allowlisted_model_whose_weights_change_is_refused(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, final, src, _, spec = _eval_setup(synthetic_root, syn_locked, tmp_path)
    model, _ = allowlist.load_confirmatory_model(final, run_dir, model_config=TINY)
    model.load_state_dict(UNet3D(TINY).state_dict())  # e.g. another checkpoint loaded into the same object
    with pytest.raises(ev.ConfirmatoryEvaluationBlocked, match="weights changed after it was loaded"):
        ev.evaluate(src, model, spec, out_csv=tmp_path / "x.csv")


def test_an_allowlisted_model_in_training_mode_is_refused(synthetic_root, syn_locked, drawn, tmp_path):
    run_dir, final, src, _, spec = _eval_setup(synthetic_root, syn_locked, tmp_path)
    model, _ = allowlist.load_confirmatory_model(final, run_dir, model_config=TINY)
    model.train()
    with pytest.raises(ev.ConfirmatoryEvaluationBlocked, match="training mode"):
        ev.evaluate(src, model, spec, out_csv=tmp_path / "x.csv")
