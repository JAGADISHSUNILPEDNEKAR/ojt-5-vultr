"""Loss, schedule, seeding, checkpoints, sequence dropout and run configurations (synthetic only)."""

import math
import pickle

import numpy as np
import pytest
import torch

from ml.eval import protocol
from ml.eval.runs import RunRecord
from ml.train import checkpoints as ck
from ml.train import config as rc
from ml.train import loss, optim, runtime
from ml.train.model import UNet3D
from ml.train.recipe import ModelConfig
from ml.train.sampler import DegradationAugmentation, SequenceDropout, UnresolvedDecision

TINY = ModelConfig(base_channels=2, max_channels=4, num_stages=2)


# -- loss and schedule ---------------------------------------------------------------

def test_compound_loss_on_hand_computable_cases():
    targets = torch.zeros(1, 4, 4, 4, dtype=torch.long)
    targets[0, :2] = 3
    perfect = torch.nn.functional.one_hot(targets, 4).permute(0, 4, 1, 2, 3).float() * 50.0
    total, parts = loss.CompoundLoss(4)(perfect, targets)
    assert parts["ce"] < 1e-6 and total.item() < 1e-6  # classes 1, 2 absent from both: their Dice is eps/eps = 1, loss 0
    uniform = torch.zeros(1, 4, 4, 4, 4)
    background = torch.zeros(1, 4, 4, 4, dtype=torch.long)
    total, parts = loss.CompoundLoss(4)(uniform, background)
    assert parts["ce"] == pytest.approx(math.log(4), abs=1e-6) and parts["dice"] == pytest.approx(1.0, abs=1e-4)


def test_polynomial_schedule_and_its_required_epoch_budget():
    assert optim.polynomial_lr_factor(0, 10, 0.9) == 1.0
    assert optim.polynomial_lr_factor(9, 10, 0.9) == pytest.approx(0.1 ** 0.9)
    assert optim.polynomial_lr_factor(15, 10, 0.9) == pytest.approx(0.1 ** 0.9)  # clamped, never 0
    opt = optim.build_optimizer(UNet3D(TINY))
    assert opt.defaults["lr"] == 1e-4 and opt.defaults["weight_decay"] == 1e-5
    for bad in (None, 0, True, 2.5):
        with pytest.raises(ValueError, match="epoch budget"):
            optim.build_lr_scheduler(opt, epochs=bad)


# -- seeding, hashes, environment -----------------------------------------------------

def test_seeding_is_reproducible_and_worker_streams_follow_the_register_rule():
    runtime.seed_everything(7)
    a = (torch.rand(3), np.random.rand(3))
    runtime.seed_everything(7)
    b = (torch.rand(3), np.random.rand(3))
    assert torch.equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert protocol.param("worker_seeding") == "seed + 1000 x epoch + worker_id"
    assert runtime.worker_seed(5, 2, 3) == 5 + 2000 + 3
    assert len({runtime.worker_seed(0, e, w) for e in range(30) for w in range(4)}) == 120  # no stream repeats
    pickle.dumps(runtime.worker_init_fn(0, 1))  # usable by DataLoader worker processes


def test_config_hash_is_canonical_and_environment_lock_is_complete():
    assert runtime.config_sha256({"a": 1, "b": [2, 3]}) == runtime.config_sha256({"b": [2, 3], "a": 1})
    lock = runtime.environment_lock()
    names = {p.split("==")[0] for p in lock["packages"]}
    assert {"torch", "numpy", "scipy"} <= names and lock["torch"] == torch.__version__
    assert lock["packages_sha256"] == runtime.environment_lock()["packages_sha256"]


# -- checkpoints -------------------------------------------------------------------

def _train_state():
    net = UNet3D(TINY)
    opt = optim.build_optimizer(net)
    sched = optim.build_lr_scheduler(opt, epochs=5)
    net(torch.randn(1, 4, 8, 8, 8)).sum().backward()
    opt.step()
    sched.step()
    return net, opt, sched


def test_checkpoint_round_trip_restores_weights_optimiser_scheduler_and_rng(tmp_path):
    torch.manual_seed(1)
    net, opt, sched = _train_state()
    manifest = tmp_path / "manifest.csv"
    row = ck.save_checkpoint(tmp_path / "e1.pt", run_id="dev-M0-s0", manifest_path=manifest, model=net, optimizer=opt,
                             scheduler=sched, scaler=None, epoch=1, global_step=4, model_config=TINY, loader_state={"position": 12})
    expected_next = torch.rand(2)
    assert row["sha256"] == ck.sha256_file(tmp_path / "e1.pt") and ck.read_manifest(manifest)[0]["sha256"] == row["sha256"]
    fresh = UNet3D(TINY)
    fresh_opt = optim.build_optimizer(fresh)
    fresh_sched = optim.build_lr_scheduler(fresh_opt, epochs=5)
    torch.manual_seed(99)
    meta = ck.load_checkpoint(tmp_path / "e1.pt", manifest_path=manifest, model=fresh, optimizer=fresh_opt,
                              scheduler=fresh_sched, model_config=TINY, restore_rng=True)
    assert torch.equal(torch.rand(2), expected_next)  # RNG resumes exactly where it was saved
    assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), fresh.state_dict().values()))
    assert fresh_sched.last_epoch == sched.last_epoch and fresh_opt.state_dict()["state"].keys() == opt.state_dict()["state"].keys()
    assert (meta["epoch"], meta["global_step"], meta["loader_state"]) == (1, 4, {"position": 12})


def test_checkpoints_are_refused_when_unlisted_changed_or_built_for_other_weights(tmp_path):
    net, opt, sched = _train_state()
    manifest = tmp_path / "manifest.csv"
    path = tmp_path / "e1.pt"
    ck.save_checkpoint(path, run_id="r", manifest_path=manifest, model=net, optimizer=opt, scheduler=sched, scaler=None,
                       epoch=1, global_step=1, model_config=TINY)
    other = ModelConfig(base_channels=2, max_channels=4, num_stages=2, negative_slope=0.02)
    with pytest.raises(ck.CheckpointError, match="different weights"):
        ck.load_checkpoint(path, manifest_path=manifest, model=UNet3D(other), model_config=other)
    with pytest.raises(ck.CheckpointError, match="not in the checkpoint manifest"):
        ck.load_checkpoint(path, manifest_path=tmp_path / "empty.csv", model=UNet3D(TINY), model_config=TINY)
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(ck.CheckpointError, match="changed after it was saved"):
        ck.load_checkpoint(path, manifest_path=manifest, model=UNet3D(TINY), model_config=TINY)


def test_resumes_are_recorded_in_the_run_history():
    record = RunRecord("dev-M0-s0", "M0", 0, "cfg", {})
    ck.record_resume(record, checkpoint_sha256="ab" * 32, epoch=3, global_step=40, when="2026-10-17T00:00:00+00:00")
    assert record.as_dict()["history"][-1] == {"event": "resume", "checkpoint_sha256": "ab" * 32, "epoch": 3,
                                               "global_step": 40, "at": "2026-10-17T00:00:00+00:00"}


# -- sequence dropout (S4, approved) and degradation augmentation (S10, open) --------

def test_sequence_dropout_uses_the_approved_rate_and_never_drops_all_four():
    drop = SequenceDropout.from_protocol()
    assert drop.p == 0.2
    rng = np.random.default_rng(0)
    keeps = np.array([drop.sample(rng) for _ in range(40_000)])
    assert keeps.any(axis=1).all()
    expected = (0.2 - 0.2 ** 4) / (1 - 0.2 ** 4)  # per-sequence drop rate after redrawing all-four draws
    assert (~keeps).mean() == pytest.approx(expected, abs=0.005)
    patch = np.ones((4, 2, 2, 2), np.float32)
    keep = np.array([True, False, True, False])
    out = SequenceDropout.apply(patch, keep)
    assert out[[1, 3]].sum() == 0 and out[[0, 2]].min() == 1 and patch.min() == 1  # copy, not in place
    assert SequenceDropout.apply(torch.ones(4, 2, 2, 2), keep)[[1, 3]].sum() == 0
    with pytest.raises(ValueError):
        SequenceDropout(1.0)


def test_degradation_augmentation_is_blocked_until_every_setting_is_given():
    open_ = DegradationAugmentation()
    assert open_.blockers("M0") == [] and open_.blockers("M1") == []
    assert any("graded degradation probability not set" in b for b in open_.blockers("M2"))  # S10 is registered (G1-M3); the setting is not
    m3 = open_.blockers("M3")
    assert any("swap / contrast-absent probability not set" in b for b in m3) and any("combine" in b for b in m3)
    with pytest.raises(UnresolvedDecision):
        DegradationAugmentation(graded_probability=0.5).require_resolved("M2")  # value given, training seed rule not given


# -- run configuration -------------------------------------------------------------

def test_confirmatory_runs_are_refused_while_their_decisions_are_open():
    m0 = rc.RunConfig("M0", 0, "confirmatory")
    blockers = m0.blockers()
    assert not any(b.startswith("epoch_budget is") for b in blockers) and "epochs not set (epoch_budget, D2)" in blockers  # REG-1
    assert not any(b.startswith(("test_access_control", "training_seeds")) for b in blockers)  # REG-4, REG-2
    with pytest.raises(rc.ConfirmatoryBlocked, match="epoch_budget"):
        m0.require_confirmatory_ready()
    rc.RunConfig("M0", 0, "development", epochs=2).require_confirmatory_ready()  # development runs are allowed
    assert any("S10" in b for b in rc.RunConfig("M3", 0, "confirmatory", epochs=30).blockers())
    assert "seed 1 is not a planned seed for M1 (0,)" in rc.RunConfig("M1", 1, "confirmatory").blockers()
    assert not any("sequence_dropout" in b for b in rc.RunConfig("M1", 0, "confirmatory").blockers())  # S4 approved


def test_run_config_hash_records_protocol_state_and_changes_with_the_run():
    a = rc.RunConfig("M1", 0, "development", epochs=3)
    d = a.as_dict()
    assert d["protocol"]["register_sha256"] == protocol.register_sha256()
    assert d["protocol"]["dependencies"]["sequence_dropout_p"] == {"status": "APPROVED", "value": 0.2}
    assert d["recipe"]["optim"]["learning_rate"] == 1e-4
    assert a.sha256() == rc.RunConfig("M1", 0, "development", epochs=3).sha256() != rc.RunConfig("M1", 0, "development", epochs=4).sha256()
    for bad in (dict(arm="M9", seed=0, purpose="development"), dict(arm="M0", seed=0, purpose="final"),
                dict(arm="M0", seed=0, purpose="development", epochs=0)):
        with pytest.raises(ValueError):
            rc.RunConfig(**bad)
