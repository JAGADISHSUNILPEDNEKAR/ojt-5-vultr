"""`ml.train.run` for M2 and M3 (L-5): built only from the register's approved S10 settings. Synthetic data, fake trainer."""

import dataclasses
import json

import pytest

from ml.eval import protocol
from ml.train import run as entry
from ml.train import sampler as sm
from ml.train.sampler import DegradationAugmentation, UnresolvedDecision
from tests._fake_runs import fake_trainer
from tests._synthetic import synthetic_root, syn_locked  # noqa: F401
from tests.test_train_run import _argv, _lists, drawn  # noqa: F401

P_TEXT = "per training sample of M2 and M3, with probability 0.5 apply exactly one graded degradation (family among noise, ...)"


def _approve(monkeypatch, *, p_text=P_TEXT, q=3 / 32, rule="exclusive", seed_rule="sample_stream", approved=None):
    """A simulated register (tests only): the S10 settings recorded, and APPROVED unless left out of `approved`.

    It replaces entries of `protocol.PARAMS_BY_KEY` with approved copies, and adds the two keys REG-10 and the
    training-seed decision would add; `protocol.param` and `protocol.review_status` read that dictionary unchanged.
    """
    values = {"degradation_aug_probability": p_text, "m3_swap_contrast_absent_aug_probability": q,
              sm.COMBINATION_RULE_KEY: rule, sm.TRAINING_SEED_RULE_KEY: seed_rule}
    absent = {k for k, v in values.items() if v is None}  # since G1-M3 the real register holds every key: None now removes it
    values = {k: v for k, v in values.items() if v is not None}
    approved = set(values) if approved is None else set(approved)
    table = dict(protocol.PARAMS_BY_KEY)
    for key in absent:
        if key in (sm.COMBINATION_RULE_KEY, sm.TRAINING_SEED_RULE_KEY):
            table.pop(key, None)
        else:
            table[key] = dataclasses.replace(table[key], value=None, status=protocol.STATUS_OPEN)
    for key, value in values.items():
        status = protocol.STATUS_APPROVED if key in approved else protocol.STATUS_PROPOSED_HERE
        if key in table:
            table[key] = dataclasses.replace(table[key], value=value, status=status)
        else:
            table[key] = protocol.ProtocolParam(key, value, status, "simulated in a test")
    monkeypatch.setattr(protocol, "PARAMS_BY_KEY", table)


# -- the settings, from the register -------------------------------------------------------------------------------

def test_from_protocol_reads_the_real_register_after_g1_m3():
    # OA-54 (p = 0.5), OA-55 (q = 3/32), OA-56 (C1, exclusive), OA-57 (sample_stream), entered under G1-M3
    assert DegradationAugmentation.from_protocol("M3") == DegradationAugmentation(0.5, 3 / 32, "exclusive", "sample_stream")
    assert DegradationAugmentation.from_protocol("M2") == DegradationAugmentation(0.5, None, None, "sample_stream")
    with pytest.raises(ValueError):
        DegradationAugmentation.from_protocol("M0")


def test_from_protocol_reads_exactly_the_registered_values(monkeypatch):
    _approve(monkeypatch)
    assert DegradationAugmentation.from_protocol("M3") == DegradationAugmentation(0.5, 3 / 32, "exclusive", "sample_stream")
    assert DegradationAugmentation.from_protocol("M2") == DegradationAugmentation(0.5, None, None, "sample_stream")


@pytest.mark.parametrize("change, message", [
    (dict(approved={"degradation_aug_probability", "m3_swap_contrast_absent_aug_probability", sm.COMBINATION_RULE_KEY}),
     "degradation_training_seed_rule is not approved"),
    (dict(rule=None), "degradation_combination_rule is not in the register"),
    (dict(seed_rule="fixed"), "not usable"),
    (dict(p_text="with probability 0.5 or probability 0.4"), "graded degradation probability not set"),
    (dict(p_text="no number here"), "graded degradation probability not set"),
    (dict(q=None), "M3 swap / contrast-absent probability not set"),
    (dict(q=1.5), "not usable"),
])
def test_from_protocol_refuses_anything_open_unapproved_or_unreadable(monkeypatch, change, message):
    _approve(monkeypatch, **change)
    with pytest.raises(UnresolvedDecision, match=message):
        DegradationAugmentation.from_protocol("M3")


# -- the run script --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("arm", ["M2", "M3"])
def test_the_run_script_refuses_m2_and_m3_when_a_setting_is_removed_and_names_it(synthetic_root, syn_locked, drawn, tmp_path, monkeypatch, capsys, arm):
    _approve(monkeypatch, seed_rule=None, rule=None)  # the two keys G1-M3 adds, taken away again
    assert entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path), arm=arm), locked=syn_locked) == 2
    err = capsys.readouterr().err
    assert "degradation_training_seed_rule is not in the register" in err
    assert ("degradation_combination_rule is not in the register (REG-10)" in err) == (arm == "M3")
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("arm, has_dropout", [("M2", False), ("M3", True)])
def test_once_registered_the_run_script_builds_the_arm_with_the_registered_settings(synthetic_root, syn_locked, drawn, tmp_path,
                                                                                    monkeypatch, arm, has_dropout):
    _approve(monkeypatch)
    seen = []

    def train(config, *, run_dir, train_dataset, val_dataset=None, device="cpu", num_workers=0, stop_after_epoch=None):
        seen.append({"config": config.degradation, "dataset": train_dataset.degradation, "dropout": train_dataset.dropout is not None,
                     "degrader": train_dataset.degrader is not None, "val_degradation": val_dataset.degradation,
                     "val_augment": val_dataset.augment})
        return fake_trainer("complete")(config, run_dir=run_dir, train_dataset=train_dataset, val_dataset=val_dataset)

    monkeypatch.setattr(entry.trainer, "train", train)
    assert entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path), arm=arm, seed="99"), locked=syn_locked) == 0
    expected = DegradationAugmentation.from_protocol(arm)
    assert seen == [{"config": expected, "dataset": expected, "dropout": has_dropout, "degrader": True,
                     "val_degradation": None, "val_augment": False}]
    config = json.loads((tmp_path / "run" / "config.json").read_text())
    assert config["config"]["degradation"] == {"graded_probability": 0.5, "swap_contrast_absent_probability": expected.swap_contrast_absent_probability,
                                               "combination_rule": expected.combination_rule, "training_seed_rule": "sample_stream"}


def test_the_m3_register_gate_has_no_blockers_after_g1_m3_but_a_reopened_level_blocks_it(monkeypatch):
    from ml.train.config import RunConfig
    m3 = DegradationAugmentation.from_protocol("M3")
    for seed in (0, 1, 2):
        assert RunConfig("M3", seed, "confirmatory", epochs=30, degradation=m3).blockers() == []
    table = dict(protocol.PARAMS_BY_KEY)
    table["ghosting_intensity"] = dataclasses.replace(table["ghosting_intensity"], status=protocol.STATUS_PROPOSED_HERE)
    monkeypatch.setattr(protocol, "PARAMS_BY_KEY", table)
    assert RunConfig("M3", 0, "confirmatory", epochs=30, degradation=m3).blockers() == ["ghosting_intensity is PROPOSED"]
