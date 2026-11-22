"""The training entry point (synthetic data, no training).

Its refusals each happen before any case file is read and before the run directory is written. Its session and
manifest handling is checked on every trainer outcome, with `trainer.train` replaced by a stand-in that writes what
the trainer writes and trains nothing.
"""

import csv
import json
import os
import re
import shutil
import subprocess

import pytest

from ml.eval.runs import AccessDenied
from ml.train import data as train_data
from ml.train import manifest
from ml.train import run as entry
from ml.train.config import RunConfig
from tests._fake_runs import HASHES, fake_trainer
from tests._synthetic import SYN_LOCKED, SYN_TRAIN, SYN_VAL, synthetic_root, syn_locked, write_case  # noqa: F401


def _lists(tmp_path, training=SYN_TRAIN, validation=SYN_VAL):
    d = tmp_path / "lists"
    d.mkdir()
    for name, ids in (("training", training), ("validation", validation)):
        with open(d / f"{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["case_id"])
            w.writerows([[i] for i in ids])
    return d


def _argv(tmp_path, root, lists, **overrides):
    args = {"arm": "M0", "seed": "0", "purpose": "development", "epochs": "1", "run-dir": str(tmp_path / "run"),
            "data-root": str(root), "case-lists": str(lists), **overrides}
    return [x for k, v in args.items() for x in (f"--{k}", v)]


@pytest.fixture
def drawn(monkeypatch):
    """The synthetic lists play the drawn lists; the tree is clean."""
    monkeypatch.setattr(entry, "_drawn_hashes", lambda: HASHES)
    monkeypatch.setattr(manifest, "git_state", lambda root: {"commit": "0123abc", "clean": True})


@pytest.fixture
def no_case_reads(monkeypatch):
    """Fails the test if any case file is hashed or opened as an image."""
    import nibabel

    def forbidden(*a, **k):
        raise AssertionError("a case file was read")

    monkeypatch.setattr(train_data, "_sha256", forbidden)
    monkeypatch.setattr(nibabel, "load", forbidden)


# -- refusals before anything is read or written ---------------------------------------------------------------------

def test_lists_that_are_not_the_drawn_lists_are_refused(synthetic_root, syn_locked, tmp_path, capsys):
    # no monkeypatching: the synthetic lists cannot hash to the real drawn lists
    assert entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path)), locked=syn_locked) == 2
    assert "not the drawn" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_a_data_root_reaching_any_other_case_is_refused_without_naming_it(synthetic_root, syn_locked, drawn, tmp_path, capsys):
    write_case(synthetic_root, SYN_LOCKED[0])  # a locked-list case present in the root
    assert entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path)), locked=syn_locked) == 2
    err = capsys.readouterr().err
    assert "1 entry outside the training and validation lists" in err and SYN_LOCKED[0] not in err
    assert not (tmp_path / "run").exists()


def test_a_data_root_with_any_other_entry_is_refused(synthetic_root, syn_locked, drawn, tmp_path, capsys):
    (synthetic_root / "notes.txt").write_text("x")  # not a case, but reachable
    assert entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path)), locked=syn_locked) == 2
    assert "1 entry outside" in capsys.readouterr().err


def test_a_link_to_another_cases_folder_is_refused(synthetic_root, syn_locked, drawn, tmp_path, capsys):
    hidden = tmp_path / "pool"
    write_case(hidden, SYN_LOCKED[0])
    shutil.rmtree(synthetic_root / SYN_VAL[0])
    os.symlink(hidden / SYN_LOCKED[0], synthetic_root / SYN_VAL[0], target_is_directory=True)  # an allowed name, another case
    assert entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path)), locked=syn_locked) == 2
    assert "point to a folder with another case's name" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_a_data_root_missing_listed_cases_is_refused(synthetic_root, syn_locked, drawn, tmp_path, capsys):
    shutil.rmtree(synthetic_root / SYN_VAL[0])
    assert entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path)), locked=syn_locked) == 2
    assert "lacks 1 of the 5" in capsys.readouterr().err


def test_a_confirmatory_run_needs_a_clean_tree(synthetic_root, syn_locked, drawn, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(manifest, "git_state", lambda root: {"commit": "0123abc", "clean": False})
    assert entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path), purpose="confirmatory"), locked=syn_locked) == 2
    assert "clean git tree" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_a_confirmatory_run_is_refused_while_its_decisions_are_open(synthetic_root, syn_locked, drawn, tmp_path, capsys):
    assert entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path), purpose="confirmatory"), locked=syn_locked) == 2
    assert "cannot run as confirmatory" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("budget, message", [(30, r"--epochs 1 is not the approved epoch budget \(30\)"),
                                              ("30 epochs", "not a single whole number")])
def test_a_confirmatory_run_must_train_for_the_approved_budget(synthetic_root, syn_locked, drawn, tmp_path, monkeypatch, capsys, budget, message):
    monkeypatch.setattr(RunConfig, "require_confirmatory_ready", lambda self: None)  # as if every decision were approved
    monkeypatch.setattr(entry, "_approved_epoch_budget", lambda: budget)
    assert entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path), purpose="confirmatory"), locked=syn_locked) == 2
    assert re.search(message, capsys.readouterr().err)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("arm", ["M2", "M3"])
def test_arms_with_degradation_augmentation_are_built_from_the_register(synthetic_root, syn_locked, drawn, tmp_path, monkeypatch, capsys, arm):
    # G1-M3 registered S10, S7 and B4: the run script no longer refuses M2 and M3 for them (fake trainer; development)
    monkeypatch.setattr(entry.trainer, "train", fake_trainer("complete"))
    assert entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path), arm=arm, seed="99"), locked=syn_locked) == 0
    assert "S10, S7 and B4" not in capsys.readouterr().err
    assert (tmp_path / "run" / "config.json").exists()


def test_a_run_outside_a_git_checkout_is_refused(synthetic_root, syn_locked, drawn, tmp_path, monkeypatch, capsys):
    def no_git(root):
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(manifest, "git_state", no_git)
    assert entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path)), locked=syn_locked) == 2
    assert "git checkout" in capsys.readouterr().err


def test_a_hold_out_case_in_a_list_is_refused_before_any_file_is_read(synthetic_root, syn_locked, tmp_path, monkeypatch, no_case_reads):
    # lists that hash "correctly" but include a locked case: the guard refuses before anything is opened
    training = [*SYN_TRAIN, SYN_LOCKED[0]]
    write_case(synthetic_root, SYN_LOCKED[0])
    monkeypatch.setattr(entry, "_drawn_hashes", lambda: {"training": entry.caselists.case_list_sha256(training), "validation": HASHES["validation"]})
    monkeypatch.setattr(manifest, "git_state", lambda root: {"commit": "0123abc", "clean": True})
    monkeypatch.setattr(entry.trainer, "train", fake_trainer("complete"))
    with pytest.raises(AccessDenied):
        entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path, training=training)), locked=syn_locked)
    run_dir = tmp_path / "run"
    assert not any((run_dir / n).exists() for n in (manifest.INPUTS_NAME, manifest.PENDING_NAME, manifest.SESSIONS_NAME, "run_record.json"))
    decisions = [json.loads(line)["decision"] for line in (run_dir / "access_log.jsonl").read_text().splitlines()]
    assert decisions == ["refused"]


def test_a_resume_without_its_input_table_is_refused(synthetic_root, syn_locked, drawn, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(entry.trainer, "train", fake_trainer("interrupt"))
    argv = _argv(tmp_path, synthetic_root, _lists(tmp_path))
    with pytest.raises(KeyboardInterrupt):
        entry.main(argv, locked=syn_locked)
    (tmp_path / "run" / manifest.INPUTS_NAME).unlink()
    assert entry.main(argv, locked=syn_locked) == 2
    assert "input-file table is missing" in capsys.readouterr().err


# -- the session record and the manifest on every outcome ------------------------------------------------------------

def _manifest(tmp_path):
    return json.loads((tmp_path / "run" / manifest.MANIFEST_NAME).read_text())


def test_a_completed_session_writes_a_valid_manifest(synthetic_root, syn_locked, drawn, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(entry.trainer, "train", fake_trainer("complete", calls))
    assert entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path)), locked=syn_locked) == 0
    m = _manifest(tmp_path)
    assert manifest.validate(m) == [] and m["status"] == "COMPLETED" and m["ended_at"] == m["history"][-1]["at"]
    assert calls == [{"arm": "M0", "purpose": "development", "epochs": 1, "val": True}]
    assert len(manifest.read_sessions(tmp_path / "run")) == 1 and not (tmp_path / "run" / manifest.PENDING_NAME).exists()
    assert m["validation_configured"] and {e["decision"] for e in m["access_log"]} == {"allowed_disjoint"}


def test_a_failed_session_writes_a_failed_manifest(synthetic_root, syn_locked, drawn, tmp_path, monkeypatch):
    monkeypatch.setattr(entry.trainer, "train", fake_trainer("fail"))
    with pytest.raises(RuntimeError, match="boom"):
        entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path)), locked=syn_locked)
    m = _manifest(tmp_path)
    assert m["status"] == "FAILED" and m["ended_at"] == m["history"][-1]["at"]


def test_an_interrupted_session_writes_a_running_manifest(synthetic_root, syn_locked, drawn, tmp_path, monkeypatch):
    monkeypatch.setattr(entry.trainer, "train", fake_trainer("interrupt"))  # the TP-1 cap's SIGINT
    with pytest.raises(KeyboardInterrupt):
        entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path)), locked=syn_locked)
    m = _manifest(tmp_path)
    assert m["status"] == "RUNNING" and m["ended_at"] is None
    assert len(manifest.read_sessions(tmp_path / "run")) == 1 and not (tmp_path / "run" / manifest.PENDING_NAME).exists()


def test_a_session_the_trainer_refused_leaves_no_session_and_no_manifest(synthetic_root, syn_locked, drawn, tmp_path, monkeypatch):
    monkeypatch.setattr(entry.trainer, "train", fake_trainer("refuse"))
    with pytest.raises(entry.trainer.TrainingError):
        entry.main(_argv(tmp_path, synthetic_root, _lists(tmp_path)), locked=syn_locked)
    run_dir = tmp_path / "run"
    assert manifest.read_sessions(run_dir) == [] and not (run_dir / manifest.PENDING_NAME).exists()
    assert not (run_dir / manifest.MANIFEST_NAME).exists()
