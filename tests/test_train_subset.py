"""CODE-4: the training subset's per-file table, enforced on the data root and the session (b), the checkpoint
allowlist (c), every read (d) and training-subset evaluation reads (e). Synthetic cases and references only (f)."""

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest
import torch

from ml.eval import allowlist, subset
from ml.eval import evaluate as ev
from ml.eval.runs import AccessDenied
from ml.train import data as d
from ml.train import manifest, trainer
from ml.train import run as entry
from ml.train.config import RunConfig
from tests._fake_runs import HASHES, TINY, fake_run, fake_trainer
from tests._synthetic import (SYN_TRAIN, SYN_VAL, file_table, synthetic_root, syn_locked,  # noqa: F401
                              write_case, write_subset_manifest, write_subset_reference)

PATCH = (16, 16, 16)
CASES = SYN_TRAIN + SYN_VAL
TABLE = {cid: {seq: hashlib.sha256(f"{cid}/{seq}".encode()).hexdigest() for seq in sorted(subset.SEQUENCES)} for cid in CASES}
RUN_FILES = (manifest.INPUTS_NAME, manifest.PENDING_NAME, manifest.SESSIONS_NAME, manifest.MANIFEST_NAME, "run_record.json", "config.json")


def _main(tmp_path, root, locked, purpose="development"):
    lists = tmp_path / "lists"
    lists.mkdir(exist_ok=True)
    for name, ids in (("training", SYN_TRAIN), ("validation", SYN_VAL)):
        with open(lists / f"{name}.csv", "w", newline="") as fh:
            csv.writer(fh).writerows([["case_id"], *[[i] for i in ids]])
    argv = ["--arm", "M0", "--seed", "0", "--purpose", purpose, "--epochs", "1", "--run-dir", str(tmp_path / "run"),
            "--data-root", str(root), "--case-lists", str(lists)]
    return entry.main(argv, locked=locked)


def _source(root, locked, tmp_path, ids=SYN_TRAIN, mode="training"):
    return d.GuardedCaseSource(root, ids, mode=mode, purpose="test", log_path=tmp_path / "log.jsonl", locked=locked)


@pytest.fixture
def drawn(monkeypatch):
    """The synthetic lists play the drawn lists; the tree is clean; every decision is approved, with a budget of 1."""
    monkeypatch.setattr(entry, "_drawn_hashes", lambda: HASHES)
    monkeypatch.setattr(allowlist, "_drawn_hashes", lambda: HASHES)
    monkeypatch.setattr(manifest, "git_state", lambda root: {"commit": "0123abc", "clean": True})
    monkeypatch.setattr(RunConfig, "require_confirmatory_ready", lambda self: None)
    monkeypatch.setattr(entry, "_approved_epoch_budget", lambda: 1)


@pytest.fixture
def reference(synthetic_root, tmp_path, monkeypatch):
    """The synthetic cases play the training subset: a reference written for their table, as part (a)'s will be."""
    table = file_table(synthetic_root, CASES)
    monkeypatch.setattr(subset, "TRAINING_SUBSET_PATH", write_subset_reference(tmp_path / "training_subset.json", table))
    return table


@pytest.fixture
def no_case_reads(monkeypatch):
    """Fails the test if the pipeline hashes a case file or opens one as an image."""
    import nibabel

    def forbidden(*a, **k):
        raise AssertionError("a case file was read")

    monkeypatch.setattr(d, "_sha256", forbidden)
    monkeypatch.setattr(nibabel, "load", forbidden)


# -- (a) the reference: read and checked here, never written ----------------------------------------------------------

def test_the_repository_reference_is_absent_until_written_and_valid_once_it_is():
    # part (a): written by you from the build's provenance record after the build; no code writes it
    real = Path(entry.__file__).resolve().parents[2] / "docs" / "research" / "training_subset.json"
    ref = subset.load_reference(real)  # a written file that does not match the schema raises
    assert ref is None or isinstance(ref, subset.SubsetReference)


def test_a_valid_reference_is_read_and_a_missing_one_is_refused_where_required(tmp_path):
    ref = subset.load_reference(write_subset_reference(tmp_path / "ts.json", TABLE))
    assert (ref.n_files, ref.source_kind, ref.source_ref, ref.source_version) == (5 * len(CASES), "kaggle_notebook_output", "synthetic-owner/synthetic-subset", 1)
    subset.check_table(TABLE, ref)
    assert subset.load_reference(tmp_path / "absent.json") is None
    with pytest.raises(subset.SubsetRefused, match="does not exist"):
        subset.require_reference(tmp_path / "absent.json")


@pytest.mark.parametrize("change, message", [
    (lambda doc: "{not json", "unreadable or not JSON"),
    (lambda doc: [], "not a JSON object"),
    (lambda doc: {k: v for k, v in doc.items() if k != "source"}, "keys differ"),
    (lambda doc: {**doc, "note": "x"}, "keys differ"),
    (lambda doc: {**doc, "schema_version": True}, "schema_version"),
    (lambda doc: {**doc, "table_sha256": doc["table_sha256"].upper()}, "table_sha256"),
    (lambda doc: {**doc, "n_files": doc["n_files"] + 1}, "n_files"),
    (lambda doc: {**doc, "n_files": True}, "n_files"),
    (lambda doc: {**doc, "schema_version": 1}, "schema_version"),  # version 1 (kaggle_dataset/kaggle_version) is retired
    (lambda doc: {**{k: v for k, v in doc.items() if k != "source"}, "kaggle_dataset": "o/d", "kaggle_version": 1}, "keys differ"),
    (lambda doc: {**doc, "source": "o/d"}, "source is not an object"),
    (lambda doc: {**doc, "source": {**doc["source"], "extra": 1}}, "source is not an object"),
    (lambda doc: {**doc, "source": {k: v for k, v in doc["source"].items() if k != "version"}}, "source is not an object"),
    (lambda doc: {**doc, "source": {**doc["source"], "kind": "url"}}, "source.kind"),
    (lambda doc: {**doc, "source": {**doc["source"], "ref": "no-owner"}}, "source.ref"),
    (lambda doc: {**doc, "source": {**doc["source"], "version": 0}}, "source.version"),
    (lambda doc: {**doc, "source": {**doc["source"], "version": True}}, "source.version"),
    (lambda doc: {**doc, "source": {**doc["source"], "ref": f"owner/{SYN_VAL[0]}"}}, "contains a case ID"),
])
def test_a_malformed_reference_is_refused(tmp_path, change, message):
    path = write_subset_reference(tmp_path / "ts.json", TABLE)
    changed = change(json.loads(path.read_text()))
    path.write_text(changed if isinstance(changed, str) else json.dumps(changed))
    with pytest.raises(subset.SubsetRefused, match=message):
        subset.load_reference(path)


@pytest.mark.parametrize("change, message", [
    (lambda t: {**t, SYN_VAL[0]: {s: h for s, h in t[SYN_VAL[0]].items() if s != "seg"}}, "malformed"),
    (lambda t: {**t, SYN_VAL[0]: {**t[SYN_VAL[0]], "seg": "not a hash"}}, "malformed"),
    (lambda t: {k: v for k, v in t.items() if k != SYN_VAL[0]}, "has 20 files, not the training subset's 25"),
    (lambda t: {**t, SYN_VAL[0]: {**t[SYN_VAL[0]], "seg": "0" * 64}}, "hashes to"),
])
def test_a_table_other_than_the_references_is_refused(tmp_path, change, message):
    ref = subset.load_reference(write_subset_reference(tmp_path / "ts.json", TABLE))
    with pytest.raises(subset.SubsetRefused, match=message):
        subset.check_table(change(TABLE), ref)


# -- (b) the data root, before anything is read, and the session's table after hashing ---------------------------------

def _links_root(tmp_path, synthetic_root):
    links = tmp_path / "links"
    links.mkdir()
    for cid in CASES:
        os.symlink(synthetic_root / cid, links / cid, target_is_directory=True)
    return links


def test_a_links_only_root_into_one_common_folder_is_accepted(synthetic_root, syn_locked, drawn, tmp_path, monkeypatch):
    monkeypatch.setattr(entry.trainer, "train", fake_trainer("complete"))
    assert _main(tmp_path, _links_root(tmp_path, synthetic_root), syn_locked) == 0


def test_links_into_more_than_one_folder_are_refused(synthetic_root, syn_locked, drawn, tmp_path, capsys, no_case_reads):
    links = _links_root(tmp_path, synthetic_root)
    shutil.copytree(synthetic_root / SYN_VAL[0], tmp_path / "elsewhere" / SYN_VAL[0])
    (links / SYN_VAL[0]).unlink()
    os.symlink(tmp_path / "elsewhere" / SYN_VAL[0], links / SYN_VAL[0], target_is_directory=True)
    assert _main(tmp_path, links, syn_locked) == 2
    assert "resolve into more than one folder" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def _extra_file(folder, cid):
    (folder / "notes.txt").write_text("x")


def _missing_file(folder, cid):
    (folder / f"{cid}_seg.nii.gz").unlink()


def _unexpected_name(folder, cid):
    (folder / f"{cid}_flair.nii.gz").rename(folder / f"{cid}_t2f.nii.gz")  # a BraTS 2023 name


def _linked_file(folder, cid):
    outside = folder.parent.parent / "outside_t1.nii.gz"
    (folder / f"{cid}_t1.nii.gz").rename(outside)
    os.symlink(outside, folder / f"{cid}_t1.nii.gz")


def _hard_linked_file(folder, cid):
    os.link(folder / f"{cid}_t2.nii.gz", folder.parent.parent / "second_name.nii.gz")


@pytest.mark.parametrize("damage", [_extra_file, _missing_file, _unexpected_name, _linked_file, _hard_linked_file])
def test_a_case_folder_not_holding_exactly_its_five_files_is_refused_before_anything_is_read(
        synthetic_root, syn_locked, drawn, tmp_path, capsys, no_case_reads, damage):
    damage(synthetic_root / SYN_VAL[0], SYN_VAL[0])
    assert _main(tmp_path, synthetic_root, syn_locked) == 2
    err = capsys.readouterr().err
    assert "1 case folder(s) do not hold exactly their five files" in err and SYN_VAL[0] not in err
    assert not (tmp_path / "run").exists()


def test_every_session_rechecks_the_case_folders(synthetic_root, syn_locked, drawn, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(entry.trainer, "train", fake_trainer("interrupt"))
    with pytest.raises(KeyboardInterrupt):
        _main(tmp_path, synthetic_root, syn_locked)
    _extra_file(synthetic_root / SYN_TRAIN[0], SYN_TRAIN[0])
    assert _main(tmp_path, synthetic_root, syn_locked) == 2  # the resume
    assert "do not hold exactly their five files" in capsys.readouterr().err


def test_a_confirmatory_run_without_the_reference_is_refused_and_nothing_writes_one(
        synthetic_root, syn_locked, drawn, tmp_path, capsys, no_case_reads):
    assert _main(tmp_path, synthetic_root, syn_locked, "confirmatory") == 2
    assert "training_subset.json does not exist" in capsys.readouterr().err
    assert not (tmp_path / "run").exists() and not subset.TRAINING_SUBSET_PATH.exists()


@pytest.mark.parametrize("purpose", ["development", "confirmatory"])
def test_a_malformed_reference_refuses_any_run_before_anything_is_read(
        synthetic_root, syn_locked, drawn, tmp_path, monkeypatch, capsys, no_case_reads, purpose):
    bad = tmp_path / "training_subset.json"
    bad.write_text(json.dumps({"schema_version": 1}))
    monkeypatch.setattr(subset, "TRAINING_SUBSET_PATH", bad)
    assert _main(tmp_path, synthetic_root, syn_locked, purpose) == 2
    assert "does not match its schema" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("purpose", ["development", "confirmatory"])
def test_a_session_whose_files_are_not_the_subsets_is_refused_and_leaves_no_run_files(
        synthetic_root, syn_locked, drawn, reference, tmp_path, monkeypatch, capsys, purpose):
    write_case(synthetic_root, SYN_VAL[0], seed=99)  # the same five names, other bytes
    monkeypatch.setattr(entry.trainer, "train", fake_trainer("complete"))
    assert _main(tmp_path, synthetic_root, syn_locked, purpose) == 2
    assert "hashes to" in capsys.readouterr().err
    assert not any((tmp_path / "run" / n).exists() for n in RUN_FILES)


@pytest.mark.parametrize("purpose, with_reference", [("confirmatory", True), ("development", True), ("development", False)])
def test_reads_are_pinned_to_the_verified_table_whenever_the_reference_exists(
        synthetic_root, syn_locked, drawn, tmp_path, monkeypatch, request, purpose, with_reference):
    table = request.getfixturevalue("reference") if with_reference else None
    seen, complete = [], fake_trainer("complete")

    def train(config, *, run_dir, train_dataset, val_dataset=None, **kw):
        seen.append((train_dataset.source.reference_pinned, val_dataset.source.reference_pinned))
        return complete(config, run_dir=run_dir, train_dataset=train_dataset, val_dataset=val_dataset, **kw)

    monkeypatch.setattr(entry.trainer, "train", train)
    assert _main(tmp_path, synthetic_root, syn_locked, purpose) == 0
    assert seen == [(with_reference, with_reference)]
    if table is not None:
        assert json.loads((tmp_path / "run" / manifest.INPUTS_NAME).read_text()) == table


# -- (d) every later read, against the session's verified table --------------------------------------------------------

def test_a_pinned_source_refuses_a_file_changed_after_verification(synthetic_root, syn_locked, tmp_path):
    src = _source(synthetic_root, syn_locked, tmp_path)
    src.pin_reference(file_table(synthetic_root, CASES))
    assert src.load(SYN_TRAIN[0])["sha256"] == file_table(synthetic_root, SYN_TRAIN[:1])[SYN_TRAIN[0]]
    write_case(synthetic_root, SYN_TRAIN[0], seed=99)
    with pytest.raises(d.InputMismatch, match="differ from the session's verified input table"):
        src.load(SYN_TRAIN[0])


def test_the_cache_refuses_changed_files_even_when_its_entry_was_built_from_them(synthetic_root, syn_locked, tmp_path):
    table = file_table(synthetic_root, CASES)  # the verified table
    write_case(synthetic_root, SYN_TRAIN[0], seed=99)  # the files change afterwards
    # without a reference, the entry is built from the files as they are, as before
    assert d.PreprocessedCache(tmp_path / "cache", _source(synthetic_root, syn_locked, tmp_path)).get(SYN_TRAIN[0])["image"].ndim == 4
    pinned = _source(synthetic_root, syn_locked, tmp_path)
    pinned.pin_reference(table)
    with pytest.raises(d.InputMismatch):  # the entry matches the files, not the verified table
        d.PreprocessedCache(tmp_path / "cache", pinned).get(SYN_TRAIN[0])


def test_a_reference_covers_every_case_widens_no_access_and_is_pinned_once(synthetic_root, syn_locked, tmp_path):
    table = file_table(synthetic_root, CASES)
    src = _source(synthetic_root, syn_locked, tmp_path)
    with pytest.raises(d.InputMismatch, match="lacks some"):
        src.pin_reference({k: v for k, v in table.items() if k != SYN_TRAIN[0]})
    src.pin_reference(table)
    with pytest.raises(AccessDenied):  # the table's validation cases authorise nothing for a training source
        src.check_reference(SYN_VAL[0], table[SYN_VAL[0]])
    with pytest.raises(ValueError, match="already pinned"):
        src.pin_reference(table)


def test_the_trainer_refuses_confirmatory_sources_whose_reads_are_unchecked(synthetic_root, syn_locked, tmp_path):
    train_ds = d.PatchDataset(_source(synthetic_root, syn_locked, tmp_path), augment=True, patch_size=PATCH)
    val_ds = d.PatchDataset(_source(synthetic_root, syn_locked, tmp_path, SYN_VAL, "validation"), augment=False, patch_size=PATCH)

    def refusal():  # also refused for the tiny model and the synthetic lists
        with pytest.raises(trainer.TrainingError) as err:
            trainer._check_confirmatory_inputs(RunConfig("M0", 0, "confirmatory", epochs=2), train_ds, val_ds, TINY,
                                               trainer._list_hashes(train_ds, val_ds))
        return str(err.value)

    assert "not checked against the training subset" in refusal()
    for ds in (train_ds, val_ds):
        ds.source.pin_reference(file_table(synthetic_root, CASES))
    assert "not checked against the training subset" not in refusal()


# -- (c) the checkpoint allowlist ------------------------------------------------------------------------------------

def test_a_checkpoint_is_confirmatory_only_if_its_inputs_are_the_training_subsets(
        synthetic_root, syn_locked, drawn, tmp_path, monkeypatch):
    run_dir, final = fake_run(tmp_path / "run", synthetic_root, syn_locked)

    def refused(match):
        with pytest.raises(allowlist.CheckpointRefused, match=match):
            allowlist.confirmatory_checkpoint(final, run_dir, model_config=TINY)

    refused("training_subset.json does not exist")
    path = tmp_path / "training_subset.json"
    monkeypatch.setattr(subset, "TRAINING_SUBSET_PATH", path)
    path.write_text("{}")
    refused("does not match its schema")
    table = file_table(synthetic_root, CASES)
    write_subset_reference(path, {**table, SYN_VAL[0]: {**table[SYN_VAL[0]], "seg": "0" * 64}})
    refused("input files are not the training subset's")
    write_subset_reference(path, table)
    assert allowlist.confirmatory_checkpoint(final, run_dir, model_config=TINY) == allowlist.sha256_file(final)


# -- (e) evaluation reads of training-subset cases ------------------------------------------------------------------

class _BrainIsEnhancing(torch.nn.Module):
    """Stub, as in test_inference_evaluate: every voxel with a non-zero T1 is predicted ET."""

    def forward(self, x):
        brain = (x[:, :1] != 0).float()
        zeros = torch.zeros_like(brain)
        return torch.cat([10 * (1 - brain), zeros, zeros, 10 * brain], dim=1)


def _evaluate(src, out, **kw):
    spec = ev.EvaluationSpec(cohort="validation", model_id="M0", seed=0, purpose="development", conditions=("clean",),
                             checkpoint_sha256="stub")
    return ev.evaluate(src, _BrainIsEnhancing(), spec, out_csv=out, patch_size=PATCH, **kw)


def _nothing_written(out):
    return not out.exists() and not out.with_name(out.name + ".manifest.json").exists()


def test_training_subset_reads_are_checked_file_by_file_against_the_verified_manifest(synthetic_root, syn_locked, reference, tmp_path):
    man = write_subset_manifest(tmp_path / "SUBSET_MANIFEST.json", reference)
    src = _source(synthetic_root, syn_locked, tmp_path, SYN_VAL, "validation")
    assert len(_evaluate(src, tmp_path / "ok.csv", subset_manifest=man)) > 0
    write_case(synthetic_root, SYN_VAL[0], seed=99)
    with pytest.raises(ev.EvaluationError, match="differ from SUBSET_MANIFEST.json; nothing written"):
        _evaluate(src, tmp_path / "changed.csv", subset_manifest=man)
    assert _nothing_written(tmp_path / "changed.csv")


@pytest.mark.parametrize("change, message", [
    (lambda path, table: path.write_text("{not json"), "unreadable"),
    (lambda path, table: write_subset_manifest(path, {**table, SYN_VAL[0]: {**table[SYN_VAL[0]], "seg": "0" * 64}}), "hashes to"),
    (lambda path, table: write_subset_manifest(path, table, table_sha256="0" * 64), "disagrees with its own table"),
    (lambda path, table: write_subset_manifest(path, table, n_files=5), "disagrees with its own table"),
])
def test_a_manifest_that_is_not_the_references_is_refused_before_any_case_is_read(
        synthetic_root, syn_locked, reference, tmp_path, no_case_reads, change, message):
    change(tmp_path / "SUBSET_MANIFEST.json", reference)
    with pytest.raises(subset.SubsetRefused, match=message):
        _evaluate(_source(synthetic_root, syn_locked, tmp_path, SYN_VAL, "validation"), tmp_path / "x.csv",
                  subset_manifest=tmp_path / "SUBSET_MANIFEST.json")
    assert _nothing_written(tmp_path / "x.csv")


def test_a_drawn_cohort_needs_the_manifest_and_the_manifest_needs_the_reference(
        synthetic_root, syn_locked, tmp_path, monkeypatch, no_case_reads):
    src = _source(synthetic_root, syn_locked, tmp_path, SYN_VAL, "validation")
    with pytest.raises(subset.SubsetRefused, match="does not exist"):  # without the reference, a manifest proves nothing
        _evaluate(src, tmp_path / "x.csv", subset_manifest=write_subset_manifest(tmp_path / "SUBSET_MANIFEST.json", TABLE))
    monkeypatch.setattr(ev, "_drawn_hashes", lambda: set(HASHES.values()))  # the synthetic validation list plays the drawn one
    monkeypatch.setattr(subset, "TRAINING_SUBSET_PATH", write_subset_reference(tmp_path / "ts.json", TABLE))
    with pytest.raises(subset.SubsetRefused, match="pass its SUBSET_MANIFEST.json"):
        _evaluate(src, tmp_path / "x.csv")
    assert _nothing_written(tmp_path / "x.csv")


def test_a_confirmatory_evaluation_of_a_drawn_cohort_needs_the_manifest_even_before_the_reference(
        synthetic_root, syn_locked, tmp_path, monkeypatch, no_case_reads):
    monkeypatch.setattr(ev, "_drawn_hashes", lambda: set(HASHES.values()))
    monkeypatch.setattr(ev, "confirmatory_blockers", lambda spec: [])  # as if frozen and approved
    monkeypatch.setattr(allowlist, "verified_checkpoint", lambda model: "stub")  # as if loaded through the allowlist
    src = _source(synthetic_root, syn_locked, tmp_path, SYN_VAL, d.CONFIRMATORY_MODE)
    spec = ev.EvaluationSpec(cohort="validation", model_id="M0", seed=0, purpose="confirmatory", conditions=("clean",),
                             checkpoint_sha256="stub")
    with pytest.raises(subset.SubsetRefused, match="pass its SUBSET_MANIFEST.json"):
        ev.evaluate(src, _BrainIsEnhancing(), spec, out_csv=tmp_path / "x.csv")
    assert _nothing_written(tmp_path / "x.csv")
