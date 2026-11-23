"""The detector-signal store: immutable generations, one atomic pointer, verification before every read.

A publication is interrupted at each of its filesystem calls in turn, by an OSError and by an interrupt, with and
without clean-up. A reader must then see either the previous generation or the new one, complete and verified, and
never anything else. Synthetic rows only.
"""

import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

from ml.eval import detector_signals as ds

CASE = {"case_id": "synthetic-case", "cohort": "synthetic", "condition_id": "clean"}


def _rows(n_cases=2, assigned=1.0):
    a = np.zeros((6, 6, 6), np.uint8)
    b = a.copy()
    a[0:2, 0:2, 0:2] = 4
    b[1:3, 0:2, 0:2] = 4
    rows = []
    for i in range(n_cases):
        rows += ds.disagreement_rows(dict(CASE, case_id=f"case-{i}"), signal="ensemble_disagreement", predictions={"a": a, "b": b},
                                     expected_members=["a", "b"], both_empty_pair=assigned)
    return rows


def _files(store):
    return sorted(p.name for p in store.iterdir())


def _snapshot(store):
    return {p.name: p.read_bytes() for p in store.iterdir()}


class FaultyOS:
    """Stands in for `os` inside the module: records calls, raises at call number `fail_at`, optionally never cleans up."""

    WATCHED = ("open", "write", "fsync", "close", "link", "replace", "unlink")

    def __init__(self, fail_at=None, exc=None, no_cleanup=False, hook=None):
        self.calls, self.fail_at, self.exc, self.no_cleanup, self.hook = [], fail_at, exc, no_cleanup, hook

    def __getattr__(self, name):
        real = getattr(os, name)
        if name not in self.WATCHED:
            return real

        def call(*args, **kwargs):
            self.calls.append(name)
            if self.hook:
                self.hook(name, len(self.calls))
            if self.fail_at == len(self.calls):
                raise self.exc
            if self.no_cleanup and name == "unlink":
                return None
            return real(*args, **kwargs)

        return call


def _publish_with(monkeypatch, faulty, rows, store):
    monkeypatch.setattr(ds, "os", faulty)
    try:
        return ds.publish_signal_table(rows, store)
    finally:
        monkeypatch.setattr(ds, "os", os)


# -- normal operation ----------------------------------------------------------------------

def test_publish_then_read_gives_back_exactly_the_rows_and_a_verified_manifest(tmp_path):
    store = tmp_path / "store"
    rows = _rows()
    pointer = ds.publish_signal_table(rows, store)
    gen = pointer["generation"]
    assert _files(store) == [ds.POINTER_NAME, f"gen-{gen}.csv", f"gen-{gen}.manifest.json"]
    assert hashlib.sha256((store / f"gen-{gen}.csv").read_bytes()).hexdigest() == gen
    assert pointer["manifest_sha256"] == hashlib.sha256((store / pointer["manifest"]).read_bytes()).hexdigest()
    assert (pointer["previous"], pointer["sequence"]) == (None, 1)
    table, manifest = ds.read_published_signals(store)
    expected = ds._as_table(rows)
    assert table[ds._TEXT_COLUMNS].equals(expected[ds._TEXT_COLUMNS].astype(str))
    assert np.array_equal(table.value.to_numpy(), expected.value.to_numpy(dtype=float), equal_nan=True)
    assert manifest["output_sha256"] == gen and manifest["n_rows"] == len(rows)


def test_a_new_generation_preserves_the_previous_one_and_identical_content_changes_nothing(tmp_path):
    store = tmp_path / "store"
    first = ds.publish_signal_table(_rows(), store)
    before = _snapshot(store)
    second = ds.publish_signal_table(_rows(n_cases=3), store)
    assert (second["previous"], second["sequence"]) == (first["generation"], 2)
    after = _snapshot(store)
    assert all(after[name] == data for name, data in before.items() if name != ds.POINTER_NAME)  # nothing replaced
    old, _ = ds.read_published_signals(store, generation=first["generation"])
    new, _ = ds.read_published_signals(store)
    assert (len(old), len(new)) == (6, 9)
    pointer_bytes = (store / ds.POINTER_NAME).read_bytes()
    assert ds.publish_signal_table(_rows(n_cases=3), store) == second
    assert (store / ds.POINTER_NAME).read_bytes() == pointer_bytes and _snapshot(store) == after


def test_validation_failure_writes_nothing(tmp_path):
    bad = pd.DataFrame(_rows()).assign(value=2.0)
    with pytest.raises(ds.DetectorInputError, match="nothing written"):
        ds.publish_signal_table(bad, tmp_path / "store")
    assert not (tmp_path / "store").exists()


# -- interruption at every step -------------------------------------------------------------

def _trace(tmp_path, monkeypatch, rows_new, with_previous):
    store = tmp_path / "trace"
    if with_previous:
        ds.publish_signal_table(_rows(), store)
    recorder = FaultyOS()
    _publish_with(monkeypatch, recorder, rows_new, store)
    return recorder.calls


@pytest.mark.parametrize("with_previous", [True, False], ids=["over_a_previous_generation", "first_publication"])
@pytest.mark.parametrize("exc", [OSError("injected failure"), KeyboardInterrupt()], ids=["oserror", "interrupt"])
@pytest.mark.parametrize("no_cleanup", [False, True], ids=["with_cleanup", "crash_without_cleanup"])
def test_an_interruption_at_any_step_never_exposes_an_inconsistent_generation(tmp_path, monkeypatch, with_previous, exc, no_cleanup):
    rows_old, rows_new = _rows(), _rows(n_cases=3)
    calls = _trace(tmp_path, monkeypatch, rows_new, with_previous)
    assert {"link", "replace", "fsync", "write"} <= set(calls)
    replace_at = calls.index("replace") + 1
    for k in range(1, len(calls) + 1):
        store = tmp_path / f"s{k}"
        old = ds.publish_signal_table(rows_old, store)["generation"] if with_previous else None
        before = _snapshot(store) if with_previous else {}
        faulty = FaultyOS(fail_at=k, exc=exc, no_cleanup=no_cleanup)
        raised = None
        try:
            _publish_with(monkeypatch, faulty, rows_new, store)
        except BaseException as e:  # noqa: BLE001 - the injected failure, whatever it is
            raised = e
        published_new = raised is None or k > replace_at
        if published_new:
            table, manifest = ds.read_published_signals(store)
            assert len(table) == 9, (k, calls[k - 1])
        elif with_previous:
            table, manifest = ds.read_published_signals(store)
            assert manifest["output_sha256"] == old and len(table) == 6, (k, calls[k - 1])
        else:
            with pytest.raises(FileNotFoundError):
                ds.read_published_signals(store)
        after = _snapshot(store)
        assert all(after.get(name) == data for name, data in before.items() if name != ds.POINTER_NAME), (k, calls[k - 1])
        leftovers = [n for n in after if n.endswith(".tmp")]
        if not no_cleanup and calls[k - 1] != "unlink":
            assert not leftovers, (k, calls[k - 1], leftovers)
        assert all(n.startswith(".") for n in leftovers)  # temporary files are hidden and never named by a pointer
        ds.publish_signal_table(rows_new, store)  # the store recovers
        assert len(ds.read_published_signals(store)[0]) == 9


# -- refusals ---------------------------------------------------------------------------

def test_an_existing_generation_file_with_other_content_is_never_replaced(tmp_path):
    store = tmp_path / "store"
    ds.publish_signal_table(_rows(), store)
    pointer_before = (store / ds.POINTER_NAME).read_bytes()
    gen = hashlib.sha256(ds._table_bytes(ds._as_table(_rows(n_cases=3)))).hexdigest()
    (store / f"gen-{gen}.csv").write_bytes(b"something else\n")
    with pytest.raises(ds.PublicationError, match="never replaced"):
        ds.publish_signal_table(_rows(n_cases=3), store)
    assert (store / f"gen-{gen}.csv").read_bytes() == b"something else\n"
    assert (store / ds.POINTER_NAME).read_bytes() == pointer_before


def test_a_concurrent_change_of_the_pointer_is_detected_and_nothing_is_published(tmp_path, monkeypatch):
    store = tmp_path / "store"
    ds.publish_signal_table(_rows(), store)
    foreign = tmp_path / "foreign"
    ds.publish_signal_table(_rows(n_cases=4), foreign)
    for p in foreign.iterdir():
        if p.name != ds.POINTER_NAME:
            (store / p.name).write_bytes(p.read_bytes())
    foreign_pointer = (foreign / ds.POINTER_NAME).read_bytes()

    def other_writer(name, n):
        if name == "link" and n and not getattr(other_writer, "done", False):
            other_writer.done = True
            (store / ds.POINTER_NAME).write_bytes(foreign_pointer)

    with pytest.raises(ds.PublicationError, match="changed while publishing"):
        _publish_with(monkeypatch, FaultyOS(hook=other_writer), _rows(n_cases=3), store)
    assert (store / ds.POINTER_NAME).read_bytes() == foreign_pointer
    assert len(ds.read_published_signals(store)[0]) == 12


def test_publishing_over_a_store_that_fails_verification_is_refused(tmp_path):
    store = tmp_path / "store"
    pointer = ds.publish_signal_table(_rows(), store)
    table_path = store / pointer["table"]
    table_path.write_bytes(table_path.read_bytes() + b"\n")
    with pytest.raises(ds.StoreIntegrityError, match="do not match"):
        ds.publish_signal_table(_rows(n_cases=3), store)
    assert json.loads((store / ds.POINTER_NAME).read_text()) == pointer


# -- readers verify before consuming ----------------------------------------------------------

def _forge(store, table: pd.DataFrame, *, manifest_edit=None):
    """Write a generation and pointer by hand, with correct hashes, as a careless or hostile writer could."""
    data = ds._table_bytes(table)
    gen = hashlib.sha256(data).hexdigest()
    manifest = ds._manifest(ds._parse_table(data), gen)
    if manifest_edit:
        manifest_edit(manifest)
    m = ds._manifest_bytes(manifest)
    (store / f"gen-{gen}.csv").write_bytes(data)
    (store / f"gen-{gen}.manifest.json").write_bytes(m)
    pointer = {"store_format": ds.STORE_FORMAT, "generation": gen, "table": f"gen-{gen}.csv", "manifest": f"gen-{gen}.manifest.json",
               "manifest_sha256": hashlib.sha256(m).hexdigest(), "previous": None, "sequence": 1}
    (store / ds.POINTER_NAME).write_text(json.dumps(pointer))
    return pointer


def test_readers_refuse_anything_that_does_not_verify(tmp_path):
    store = tmp_path / "store"
    with pytest.raises(FileNotFoundError, match="nothing published"):
        ds.read_published_signals(store)
    pointer = ds.publish_signal_table(_rows(), store)
    good = _snapshot(store)

    def restore():
        for p in list(store.iterdir()):
            p.unlink()
        for name, data in good.items():
            (store / name).write_bytes(data)

    def pointer_with(**changes):
        (store / ds.POINTER_NAME).write_text(json.dumps({**pointer, **changes}))

    cases = [
        (lambda: (store / pointer["table"]).write_bytes(good[pointer["table"]].replace(b"case-0", b"case-9")), "table bytes"),
        (lambda: (store / pointer["manifest"]).write_bytes(good[pointer["manifest"]] + b" "), "manifest bytes"),
        (lambda: (store / pointer["table"]).unlink(), "missing"),
        (lambda: (store / ds.POINTER_NAME).write_text("{not json"), "not valid JSON"),
        (lambda: pointer_with(store_format="other"), "not a"),
        (lambda: pointer_with(generation="../../outside"), "no valid generation"),
        (lambda: pointer_with(table="../outside.csv"), "not its generation"),
        (lambda: pointer_with(manifest_sha256="0" * 64), "manifest bytes"),
        (lambda: pointer_with(manifest_sha256=None), "manifest hash"),
    ]
    for damage, message in cases:
        restore()
        damage()
        with pytest.raises(ds.StoreIntegrityError, match=message):
            ds.read_published_signals(store)
    restore()
    with pytest.raises(ds.StoreIntegrityError, match="not a generation ID"):
        ds.read_published_signals(store, generation="../x")
    # hashes all correct, but the manifest's summary is false: refused by recomputation
    restore()
    _forge(store, ds._as_table(_rows()), manifest_edit=lambda m: m.update(n_rows=99))
    with pytest.raises(ds.StoreIntegrityError, match="recomputed"):
        ds.read_published_signals(store)
    # hashes and manifest consistent, but the rows themselves are invalid: refused by validation
    restore()
    _forge(store, ds._as_table(_rows()).assign(value=7.0))
    with pytest.raises(ds.StoreIntegrityError, match="fail validation"):
        ds.read_published_signals(store)


def test_a_generation_altered_after_creation_is_never_published(tmp_path, monkeypatch):
    store = tmp_path / "store"
    first = ds.publish_signal_table(_rows(), store)
    new_gen = hashlib.sha256(ds._table_bytes(ds._as_table(_rows(n_cases=3)))).hexdigest()
    state = {"links": 0, "done": False}

    def tamper(name, n):  # once both new generation files exist, alter the table before the pointer moves
        if name == "link":
            state["links"] += 1
        elif state["links"] == 2 and not state["done"]:
            state["done"] = True
            (store / f"gen-{new_gen}.csv").write_bytes(b"tampered\n")

    with pytest.raises(ds.StoreIntegrityError, match="do not match"):
        _publish_with(monkeypatch, FaultyOS(hook=tamper), _rows(n_cases=3), store)
    assert state["done"] and json.loads((store / ds.POINTER_NAME).read_text()) == first
    assert ds.read_published_signals(store)[1]["output_sha256"] == first["generation"]
