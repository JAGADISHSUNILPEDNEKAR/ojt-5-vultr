"""Evaluation output integrity: verified table/manifest pairs, no overwrite, verification before every read.

The layout (`<name>.csv` beside `<name>.csv.manifest.json`) and the analysis interface (`results.discover_results`)
are unchanged. Synthetic rows and a stub model only.
"""

import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from ml.eval import METRIC_IMPL_VERSION
from ml.eval import evaluate as ev
from ml.eval import results as r
from ml.eval import table_integrity as ti
from ml.train import data as d
from tests._synthetic import SYN_VAL, synthetic_root, syn_locked  # noqa: F401


def _per_case(case="c1", seed=0, evidence="development"):
    return pd.DataFrame([{
        "case_id": case, "cohort": "synthetic", "model_id": "M0", "seed": seed, "condition_id": "clean", "region": reg,
        "dice": 0.5, "dice_tag": "ok", "hd95_mm": 3.0, "hd95_tag": "ok", "hd95_convention": r.HD95_ML_EVAL,
        "metric_impl": METRIC_IMPL_VERSION, "evidence_class": evidence, "checkpoint_sha256": "stub",
        "source_file": f"$DATA_ROOT/{case}", "source_sha256": "stub"} for reg in ("WT", "TC", "ET")])


def _detectors():
    return pd.DataFrame([{"case_id": "c1", "cohort": "synthetic", "model_id": "M0", "seed": 0, "condition_id": "clean",
                          "detector": "entropy", "score": 0.1, "source_file": "$DATA_ROOT/c1", "source_sha256": "stub"}])


def _write(path, frame, **manifest):
    path.parent.mkdir(parents=True, exist_ok=True)
    return ti.write_table_with_manifest(path, ti.table_bytes(frame), {"evidence_class": "development", **manifest})


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BrainIsEnhancing(torch.nn.Module):
    def forward(self, x):
        brain = (x[:, :1] != 0).float()
        zeros = torch.zeros_like(brain)
        return torch.cat([10 * (1 - brain), zeros, zeros, 10 * brain], dim=1)


# -- writing and reading ---------------------------------------------------------------

def test_a_written_pair_reads_back_exactly_as_pandas_reads_the_file(tmp_path):
    path = tmp_path / "per_case" / "t.csv"
    written = _write(path, _per_case(), output_sha256="0" * 64)  # a caller's value is replaced
    assert written["output_sha256"] == _sha(path) == json.loads(ti.manifest_path(path).read_text())["output_sha256"]
    frame, manifest, digest = ti.read_verified_table(path)
    pd.testing.assert_frame_equal(frame, pd.read_csv(path))  # the analysis sees the same columns and dtypes as before
    assert manifest == written and digest == _sha(path)
    assert sorted(p.name for p in path.parent.iterdir()) == ["t.csv", "t.csv.manifest.json"]


def test_discover_results_verifies_and_records_every_table_and_its_manifest(tmp_path):
    _write(tmp_path / "per_case" / "a.csv", _per_case("c1"))
    _write(tmp_path / "per_case" / "b.csv", _per_case("c2"))
    _write(tmp_path / "detectors" / "d.csv", _detectors())
    registry = r.InputRegistry(roots={"RESULTS": tmp_path})
    found = r.discover_results(tmp_path, registry)
    assert len(found["per_case"]) == 6 and len(found["detectors"]) == 1
    assert found["per_case_files"] == ["$RESULTS/per_case/a.csv", "$RESULTS/per_case/b.csv"]
    records = registry.table().set_index("file")
    for name in ("per_case/a.csv", "per_case/a.csv.manifest.json", "per_case/b.csv", "detectors/d.csv.manifest.json"):
        assert records.at[f"$RESULTS/{name}", "sha256"] == _sha(tmp_path / name)
    assert list(found["per_case"].columns) == list(pd.read_csv(tmp_path / "per_case" / "a.csv").columns)


def test_existing_outputs_are_never_replaced(tmp_path):
    path = tmp_path / "t.csv"
    _write(path, _per_case())
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ti.ResultExistsError):
        _write(path, _per_case("other"))
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    lone_manifest = tmp_path / "m.csv"
    ti.manifest_path(lone_manifest).write_text("{}")
    with pytest.raises(ti.ResultExistsError):
        _write(lone_manifest, _per_case())
    assert not lone_manifest.exists() and ti.manifest_path(lone_manifest).read_text() == "{}"
    lone_table = tmp_path / "n.csv"
    lone_table.write_text("x\n")
    with pytest.raises(ti.ResultExistsError):
        _write(lone_table, _per_case())
    assert lone_table.read_text() == "x\n" and not ti.manifest_path(lone_table).exists()


def test_evaluate_writes_a_verified_pair_and_refuses_an_existing_output_before_reading_any_case(synthetic_root, syn_locked,
                                                                                                tmp_path, monkeypatch):
    src = d.GuardedCaseSource(synthetic_root, SYN_VAL[:1], mode="validation", purpose="t", log_path=tmp_path / "log", locked=syn_locked)
    spec = ev.EvaluationSpec(cohort="synthetic", model_id="M0", seed=0, purpose="development", conditions=("clean",),
                             checkpoint_sha256="stub")
    out = tmp_path / "results" / "per_case" / "eval.csv"
    ev.evaluate(src, BrainIsEnhancing(), spec, out_csv=out, patch_size=(16, 16, 16))
    frame, manifest, digest = ti.read_verified_table(out)
    assert digest == _sha(out) == manifest["output_sha256"] and manifest["evidence_class"] == "development"
    assert {"spec", "checkpoint", "n_cases", "case_list_sha256", "access_decision", "protocol", "environment"} <= set(manifest)
    assert len(r.discover_results(tmp_path / "results", r.InputRegistry())["per_case"]) == len(frame) == 3
    before = (out.read_bytes(), ti.manifest_path(out).read_bytes())

    def no_reads(*a, **k):
        raise AssertionError("a case was read")

    monkeypatch.setattr(src, "load", no_reads)
    with pytest.raises(ti.ResultExistsError):
        ev.evaluate(src, BrainIsEnhancing(), spec, out_csv=out, patch_size=(16, 16, 16))
    assert (out.read_bytes(), ti.manifest_path(out).read_bytes()) == before


# -- corruption ------------------------------------------------------------------------

def _damage_cases(tmp_path):
    a, b = tmp_path / "per_case" / "a.csv", tmp_path / "per_case" / "b.csv"

    def swap_manifests():
        ma, mb = ti.manifest_path(a).read_bytes(), ti.manifest_path(b).read_bytes()
        ti.manifest_path(a).write_bytes(mb)
        ti.manifest_path(b).write_bytes(ma)

    def manifest_field(**changes):
        m = json.loads(ti.manifest_path(a).read_text())
        ti.manifest_path(a).write_text(json.dumps({**m, **changes}))

    return [
        ("table altered", lambda: a.write_bytes(a.read_bytes().replace(b"0.5", b"0.9")), "do not match"),
        ("table truncated", lambda: a.write_bytes(a.read_bytes()[:40]), "do not match"),
        ("manifest hash changed", lambda: manifest_field(output_sha256="f" * 64), "do not match"),
        ("manifest missing", lambda: ti.manifest_path(a).unlink(), "no manifest"),
        ("manifest not JSON", lambda: ti.manifest_path(a).write_text("{"), "not valid JSON"),
        ("manifest not an object", lambda: ti.manifest_path(a).write_text("[]"), "no output_sha256"),
        ("manifest without a hash", lambda: manifest_field(output_sha256=None), "no output_sha256"),
        ("manifests swapped between two tables", swap_manifests, "do not match"),
        ("table replaced by another valid table", lambda: a.write_bytes(b.read_bytes()), "do not match"),
        ("evidence class contradicts the rows", lambda: manifest_field(evidence_class="confirmatory"), "evidence class"),
        ("crash debris: empty table and empty manifest",
         lambda: (a.write_bytes(b""), ti.manifest_path(a).write_bytes(b"")), "not valid JSON"),
    ]


@pytest.mark.parametrize("case", range(11))
def test_a_table_that_does_not_verify_is_never_read(tmp_path, case):
    _write(tmp_path / "per_case" / "a.csv", _per_case("c1"))
    _write(tmp_path / "per_case" / "b.csv", _per_case("c2"))
    name, damage, message = _damage_cases(tmp_path)[case]
    damage()
    with pytest.raises(ti.ResultIntegrityError, match=message):
        ti.read_verified_table(tmp_path / "per_case" / "a.csv")
    with pytest.raises(ti.ResultIntegrityError):
        r.discover_results(tmp_path, r.InputRegistry())


def test_a_detector_table_without_a_manifest_is_never_read(tmp_path):
    (tmp_path / "detectors").mkdir()
    _detectors().to_csv(tmp_path / "detectors" / "d.csv", index=False)
    with pytest.raises(ti.ResultIntegrityError, match="no manifest"):
        r.discover_results(tmp_path, r.InputRegistry())


def test_a_table_that_changes_while_being_read_is_rejected(tmp_path, monkeypatch):
    _write(tmp_path / "per_case" / "a.csv", _per_case())
    monkeypatch.setattr(r, "sha256_file", lambda path, chunk_size=1 << 20: "0" * 64)
    with pytest.raises(ti.ResultIntegrityError, match="changed while it was being read"):
        r.discover_results(tmp_path, r.InputRegistry())


# -- interruption at every step --------------------------------------------------------------

class FaultyOS:
    """Stands in for `os` inside the module: records calls, raises at call `fail_at`, optionally skips clean-up."""

    WATCHED = ("open", "write", "fsync", "close", "replace", "unlink")

    def __init__(self, fail_at=None, exc=None, no_cleanup=False):
        self.calls, self.fail_at, self.exc, self.no_cleanup = [], fail_at, exc, no_cleanup

    def __getattr__(self, name):
        real = getattr(os, name)
        if name not in self.WATCHED:
            return real

        def call(*args, **kwargs):
            self.calls.append(name)
            if self.fail_at == len(self.calls):
                raise self.exc
            if self.no_cleanup and name == "unlink":
                return None
            return real(*args, **kwargs)

        return call


def _write_with(monkeypatch, faulty, path, frame):
    monkeypatch.setattr(ti, "os", faulty)
    try:
        return _write(path, frame)
    finally:
        monkeypatch.setattr(ti, "os", os)


@pytest.mark.parametrize("exc", [OSError("injected failure"), KeyboardInterrupt()], ids=["oserror", "interrupt"])
@pytest.mark.parametrize("no_cleanup", [False, True], ids=["with_cleanup", "crash_without_cleanup"])
def test_an_interruption_at_any_write_step_never_leaves_a_readable_partial_pair(tmp_path, monkeypatch, exc, no_cleanup):
    new = _per_case("c-new", seed=1)
    recorder = FaultyOS()
    _write_with(monkeypatch, recorder, tmp_path / "trace" / "per_case" / "new.csv", new)
    calls = recorder.calls
    assert {"open", "write", "fsync", "replace"} <= set(calls) and calls.count("replace") == 2
    expected = ti.table_bytes(new)
    for k in range(1, len(calls) + 1):
        root = tmp_path / f"s{k}"
        _write(root / "per_case" / "old.csv", _per_case("c-old"))
        old_bytes = {p.name: p.read_bytes() for p in (root / "per_case").iterdir()}
        target = root / "per_case" / "new.csv"
        try:
            _write_with(monkeypatch, FaultyOS(fail_at=k, exc=exc, no_cleanup=no_cleanup), target, new)
        except BaseException:  # noqa: BLE001 - the injected failure
            pass
        complete = False
        try:
            frame, _, _ = ti.read_verified_table(target)
            complete = True
            assert target.read_bytes() == expected, (k, calls[k - 1])  # a pair that verifies is the whole table
        except ti.ResultIntegrityError:
            pass
        try:
            found = r.discover_results(root, r.InputRegistry())["per_case"]
            assert set(found.case_id) == ({"c-old", "c-new"} if complete else {"c-old"}), (k, calls[k - 1])
        except ti.ResultIntegrityError:
            assert not complete and (no_cleanup or calls[k - 1] == "unlink"), (k, calls[k - 1])  # only debris, rejected
        names = {p.name for p in (root / "per_case").iterdir()}
        assert all((root / "per_case" / n).read_bytes() == b for n, b in old_bytes.items()), (k, calls[k - 1])
        if not no_cleanup and calls[k - 1] != "unlink" and not complete:
            assert names == set(old_bytes), (k, calls[k - 1], sorted(names))  # nothing left behind
        for n in names - set(old_bytes) - ({"new.csv", "new.csv.manifest.json"} if complete else set()):
            (root / "per_case" / n).unlink()  # a person clears the debris; then the output can be written
        if not complete:
            _write(target, new)
        assert ti.read_verified_table(target)[0]["case_id"].unique().tolist() == ["c-new"]
