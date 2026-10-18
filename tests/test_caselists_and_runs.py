"""Case-list hashing and splitting; run status and locked-test access control."""

import json
import os
from pathlib import Path

import pytest

from ml.eval import caselists as cl
from ml.eval import runs
from ml.eval.results import load_case_ids

IDS = [f"BraTS2021_{i:05d}" for i in range(40)]


def test_hash_is_order_invariant_and_rejects_duplicates():
    assert cl.case_list_sha256(IDS) == cl.case_list_sha256(list(reversed(IDS)))
    assert cl.canonical_bytes(["b", "a"]) == b"a\nb\n"
    assert cl.case_list_sha256(IDS) != cl.case_list_sha256(IDS[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        cl.case_list_sha256(IDS + IDS[:1])


def test_seeded_split_is_deterministic_disjoint_and_complete():
    a, b = cl.seeded_split(IDS, 30, seed=42)
    assert (a, b) == cl.seeded_split(list(reversed(IDS)), 30, seed=42)
    assert len(a) == 30 and len(b) == 10 and not set(a) & set(b) and set(a) | set(b) == set(IDS)
    assert cl.seeded_split(IDS, 30, seed=43) != (a, b)
    assert cl.legacy_split(IDS, 0.8, 42) == cl.seeded_split(IDS, 32, 42)


def test_stratified_subset_is_proportional_and_deterministic():
    strata = {i: ("ET+" if n % 4 else "ET-") + f"/v{n % 3}" for n, i in enumerate(IDS)}
    chosen = cl.stratified_subset(strata, 10, seed=7)
    assert len(chosen) == 10 and chosen == cl.stratified_subset(strata, 10, seed=7)
    et_negative = sum(1 for i in chosen if strata[i].startswith("ET-"))
    assert et_negative in (2, 3)  # 10 of 40 cases are ET-negative -> 2.5 expected


def test_manifest_contains_no_case_ids():
    manifest = cl.case_list_manifest("test", IDS, algorithm="seeded_split", params={"seed": 1})
    assert manifest["n_cases"] == 40 and manifest["sha256"] == cl.case_list_sha256(IDS)
    assert not any(i in json.dumps(manifest) for i in IDS)


@pytest.mark.skipif(not os.environ.get("PAPER_RESULTS_ROOT"), reason="needs PAPER_RESULTS_ROOT (external Kaggle export)")
def test_legacy_split_is_regenerable_from_public_ids():
    root = Path(os.environ["PAPER_RESULTS_ROOT"]).expanduser()
    train, heldout = load_case_ids(root / "train_cases.csv"), load_case_ids(root / "val_cases.csv")
    regenerated_train, regenerated_heldout = cl.legacy_split(train + heldout, 0.8, 42)
    assert regenerated_train == sorted(train) and regenerated_heldout == sorted(heldout)


def test_run_status_transitions():
    run = runs.RunRecord("r1", "M0", 0, "cfg", {"train": "x"})
    run.transition(runs.RunStatus.RUNNING)
    run.transition(runs.RunStatus.COMPLETED)
    with pytest.raises(ValueError, match="not allowed"):
        run.transition(runs.RunStatus.RUNNING)
    with pytest.raises(ValueError, match="reason"):
        run.transition(runs.RunStatus.INVALIDATED)
    run.transition(runs.RunStatus.INVALIDATED, reason="config hash mismatch")
    assert [h["to"] for h in run.history] == ["RUNNING", "COMPLETED", "INVALIDATED"]
    assert run.as_dict()["status"] == "INVALIDATED"
    with pytest.raises(ValueError):
        run.transition(runs.RunStatus.PLANNED)


# The name-based access test that stood here was removed with the name-based guard
# (assert_test_access_allowed / log_test_access). Access control is now tested in
# tests/test_access_guard.py on case IDs and hashes.
