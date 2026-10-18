"""The proposed confirmatory partition and guard coverage (confirmatory_cohort_proposal.md §3).

Synthetic IDs only: the real split is not drawn until its seeds are supplied.
"""

import json
import os
import re
from pathlib import Path

import pytest

from ml.eval import caselists as cl
from ml.eval import protocol, runs

TRAIN = [f"BraTS2021_{i:05d}" for i in range(0, 60)]      # stands in for the 1,001
TEST = [f"BraTS2021_{i:05d}" for i in range(100, 120)]    # stands in for the legacy 250
VIEWED = TRAIN[:4]                                         # stands in for the 7 viewed cases


def _partition(**overrides):
    kwargs = dict(holdout_seed=7, validation_seed=11, n_holdout=15, n_validation=8)
    kwargs.update(overrides)
    return cl.confirmatory_partition(TRAIN, TEST, VIEWED, **kwargs)


def test_partition_is_disjoint_complete_and_sized():
    p = _partition()
    hold, val, train = set(p["holdout"]), set(p["validation"]), set(p["training"])
    assert len(hold) == 15 and len(val) == 8 and len(train) == 60 + 20 - 15 - 8
    assert not (hold & val or hold & train or val & train)
    assert hold | val | train == set(TRAIN) | set(TEST)


def test_viewed_and_legacy_test_cases_never_enter_the_holdout():
    for seed in range(40):
        p = _partition(holdout_seed=seed)
        assert not set(p["holdout"]) & set(VIEWED)
        assert not set(p["holdout"]) & set(TEST)
        assert set(VIEWED) <= set(p["training"])  # viewed cases go to training
        assert set(p["validation"]) <= set(TEST)


def test_partition_is_deterministic_and_seed_dependent():
    assert _partition() == _partition()
    assert _partition(holdout_seed=8)["holdout"] != _partition()["holdout"]
    assert _partition(validation_seed=12)["validation"] != _partition()["validation"]


@pytest.mark.parametrize("seed", [None, "7", 7.0, True])
def test_unresolved_or_non_integer_seeds_are_refused(seed):
    with pytest.raises(cl.PartitionError, match="unresolved or not an integer"):
        _partition(holdout_seed=seed)
    with pytest.raises(cl.PartitionError, match="unresolved or not an integer"):
        _partition(validation_seed=seed)


def test_integrity_violations_are_refused():
    with pytest.raises(cl.PartitionError, match="overlap"):
        cl.confirmatory_partition(TRAIN, TEST + TRAIN[:1], VIEWED, holdout_seed=1, validation_seed=1, n_holdout=5, n_validation=5)
    with pytest.raises(cl.PartitionError, match="not in the pool"):
        cl.confirmatory_partition(TRAIN, TEST, VIEWED + ["BraTS2021_09999"], holdout_seed=1, validation_seed=1, n_holdout=5, n_validation=5)
    with pytest.raises(cl.PartitionError, match="not enough"):
        cl.confirmatory_partition(TRAIN, TEST, VIEWED, holdout_seed=1, validation_seed=1, n_holdout=57, n_validation=5)
    with pytest.raises(ValueError, match="duplicate"):
        cl.confirmatory_partition(TRAIN + TRAIN[:1], TEST, VIEWED, holdout_seed=1, validation_seed=1, n_holdout=5, n_validation=5)


def test_manifests_carry_hashes_and_parents_but_no_ids():
    p = _partition()
    m = p["manifests"]
    assert m["holdout"]["parent_sha256"] == cl.case_list_sha256(p["eligible"])
    assert m["eligible"]["parent_sha256"] == cl.case_list_sha256(TRAIN)
    assert m["validation"]["parent_sha256"] == cl.case_list_sha256(TEST)
    assert m["holdout"]["params"] == {"seed": 7, "n_first": 15}
    assert "BraTS2021" not in repr(m)


def test_protocol_records_the_approved_algorithm_and_declared_seeds():
    # Seeds and the cohort were approved on 2026-10-17 (previously asserted UNRESOLVED).
    assert protocol.review_status("confirmatory_test_cohort") == "APPROVED"
    seeds = {k: protocol.param(k) for k in ("holdout_seed", "validation_split_seed", "grid_subset_seed")}
    assert seeds == {"holdout_seed": 20261017, "validation_split_seed": 20261018, "grid_subset_seed": 20261019}
    assert all(protocol.review_status(k) == "APPROVED" for k in seeds)
    assert protocol.review_status("locked_test_list") == "APPROVED"  # hold-out hash, approved 2026-10-17 (B1a)
    excluded = protocol.param("exposure_excluded_cases")  # renamed from viewed_cases_excluded in v1.5
    assert len(excluded) == len(set(excluded)) == 7
    assert cl.case_list_sha256(excluded) == "1f029c73f2fff158d4daba588d9a64d84a4fe388e5084a2555d901feca5ab2a5"
    assert "d3ee3e82ed49ae3db7bdf9d87b12f5282b6db77459dc4105b10bc97cb3fa4c03" in protocol.param("holdout_eligibility")
    # displayed-only cases (N3) stay eligible under the exposure rule
    assert not {"BraTS2021_00383", "BraTS2021_00468", "BraTS2021_01257"} & set(excluded)


@pytest.mark.skipif(not os.environ.get("PAPER_RESULTS_ROOT"), reason="needs PAPER_RESULTS_ROOT (external Kaggle export)")
def test_real_eligible_pool_matches_the_recorded_hash():
    """IDs only: verifies the parent pool; draws nothing."""
    from ml.eval.results import load_case_ids

    root = Path(os.environ["PAPER_RESULTS_ROOT"]).expanduser()
    train = load_case_ids(root / "train_cases.csv")
    test = load_case_ids(root / "val_cases.csv")
    excluded = set(protocol.param("exposure_excluded_cases"))
    assert excluded <= set(train) and not excluded & set(test)
    eligible = sorted(set(train) - excluded)
    assert len(eligible) == 994
    assert cl.case_list_sha256(eligible) in protocol.param("holdout_eligibility")


# -- every reader of case data under ml/ must call the access guard ----------------

READS_CASE_DATA = re.compile(r"\bnib\.load\(|\bnibabel\.load\(|\.get_fdata\(|\.dataobj\b|\bsitk\.ReadImage\(")


def test_every_module_that_reads_case_data_calls_the_guard():
    root = Path(__file__).resolve().parents[1] / "ml"
    readers = [p for p in root.rglob("*.py") if READS_CASE_DATA.search(p.read_text())]
    assert readers, "expected at least the calibration module to read case data"
    missing = [str(p.relative_to(root.parent)) for p in readers if "check_case_access(" not in p.read_text()]
    assert not missing, f"modules read case data without calling check_case_access: {missing}"


# -- writing the approved partition (synthetic IDs, temporary directory) -------------

def _write_csv(path, ids):
    path.write_text("case_id\n" + "".join(f"{i}\n" for i in ids), encoding="utf-8")
    return path


def _synthetic_pool(tmp_path):
    excluded = list(protocol.param("exposure_excluded_cases"))
    others = [f"BraTS2021_{i:05d}" for i in range(2000, 3251) if f"BraTS2021_{i:05d}" not in excluded]
    train, test = excluded + others[:994], others[994:1244]
    expected = {"legacy_train": cl.case_list_sha256(train), "legacy_test": cl.case_list_sha256(test),
                "excluded": cl.case_list_sha256(excluded), "eligible": cl.case_list_sha256(others[:994])}
    return _write_csv(tmp_path / "train.csv", train), _write_csv(tmp_path / "test.csv", test), expected, set(excluded), set(test)


def test_writer_draws_the_approved_partition_and_never_overwrites(tmp_path):
    train_csv, test_csv, expected, excluded, test = _synthetic_pool(tmp_path)
    out = tmp_path / "case_lists"
    m = cl.write_confirmatory_lists(train_csv, test_csv, out, expected=expected)
    lists = {part: cl.read_id_csv(out / name) for part, name in cl.LIST_FILES.items()}
    assert {k: len(v) for k, v in lists.items()} == {"holdout": 250, "validation": 151, "training": 850}
    assert not (set(lists["holdout"]) & (excluded | test)) and set(lists["validation"]) <= test
    assert {k: m[k]["sha256"] for k in lists} == {k: cl.case_list_sha256(v) for k, v in lists.items()}
    assert m["holdout"]["params"] == {"seed": protocol.param("holdout_seed"), "n_first": 250}
    assert m["validation"]["params"] == {"seed": protocol.param("validation_split_seed"), "n_first": 151}
    assert "BraTS2021" not in repr(m)  # manifests carry hashes, never IDs
    assert (out / cl.LIST_FILES["holdout"]).read_text().startswith("case_id\n")
    with pytest.raises(cl.PartitionError, match="overwrite"):
        cl.write_confirmatory_lists(train_csv, test_csv, out, expected=expected)


def test_writer_refuses_parent_lists_that_differ_from_the_recorded_hashes(tmp_path):
    train_csv, test_csv, expected, _, _ = _synthetic_pool(tmp_path)
    with pytest.raises(cl.PartitionError, match="legacy_train does not match"):
        cl.write_confirmatory_lists(train_csv, test_csv, tmp_path / "out")  # default: the real recorded hashes
    with pytest.raises(cl.PartitionError, match="eligible pool"):
        cl.write_confirmatory_lists(train_csv, test_csv, tmp_path / "out2", expected={**expected, "eligible": "0" * 64})
    assert not (tmp_path / "out").exists() and not any((tmp_path / "out2").glob("*.csv"))


# -- the drawn partition (2026-10-17): lock, register and manifest agree ----------------

MANIFEST = Path(__file__).resolve().parents[1] / "docs" / "research" / "case_lists.json"


def test_lock_register_and_manifest_agree():
    m = json.loads(MANIFEST.read_text())
    hold = m["lists"]["holdout"]
    assert (hold["n_cases"], hold["sha256"]) == (runs.LOCKED_TEST_N, runs.LOCKED_TEST_SHA256) == tuple(protocol.param("locked_test_list"))
    sizes = {k: m["lists"][k]["n_cases"] for k in ("holdout", "validation", "training")}
    assert sizes == {"holdout": 250, "validation": 151, "training": 850} and sum(sizes.values()) == m["inputs"]["pool"]["n_cases"] == 1251
    assert m["lists"]["eligible"]["n_cases"] == 994 and m["lists"]["eligible"]["sha256"] in protocol.param("holdout_eligibility")
    assert hold["parent_sha256"] == m["lists"]["eligible"]["sha256"] == cl.ELIGIBLE_SHA256
    assert m["lists"]["validation"]["parent_sha256"] == cl.LEGACY_TEST_SHA256 and hold["sha256"] != cl.LEGACY_TEST_SHA256
    assert m["seeds"] == {k: protocol.param(k) for k in ("holdout_seed", "validation_split_seed")}
    assert (hold["params"]["seed"], m["lists"]["validation"]["params"]["seed"]) == (20261017, 20261018)
    assert "BraTS2021" not in MANIFEST.read_text()  # hashes only


@pytest.mark.skipif(not os.environ.get("PAPER_RESULTS_ROOT"), reason="needs PAPER_RESULTS_ROOT (external Kaggle export)")
def test_real_partition_is_reproducible_and_matches_the_written_lists():
    """IDs only: redraws in memory and checks every hash; nothing is written or printed."""
    root = Path(os.environ["PAPER_RESULTS_ROOT"]).expanduser()
    m = json.loads(MANIFEST.read_text())
    parts = cl.confirmatory_partition(cl.read_id_csv(root / "train_cases.csv"), cl.read_id_csv(root / "val_cases.csv"),
                                      protocol.param("exposure_excluded_cases"), holdout_seed=protocol.param("holdout_seed"),
                                      validation_seed=protocol.param("validation_split_seed"))
    for part in ("eligible", "holdout", "validation", "training"):
        assert parts["manifests"][part]["sha256"] == m["lists"][part]["sha256"], part
    for part, name in cl.LIST_FILES.items():
        assert cl.case_list_sha256(cl.read_id_csv(root / "case_lists" / name)) == m["lists"][part]["sha256"], name
    excluded = set(protocol.param("exposure_excluded_cases"))
    assert excluded <= set(parts["training"]) and not excluded & set(parts["holdout"])
