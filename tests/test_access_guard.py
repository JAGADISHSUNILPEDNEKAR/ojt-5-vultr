"""Locked-test access guard: decisions on case IDs and hashes, never on names (prereg_v1.md §11)."""

import json
import os
from pathlib import Path

import pytest

from ml.eval import protocol, runs
from ml.eval.caselists import case_list_sha256
from ml.eval.results import load_case_ids

LOCKED = [f"BraTS2021_{i:05d}" for i in range(1, 11)]
TRAIN = [f"BraTS2021_{i:05d}" for i in range(100, 120)]


@pytest.fixture
def locked(monkeypatch):
    """A synthetic 10-case locked list, pinned the same way as the real one."""
    monkeypatch.setattr(runs, "LOCKED_TEST_N", len(LOCKED))
    monkeypatch.setattr(runs, "LOCKED_TEST_SHA256", case_list_sha256(LOCKED))
    return runs.LockedCaseList.from_ids(LOCKED)


@pytest.fixture
def log(tmp_path):
    return tmp_path / "access.jsonl"


def _entries(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


def _ask(ids, locked, log, **kwargs):
    return runs.check_case_access(ids, purpose="unit test", log_path=log, locked=locked, **kwargs)


# -- what must stay possible -------------------------------------------------

def test_disjoint_training_access_is_allowed_before_freeze(locked, log):
    assert not protocol.protocol_is_frozen()
    record = _ask(TRAIN, locked, log, cohort_label="train_850")
    assert record["decision"] == "allowed_disjoint" and record["n_overlap_locked"] == 0
    assert _entries(log)[0]["decision"] == "allowed_disjoint"


# -- what must be refused before freezing ----------------------------------------

@pytest.mark.parametrize("label", ["brats2021_test250", "brats2021_selection250", "validation", "", "anything"])
def test_renamed_cohorts_cannot_reach_locked_cases(locked, log, label):
    with pytest.raises(runs.AccessDenied, match="locked test case"):
        _ask(LOCKED, locked, log, cohort_label=label)
    assert _entries(log)[-1]["decision"] == "refused"


@pytest.mark.parametrize(
    "request_ids, n_overlap",
    [
        (list(reversed(LOCKED)), 10),           # reordered full list
        (LOCKED[3:4], 1),                        # one-case subset
        (LOCKED[:5], 5),                         # partial subset
        (TRAIN + LOCKED[:2], 2),                 # superset: training plus two locked cases
        (TRAIN[:3] + LOCKED + TRAIN[3:6], 10),   # interleaved superset
    ],
)
def test_any_overlap_is_refused_and_counted(locked, log, request_ids, n_overlap):
    with pytest.raises(runs.AccessDenied):
        _ask(request_ids, locked, log)
    entry = _entries(log)[-1]
    assert entry["decision"] == "refused" and entry["n_overlap_locked"] == n_overlap


@pytest.mark.parametrize(
    "alias",
    [
        "/data/BraTS2021_00003/BraTS2021_00003_flair.nii.gz",
        "brats2021_00003",
        "  BRATS2021_00003  ",
        "BraTS2021_00003_seg",
    ],
)
def test_paths_and_case_variants_of_a_locked_id_are_caught(locked, log, alias):
    with pytest.raises(runs.AccessDenied, match="1 locked test case"):
        _ask(TRAIN[:2] + [alias], locked, log)


@pytest.mark.parametrize(
    "bad",
    [
        TRAIN[:3] + [TRAIN[0]],                       # exact duplicate
        TRAIN[:3] + [" " + TRAIN[1].lower()],         # duplicate after normalisation
        [],                                           # empty
        "BraTS2021_99999",                            # a single string, not a list (99999: synthetic, outside the BraTS 2021 pool)
        None,
        TRAIN[:2] + [None],                           # non-string entry
        TRAIN[:2] + [""],                             # empty entry
        TRAIN[:2] + ["00003"],                        # bare number could alias a locked case
        TRAIN[:2] + ["BraTS2021_00003+BraTS2021_99999"],  # two IDs in one entry
        TRAIN[:2] + ["BraTS2021_99999\nBraTS2021_00003"],  # embedded newline
    ],
)
def test_malformed_requests_fail_closed_even_when_disjoint(locked, log, bad):
    with pytest.raises(runs.AccessDenied, match="malformed request"):
        _ask(bad, locked, log)
    assert _entries(log)[-1]["decision"] == "refused"


def test_approval_ref_alone_does_not_open_access_before_freeze(locked, log):
    with pytest.raises(runs.AccessDenied, match="freeze is not verified: the protocol is not frozen"):
        _ask(LOCKED, locked, log, approval_ref=protocol.param("freeze_tag"))


def test_caller_cannot_assert_freeze():
    with pytest.raises(TypeError):
        runs.check_case_access(LOCKED, purpose="x", log_path="unused", protocol_frozen=True)  # no such argument


# After-freeze behaviour (designated tag, manifest, hashes) is tested in tests/test_freeze_gate.py.


# -- the locked list itself ----------------------------------------------------

def _write(tmp_path, text, name="locked.csv"):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_locked_list_loads_from_file_in_any_order(locked, tmp_path):
    path = _write(tmp_path, "case_id\n" + "\n".join(reversed(LOCKED)) + "\n")
    assert runs.LockedCaseList.load(path).sha256 == locked.sha256


@pytest.mark.parametrize(
    "content",
    [
        "",                                                    # empty file
        "id\n" + "\n".join(LOCKED) + "\n",                     # wrong header
        "case_id,split\n" + "\n".join(f"{i},test" for i in LOCKED) + "\n",  # extra column
        "case_id\n" + "\n".join(LOCKED[:-1]) + "\n",           # one case missing
        "case_id\n" + "\n".join(LOCKED + [LOCKED[0]]) + "\n",  # duplicate
        "case_id\n" + "\n".join(LOCKED[:-1] + ["BraTS2021_09999"]) + "\n",  # right count, wrong cases
    ],
)
def test_malformed_or_unverifiable_locked_lists_are_rejected(locked, tmp_path, content):
    with pytest.raises(runs.LockedListError):
        runs.LockedCaseList.load(_write(tmp_path, content))


def test_unreadable_locked_list_is_rejected(locked, tmp_path):
    with pytest.raises(runs.LockedListError):
        runs.LockedCaseList.load(tmp_path / "missing.csv")
    binary = tmp_path / "binary.csv"
    binary.write_bytes(b"case_id\n\xff\xfe\x00\n")
    with pytest.raises(runs.LockedListError):
        runs.LockedCaseList.load(binary)


def test_no_configured_list_refuses_even_training_access(locked, log, monkeypatch):
    monkeypatch.delenv(runs.LOCKED_LIST_ENV, raising=False)
    monkeypatch.delenv(runs.RESULTS_ROOT_ENV, raising=False)
    with pytest.raises(runs.AccessDenied, match="locked list unavailable"):
        runs.check_case_access(TRAIN, purpose="training", log_path=log)  # no `locked` passed
    assert _entries(log)[-1]["decision"] == "refused"


def test_hand_built_or_tampered_list_is_refused(locked, log):
    forged = runs.LockedCaseList(frozenset(LOCKED[:9] + ["BraTS2021_09999"]), locked.sha256, "forged")
    with pytest.raises(runs.AccessDenied, match="unverified"):
        _ask(TRAIN, forged, log)
    with pytest.raises(runs.AccessDenied, match="unverified"):
        _ask(TRAIN, {"not": "a list"}, log)


def test_missing_purpose_is_refused(locked, log):
    with pytest.raises(runs.AccessDenied, match="purpose"):
        runs.check_case_access(TRAIN, purpose=" ", log_path=log, locked=locked)


# -- logging -------------------------------------------------------------------

def test_log_holds_counts_and_hashes_never_case_ids(locked, log):
    _ask(TRAIN, locked, log)
    with pytest.raises(runs.AccessDenied):
        _ask(TRAIN + LOCKED[:4], locked, log)
    with pytest.raises(runs.AccessDenied):
        _ask(TRAIN[:2] + [TRAIN[0]], locked, log)
    text = log.read_text()
    assert "brats2021" not in text.lower()  # no case ID in any form (digits alone could occur in hashes or timestamps)
    assert [e["decision"] for e in _entries(log)] == ["allowed_disjoint", "refused", "refused"]
    assert _entries(log)[1]["request_sha256"] == case_list_sha256(TRAIN + LOCKED[:4])


def test_unwritable_log_fails_closed(locked, tmp_path):
    log_dir = tmp_path / "is_a_directory"
    log_dir.mkdir()
    with pytest.raises(runs.AccessDenied, match="could not be written"):
        _ask(TRAIN, locked, log_dir)
    with pytest.raises(runs.AccessDenied, match="could not be logged"):
        _ask(LOCKED, locked, log_dir)


# -- the real locked list (external, skipped without PAPER_RESULTS_ROOT) --------------
# Since 2026-10-17 the locked list is the confirmatory hold-out, not the legacy 250
# (which became validation and training cases). IDs are used, never printed.

@pytest.mark.skipif(not os.environ.get("PAPER_RESULTS_ROOT"), reason="needs PAPER_RESULTS_ROOT (external Kaggle export)")
def test_real_locked_list_verifies_and_blocks_the_known_bypass(tmp_path):
    from ml.eval import caselists as cl

    root = Path(os.environ["PAPER_RESULTS_ROOT"]).expanduser()
    real = runs.LockedCaseList.load()  # default: $PAPER_RESULTS_ROOT/case_lists/confirmatory_holdout.csv
    assert len(real.ids) == 250 and real.sha256 == runs.LOCKED_TEST_SHA256
    lists = {part: cl.read_id_csv(root / "case_lists" / name) for part, name in cl.LIST_FILES.items()}
    log = tmp_path / "access.jsonl"
    for label in ("brats2021_selection250", "training", "validation"):  # the hold-out is refused under any label
        with pytest.raises(runs.AccessDenied):
            runs.check_case_access(lists["holdout"], purpose="bypass regression", log_path=log, cohort_label=label)
    with pytest.raises(runs.AccessDenied):  # one hold-out case hidden in a training request
        runs.check_case_access(lists["training"] + lists["holdout"][:1], purpose="training", log_path=log)
    with pytest.raises(runs.AccessDenied):  # the legacy 1,001 contain the hold-out
        runs.check_case_access(load_case_ids(root / "train_cases.csv"), purpose="training", log_path=log)
    for part in ("training", "validation"):
        assert runs.check_case_access(lists[part], purpose=part, log_path=log)["decision"] == "allowed_disjoint"
    legacy_250 = load_case_ids(root / "val_cases.csv")  # now validation + training, no longer locked
    assert runs.check_case_access(legacy_250, purpose="validation", log_path=log)["decision"] == "allowed_disjoint"
    assert "BraTS2021" not in log.read_text()  # the log holds counts and hashes, never IDs
