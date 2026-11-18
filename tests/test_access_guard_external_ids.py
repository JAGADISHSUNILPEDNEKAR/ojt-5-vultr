"""Item 20E: external identifiers never receive a disjoint clearance without a verified mapping.

All identifiers here are synthetic. BraTS 2021 IDs use the 9xxxx range (outside
the real 1,251-case pool), and external IDs are made-up strings in the shape of
other naming schemes. No real patient or case identifier is used.
"""

import json

import pytest

from ml.eval import idmap, runs
from ml.eval.caselists import case_list_sha256

LOCKED = [f"BraTS2021_{i:05d}" for i in range(90001, 90011)]
TRAIN = [f"BraTS2021_{i:05d}" for i in range(90100, 90110)]
SOURCE, VERSION = "synthetic crosswalk", "v1"


@pytest.fixture
def locked(monkeypatch):
    monkeypatch.setattr(runs, "LOCKED_TEST_N", len(LOCKED))
    monkeypatch.setattr(runs, "LOCKED_TEST_SHA256", case_list_sha256(LOCKED))
    return runs.LockedCaseList.from_ids(LOCKED)


@pytest.fixture
def log(tmp_path):
    return tmp_path / "access.jsonl"


def _entries(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


def _ask(ids, locked, log, **kwargs):
    return runs.check_case_access(ids, purpose="20E unit test", log_path=log, locked=locked, **kwargs)


def _crosswalk(rows, *, expected=None):
    return idmap.Crosswalk.from_rows(rows, expected_sha256=expected or idmap.crosswalk_sha256(rows),
                                     source=SOURCE, version=VERSION)


def _write_csv(tmp_path, rows, header="external_id,brats2021_id", name="xw.csv"):
    path = tmp_path / name
    path.write_text(header + "\n" + "".join(f"{e},{b}\n" for e, b in rows))
    return path


XW_ROWS = [
    ("SITEA-0001", TRAIN[0]),     # maps to a disjoint case
    ("SITEA-0002", TRAIN[1]),
    ("SITEB-0001", LOCKED[2]),    # maps to a locked hold-out case
    ("SITEC-0001", TRAIN[2]),     # conflicting: one external ID, two BraTS IDs
    ("SITEC-0001", TRAIN[3]),
]


# -- BraTS IDs behave exactly as before ---------------------------------------------

def test_brats_id_in_holdout_is_refused(locked, log):
    with pytest.raises(runs.AccessDenied, match="1 locked test case"):
        _ask(TRAIN[:2] + [LOCKED[0]], locked, log)
    assert _entries(log)[-1]["n_external"] == 0


def test_brats_id_outside_holdout_is_allowed(locked, log):
    record = _ask(TRAIN, locked, log)
    assert record["decision"] == "allowed_disjoint" and record["disjoint_basis"] == "direct_ids"
    assert record["n_external"] == 0 and "crosswalk_sha256" not in record


# -- external identifiers --------------------------------------------------------------

@pytest.mark.parametrize(
    "external",
    [
        "TCGA-XX-0000",              # TCIA-style patient ID
        "UPENN-GBM-99999",           # collection-style ID
        "BraTS-GLI-90001-000",       # BraTS 2023+ name that reuses a 2021 number of a locked case
        "BraTS21_90001",             # abbreviated year
        "brats2021-90001",           # hyphen instead of underscore
        "BraTS 2021 90001",          # spaces
        "EGD-0001",
    ],
)
def test_unmapped_external_id_is_refused_without_crosswalk(locked, log, external):
    with pytest.raises(runs.AccessDenied, match="no verified mapping"):
        _ask(TRAIN[:3] + [external], locked, log)
    entry = _entries(log)[-1]
    assert entry["decision"] == "refused" and entry["n_unresolved"] == 1 and entry["n_external"] == 1


def test_only_external_ids_without_crosswalk_are_refused(locked, log):
    with pytest.raises(runs.AccessDenied, match="unresolved 2"):
        _ask(["SITEZ-1", "SITEZ-2"], locked, log)


def test_external_id_mapped_to_disjoint_case_is_allowed_with_provenance(locked, log):
    xw = _crosswalk(XW_ROWS)
    record = _ask(["SITEA-0001", "SITEA-0002", TRAIN[5]], locked, log, crosswalk=xw)
    assert record["decision"] == "allowed_disjoint" and record["disjoint_basis"] == "crosswalk"
    assert record["n_mapped"] == 2 and record["n_unresolved"] == 0 and record["n_ambiguous"] == 0
    assert record["crosswalk_source"] == SOURCE and record["crosswalk_version"] == VERSION
    assert record["crosswalk_sha256"] == xw.sha256
    assert record["request_sha256"] == case_list_sha256([TRAIN[0], TRAIN[1], TRAIN[5]])


def test_external_id_mapped_to_holdout_case_is_refused(locked, log):
    with pytest.raises(runs.AccessDenied, match="1 locked test case"):
        _ask(["SITEA-0001", "SITEB-0001"], locked, log, crosswalk=_crosswalk(XW_ROWS))
    entry = _entries(log)[-1]
    assert entry["n_overlap_locked"] == 1 and entry["n_mapped"] == 2


def test_external_id_absent_from_crosswalk_is_refused(locked, log):
    with pytest.raises(runs.AccessDenied, match="unresolved 1, ambiguous 0"):
        _ask(["SITEA-0001", "SITEQ-0404"], locked, log, crosswalk=_crosswalk(XW_ROWS))


def test_conflicting_mapping_is_ambiguous_and_refused(locked, log):
    with pytest.raises(runs.AccessDenied, match="unresolved 0, ambiguous 1"):
        _ask(["SITEC-0001"], locked, log, crosswalk=_crosswalk(XW_ROWS))
    assert _entries(log)[-1]["n_ambiguous"] == 1


def test_mapping_to_multiple_subjects_including_a_locked_one_is_refused(locked, log):
    rows = [("SITED-0001", TRAIN[0]), ("SITED-0001", TRAIN[1]), ("SITED-0001", LOCKED[0])]
    xw = _crosswalk(rows)
    assert xw.resolve("SITED-0001")[0] is idmap.Resolution.AMBIGUOUS
    with pytest.raises(runs.AccessDenied, match="ambiguous 1"):
        _ask(["SITED-0001"], locked, log, crosswalk=xw)


def test_matching_is_exact_never_by_similarity(locked, log):
    xw = _crosswalk(XW_ROWS)
    for variant in ("sitea-0001", "SITEA-001", "SITEA_0001", "SITEA-00010"):
        assert xw.resolve(variant)[0] is idmap.Resolution.UNRESOLVED
        with pytest.raises(runs.AccessDenied, match="no verified mapping"):
            _ask([variant], locked, log, crosswalk=xw)


def test_two_entries_resolving_to_one_subject_are_malformed(locked, log):
    rows = [("SITEA-0001", TRAIN[0]), ("ALIAS-0001", TRAIN[0])]
    with pytest.raises(runs.AccessDenied, match="resolve to the same BraTS 2021 ID"):
        _ask(["SITEA-0001", "ALIAS-0001"], locked, log, crosswalk=_crosswalk(rows))
    with pytest.raises(runs.AccessDenied, match="resolve to the same BraTS 2021 ID"):
        _ask(["SITEA-0001", TRAIN[0]], locked, log, crosswalk=_crosswalk(rows))


def test_forged_crosswalk_object_is_refused(locked, log):
    with pytest.raises(runs.AccessDenied, match="crosswalk unavailable or unverified"):
        _ask(["SITEA-0001"], locked, log, crosswalk={"SITEA-0001": TRAIN[0]})


@pytest.mark.parametrize("forged", [
    # hand-built without from_rows: the hash does not cover the targets
    lambda: idmap.Crosswalk({"SITEB-0001": frozenset({TRAIN[0]})}, "0" * 64, SOURCE, VERSION),
    # a verified crosswalk whose target was swapped afterwards (a locked case relabelled as a training case)
    lambda: idmap.Crosswalk({"SITEB-0001": frozenset({TRAIN[0]})}, _crosswalk(XW_ROWS[2:3]).sha256, SOURCE, VERSION),
    # non-canonical target smuggled in with a matching hash
    lambda: idmap.Crosswalk({"SITEB-0001": frozenset({"BraTS-GLI-90003-000"})},
                            idmap.crosswalk_sha256([("SITEB-0001", "BraTS-GLI-90003-000")]), SOURCE, VERSION),
    # missing provenance
    lambda: idmap.Crosswalk({"SITEB-0001": frozenset({TRAIN[0]})},
                            idmap.crosswalk_sha256([("SITEB-0001", TRAIN[0])]), "", VERSION),
])
def test_hand_built_or_tampered_crosswalk_is_refused_at_use_time(locked, log, forged):
    with pytest.raises(runs.AccessDenied, match="crosswalk unavailable or unverified"):
        _ask(["SITEB-0001"], locked, log, crosswalk=forged())
    assert _entries(log)[-1]["decision"] == "refused"


@pytest.mark.parametrize("bad", [["SITEA-0001", ""], ["SITEA-0001", "line\nbreak"], ["90001"], "SITEA-0001", None])
def test_malformed_identifiers_fail_closed(locked, log, bad):
    with pytest.raises(runs.AccessDenied, match="malformed request"):
        _ask(bad, locked, log, crosswalk=_crosswalk(XW_ROWS))


def test_log_never_holds_identifiers(locked, log):
    xw = _crosswalk(XW_ROWS)
    _ask(["SITEA-0001", TRAIN[4]], locked, log, crosswalk=xw)
    for request in (["SITEB-0001"], ["SITEC-0001"], ["SITEQ-0404"], ["BraTS-GLI-90001-000"]):
        with pytest.raises(runs.AccessDenied):
            _ask(request, locked, log, crosswalk=xw)
    text = log.read_text()
    for token in ("SITE", "GLI", "brats2021_9", "BraTS2021_9"):
        assert token.lower() not in text.lower()


# -- the crosswalk itself ---------------------------------------------------------------

def test_crosswalk_loads_from_file(tmp_path):
    rows = XW_ROWS[:3]
    xw = idmap.Crosswalk.load(_write_csv(tmp_path, rows), expected_sha256=idmap.crosswalk_sha256(rows),
                              source=SOURCE, version=VERSION)
    assert xw.resolve("SITEA-0001") == (idmap.Resolution.MAPPED, frozenset({TRAIN[0]}))


def test_missing_crosswalk_is_refused(tmp_path):
    with pytest.raises(idmap.CrosswalkError, match="missing or unreadable"):
        idmap.Crosswalk.load(tmp_path / "absent.csv", expected_sha256="0" * 64, source=SOURCE, version=VERSION)


@pytest.mark.parametrize(
    "content, match",
    [
        (b"\xff\xfe\x00binary", "unreadable"),
        (b"", "header"),
        (b"external,brats\nSITEA-0001,BraTS2021_90100\n", "header"),
        (b"external_id,brats2021_id\nSITEA-0001,BraTS2021_90100,extra\n", "two fields"),
        (b"external_id,brats2021_id\nSITEA-0001,brats2021_90100\n", "canonical"),
        (b"external_id,brats2021_id\nSITEA-0001,90100\n", "canonical"),
        (b"external_id,brats2021_id\nBraTS2021_90100,BraTS2021_90100\n", "contains a BraTS 2021 ID"),
        (b"external_id,brats2021_id\n,BraTS2021_90100\n", "empty"),
        (b"external_id,brats2021_id\n", "empty"),
    ],
)
def test_corrupted_crosswalk_is_refused(tmp_path, content, match):
    path = tmp_path / "bad.csv"
    path.write_bytes(content)
    with pytest.raises(idmap.CrosswalkError, match=match):
        idmap.Crosswalk.load(path, expected_sha256="0" * 64, source=SOURCE, version=VERSION)


def test_duplicate_crosswalk_rows_are_refused():
    rows = [("SITEA-0001", TRAIN[0]), ("SITEA-0001", TRAIN[0])]
    with pytest.raises(idmap.CrosswalkError, match="repeats a row"):
        _crosswalk(rows)


def test_crosswalk_version_mismatch_is_refused(tmp_path):
    rows = XW_ROWS[:3]
    pinned = idmap.crosswalk_sha256(rows)
    edited = rows[:2] + [("SITEB-0001", TRAIN[9])]  # one target silently changed
    with pytest.raises(idmap.CrosswalkError, match="expected version"):
        idmap.Crosswalk.load(_write_csv(tmp_path, edited), expected_sha256=pinned, source=SOURCE, version=VERSION)


@pytest.mark.parametrize("kwargs", [
    {"expected_sha256": "", "source": SOURCE, "version": VERSION},
    {"expected_sha256": "ABC", "source": SOURCE, "version": VERSION},
    {"expected_sha256": "0" * 64, "source": " ", "version": VERSION},
    {"expected_sha256": "0" * 64, "source": SOURCE, "version": ""},
])
def test_crosswalk_requires_pinned_hash_source_and_version(kwargs):
    with pytest.raises(idmap.CrosswalkError):
        idmap.Crosswalk.from_rows(XW_ROWS[:1], **kwargs)


def test_crosswalk_hash_is_order_independent():
    assert idmap.crosswalk_sha256(XW_ROWS) == idmap.crosswalk_sha256(list(reversed(XW_ROWS)))


# -- callers of check_case_access ------------------------------------------------------------

def test_guarded_case_source_refuses_unmapped_external_ids(locked, log, tmp_path):
    from ml.train import data as d

    with pytest.raises(runs.AccessDenied, match="no verified mapping"):
        d.GuardedCaseSource(tmp_path, TRAIN[:2] + ["BraTS-GLI-90001-000"], mode="training", purpose="t",
                            log_path=log, locked=locked)
    source = d.GuardedCaseSource(tmp_path, TRAIN[:2], mode="training", purpose="t", log_path=log, locked=locked)
    assert source.access["decision"] == "allowed_disjoint"


def test_calibration_entry_point_refuses_unmapped_external_ids(locked, tmp_path):
    from ml.augment import calibration

    external = "SITEZ-0001"
    (tmp_path / external).mkdir()
    train_split = tmp_path / "train.csv"
    train_split.write_text("case_id\n" + "\n".join(TRAIN[:2] + [external]) + "\n")
    heldout_split = tmp_path / "heldout.csv"
    heldout_split.write_text("case_id\n" + "\n".join(LOCKED) + "\n")
    with pytest.raises(SystemExit, match="access refused: .*no verified mapping"):
        calibration.main(["--case-dir", str(tmp_path / external), "--train-split", str(train_split),
                          "--heldout-split", str(heldout_split), "--out", str(tmp_path / "out")])
