"""The protocol-freeze gate (prereg_v1.md §11).

Each test builds a throwaway git repository under pytest's tmp_path holding a
freeze manifest, a prereg register and a tag. The project repository is never
tagged. A frozen protocol is simulated by monkeypatching parameter statuses.
"""

import dataclasses
import json
import shutil
import subprocess

import pytest

from ml.eval import protocol, runs
from ml.eval.caselists import case_list_sha256

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")

LOCKED = [f"BraTS2021_{i:05d}" for i in range(1, 11)]
TRAIN = [f"BraTS2021_{i:05d}" for i in range(100, 120)]
TAG = "prereg-frozen-v1"


@pytest.fixture
def locked(monkeypatch):
    monkeypatch.setattr(runs, "LOCKED_TEST_N", len(LOCKED))
    monkeypatch.setattr(runs, "LOCKED_TEST_SHA256", case_list_sha256(LOCKED))
    return runs.LockedCaseList.from_ids(LOCKED)


def _set_params(monkeypatch, *, status=protocol.STATUS_FROZEN, open_key=None, overrides=None):
    """Give every parameter a value and `status` (one may be left open), consistent with the patched locked list."""
    params = []
    for p in protocol.PARAMS:
        value = p.value if p.value is not None else "decided-for-test"
        if p.key == "locked_test_list":
            value = (runs.LOCKED_TEST_N, runs.LOCKED_TEST_SHA256)
        if overrides and p.key in overrides:
            value = overrides[p.key]
        st = status
        if p.key == open_key:
            st, value = protocol.STATUS_OPEN, None
        params.append(dataclasses.replace(p, value=value, status=st))
    monkeypatch.setattr(protocol, "PARAMS", tuple(params))
    monkeypatch.setattr(protocol, "PARAMS_BY_KEY", {p.key: p for p in params})


@pytest.fixture
def frozen(locked, monkeypatch):
    _set_params(monkeypatch)
    return locked


def _git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
         "-c", "tag.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
        cwd=repo, check=True, capture_output=True,
    )


def make_repo(tmp_path, *, manifest="auto", prereg="auto", tag=TAG, annotated=True, extra_tags=()):
    repo = tmp_path / "repo"
    (repo / "docs" / "research").mkdir(parents=True)
    _git(repo, "init", "-q")
    if manifest == "auto":
        manifest = runs.build_freeze_manifest()
    if manifest is not None:
        (repo / runs.FREEZE_MANIFEST_RELPATH).write_text(manifest if isinstance(manifest, str) else json.dumps(manifest))
    if prereg == "auto":
        prereg = f"# prereg\n{protocol.REGISTER_BEGIN}\n{protocol.register_markdown()}\n{protocol.REGISTER_END}\n"
    (repo / runs.PREREG_RELPATH).write_text(prereg)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--no-verify", "-m", "freeze")
    if tag:
        _git(repo, *(["tag", "-a", tag, "-m", "freeze"] if annotated else ["tag", tag]))
    for other in extra_tags:
        _git(repo, "tag", "-a", other, "-m", "unrelated")
    return repo


def _ask(ids, locked, log, repo, ref=TAG):
    return runs.check_case_access(ids, purpose="gate test", log_path=log, locked=locked, approval_ref=ref, repo_root=repo)


# -- the one way in --------------------------------------------------------------

def test_valid_freeze_opens_locked_access_and_logs_it(frozen, tmp_path):
    repo = make_repo(tmp_path)
    runs.verify_freeze(TAG, frozen, repo)
    log = tmp_path / "access.jsonl"
    record = _ask(LOCKED, frozen, log, repo)
    assert record["decision"] == "allowed_locked_after_freeze" and record["n_overlap_locked"] == 10
    text = log.read_text()
    assert json.loads(text.splitlines()[-1])["decision"] == "allowed_locked_after_freeze"
    assert "brats2021" not in text.lower()


# -- tags ----------------------------------------------------------------------------

@pytest.mark.parametrize("ref", ["v1.0.0", "prereg-frozen", "prereg-frozen-v2", "prereg-frozen-v1 ", "", None])
def test_only_the_designated_tag_is_accepted(frozen, tmp_path, ref):
    repo = make_repo(tmp_path, extra_tags=("v1.0.0", "prereg-frozen", "prereg-frozen-v2"))
    with pytest.raises(runs.FreezeError, match="designated freeze tag"):
        runs.verify_freeze(ref, frozen, repo)
    with pytest.raises(runs.AccessDenied, match="designated freeze tag"):
        _ask(LOCKED, frozen, tmp_path / "access.jsonl", repo, ref)


def test_missing_designated_tag_is_refused(frozen, tmp_path):
    repo = make_repo(tmp_path, tag=None, extra_tags=("v1.0.0",))
    with pytest.raises(runs.FreezeError, match="git cat-file failed"):
        runs.verify_freeze(TAG, frozen, repo)


def test_lightweight_tag_is_refused(frozen, tmp_path):
    repo = make_repo(tmp_path, annotated=False)
    with pytest.raises(runs.FreezeError, match="annotated"):
        runs.verify_freeze(TAG, frozen, repo)


def test_not_a_git_repository_is_refused(frozen, tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(runs.FreezeError, match="git"):
        runs.verify_freeze(TAG, frozen, plain)


# -- the manifest at the tag -----------------------------------------------------

def test_tag_without_a_manifest_is_refused(frozen, tmp_path):
    repo = make_repo(tmp_path, manifest=None)
    with pytest.raises(runs.FreezeError, match="git show failed"):
        runs.verify_freeze(TAG, frozen, repo)


def _manifest(**changes):
    manifest = runs.build_freeze_manifest()
    for key, value in changes.items():
        if value is KeyError:
            manifest.pop(key)
        else:
            manifest[key] = value
    return manifest


@pytest.mark.parametrize(
    "make, reason",
    [
        (lambda: "{not json", "not valid JSON"),
        (lambda: "[]", "malformed"),
        (lambda: _manifest(protocol_version=KeyError), "malformed"),
        (lambda: {**_manifest(), "extra": 1}, "malformed"),
        (lambda: _manifest(freeze_tag="v1.0.0"), "different tag"),
        (lambda: _manifest(protocol_register_sha256="0" * 64), "register differs"),
        (lambda: _manifest(n_parameters=1), "register differs"),
        (lambda: _manifest(locked_test_list={"n": 10, "sha256": "0" * 64}), "locked-list identity"),
        (lambda: _manifest(locked_test_list={"n": 250, "sha256": runs.LOCKED_TEST_SHA256}), "locked-list identity"),
    ],
)
def test_bad_manifests_are_refused(frozen, tmp_path, make, reason):
    repo = make_repo(tmp_path, manifest=make())
    with pytest.raises(runs.FreezeError, match=reason):
        runs.verify_freeze(TAG, frozen, repo)


# -- protocol state ------------------------------------------------------------------

def test_register_changed_after_freezing_is_refused(frozen, tmp_path, monkeypatch):
    repo = make_repo(tmp_path)
    _set_params(monkeypatch, overrides={"failure_threshold": 0.4})  # edited after the tag
    with pytest.raises(runs.FreezeError, match="register differs"):
        runs.verify_freeze(TAG, frozen, repo)


def test_prereg_document_at_the_tag_must_carry_the_register(frozen, tmp_path):
    stale = f"{protocol.REGISTER_BEGIN}\n| stale |\n{protocol.REGISTER_END}\n"
    repo = make_repo(tmp_path, prereg=stale)
    with pytest.raises(runs.FreezeError, match="does not carry the current register"):
        runs.verify_freeze(TAG, frozen, repo)


def test_prereg_document_without_a_register_is_refused(frozen, tmp_path):
    repo = make_repo(tmp_path, prereg="# no register here\n")
    with pytest.raises(runs.FreezeError, match="no parameter register"):
        runs.verify_freeze(TAG, frozen, repo)


def test_an_unresolved_parameter_blocks_access_even_with_a_valid_tag(frozen, tmp_path, monkeypatch):
    repo = make_repo(tmp_path)
    _set_params(monkeypatch, open_key="epoch_budget")
    with pytest.raises(runs.FreezeError, match="1 protocol parameter"):
        runs.verify_freeze(TAG, frozen, repo)


def test_approved_but_not_frozen_is_refused(locked, tmp_path, monkeypatch):
    _set_params(monkeypatch, status=protocol.STATUS_APPROVED)
    with pytest.raises(runs.FreezeError, match="not frozen"):
        runs.verify_freeze(TAG, locked, tmp_path)


def test_locked_list_in_use_must_match(frozen, tmp_path):
    repo = make_repo(tmp_path)
    other = runs.LockedCaseList(frozen.ids, "f" * 64, "forged")
    with pytest.raises(runs.FreezeError, match="locked-list identity"):
        runs.verify_freeze(TAG, other, repo)


def test_protocol_locked_list_must_match_the_code(frozen, monkeypatch):
    _set_params(monkeypatch, overrides={"locked_test_list": (250, runs.LOCKED_TEST_SHA256)})
    with pytest.raises(runs.FreezeError, match="does not match"):
        runs.build_freeze_manifest()


# -- what stays the same ------------------------------------------------------------

def test_training_access_does_not_depend_on_the_freeze(frozen, tmp_path):
    record = _ask(TRAIN, frozen, tmp_path / "access.jsonl", tmp_path / "nowhere", ref=None)
    assert record["decision"] == "allowed_disjoint"


def test_every_refusal_is_logged_without_case_ids(frozen, tmp_path):
    repo = make_repo(tmp_path, annotated=False)
    log = tmp_path / "access.jsonl"
    for ref in ("v1.0.0", TAG):
        with pytest.raises(runs.AccessDenied):
            _ask(LOCKED[:3], frozen, log, repo, ref)
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["decision"] for e in entries] == ["refused", "refused"]
    assert "designated" in entries[0]["reason"] and "annotated" in entries[1]["reason"]
    assert "brats2021" not in log.read_text().lower()


def test_the_real_protocol_cannot_be_frozen_yet(monkeypatch):
    assert runs._protocol_state_error() == "the protocol is not frozen"  # nothing is open since G1-EVAL-A, and nothing is frozen
    with pytest.raises(runs.FreezeError, match="the protocol is not frozen"):
        runs.build_freeze_manifest()
    reopened = tuple(dataclasses.replace(x, status=protocol.STATUS_OPEN, value=None) if x.key == "external_case_count" else x
                     for x in protocol.PARAMS)
    monkeypatch.setattr(protocol, "PARAMS", reopened)
    assert runs._protocol_state_error() == "1 protocol parameter(s) are unresolved"
