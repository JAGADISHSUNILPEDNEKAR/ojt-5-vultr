"""Run status and locked-test access control (RRD PR-03, RP-11, RP-12).

Run status
----------
A run moves through PLANNED -> RUNNING -> COMPLETED or FAILED. Any of those
can become INVALIDATED, with a reason; nothing is deleted. A retry is a new
run that cites the one it repeats.

Locked-test access control
--------------------------
`check_case_access` decides on the case IDs a caller is about to read, never
on a cohort name. Each requested entry is normalised (a BraTS 2021 ID is
extracted from any path or label containing one) and intersected with the
locked test list. An entry that is not a BraTS 2021 ID (an external identifier)
is refused unless a verified crosswalk (`ml.eval.idmap`) maps it to exactly one
BraTS 2021 ID: an identifier whose relationship to the hold-out is unknown is
never treated as disjoint (Item 20E). That list is accepted only if its count and canonical
SHA-256 match the values pinned here (prereg_v1.md §4.1). Any overlap is
refused unless `verify_freeze` passes: no unresolved parameter, every
parameter frozen, the *designated* annotated freeze tag, a freeze manifest at
that tag whose register and locked-list hashes match the current protocol
and list, and the prereg document at the tag carrying the same register. The
caller can assert none of these. Anything that cannot be
verified — no list configured, an unreadable or malformed list, a hash
mismatch, a malformed request, an unwritable log — fails closed. Every
decision is appended to a JSON-lines log as counts and hashes, never as case
IDs or image data.

What this is not: a security boundary against someone editing this code. It
stops mislabelled and accidental access. Nor does it make the hold-out
scientifically independent: that rests on the exposure history, which is
outcome-unseen only according to the available records
(confirmatory_cohort_proposal.md §2).
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from ml.eval import protocol
from ml.eval.caselists import case_list_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]


class RunStatus(str, Enum):
    PLANNED = "PLANNED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    INVALIDATED = "INVALIDATED"


ALLOWED_TRANSITIONS = {
    RunStatus.PLANNED: {RunStatus.RUNNING, RunStatus.INVALIDATED},
    RunStatus.RUNNING: {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.INVALIDATED},
    RunStatus.COMPLETED: {RunStatus.INVALIDATED},
    RunStatus.FAILED: {RunStatus.INVALIDATED},
    RunStatus.INVALIDATED: set(),
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RunRecord:
    run_id: str
    model_id: str
    seed: int
    config_sha256: str
    case_list_sha256: dict
    status: RunStatus = RunStatus.PLANNED
    retry_of: str | None = None
    history: list = field(default_factory=list)

    def transition(self, new: RunStatus, *, reason: str = "", when: str | None = None) -> None:
        new = RunStatus(new)
        if new not in ALLOWED_TRANSITIONS[self.status]:
            raise ValueError(f"{self.run_id}: {self.status.value} -> {new.value} is not allowed")
        if new is RunStatus.INVALIDATED and not reason.strip():
            raise ValueError("invalidating a run requires a reason")
        self.history.append({"from": self.status.value, "to": new.value, "reason": reason, "at": when or _now()})
        self.status = new

    def as_dict(self) -> dict:
        return {**asdict(self), "status": self.status.value}


# -- locked-test access control ---------------------------------------------

# The outcome-unseen internal confirmatory hold-out (S13), drawn ID-only on
# 2026-10-17 by `caselists.write_confirmatory_lists` (holdout_seed 20261017),
# pinned by count and canonical hash (docs/research/case_lists.json). Until then
# this pinned the legacy 250 (c8396c22...), now validation and training cases.
LOCKED_TEST_N = 250
LOCKED_TEST_SHA256 = "e095427960545d10537fa8ce329fc54f2615f6a9c32a9b44e2453f972268c42b"
LOCKED_LIST_ENV = "PAPER_LOCKED_TEST_LIST"
RESULTS_ROOT_ENV = "PAPER_RESULTS_ROOT"
LOCKED_LIST_RELPATH = "case_lists/confirmatory_holdout.csv"  # under $PAPER_RESULTS_ROOT, outside git

_BRATS2021_ID = re.compile(r"brats2021_(\d{5})", re.IGNORECASE)
_BARE_NUMBER = re.compile(r"\d{1,5}")
_TAG_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}")


class LockedListError(PermissionError):
    """The locked list is missing, malformed or does not match its pinned hash."""


class AccessDenied(PermissionError):
    """A request was refused; the refusal has been logged (or could not be, which is also refused)."""


def normalize_case_id(raw) -> str:
    """Canonical form of one requested entry.

    Any entry containing a BraTS 2021 ID (a path, a filename, a label in any
    letter case) becomes ``BraTS2021_NNNNN``; other IDs are kept, stripped.
    Keeping an ID is not clearing it: `check_case_access` refuses any kept
    (non-BraTS) ID unless a verified crosswalk maps it. Bare numbers are
    refused because they could alias a BraTS 2021 ID. Error messages never
    echo the entry.
    """
    if not isinstance(raw, str):
        raise ValueError("a case ID must be a string")
    text = raw.strip()
    if not text or any(ch in text for ch in "\n\r\t"):
        raise ValueError("a case ID must be a non-empty single-line string")
    found = {m for m in _BRATS2021_ID.findall(text)}
    if len(found) > 1:
        raise ValueError("an entry contains more than one BraTS 2021 ID")
    if found:
        return f"BraTS2021_{found.pop()}"
    if _BARE_NUMBER.fullmatch(text):
        raise ValueError("a bare numeric ID is ambiguous")
    return text


def canonical_request(case_ids) -> list[str]:
    """Normalise every entry; refuse non-lists, empty requests and duplicates after normalisation."""
    if isinstance(case_ids, (str, bytes)) or case_ids is None:
        raise ValueError("pass a list of case IDs, not a single value")
    entries = list(case_ids)
    if not entries:
        raise ValueError("empty request")
    normalised = [normalize_case_id(entry) for entry in entries]
    duplicates = sum(n - 1 for n in Counter(normalised).values() if n > 1)
    if duplicates:
        raise ValueError(f"{duplicates} duplicate case ID(s) after normalisation")
    return sorted(normalised)


@dataclass(frozen=True)
class LockedCaseList:
    ids: frozenset
    sha256: str
    source: str

    @classmethod
    def from_ids(cls, ids, *, source: str = "in-memory") -> "LockedCaseList":
        """Accept a list only if its count and canonical hash match the pinned values."""
        try:
            canonical = canonical_request(ids)
        except ValueError as exc:
            raise LockedListError(f"locked list is malformed: {exc}") from None
        if len(canonical) != LOCKED_TEST_N:
            raise LockedListError(f"locked list has {len(canonical)} IDs, expected {LOCKED_TEST_N}")
        digest = case_list_sha256(canonical)
        if digest != LOCKED_TEST_SHA256:
            raise LockedListError("locked list does not match its pinned SHA-256")
        return cls(frozenset(canonical), digest, source)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "LockedCaseList":
        """Read a one-column CSV (header `case_id`) and verify it.

        Without `path`: $PAPER_LOCKED_TEST_LIST, else $PAPER_RESULTS_ROOT/case_lists/confirmatory_holdout.csv.
        No configured list is an error, not a free pass.
        """
        if path is None:
            if os.environ.get(LOCKED_LIST_ENV):
                path = os.environ[LOCKED_LIST_ENV]
            elif os.environ.get(RESULTS_ROOT_ENV):
                path = Path(os.environ[RESULTS_ROOT_ENV]) / LOCKED_LIST_RELPATH
            else:
                raise LockedListError(f"no locked list configured: set {LOCKED_LIST_ENV} or {RESULTS_ROOT_ENV}")
        path = Path(path).expanduser()
        try:
            with open(path, newline="", encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            raise LockedListError(f"locked list unreadable ({type(exc).__name__})") from None
        if not rows or [c.strip() for c in rows[0]] != ["case_id"]:
            raise LockedListError("locked list must have exactly one column headed 'case_id'")
        if any(len(row) != 1 for row in rows[1:]):
            raise LockedListError("locked list rows must have exactly one field")
        return cls.from_ids([row[0] for row in rows[1:]], source=str(path))


def _verify(locked) -> None:
    """Re-check a list at use time, so a hand-built LockedCaseList cannot slip through."""
    if not isinstance(locked, LockedCaseList):
        raise LockedListError("no verified locked list")
    if len(locked.ids) != LOCKED_TEST_N or case_list_sha256(locked.ids) != LOCKED_TEST_SHA256 or locked.sha256 != LOCKED_TEST_SHA256:
        raise LockedListError("locked list does not match its pinned SHA-256")


# -- protocol freeze ------------------------------------------------------------

FREEZE_MANIFEST_RELPATH = "docs/research/protocol_freeze.json"
PREREG_RELPATH = "docs/research/prereg_v1.md"
MANIFEST_KEYS = frozenset({"freeze_tag", "protocol_version", "protocol_register_sha256", "n_parameters", "locked_test_list"})


class FreezeError(PermissionError):
    """The protocol freeze could not be verified."""


def _protocol_state_error() -> str | None:
    unresolved = protocol.unresolved_keys()
    if unresolved:
        return f"{len(unresolved)} protocol parameter(s) are unresolved"
    if not protocol.protocol_is_frozen():
        return "the protocol is not frozen"
    return None


def _designated_tag() -> str:
    try:
        tag = protocol.param("freeze_tag")
    except LookupError:
        raise FreezeError("no freeze tag is designated in the protocol") from None
    if not isinstance(tag, str) or not _TAG_NAME.fullmatch(tag) or ".." in tag:
        raise FreezeError("the designated freeze tag name is invalid")
    return tag


def _locked_identity() -> dict:
    return {"n": LOCKED_TEST_N, "sha256": LOCKED_TEST_SHA256}


def build_freeze_manifest() -> dict:
    """The manifest committed at freezing. Refuses unless the protocol is fully frozen and consistent."""
    problem = _protocol_state_error()
    if problem:
        raise FreezeError(f"cannot build a freeze manifest: {problem}")
    if tuple(protocol.param("locked_test_list")) != (LOCKED_TEST_N, LOCKED_TEST_SHA256):
        raise FreezeError("protocol locked_test_list does not match ml.eval.runs LOCKED_TEST_N / LOCKED_TEST_SHA256")
    return {
        "freeze_tag": _designated_tag(),
        "protocol_version": protocol.PROTOCOL_VERSION,
        "protocol_register_sha256": protocol.register_sha256(),
        "n_parameters": len(protocol.PARAMS),
        "locked_test_list": _locked_identity(),
    }


def _git(repo_root: Path, *args: str) -> str:
    try:
        result = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        raise FreezeError("git is unavailable") from None
    if result.returncode != 0:
        raise FreezeError(f"git {args[0]} failed")
    return result.stdout


def verify_freeze(approval_ref: str | None, locked: "LockedCaseList", repo_root: str | Path | None = None) -> None:
    """Raise FreezeError unless every freeze condition holds. Each check fails closed.

    1. no unresolved parameter, and every parameter is frozen;
    2. `approval_ref` is exactly the designated freeze tag;
    3. that tag exists and is annotated;
    4. its commit contains a well-formed freeze manifest naming the same tag;
    5. the current protocol register hashes to the manifest's value;
    6. the prereg document at the tag carries exactly the current register;
    7. the locked list in use, the code constants, the protocol parameter and
       the manifest all agree on (n, SHA-256).
    """
    repo_root = Path(repo_root) if repo_root is not None else REPO_ROOT
    problem = _protocol_state_error()
    if problem:
        raise FreezeError(problem)
    tag = _designated_tag()
    if approval_ref != tag:
        raise FreezeError("the approval reference is not the designated freeze tag")
    if _git(repo_root, "cat-file", "-t", f"refs/tags/{tag}").strip() != "tag":
        raise FreezeError("the freeze tag is not an annotated tag")
    try:
        manifest = json.loads(_git(repo_root, "show", f"refs/tags/{tag}^{{commit}}:{FREEZE_MANIFEST_RELPATH}"))
    except json.JSONDecodeError:
        raise FreezeError("the freeze manifest at the tag is not valid JSON") from None
    if not isinstance(manifest, dict) or set(manifest) != MANIFEST_KEYS:
        raise FreezeError("the freeze manifest at the tag is malformed")
    if manifest["freeze_tag"] != tag:
        raise FreezeError("the freeze manifest names a different tag")
    if manifest["protocol_register_sha256"] != protocol.register_sha256() or manifest["n_parameters"] != len(protocol.PARAMS):
        raise FreezeError("the protocol register differs from the frozen register")
    prereg = _git(repo_root, "show", f"refs/tags/{tag}^{{commit}}:{PREREG_RELPATH}")
    try:
        start = prereg.index(protocol.REGISTER_BEGIN) + len(protocol.REGISTER_BEGIN)
        frozen_register = prereg[start : prereg.index(protocol.REGISTER_END)].strip()
    except ValueError:
        raise FreezeError("the prereg document at the tag has no parameter register") from None
    if frozen_register != protocol.register_markdown():
        raise FreezeError("the prereg document at the tag does not carry the current register")
    identity = _locked_identity()
    if (
        manifest["locked_test_list"] != identity
        or tuple(protocol.param("locked_test_list")) != (identity["n"], identity["sha256"])
        or locked.sha256 != identity["sha256"]
        or len(locked.ids) != identity["n"]
    ):
        raise FreezeError("the locked-list identity differs between the manifest, the protocol and the list in use")


def _append(log_path, entry: dict) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


def _safe_count(case_ids) -> int | None:
    try:
        return None if isinstance(case_ids, (str, bytes)) else len(case_ids)
    except TypeError:
        return None


def check_case_access(case_ids, *, purpose: str, log_path, locked: LockedCaseList | None = None,
                      approval_ref: str | None = None, cohort_label: str = "", script: str = "",
                      git_head: str = "", repo_root: str | Path | None = None, crosswalk=None) -> dict:
    """Decide whether a caller may read data for `case_ids`, and log the decision.

    - Disjoint from the locked list: allowed at any time (training, validation).
    - Any overlap (a subset, the full list in any order, a superset, under any
      label): refused unless `verify_freeze` passes for `approval_ref`.
    - An entry that is not a BraTS 2021 ID (an external identifier) counts only
      through a verified `crosswalk` (`ml.eval.idmap.Crosswalk`) that maps it to
      exactly one BraTS 2021 ID. Without a crosswalk, absent from it, or mapped
      to more than one ID: refused, because overlap cannot be established.
      "Not known to overlap" is never "disjoint" (Item 20E).
    - Anything unverifiable: refused.

    `cohort_label` is recorded for the audit trail only; it never affects the
    decision. Returns the log entry for an allowed request; raises
    `AccessDenied` otherwise. The log holds counts, hashes and the crosswalk's
    source, version and SHA-256, never identifiers.
    """
    from ml.eval.idmap import Crosswalk, CrosswalkError, Resolution, is_canonical_brats2021

    entry = {"at": _now(), "purpose": purpose, "cohort_label": cohort_label, "script": script,
             "git_head": git_head, "approval_ref": approval_ref, "locked_list_sha256": LOCKED_TEST_SHA256}

    def refuse(reason: str, **extra):
        record = {**entry, **extra, "decision": "refused", "reason": reason}
        try:
            _append(log_path, record)
        except OSError:
            raise AccessDenied(f"{reason} (and the refusal could not be logged)") from None
        raise AccessDenied(reason)

    if not isinstance(purpose, str) or not purpose.strip():
        refuse("a purpose is required", n_requested=_safe_count(case_ids))
    try:
        locked = locked if locked is not None else LockedCaseList.load()
        _verify(locked)
    except LockedListError as exc:
        refuse(f"locked list unavailable or unverified: {exc}", n_requested=_safe_count(case_ids))
    try:
        normalised = canonical_request(case_ids)
    except ValueError as exc:
        refuse(f"malformed request: {exc}", n_requested=_safe_count(case_ids))

    if crosswalk is not None:
        try:
            if not isinstance(crosswalk, Crosswalk):
                raise CrosswalkError("not a crosswalk")
            crosswalk.verify()
        except CrosswalkError:
            refuse("crosswalk unavailable or unverified", n_requested=len(normalised))
    external = [e for e in normalised if not is_canonical_brats2021(e)]
    request = [e for e in normalised if is_canonical_brats2021(e)]
    counts = {r.value: 0 for r in (Resolution.MAPPED, Resolution.UNRESOLVED, Resolution.AMBIGUOUS)}
    for ext in external:
        outcome, targets = crosswalk.resolve(ext) if crosswalk is not None else (Resolution.UNRESOLVED, frozenset())
        counts[outcome.value] += 1
        if outcome is Resolution.MAPPED:
            request.extend(targets)
    entry.update(n_external=len(external), n_mapped=counts["mapped"], n_unresolved=counts["unresolved"],
                 n_ambiguous=counts["ambiguous"])
    if crosswalk is not None:
        entry.update(crosswalk.provenance())
    if counts["unresolved"] or counts["ambiguous"]:
        refuse(f"{counts['unresolved'] + counts['ambiguous']} identifier(s) have no verified mapping to a single "
               f"BraTS 2021 ID (unresolved {counts['unresolved']}, ambiguous {counts['ambiguous']}); "
               "overlap with the locked list cannot be established", n_requested=len(normalised))
    if len(set(request)) != len(request):
        refuse("malformed request: two entries resolve to the same BraTS 2021 ID", n_requested=len(normalised))
    request = sorted(request)

    overlap = locked.ids.intersection(request)
    entry.update(n_requested=len(request), n_overlap_locked=len(overlap), request_sha256=case_list_sha256(request),
                 disjoint_basis="crosswalk" if external else "direct_ids")
    if not overlap:
        decision = "allowed_disjoint"
    else:
        try:
            verify_freeze(approval_ref, locked, repo_root)
        except FreezeError as exc:
            refuse(f"request includes {len(overlap)} locked test case(s) and the freeze is not verified: {exc}")
        decision = "allowed_locked_after_freeze"
    record = {**entry, "decision": decision}
    try:
        _append(log_path, record)
    except OSError:
        raise AccessDenied("access log could not be written; refusing") from None
    return record


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Protocol freeze: build the manifest, or check whether the freeze verifies")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--print-freeze-manifest", action="store_true", help="print the manifest to commit at freezing (refuses unless frozen)")
    group.add_argument("--check-freeze", action="store_true", help="verify the freeze against the designated tag and the configured locked list")
    args = parser.parse_args()
    try:
        if args.print_freeze_manifest:
            print(json.dumps(build_freeze_manifest(), indent=2, sort_keys=True))
        else:
            verify_freeze(_designated_tag(), LockedCaseList.load())
            print("freeze verified")
    except (FreezeError, LockedListError) as exc:
        print(f"NOT VERIFIED: {exc}", file=sys.stderr)
        sys.exit(1)
