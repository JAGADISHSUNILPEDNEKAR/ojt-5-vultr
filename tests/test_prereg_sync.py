"""prereg_v1.md and ml/eval/protocol.py must describe the same parameters with the same status."""

from pathlib import Path

from ml.eval import protocol

PREREG = Path(__file__).resolve().parents[1] / "docs" / "research" / "prereg_v1.md"


def _register_block() -> str:
    text = PREREG.read_text()
    start = text.index(protocol.REGISTER_BEGIN) + len(protocol.REGISTER_BEGIN)
    return text[start : text.index(protocol.REGISTER_END)].strip()


def test_register_matches_protocol_module():
    assert _register_block() == protocol.register_markdown(), (
        "prereg_v1.md §15 is out of date: run `python -m ml.eval.protocol --write-register docs/research/prereg_v1.md`"
    )


def test_approval_checklist_names_real_keys_and_every_unresolved_one():
    import fnmatch
    import re

    checklist = re.split(r"^## 16\. .*$", PREREG.read_text(), maxsplit=1, flags=re.M)[1]  # §16, whatever its title
    named = set(re.findall(r"`([a-z0-9_*]+)`", checklist))
    for pattern in named:
        assert fnmatch.filter(protocol.PARAMS_BY_KEY, pattern), f"§16 names unknown key `{pattern}`"
    unresolved = {p.key for p in protocol.PARAMS if p.review_status == "UNRESOLVED"}
    assert unresolved <= named, f"§16 omits UNRESOLVED keys {sorted(unresolved - named)}"


def test_every_parameter_appears_in_exactly_one_decision_row():
    import fnmatch
    import re

    section = re.split(r"^## 16\. .*$", PREREG.read_text(), maxsplit=1, flags=re.M)[1]
    rows = [line for line in section.splitlines() if line.startswith("| **")]
    patterns_per_row = [set(re.findall(r"`([a-z0-9_*]+)`", row)) for row in rows]
    for key in protocol.PARAMS_BY_KEY:
        hits = sum(1 for patterns in patterns_per_row if any(fnmatch.fnmatch(key, pat) for pat in patterns))
        assert hits == 1, f"`{key}` appears in {hits} decision rows (expected exactly 1)"


def test_document_never_claims_preregistration_until_frozen():
    # Was conditional on "nothing approved"; approvals exist since 2026-10-17, so the
    # invariant is now: until the protocol is frozen, the document says it is not a
    # pre-registration, and the register marks APPROVED exactly the approved keys.
    text = PREREG.read_text()
    if not protocol.protocol_is_frozen():
        assert "not a pre-registration" in text and "PROPOSAL" in text
    n_approved = sum(1 for p in protocol.PARAMS if p.review_status == "APPROVED")
    assert _register_block().count("**APPROVED**") == n_approved
