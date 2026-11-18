"""External-identifier crosswalks for the locked-test access guard (Item 20E, Workstream C).

The guard (`ml.eval.runs.check_case_access`) decides on BraTS 2021 IDs. An
identifier from another source (a TCIA PatientID, an institutional ID, a
BraTS 2023+ name) says nothing about the locked hold-out until a verified
crosswalk maps it to a BraTS 2021 ID. Without one, the guard must not call it
disjoint. This module supplies the crosswalk and the per-entry resolution. It
holds no mapping of its own and ships no data.

A crosswalk is accepted only when:

- it is a UTF-8 CSV whose header is exactly `external_id,brats2021_id`;
- every `brats2021_id` is a canonical `BraTS2021_NNNNN`;
- every `external_id` is a non-empty single-line string that is **not**
  itself a BraTS 2021 ID (such entries need no mapping);
- no row is repeated (a repeated row means the file was assembled carelessly);
- its canonical SHA-256 equals the hash the caller expects (`expected_sha256`),
  which is how a version is pinned; a different or edited file is refused;
- the caller names its source and version, which are logged.

Resolution of one external entry, matched exactly (after trimming outer
whitespace only; never by similarity, case-folding or format guessing):

- `MAPPED`: exactly one BraTS 2021 ID;
- `AMBIGUOUS`: two or more distinct BraTS 2021 IDs (conflicting rows);
- `UNRESOLVED`: absent from the crosswalk.

Only `MAPPED` entries can contribute to a disjoint decision.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

CROSSWALK_HEADER = ("external_id", "brats2021_id")
_CANONICAL_BRATS2021 = re.compile(r"BraTS2021_\d{5}")
_ANY_BRATS2021 = re.compile(r"brats2021_\d{5}", re.IGNORECASE)
_SHA256 = re.compile(r"[0-9a-f]{64}")


class CrosswalkError(PermissionError):
    """The crosswalk is missing, unreadable, malformed, or not the expected version."""


class Resolution(str, Enum):
    BRATS_DIRECT = "brats_direct"   # the entry already names a BraTS 2021 ID
    MAPPED = "mapped"               # one verified BraTS 2021 ID through the crosswalk
    UNRESOLVED = "unresolved"       # no mapping: overlap cannot be established
    AMBIGUOUS = "ambiguous"         # conflicting mappings: overlap cannot be established


def is_canonical_brats2021(text: str) -> bool:
    return isinstance(text, str) and _CANONICAL_BRATS2021.fullmatch(text) is not None


def crosswalk_sha256(rows) -> str:
    """Order-independent hash of (external_id, brats2021_id) pairs."""
    canonical = "\n".join(f"{e}\t{b}" for e, b in sorted(rows))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Crosswalk:
    targets: dict          # external_id -> frozenset of BraTS 2021 IDs
    sha256: str
    source: str
    version: str

    @classmethod
    def from_rows(cls, rows, *, expected_sha256: str, source: str, version: str) -> "Crosswalk":
        if not isinstance(source, str) or not source.strip() or not isinstance(version, str) or not version.strip():
            raise CrosswalkError("a crosswalk needs a named source and version")
        if not isinstance(expected_sha256, str) or not _SHA256.fullmatch(expected_sha256):
            raise CrosswalkError("an expected SHA-256 (64 lowercase hex characters) is required")
        pairs = []
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) != 2:
                raise CrosswalkError("crosswalk rows must have exactly two fields")
            external, brats = (str(v) if isinstance(v, str) else None for v in row)
            if external is None or brats is None:
                raise CrosswalkError("crosswalk fields must be strings")
            external = external.strip()
            if not external or any(ch in external for ch in "\n\r\t"):
                raise CrosswalkError("a crosswalk external_id is empty or not a single line")
            if _ANY_BRATS2021.search(external):
                raise CrosswalkError("a crosswalk external_id contains a BraTS 2021 ID")
            if not is_canonical_brats2021(brats):
                raise CrosswalkError("a crosswalk brats2021_id is not a canonical BraTS2021_NNNNN")
            pairs.append((external, brats))
        if not pairs:
            raise CrosswalkError("the crosswalk is empty")
        if len(set(pairs)) != len(pairs):
            raise CrosswalkError("the crosswalk repeats a row")
        digest = crosswalk_sha256(pairs)
        if digest != expected_sha256:
            raise CrosswalkError("the crosswalk does not match the expected version (SHA-256 mismatch)")
        targets: dict = {}
        for external, brats in pairs:
            targets.setdefault(external, set()).add(brats)
        return cls({k: frozenset(v) for k, v in targets.items()}, digest, source.strip(), version.strip())

    @classmethod
    def load(cls, path, *, expected_sha256: str, source: str, version: str) -> "Crosswalk":
        try:
            text = Path(path).read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError, TypeError):
            raise CrosswalkError("the crosswalk is missing or unreadable") from None
        try:
            rows = list(csv.reader(io.StringIO(text)))
        except csv.Error:
            raise CrosswalkError("the crosswalk is not valid CSV") from None
        if not rows or tuple(rows[0]) != CROSSWALK_HEADER:
            raise CrosswalkError("the crosswalk header must be exactly 'external_id,brats2021_id'")
        return cls.from_rows(rows[1:], expected_sha256=expected_sha256, source=source, version=version)

    def verify(self) -> None:
        """Re-check at use time, so a hand-built Crosswalk cannot skip `from_rows` validation."""
        try:
            pairs = [(e, b) for e, targets in self.targets.items() for b in targets]
            ok = (
                isinstance(self.targets, dict) and pairs
                and all(isinstance(t, frozenset) and t for t in self.targets.values())
                and all(isinstance(e, str) and e == e.strip() and e and not _ANY_BRATS2021.search(e)
                        and is_canonical_brats2021(b) for e, b in pairs)
                and crosswalk_sha256(pairs) == self.sha256
                and isinstance(self.source, str) and self.source.strip()
                and isinstance(self.version, str) and self.version.strip()
            )
        except (AttributeError, TypeError):
            ok = False
        if not ok:
            raise CrosswalkError("the crosswalk object is not a verified crosswalk")

    def resolve(self, external_id: str) -> tuple[Resolution, frozenset]:
        found = self.targets.get(external_id.strip(), frozenset())
        if not found:
            return Resolution.UNRESOLVED, frozenset()
        if len(found) > 1:
            return Resolution.AMBIGUOUS, found
        return Resolution.MAPPED, found

    def provenance(self) -> dict:
        return {"crosswalk_source": self.source, "crosswalk_version": self.version, "crosswalk_sha256": self.sha256}
