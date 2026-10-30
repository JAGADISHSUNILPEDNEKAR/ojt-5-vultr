"""The training subset's reference and the checks against it (CODE-4).

`docs/research/training_subset.json` names the training subset by hashes only, never by case ID (schema version 2,
CODE-4 version 5):

    {"schema_version": 2, "table_sha256": "<64 hex>", "n_files": <count>,
     "source": {"kind": "kaggle_notebook_output" | "kaggle_dataset", "ref": "<owner>/<slug>", "version": <version>}}

`table_sha256` is the SHA-256 of the subset's per-file table, `{case: {sequence: SHA-256}}`, as
`ml.train.manifest.table_sha256` computes it; the build's `SUBSET_MANIFEST.json` carries that table, its hash and its
file count. `source` says where the subset lives on Kaggle and what it is: a notebook's saved output attached through
kernel_sources (BUILD-1 version 8 on Route A), or an uploaded dataset. It is provenance, not an integrity check: the
table hash and count bind the files. The file is written by hand from the build's provenance record once the subset is
built (CODE-4 (a)); no code here writes it. Until it exists, a confirmatory run
or checkpoint is refused, and a development run is not checked against it.

A reference that cannot be read, or does not match this schema exactly, is a refusal, never a pass; so is a table that
differs from it. Only the reference and the subset's manifest are read here, never a case file. Messages give counts
and hashes, never case IDs.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from ml.train import manifest

TRAINING_SUBSET_PATH = Path(__file__).resolve().parents[2] / "docs" / "research" / "training_subset.json"
SCHEMA_VERSION = 2
KEYS = frozenset({"schema_version", "table_sha256", "n_files", "source"})
SOURCE_KEYS = frozenset({"kind", "ref", "version"})
SOURCE_KINDS = frozenset({"kaggle_notebook_output", "kaggle_dataset"})
SEQUENCES = frozenset({"t1", "t1ce", "t2", "flair", "seg"})  # ml.train.data: MODALITY_ORDER and the segmentation
_SHA256 = re.compile(r"[0-9a-f]{64}")
_KAGGLE_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
_CASE_ID = re.compile(r"BraTS[-_A-Za-z]*\d")


class SubsetRefused(RuntimeError):
    """The training subset's reference is missing or malformed, or a table differs from it."""


@dataclass(frozen=True)
class SubsetReference:
    table_sha256: str
    n_files: int
    source_kind: str
    source_ref: str
    source_version: int


def _whole(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _problems(doc, text: str) -> list[str]:
    if not isinstance(doc, dict):
        return ["it is not a JSON object"]
    out = []
    if set(doc) != KEYS:
        out.append(f"its keys differ from the schema (missing {sorted(KEYS - set(doc))}, {len(set(doc) - KEYS)} unexpected)")
    if not _whole(doc.get("schema_version")) or doc.get("schema_version") != SCHEMA_VERSION:
        out.append(f"schema_version is not {SCHEMA_VERSION}")
    if not (isinstance(doc.get("table_sha256"), str) and _SHA256.fullmatch(doc["table_sha256"])):
        out.append("table_sha256 is not a lowercase SHA-256")
    n = doc.get("n_files")
    if not (_whole(n) and n > 0 and n % len(SEQUENCES) == 0):
        out.append(f"n_files is not a positive multiple of {len(SEQUENCES)}, one file per sequence of each case")
    src = doc.get("source")
    if not (isinstance(src, dict) and set(src) == SOURCE_KEYS):
        out.append(f"source is not an object with exactly the keys {sorted(SOURCE_KEYS)}")
    else:
        if src["kind"] not in SOURCE_KINDS:
            out.append(f"source.kind is not one of {sorted(SOURCE_KINDS)}")
        if not (isinstance(src["ref"], str) and _KAGGLE_REF.fullmatch(src["ref"])):
            out.append("source.ref is not an <owner>/<slug> reference")
        if not (_whole(src["version"]) and src["version"] > 0):
            out.append("source.version is not a positive whole number")
    if _CASE_ID.search(text):
        out.append("it contains a case ID; it must hold hashes only")
    return out


def load_reference(path=None) -> SubsetReference | None:
    """The reference, or None while the file does not exist. Anything else that is not a valid reference is refused."""
    path = Path(TRAINING_SUBSET_PATH if path is None else path)
    if not path.exists() and not path.is_symlink():
        return None
    try:
        text = path.read_text(encoding="utf-8")
        doc = json.loads(text)
    except (OSError, UnicodeDecodeError, ValueError):
        raise SubsetRefused("training_subset.json is unreadable or not JSON") from None
    problems = _problems(doc, text)
    if problems:
        raise SubsetRefused("training_subset.json does not match its schema: " + "; ".join(problems))
    src = doc["source"]
    return SubsetReference(doc["table_sha256"], doc["n_files"], src["kind"], src["ref"], src["version"])


def require_reference(path=None) -> SubsetReference:
    """The reference; its absence is a refusal (a confirmatory run or checkpoint needs it)."""
    ref = load_reference(path)
    if ref is None:
        raise SubsetRefused("docs/research/training_subset.json does not exist; it is written from the build's provenance "
                            "record after the subset is built (CODE-4 (a))")
    return ref


def check_table(table, ref: SubsetReference) -> None:
    """`table` is the subset's: every case has exactly its five files, and the count and the hash are the reference's."""
    if not isinstance(table, dict) or not all(
            isinstance(files, dict) and set(files) == SEQUENCES
            and all(isinstance(h, str) and _SHA256.fullmatch(h) for h in files.values()) for files in table.values()):
        raise SubsetRefused("the per-file table is malformed: each case needs exactly its five files, each with a SHA-256")
    n_files = sum(len(files) for files in table.values())
    if n_files != ref.n_files:
        raise SubsetRefused(f"the per-file table has {n_files} files, not the training subset's {ref.n_files}")
    digest = manifest.table_sha256(table)
    if digest != ref.table_sha256:
        raise SubsetRefused(f"the per-file table hashes to {digest[:8]}…, not the training subset's {ref.table_sha256[:8]}…")


def read_subset_table(manifest_path, ref: SubsetReference) -> dict:
    """SUBSET_MANIFEST.json's per-file table, once it is verified to be the reference's (CODE-4 (e))."""
    try:
        doc = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        table, recorded = doc["table"], (doc["table_sha256"], doc["n_files"])
    except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError):
        raise SubsetRefused("SUBSET_MANIFEST.json is unreadable, or lacks its table, table_sha256 or n_files") from None
    check_table(table, ref)
    if recorded != (ref.table_sha256, ref.n_files):
        raise SubsetRefused("SUBSET_MANIFEST.json's recorded table_sha256 or n_files disagrees with its own table")
    return table
