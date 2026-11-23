"""Verified result tables: a CSV and its sidecar manifest, never mistakable for a valid pair (proposed; patch 15).

**Layout (unchanged):** `<dir>/<name>.csv` beside `<dir>/<name>.csv.manifest.json`, as `ml.eval.evaluate` already
writes them and `results.discover_results` already globs (`*.csv`). The manifest's `output_sha256` binds it to the
table's exact bytes.

**Writing** (`write_table_with_manifest`):
1. Refuse if the table or its manifest already exists: an existing output is never replaced.
2. Reserve both final names by creating them empty and exclusively (`O_EXCL`). No other writer can take them, and
   no hard links are needed.
3. Write the table, and the manifest carrying the SHA-256 of the table's bytes, to hidden temporary files; flush both.
4. Rename the table onto its reserved name, then the manifest onto its.

On any exception, every file this call created is removed, so nothing is left. After a hard crash (power loss,
`kill -9`), what can remain is an empty reservation, or a table whose manifest is empty: readers reject both loudly.

**Reading** (`read_verified_table`):
- the table's bytes are read once and hashed;
- the manifest must exist, parse as a JSON object, and carry `output_sha256` equal to that hash;
- where both the manifest and the rows name an evidence class, they must agree;
- the DataFrame is parsed from the same bytes that were hashed.

Any failure raises ResultIntegrityError, and nothing is returned.

**Assumptions:**
- `os.replace` is atomic within one directory's filesystem.
- `O_EXCL` creation is honoured, which is true of local POSIX filesystems; some network filesystems do not
  guarantee it.
- The directory flush is best effort. A lost flush after a power loss shows up as a hash mismatch, which is
  rejected, never trusted.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
from pathlib import Path

import pandas as pd

MANIFEST_SUFFIX = ".manifest.json"
_HEX64 = re.compile(r"[0-9a-f]{64}")


class ResultIntegrityError(RuntimeError):
    """A result table and its manifest do not verify; the table is not read."""


class ResultExistsError(FileExistsError):
    """The output (table or manifest) already exists; existing outputs are never replaced."""


def manifest_path(csv_path) -> Path:
    csv_path = Path(csv_path)
    return csv_path.with_name(csv_path.name + MANIFEST_SUFFIX)


def table_bytes(table: pd.DataFrame) -> bytes:
    """The bytes written for a table: the same CSV `DataFrame.to_csv(index=False)` writes, with "\\n" line endings."""
    return table.to_csv(index=False, lineterminator="\n").encode("utf-8")


def refuse_existing(out_csv) -> None:
    """Raise ResultExistsError if the table or its manifest exists (checked before any work is spent)."""
    for p in (Path(out_csv), manifest_path(out_csv)):
        if os.path.lexists(p):
            raise ResultExistsError(f"{p.name} already exists; existing outputs are never replaced")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _remove(path) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _reserve(path: Path) -> None:
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise ResultExistsError(f"{path.name} already exists; existing outputs are never replaced") from None
    try:
        os.close(fd)
    except BaseException:
        _remove(path)  # created by this call, not yet handed back: remove it here
        raise


def _write_temporary(directory: Path, stem: str, data: bytes) -> Path:
    """A hidden, flushed temporary file holding `data`; removed again if anything fails before it is returned."""
    tmp = directory / f".{stem}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
    except BaseException:
        _remove(tmp)
        raise
    return tmp


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def write_table_with_manifest(out_csv, data: bytes, manifest: dict) -> dict:
    """Write `data` as `out_csv` and `manifest` beside it, as a verified pair; returns the manifest as written.

    `output_sha256` is always set here, from `data`; a value supplied by the caller is replaced.
    """
    out_csv = Path(out_csv)
    mpath = manifest_path(out_csv)
    written = {**manifest, "output_sha256": _sha256(data)}
    mbytes = (json.dumps(written, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")
    created: list[Path] = []
    pending: list[Path] = []
    try:
        for p in (out_csv, mpath):
            _reserve(p)
            created.append(p)
        tmp_csv = _write_temporary(out_csv.parent, out_csv.name, data)
        pending.append(tmp_csv)
        tmp_manifest = _write_temporary(out_csv.parent, mpath.name, mbytes)
        pending.append(tmp_manifest)
        os.replace(tmp_csv, out_csv)
        os.replace(tmp_manifest, mpath)
        created, pending = [], []  # the pair is complete: nothing to undo
        _fsync_dir(out_csv.parent)
    except BaseException:
        for p in pending + created:
            _remove(p)
        raise
    return written


def read_verified_table(csv_path):
    """(DataFrame, manifest, sha256) of a table whose manifest verifies it; otherwise ResultIntegrityError."""
    csv_path = Path(csv_path)
    mpath = manifest_path(csv_path)
    try:
        data = csv_path.read_bytes()
    except FileNotFoundError:
        raise ResultIntegrityError(f"{csv_path.name}: table missing") from None
    try:
        raw = mpath.read_bytes()
    except FileNotFoundError:
        raise ResultIntegrityError(f"{csv_path.name}: no manifest {mpath.name}; an unverifiable table is never read") from None
    try:
        manifest = json.loads(raw)
    except ValueError:
        raise ResultIntegrityError(f"{mpath.name}: not valid JSON") from None
    if isinstance(manifest, dict) and manifest.get("status") == "STOPPED":
        raise ResultIntegrityError(f"{csv_path.name}: a STOPPED run's output is never read (systemic_failure_stop_rule)")
    if not isinstance(manifest, dict) or not _HEX64.fullmatch(str(manifest.get("output_sha256", ""))):
        raise ResultIntegrityError(f"{mpath.name}: carries no output_sha256")
    digest = _sha256(data)
    if digest != manifest["output_sha256"]:
        raise ResultIntegrityError(f"{csv_path.name}: bytes do not match its manifest's output_sha256")
    try:
        frame = pd.read_csv(io.BytesIO(data))
    except (ValueError, pd.errors.ParserError) as exc:
        raise ResultIntegrityError(f"{csv_path.name}: cannot be parsed ({type(exc).__name__})") from None
    claimed = manifest.get("evidence_class")
    if claimed is not None and "evidence_class" in frame.columns:
        present = set(frame["evidence_class"].dropna().astype(str))
        if present != {str(claimed)}:
            raise ResultIntegrityError(f"{csv_path.name}: rows' evidence class {sorted(present)} differs from its manifest's {claimed!r}")
    return frame, manifest, digest
