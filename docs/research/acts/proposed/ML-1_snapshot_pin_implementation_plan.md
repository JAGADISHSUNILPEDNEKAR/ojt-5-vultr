# ML-1 — Implementation plan (applies only if Option A is approved)

> **STATUS: PROPOSED. NOT TO BE EXECUTED.**
>
> - This plan describes what would follow an owner approval of ML-1 Option A
>   (`ML-1_snapshot_pin_update.md`). None of it has been run, apart from the
>   read-only pre-checks in §7.
> - Steps marked **OWNER** need an explicit owner action or approval. No step
>   changes an existing snapshot, `snapshot_bundle.sh`, OA-42's scope or any
>   protocol parameter.

**Correction carried from the act (§A.1):**
- No `36eee62` pin is updated. It is historical, and HEAD already fails it.
- The governing baseline is C6 under SNAP-2, which has no `ml/` content pin.
- "Update the snapshot pin" therefore means **naming a new, separately
  authorised snapshot**, never editing a pin file.

| Step | Action | Owner approval? | Deliverable | Pass criterion |
|---|---|---|---|---|
| 1 | Complete the remaining ML guard review: the owner reads the diff of `ml/eval/runs.py` and `ml/eval/idmap.py` (20E–20H reviewed it; 20H found no defect in `ml/`) | **OWNER** (review) | Review noted in the ML-1 OA entry | No open findings |
| 2 | Freeze the proposed ML file set: recompute F1–F3 and the Appendix 1 manifest immediately before committing | No (read-only) | Hash printout | `runs.py` `3a8b76f5…`, `idmap.py` `475dfa3a…`, manifest `c276395e…`, `HEAD:ml` = `764c0c10…`, and no other `ml/` change |
| 3 | Create the approved governance record: an OA entry quoting the owner's verbatim approval, the act's SHA-256 over its final bytes, a source-message copy, and F1–F11 results | **OWNER** (the approval itself) | OA entry in `governance/records/owner_acts.md` | Entry present; the act hash matches the file |
| 4 | Create the authorised commit on `main` holding **only** `ml/eval/runs.py`, `ml/eval/idmap.py` and `tests/test_access_guard_external_ids.py`. Message without AI attribution (owner rule). Then verify: `git show --stat HEAD` lists exactly those three paths; `git show HEAD:ml/eval/runs.py` and `HEAD:ml/eval/idmap.py` hash to the §C values; the tree is clean | **OWNER** (makes the commit) | Commit `<new hash>` (unknown until made) | Exactly 3 paths; hashes match |
| 5 | "Update the pin" means record the new commit as the candidate `ml/` baseline in the OA-entry outcome. **No file edit.** `snapshot_bundle.sh` is untouched (OA-42 forbids changing it). EVAL-1 `CODE_PINS` stays `None` until a snapshot act names a built snapshot | **OWNER** (outcome note) | OA outcome line naming the commit | No pin file changed |
| 6 | Build a fresh snapshot, **only** when a training or evaluation need exists and under a **new snapshot act** (OA-42 was single-use on C6): `python3 -I snapshot_v2.py <full commit>` | **OWNER** (new act, then runs the builder) | `train_upload/build_<12 hex>/` | Exit 0 |
| 7 | Verify the manifest and checksums: `verify_snapshot_v2.py` read-only; recompute `SHA256SUMS`; independent plain-git check as in `records/train_snapshot/independent_check.txt` | No (read-only), recorded under the snapshot act | `verifier_run.txt`, `independent_check.txt` | All checks PASS; 7 case-ID strings only |
| 8 | Verify historical snapshots are unchanged: `shasum -a 256 ~/ojt5_synthetic_runs/tp1_upload/build/code.bundle ~/ojt5_synthetic_runs/train_upload/build_ddc7147dcd9a/code.bundle ~/ojt5_synthetic_runs/governance/requests/tp1/snapshot_bundle.sh` | No | Printout | `f75e146d…`, `9d3b5c01…`, `9e4981b0…` |
| 9 | Run the full ML suite at the new commit: `PAPER_RESULTS_ROOT=… .venv/bin/python -m pytest tests -q` and again without it; plus the focused guard files | No | Test output | No failures; counts recorded |
| 10 | Record the provenance: the OA outcome appended with the commit hash, file hashes, test counts, historical-snapshot hashes and (if step 6 ran) the snapshot's four output hashes | **OWNER** (the record is the owner's) | OA outcome | Complete and consistent with steps 2–9 |

**Not part of this plan, each needing its own act:**
- a snapshot build;
- any upload;
- training of any arm;
- evaluation;
- setting EVAL-1 `CODE_PINS`;
- the optional `test_access_control` register note (20F D9);
- creating a real crosswalk.

---

## 7. Read-only pre-checks run while preparing this proposal (2026-11-18)

| Check | Result |
|---|---|
| F1 file hashes | `ml/eval/runs.py` `3a8b76f560c0f75f007841b70ba4acdc8893d91cd43f7f983bd8d7e52888a0b0`; `ml/eval/idmap.py` `475dfa3ae3d9217fb4f2815decb3abc931582fec65a1c7b6a0e29e6914e941a6` |
| F2 `ml/` scope | `git status --short ml`: ` M ml/eval/runs.py`, `?? ml/eval/idmap.py` only; 43-file manifest `c276395e…` (41 unchanged, 1 modified, 1 added); ignored `ml/.DS_Store` excluded |
| F3 baseline identity | `HEAD:ml` = `ddc7147:ml` = `764c0c109c908efc8ce7750ca76ccdfde522d149`; HEAD descends from C4 and C6 |
| `36eee62` v1 check | FAILS for HEAD and C6 already (1 added, 4 changed outside pins, 3 pin mismatches); historical |
| F4 SNAP-2 case-ID rule | 7 case-ID-shaped strings at HEAD = 7 in the working tree (same set); 0 in the two proposed files |
| F7 / F8 tests | Guard 48 / 48; full ML suite 508 passed (with `PAPER_RESULTS_ROOT`), 503 passed and 5 skipped (without) |
| F9 hold-out | 250 IDs; canonical SHA equals the pin `e0954279…` |
| F11 historical snapshots | `tp1_upload/build/code.bundle` `f75e146d…`; `train_upload/build_ddc7147dcd9a/code.bundle` `9d3b5c01…`; `snapshot_bundle.sh` `9e4981b0…` |
