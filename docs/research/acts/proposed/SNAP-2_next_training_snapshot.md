# SNAP-2/N1 — A training-commit snapshot of the ML-1 baseline

> **STATUS: PROPOSED. NOT APPROVED. NOT SIGNED.**
>
> **ML-1's approval (OA-63) does not authorise this snapshot, or any
> training, evaluation, upload, push, tag or deployment.** OA-63's own words:
> "It does not authorise a new SNAP-2 snapshot, training run, evaluation,
> push, tag, or deployment." This document proposes a separate act; nothing in
> it has been executed.

---

## A. Identification

| Field | Value |
|---|---|
| Identifier | **SNAP-2/N1** (on approval, recorded as the next owner act after OA-63) |
| Status | **PROPOSED** |
| Date prepared | 2026-11-18 |
| Scope | One run of the approved SNAP-2 builder (`snapshot_v2.py`) on a commit whose snapshot paths equal the ML-1 baseline, followed by the read-only verifier |
| Responsible role | Project owner |
| Builds on | **OA-63** (ML-1 Option A; act SHA-256 `bc2c517d3e5e2a4b0826b601f55d3c6dc17e4a41cfb5efe802b54883fefe99ad`); **OA-42** (SNAP-2 kit, authorised once, on C6, now spent) |

## B. The ML-1 baseline this snapshot would contain

| Item | Value |
|---|---|
| ML-1 commit | `602900a4ab73bb8dc94b66f5c3f487624adc4195` (parent `ec9faca…`), tree `283bbf8a8d03ee5335f2205dd81b2a75b25cfb9f` |
| `ml/` tree | `691d3a71b5728d3d786b381ff85696c142cfa52c` (C6's was `764c0c10…`; the only differences are `ml/eval/runs.py` and `ml/eval/idmap.py`) |
| `docs/research/case_lists.json` blob | `65b4b7130955727bbe9aea568f9e49f312f3f637` (unchanged from C6) |
| `docs/research/training_subset.json` blob | `fa63ee0089a344a18ef83b5f82346fb12db402ea` (unchanged from C6) |
| 43-file `ml/` manifest SHA-256 | `c276395eb28377d9948f2d48a32c401bd9e4fdb452f2e558e1c1f1ea6004f0e5` (OA-63) |

**The snapshot source must be bound by content, not by commit hash.**
- SNAP-2 builds only from the **current HEAD of `main`** on a **completely
  clean** working tree (`git status --porcelain --untracked-files=all` must be
  empty).
- At recording, the tree held 25 other uncommitted Item 20E–20I entries
  (backend, scripts, tests, reports, and this act). Those must be committed
  under their own decisions first. HEAD will then be a later commit, not
  `602900a`.
- The act therefore approves building from **whatever commit is HEAD of
  `main` at build time, provided** all of the following hold:
  1. its `ml/` tree is exactly `691d3a71…`;
  2. its `case_lists.json` blob is `65b4b713…` and its `training_subset.json`
     blob is `fa63ee00…`;
  3. it descends from `602900a` on the first-parent line.
- Any difference in those three snapshot paths needs a new act.

## C. The seven permitted case-ID strings

- SNAP-2's check 5 allows exactly 7 distinct case-ID-shaped strings in the
  snapshot paths. Their sorted, newline-terminated set hashes to
  `1f029c73f2fff158d4daba588d9a64d84a4fe388e5084a2555d901feca5ab2a5`
  (pinned in `snapshot_v2.py`).
- **Purpose:** they are the seven `exposure_excluded_cases` of the approved
  protocol (`ml/eval/protocol.py`; `docs/research/case_lists.json`). These
  BraTS 2021 training cases are excluded from the confirmatory hold-out
  because their predictions or data were used during pipeline development
  (exposure rule X1 / X2). They appear in the snapshot because the code and
  case lists name them; they are not hold-out cases.
- They are not listed here, by the project's rule of keeping case IDs out of
  reports. Their location and set hash identify them exactly.
- **Verified 2026-11-18 at `602900a`:** 7 strings, the same set as C6; SNAP-2's
  hash check PASSES.

## D. Exact procedure (only after this act is approved)

1. Confirm the preconditions read-only:
   - `git symbolic-ref HEAD` is `refs/heads/main`;
   - `git status --porcelain --untracked-files=all` is empty;
   - `git rev-parse HEAD:ml` = `691d3a71…`;
   - `git rev-parse HEAD:docs/research/case_lists.json` = `65b4b713…`;
   - `git rev-parse HEAD:docs/research/training_subset.json` = `fa63ee00…`;
   - `602900a` is on `git rev-list --first-parent HEAD`.
2. Confirm the kit is unchanged: `cd ~/ojt5_synthetic_runs/governance/requests/train/snap2 && shasum -a 256 -c SHA256SUMS`. Expect `snapshot_v2.py` `5617c56afb505aaf249eb22466db5a16439188ed943099f1abd414d2ea496ff2` and `verify_snapshot_v2.py` `4e9f818098aa01c2063ce5abb920f5a941f62443dfcde8c9e794af4301cb4c2a`, both OK as of 2026-11-18.
3. **Build** (the owner runs it, as under OA-42):
   `python3 -I ~/ojt5_synthetic_runs/governance/requests/train/snap2/snapshot_v2.py <full 40-hex HEAD of main>`
   This writes `~/ojt5_synthetic_runs/train_upload/build_<first 12 hex>/` with
   `code.bundle`, `COMMIT`, `SOURCE_COMMIT`, `SNAPSHOT_MANIFEST.json` and
   `SHA256SUMS`. Exit 0 required.
4. **Verify (read-only):** `python3 -I ~/ojt5_synthetic_runs/governance/requests/train/snap2/verify_snapshot_v2.py <same commit>`. All checks must PASS. Then repeat the independent plain-git check of `records/train_snapshot/independent_check.txt`.

## E. Required manifest contents and SHA-256 verification

- `SNAPSHOT_MANIFEST.json` must hold, as SNAP-2 writes it:
  - `source_commit` = the build commit; `snapshot_commit`;
  - `source_tree`;
  - `paths` = the three snapshot paths; `files` with per-file SHA-256;
    `n_files`; `bytes`;
  - `case_id_set_sha256` = `1f029c73…`;
  - `reference` (training-subset schema 2, table `bf6d7058…`, 5,005 files);
  - `training_subset_json_sha256`, `provenance_record_sha256` (`2363247f…`);
  - `script_sha256` = `5617c56a…`; `created_utc`; `snap2_version`.
- Expected `n_files`: **45**, which is C6's 44 plus `ml/eval/idmap.py`.
- The per-file SHA-256s of all `ml/` entries must equal the OA-63 manifest
  `c276395e…`.
- `shasum -a 256 -c SHA256SUMS` must pass in the build folder. The four output
  hashes are recorded in the approval outcome.

## F. Historical snapshot preservation

The build must not touch any existing snapshot. Before and after, these must be
unchanged:
- `~/ojt5_synthetic_runs/tp1_upload/build/code.bundle` `f75e146d02e71254…`;
- `~/ojt5_synthetic_runs/train_upload/build_ddc7147dcd9a/` (`shasum -c SHA256SUMS` OK; `code.bundle` `9d3b5c0146332de25781c722772c49911690f9afe5799ad1a2e9c744c16abf2c`);
- `governance/records/train_snapshot/snapshot_SHA256SUMS` OK;
- `governance/requests/tp1/snapshot_bundle.sh` `9e4981b02d5c163ac10b3950bd03f7ce0725007fac20a20092b1b482d7852001`.

SNAP-2 refuses to write into an existing `build_<hex>` folder or into TP-1's
area.

## G. Reproducibility checks

- The verifier re-derives the snapshot from the source commit read-only.
- A fresh clone of the bundle holds exactly one commit whose files equal the
  source commit's snapshot paths, blob for blob.
- Running the full ML suite at the build commit is recommended. As of
  `602900a`: 508 passed with `PAPER_RESULTS_ROOT`; 503 passed and 5 skipped
  without.

## H. Data-access restrictions

- SNAP-2 reads only the named commit and the pinned provenance record. It never
  reads case data, the training subset images or any hold-out list.
- The snapshot holds code and two JSON files only. SNAP-2 forbids weights,
  archives, images, keys and `.env` files.
- **Not authorised by this act:** any upload (Kaggle or otherwise); training of
  any arm; evaluation; setting EVAL-1 `CODE_PINS`; hold-out access; push, tag
  or deployment. Each needs its own act.

## I. Owner decision

**Recommendation (not a decision):** approve SNAP-2/N1 only when a concrete
training or evaluation need exists and has its own act in preparation. A
snapshot built now would sit unused. The ML-1 code is already preserved by
commit `602900a` and OA-63.

| Field | Value |
|---|---|
| Decision | *(blank: owner)* |
| Rationale | *(blank: owner)* |
| Approver identity and role | *(blank: owner)* |
| Approval date | *(blank)* |
| Approval evidence / reference | *(blank)* |
| Act SHA-256 | *(computed over this file's final bytes at approval)* |
