# ML-1 — Adopting the external-identifier access guard into the `ml/` code baseline

> **STATUS: PROPOSED. NOT APPROVED. NOT SIGNED.**
>
> - This document is a proposal prepared for the owner. It records no decision.
> - It does not change any pin, snapshot, script, protocol parameter or `ml/`
>   file, and it authorises no commit, snapshot build, upload, training or
>   evaluation.
> - The recommendation in §G is a recommendation. Only a separately recorded
>   owner act decides.

---

## A. Act identification

| Field | Value |
|---|---|
| Identifier | **ML-1** (on approval, recorded in `~/ojt5_synthetic_runs/governance/records/owner_acts.md` as the next owner act after OA-62) |
| Status | **PROPOSED** |
| Date prepared | 2026-11-18 |
| Scope | Whether the change to `ml/eval/runs.py` and the new `ml/eval/idmap.py` (Item 20E) may become part of the `ml/` code baseline that future snapshots are built from |
| Responsible role | Project owner (sole approver of owner acts) |
| Roadmap | `target.md` Item 20 (partial / blocked); the change came from Item 20E and was reviewed in 20G / 20H |
| Affected research records | `ml/eval/protocol.py` parameter `test_access_control` (REG-4, APPROVED; text unchanged by this act); `docs/research/prereg_v1.md` §11 (descriptive text); OA-42 (SNAP-2, single-use on C6); the EVAL-1 kit's `CODE_PINS` (currently `None`) |

### A.1 Correction to the premise this act was requested on

The request, and the 20H integration audit (§5, §9, §11), assumed that
`snapshot_bundle.sh` pins `ml/` to `36eee62`, and that committing this change
would make future snapshot generation fail. **That was wrong.** It was the
assistant's error in 20H, and verification in this task shows the following.

1. **`snapshot_bundle.sh` is a single-use, historical TP-1 tool.**
   - Path: `~/ojt5_synthetic_runs/governance/requests/tp1/snapshot_bundle.sh`,
     version 1, SHA-256
     `9e4981b02d5c163ac10b3950bd03f7ce0725007fac20a20092b1b482d7852001`.
   - Its own header: "Build the venue snapshot bundle from the commit you made
     of CODE-1".
   - It produced the TP-1 snapshot (`tp1_upload/build`, `code.bundle`
     `f75e146d…`).
2. **HEAD already fails its check, with or without this change.**
   - Run read-only against HEAD `ec9faca` and against the training commit C6
     `ddc7147`, the check fails on both: 1 added file (`ml/eval/subset.py`), 4
     changed files outside its pins (`ml/eval/protocol.py`,
     `ml/train/config.py`, `ml/train/data.py`, `ml/train/trainer.py`), and 3
     pinned files whose content differs (`ml/eval/allowlist.py`,
     `ml/eval/evaluate.py`, `ml/train/run.py`).
   - So `36eee62` stopped being the governing pin when the later approved CODE
     commits landed. ML-1 does not cause a refusal that is not already there.
3. **The governing baseline is C6 under SNAP-2 (OA-42).**
   - Future training-commit snapshots are built by `snapshot_v2.py` (SNAP-2,
     OA-42).
   - SNAP-2 pins **no `ml/` content**. It requires a commit that is HEAD of
     `main`, a clean tree, descent from C4 `99cc6531…`, the three snapshot
     paths, file and blob equality, and that every case-ID-shaped string is
     one of the 7 documented exclusions.
   - The approved training code is the C6 snapshot (`SOURCE_COMMIT` =
     `ddc7147dcd9ab0df0a7ab01e17d48d162c27312e`; snapshot `COMMIT`
     `053a9fca857af87d00a800239da29f9fa3054aa3`; `code.bundle` `9d3b5c01…`).
   - **HEAD's `ml/` tree equals C6's exactly** (tree object
     `764c0c109c908efc8ce7750ca76ccdfde522d149` at both).

So the real question for the owner is not "re-pin `36eee62`". It is:

> **May the `ml/` baseline that future snapshots are built from move from C6's
> `ml/` to C6's `ml/` plus this access-guard change?**

No pin file, script or manifest needs editing for that. What changes is the
code that a future, separately authorised snapshot would contain.

---

## B. Existing approved state (unchanged by this proposal)

| Item | Value | Evidence |
|---|---|---|
| Historical TP-1 pin | `36eee62adafc04b4b305852eabcdd75f45af1a5d`, plus 5 CODE-1 files pinned by SHA-256, compared by `git ls-tree` mode / blob entries over `ml/` and `docs/research/case_lists.json` | `snapshot_bundle.sh` lines 9–38 |
| TP-1 snapshot | `tp1_upload/build/code.bundle` `f75e146d…` | file on disk |
| Approved training code baseline | C6 `ddc7147…`, snapshot `053a9fca…`, `code.bundle` `9d3b5c0146332de25781c722772c49911690f9afe5799ad1a2e9c744c16abf2c`, `SNAPSHOT_MANIFEST.json` `104361991af0…` | `governance/records/train_snapshot/record.md`, `snapshot_SHA256SUMS` |
| SNAP-2 builder / verifier | `snapshot_v2.py` `5617c56a…`; `verify_snapshot_v2.py` `4e9f8180…` | OA-42 |
| OA-42 scope | "you run snapshot_v2.py **once**, on the training commit C6"; any change to TP-1's snapshot or `snapshot_bundle.sh` not authorised | `owner_acts.md` OA-42 |
| EVAL-1 code pin | `CODE_PINS = None` in `requests/eval1/eval1_v1/eval1_session.py`: refuses until a snapshot is named | file |
| Locked hold-out | 250 IDs, canonical SHA-256 `e095427960545d10537fa8ce329fc54f2615f6a9c32a9b44e2453f972268c42b`, pinned in `ml/eval/runs.py` | `LockedCaseList.load()` verification |
| Approved research parameters | `ml/eval/protocol.py` register (including `locked_test_list`, `holdout_seed` 20261017, `exposure_rule`, `test_access_control`) | unchanged; not touched by ML-1 |

**Reproducibility guarantees that stay in force:**
- Each existing snapshot is a one-commit bundle with SHA256SUMS over its four
  outputs.
- `verify_snapshot_v2.py` re-derives the C6 snapshot from C6 read-only.
- TP-1's bundle is independent of `main`.

None of this depends on `main`'s future commits.

---

## C. Proposed new state

| Item | Value |
|---|---|
| Proposed `ml/` baseline | C6's `ml/` (tree `764c0c10…`) plus exactly two changes. Everything else byte-identical |
| `ml/eval/runs.py` (modified) | SHA-256 `3a8b76f560c0f75f007841b70ba4acdc8893d91cd43f7f983bd8d7e52888a0b0` (git blob `2ce2613c72b3695635545a6254e600dd7c1d3856`). At HEAD / C6: SHA-256 `280ee237b44c7c404008747dac987677162e922c163312603ab61f0b3faeea88`, blob `b2a492a9383cc7cff3e6aea1f48d39d25e511377` |
| `ml/eval/idmap.py` (added) | SHA-256 `475dfa3ae3d9217fb4f2815decb3abc931582fec65a1c7b6a0e29e6914e941a6` (git blob `ffd5b7ef98677b853da3c92d1c641d2881553280`) |
| Full proposed `ml/` file set | 43 files: 41 unchanged, 1 modified, 1 added. Per-file SHA-256 manifest in Appendix 1; manifest SHA-256 `c276395eb28377d9948f2d48a32c401bd9e4fdb452f2e558e1c1f1ea6004f0e5` |
| Excluded from the change | Every other `ml/` file (41, byte-identical to C6); `docs/research/case_lists.json` and `training_subset.json` (unchanged); all of `backend/`, `frontend/`, `models/`, `docs/` outside this act, and tests (not snapshot paths). Ignored local files (`ml/.DS_Store`) never enter a snapshot, which uses `git archive` of a commit |
| Proposed commit / tree reference | **Not determinable.** The change is uncommitted. The future commit hash, tree hash and snapshot outputs are unknown, and none is invented here. Approval binds the **file hashes above**; the commit is verified against them (implementation plan, step 4) |
| Pin files to edit | **None.** `snapshot_bundle.sh` stays as it is (historical; OA-42 forbids changing it). SNAP-2 has no content pin. EVAL-1's `CODE_PINS` is set only by a later act naming a built snapshot |

---

## D. Technical rationale

1. **Why the old guard was insufficient (defect, verified in 20E).**
   - `check_case_access` normalised only canonical `BraTS2021_NNNNN` IDs and
     kept every other string as it was. Such strings never intersect the
     locked list, so any non-BraTS identifier came back **`allowed_disjoint`**.
   - Concrete bypasses on the old code:
     - BraTS 2023+ names that reuse a locked case's 2021 number
       (`BraTS-GLI-NNNNN-000`);
     - `BraTS21_…`;
     - hyphen and space variants;
     - every TCIA, UPENN or EGD identifier.
   - On the original code, 30 of the 48 tests in
     `tests/test_access_guard_external_ids.py` fail.
2. **Why external IDs cannot be assumed disjoint.**
   - A different identifier format does not imply a different patient. 20D
     found 65 locked cases on BraTS 2021 rows that carry **no** public patient
     identity, and BraTS 2023+ releases reuse 2021 subjects.
   - "Not known to overlap" is therefore not "disjoint".
3. **What the change does.**
   - A non-BraTS entry counts only through a `Crosswalk` that maps it to
     exactly one BraTS 2021 ID.
   - The `Crosswalk` is:
     - loaded from a CSV with the exact header `external_id,brats2021_id`;
     - checked so targets are canonical, no external ID contains a BraTS ID
       and no row repeats;
     - required to carry a named **source**, a **version** and the caller's
       **expected SHA-256**;
     - hash-verified again at use time (`verify()`), so a hand-built or
       tampered object is refused.
   - Matching is exact.
   - Refused outcomes:
     - unmapped → *unresolved*;
     - more than one target → *ambiguous*;
     - two entries resolving to one subject → *malformed*;
     - non-`Crosswalk` objects;
     - empty, bare-number or multi-line entries (unchanged rules).
   - Only a fully resolved request reaches the unchanged locked-list
     intersection and freeze gate.
   - Logs add counts, `disjoint_basis` and crosswalk provenance, never
     identifiers.
4. **Remaining limits (unchanged by this act).**
   - The guard cannot judge whether a crosswalk is *true*; that rests on
     crosswalk governance (20F, Decision E).
   - It stops mislabelled and accidental access, not deliberate code edits.
5. **What the change does not alter (verified by diff).**
   - Model architecture, training, inference, losses, sampling and
     augmentation.
   - Hypotheses, endpoints, estimands, metrics, seeds, thresholds and the
     locked list.
   - For requests made only of BraTS 2021 IDs (the training and evaluation
     pipeline's only inputs), the **decision is identical**. The only addition
     is log fields.
6. **Why committing without this act is premature, even though no pin
   breaks.**
   - The next SNAP-2 snapshot would contain this code. A training or
     confirmatory evaluation run would then use access-control code that
     differs from C6's.
   - That is a change to an approved research artifact, and it deserves an
     explicit owner decision.
7. **Why approval authorises no experiment.**
   - ML-1 decides only what code may be committed to the baseline. Any
     snapshot build still needs its own act (OA-42 was single-use on C6), and
     so do any training, evaluation, upload or EVAL-1 `CODE_PINS` value.

**Classification of the changes**

| Class | Content |
|---|---|
| Research-integrity improvement | External identifiers can no longer receive a false disjoint clearance; crosswalk provenance is logged |
| Engineering change | The new module `idmap.py`; an optional keyword argument `crosswalk=` on `check_case_access`; extra log fields |
| Needs a governance decision | Adopting the change into the `ml/` baseline future snapshots are built from (this act). Separately, an optional register note for `test_access_control` (20F D9), not decided here |

---

## E. Impact analysis

| # | Area | Impact |
|---|---|---|
| 1 | Existing historical snapshots | **None.** The TP-1 bundle (`f75e146d…`) and the C6 training bundle (`9d3b5c01…`) are self-contained one-commit bundles outside the repository. ML-1 modifies neither, and their verifiers read only their own commits |
| 2 | Future training snapshots | A SNAP-2 snapshot from a commit containing the change would include it. SNAP-2's checks are expected to pass (descent from C4, HEAD of `main`, clean tree, no new case-ID strings: the proposed `ml/` holds exactly the 7 documented ones). **Each such build still needs its own owner act** |
| 3 | Locked hold-out protection | Strengthened. Behaviour for BraTS IDs is unchanged; external IDs are refused unless mapped; the locked list, constants and freeze gate are unchanged |
| 4 | External cohort evaluation | Becomes **possible only with a governed crosswalk**. Without one, any external cohort (including BraTS-Africa / SSA IDs) is refused by the guard. A future external evaluation therefore needs a crosswalk under Decision E governance, or an explicitly approved alternative. ML-1 approves neither |
| 5 | Reproducibility | Unchanged for existing artifacts. Future snapshots stay reproducible by SNAP-2's design. The approved file hashes in §C make the adopted code checkable byte for byte |
| 6 | Research protocol | No parameter changes. `test_access_control`'s approved text ("requested IDs are normalised and intersected…; … fail closed") remains true; the behaviour is stricter. An explanatory register note is optional and separate (D9) |
| 7 | Approved parameters | None changed (`ml/eval/protocol.py` byte-identical; verified) |
| 8 | Existing trained models and checkpoints | None changed. Checkpoints trained on C6 stay tied to C6's snapshot. The guard decides on case IDs before data is read and has no influence on weights |

---

## F. Required verification before approval

| # | Check | Command / method | Expected |
|---|---|---|---|
| F1 | Exact file hashes | `shasum -a 256 ml/eval/runs.py ml/eval/idmap.py` | §C values |
| F2 | No unexpected `ml/` change | `git status --short ml`; `git diff --stat HEAD -- ml`; Appendix 1 manifest recomputed | Only `M ml/eval/runs.py` and `?? ml/eval/idmap.py`; manifest SHA `c276395e…` |
| F3 | Baseline identity | `git rev-parse HEAD:ml` equals `git rev-parse ddc7147…:ml` | `764c0c10…` at both |
| F4 | Snapshot-script compatibility | The SNAP-2 check-5 logic run read-only on the proposed files (case-ID-shaped strings) | Exactly the 7 documented strings (verified 2026-11-18: 7 at HEAD = 7 in the working tree; 0 in the two files) |
| F5 | Snapshot build | **Only after approval and a separate snapshot act**: `snapshot_v2.py <commit>` then `verify_snapshot_v2.py` | All checks PASS |
| F6 | Manifest integrity | SNAP-2 writes `SHA256SUMS` over its four outputs | Recompute OK |
| F7 | Access-guard regressions | `.venv/bin/python -m pytest tests/test_access_guard_external_ids.py tests/test_access_guard.py tests/test_freeze_gate.py tests/test_confirmatory_partition.py -q` | All pass (2026-11-18: guard 48 / 48) |
| F8 | Full ML suite | With `PAPER_RESULTS_ROOT` set, and without it | 508 passed; 503 passed and 5 skipped (2026-11-18) |
| F9 | Locked hold-out checksum | `LockedCaseList.load().sha256 == LOCKED_TEST_SHA256` | True; 250 IDs |
| F10 | No identifiers in manifests or logs | SNAP-2 check 5; access-log tests assert no `brats2021` text | Pass |
| F11 | Historical snapshots preserved | `shasum -a 256` on `tp1_upload/build/code.bundle` and `train_upload/build_ddc7147dcd9a/code.bundle`; `shasum -a 256 snapshot_bundle.sh` | `f75e146d…`, `9d3b5c01…`, `9e4981b0…` unchanged |

F1–F4 and F7–F11 were run while preparing this proposal (§7 of the
implementation plan records the results). F5–F6 cannot be run until after
approval.

---

## G. Owner decision

**Option A — Approve adopting the guard into the `ml/` baseline.** The two
files at the §C hashes may be committed to `main`, becoming the `ml/` baseline
for future snapshots, subject to F1–F11. This authorises no snapshot build,
upload, training, evaluation or `CODE_PINS` value; each needs its own act.

**Option B — Retain the C6 baseline.** Defer the `ml/` guard commit. Future
snapshots continue from C6's `ml/`. The external-ID defect remains in the
baseline code, so no external cohort may be evaluated through it.

**Option C — Request revision.** Name the additional changes or evidence
required.

**Recommendation (not a decision): Option A.**
- The change removes a demonstrated false-clearance path.
- It leaves every BraTS-ID decision, parameter and existing artifact
  unchanged.
- It is fully specified by file hashes.
- It requires no pin or script edit.

Its cost is that the next training or evaluation snapshot would carry
access-control code that differs from C6's. That is exactly what this act
makes explicit.

| Field | Value |
|---|---|
| Decision | *(blank: owner)* |
| Rationale | *(blank: owner)* |
| Approver identity and role | *(blank: owner)* |
| Approval date | *(blank)* |
| Approval evidence / reference | *(blank: e.g. the verbatim session message, recorded as an OA entry with its source copy)* |
| Act SHA-256 | *(computed over this file's final bytes at approval and quoted in the OA entry. It cannot be embedded in the file it hashes)* |

---

## Appendix 1 — Proposed `ml/` file set (SHA-256, working tree, 2026-11-18)

Recompute with: for each path in `git ls-tree -r --name-only HEAD -- ml` plus
`git ls-files --others --exclude-standard -- ml`, the `shasum -a 256` of the
working-tree file, then `shasum -a 256` of the sorted `"<sha>  <path>\n"`
lines. Expected: `c276395eb28377d9948f2d48a32c401bd9e4fdb452f2e558e1c1f1ea6004f0e5`.

```
e8733ffb9e5ef9973f5d495042dee07094bae68bf85c326b014e6b623279426b  ml/__init__.py
7cdf3cf43d779af2364c6888b18486615cddfb179dbabe24030d513d1fbd20f0  ml/augment/__init__.py
cd9cdbd67a33ceebc8d800ccfb5ecb2c268c5755111e5d491b6059d97b098016  ml/augment/calibration.py
8263086b058a84e7a50f55b0782ce22b2e80e60564a76b2a97d832f2db476cab  ml/augment/degrade.py
15c5670c2b59495deef22744083c12323e7be67c43b750a14fd27478951e3903  ml/eval/__init__.py
5fec01704becd8a5f77b238c14d6d96a876b10ee55260bb71f194204a44cff73  ml/eval/_vendor/__init__.py
cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30  ml/eval/_vendor/deepmind_surface_distance/LICENSE
388d57e1b7694f30212457f485dfacfea15ce97753b49d1c967ab7fcf801e427  ml/eval/_vendor/deepmind_surface_distance/PROVENANCE.md
cf4593af1ee72b34bea959dd26902706cf622a01295e1048d3f2d0e8c332fc9c  ml/eval/_vendor/deepmind_surface_distance/__init__.py
5afe4ed100bef6e912c560a9cc1d295e6bd1c19c37a17f2a10d2b3d5bf95348d  ml/eval/_vendor/deepmind_surface_distance/lookup_tables.py
5fc30e1e6f08f5afc63bfd89ddff6b7effd8b2f65b880096b4fd3180ccf8825f  ml/eval/_vendor/deepmind_surface_distance/metrics.py
c06720438d225bcd4ef11f934edb88a2d1113e62a5057499cd7fa0ffc73e369a  ml/eval/allowlist.py
60cb743d5e8bb1d999e61cd2506fa19d85f4ae17b81431b10b2a876bd56549e6  ml/eval/analysis.py
028117b3819b960a4e1a6e6c1364d02b3e8357eb0832ad16f335ba9ff4e04c58  ml/eval/bootstrap_calibration.py
f116b367f2804a37a14dfa4f535cd8846a5e1957d9f333f92fcfe1a43ca3cc3e  ml/eval/caselists.py
da4648ef270a3b74b5cc2fabe9fa51833f1af37a0c19edac4cc01affa749b8b3  ml/eval/detection.py
46128f6631cc82442725c44767d757734f56ca2d75e779de77bce8dc148d5428  ml/eval/evaluate.py
e204ee3e762222f147443a1dc962380872b27999a616210f52f1a8c4fa3cb3a4  ml/eval/export.py
8091de865e96a9d604c6c7cc74ad77c90c5dc197dd3b4891db069bb206c2dea1  ml/eval/figures.py
50b2f03e642d98ee03c3666291cf6b976c69280e7e3df6b385b5e006857d83a3  ml/eval/hypotheses.py
475dfa3ae3d9217fb4f2815decb3abc931582fec65a1c7b6a0e29e6914e941a6  ml/eval/idmap.py
2121b4bc65a1df407477b7fb1785a68c1cc0c2c44bc840c5ef3ec5fb471f4c60  ml/eval/inference.py
19578da236580fd99a68a55af4acc4bff19d7bd9c77f3da6f3df417e978b6302  ml/eval/lesionwise.py
0e0d8037fd7761e8153ef6d39679a66b2e42240ec3b715c9727e0a34c7adfa1e  ml/eval/metrics.py
43bed2df119b58cb3da07347276b23bf98af64da254e78abb405299c2f8db99f  ml/eval/protocol.py
8c5c93637b804e0ebdc77517dfa2bbf33b8357b657c92c77334e7a38febda926  ml/eval/results.py
3a8b76f560c0f75f007841b70ba4acdc8893d91cd43f7f983bd8d7e52888a0b0  ml/eval/runs.py
9d7748cccea60dd477a5f9a524d7f0c37c60806bd969860e4bade9f934392914  ml/eval/stats.py
3c71a48924add9402853459e0e4fc65be9c8be7338b3139f0c9ccc56b8aa4724  ml/eval/subset.py
6613380e6762f7014935290eec2dd2af2a0d9e6d6db233f0110c6a9ed05ce510  ml/train/__init__.py
6f1f65d8a4fc0d4c66448c3ed9b460cc62e79b282e5127de65e278114ed03b5c  ml/train/checkpoints.py
8e14b2b698679fee6a00150baf056528189fd4f39a404a2aa0fd2c5e90d811e8  ml/train/config.py
118977248b9aabde0c88c91b2570156451544c24440f2e17409734d02fad37f1  ml/train/data.py
ce9e80a560dfd44ecddf55f55051e767f24c8290fe9cca5793c85be35c1ed635  ml/train/loss.py
d2bc7f5262e2cfbb5bb3d99bfeb761a61e6e4d6c0a45e102e07fc612a991248b  ml/train/manifest.py
b11bddd8078ac771d25760d22daa1b83ca2150e9550c2df04eabd70f7f7c771b  ml/train/model.py
fd938d434d2c3111eebf5ac51be7ae85d60702e2439a73b3480b11c3c7777b09  ml/train/optim.py
b192aacbdfefaa1bbbae03aecbb578911abf0f40f8d3cf811902eefaed1e570a  ml/train/recipe.py
cdad24a2755e0054cc6f71dfe0dd916deedaaf83e58a6157e70854b41e7bf891  ml/train/run.py
c2e97b798f685ac0cc2fb2e4d0aea167a3f75ff0b02dbc3489ba346cffbbd334  ml/train/run_manifest.schema.json
9269212d3fda79305b7e39cc9caf55e64dc2a22e3c0b51aa8b4229cdfdc542a0  ml/train/runtime.py
2fed7f8b823db57ffab3681e1c218a96407bb9b16d19edc44ca6dee3444cf9fe  ml/train/sampler.py
3fd67de47b40ed7e69b8eddb78e401e52bd7473c1757ab098aa64e9339cafe16  ml/train/trainer.py
```
