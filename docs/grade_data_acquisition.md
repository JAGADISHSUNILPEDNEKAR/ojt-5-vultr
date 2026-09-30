# UCSF-PDGM Data Acquisition (Phase 21B)

> **Status: imaging acquired, verified, and cached. No grade model has been
> trained.** Phase 21B stops at the data checkpoint by instruction. The
> baselines, the ResNet-18, calibration and the locked test evaluation have
> **not** run.

This document records how the UCSF-PDGM imaging was obtained, what was verified
against the delivered files rather than assumed, and which conclusion from the
Phase 21 audit it **overturns**.

| | |
|---|---|
| Phase | 21B — resume acquisition using external SSD |
| Collection | UCSF-PDGM v5 (2025-05-30), DOI [10.7937/tcia.bdgf-8v37](https://doi.org/10.7937/tcia.bdgf-8v37) |
| Licence | CC BY 4.0 + TCIA Data Usage Policy — no DUA, no application, no embargo |
| Frozen manifest | `docs/grade_manifest.csv`, SHA-256 `5ca48a57…` — **unchanged** |
| Production code | untouched; `who_grade` still returns `not_implemented` |

---

## 1. What Phase 21 concluded, and what was actually true

The Phase 21 audit stopped at the acquisition gate and recorded two blockers.
One was real. The other was a correct reading of TCIA's *web pages* but a wrong
conclusion about the *service behind them*.

| Phase 21 conclusion | Verdict | What Phase 21B found |
|---|---|---|
| ~142 GB needed, 17 GiB free → cannot proceed | **Confirmed** | Resolved by the external SSD (≈1.0 TB free) |
| Imaging is HTTPS/S3-inaccessible; Aspera only | **Confirmed** | Still true — the collection page offers exactly one imaging mechanism |
| "Route B — selective fetch: **RULED OUT**" | **Overturned** | Per-file selection *does* work through the Faspex 5 API + `ascp` |
| "The acquisition route is an indivisible Aspera package" | **Overturned** | The package is browsable and individually addressable per file |
| Package is 142 GB (page) / 156 GB (wiki) | **Resolved** | 142 GB is v5; 156 GB was v2–v4. The manifest is locked to v5, so **142 GB** is the correct figure |

The consequence is large. The five files this task needs are **3.7 %** of the
package, so the transfer was **≈6 GB, not 142 GB**:

| per study | size | share |
|---|---:|---:|
| `DTI_eddy_noreg.nii.gz` (4-D HARDI) | 255.70 MB | 82.1 % |
| 18 other unused volumes (ADC, ASL, DTI derivatives, DWI, SWI, `*_bias`, brain masks) | 44.22 MB | 14.2 % |
| **T1 + T1c + T2 + FLAIR + tumour segmentation** | **11.56 MB** | **3.7 %** |
| total | 311.48 MB | 100 % |

Phase 21's own plan (§2) called Route B "the only route that would have fit in
17 GiB" and ruled it out. It was not impossible — it was undiscoverable from the
collection page. Had it been found then, the phase would not have been blocked
by storage at all.

---

## 2. The acquisition route, exactly

### 2.1 The package is a public passcode delivery

The collection page links a Faspex delivery whose `context` query parameter is
base64 JSON carrying the package id and a **passcode published by TCIA**:

```json
{"resource":"packages","type":"external_download_package",
 "id":"1065","package_id":"1065","passcode":"<published by TCIA>",
 "email":"help@cancerimagingarchive.net"}
```

No account, no login, no personal credential is involved. Three packages are
linked from the page; only one is v5:

| package | version | size | subjects / studies |
|---|---|---:|---|
| 530 | v2 | 156 GB | 495 / 501 |
| 758 | v3, v4 | 156 GB | 495 / 501 |
| **1065** | **v5 (current)** | **142 GB** | **495 / 501** |

Package 1065 is confirmed by the page's own schema.org `DataDownload` block and
by the Faspex API, which returns the package description verbatim:

> "Data are 142 GB (.nii.gz, .bvec) across 501 folders (495 people), 12,030
> files."

501 folders and 495 people match the frozen manifest exactly.

### 2.2 Client

`ascp` was not present on this host. IBM Aspera Connect 4.2.13.820 (arm64) was
installed **with the user's explicit approval**, from the Homebrew cask
`ibm-aspera-connect`. The cask's `installer -pkg … -target /` needs `sudo`,
which cannot prompt from a non-interactive shell; the package declares
`enable_currentUserHome="true"`, so it was installed into the user's home
instead and **no root privilege was used**:

```bash
installer -pkg <cask pkg> -target CurrentUserHomeDirectory
# → ~/Applications/IBM Aspera Connect.app/Contents/Resources/ascp  (4.4.3.820)
```

`aspera-cli` 4.27.3 (`ascli`) was installed into a private `GEM_HOME`
(`~/.gem-aspera`) to drive the Faspex 5 authentication.

### 2.3 Two defects that had to be worked around

Both are in the tooling, not in the data. They are recorded because a future
re-run will hit them again.

**(a) `ascli` sends a recipient id that a public link cannot claim.**
`Faspex5#recipient_query` copies `package_info['recipients'].first['id']` into
the download query. For a TCIA public delivery that recipient is the helpdesk
account, and Faspex answers `500 Internal Server Error`
(`NoMethodError - undefined method 'starts_with?' for nil`).

**(b) Browse paths are not transfer paths.**
`packages browse` returns display paths rooted at `/UCSF-PDGM-v5`, but the
transfer spec's real server-side root is

```text
/UCSF-PDGM Version 5 - <uuid>.aspera-package/PKG - UCSF-PDGM Version 5/
```

Requesting a subset by display path therefore asks for files that do not exist,
which is what actually produced the 500 — the server does not validate the
path, it dereferences nil.

The working sequence is: ask for the **whole-package** transfer spec (empty
body → `201`), then rewrite its `paths` client-side to the wanted files under
the real root. A small wrapper around `ascli` does exactly this and changes
nothing else, so authentication, the transfer spec and the `ascp` invocation all
remain the stock gem's.

### 2.4 One tuning change that mattered

The server's transfer spec advertises `target_rate_kbps: 25000000` (25 Gbps).
Taken literally by `ascp` on an ordinary link this floods the path: the first
attempt logged 19,235 retransmits and wedged at 289 files with the session
alive but transferring nothing. Capping the target rate to 50 Mbps
(`"target_rate_kbps": 50000`) made the transfer stable end to end. Measured
throughput was ≈21 Mbps, so the cap was not the binding constraint — the link
was.

Resume is safe: `"overwrite": "diff"` means a re-run re-checks and skips files
already present, so the 289 files from the wedged attempt were retained rather
than re-fetched.

### 2.5 The transfer reported success and delivered one corrupt file

This is the most important operational finding of the phase.

`ascp` finished with `status: success` for all 2,505 files. One of them —
`UCSF-PDGM-0296_T1.nii.gz` — was corrupt. It had:

* the **correct length** (3,882,588 bytes, byte-for-byte the size of the good copy),
* a **valid NIfTI-1 header** (`sizeof_hdr` 348, magic `n+1`, shape `(240,240,155)`),
* and a deflate stream that failed at `zlib.error: Error -3 while decompressing
  data: invalid block type`.

So the transfer tool's exit status passed it, a size check would have passed it,
and a header check *did* pass it. It was caught only because a downstream stage
tried to read the actual voxels.

Two consequences, both now permanent:

1. The file was deleted and re-fetched individually (`"overwrite": "always"`),
   and the replacement verifies clean.
2. `resolve_data.py` now **fully decompresses every file** it resolves
   (`check_gzip_integrity`), not just the header. A complete rescan of all 2,505
   files afterwards found **0** corrupt. The regression test
   `test_check_gzip_integrity_rejects_damage_after_a_valid_header` reproduces the
   exact failure mode — valid header, damaged stream — so this cannot silently
   return.

The lesson generalises beyond Aspera: for this dataset, "the download tool said
success" is not evidence that the data is readable.

---

## 3. Storage

The external SSD was **not** dedicated to this project and was not treated as
if it were. It held ~978 GB of unrelated user data (phone backups, installers);
nothing was deleted, moved, reformatted or overwritten. A single new directory
was created:

```text
/Volumes/Extreme SSD/UCSF-PDGM/
  raw/           the five selected files per study, package tree preserved
  preprocessed/  the ROI cache
  metadata/      UCSF-PDGM-metadata_v5.csv
  logs/          transfer logs
  checksums/
```

| | |
|---|---|
| Volume | `Extreme SSD` → `/dev/disk4s1`, mounted at `/Volumes/Extreme SSD` |
| Filesystem | **exFAT** (GPT, "Microsoft Basic Data"), read-write, healthy |
| Capacity | 2.00 TB total |
| Free at start | ≈1.0 TB — far above the ≥160 GB gate |
| Measured write | 729 MB/s |

Two exFAT properties affect accounting and are worked around rather than
ignored:

* **1 MiB allocation blocks.** Every file, however small, consumes a whole
  block, so on-disk size exceeds logical size.
* **AppleDouble sidecars.** macOS writes a `._name` file beside each transferred
  file to carry extended attributes. `ascp` cannot be told not to trigger them.
  They are not second copies of the volumes; they are removed after transfer,
  and `resolve_data.py` ignores them when checking for duplicates so they cannot
  be mistaken for a second spelling of a sequence on a case-insensitive volume.

The raw dataset is **outside the git repository** (`/Volumes/...`), so nothing
imaging-related can be staged by accident.

---

## 4. Filename pattern — read off the package, not assumed

Phase 21 stopped partly because "the per-sequence filename pattern … was not
verified from a primary source." It now is, from the delivered package's own
directory listing:

```text
UCSF-PDGM-v5/<STUDY>_nifti/<STUDY>_T1.nii.gz
UCSF-PDGM-v5/<STUDY>_nifti/<STUDY>_T1c.nii.gz
UCSF-PDGM-v5/<STUDY>_nifti/<STUDY>_T2.nii.gz
UCSF-PDGM-v5/<STUDY>_nifti/<STUDY>_FLAIR.nii.gz
UCSF-PDGM-v5/<STUDY>_nifti/<STUDY>_tumor_segmentation.nii.gz
```

Each study folder holds 24 files; the full per-study listing is in
`docs/grade_data_resolution.json`.

### 4.1 The id spelling differs between metadata and package

This is the one place a silent off-by-one would attach a patient's label to
another patient's voxels, so it is stated explicitly and asserted in tests:

| | metadata / frozen manifest | imaging package |
|---|---|---|
| ordinary study | `UCSF-PDGM-004` (3 digits) | `UCSF-PDGM-0004` (4 digits) |
| follow-up study | `UCSF-PDGM-0391_FU016d` | `UCSF-PDGM-0391_FU016d` (identical) |

495 ordinary + 6 follow-up = 501 in both. The mapping lives only in
`training/grade/resolve_data.py::package_study_id`, and is asserted to be a
bijection onto the manifest's 501 rows.

### 4.2 Bias-corrected twins are deliberately not used

Every structural sequence also ships as `*_bias.nii.gz`. The unmodified volumes
are used, because intensity normalisation belongs to the preprocessing step
where it is recorded and reproducible. The choice is written into the
resolution report rather than left implicit.

---

## 5. Segmentation labels — verified empirically

The phase brief requires that BraTS conventions **not** be assumed. They were
not; they were measured, and then corroborated.

**Measured**, over the delivered `*_tumor_segmentation.nii.gz` volumes: dtype
`uint8`, shape `(240, 240, 155)`, and the label set

```text
{0, 1, 2, 4}
```

**Label 3 never appears.** That absence is the decisive evidence: a `{1, 2, 3}`
scheme would use 3. A handful of studies show `{0, 2, 4}` — a tumour with no
necrotic core, which is biology, not a broken file.

**Corroborated** by TCIA's own description of the collection:

> "Multicompartment tumor segmentation of study data was undertaken as part of
> the **2021 BraTS challenge**. … Segmentation included three major tumor
> compartments: enhancing tumor, non-enhancing/necrotic tumor, and surrounding
> FLAIR abnormality (sometimes referred to as edema)."

Three compartments, three non-zero labels, produced under BraTS 2021, whose
published convention is `1 = NCR/NET`, `2 = ED`, `4 = ET`.

| value | meaning | present in | source |
|---|---|---:|---|
| 0 | background | 501 / 501 | measured |
| 1 | necrotic / non-enhancing tumour core (NCR/NET) | 401 / 501 | BraTS 2021 + TCIA compartment list |
| 2 | peritumoral oedema / FLAIR abnormality (ED) | **501 / 501** | BraTS 2021 + TCIA compartment list |
| 4 | enhancing tumour (ET) | 426 / 501 | BraTS 2021 + TCIA compartment list |

The relative compartment volumes agree with those meanings: oedema is by far
the largest, then enhancing tumour, then necrotic core — the ordering glioma
pathology predicts.

Four label sets occur across the 501 studies — `{0,1,2,4}`, `{0,1,2}`,
`{0,2,4}` and `{0,2}` — i.e. **75 studies have no enhancing compartment at all**
and 100 have no necrotic core. Oedema/FLAIR abnormality is the only compartment
present in every study. This is expected: non-enhancing gliomas are common at
the lower grades, and it is why the T1c-versus-T1 check below must be read in
aggregate.

> **Not measured here, deliberately.** Whether absence of enhancement tracks
> WHO grade is an *imaging-derived* feature, and cross-tabulating it against
> grade across all 501 studies would touch the locked test split. That
> characterisation belongs in the next phase, on train/validation only.

The model's mask channel is the **whole tumour**, `segmentation > 0`, i.e. the
union of all three compartments. The individual compartments are preserved in
the raw files and are not collapsed anywhere else.

---

## 6. Modality semantics — verified physically, because headers cannot

The brief asks that modality not be inferred from filenames "if metadata/header
information can verify it". For this collection **it cannot**: every structural
volume has an **empty** NIfTI `descrip` field, identical `int16` datatype,
identical `(240, 240, 155)` shape and an identical affine. Swapping two
filenames would leave every header check green.

So the check is physical, using each sequence's defining contrast mechanism,
with the supplied segmentation as the region oracle. Every measurement is a
ratio against the same volume's own normal-brain median, which cancels the
arbitrary per-sequence intensity scale.

| check | physical basis | separates |
|---|---|---|
| label 4 brighter on `T1c` than on `T1` | gadolinium shortens T1, so the enhancing compartment is hyperintense only *after* contrast | T1c from T1 |
| CSF bright on `T2`, dark on `FLAIR` | FLAIR is inversion-recovery designed to null CSF; plain T2 shows CSF as the brightest tissue | **T2 from FLAIR** |
| label 2 hyperintense on both `T2` and `FLAIR` | label 2 *is* the T2/FLAIR abnormality compartment | sanity |

The CSF proxy is the darkest decile of `T1` inside non-tumour brain — using T1
to locate CSF keeps the T2-versus-FLAIR comparison independent of the two
volumes being compared.

**How to read a per-study failure.** The CSF check does not depend on tumour
biology and is required to hold for every study. The enhancement check is
evaluated in aggregate, because grade-2 and grade-3 gliomas frequently do not
enhance at all — a study whose label-4 compartment is empty or tiny produces a
meaningless ratio. An individual enhancement failure is biology; a CSF failure
would be a mislabelled file.

### 6.1 Results over all 501 studies

| check | passed | median ratio |
|---|---:|---|
| `t2_brighter_than_flair_at_csf` | **501 / 501 (100 %)** | T2 1.697 vs FLAIR **0.402** |
| `flair_hyperintense_in_edema` | **499 / 499 (100 %)** | 1.625 |
| `t2_hyperintense_in_edema` | 497 / 499 (99.6 %) | 1.520 |
| `t1c_brighter_than_t1_in_enhancing` | 413 / 417 (99.0 %) | T1c 1.520 vs T1 **0.940** |

`identical_volume_pairs: 0` — no two of the five files in any study are the same
bytes, so nothing was silently substituted.

**T2 and FLAIR are settled.** CSF sits at 1.70× the normal-brain median on T2
and 0.40× on FLAIR, in **every one of 501 studies**. A swap is impossible.

**T1 and T1c are settled in aggregate.** Across the 417 studies with enough
enhancing tissue to measure, the median ratio is 0.940 on T1 and 1.520 on T1c. A
global swap would invert that for all 417, not 4.

The six individual failures were each inspected rather than waved through:

| study | check | reading |
|---|---|---|
| 0015, 0031, 0045, 0124 | enhancement | `t1c` only marginally below `t1` (e.g. 1.178 vs 1.207); oedema ratios healthy on both T2 and FLAIR. Label-4 tissue that is not gadolinium-avid — a segmentation/biology property, not a file mix-up. |
| 0106, 0148 | T2 in oedema | ratio 0.99, i.e. oedema *isointense* to the normal-brain median on T2, while FLAIR is clearly bright (1.28, 1.19). The reference median includes grey matter, which is relatively bright on T2, so oedema can sit at it. FLAIR — the sequence that defines this compartment — is correct in both. |

84 studies had fewer than 200 enhancing voxels and were therefore not evaluable
for the enhancement check; they are reported as such rather than counted as
passes.

Full per-study measurements are in `docs/grade_modality_verification.json`.

---

## 7. Artefacts produced, and what stayed frozen

The frozen manifest is **not edited**. Path resolution is written to separate,
derived artefacts that reference it by content hash, and every consumer refuses
to run if that hash has drifted.

| artefact | role |
|---|---|
| `docs/grade_manifest.csv` | **unchanged**; authoritative for membership, labels, split, exposure |
| `docs/grade_manifest.lock.json` | **unchanged** |
| `docs/grade_data_resolution.json` | machine-readable resolution report |
| `docs/grade_manifest_resolved.csv` | the frozen rows **plus** the five paths, relative to a configurable dataset root |
| `docs/grade_modality_verification.json` | the physical modality checks |
| `docs/grade_cache_manifest.json` | preprocessing config, versions, per-study cache index |

Paths are stored **relative to `--dataset-root`**, so none of these files is
machine-specific; pointing the root at any copy of the package reproduces them.

New code, all under `training/grade/` and `backend/tests/`:

| file | role |
|---|---|
| `training/grade/resolve_data.py` | resolve and verify the five paths per study |
| `training/grade/verify_modalities.py` | the physical modality checks |
| `training/grade/preprocess.py` | the deterministic ROI cache |
| `backend/tests/test_grade_resolution.py` | 56 tests over all of the above |

Test suite: **612 passed, 3 skipped, 0 failed**. The pre-existing 556 passed and
3 skipped are unchanged; the difference is this phase's 56 new tests.

`training/grade/preprocess.py` deliberately **does not import**
`backend/app/inference/classification/preprocessing.py`, even though that module
implements the same ROI geometry. The plan (§4) requires the grade task to keep
a separate config, checkpoint and fingerprint with no import from
`app/inference/classification/`; coupling a research pipeline to the deployed
tumour-type model's geometry is exactly what that rule exists to prevent. The
algorithm is the same on purpose; the code is separate on purpose.

---

## 8. Preprocessing cache

Per `docs/grade_training_plan.md` §3.2, unchanged:

```text
NIfTI (T1c, FLAIR, T2, T1, segmentation)
  → reorient to canonical RAS                       (nibabel)
  → whole-tumour mask = segmentation > 0
  → in-plane tumour bounding box
  → square it, scale by context_factor, clamp to the slice
  → crop every modality with that one box
  → resample: bilinear for images, nearest for the mask
  → per-crop percentile clip (0.5 / 99.5) → min-max to [0, 1], per modality
  → stack [T1c, FLAIR, T2, mask, T1] as float16
```

Channel order is a contract, not a convenience: `array[:, :4]` **is** the
specified model input `[T1c, FLAIR, T2, tumour mask]`. T1 is channel 4,
retained for analysis only, and the cache manifest states this explicitly so a
later reader cannot mistake the two. The model specification is unchanged.

`context_factor` defaults to **2.8** only because that is the released
tumour-type classifier's swept value. It is **not** inherited as correct — the
plan requires it to be re-swept on validation for grade, where the cue is
enhancement and necrosis inside the tumour rather than location. The factor is
recorded in the cache manifest, and changing it produces a different cache.

The cache is deterministic: no RNG is used anywhere in the module, and slice
selection is `np.linspace` over the qualifying indices.

### 8.1 What was built

| | |
|---|---|
| Studies written | **501 / 501**, 0 failed |
| Patients | 495 |
| Slices | **10,003** (mean 20.0 per study) |
| Array shape | `(n_slices, 5, 128, 128)` float16 |
| Cache size | **1.526 GiB** logical (2.0 GB on exFAT, 1 MiB blocks) |
| Location | `/Volumes/Extreme SSD/UCSF-PDGM/preprocessed/`, split into `train/`, `val/`, `test/` |
| Index | `cache_manifest.json`, with a SHA-256 per study file |

This lands inside the plan's 1–4 GB estimate (it predicted ≈1.3 GB for the 2-D
configuration).

**Determinism was measured, not asserted.** Six studies were re-preprocessed
into a different output directory and their SHA-256 digests compared against the
cache manifest: **6/6 byte-identical**.

---

## 9. What has *not* been done

* No grade model exists. No baseline, no logistic regression, no
  gradient-boosted model, no ResNet-18, no calibration, no external validation.
* The locked test split has not been touched.
* `context_factor` has not been swept for this task.
* Production is unchanged: no backend, frontend, segmentation U-Net,
  `models/best_model.pth` or tumour-type classifier file was modified, and
  `who_grade` still returns `status: not_implemented`.

The next phase begins at the majority baseline, per
`docs/grade_training_plan.md` — **not** at the ResNet-18.

---

## 10. Integrity record for re-verification

TCIA supplies no per-file checksums for this package, so they were generated
locally after the corrupt-file incident:

```text
/Volumes/Extreme SSD/UCSF-PDGM/checksums/raw_sha256.txt
  2,505 lines, one SHA-256 per selected file
  sha256 of that file itself: 854dbef3fde054fee2901bb995a9f95ba658f61b05eb2ba3d539823e26970623
```

To re-verify a copy of the raw tree later:

```bash
cd "/Volumes/Extreme SSD/UCSF-PDGM/raw" && shasum -a 256 -c ../checksums/raw_sha256.txt
```

These are *local* checksums: they prove a copy still matches what was verified
here, not that it matches what TCIA holds. The independent guarantee that the
bytes are readable is the full-decompression check in `resolve_data.py`, which
is what caught the one bad file.

Per-study cache digests live in `docs/grade_cache_manifest.json`.
