# Modality slot plausibility check

**Built:** 2026-10-15 · **Artifact:** [`slot_plausibility_reference.json`](slot_plausibility_reference.json)
**Code:** `backend/app/validation/input_domain.py` · **Rebuild:** `backend/scripts/build_slot_plausibility_reference.py`

A reader who uploads T1ce into the T2 slot gets a convincing, completely wrong
segmentation. Every number downstream — volumes, diameters, WHO grade, tumour
type — is computed from that segmentation, so all of them are wrong too, and
before this check nothing anywhere said so. It is the highest-severity silent
failure mode in the application.

This check does not fix it. It asks about it.

---

## 1. What it does not do

**It never reassigns a slot.** Slot identity is the user's declaration, and that
is the honest design: the application cannot know what a file is, so it does not
pretend to. The check compares the declaration against the images and reports a
disagreement. It offers no corrected assignment, and `SlotAssessment` carries no
field that could be read as one — a test asserts the absence.

**It never gates a job.** A flagged study is segmented, measured and graded
exactly as an unflagged one. Blocking on an indicative check built from fifteen
studies would be a stronger claim than the evidence supports.

Automatic modality *classification* stays out of scope
([`../target.md`](../target.md) §6.5). After DICOM ingest lands (item 20),
identity comes from `SeriesDescription` / `EchoTime` / `RepetitionTime` — that is
reading metadata, not classifying images, and it is the only form of this that
should ever ship.

---

## 2. The statistic

Five ordering relations between the four volumes. They are co-registered, so
they can be compared voxel for voxel; each is percentile-normalised to [0, 1] on
their **shared** foreground first.

| id | What it asserts | The physics |
|---|---|---|
| `t2_bright_tail` | The T2 slot has the most prominent bright tail of the T1, T2 and FLAIR slots | CSF is brightest on T2 |
| `flair_suppresses_csf` | The brightest voxels of the T2 slot are darker in FLAIR than FLAIR's own brightest voxels are in T2 | FLAIR suppresses CSF; T2 does not |
| `t1_pair_coheres` | T1 and T1ce agree with each other more than T1 agrees with T2 | T1 and T1ce are one weighting with and without contrast |
| `t1ce_pair_coheres` | The same, from T1ce's side | as above |
| `csf_dark_on_t1` | The brightest voxels of the T2 slot are darker in T1 than the brightest voxels of FLAIR are | CSF is bright on T2 and dark on T1 |

Each relation is a **signed margin**. Positive means it holds.

Normalising on the shared mask makes every relation invariant to any positive
rescaling of a slot, so a scanner's gain, a `scl_slope` in a header and the
per-case z-score the model's own preprocessing applies cannot move it. A test
pins the invariance.

---

## 3. Why there is no threshold

A relation either holds or it inverts. The decision boundary is zero, which is
the physically meaningful place and not a fitted one, so there is nothing here
that could be overfitted to fifteen studies. This is the same reasoning the
input-similarity check gives for its own absence of a tuned cut-off
([`input_domain_check.md`](input_domain_check.md) §5), reached independently.

---

## 4. What was measured

Every study on local disk, evaluated in its correct slot assignment and in all
**23 wrong permutations** of its four slots: 15 studies, 360 evaluations.

```
correct assignments flagged            0 of 15
all wrong permutations caught        300 of 345
single-pair swaps caught              61 of 90
```

Single-pair swaps are the realistic upload error, and they separate sharply:

| Swap | Caught | |
|---|---|---|
| T1ce ↔ T2 | **15 / 15** | the failure this check exists for |
| T2 ↔ FLAIR | **15 / 15** | |
| T1 ↔ T2 | **15 / 15** | |
| T1 ↔ FLAIR | 10 / 15 | |
| T1ce ↔ FLAIR | 5 / 15 | |
| T1 ↔ T1ce | **1 / 15** | effectively invisible — see §5 |

Every swap that crosses the T1-weighted / T2-weighted boundary was caught in
every study. Those are also the swaps that do the most damage, because they
change what the tissue contrast means rather than merely degrading it.

### Margins on the correct assignment

All five relations held on all fifteen studies. The margins show the headroom:

| Study | Domain | `t2_bright_tail` | `flair_suppresses_csf` | `t1_pair_coheres` | `t1ce_pair_coheres` | `csf_dark_on_t1` |
|---|---|---|---|---|---|---|
| `BraTS2021_00002` | BraTS 2021 | +2.238 | +0.384 | +0.644 | +0.702 | +0.519 |
| `BraTS2021_00003` | BraTS 2021 | +2.027 | +0.461 | +0.506 | +0.542 | +0.245 |
| `BraTS2021_00005` | BraTS 2021 | +1.680 | +0.437 | +0.360 | +0.473 | +0.248 |
| `BraTS2021_00102` | BraTS 2021 | +1.564 | +0.277 | +1.058 | +0.932 | +0.494 |
| `BraTS2021_00495` | BraTS 2021 | +0.996 | +0.428 | +0.989 | +0.910 | +0.304 |
| `BraTS2021_00621` | BraTS 2021 | +2.019 | +0.267 | +0.963 | +0.885 | +0.394 |
| `BraTS2021_01630` | BraTS 2021 | +2.477 | +0.643 | +1.508 | +1.467 | +0.631 |
| `BraTS-SSA-00002-000` | BraTS-SSA | +1.042 | +0.196 | +0.561 | +0.600 | +0.146 |
| `BraTS-SSA-00009-000` | BraTS-SSA | +1.810 | +0.432 | +1.091 | +1.198 | +0.550 |
| `BraTS-SSA-00018-000` | BraTS-SSA | +1.302 | +0.222 | +0.919 | +0.872 | +0.399 |
| `BraTS-SSA-00028-000` | BraTS-SSA | +2.406 | **+0.072** | +0.970 | +1.042 | **+0.087** |
| `BraTS-SSA-00040-000` | BraTS-SSA | +0.893 | +0.704 | +0.372 | +0.198 | +0.367 |
| `BraTS-SSA-00074-000` | BraTS-SSA | +1.087 | +0.628 | +0.616 | +0.423 | +0.379 |
| `BraTS-GLI-00005-100` | BraTS 2024 post-tx | +1.936 | +0.248 | +0.868 | +0.776 | +0.295 |
| `BraTS-GLI-00046-100` | BraTS 2024 post-tx | +3.185 | +0.256 | +0.565 | +0.818 | +0.404 |

The thinnest margins are on `BraTS-SSA-00028-000` — `flair_suppresses_csf`
+0.072 and `csf_dark_on_t1` +0.087. That is consistent with everything else this
project has measured about BraTS-SSA: it is the domain where both shipped models
degrade ([`grade_model_card.md`](grade_model_card.md) §10), and it is where this
check comes closest to a false alarm. A correct study from that domain with
slightly less CSF contrast would flag. That is the error this check would make
first, and it would make it as a question, not as a block.

---

## 5. The blind spot, which is structural

**A T1 / T1ce swap cannot be detected by this method**, and 1 of 15 is a measure
of luck rather than of skill. T1 and T1ce are the same acquisition before and
after gadolinium: they differ only where contrast enhances, which is a small
fraction of voxels and absent entirely in a non-enhancing tumour. No relation
over whole-volume intensity ordering can separate them.

T1ce ↔ FLAIR at 5 of 15 is weak for a different reason: both have bright lesion
signal and dark-to-mid CSF, so the orderings the check rests on partly survive
the swap.

This is why a passing result is worded as **the absence of a contradiction and
nothing more**, and why the blind spot renders with a `plausible` result and not
only with an `implausible` one. A check whose silence read as confirmation would
be more dangerous than no check.

---

## 6. The three statuses

| Status | Meaning |
|---|---|
| `implausible` | At least one relation inverted. A question to the reader, carrying the §7.2 note verbatim from the server. |
| `plausible` | No relation inverted. **Not** a confirmation — see §5. |
| `not_available` | The check could not run: a missing or differently-shaped slot, a shared foreground under 10 000 voxels, or a slot with no spread. Never rendered as a pass. |

---

## 7. Limits worth stating plainly

1. **Fifteen studies.** No detection rate is claimed for a new case. The figures
   above describe what the check did on the studies it was built against.
2. **One domain family.** All fifteen are BraTS: skull-stripped, co-registered,
   1 mm isotropic. Clinical acquisitions will differ, and after DICOM ingest
   (item 20) these relations should be re-measured on converted studies.
3. **It assumes co-registration.** The conditional relations compare voxel for
   voxel. Misregistered volumes would weaken them — the application refuses
   mismatched geometry on upload, so this holds today.
4. **It cannot see a swap it has no relation for.** §5.
5. **It says nothing about image quality**, about anatomy, or about whether the
   segmentation is right. For acquisition quality, see
   [`input_domain_check.md`](input_domain_check.md) — a different question with a
   different statistic.

---

## 8. What would strengthen it

* **More studies, and from more than one domain family.** The cheapest
  improvement, and the one that would let a detection rate be quoted at all.
* **A relation that separates T1 from T1ce.** It would have to look at the
  enhancement pattern — the rim of a tumour, the vessels — which is a
  segmentation-dependent statistic rather than a whole-volume one, and it would
  fail on non-enhancing tumours. Worth attempting only with a validation set
  that contains both.
* **DICOM headers (item 20).** Then slot identity is read, not inferred, and
  this check becomes a cross-check on the conversion rather than the only line
  of defence.
