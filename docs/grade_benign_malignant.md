# Benign / malignant — a definition applied, not a model

**Status: shipped. No model was trained, and none could have been.**

This document explains why the benign/malignant line in the result is a WHO CNS
2021 definition rather than a prediction, what it is conditional on, and which
three implementations were rejected and why.

Implementation: `backend/app/inference/grade/malignancy.py`.
Entry points: `malignancy_for_group(group, premise)` holds the definition and
is what serving code calls; `derive_malignancy(payload, premise)` is the
wrapper for a caller holding a raw service payload that needs its status
checked first; `premise_for_type(type, label)` is the single place the tumour
type is read.
Schema: `WhoGradeMalignancy` in `backend/app/schemas/grade.py`.
Display: `MalignancyBlock` in `frontend/src/components/results/WhoGradePanel.tsx`.

---

## 1. The label does not exist in either dataset

This repository trains on two datasets. Neither carries a benign/malignant
annotation, so there is nothing to fit and — more importantly — nothing to
measure a fit against.

### 1.1 UCSF-PDGM, the WHO-grade cohort

Every one of the 501 studies is a diffuse glioma. The full diagnosis
distribution, from `UCSF-PDGM-metadata_v5.csv`:

| Final pathologic diagnosis (WHO 2021) | Studies |
| --- | ---: |
| Glioblastoma, IDH-wildtype | 374 |
| Astrocytoma, IDH-mutant | 90 |
| Astrocytoma, IDH-wildtype | 24 |
| Oligodendroglioma, IDH-mutant, 1p/19q-codeleted | 13 |
| **Total** | **501** |

Under WHO CNS 2021 every entry in that table, at every grade the cohort
contains (2, 3 and 4), is malignant. **The cohort is 100 % malignant.**

A benign/malignant head trained here would learn a constant. It would score
100 % accuracy on its own test split and carry exactly zero information,
because it would never have seen a benign tumour and could not recognise one.
That is not a model; it is the prior, wearing a model's clothes.

### 1.2 The figshare tumour-type dataset

Cheng et al., DOI 10.6084/m9.figshare.1512427.v8, carries tumour type
(meningioma / glioma / pituitary) and nothing else. No grade, no malignancy.
This is why the tumour-type panel has always reported `not_implemented` for
both, and it still does.

---

## 2. What was rejected

### 2.1 Train a benign/malignant classifier

Rejected: §1 — there is no label in either dataset here. The separate question
of training one on an *external* dataset and importing it was investigated on
2026-10-01 and also rejected; the four candidates, their verdicts and the
reasons are recorded in
[`grade_dataset_comparison.md`](grade_dataset_comparison.md) §8. The short
version: the only scientifically serious candidate is a 96-patient
meningioma **grading** set under controlled access, graded to WHO 2016, whose
test split would be the same ~8-patient support that already produced a null
result twice.

### 2.2 Map tumour type to malignancy

The tempting one:

```text
meningioma -> benign       NOT PERFORMED
pituitary  -> benign       NOT PERFORMED
glioma     -> malignant    NOT PERFORMED
```

Rejected for three independent reasons, any one of which is sufficient:

1. **It is an unvalidated label mapping**, the same move
   `grade_task_definition.md` §2.3 refuses for HGG/LGG → WHO grade. There is
   no benign/malignant ground truth in the figshare dataset, so the mapping's
   error rate cannot be measured — not approximately, not at all.
2. **It is wrong often enough to matter.** Roughly a fifth of meningiomas are
   WHO grade 2 or 3 (atypical or anaplastic) rather than benign grade 1. A
   rule that calls every meningioma benign is confidently wrong on a clinically
   important minority.
3. **It compounds two error rates.** The tumour-type classifier reports
   0.9583 accuracy *on its own dataset*, and the result page already warns that
   BraTS-format input sits outside its acquisition domain. Feeding that output
   into a malignancy rule would multiply an unmeasured mapping error by an
   out-of-domain classification error, and nothing here has measured the
   product.

### 2.3 Say nothing

This was the previous behaviour, and it was defensible. It was rejected because
one honest statement is in fact available (§3), and the page was already
implicitly making a weaker version of it: it displayed a WHO CNS grade 4
prediction next to the words "No malignancy call is predicted or displayed",
which left a reader to do the inference themselves, unaided and unwarned about
the premise.

---

## 3. What is shipped

One statement, derived:

```text
who_grade.status == "completed"
    and who_grade.grade_group in {"4", "2-3"}
        -> malignant
```

**The justification is the classification system, not a model.** WHO CNS 2021
grades diffuse gliomas 2, 3 and 4, and all three are malignant. The grade
model's cohort is diffuse glioma by construction. So given a grade group, the
malignancy follows by definition, with no parameters, no training data and no
error of its own beyond the grade prediction's.

### 3.1 The premise, which is the whole caveat

**This holds only if the tumour is a diffuse glioma.** On a meningioma, a
pituitary tumour, a metastasis or a non-tumour finding, the premise fails and
the statement does not apply.

This premise is `limitations[0]` on every payload and renders inside the block
on the page — not in a tooltip, not in a collapsed section, and not only in the
limitations list further down.

### 3.2 The premise is checked, and a contradiction withholds the statement

The grade model **has no tumour-type gate** — `JobQueue._grade_case` runs it on
any segmented study. So on a meningioma it still returns a grade group, and an
earlier version of this feature printed **"Malignant"** on a tumour that is
roughly four in five likely benign. Disclosing the premise in a limitations
list was not enough, because the headline word was still wrong.

`premise_for_type` now classifies the tumour-type prediction into three states,
and it is the single place that reads the type:

| Premise | Tumour type | Effect |
|---|---|---|
| `contradicted` | meningioma, pituitary | Malignancy **withheld**; the grade carries a cohort caution above it |
| `supported` | glioma | Malignancy derived as before |
| `unknown` | absent, unrecognised, or a malformed classification block | Behaviour unchanged from before this check existed |

`withheld` is its own status, not a quieter `derived`. It carries no `call`, so
there is no word on screen a reader could mistake for a result, and its reason
says explicitly: *"This is not a finding that the tumour is benign: it is the
absence of a claim."*

The grade, the group and the probability are **never** altered. The caution
renders above them because a reader who takes only the headline is exactly the
reader who needs it.

> **Superseded for BraTS input, 2026-10-01.** `premise_for_type` is unchanged
> and still correct, but it no longer fires on any real case: the result
> service reads the tumour type only when that prediction is *asserted*, and
> on the BraTS-format input this application accepts it never is (ARCHITECTURE
> .md, *The tumour type is not asserted*). The reason is evidence —
> hand-checked over ten studies of known glioma, the type classifier was right
> six times, so letting it withhold the grade model's statement pointed the
> asymmetry the wrong way: the grade model is the in-domain one here. The
> table above describes what happens on an in-domain upload path, which is
> reachable through `input_domain` and stays under test. On BraTS input the
> premise is `unknown` and the malignancy derives as normal, with its
> diffuse-glioma premise stated in `limitations` as always — and the grade
> panel now carries its cohort limit **unconditionally**, which covers the
> genuine non-glioma that a classifier-driven caution would have missed.

### 3.3 Why this is not the chaining §9.2 forbids

`grade_task_definition.md` §9.2 rules out chaining the tumour-type classifier
to **gate** a grade prediction, on the grounds that it compounds two error
rates nobody has measured. That reasoning is about using the classifier to
*produce* an output.

Using it to withhold is the opposite operation with the opposite risk profile:

* a tumour-type **false positive** for meningioma costs a caveat on a grade
  that is still displayed in full;
* a tumour-type **false negative** leaves the previous behaviour exactly as it
  was.

Neither direction can manufacture a malignancy claim. That asymmetry is the
entire justification, and it is enforced rather than asserted:
`premise_for_type` returns no `call` field at all, and a parametrised test
checks across every (grade group x tumour type) combination that the resulting
call is either the one the grade alone would give, or nothing.

### 3.4 The shape enforces the honesty

| Property | Why |
| --- | --- |
| No probability, confidence or score field — anywhere | There is no model to be confident. A number would turn a definition into a claim nobody measured, so the schema makes one unavailable rather than merely discouraged. A test asserts the payload contains no numeric value at all. |
| `is_prediction: false`, a required literal | A client reads this structurally instead of parsing prose. |
| `call` is `"malignant"` or `null` — there is no `"benign"` | WHO CNS grade 1 entities are outside the grade model's cohort. The absence of a benign call is a limit of the cohort and must never render as evidence against one. |
| `limitations` is required and non-empty | The premise cannot be dropped by a client that only reads `call`. |
| Derived on read, never from the stored blob | `build_who_grade_info` re-applies the definition every time, so a stored record cannot carry a malignancy that disagrees with its own grade group, and results written before this field existed gain it without re-running inference. |

### 3.5 What it is not

* **Not a prognosis.** Malignant is not a survival statement.
* **Not a stage.** No cancer stage is produced anywhere in this system.
* **Not a treatment implication.**
* **Not independent of the grade.** It inherits every error the grade
  prediction makes, including the 0.474 specificity on the grade 2–3 group. A
  study wrongly called grade 4 is still called malignant — which happens to be
  right for the reason that it was a glioma all along, not because the model
  was right.
* **Not a second opinion on the tumour type.** It does not consult the
  tumour-type classifier, and a test asserts the function's signature takes the
  grade payload alone.

---

## 4. Tests

`backend/tests/test_grade_malignancy.py` — 56 tests, mostly negative:
no probability of any kind in the payload, `is_prediction` structurally false,
no path to a benign call, refusal on every non-graded input (including the
grade groups `"1"` and `"2"` that this binary model cannot issue), the premise
present and first, a stored malignancy discarded in favour of a fresh
derivation, and the parametrised property test asserting that no tumour type
can produce or change a malignancy call. A second group covers the premise
through the result service: a non-glioma type withholds the statement while
leaving the grade, group and probability untouched; a malformed classification
block leaves the premise unchecked rather than failing the grade.

`frontend/src/components/results/WhoGradePanel.test.tsx` — the block renders
"Derived, not predicted", contains no percentage or progress bar, shows the
glioma premise and the WHO edition, renders for both grade groups, and
disappears entirely when the study was never graded or when the backend sent a
block claiming to be a prediction. A further group covers the contradicted
premise: the cohort caution appears above the grade, the grade and probability
are unchanged, the malignancy renders as "Not stated" with no call, and the
word *Malignant* appears **nowhere** on the panel.

`frontend/src/components/results/WhoGradePanel.real.test.tsx` — the same
assertions against the verbatim payload the production API returns, which was
re-captured by running the real serving function rather than hand-edited.

### 4.1 One test worth explaining

`test_result_service_does_not_fabricate_a_completed_status_literal` guards a
rule that belongs to a different feature. `test_classification_no_mock.py`
greps the served modules for the literal `"status": "completed"` and asserts
only the trained classifier's `service.py` contains it — the anti-fabrication
rule that stops any other module emitting a completed classification.

The first version of this wiring called
`derive_malignancy({"status": "completed", "grade_group": ...})` from
`result_service.py`. That dict was only ever an argument to a pure function and
never a status being written, but a grep cannot tell the two apart, and the
rule is worth more than the convenience. Hence `malignancy_for_group`, which
takes the group directly, and this test, which fails in the same place the grep
would and says why.

