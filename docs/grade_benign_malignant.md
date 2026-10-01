# Benign / malignant — a definition applied, not a model

**Status: shipped. No model was trained, and none could have been.**

This document explains why the benign/malignant line in the result is a WHO CNS
2021 definition rather than a prediction, what it is conditional on, and which
three implementations were rejected and why.

Implementation: `backend/app/inference/grade/malignancy.py`.
Entry points: `malignancy_for_group(group)` holds the definition and is what
serving code calls; `derive_malignancy(payload)` is the wrapper for a caller
that holds a raw service payload and needs the status checked first.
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

Rejected: §1 — there is no label. See `grade_task_definition.md` §5.2 for the
same reasoning applied to a task that at least *has* a label and still failed
on sample size.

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

**This holds only if the tumour is a diffuse glioma, and the system cannot
establish that.** The tumour-type classifier was trained on an unrelated
dataset and has never been evaluated as a gate for the grade model, so it is
not used as one (`grade_task_definition.md` §9.2). On a meningioma, a pituitary
tumour, a metastasis or a non-tumour finding, the premise fails and the
statement does not apply.

This premise is `limitations[0]` on every payload and renders inside the block
on the page — not in a tooltip, not in a collapsed section, and not only in the
limitations list further down.

### 3.2 The shape enforces the honesty

| Property | Why |
| --- | --- |
| No probability, confidence or score field — anywhere | There is no model to be confident. A number would turn a definition into a claim nobody measured, so the schema makes one unavailable rather than merely discouraged. A test asserts the payload contains no numeric value at all. |
| `is_prediction: false`, a required literal | A client reads this structurally instead of parsing prose. |
| `call` is `"malignant"` or `null` — there is no `"benign"` | WHO CNS grade 1 entities are outside the grade model's cohort. The absence of a benign call is a limit of the cohort and must never render as evidence against one. |
| `limitations` is required and non-empty | The premise cannot be dropped by a client that only reads `call`. |
| Derived on read, never from the stored blob | `build_who_grade_info` re-applies the definition every time, so a stored record cannot carry a malignancy that disagrees with its own grade group, and results written before this field existed gain it without re-running inference. |

### 3.3 What it is not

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

`backend/tests/test_grade_malignancy.py` — 27 tests, mostly negative:
no probability of any kind in the payload, `is_prediction` structurally false,
no path to a benign call, refusal on every non-graded input (including the
grade groups `"1"` and `"2"` that this binary model cannot issue), the premise
present and first, a stored malignancy discarded in favour of a fresh
derivation, and the signature test that would fail if anyone added a
tumour-type argument.

`frontend/src/components/results/WhoGradePanel.test.tsx` — the block renders
"Derived, not predicted", contains no percentage or progress bar, shows the
glioma premise and the WHO edition, renders for both grade groups, and
disappears entirely when the study was never graded or when the backend sent a
block claiming to be a prediction.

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

