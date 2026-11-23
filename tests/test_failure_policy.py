"""systemic_failure_stop_rule (SFR-1 version 2; DD-16): classification, the single C4 retry, T5, masking and the register texts."""
import pytest
import torch

from ml.eval import evaluate as ev
from ml.eval import failure_policy as fp
from ml.eval import protocol


@pytest.mark.parametrize("exc, stage, expected", [
    (KeyboardInterrupt(), "inference", "C5"),
    (SystemExit(1), "read", "C5"),
    (TypeError("x"), "inference", "C3"),
    (AssertionError("x"), "read", "C3"),
    (NotImplementedError("x"), "validate", "C3"),
    (RuntimeError("CUDA error: an illegal memory access was encountered"), "inference", "C2"),
    (RuntimeError("CUDNN_STATUS_INTERNAL_ERROR"), "preprocess", "C2"),
    (MemoryError(), "read", "C2"),
    (fp.SecondOutOfMemory("again"), "inference", "C2"),
    (torch.cuda.OutOfMemoryError("CUDA out of memory"), "inference", "C4"),
    (RuntimeError("CUDA out of memory. Tried to allocate"), "inference", "C4"),
    (torch.cuda.OutOfMemoryError("CUDA out of memory"), "preprocess", "C1"),  # out-of-memory outside inference is not C4
    (OSError("disk"), "write", "C1"),
    (ValueError("bad header"), "read", "C1"),
    (ValueError("odd"), "inference", "C6"),
    (RuntimeError("injected inference failure"), "inference", "C6"),
])
def test_classification_follows_the_order_c5_c3_c2_c4_c1_c6(exc, stage, expected):
    assert fp.classify(exc, stage) == expected


def test_an_out_of_memory_error_with_a_c2_marker_is_still_out_of_memory():
    assert fp.classify(RuntimeError("CUDA out of memory; CUDA error noted"), "inference") == "C4"
    with pytest.raises(ValueError):
        fp.classify(ValueError(), "elsewhere")


def test_only_c4_is_retried_once_and_a_second_out_of_memory_is_c2():
    calls, freed = [], []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "ok"

    assert fp.run_with_retry(flaky, free_memory=lambda: freed.append(1)) == ("ok", 2) and freed == [1]

    def always_oom():
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(fp.SecondOutOfMemory):
        fp.run_with_retry(always_oom, free_memory=lambda: None)
    once = []

    def other():
        once.append(1)
        raise RuntimeError("injected inference failure")

    with pytest.raises(RuntimeError):
        fp.run_with_retry(other, free_memory=lambda: pytest.fail("a non-C4 error must not be retried"))
    assert once == [1]


def test_t5_fires_only_above_one_percent_of_the_planned_case_conditions():
    assert not fp.t5_fired(1, 100) and fp.t5_fired(2, 100) and not fp.t5_fired(0, 0) and fp.T5_FRACTION == 0.01


def test_messages_are_masked_and_hashed():
    message, digest = fp.masked_message(RuntimeError("failed on BraTS2021_99123 at /kaggle/input/x/BraTS2021_99123_t1.nii.gz"))
    assert "BraTS2021_99123" not in message and "/kaggle" not in message and len(digest) == 64
    rec = fp.stop_record(ValueError("odd"), stage="inference", trigger="T1", case_index=4, condition_id="clean", counts={})
    assert (rec["status"], rec["class"], rec["exception_type"]) == ("STOPPED", "C6", "ValueError")


def test_the_implemented_texts_are_the_registers_and_the_rule_is_a_confirmatory_dependency():
    assert ev.FAILED_CASE_POLICY_IMPLEMENTED == protocol.param("failed_case_policy")
    assert ev.SYSTEMIC_FAILURE_STOP_RULE_IMPLEMENTED == protocol.param("systemic_failure_stop_rule")
    assert protocol.param("failed_case_policy").endswith('"inference error on a case" means a C4 error under systemic_failure_stop_rule; '
                                                         'every other error stops the run and is never scored')
    assert protocol.param("systemic_failure_stop_rule").startswith("Errors. Every error in an evaluation run is classified, checked in the order C5, C3, C2, C4, C1, C6")
    assert "systemic_failure_stop_rule" in ev.EVALUATION_DEPENDENCIES
    assert protocol.review_status("systemic_failure_stop_rule") == "APPROVED" and protocol.PARAMS_BY_KEY["systemic_failure_stop_rule"].decision == "B6-A"  # G1-EVAL-A


def test_t5_stops_an_evaluation_and_seals_it(tmp_path, monkeypatch):
    from tests._synthetic import SYN_VAL  # noqa: F401
    from tests.test_eval_batch1 import FailFirstCalls, PATCH, _source, _spec
    import tests._synthetic as syn
    from ml.eval import runs
    from ml.eval.caselists import case_list_sha256
    monkeypatch.setattr(runs, "LOCKED_TEST_N", len(syn.SYN_LOCKED))
    monkeypatch.setattr(runs, "LOCKED_TEST_SHA256", case_list_sha256(syn.SYN_LOCKED))
    locked = runs.LockedCaseList.from_ids(syn.SYN_LOCKED)
    root = tmp_path / "data"
    for c in syn.SYN_VAL:
        syn.write_case(root, c)
    with pytest.raises(ev.EvaluationStopped) as stopped:  # one recovered retry is above 1% of 6 planned case-conditions
        ev.evaluate(_source(root, locked, tmp_path), FailFirstCalls(1, exc=torch.cuda.OutOfMemoryError), _spec(),
                    out_csv=tmp_path / "t5.csv", patch_size=PATCH)
    assert (stopped.value.record["class"], stopped.value.record["trigger"]) == ("C4", "T5")
    assert (tmp_path / "incomplete" / "t5.stopped.csv").exists() and not (tmp_path / "t5.csv").exists()
