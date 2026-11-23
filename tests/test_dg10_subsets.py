"""DG-10 sequence-subset conditions: exploratory, outside the 55-condition grid. Synthetic arrays only."""
import numpy as np
import pytest

from ml.augment import degrade
from ml.eval import evaluate as ev
from ml.eval import protocol as p


def test_the_ten_subsets_are_every_pair_and_triple_and_never_primary():
    subs = p.SEQUENCE_SUBSET_CONDITIONS
    assert len(subs) == 10 and all(c.family == "absent_subset" and not c.primary for c in subs)
    sizes = sorted(len(c.sequence.split("+")) for c in subs)
    assert sizes == [2] * 6 + [3] * 4
    assert {c.condition_id for c in subs} >= {"absent__t1+t1ce", "absent__t2+flair", "absent__t1+t1ce+t2", "absent__t1ce+t2+flair"}
    assert len(p.CONDITIONS) == 55 and len(p.PRIMARY_CONDITIONS) == 23  # the grid and its families are unchanged
    assert all(c.condition_id in p.VALID_CONDITION_IDS and c.condition_id in p.CONDITIONS_BY_ID for c in subs)
    assert not set(c.condition_id for c in subs) & set(c.condition_id for c in p.CONDITIONS)


def test_a_subset_zero_fills_exactly_its_sequences_and_nothing_else():
    rng = np.random.default_rng(0)
    vols = {s: rng.uniform(1, 2, size=(4, 4, 4)).astype(np.float32) for s in p.SEQUENCES}
    out, record = ev.apply_evaluation_condition(vols, "absent__t1+t2+flair", "SYN-0001")
    assert all(not out[s].any() for s in ("t1", "t2", "flair")) and np.array_equal(out["t1ce"], vols["t1ce"])
    assert record["seed"] is None and record["parameter"] == "zero-filled" and all(vols[s].any() for s in p.SEQUENCES)  # inputs unchanged
    with pytest.raises(KeyError):  # the training code's degradation module does not know DG-10 and stays byte-unchanged (EVAL-1 E1)
        degrade.apply_condition(vols, "absent__t1+t2+flair", "SYN-0001")
    grid, grid_record = ev.apply_evaluation_condition(vols, "absent__t1", "SYN-0001")
    ref, ref_record = degrade.apply_condition(vols, "absent__t1", "SYN-0001")
    assert all(np.array_equal(grid[s], ref[s]) for s in p.SEQUENCES) and grid_record == ref_record  # the grid is delegated unchanged


def test_exposure_and_evaluation_dependencies():
    assert p.exposure("M1", "absent__t1+t1ce") == p.exposure("M3", "absent__t1+t1ce") == "seen"
    assert p.exposure("M0", "absent__t1+t1ce") == p.exposure("M2", "absent__t1+t1ce") == "unseen"
    assert "dg10_sequence_subsets" in ev.dependencies(("absent__t1+t2",)) and "absent_definition" in ev.dependencies(("absent__t1+t2",))
    assert "dg10_sequence_subsets" not in ev.dependencies(("absent__t1",))
    assert p.review_status("dg10_sequence_subsets") == "APPROVED" and p.PARAMS_BY_KEY["dg10_sequence_subsets"].decision == "DG-10"  # G1-EVAL-A
    spec = ev.EvaluationSpec(cohort="synthetic", model_id="M0", seed=0, purpose="development", conditions=("absent__t1+t1ce",), checkpoint_sha256="x")
    assert spec.conditions == ("absent__t1+t1ce",)
    with pytest.raises(ValueError):
        ev.EvaluationSpec(cohort="synthetic", model_id="M0", seed=0, purpose="development", conditions=("absent__t1+t1",), checkpoint_sha256="x")
