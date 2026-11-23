"""`qualitative_example_rule`'s selection (DD-29). Synthetic rows only."""
import hashlib

import pandas as pd
import pytest

from ml.eval import qualitative as q


def _rows(values, model="M0", seed=0, cond="clean"):
    rows = []
    for cid, (wt, tc, et) in values.items():
        for r, v in zip(("WT", "TC", "ET"), (wt, tc, et)):
            rows.append({"case_id": cid, "model_id": model, "seed": seed, "condition_id": cond, "region": r, "dice": v})
    return pd.DataFrame(rows)


def test_worst_lower_median_and_best_of_the_mean_dice():
    vals = {"SYN-0001": (0.9, 0.9, 0.9), "SYN-0002": (0.3, 0.3, 0.3), "SYN-0003": (0.6, 0.6, 0.6), "SYN-0004": (0.7, 0.7, 0.7)}
    got = q.select_examples(_rows(vals), model_id="M0", seed=0, condition_id="clean")
    assert (got["worst"], got["median"], got["best"], got["n"]) == ("SYN-0002", "SYN-0003", "SYN-0001", 4)  # lower median of 4: index 1


def test_ties_are_broken_by_the_sha256_of_the_case_id():
    vals = {"SYN-0101": (0.5, 0.5, 0.5), "SYN-0102": (0.5, 0.5, 0.5), "SYN-0103": (0.5, 0.5, 0.5)}
    order = sorted(vals, key=lambda c: hashlib.sha256(c.encode()).hexdigest())
    got = q.select_examples(_rows(vals), model_id="M0", seed=0, condition_id="clean")
    assert (got["worst"], got["median"], got["best"]) == (order[0], order[1], order[2])


def test_it_selects_within_one_model_seed_and_condition_and_refuses_undefined_values():
    df = pd.concat([_rows({"SYN-0001": (0.9, 0.9, 0.9), "SYN-0002": (0.2, 0.2, 0.2)}),
                    _rows({"SYN-0001": (0.1, 0.1, 0.1), "SYN-0002": (0.8, 0.8, 0.8)}, model="M3")])
    assert q.select_examples(df, model_id="M3", seed=0, condition_id="clean")["best"] == "SYN-0002"
    with pytest.raises(ValueError, match="no rows"):
        q.select_examples(df, model_id="M1", seed=0, condition_id="clean")
    with pytest.raises(ValueError, match="undefined"):
        q.select_examples(_rows({"SYN-0001": (0.9, 0.9, float("nan"))}), model_id="M0", seed=0, condition_id="clean")
    with pytest.raises(ValueError, match="one row per case"):
        q.select_examples(pd.concat([_rows({"SYN-0001": (0.9, 0.9, 0.9)})] * 2), model_id="M0", seed=0, condition_id="clean")


def test_the_mean_over_regions_decides_not_the_minimum():
    vals = {"SYN-0201": (0.9, 0.9, 0.1), "SYN-0202": (0.5, 0.5, 0.5), "SYN-0203": (0.95, 0.95, 0.95)}  # means 0.633, 0.5, 0.95
    assert q.select_examples(_rows(vals), model_id="M0", seed=0, condition_id="clean")["worst"] == "SYN-0202"


def test_only_the_named_seed_is_used():
    df = pd.concat([_rows({"SYN-0301": (0.9, 0.9, 0.9), "SYN-0302": (0.2, 0.2, 0.2)}, seed=0),
                    _rows({"SYN-0301": (0.1, 0.1, 0.1), "SYN-0302": (0.8, 0.8, 0.8)}, seed=1)])
    assert q.select_examples(df, model_id="M0", seed=1, condition_id="clean")["best"] == "SYN-0302"
