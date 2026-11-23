"""Region-wise calibration (Q5). Synthetic arrays only."""
import numpy as np
import pytest

from ml.eval import calibration_ece as ce

SHAPE = (6, 6, 6)


def _softmax(rng):
    p = rng.dirichlet(np.ones(4), size=SHAPE)
    return np.moveaxis(p, -1, 0)


def test_region_probabilities_follow_the_brats_regions():
    p = np.zeros((4, 1, 1, 3))
    p[:, 0, 0, 0] = [0.1, 0.2, 0.3, 0.4]
    p[:, 0, 0, 1] = [1, 0, 0, 0]
    p[:, 0, 0, 2] = [0, 0, 1, 0]
    r = ce.region_probabilities(p)
    assert r["WT"][0, 0].tolist() == pytest.approx([0.9, 0.0, 1.0])
    assert r["TC"][0, 0].tolist() == pytest.approx([0.6, 0.0, 0.0]) and r["ET"][0, 0].tolist() == pytest.approx([0.4, 0.0, 0.0])
    with pytest.raises(ValueError):
        ce.region_probabilities(np.ones((4, 1, 1, 1)))
    lab = ce.region_labels(np.array([0, 1, 2, 4]))
    assert lab["WT"].tolist() == [False, True, True, True] and lab["TC"].tolist() == [False, True, False, True] and lab["ET"].tolist() == [False, False, False, True]
    with pytest.raises(ValueError):
        ce.region_labels(np.array([3]))


def test_bins_ece_and_the_mask():
    prob = np.array([0.0, 0.05, 0.5, 0.99, 1.0, 0.7])
    member = np.array([0, 0, 1, 1, 1, 0], bool)
    mask = np.array([1, 1, 1, 1, 1, 0], bool)  # the last voxel is outside the brain
    b = ce.bin_statistics(prob, member, mask)
    assert b["count"].sum() == 5 and b["count"][0] == 2 and b["count"][7] == 1 and b["count"][14] == 2  # 1.0 is in the last bin
    expected = (abs(0.05 - 0) + abs(0.5 - 1) + abs(1.99 - 2)) / 5
    assert ce.ece_from_bins(b) == pytest.approx(expected)
    perfect = ce.bin_statistics(np.array([0.0, 1.0]), np.array([0, 1], bool), np.ones(2, bool))
    assert ce.ece_from_bins(perfect) == 0.0
    with pytest.raises(ValueError):
        ce.ece_from_bins(ce.bin_statistics(prob, member, np.zeros(6, bool)))


def test_a_perfectly_calibrated_patient_scores_near_zero_and_an_overconfident_one_does_not():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, size=200_000)
    y = rng.uniform(0, 1, size=p.size) < p
    calibrated = ce.ece_from_bins(ce.bin_statistics(p, y, np.ones(p.size, bool)))
    overconfident = ce.ece_from_bins(ce.bin_statistics(np.where(p > 0.5, 1.0, 0.0), y, np.ones(p.size, bool)))
    assert calibrated < 0.01 and overconfident > 0.2


def test_study_ece_is_the_mean_over_patients_with_a_patient_bootstrap_interval():
    rng = np.random.default_rng(1)
    patients = []
    for _ in range(12):
        probs = _softmax(rng)
        labels = np.array([0, 1, 2, 4])[rng.integers(0, 4, size=SHAPE)]
        patients.append(ce.case_bins(probs, labels, np.ones(SHAPE, bool)))
    out = ce.study_ece(patients, n_resamples=500)
    for r in ce.REGIONS:
        per = [ce.ece_from_bins(p[r]) for p in patients]
        assert out[r]["mean_ece"] == pytest.approx(np.mean(per)) and out[r]["ci_low"] <= out[r]["mean_ece"] <= out[r]["ci_high"]
        assert out[r]["n_patients"] == 12 and out[r]["n_bins"] == 15
    with pytest.raises(ValueError):
        ce.study_ece([])
