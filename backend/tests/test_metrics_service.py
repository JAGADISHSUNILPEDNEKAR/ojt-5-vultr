import numpy as np

from app.services.metrics_service import MetricsService


def test_metrics_service_empty_both():
    svc = MetricsService()
    pred = np.zeros((10, 10, 10), dtype=np.int16)
    gt = np.zeros((10, 10, 10), dtype=np.int16)
    spacing = (1.0, 1.0, 1.0)

    res = svc.compute_evaluation(pred, gt, spacing)
    
    assert res.available is True
    assert res.ground_truth_available is True
    assert res.mean_dice is None
    assert res.mean_hd95.value_mm == 0.0
    assert res.mean_hd95.defined is True
    
    for cls in res.per_class:
        assert cls.dice.value == 1.0
        assert cls.dice.both_empty is True
        assert cls.hd95.value_mm == 0.0
        assert cls.hd95.defined is True
        assert cls.hd95.reason == "both_empty"


def test_metrics_service_perfect_match():
    svc = MetricsService()
    pred = np.zeros((10, 10, 10), dtype=np.int16)
    pred[2:5, 2:5, 2:5] = 1
    
    gt = np.zeros((10, 10, 10), dtype=np.int16)
    gt[2:5, 2:5, 2:5] = 1
    
    spacing = (1.0, 1.0, 1.0)

    res = svc.compute_evaluation(pred, gt, spacing)
    
    ncr = next(c for c in res.per_class if c.label == 1)
    
    assert ncr.dice.value == 1.0
    assert ncr.dice.both_empty is False
    assert ncr.hd95.value_mm == 0.0
    assert ncr.hd95.defined is True


def test_metrics_service_one_sided_empty():
    svc = MetricsService()
    pred = np.zeros((10, 10, 10), dtype=np.int16)
    pred[2:5, 2:5, 2:5] = 1
    
    gt = np.zeros((10, 10, 10), dtype=np.int16)
    
    spacing = (1.0, 1.0, 1.0)

    res = svc.compute_evaluation(pred, gt, spacing)
    
    ncr = next(c for c in res.per_class if c.label == 1)
    
    assert ncr.dice.value == 0.0
    assert ncr.dice.both_empty is False
    assert ncr.hd95.value_mm is None
    assert ncr.hd95.defined is False
    assert ncr.hd95.reason == "one_sided_empty"


def test_metrics_service_partial_overlap():
    svc = MetricsService()
    pred = np.zeros((10, 10, 10), dtype=np.int16)
    pred[0, 0, 0] = 1
    pred[0, 0, 1] = 1
    
    gt = np.zeros((10, 10, 10), dtype=np.int16)
    gt[0, 0, 1] = 1
    gt[0, 0, 2] = 1
    
    spacing = (1.0, 1.0, 1.0)

    res = svc.compute_evaluation(pred, gt, spacing)
    
    ncr = next(c for c in res.per_class if c.label == 1)
    
    # Intersection is 1 voxel [0,0,1]
    # Sum is 2 + 2 = 4
    # Dice = 2 * 1 / 4 = 0.5
    assert ncr.dice.value == 0.5
    assert ncr.hd95.defined is True
    # HD95 should be positive distance
    assert ncr.hd95.value_mm > 0


def test_composite_metrics_score_the_union_not_the_labels():
    svc = MetricsService()
    pred = np.zeros((12, 12, 12), dtype=np.int16)
    gt = np.zeros((12, 12, 12), dtype=np.int16)

    # The same solid block in both, but every voxel is labelled NCR in the
    # prediction and ET in the ground truth. Per-label Dice is 0 for both
    # classes; the tumour core they form is identical, so TC Dice is 1.
    pred[3:6, 3:6, 3:6] = 1
    gt[3:6, 3:6, 3:6] = 4

    res = svc.compute_evaluation(pred, gt, (1.0, 1.0, 1.0))
    by_label = {c.label: c for c in res.per_class}
    by_key = {c.key: c for c in res.per_composite}

    assert by_label[1].dice.value == 0.0
    assert by_label[4].dice.value == 0.0
    assert by_key["TC"].dice.value == 1.0
    assert by_key["WT"].dice.value == 1.0
    # ET genuinely disagrees: predicted empty against a non-empty truth.
    assert by_key["ET"].dice.value == 0.0
    assert by_key["ET"].hd95.defined is False


def test_composite_metrics_carry_their_member_labels():
    svc = MetricsService()
    pred = np.zeros((8, 8, 8), dtype=np.int16)
    gt = np.zeros((8, 8, 8), dtype=np.int16)
    pred[2:4, 2:4, 2:4] = 2
    gt[2:4, 2:4, 2:4] = 2

    res = svc.compute_evaluation(pred, gt, (1.0, 1.0, 1.0))
    by_key = {c.key: c for c in res.per_composite}

    assert by_key["WT"].labels == [1, 2, 4]
    assert by_key["TC"].labels == [1, 4]
    assert by_key["ET"].labels == [4]
    assert by_key["WT"].class_name == "WT (Whole Tumor)"


def test_per_label_means_keep_their_meaning_beside_the_composite_means():
    svc = MetricsService()
    pred = np.zeros((12, 12, 12), dtype=np.int16)
    gt = np.zeros((12, 12, 12), dtype=np.int16)

    pred[2:8, 3:6, 4:6] = 1
    pred[3:5, 3:5, 4:6] = 4
    gt[2:8, 3:6, 4:6] = 1
    gt[3:6, 3:5, 4:6] = 4

    res = svc.compute_evaluation(pred, gt, (1.0, 1.0, 1.0))

    per_label = [c.dice.value for c in res.per_class if not c.dice.both_empty]
    per_composite = [c.dice.value for c in res.per_composite if not c.dice.both_empty]

    assert res.mean_dice.value == np.mean(per_label)
    assert res.mean_composite_dice.value == np.mean(per_composite)
    # The two means are computed over different region sets and must not be
    # assumed interchangeable by any client.
    assert res.mean_dice.value != res.mean_composite_dice.value


def test_composite_means_are_none_when_nothing_was_scored():
    svc = MetricsService()
    empty = np.zeros((8, 8, 8), dtype=np.int16)

    res = svc.compute_evaluation(empty, empty, (1.0, 1.0, 1.0))

    # Every composite is both-empty, so no Dice value enters the mean.
    assert res.mean_composite_dice is None
    assert all(c.dice.both_empty for c in res.per_composite)


def test_a_brats2023_ground_truth_is_scored_on_canonical_labels():
    """A BraTS-Africa ground truth labels ET 3. Scored as it arrives, every ET
    and TC number would read 0 against a prediction that is in fact perfect.
    """
    svc = MetricsService()
    pred = np.zeros((10, 10, 10), dtype=np.int16)
    pred[2:5, 2:5, 2:5] = 1
    pred[5:8, 2:5, 2:5] = 4

    gt = np.zeros((10, 10, 10), dtype=np.int16)
    gt[2:5, 2:5, 2:5] = 1
    gt[5:8, 2:5, 2:5] = 3

    res = svc.compute_evaluation(pred, gt, (1.0, 1.0, 1.0))

    assert res.ground_truth_label_convention == "brats2023"
    et = next(c for c in res.per_class if c.label == 4)
    assert et.dice.value == 1.0
    assert et.dice.both_empty is False
    composites = {c.key: c.dice.value for c in res.per_composite}
    assert composites["ET"] == 1.0
    assert composites["TC"] == 1.0


def test_a_brats2024_ground_truth_scores_et_from_3_and_excludes_the_cavity():
    """The post-treatment release puts ET at 3 and a resection cavity at 4.

    Read as 2021 the cavity would be scored as enhancing tumour, which is the
    one mistake this convention makes easy. ET must come from label 3, and the
    cavity must leave the scored labels entirely.
    """
    svc = MetricsService()
    pred = np.zeros((10, 10, 10), dtype=np.int16)
    pred[2:5, 2:5, 2:5] = 1
    pred[5:8, 2:5, 2:5] = 4

    gt = np.zeros((10, 10, 10), dtype=np.int16)
    gt[2:5, 2:5, 2:5] = 1
    gt[5:8, 2:5, 2:5] = 3
    gt[2:5, 5:8, 2:5] = 4  # resection cavity, nowhere near the prediction

    res = svc.compute_evaluation(pred, gt, (1.0, 1.0, 1.0))

    assert res.ground_truth_label_convention == "brats2024"
    assert res.ground_truth_resection_cavity_voxels == 27
    et = next(c for c in res.per_class if c.label == 4)
    assert et.dice.value == 1.0, "ET came from label 3, not from the cavity"
    composites = {c.key: c.dice.value for c in res.per_composite}
    assert composites["ET"] == 1.0
    assert composites["WT"] == 1.0, "the cavity is not part of the whole tumour"
    assert gt[2, 5, 2] == 4, "the caller's array must not be touched"


def test_a_cavity_the_model_fills_is_counted_against_it():
    """Dropping the cavity to background is not the same as ignoring it."""
    svc = MetricsService()
    gt = np.zeros((10, 10, 10), dtype=np.int16)
    gt[2:5, 2:5, 2:5] = 3
    gt[5:8, 2:5, 2:5] = 4

    pred = np.zeros((10, 10, 10), dtype=np.int16)
    pred[2:5, 2:5, 2:5] = 4
    pred[5:8, 2:5, 2:5] = 4  # calls the cavity enhancing tumour

    res = svc.compute_evaluation(pred, gt, (1.0, 1.0, 1.0))

    et = next(c for c in res.per_class if c.label == 4)
    assert et.dice.value < 1.0, "cavity voxels predicted as tumour are false positives"


def test_a_ground_truth_without_a_cavity_reports_no_cavity_count():
    svc = MetricsService()
    pred = np.zeros((8, 8, 8), dtype=np.int16)
    pred[2:5, 2:5, 2:5] = 4
    gt = pred.copy()

    res = svc.compute_evaluation(pred, gt, (1.0, 1.0, 1.0))

    assert res.ground_truth_resection_cavity_voxels is None


def test_a_canonical_ground_truth_reports_its_own_convention():
    svc = MetricsService()
    pred = np.zeros((8, 8, 8), dtype=np.int16)
    pred[2:5, 2:5, 2:5] = 4
    gt = pred.copy()

    res = svc.compute_evaluation(pred, gt, (1.0, 1.0, 1.0))

    assert res.ground_truth_label_convention == "brats2021"


def test_scoring_does_not_modify_the_caller_s_ground_truth_array():
    svc = MetricsService()
    pred = np.zeros((8, 8, 8), dtype=np.int16)
    pred[2:5, 2:5, 2:5] = 4
    gt = np.zeros((8, 8, 8), dtype=np.int16)
    gt[2:5, 2:5, 2:5] = 3

    svc.compute_evaluation(pred, gt, (1.0, 1.0, 1.0))

    assert set(np.unique(gt).tolist()) == {0, 3}
