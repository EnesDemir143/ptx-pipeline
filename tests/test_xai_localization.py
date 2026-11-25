"""§6 localization: stage-2 score parity, the K1 rule, the row schema and area tertiles."""

import numpy as np
import pytest

from sharpness_matters.ptx.utils.saliency_eval import SCORE_COLUMNS, score_fold_saliency

from ptx3.xai.geometry import to_gt_grid
from ptx3.xai.localization import (
    EXTRA_COLUMNS,
    ROW_COLUMNS,
    area_tertile,
    iou,
    score_image,
)

THRESHOLDS = [0.25, 0.5, 0.75]


def _ground_truth():
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[10:40, 20:50] = 1.0
    return mask


def _map_32():
    return np.random.RandomState(0).rand(32, 32).astype(np.float32)


def test_row_schema_is_stage2_plus_the_pipeline_columns():
    assert ROW_COLUMNS[: len(SCORE_COLUMNS)] == list(SCORE_COLUMNS)
    extras = ROW_COLUMNS[len(SCORE_COLUMNS) :]
    assert extras == EXTRA_COLUMNS
    assert {"method", "seed", "area_fraction", "k4_included"} <= set(extras)


def test_scores_match_stage2_on_the_main_rule():
    ground_truth = _ground_truth()
    cam = _map_32()
    saliency = to_gt_grid(cam, ground_truth.shape, "full_extent")
    stage2 = score_fold_saliency([cam], ground_truth, THRESHOLDS)
    rows = score_image(
        image_id="img-1",
        prob=0.7,
        tau=0.5,
        saliency_gt=saliency,
        ground_truth=ground_truth,
        thresholds=THRESHOLDS,
        method="g0",
        seed=0,
        label=1,
    )
    assert len(rows) == len(THRESHOLDS)
    for row in rows:
        reference = stage2["scores"]["main"][row["threshold"]]
        assert row["iou"] == pytest.approx(reference["iou"], rel=0, abs=1e-12)
        assert row["precision"] == pytest.approx(reference["precision"], abs=1e-12)
        assert row["coverage"] == pytest.approx(reference["coverage"], abs=1e-12)
        assert row["empty_pred_mask"] == int(reference["empty_pred_mask"])
        assert row["hit"] == pytest.approx(stage2["hit"], abs=1e-12)
        assert row["pixel_auprc"] == pytest.approx(stage2["pixel_auprc"], abs=1e-12)
        assert row["method"] == "g0"
        assert row["seed"] == 0
        assert row["area_fraction"] == pytest.approx(ground_truth.mean(), abs=1e-12)
        assert row["k4_included"] == 1
        assert row["decision"] == 1
        assert tuple(row[key] for key in ROW_COLUMNS)


def test_threshold_rows_are_minmax_and_geq():
    ground_truth = np.zeros((8, 8), dtype=np.float32)
    ground_truth[0:4, :] = 1.0
    saliency = np.zeros((8, 8), dtype=np.float32)
    saliency[0, :] = 1.0  # min-max keeps a 0/1 map unchanged; >= keeps the exact-threshold row
    rows = score_image(
        image_id="img-2",
        prob=0.2,
        tau=0.5,
        saliency_gt=saliency,
        ground_truth=ground_truth,
        thresholds=[1.0],
        method="h",
        seed=11,
        label=1,
    )
    row = rows[0]
    assert row["coverage"] == pytest.approx(8.0 / 64.0)
    assert row["empty_pred_mask"] == 0
    assert row["k4_included"] == 0
    assert row["decision"] == 0
    assert row["iou"] == pytest.approx(0.25)


def test_positive_image_with_empty_gt_raises():
    ground_truth = np.zeros((16, 16), dtype=np.float32)
    with pytest.raises(RuntimeError):
        score_image(
            image_id="unscorable",
            prob=0.9,
            tau=0.5,
            saliency_gt=np.ones((16, 16), dtype=np.float32),
            ground_truth=ground_truth,
            thresholds=THRESHOLDS,
            method="g0",
            seed=0,
            label=1,
        )


def test_negative_image_with_empty_gt_is_scoreable():
    ground_truth = np.zeros((16, 16), dtype=np.float32)
    rows = score_image(
        image_id="negative",
        prob=0.1,
        tau=0.5,
        saliency_gt=np.ones((16, 16), dtype=np.float32),
        ground_truth=ground_truth,
        thresholds=THRESHOLDS,
        method="g0",
        seed=0,
        label=0,
    )
    assert all(row["pixel_auprc"] == 0.0 for row in rows)
    assert all(row["hit"] == 0.0 for row in rows)


def test_shape_mismatch_and_empty_thresholds_raise():
    ground_truth = _ground_truth()
    with pytest.raises(ValueError):
        score_image(
            image_id="bad-shape",
            prob=0.5,
            tau=0.5,
            saliency_gt=np.ones((32, 32), dtype=np.float32),
            ground_truth=ground_truth,
            thresholds=THRESHOLDS,
            method="g0",
            seed=0,
            label=1,
        )
    with pytest.raises(ValueError):
        score_image(
            image_id="bad-gt",
            prob=0.5,
            tau=0.5,
            saliency_gt=np.ones(32, dtype=np.float32),
            ground_truth=np.ones(32, dtype=np.float32),
            thresholds=THRESHOLDS,
            method="g0",
            seed=0,
            label=1,
        )
    with pytest.raises(ValueError):
        score_image(
            image_id="no-threshold",
            prob=0.5,
            tau=0.5,
            saliency_gt=np.ones((8, 8), np.float32),
            ground_truth=np.ones((8, 8), np.float32),
            thresholds=[],
            method="g0",
            seed=0,
            label=1,
        )


def test_iou_two_empty_masks_is_one():
    empty = np.zeros((4, 4), dtype=bool)
    assert iou(empty, empty) == 1.0
    assert iou(empty, np.ones((4, 4), dtype=bool)) == 0.0
    half = np.zeros((4, 4), dtype=bool)
    half[0, :] = True
    assert iou(half, half) == 1.0


def test_area_tertile_partitions_on_the_bounds():
    bounds = [0.05, 0.15]
    assert area_tertile(0.01, bounds) == 0
    assert area_tertile(0.05, bounds) == 0
    assert area_tertile(0.10, bounds) == 1
    assert area_tertile(0.15, bounds) == 1
    assert area_tertile(0.20, bounds) == 2
    with pytest.raises(ValueError):
        area_tertile(0.2, [0.1])
