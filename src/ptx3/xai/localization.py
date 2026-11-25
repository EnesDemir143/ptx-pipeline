"""Localization scoring on the reference GT grid (protocol §9.5, §7.4).

The row schema is stage 2's ``SCORE_COLUMNS`` plus the columns this pipeline adds
(``method``, ``seed``, ``area_fraction`` and the K4 bridge ``k4_included``), so an E3/E4
CSV stays comparable with stage 2. The score rule is stage 2's main rule: per-image
min-max of the map on the GT grid, then ``>= threshold``. ``hit`` and ``pixel_auprc`` are
threshold-free and repeated on every threshold row, exactly as stage 2 writes them.

K1 is the main cohort: every GT-positive image is scored from its positive-class CAM,
independent of the decision. A GT-positive image with an empty reference mask cannot be
scored and raises (it is neither scored nor dropped, §7.4).
"""

from typing import Any, Dict, List, Sequence

import numpy as np

from sharpness_matters.ptx.corrected.preprocess import minmax_per_image
from sharpness_matters.ptx.utils.saliency_eval import (
    SCORE_COLUMNS,
    calculate_precision,
    hit_indicator,
    pixel_average_precision,
)

EXTRA_COLUMNS = ["method", "seed", "area_fraction", "k4_included"]
ROW_COLUMNS = list(SCORE_COLUMNS) + EXTRA_COLUMNS


def iou(ground_truth: np.ndarray, prediction: np.ndarray) -> float:
    """Jaccard index of two binary masks; two empty masks are identical (1.0).

    Byte-for-byte the definition of stage 2's ``saliency_eval._iou``, which is private and
    therefore not imported. The two-empty case is 1.0, not 0.0: an empty GT with an empty
    prediction is a perfect match.
    """
    gt = np.asarray(ground_truth).astype(bool)
    pred = np.asarray(prediction).astype(bool)
    union = int(np.logical_or(gt, pred).sum())
    if union == 0:
        return 1.0
    return float(np.logical_and(gt, pred).sum()) / union


def area_tertile(area_fraction: float, bounds: Sequence[float]) -> int:
    """0/1/2 bucket of a GT area fraction against the two OOF-pilot percentiles.

    A value equal to a bound stays in the lower bucket, so the tertiles partition the
    observed range without an off-by-one at the percentile itself.
    """
    if len(bounds) != 2:
        raise ValueError(f"area tertiles need exactly two bounds, got {list(bounds)}")
    value = float(area_fraction)
    return int(sum(1 for bound in bounds if value > float(bound)))


def score_image(
    *,
    image_id: str,
    prob: float,
    tau: float,
    saliency_gt: np.ndarray,
    ground_truth: np.ndarray,
    thresholds: Sequence[float],
    method: str,
    seed: int,
    label: int,
) -> List[Dict[str, Any]]:
    """One row per threshold for one GT-positive image (K1, decision independent)."""
    threshold_values = [float(value) for value in thresholds]
    if not threshold_values:
        raise ValueError("at least one threshold is required")
    gt = np.asarray(ground_truth)
    if gt.ndim != 2:
        raise ValueError(
            f"ground truth must be 2-D on the reference grid, got shape {gt.shape}"
        )
    gt_binary = gt > 0
    if int(label) == 1 and not gt_binary.any():
        raise RuntimeError(
            "cannot score localization for GT-positive image "
            f"{image_id}: its reference-grid mask is empty"
        )
    saliency = np.asarray(saliency_gt, dtype=np.float32)
    if saliency.shape != gt.shape:
        raise ValueError(
            f"saliency {saliency.shape} and ground truth {gt.shape} must share the GT grid"
        )
    normalized = minmax_per_image(saliency)
    hit = float(hit_indicator(normalized, gt_binary))
    pixel_auprc = float(pixel_average_precision(normalized, gt_binary))
    area_fraction = float(gt_binary.mean())
    probability = float(prob)
    decision = int(probability >= float(tau))
    rows: List[Dict[str, Any]] = []
    for threshold in threshold_values:
        predicted = normalized >= threshold
        rows.append(
            {
                "image_id": str(image_id),
                "prob": probability,
                "decision": decision,
                "threshold": threshold,
                "iou": iou(gt_binary, predicted),
                "precision": calculate_precision(
                    gt_binary.astype(np.uint8), normalized, threshold
                ),
                "coverage": float(predicted.sum()) / float(predicted.size),
                "empty_pred_mask": int(not predicted.any()),
                "hit": hit,
                "pixel_auprc": pixel_auprc,
                "method": str(method),
                "seed": int(seed),
                "area_fraction": area_fraction,
                "k4_included": int(decision == 1),
            }
        )
    return rows
