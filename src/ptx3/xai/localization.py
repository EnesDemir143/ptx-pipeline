"""Localization scoring on the reference GT grid (protocol §9.4, §9.6).

The row schema is stage 2's ``SCORE_COLUMNS`` plus the columns this pipeline adds
(``method``, ``seed``, ``area_fraction``, the K4 bridge ``k4_included`` and the lesion-size
group ``area_tertile``: an integer 0/1/2 bucket of the image's GT area fraction against
the locked pilot bounds), so an E3/E4 CSV stays comparable with stage 2.
The score rule is stage 2's main rule: per-image
min-max of the map on the GT grid, then ``>= threshold``. ``hit`` and ``pixel_auprc`` are
threshold-free and repeated on every threshold row, exactly as stage 2 writes them.
Protocol A7 fixes the thresholds at {0.25, 0.50, 0.75} (no dataset or OOF round selects
one) and adds ``dice = 2·IoU/(1+IoU)`` on the same masks; :func:`overlap_summary` gives
the descriptive ``mIoU_3``/``mIoU@0.50``/Dice rows, none of which gates a hypothesis.

K1 is the main cohort: every GT-positive image is scored from its positive-class CAM,
independent of the decision. A GT-positive image with an empty reference mask cannot be
scored and raises (it is neither scored nor dropped).
"""

from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from sharpness_matters.ptx.corrected.preprocess import minmax_per_image
from sharpness_matters.ptx.utils.saliency_eval import (
    SCORE_COLUMNS,
    calculate_precision,
    hit_indicator,
    pixel_average_precision,
)

EXTRA_COLUMNS = ["method", "seed", "area_fraction", "k4_included", "area_tertile", "dice"]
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


def fixed_thresholds(values: Sequence[float], source: str = "thresholds") -> List[float]:
    """The configured CAM thresholds, checked against protocol A7's fixed set.

    A7 fixes ``T = {0.25, 0.50, 0.75}``: no dataset or OOF round selects or optimises a
    threshold, so a runner refuses any other list from a plain dict override. Order is
    irrelevant; the values must equal the fixed set exactly, because ``overlap_summary``
    and the threshold-keyed CSV rows match them exactly.
    """
    from ptx3.config import FIXED_CAM_THRESHOLDS

    thresholds = [float(value) for value in values]
    if len(thresholds) != len(FIXED_CAM_THRESHOLDS) or any(
        left != right
        for left, right in zip(sorted(thresholds), FIXED_CAM_THRESHOLDS)
    ):
        raise ValueError(
            f"{source}: the CAM binarisation thresholds are fixed at "
            f"{list(FIXED_CAM_THRESHOLDS)} (protokol A7); got {thresholds}"
        )
    return thresholds


def dice_from_iou(value: float) -> float:
    """Dice of the same two masks from their Jaccard index (``2·IoU/(1+IoU)``).

    ``iou`` is non-negative, so the transformation is monotone and never divides by
    zero; two empty masks give ``iou = 1`` and therefore ``dice = 1`` as well.
    """
    score = float(value)
    if not np.isfinite(score) or score < 0.0:
        raise ValueError(f"IoU must be finite and non-negative, got {value!r}")
    return float(2.0 * score / (1.0 + score))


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
    area_bounds: Sequence[float],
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
    tertile = area_tertile(area_fraction, area_bounds)
    probability = float(prob)
    decision = int(probability >= float(tau))
    rows: List[Dict[str, Any]] = []
    for threshold in threshold_values:
        predicted = normalized >= threshold
        overlap = iou(gt_binary, predicted)
        rows.append(
            {
                "image_id": str(image_id),
                "prob": probability,
                "decision": decision,
                "threshold": threshold,
                "iou": overlap,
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
                "area_tertile": tertile,
                "dice": dice_from_iou(overlap),
            }
        )
    return rows


#: A7 descriptive OOF-only sensitivity sweep, 0.05..0.95 in steps of 0.05. Nothing selects
#: a threshold from it; the fixed three-threshold rows stay the only scored artefact.
SENSITIVITY_THRESHOLDS: Tuple[float, ...] = tuple(
    round(0.05 * step, 2) for step in range(1, 20)
)
SENSITIVITY_COLUMNS = ["image_id", "method", "threshold", "iou", "dice", "coverage"]


def sensitivity_rows(
    image_id: str,
    method: str,
    saliency_gt: np.ndarray,
    ground_truth: np.ndarray,
    thresholds: Sequence[float] = SENSITIVITY_THRESHOLDS,
) -> List[Dict[str, Any]]:
    """IoU/Dice/coverage of one image's re-normalised GT-grid map on a threshold sweep."""
    gt_binary = np.asarray(ground_truth) > 0
    saliency = np.asarray(saliency_gt, dtype=np.float32)
    if saliency.shape != gt_binary.shape:
        raise ValueError(
            f"saliency {saliency.shape} and ground truth {gt_binary.shape} must share "
            "the GT grid"
        )
    normalized = minmax_per_image(saliency)
    rows: List[Dict[str, Any]] = []
    for threshold in thresholds:
        predicted = normalized >= float(threshold)
        overlap = iou(gt_binary, predicted)
        rows.append(
            {
                "image_id": str(image_id),
                "method": str(method),
                "threshold": float(threshold),
                "iou": overlap,
                "dice": dice_from_iou(overlap),
                "coverage": float(predicted.sum()) / float(predicted.size),
            }
        )
    return rows


def overlap_summary(
    rows: Iterable[Dict[str, Any]], thresholds: Sequence[float]
) -> Dict[str, Dict[str, Any]]:
    """Descriptive per-method overlap aggregates on the fixed thresholds (A7).

    ``mIoU_3`` is the mean of one image's IoUs over the three fixed thresholds, then the
    mean over images; ``mIoU@0.50`` is the 0.50-threshold column. Dice is derived from
    the same masks (``2·IoU/(1+IoU)``) with the identical two-stage averaging and the
    same thresholds. These are descriptive rows: nothing here gates a hypothesis and
    no threshold is selected. Every method must hold every requested threshold for
    every image, so a caller cannot average a partial grid.
    """
    fixed = sorted({float(value) for value in thresholds})
    if 0.5 not in fixed:
        raise ValueError("overlap_summary needs the fixed 0.50 threshold row")
    collected: Dict[str, Dict[str, Dict[float, Tuple[float, float]]]] = {}
    for row in rows:
        method = str(row["method"])
        image_id = str(row["image_id"])
        threshold = float(row["threshold"])
        if threshold not in fixed:
            continue
        score = float(row["iou"])
        dice = float(row.get("dice", dice_from_iou(score)))
        collected.setdefault(method, {}).setdefault(image_id, {})[threshold] = (
            score,
            dice,
        )
    summary: Dict[str, Dict[str, Any]] = {}
    for method, by_image in sorted(collected.items()):
        if not by_image:
            continue
        first = next(iter(by_image.values()))
        missing = [value for value in fixed if value not in first]
        if missing:
            raise ValueError(
                f"method {method!r} has no IoU rows for threshold(s) {missing}"
            )
        for image_id, by_threshold in by_image.items():
            missing = [value for value in fixed if value not in by_threshold]
            if missing:
                raise ValueError(
                    f"{method}/{image_id}: missing threshold(s) {missing}"
                )
        count = len(by_image)
        miou_3 = float(
            np.mean([np.mean([by[value][0] for value in fixed]) for by in by_image.values()])
        )
        dice_3 = float(
            np.mean([np.mean([by[value][1] for value in fixed]) for by in by_image.values()])
        )
        miou_half = float(np.mean([by[0.5][0] for by in by_image.values()]))
        dice_half = float(np.mean([by[0.5][1] for by in by_image.values()]))
        summary[method] = {
            "n_images": count,
            "thresholds": fixed,
            "miou_3": miou_3,
            "miou_at_0_5": miou_half,
            "dice_3": dice_3,
            "dice_at_0_5": dice_half,
        }
    return summary
