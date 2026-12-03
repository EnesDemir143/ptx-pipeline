"""OOF XAI pilot on the winning candidate's five fold checkpoints (protokol §9.3-§9.7).

Every GT-positive development image is scored by the model of *its own* validation
fold, so the maps are out-of-fold exactly like the OOF probabilities selection used.
The pilot measures, per image and per method:

- localization on the frozen 1024x1024 annotation grid (K1: every positive image,
  independent of the decision), for G0, HiResCAM and every LayerCAM ``l_candidates``
  entry;
- the threshold-free faithfulness pair (ROAD MoRF/LeRF and deletion/insertion AUC)
  for the same methods on the input grid;
- the HiResCAM identity ``sum(A * dz/dA) == z - fc.bias`` and the G0/H Pearson
  divergence;
- the B-gate baseline: the mean of the development positive masks, but only of the
  *other* folds for a given fold's images, so the baseline never sees the mask of the
  image it scores;
- the random-pair SSIM reference the sanity check is read against, and the GT area
  tertile bounds ``xai.yaml`` needs after the pilot.

The pilot summary also freezes a canonical ``settings`` block (road seed and
percentiles, deletion steps/baseline, identity rtol, sanity and bootstrap settings, the
fusion layer list and the winner CV-record digest) so ``ptx3 xai lock`` can refuse a
lock whose ``xai.yaml`` no longer matches the run the pilot actually made.
Maps are written one image at a time (``maps/<image_id>.npz``, keys ``gt|<method>`` and
``raw|<method>``): accumulating ~2,100 images x ~8 methods x two grids in memory is not
feasible, so nothing here grows with the number of images except the CSV rows.
The pilot selects nothing: ``selected``/``margins``/``area_tertiles`` in ``xai.yaml``
are filled by a human from these outputs and frozen with ``ptx3 xai lock``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from sharpness_matters.config.load_config import cfg as stage2_cfg
from sharpness_matters.ptx.corrected.cv_record import load_cv_record
from sharpness_matters.ptx.corrected.frozen import manifest_dir, sha256_file
from sharpness_matters.ptx.corrected.make_fold_manifest import (
    FOLD_MANIFEST_NAME,
    load_fold_manifest,
)
from sharpness_matters.ptx.utils.saliency_eval import resize_to_gt_grid

from ptx3.config import XaiConfig, load_xai
from ptx3 import cost as cost_module
from ptx3.cost import hardware_record
from ptx3.lock import publish_staged
from ptx3.model.classifier import PTXClassifier
from ptx3.provenance import git_commit, pipeline_root
from ptx3.transforms import build_eval_transform
from ptx3.xai.cams import (
    classify_divergence,
    divergence,
    divergence_summary,
    g0,
    hirescam,
    hirescam_identity,
    layercam,
    layercam_fusion,
)
from ptx3.xai.faithfulness import (
    ATOM_PX,
    DEFAULT_DELETED_PERCENTS,
    FULL_CURVE_DELETED_PERCENTS,
    MIN_RANDOM_REPETITIONS,
    RANDOM_ROAD_REPETITIONS,
    deletion_insertion,
    random_order_curve,
    random_order_road,
    road_scores,
)
from ptx3.xai.geometry import RULES as GEOMETRY_RULES
from ptx3.xai.geometry import layer_stride_offset, to_gt_grid, to_input_grid
from ptx3.xai.localization import (
    ROW_COLUMNS,
    SENSITIVITY_COLUMNS,
    fixed_thresholds,
    overlap_summary,
    score_image,
    sensitivity_rows,
)
from ptx3.xai.sanity import random_pair_ssim
from ptx3.xai.targets import parse_l_candidate

LOCALIZATION_CSV = "localization.csv"
FAITHFULNESS_CSV = "faithfulness.csv"
DIVERGENCE_CSV = "divergence.csv"
SENSITIVITY_CSV = "threshold_sensitivity.csv"
IDENTITY_JSON = "identity.json"
SANITY_JSON = "sanity.json"
TERTILES_JSON = "area_tertiles.json"
MAPS_DIR = "maps"
CURVES_DIR = "curves"
BASELINES_DIR = "baselines"
MAPS_INDEX_CSV = "maps_index.csv"
CURVES_INDEX_CSV = "curves_index.csv"
SUMMARY_JSON = "summary.json"
#: XAI cost record written next to ``summary.json`` (provisional until M §17 fixes
#: the artefact names; the docs only require one cost record per run).
XAI_COST_JSON = "xai_cost.json"

#: Per-method XAI cost subset (P §11.3, M §15.12, M §16 #9, B6): fixed size and seed.
#: The order is the SHA-256 ranking of each id under the real frozen manifest hash and
#: the fixed seed; every method measures the same ordered ids. The manifest hash and
#: the selected order's own ``id_digest`` are recorded. 100 is fixed by the protocol;
#: with fewer images every id is used and ``n`` records the real count.
XAI_COST_SUBSET_SIZE = 100
XAI_COST_SUBSET_SEED = 0

#: The XAI timing rule copies ``ptx3.cost``: >=10 iterations and >=1 s warm-up, 50
#: iterations per block, >=5 blocks, stop at IQR/median <= 0.10 or the 60 s block
#: budget, report the median of block medians with the IQR across them.
XAI_COST_WARMUP_ITERATIONS = cost_module.WARMUP_ITERATIONS
XAI_COST_WARMUP_SECONDS = cost_module.WARMUP_SECONDS
XAI_COST_BLOCK_ITERATIONS = cost_module.BLOCK_ITERATIONS
XAI_COST_MIN_BLOCKS = cost_module.MIN_BLOCKS
XAI_COST_MAX_BLOCK_SECONDS = cost_module.MAX_BLOCK_SECONDS
XAI_COST_MAX_IQR_RATIO = cost_module.MAX_IQR_RATIO

XAI_COST_SPEC = "P §11.3; M §15.12; M §16 #9 (B6)"
XAI_COST_TIME_NOTE = (
    "per image: forward + backward + map; batch 1; the warm-up iterations/seconds, "
    "block iterations, minimum blocks, per-block time budget and IQR/median stop "
    "threshold recorded in this protocol are the rule actually used; the statistic is "
    "the median of block medians + the IQR across them (descriptive)"
)
XAI_COST_MEMORY_NOTE = (
    "total window peak after torch.cuda.reset_peak_memory_stats (model parameters and "
    "inputs are included; this is not an incremental peak). The "
    "peak_delta_vs_plain_inference fields are the difference of two separately "
    "measured window peaks (XAI run minus plain inference), labelled "
    "'duz cikarima gore tepe farki'; the peaks can occur at different moments and in "
    "different allocator states, so the delta is neither a simultaneous nor an "
    "incremental peak and is not guaranteed non-negative (M §15.12)"
)

BASELINE_METHOD = "mean_mask"
G0_METHOD = "g0"
H_METHOD = "hirescam"

#: B4 schema version of the stored raw CAM records.
CAM_DEF_VERSION = "b4-2026-12-02"
#: B4 index columns, in order.
MAP_INDEX_COLUMNS = [
    "image_id",
    "cohort",
    "stage",
    "fold",
    "method",
    "target_layer",
    "grid_h",
    "grid_w",
    "dtype",
    "min",
    "max",
    "nan_count",
    "prob",
    "checkpoint_sha256",
    "geometry",
    "img_size",
    "file",
    "file_sha256",
    "created_utc",
]
CURVE_INDEX_COLUMNS = [
    "image_id",
    "cohort",
    "stage",
    "fold",
    "seed",
    "model_seed",
    "road_seed",
    "file",
    "file_sha256",
    "created_utc",
]


# --------------------------------------------------------------------------- helpers


def xai_values(xai_config: Any) -> Dict[str, Any]:
    """The plain settings dict from an ``XaiConfig``, a path or a dict."""
    if isinstance(xai_config, XaiConfig):
        return xai_config.to_dict()
    if isinstance(xai_config, (str, Path)):
        return load_xai(xai_config).to_dict()
    if isinstance(xai_config, dict):
        return json.loads(json.dumps(xai_config))
    raise TypeError(
        f"xai config must be an XaiConfig, a path or a dict, got "
        f"{type(xai_config).__name__}"
    )


def _geometry_kwargs(net: Any, layer: Optional[str], img_size: int, rule: str) -> Dict[str, Any]:
    """Stride/offset of one layer for ``center_aligned``; empty for ``full_extent``."""
    if rule != "center_aligned" or layer is None:
        return {}
    stride, offset = layer_stride_offset(net, str(layer), int(img_size))
    return {"stride": float(stride), "offset": float(offset)}


def map_on_gt_grid(
    cam: np.ndarray, net: Any, layer: Optional[str], gt_shape: Sequence[int],
    img_size: int, rule: str,
) -> np.ndarray:
    """One 2-D CAM on the reference GT grid (input-grid maps are resized full-frame)."""
    if layer is None:
        return resize_to_gt_grid(np.asarray(cam, dtype=np.float32), tuple(gt_shape))
    return to_gt_grid(
        np.asarray(cam, dtype=np.float32),
        tuple(gt_shape),
        rule,
        img_size=int(img_size),
        **_geometry_kwargs(net, layer, img_size, rule)
    )


def map_on_input_grid(
    cam: np.ndarray, net: Any, layer: Optional[str], img_size: int, rule: str
) -> np.ndarray:
    """One 2-D CAM on the ``img_size`` input grid (faithfulness metrics need it)."""
    if layer is None:
        array = np.asarray(cam, dtype=np.float32)
        if array.shape != (int(img_size), int(img_size)):
            raise ValueError(
                f"input-grid map must be {img_size}x{img_size}, got {array.shape}"
            )
        return array
    return to_input_grid(
        np.asarray(cam, dtype=np.float32),
        int(img_size),
        rule,
        **_geometry_kwargs(net, layer, img_size, rule)
    )


def normalization_pair(recipe: Dict[str, Any]) -> Tuple[float, float]:
    """``(mean, std)`` of the recipe's declared eval normalisation.

    The dataset's ``item["data"]`` is already model-space when
    ``input.normalization`` is not ``none``. The perturbation metrics must delete and
    impute on the raw ``[0, 1]`` image (ROAD's absolute noise and the zero/mean fill
    are defined there), so the runner inverts exactly this normalisation for the
    faithfulness calls and re-applies it only inside the model forward
    (:class:`_NormalizedInputNet`). The pair is read from the declared transform
    itself, not a second copy of the constants.
    """
    input_block = recipe.get("input")
    if not isinstance(input_block, dict) or "normalization" not in input_block:
        raise RuntimeError(
            "the recipe declares no input.normalization; the XAI runner cannot tell "
            "whether item['data'] is raw [0,1] or normalised model input"
        )
    name = str(input_block["normalization"])
    if name == "none":
        return 0.0, 1.0
    from torchvision.transforms import Normalize

    for step in build_eval_transform(recipe).transforms:
        if isinstance(step, Normalize):
            mean = step.mean
            std = step.std
            if len(mean) != 1 or len(std) != 1:
                raise RuntimeError(
                    f"input.normalization {name!r} does not define a single-channel "
                    "mean/std"
                )
            return float(mean[0]), float(std[0])
    raise RuntimeError(
        f"input.normalization {name!r} declares no normalisation step; the runner "
        "cannot invert it for raw-space perturbation"
    )


class _NormalizedInputNet(nn.Module):
    """Apply the declared normalisation inside the forward pass.

    Faithfulness perturbs a raw ``[0, 1]`` batch; ROAD's metric and
    ``deletion_insertion`` call the model directly, so wrapping the network keeps the
    perturbation in raw space while the forward sees the same model-space input the
    inference path uses. Nothing is clamped: the wrapper only applies the declared
    affine map.
    """

    def __init__(self, net: nn.Module, mean: float, std: float):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(float(mean), dtype=torch.float32))
        self.register_buffer("std", torch.tensor(float(std), dtype=torch.float32))

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        return self.net((batch - self.mean) / self.std)


def to_raw_input(batch: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    """Invert the declared normalisation: model-space batch -> raw ``[0, 1]`` batch."""
    return batch * float(std) + float(mean)


def require_full_road_curve(percentiles: Sequence[float]) -> List[float]:
    """The configured ``road_percentiles`` must be A5's fixed full {10..90} grid.

    The primary score is the fixed {10..50} AOPC window and the secondary robustness
    row is the full curve; both are protocol constants, so a config that declares any
    other grid is refused instead of silently changing the locked definition.
    """
    values = sorted(float(value) for value in percentiles)
    expected = sorted(float(value) for value in FULL_CURVE_DELETED_PERCENTS)
    if len(values) != len(expected) or any(
        abs(left - right) > 1e-9 for left, right in zip(values, expected)
    ):
        raise ValueError(
            "road_percentiles: the ROAD full curve is fixed at "
            f"{list(FULL_CURVE_DELETED_PERCENTS)} (protokol A5); got {values}"
        )
    return [float(value) for value in percentiles]


def faithfulness_curves(
    perturbation_net: nn.Module,
    x_raw: torch.Tensor,
    input_map: np.ndarray,
    steps: int,
    baseline: str,
    road_seed: int,
    image_id: str,
    atom_px: int = ATOM_PX,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """ROAD/deletion/insertion summaries and their full per-step curves for one map.

    ``x_raw`` must be the raw ``[0, 1]`` image (the faithfulness API's range guard
    enforces it); ``perturbation_net`` applies the declared normalisation before the
    real network, so every perturbed batch reaches the model in model space. ROAD uses
    the fixed primary {10..50} window and returns the full {10..90} curve separately;
    the CSV's ``road_morf``/``road_lerf`` columns are that primary AOPC, never the
    requested-window fallback.
    """
    cams = np.asarray(input_map, dtype=np.float32)[None]
    road = road_scores(
        perturbation_net,
        x_raw,
        cams,
        list(DEFAULT_DELETED_PERCENTS),
        int(road_seed),
        [str(image_id)],
        return_curves=True,
        full_curve=True,
        atom_px=int(atom_px),
    )
    curves = deletion_insertion(
        perturbation_net,
        x_raw,
        cams,
        int(steps),
        str(baseline),
        atom_px=int(atom_px),
        return_curves=True,
    )
    summary = {
        "road_morf": float(np.asarray(road["road_morf_primary"]).reshape(-1)[0]),
        "road_lerf": float(np.asarray(road["road_lerf_primary"]).reshape(-1)[0]),
        "road_morf_full": float(np.asarray(road["road_morf_full"]).reshape(-1)[0]),
        "road_lerf_full": float(np.asarray(road["road_lerf_full"]).reshape(-1)[0]),
        "deletion_auc": float(np.asarray(curves["deletion_auc"]).reshape(-1)[0]),
        "insertion_auc": float(np.asarray(curves["insertion_auc"]).reshape(-1)[0]),
    }
    # One image here: drop the leading N/column axis so each per-image npz stores the
    # curve itself (points, not a (points, 1) table).
    arrays = {
        "road_deleted_percents": np.asarray(
            road["road_deleted_percents"], dtype=np.float64
        ).reshape(-1),
        "road_full_deleted_percents": np.asarray(
            road["road_full_deleted_percents"], dtype=np.float64
        ).reshape(-1),
        # Share of atoms grad-cam really imputed (quantised on coarse grids), so reports
        # never mistake the nominal percentages for the actual perturbation.
        "road_realized_deleted_percents_morf": np.asarray(
            road["road_realized_deleted_percents_morf"], dtype=np.float64
        ).reshape(-1),
        "road_realized_deleted_percents_lerf": np.asarray(
            road["road_realized_deleted_percents_lerf"], dtype=np.float64
        ).reshape(-1),
        "road_full_realized_deleted_percents_morf": np.asarray(
            road["road_full_realized_deleted_percents_morf"], dtype=np.float64
        ).reshape(-1),
        "road_full_realized_deleted_percents_lerf": np.asarray(
            road["road_full_realized_deleted_percents_lerf"], dtype=np.float64
        ).reshape(-1),
        "road_morf_curve": np.asarray(
            road["road_morf_curve"], dtype=np.float64
        ).reshape(-1),
        "road_lerf_curve": np.asarray(
            road["road_lerf_curve"], dtype=np.float64
        ).reshape(-1),
        "road_morf_full_curve": np.asarray(
            road["road_morf_full_curve"], dtype=np.float64
        ).reshape(-1),
        "road_lerf_full_curve": np.asarray(
            road["road_lerf_full_curve"], dtype=np.float64
        ).reshape(-1),
        "deletion_curve": np.asarray(
            curves["deletion_curve"], dtype=np.float64
        ).reshape(-1),
        "insertion_curve": np.asarray(
            curves["insertion_curve"], dtype=np.float64
        ).reshape(-1),
        "curve_fractions": np.asarray(
            curves["curve_fractions"], dtype=np.float64
        ).reshape(-1),
    }
    return summary, arrays


def random_baseline(
    perturbation_net: nn.Module,
    x_raw: torch.Tensor,
    steps: int,
    baseline: str,
    road_seed: int,
    image_id: str,
    atom_px: int = ATOM_PX,
) -> Dict[str, np.ndarray]:
    """Method-independent random controls on the same atoms and step count.

    One call per image (never per method): the permutations read no CAM and are
    derived from ``(ROAD seed, image_id, repetition)`` only, so every method shares
    the identical control. The deletion/insertion control keeps A5's five
    repetitions; the ROAD control uses one seeded random atom order at the same
    percent grid and the same noisy-linear imputer (five ROAD solves per share would
    multiply the pilot's most expensive operation without changing the control's
    definition).
    """
    result = random_order_curve(
        perturbation_net,
        x_raw,
        int(steps),
        str(baseline),
        repetitions=MIN_RANDOM_REPETITIONS,
        seed=int(road_seed),
        image_ids=[str(image_id)],
        atom_px=int(atom_px),
        return_curves=True,
    )
    road_random = random_order_road(
        perturbation_net,
        x_raw,
        seed=int(road_seed),
        image_ids=[str(image_id)],
        atom_px=int(atom_px),
        return_curves=True,
    )
    # One image: each per-image curve is (repetitions, steps+1), not (repetitions, 1, ...).
    return {
        "random_deletion_auc": np.asarray(result["random_deletion_auc"]).reshape(-1),
        "random_insertion_auc": np.asarray(result["random_insertion_auc"]).reshape(-1),
        "random_deletion_auc_repeats": np.asarray(
            result["random_deletion_auc_repeats"]
        )[:, 0],
        "random_insertion_auc_repeats": np.asarray(
            result["random_insertion_auc_repeats"]
        )[:, 0],
        "random_deletion_curve": np.asarray(result["random_deletion_curve"])[:, 0, :],
        "random_insertion_curve": np.asarray(result["random_insertion_curve"])[:, 0, :],
        "curve_fractions": np.asarray(result["curve_fractions"]).reshape(-1),
        "random_road_morf": np.asarray(road_random["random_road_morf"]).reshape(-1),
        "random_road_lerf": np.asarray(road_random["random_road_lerf"]).reshape(-1),
        "random_road_morf_full": np.asarray(
            road_random["random_road_morf_full"]
        ).reshape(-1),
        "random_road_lerf_full": np.asarray(
            road_random["random_road_lerf_full"]
        ).reshape(-1),
        "random_road_morf_repeats": np.asarray(
            road_random["random_road_morf_repeats"]
        )[:, 0],
        "random_road_lerf_repeats": np.asarray(
            road_random["random_road_lerf_repeats"]
        )[:, 0],
        "random_road_morf_full_repeats": np.asarray(
            road_random["random_road_morf_full_repeats"]
        )[:, 0],
        "random_road_lerf_full_repeats": np.asarray(
            road_random["random_road_lerf_full_repeats"]
        )[:, 0],
        "random_road_morf_curve": np.asarray(road_random["random_road_morf_curve"])[
            :, 0, :
        ],
        "random_road_lerf_curve": np.asarray(road_random["random_road_lerf_curve"])[
            :, 0, :
        ],
        "random_road_morf_full_curve": np.asarray(
            road_random["random_road_morf_full_curve"]
        )[:, 0, :],
        "random_road_lerf_full_curve": np.asarray(
            road_random["random_road_lerf_full_curve"]
        )[:, 0, :],
        "road_deleted_percents": np.asarray(
            road_random["road_deleted_percents"]
        ).reshape(-1),
        "road_full_deleted_percents": np.asarray(
            road_random["road_full_deleted_percents"]
        ).reshape(-1),
        "road_realized_deleted_percents_morf": np.asarray(
            road_random["road_realized_deleted_percents_morf"]
        ).reshape(-1),
        "road_realized_deleted_percents_lerf": np.asarray(
            road_random["road_realized_deleted_percents_lerf"]
        ).reshape(-1),
        "road_full_realized_deleted_percents_morf": np.asarray(
            road_random["road_full_realized_deleted_percents_morf"]
        ).reshape(-1),
        "road_full_realized_deleted_percents_lerf": np.asarray(
            road_random["road_full_realized_deleted_percents_lerf"]
        ).reshape(-1),
    }


def random_curve_arrays(random_curves: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Curve-file arrays for the random deletion/insertion and ROAD controls.

    Kept in one place so the OOF and final writers persist byte-identical key sets;
    the existing deletion/insertion keys are preserved alongside the ROAD controls.
    """
    def _scalar(value: Any) -> np.ndarray:
        """0-d float64: the historical one-value shape for the *_auc keys."""
        return np.asarray(float(np.asarray(value).reshape(-1)[0]), dtype=np.float64)

    return {
        "random|deletion_curve": np.asarray(
            random_curves["random_deletion_curve"], dtype=np.float64
        ),
        "random|insertion_curve": np.asarray(
            random_curves["random_insertion_curve"], dtype=np.float64
        ),
        "random|deletion_auc_repeats": np.asarray(
            random_curves["random_deletion_auc_repeats"], dtype=np.float64
        ),
        "random|insertion_auc_repeats": np.asarray(
            random_curves["random_insertion_auc_repeats"], dtype=np.float64
        ),
        "random|deletion_auc": _scalar(random_curves["random_deletion_auc"]),
        "random|insertion_auc": _scalar(random_curves["random_insertion_auc"]),
        "curve_fractions": np.asarray(
            random_curves["curve_fractions"], dtype=np.float64
        ),
        "random|road_morf": _scalar(random_curves["random_road_morf"]),
        "random|road_lerf": _scalar(random_curves["random_road_lerf"]),
        "random|road_morf_full": _scalar(
            random_curves["random_road_morf_full"]
        ),
        "random|road_lerf_full": _scalar(
            random_curves["random_road_lerf_full"]
        ),
        "random|road_morf_repeats": np.asarray(
            random_curves["random_road_morf_repeats"], dtype=np.float64
        ),
        "random|road_lerf_repeats": np.asarray(
            random_curves["random_road_lerf_repeats"], dtype=np.float64
        ),
        "random|road_morf_full_repeats": np.asarray(
            random_curves["random_road_morf_full_repeats"], dtype=np.float64
        ),
        "random|road_lerf_full_repeats": np.asarray(
            random_curves["random_road_lerf_full_repeats"], dtype=np.float64
        ),
        "random|road_morf_curve": np.asarray(
            random_curves["random_road_morf_curve"], dtype=np.float64
        ),
        "random|road_lerf_curve": np.asarray(
            random_curves["random_road_lerf_curve"], dtype=np.float64
        ),
        "random|road_morf_full_curve": np.asarray(
            random_curves["random_road_morf_full_curve"], dtype=np.float64
        ),
        "random|road_lerf_full_curve": np.asarray(
            random_curves["random_road_lerf_full_curve"], dtype=np.float64
        ),
        "random|road_deleted_percents": np.asarray(
            random_curves["road_deleted_percents"], dtype=np.float64
        ),
        "random|road_full_deleted_percents": np.asarray(
            random_curves["road_full_deleted_percents"], dtype=np.float64
        ),
        "random|road_realized_deleted_percents_morf": np.asarray(
            random_curves["road_realized_deleted_percents_morf"], dtype=np.float64
        ),
        "random|road_realized_deleted_percents_lerf": np.asarray(
            random_curves["road_realized_deleted_percents_lerf"], dtype=np.float64
        ),
        "random|road_full_realized_deleted_percents_morf": np.asarray(
            random_curves["road_full_realized_deleted_percents_morf"],
            dtype=np.float64,
        ),
        "random|road_full_realized_deleted_percents_lerf": np.asarray(
            random_curves["road_full_realized_deleted_percents_lerf"],
            dtype=np.float64,
        ),
    }


def _as_batch(data: Any) -> torch.Tensor:
    tensor = torch.as_tensor(np.asarray(data), dtype=torch.float32)
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 3:
        raise ValueError(f"one image must be (C, H, W), got shape {tuple(tensor.shape)}")
    return tensor.unsqueeze(0)


def net_device(net: Any) -> torch.device:
    """Device of the network's weights (CPU for a parameter-free module)."""
    for parameter in net.parameters():
        return parameter.device
    return torch.device("cpu")


def resolve_device(device: Optional[str] = None) -> str:
    """`--device` override, else cuda when available, else cpu (same rule as predict)."""
    if device:
        return str(device)
    return "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------- run layout


def _resolve_winner(winner_cv_root: Any, winner: Optional[str]) -> Tuple[Path, str]:
    """``(candidate_dir, winner_id)`` from ``runs/cv`` or ``runs/cv/<winner>``."""
    base = Path(winner_cv_root)
    if any(base.glob("*_logs/cv_record.json")):
        return base, base.name
    resolved = winner
    if resolved is None:
        plan_path = base.parent / "selection" / "fd_plan.json"
        if plan_path.is_file():
            resolved = json.loads(plan_path.read_text(encoding="utf-8")).get("winner")
    if resolved is None:
        found = sorted(
            path.parent.parent.name for path in base.glob("*/*_logs/cv_record.json")
        )
        if len(found) == 1:
            resolved = found[0]
    if not resolved:
        raise ValueError(
            f"cannot tell which candidate's folds to explain under {base}; pass the "
            "winner id explicitly"
        )
    return base / str(resolved), str(resolved)


def _load_winner(winner_cv_root: Any, winner: Optional[str], device: str):
    """Verified CV record, run metadata and the checkpoint directory holding both."""
    candidate_dir, winner_id = _resolve_winner(winner_cv_root, winner)
    matches = sorted(candidate_dir.glob("*_logs/cv_record.json"))
    if len(matches) != 1:
        raise RuntimeError(
            f"{candidate_dir}: expected exactly one cv record, found {len(matches)}"
        )
    raw = json.loads(matches[0].read_text(encoding="utf-8"))
    img_size = int(raw["img_size"])
    checkpoint_root = candidate_dir.parent
    previous = stage2_cfg.ptx.model.checkpoint_dir
    stage2_cfg.ptx.model.checkpoint_dir = str(checkpoint_root)
    try:
        record = load_cv_record(winner_id, img_size)
    finally:
        stage2_cfg.ptx.model.checkpoint_dir = previous

    meta_path = matches[0].parent / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None

    nets: Dict[int, Any] = {}
    for entry in sorted(record["folds"], key=lambda item: int(item["fold"])):
        fold = int(entry["fold"])
        model = PTXClassifier.load_from_checkpoint(
            str(entry["checkpoint_path"]), pretrained=False, map_location=device
        )
        model.eval()
        nets[fold] = model.export_inference_net()
    return {
        "winner": winner_id,
        "record": record,
        "cv_record_sha256": sha256_file(matches[0]),
        "record_path": matches[0],
        "run_meta": meta,
        "img_size": img_size,
        "nets": nets,
        "candidate_dir": candidate_dir,
    }


def _fold_map(fold_frame: Optional[pd.DataFrame] = None) -> Dict[str, int]:
    frame = load_fold_manifest() if fold_frame is None else fold_frame
    return {
        str(image_id): int(fold)
        for image_id, fold in zip(frame["image_id"], frame["fold"])
    }


def _masked_dev_dataset(recipe: Dict[str, Any]) -> Tuple[Any, List[str]]:
    """Stage 2's masked SIIM loader over the GT-positive development images.

    The pilot scores only GT-positive images and the mean-mask baseline averages only
    positive masks, so the cohort is the frozen fold manifest's ``label == 1`` rows (in
    manifest order). The stage-2 loader decodes every row's 1024x1024 mask at
    construction; loading all 9,607 development rows would hold ~9.6 GB of masks for
    ~7,500 negatives that are never used. Returns the dataset and the expected ids.
    """
    import shutil
    import tempfile

    from ptx3.data import _siim_dev_files
    from sharpness_matters.ptx.datasets.siim_acr_dataset import (
        ChestXrayDataset as MaskedChestXrayDataset,
    )

    frame = load_fold_manifest()  # frozen + hash-verified
    positives = frame.loc[frame["label"].astype(int) == 1, ["image_id", "label"]]
    expected = [str(value) for value in positives["image_id"]]
    file_paths, label_csv = _siim_dev_files()
    view_dir = Path(tempfile.mkdtemp(prefix="ptx3_oof_positives_"))
    try:
        view_csv = view_dir / "dev_positives.csv"
        positives.to_csv(view_csv, index=False)
        dataset = MaskedChestXrayDataset(
            file_paths,
            label_csv,
            img_size=int(recipe["img_size"]),
            split="train",
            transform=build_eval_transform(recipe),
            manifest_csv=str(view_csv),
        )
    finally:
        # The loader parses its manifest in __init__ (as stage 2's vindr_wide view).
        shutil.rmtree(view_dir, ignore_errors=True)
    return dataset, expected


def _scan_label_mask(dataset: Any, image_id: str) -> Tuple[int, Optional[np.ndarray]]:
    """Label and stored reference mask of one dataset row, without decoding pixels.

    The pilot must find the GT-positive images over the whole development split
    (~9,600 rows), so the scan reads the loader's ``labels`` map only: decoding a
    negative's DICOM pixels just to learn it has no mask would cost hours. A loader
    that keeps labels as bare ints cannot be used for the pilot and says so.
    """
    labels = getattr(dataset, "labels", None)
    entry = labels.get(image_id) if isinstance(labels, dict) else None
    if not isinstance(entry, dict) or "label" not in entry:
        raise RuntimeError(
            "the OOF pilot scans labels without decoding pixels, so the masked "
            "development loader must expose dataset.labels[image_id] = "
            "{'label', 'mask'}; got "
            f"{type(entry).__name__} for {image_id}"
        )
    mask = entry.get("mask")
    return int(entry["label"]), (None if mask is None else np.asarray(mask))


def _mask_for(dataset: Any, image_id: str, index: int) -> np.ndarray:
    """Reference-grid mask of one GT-positive image (re-read, never retained)."""
    labels = getattr(dataset, "labels", None)
    entry = labels.get(image_id) if isinstance(labels, dict) else None
    if isinstance(entry, dict) and entry.get("mask") is not None:
        return np.asarray(entry["mask"])
    item = dataset[index]
    if "mask" not in item:
        raise RuntimeError(f"{image_id}: the masked loader returned no reference mask")
    return np.asarray(item["mask"])


def mean_mask_stream(masks: Iterable[Any]) -> np.ndarray:
    """Pixel-wise mean of binarised masks, accumulated in place (never stacked).

    ``baselines.mean_mask`` stacks every mask as float64 (a second copy of the whole
    mask set); at the SIIM scale that is gigabytes, so the pilot accumulates one mask
    at a time instead. Semantics are identical: ``mean(mask > 0)`` per pixel.
    """
    total: Optional[np.ndarray] = None
    count = 0
    for mask in masks:
        array = np.asarray(mask)
        if array.ndim != 2:
            raise ValueError(f"masks must be 2-D, got shape {array.shape}")
        binary = array > 0
        if total is None:
            total = np.zeros(array.shape, dtype=np.float64)
        elif total.shape != binary.shape:
            raise ValueError(
                "all masks must share one reference grid, got "
                f"{total.shape} and {binary.shape}"
            )
        total += binary
        count += 1
    if count == 0 or total is None:
        raise ValueError("mean_mask_stream needs at least one mask")
    return (total / float(count)).astype(np.float32)


def _image_file(directory: Path, image_id: str, suffix: str = ".npz") -> Path:
    """Per-image artefact; an id that cannot name a file is refused, not sanitised."""
    if not image_id or Path(image_id).name != image_id:
        raise RuntimeError(f"image id {image_id!r} cannot name a {suffix} file")
    return directory / "{}{}".format(image_id, suffix)


def _atomic_tmp(path: Path) -> Path:
    """A sibling temporary path that keeps the real suffix (``np.savez`` appends it)."""
    return path.with_name(
        ".{}.tmp-{}-{}{}".format(
            path.stem, os.getpid(), uuid.uuid4().hex, path.suffix
        )
    )


def atomic_savez(path: Path, arrays: Dict[str, Any]) -> str:
    """Write one ``.npz`` atomically (tmp + ``os.replace``) and lock its digest.

    B4 requires an atomic write and a ``<file>.sha256`` sidecar for every stored map;
    the temporary file lives beside the target so ``os.replace`` stays on one
    filesystem. Returns the digest.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp(path)
    try:
        np.savez_compressed(str(tmp), **arrays)
        return publish_staged(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_write_frame(frame: pd.DataFrame, path: Path) -> str:
    """Write a CSV atomically and lock its digest (used by the B4 index files)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp(path)
    try:
        frame.to_csv(tmp, index=False)
        return publish_staged(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def utc_now() -> str:
    """ISO-8601 UTC timestamp for the B4 index rows."""
    return datetime.now(timezone.utc).isoformat()


def raw_map_key(method: str, layer: Optional[str], fusion_input: bool) -> str:
    """B4 npz key of one signed raw CAM.

    ``raw|G0``/``raw|H`` for the head methods, ``raw|L`` for the selected single-layer
    L, and ``raw|L:<layer>`` for each fusion input (the derived element-max fusion map
    is never stored). The OOF pilot scores several L candidates at once, so an
    unselected candidate keeps its own label as ``raw|<label>``.
    """
    if method == G0_METHOD:
        return "raw|G0"
    if method == H_METHOD:
        return "raw|H"
    if fusion_input:
        return "raw|L:{}".format(layer)
    if str(method).lower() == "l":
        return "raw|L"
    return "raw|{}".format(method)


def raw_map_meta(
    method: str,
    layer: Optional[str],
    grid: Sequence[int],
    geometry: str,
    img_size: int,
    checkpoint_sha256: str,
    fold: Optional[int],
    code_commit: str,
    fusion_layers: Optional[Sequence[str]],
) -> Dict[str, Any]:
    """One B4 ``meta`` entry: the exact fields the protocol lists per raw map."""
    return {
        "method": str(method),
        "target_layer": None if layer is None else str(layer),
        "grid": [int(grid[0]), int(grid[1])],
        "geometry": str(geometry),
        "img_size": int(img_size),
        "checkpoint_sha256": str(checkpoint_sha256),
        "fold": None if fold is None else int(fold),
        "cam_def_version": CAM_DEF_VERSION,
        "code_commit": str(code_commit),
        "fusion_layers": None
        if fusion_layers is None
        else [str(value) for value in fusion_layers],
    }


def curve_meta(
    *,
    image_id: str,
    cohort: str,
    stage: str,
    fold: Optional[int],
    bootstrap_seed: int,
    model_seed: Optional[int],
    road_seed: int,
    road_percentiles: Sequence[float],
    steps: int,
    baseline: str,
    geometry: str,
    img_size: int,
    checkpoint_sha256: str,
    settings: Dict[str, Any],
) -> Dict[str, Any]:
    """Association record of one per-image curve file (cohort/image/fold/settings)."""
    return {
        "image_id": str(image_id),
        "cohort": str(cohort),
        "stage": str(stage),
        "fold": None if fold is None else int(fold),
        "seed": int(bootstrap_seed),
        "model_seed": None if model_seed is None else int(model_seed),
        "road_seed": int(road_seed),
        "road_percentiles": [float(value) for value in road_percentiles],
        "deletion_steps": int(steps),
        "deletion_baseline": str(baseline),
        "atom_px": int(ATOM_PX),
        "geometry": str(geometry),
        "img_size": int(img_size),
        "checkpoint_sha256": str(checkpoint_sha256),
        "settings": dict(settings),
    }


def map_index_row(
    *,
    image_id: str,
    cohort: str,
    stage: str,
    fold: Optional[int],
    method: str,
    layer: Optional[str],
    array: np.ndarray,
    prob: float,
    checkpoint_sha256: str,
    geometry: str,
    img_size: int,
    file: Path,
    file_sha256: str,
    created_utc: str,
) -> Dict[str, Any]:
    """One B4 index row; stats are measured on the stored signed raw map."""
    values = np.asarray(array)
    return {
        "image_id": str(image_id),
        "cohort": str(cohort),
        "stage": str(stage),
        "fold": None if fold is None else int(fold),
        "method": str(method),
        "target_layer": None if layer is None else str(layer),
        "grid_h": int(values.shape[0]),
        "grid_w": int(values.shape[1]),
        "dtype": str(values.dtype),
        "min": float(values.min()),
        "max": float(values.max()),
        "nan_count": int(np.count_nonzero(~np.isfinite(values))),
        "prob": float(prob),
        "checkpoint_sha256": str(checkpoint_sha256),
        "geometry": str(geometry),
        "img_size": int(img_size),
        "file": str(file),
        "file_sha256": str(file_sha256),
        "created_utc": str(created_utc),
    }


class _SavedMaps(Sequence):
    """Random access to one saved raw map per image, holding only ``cache_size`` in RAM.

    The random-pair SSIM reference needs two random maps per pair; keeping every raw
    map of ~2,100 images in memory would cost ~8 GB, so pairs are read from the
    per-image npz files instead. ``relu`` applies the scoring map's pre-normalisation
    ReLU to the signed raw map, so the SSIM reference is computed on the same map the
    pipeline scores (``vis = minmax(relu(raw))``); raw itself is what B4 stores.
    """

    def __init__(
        self, paths: Sequence[Path], key: str, cache_size: int = 8, relu: bool = False
    ):
        self._paths = list(paths)
        self._key = str(key)
        self._cache_size = int(cache_size)
        self._relu = bool(relu)
        self._cache = OrderedDict()

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> np.ndarray:
        position = int(index)
        if position < 0:
            position += len(self._paths)
        if not 0 <= position < len(self._paths):
            raise IndexError(index)
        cached = self._cache.get(position)
        if cached is not None:
            self._cache.move_to_end(position)
            return cached
        with np.load(self._paths[position]) as stored:
            array = np.asarray(stored[self._key], dtype=np.float32)
        if self._relu:
            array = np.maximum(array, 0.0)
        self._cache[position] = array
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return array


# ------------------------------------------------------------------------- outputs


def _write_frame(rows: List[Dict[str, Any]], path: Path, columns: Sequence[str]) -> None:
    frame = pd.DataFrame(rows, columns=list(columns))
    frame.to_csv(path, index=False)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# --------------------------------------------------------------- XAI cost record


def selected_id_digest(image_ids: Iterable[str]) -> str:
    """SHA-256 of ids in measurement order (one id per line, trailing newline)."""
    material = "\n".join(str(image_id) for image_id in image_ids) + "\n"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def frozen_manifest_sha256(name: str) -> Optional[str]:
    """Real SHA-256 of ``name`` under the frozen manifest dir, or ``None`` if absent.

    The cost subset's order is derived from this digest; a missing file must be
    recorded as missing, never replaced with a hash of the selected ids.
    """
    path = Path(manifest_dir()) / str(name)
    return sha256_file(path) if path.is_file() else None


def select_xai_cost_subset(
    image_ids: Iterable[str],
    size: int = XAI_COST_SUBSET_SIZE,
    seed: int = XAI_COST_SUBSET_SEED,
    *,
    manifest_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministic XAI-cost subset of a cohort's sorted image ids (P §11.3).

    The protocol derives the shared measurement order from the cohort's **frozen
    manifest hash**; the seed only breaks ties between equally valid draws. This
    function therefore never invents a manifest hash: ``manifest_sha256`` must be the
    real SHA-256 of the frozen manifest being measured, or ``None`` when the caller has
    no such file (the record then says so instead of recording a fabricated digest).

    The selected order is derived from ``(manifest_sha256, seed)`` when a manifest hash
    is supplied and from ``seed`` alone otherwise. A separate ``id_digest`` covers the
    selected ids **in measurement order**, so an auditor can verify the order used by
    every method without re-deriving it from the manifest.
    """
    ordered = sorted({str(value) for value in image_ids})
    if not ordered:
        raise ValueError("the XAI cost subset needs at least one image id")
    requested = int(size)
    if requested < 1:
        raise ValueError(f"XAI cost subset size must be >= 1, got {size!r}")
    if manifest_sha256 is None:
        manifest = None
        basis = "seed-only|{}".format(int(seed))
        selection_basis = "seed_only"
    else:
        manifest = str(manifest_sha256).strip().lower()
        try:
            int(manifest, 16)
        except ValueError as error:
            raise ValueError(
                f"manifest_sha256 must be a 64-character hex SHA-256, got "
                f"{manifest_sha256!r}"
            ) from error
        if len(manifest) != 64:
            raise ValueError(
                f"manifest_sha256 must be a 64-character hex SHA-256, got "
                f"{manifest_sha256!r}"
            )
        basis = "{}|{}".format(manifest, int(seed))
        selection_basis = "frozen_manifest_sha256"

    def _rank_key(image_id: str) -> bytes:
        return hashlib.sha256(
            "{}|{}".format(basis, image_id).encode("utf-8")
        ).digest()

    permuted = sorted(ordered, key=_rank_key)
    chosen = permuted if len(permuted) <= requested else permuted[:requested]
    return {
        "seed": int(seed),
        "requested_n": requested,
        "n": len(chosen),
        "cohort_n": len(ordered),
        "uses_all_images": len(ordered) <= requested,
        "image_ids": chosen,
        "selection_basis": selection_basis,
        "manifest_sha256": manifest,
        "id_digest": selected_id_digest(chosen),
    }


def _cost_rng_devices(device: Any) -> List[int]:
    """CUDA device index whose RNG ``fork_rng`` must restore (empty for CPU)."""
    resolved = torch.device(device) if not isinstance(device, torch.device) else device
    if resolved.type != "cuda":
        return []
    index = resolved.index
    if index is None:
        index = torch.cuda.current_device()
    return [int(index)]


def run_xai_cost(measure: Callable[[], Dict[str, Any]], device: Any) -> Dict[str, Any]:
    """Run one XAI cost measurement under ``torch.random.fork_rng``.

    The measurement must never disturb the scientific pass' RNG state and must never
    fail the run: any exception becomes ``{"status": "failed", "error": ...}`` and the
    caller records it and continues (P §11.3 / M §15.12).
    """
    try:
        with torch.random.fork_rng(devices=_cost_rng_devices(device)):
            return measure()
    except Exception as exc:  # measurement must not fail the scientific run
        return {
            "status": "failed",
            "error": "{}: {}".format(type(exc).__name__, exc),
            "protocol": {"spec": XAI_COST_SPEC},
            "hardware": hardware_record(device),
        }


def publish_xai_cost(path: Path, payload: Dict[str, Any]) -> str:
    """Atomically publish the XAI cost record and lock its digest (B4 convention)."""
    path = Path(path)
    staged = path.with_name(path.name + ".tmp-{}".format(uuid.uuid4().hex))
    staged.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    try:
        return publish_staged(staged, path)
    finally:
        if staged.exists():
            staged.unlink()


def _cost_protocol_record(
    warmup_iterations: int,
    warmup_seconds: float,
    block_iterations: int,
    min_blocks: int,
    max_block_seconds: float,
    max_iqr_ratio: float,
) -> Dict[str, Any]:
    return {
        "spec": XAI_COST_SPEC,
        "batch_size": 1,
        "subset_rule": (
            "unique cohort image ids ranked by SHA-256(real frozen manifest SHA-256, "
            "fixed seed, image id) (seed-only material when no manifest hash exists); "
            "the first requested ids in that order, or every id when the cohort is "
            "smaller; the same order for every method. The selected order's own "
            "SHA-256 is recorded separately as `id_digest`, and the manifest hash is "
            "never synthesised from the ids"
        ),
        "warmup_iterations": int(warmup_iterations),
        "warmup_seconds": float(warmup_seconds),
        "block_iterations": int(block_iterations),
        "min_blocks": int(min_blocks),
        "max_block_seconds": float(max_block_seconds),
        "max_iqr_ratio": float(max_iqr_ratio),
        "time_definition": XAI_COST_TIME_NOTE,
        "memory_definition": XAI_COST_MEMORY_NOTE,
        "statistic": (
            "median of the block medians; the IQR across block medians is a "
            "descriptive spread, not a confidence interval"
        ),
    }


def _peak_record(device: torch.device) -> Dict[str, Any]:
    return {
        "device": str(device),
        "max_memory_allocated_bytes": None,
        "max_memory_reserved_bytes": None,
        "window": XAI_COST_MEMORY_NOTE,
    }


def _peak_delta(
    peak: Optional[Dict[str, Any]], plain: Optional[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    if not peak or not plain:
        return None
    result: Dict[str, Any] = {
        "label": (
            "duz cikarima gore tepe farki: difference of two separately measured total "
            "window peaks (not simultaneous, not incremental; not guaranteed "
            "non-negative)"
        )
    }
    for key in ("max_memory_allocated_bytes", "max_memory_reserved_bytes"):
        left = peak.get(key)
        right = plain.get(key)
        result[key] = None if left is None or right is None else int(left) - int(right)
    return result


def measure_xai_cost(
    methods: Dict[str, Callable[[str, torch.Tensor], Any]],
    samples: Iterable[Tuple[str, torch.Tensor]],
    device: Any,
    *,
    subset: Optional[Dict[str, Any]] = None,
    plain_inference: Optional[Callable[[str, torch.Tensor], Any]] = None,
    resident_models: int = 1,
    warmup_iterations: Optional[int] = None,
    warmup_seconds: Optional[float] = None,
    block_iterations: Optional[int] = None,
    min_blocks: Optional[int] = None,
    max_block_seconds: Optional[float] = None,
    max_iqr_ratio: Optional[float] = None,
    timer: Any = None,
) -> Dict[str, Any]:
    """Measure per-method XAI wall time and window peak memory (P §11.3, M §15.12).

    Each method is a callable ``(image_id, batch_1_tensor) -> Any`` that performs the
    full per-image explanation (forward + backward + map). Methods are timed with the
    same warm-up/block/median-IQR rule as ``ptx3.cost.measure_latency`` and cycled over
    the fixed, deterministic subset; batch is 1. Peak memory is
    ``reset_peak_memory_stats`` then ``max_memory_allocated``/``max_memory_reserved``
    over a subset pass: that is the total window peak (model and inputs included), not
    incremental. ``peak_delta_vs_plain_inference`` is the separately labelled
    difference of the XAI window peak and the plain-inference window peak
    (``plain_inference``), which M §15.12 defines as "duz cikarima gore tepe farki".
    CPU-only hosts record ``None`` for every CUDA field. The plain reference receives
    each sample detached on the measured device as ``float32``; the subset's warm-up
    phase is followed by a restart of the same fixed order, so the measured sequence
    is identical for every method and never rotated by warm-up.

    A method that raises is recorded as ``{"status": "failed", "error": ...}`` and the
    others still run. The top-level ``status`` is ``"ok"`` when every measured method
    and the plain reference succeed, ``"partial"`` when at least one method succeeds
    but the plain reference failed, and ``"failed"`` when every method failed.
    """
    clock = timer or time.perf_counter
    resolved = (
        torch.device(device) if not isinstance(device, torch.device) else device
    )
    sample_map: Dict[str, torch.Tensor] = {}
    for image_id, tensor in samples:
        sample_map.setdefault(str(image_id), tensor)
    chosen = (
        dict(subset)
        if subset is not None
        else select_xai_cost_subset(sample_map, XAI_COST_SUBSET_SIZE, XAI_COST_SUBSET_SEED)
    )
    subset_ids = [str(value) for value in chosen["image_ids"]]
    if not subset_ids:
        raise ValueError("the XAI cost subset is empty")
    missing = [image_id for image_id in subset_ids if image_id not in sample_map]
    if missing:
        raise ValueError(
            f"the XAI cost subset names {len(missing)} image id(s) with no tensor "
            f"(e.g. {missing[:5]}); every measured image must be loadable"
        )
    tensors = [sample_map[image_id] for image_id in subset_ids]
    count = len(subset_ids)

    warmup_iterations = (
        XAI_COST_WARMUP_ITERATIONS if warmup_iterations is None else warmup_iterations
    )
    warmup_seconds = (
        XAI_COST_WARMUP_SECONDS if warmup_seconds is None else warmup_seconds
    )
    block_iterations = (
        XAI_COST_BLOCK_ITERATIONS if block_iterations is None else block_iterations
    )
    min_blocks = XAI_COST_MIN_BLOCKS if min_blocks is None else min_blocks
    max_block_seconds = (
        XAI_COST_MAX_BLOCK_SECONDS if max_block_seconds is None else max_block_seconds
    )
    max_iqr_ratio = (
        XAI_COST_MAX_IQR_RATIO if max_iqr_ratio is None else max_iqr_ratio
    )
    protocol = _cost_protocol_record(
        warmup_iterations,
        warmup_seconds,
        block_iterations,
        min_blocks,
        max_block_seconds,
        max_iqr_ratio,
    )

    def _cycling(
        run: Callable[[str, torch.Tensor], Any]
    ) -> Tuple[Callable[[], None], Callable[[], None]]:
        state = {"index": 0}

        def once() -> None:
            position = state["index"] % count
            state["index"] += 1
            run(subset_ids[position], tensors[position])

        def reset() -> None:
            state["index"] = 0

        return once, reset

    def _time(run: Callable[[str, torch.Tensor], Any]) -> Dict[str, Any]:
        run_once, reset = _cycling(run)
        warmup = cost_module._warm_up(
            run_once, resolved, clock, warmup_iterations, warmup_seconds
        )
        # The warm-up must not shift the measured order: restart the fixed subset at
        # its first image so every method is timed on the same sequence.
        reset()
        measured = cost_module._measure_blocks(
            run_once,
            resolved,
            clock,
            block_iterations,
            min_blocks,
            max_block_seconds,
            max_iqr_ratio,
        )
        medians = measured["block_medians"]
        times = measured["iteration_times"]
        return {
            "batch_size": 1,
            "n_images": count,
            "warmup_iterations": int(warmup["iterations"]),
            "warmup_seconds": float(warmup["seconds"]),
            "blocks": int(measured["blocks"]),
            "iterations": int(measured["iterations"]),
            "median_s": float(cost_module._median(medians)),
            "iqr_s": float(
                cost_module._quantile(medians, 0.75)
                - cost_module._quantile(medians, 0.25)
            ),
            "p50_s": float(cost_module._quantile(times, 0.50)),
            "p90_s": float(cost_module._quantile(times, 0.90)),
            "block_stability_ratio": measured["stability_ratio"],
            "measured_seconds": float(measured["total_seconds"]),
        }

    def _window_peak(
        run: Callable[[str, torch.Tensor], Any], *, no_grad: bool
    ) -> Dict[str, Any]:
        record = _peak_record(resolved)
        if resolved.type != "cuda":
            return record
        context = torch.no_grad() if no_grad else contextlib.nullcontext()
        with context:
            cost_module._sync(resolved)
            torch.cuda.reset_peak_memory_stats(resolved)
            for image_id, tensor in zip(subset_ids, tensors):
                run(image_id, tensor)
            cost_module._sync(resolved)
        record["max_memory_allocated_bytes"] = int(
            torch.cuda.max_memory_allocated(resolved)
        )
        record["max_memory_reserved_bytes"] = int(
            torch.cuda.max_memory_reserved(resolved)
        )
        return record

    def _plain_batch(tensor: torch.Tensor) -> torch.Tensor:
        """Batch on the model device at float32 precision for the plain reference.

        The cost subset holds tensors as loaded (CPU float32 in normal use); the plain
        forward must receive the same device/dtype the network was built for, exactly
        like the explanation methods' own ``_as_batch`` step. The transfer happens
        inside the measured window so it is not hidden from the timing.
        """
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"cost samples must be tensors, got {type(tensor).__name__}")
        return tensor.detach().to(device=resolved, dtype=torch.float32)

    plain_peak = None
    if plain_inference is not None:
        try:
            plain_peak = _window_peak(
                lambda image_id, tensor: plain_inference(
                    image_id, _plain_batch(tensor)
                ),
                no_grad=True,
            )
        except Exception as exc:  # the reference peak must not hide method results
            plain_peak = _peak_record(resolved)
            plain_peak["error"] = "{}: {}".format(type(exc).__name__, exc)

    entries: Dict[str, Dict[str, Any]] = {}
    for name, run in methods.items():
        try:
            timing = _time(run)
            peak = _window_peak(run, no_grad=False)
            entries[str(name)] = {
                "status": "ok",
                "method": str(name),
                "batch_size": 1,
                "n_images": count,
                "time_per_image_s": timing,
                "peak_memory": peak,
                "peak_delta_vs_plain_inference": _peak_delta(peak, plain_peak),
            }
        except Exception as exc:
            entries[str(name)] = {
                "status": "failed",
                "method": str(name),
                "error": "{}: {}".format(type(exc).__name__, exc),
            }

    succeeded = [name for name, entry in entries.items() if entry["status"] == "ok"]
    failed = [name for name, entry in entries.items() if entry["status"] != "ok"]
    plain_failed = plain_inference is not None and bool(
        plain_peak and "error" in plain_peak
    )
    if plain_inference is None:
        plain_status = None
    elif resolved.type != "cuda":
        plain_status = "not_measured"
    elif plain_failed:
        plain_status = "failed"
    else:
        plain_status = "ok"
    if not succeeded:
        status = "failed"
    elif plain_failed:
        status = "partial"
    else:
        status = "ok"
    record: Dict[str, Any] = {
        "status": status,
        "protocol": protocol,
        "subset": chosen,
        "batch_size": 1,
        "device": str(resolved),
        "resident_models": int(resident_models),
        "hardware": hardware_record(resolved, None),
        "plain_inference": {
            "status": plain_status,
            "timing": None,
            "peak_memory": plain_peak,
            "note": (
                "plain forward-only window used for the labelled peak difference; "
                "inference latency/throughput live in the ptx3.cost record"
            ),
        },
        "methods": entries,
        "created_utc": utc_now(),
    }
    if failed:
        record["failed_methods"] = failed
    if not succeeded:
        record["error"] = "every XAI method measurement failed"
    elif plain_failed:
        record["error"] = (
            "plain reference forward failed; method measurements are partial and the "
            "labelled peak difference is not interpretable"
        )
    return record


# ------------------------------------------------------------------------ the pilot


def run_oof_xai(
    winner_cv_root: Any,
    xai_cfg: Any,
    out_dir: Optional[Any] = None,
    winner: Optional[str] = None,
    recipe: Optional[Dict[str, Any]] = None,
    dataset: Optional[Any] = None,
    folds: Optional[Dict[str, int]] = None,
    img_size: Optional[int] = None,
    faithfulness: bool = True,
    device: Optional[str] = None,
    n_pairs: Optional[int] = None,
    geometry: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the OOF XAI pilot of the winning candidate and write its artefacts.

    Args:
        winner_cv_root: ``runs/cv`` (winner then named by ``winner`` or the FD plan)
            or the winner's own ``runs/cv/<id>`` directory.
        xai_cfg: ``configs/xai.yaml`` path, ``XaiConfig`` or its settings dict.
        out_dir: output root; defaults to ``outputs/xai_oof/<winner>``.
        winner: candidate id; optional when it can be resolved from the FD plan.
        recipe: the winner's recipe; read from ``run_meta.json`` when omitted.
        dataset: masked development dataset override (tests); its ``labels`` entries
            must expose the 1024^2 mask like stage 2's masked loader.
        folds: ``image_id -> fold`` override; defaults to the frozen fold manifest.
        img_size: input size override; defaults to the CV record's.
        faithfulness: compute ROAD/deletion/insertion (off is only for smoke runs).
        device: torch device for checkpoint loading and inference; defaults to cuda
            when available, else cpu.
        n_pairs: random-pair SSIM pair count; defaults to the bootstrap ``n``.
        geometry: geometry rule for this run only (one of ``geometry.RULES``); when
            omitted the config's ``geometry.head_conv`` is used. An override never
            rewrites the config file; the rule actually used is written to
            ``summary.json["geometry"]``.

    Returns:
        A summary dict naming every written artefact.
    """
    values = xai_values(xai_cfg)
    if geometry is not None and geometry not in GEOMETRY_RULES:
        raise ValueError(
            f"unknown geometry rule {geometry!r}; expected one of {GEOMETRY_RULES}"
        )
    rule = (
        str(geometry)
        if geometry is not None
        else str(values["geometry"]["head_conv"])
    )
    loaded = _load_winner(winner_cv_root, winner, resolve_device(device))
    resolved_img_size = int(img_size if img_size is not None else loaded["img_size"])

    resolved_recipe = recipe
    if resolved_recipe is None:
        meta = loaded["run_meta"]
        if not isinstance(meta, dict) or "recipe" not in meta:
            raise RuntimeError(
                f"{loaded['candidate_dir']}: no run_meta.json with the winner's recipe; "
                "pass `recipe` explicitly"
            )
        resolved_recipe = meta["recipe"]
    if int(resolved_recipe["img_size"]) != resolved_img_size:
        raise RuntimeError(
            f"recipe img_size {resolved_recipe['img_size']} and CV record img_size "
            f"{resolved_img_size} disagree"
        )

    if dataset is None:
        dataset, expected_ids = _masked_dev_dataset(resolved_recipe)
    else:
        expected_ids = None
    dataset_ids = [str(value) for value in dataset.image_ids]
    fold_lookup = (
        {str(key): int(value) for key, value in folds.items()}
        if folds is not None
        else _fold_map()
    )
    if expected_ids is None:
        expected_ids = list(fold_lookup)
    missing = sorted(set(dataset_ids) - set(fold_lookup))
    unlisted = sorted(set(expected_ids) - set(dataset_ids))
    if missing or unlisted:
        raise RuntimeError(
            "the masked development loader and the development fold manifest must hold "
            f"the same images: {len(missing)} dataset id(s) have no fold (e.g. "
            f"{missing[:5]}) and {len(unlisted)} manifest id(s) are absent from the "
            f"loader (e.g. {unlisted[:5]}); the OOF pilot can only score an image with "
            "its own fold's model"
        )

    output_root = (
        Path(out_dir)
        if out_dir is not None
        else pipeline_root() / "outputs" / "xai_oof" / loaded["winner"]
    )
    output_root.mkdir(parents=True, exist_ok=True)
    localization_path = output_root / LOCALIZATION_CSV
    if localization_path.exists():
        raise RuntimeError(
            f"{localization_path} already exists; the OOF pilot is not silently repeated"
        )

    thresholds = fixed_thresholds(values["thresholds"])
    identity_rtol = float(values["identity_rtol"])
    seed = int(values["bootstrap"]["seed"])
    road_seed = int(values["road"]["seed"])
    percentiles = require_full_road_curve(values["road_percentiles"])
    steps = int(values["deletion"]["steps"])
    baseline = str(values["deletion"]["baseline"])
    ssim_grid = int(values["sanity"]["ssim_grid"])
    normalization_mean, normalization_std = normalization_pair(resolved_recipe)
    code_commit, _code_dirty = git_commit(pipeline_root())
    l_entries = [
        parse_l_candidate(entry)
        for entry in values["l_candidates"][resolved_recipe["backbone"]]
    ]
    fusion_layers = next(
        (
            [str(layer) for layer in layers]
            for label, layers, is_fusion in l_entries
            if label == "fusion"
        ),
        None,
    )
    tau = float(loaded["record"]["tau"])
    fold_sha = {
        int(entry["fold"]): str(entry["sha256"]) for entry in loaded["record"]["folds"]
    }
    cohort = "siim_dev_oof"
    stage = "xai_oof"

    # One pass over the labels only (no pixel decoding for negatives). Each positive's
    # mask is folded into a per-fold float64 sum, so the fold-mean baselines never need
    # the whole mask set in memory: mean(f != f0) = (total - sum_f0) / (n - n_f0).
    positives: List[Tuple[int, str]] = []
    fold_sum: Dict[int, np.ndarray] = {}
    fold_count: Dict[int, int] = {}
    total_sum: Optional[np.ndarray] = None
    total_count = 0
    grid_shape: Optional[Tuple[int, int]] = None
    area_fractions: List[float] = []
    for index, image_id in enumerate(dataset_ids):
        label, mask = _scan_label_mask(dataset, image_id)
        if label != 1:
            continue
        if mask is None:
            raise RuntimeError(
                f"{image_id}: the masked development loader kept no reference mask; "
                "every GT-positive image must carry its annotation grid"
            )
        binary = mask > 0
        area_fractions.append(float(binary.mean()))
        if grid_shape is None:
            grid_shape = (int(binary.shape[0]), int(binary.shape[1]))
            total_sum = np.zeros(grid_shape, dtype=np.float64)
        elif (int(binary.shape[0]), int(binary.shape[1])) != grid_shape:
            raise RuntimeError(
                f"{image_id}: reference mask shape {binary.shape} differs from the "
                f"pilot's annotation grid {grid_shape}; one pilot needs one GT grid"
            )
        fold = int(fold_lookup[image_id])
        fold_sum.setdefault(fold, np.zeros(grid_shape, dtype=np.float64))
        fold_sum[fold] += binary
        fold_count[fold] = fold_count.get(fold, 0) + 1
        total_sum += binary
        total_count += 1
        positives.append((index, image_id))
    if not positives:
        raise RuntimeError("the development split has no GT-positive image to explain")
    # The row-level area_tertile must use exactly the bounds written to
    # area_tertiles.json, so they are fixed before any image is scored (M §15.9,
    # protokol §11.3). The pre-pass already holds each positive's mask once.
    bounds = (
        np.percentile(np.asarray(area_fractions), [100.0 / 3.0, 200.0 / 3.0])
        .astype(float)
        .tolist()
    )

    # B gate (protokol §9.7): fold f's reference map averages the positives of the
    # OTHER folds only, so a scored image never sees its own mask. Computed once here
    # and written per fold: the baseline is not a CAM and is not derivable from the
    # stored raw maps, so it gets its own locked file instead of a GT-grid map slot.
    baseline_by_fold: Dict[int, np.ndarray] = {}
    skipped_baseline_folds: List[int] = []
    for fold in sorted(fold_sum):
        others = total_count - fold_count.get(fold, 0)
        if others <= 0:
            skipped_baseline_folds.append(fold)
            continue
        remainder = total_sum - fold_sum[fold]
        baseline_by_fold[fold] = (remainder / float(others)).astype(np.float32)

    localization_rows: List[Dict[str, Any]] = []
    faithfulness_rows: List[Dict[str, Any]] = []
    divergence_rows: List[Dict[str, Any]] = []
    sensitivity_records: List[Dict[str, Any]] = []
    identity_rows: List[Dict[str, Any]] = []
    map_index_rows: List[Dict[str, Any]] = []
    curve_index_rows: List[Dict[str, Any]] = []
    map_files: Dict[str, Path] = {}
    maps_dir = output_root / MAPS_DIR
    maps_dir.mkdir(parents=True, exist_ok=True)
    curves_dir = output_root / CURVES_DIR
    baselines_dir = output_root / BASELINES_DIR
    curve_files = 0

    baselines_dir.mkdir(parents=True, exist_ok=True)
    baseline_grid_by_fold: Dict[int, np.ndarray] = {}
    for fold, array in sorted(baseline_by_fold.items()):
        grid = resize_to_gt_grid(array, grid_shape)
        baseline_grid_by_fold[fold] = grid.astype(np.float32)
        atomic_savez(
            baselines_dir / "fold_{}.npz".format(fold),
            {
                "mean_mask": grid.astype(np.float32),
                "fold": np.asarray(fold, dtype=np.int64),
                "n_masks": np.asarray(
                    total_count - fold_count.get(fold, 0), dtype=np.int64
                ),
                "meta": np.asarray(
                    json.dumps(
                        {
                            "cohort": cohort,
                            "stage": stage,
                            "fold": int(fold),
                            "geometry": rule,
                            "img_size": resolved_img_size,
                            "created_utc": utc_now(),
                        },
                        sort_keys=True,
                    )
                ),
            },
        )

    for index, image_id in positives:
        fold = int(fold_lookup[image_id])
        if fold not in loaded["nets"]:
            raise RuntimeError(f"{image_id}: fold {fold} has no checkpoint in the record")
        net = loaded["nets"][fold]
        item = dataset[index]
        # item["data"] is model-space (the declared eval transform already applied the
        # recipe's normalisation when it is not `none`). The CAM/probability path uses
        # it as-is; faithfulness perturbs the inverted raw [0, 1] image and re-applies
        # the same normalisation inside the model forward only.
        x = _as_batch(item["data"]).to(net_device(net))
        probability = float(torch.sigmoid(net(x)).reshape(-1)[0].detach().cpu())
        ground_truth = _mask_for(dataset, image_id, index)
        if ground_truth.ndim != 2:
            raise RuntimeError(
                f"{image_id}: GT mask must be 2-D on its annotation grid, got "
                f"{ground_truth.shape}"
            )
        gt_shape = tuple(ground_truth.shape)
        if fold in baseline_grid_by_fold and baseline_grid_by_fold[fold].shape != gt_shape:
            raise RuntimeError(
                f"{image_id}: the fold baseline and this image's GT grid disagree"
            )

        g0_result = g0(net, x)
        h_result = hirescam(net, x)
        maps: Dict[str, Dict[str, Any]] = {
            G0_METHOD: {
                "vis": g0_result.vis[0],
                "raw": g0_result.raw[0],
                "layer": "head_conv",
                "fusion_inputs": None,
            },
            H_METHOD: {
                "vis": h_result.vis[0],
                "raw": h_result.raw[0],
                "layer": "head_conv",
                "fusion_inputs": None,
            },
        }
        for label, layers, is_fusion in l_entries:
            results = layercam(net, x, layers)
            if is_fusion:
                input_maps = [
                    map_on_input_grid(result.vis[0], net, layer, resolved_img_size, rule)
                    for result, layer in zip(results, layers)
                ]
                maps[label] = {
                    "vis": layercam_fusion(input_maps),
                    "raw": None,
                    "layer": None,
                    "fusion_inputs": [
                        {"layer": layer, "raw": result.raw[0]}
                        for layer, result in zip(layers, results)
                    ],
                }
            else:
                maps[label] = {
                    "vis": results[0].vis[0],
                    "raw": results[0].raw[0],
                    "layer": layers[0],
                    "fusion_inputs": None,
                }

        raw_arrays: Dict[str, np.ndarray] = {}
        raw_meta: Dict[str, Dict[str, Any]] = {}
        for method, entry in maps.items():
            if entry["fusion_inputs"] is None:
                key = raw_map_key(method, entry["layer"], False)
                raw = np.asarray(entry["raw"], dtype=np.float32)
                raw_arrays[key] = raw
                raw_meta[key] = raw_map_meta(
                    {
                        G0_METHOD: "G0",
                        H_METHOD: "H",
                        "l": "L",
                    }.get(method, method),
                    entry["layer"],
                    raw.shape,
                    rule,
                    resolved_img_size,
                    fold_sha[fold],
                    fold,
                    code_commit,
                    None,
                )
            else:
                for fusion_input in entry["fusion_inputs"]:
                    key = raw_map_key(method, fusion_input["layer"], True)
                    raw = np.asarray(fusion_input["raw"], dtype=np.float32)
                    raw_arrays[key] = raw
                    raw_meta[key] = raw_map_meta(
                        "fusion",
                        fusion_input["layer"],
                        raw.shape,
                        rule,
                        resolved_img_size,
                        fold_sha[fold],
                        fold,
                        code_commit,
                        fusion_layers,
                    )

        if faithfulness:
            x_raw = to_raw_input(x, normalization_mean, normalization_std)
            perturbation_net = _NormalizedInputNet(
                net, normalization_mean, normalization_std
            )
            random_curves = random_baseline(
                perturbation_net, x_raw, steps, baseline, road_seed, image_id
            )
            random_deletion_auc = float(
                np.asarray(random_curves["random_deletion_auc"]).reshape(-1)[0]
            )
            random_insertion_auc = float(
                np.asarray(random_curves["random_insertion_auc"]).reshape(-1)[0]
            )
            random_road_morf = float(
                np.asarray(random_curves["random_road_morf"]).reshape(-1)[0]
            )
            random_road_lerf = float(
                np.asarray(random_curves["random_road_lerf"]).reshape(-1)[0]
            )
            random_road_morf_full = float(
                np.asarray(random_curves["random_road_morf_full"]).reshape(-1)[0]
            )
            random_road_lerf_full = float(
                np.asarray(random_curves["random_road_lerf_full"]).reshape(-1)[0]
            )
            curves_arrays: Dict[str, np.ndarray] = {
                "prob": np.asarray(probability, dtype=np.float64),
                **random_curve_arrays(random_curves),
            }

        for method, entry in maps.items():
            cam_gt = map_on_gt_grid(
                entry["vis"], net, entry["layer"], gt_shape, resolved_img_size, rule
            )
            rows = score_image(
                image_id=image_id,
                prob=probability,
                tau=tau,
                saliency_gt=cam_gt,
                ground_truth=ground_truth,
                thresholds=thresholds,
                method=method,
                seed=seed,
                label=1,
                area_bounds=bounds,
            )
            for row in rows:
                row["fold"] = fold
                localization_rows.append(row)
            for row in sensitivity_rows(image_id, method, cam_gt, ground_truth):
                row["fold"] = fold
                sensitivity_records.append(row)
            if faithfulness:
                input_cam = map_on_input_grid(
                    entry["vis"], net, entry["layer"], resolved_img_size, rule
                )
                scores, arrays = faithfulness_curves(
                    perturbation_net,
                    x_raw,
                    input_cam,
                    steps,
                    baseline,
                    road_seed,
                    image_id,
                )
                for suffix, array in arrays.items():
                    curves_arrays["{}|{}".format(method, suffix)] = np.asarray(
                        array, dtype=np.float64
                    )
                entry_row = {
                    "image_id": image_id,
                    "fold": fold,
                    "method": method,
                    "seed": seed,
                    "road_seed": road_seed,
                    "prob": probability,
                    "random_deletion_auc": random_deletion_auc,
                    "random_insertion_auc": random_insertion_auc,
                    "random_road_morf": random_road_morf,
                    "random_road_lerf": random_road_lerf,
                    "random_road_morf_full": random_road_morf_full,
                    "random_road_lerf_full": random_road_lerf_full,
                }
                entry_row.update(scores)
                faithfulness_rows.append(entry_row)

        if fold in baseline_grid_by_fold:
            baseline_gt = baseline_grid_by_fold[fold]
            rows = score_image(
                image_id=image_id,
                prob=probability,
                tau=tau,
                saliency_gt=baseline_gt,
                ground_truth=ground_truth,
                thresholds=thresholds,
                method=BASELINE_METHOD,
                seed=seed,
                label=1,
                area_bounds=bounds,
            )
            for row in rows:
                row["fold"] = fold
                localization_rows.append(row)
            for row in sensitivity_rows(
                image_id, BASELINE_METHOD, baseline_gt, ground_truth
            ):
                row["fold"] = fold
                sensitivity_records.append(row)

        # B4: one compressed npz per image with the signed, pre-ReLU raw CAMs on their
        # native grids only; `vis` and every GT-grid map are derived and not stored.
        map_path = _image_file(maps_dir, image_id)
        created = utc_now()
        raw_arrays["meta"] = np.asarray(json.dumps(raw_meta, sort_keys=True))
        digest = atomic_savez(map_path, raw_arrays)
        map_files[image_id] = map_path
        for key, raw in raw_arrays.items():
            if key == "meta":
                continue
            meta = raw_meta[key]
            map_index_rows.append(
                map_index_row(
                    image_id=image_id,
                    cohort=cohort,
                    stage=stage,
                    fold=fold,
                    method=meta["method"],
                    layer=meta["target_layer"],
                    array=raw,
                    prob=probability,
                    checkpoint_sha256=meta["checkpoint_sha256"],
                    geometry=rule,
                    img_size=resolved_img_size,
                    file=map_path,
                    file_sha256=digest,
                    created_utc=created,
                )
            )

        if faithfulness:
            curves_arrays["meta"] = np.asarray(
                json.dumps(
                    curve_meta(
                        image_id=image_id,
                        cohort=cohort,
                        stage=stage,
                        fold=fold,
                        bootstrap_seed=seed,
                        model_seed=None,
                        road_seed=road_seed,
                        road_percentiles=percentiles,
                        steps=steps,
                        baseline=baseline,
                        geometry=rule,
                        img_size=resolved_img_size,
                        checkpoint_sha256=fold_sha[fold],
                        settings={
                            "road_seed": road_seed,
                            "road_percentiles": percentiles,
                            "deletion_steps": steps,
                            "deletion_baseline": baseline,
                            "atom_px": ATOM_PX,
                            "random_repetitions": MIN_RANDOM_REPETITIONS,
                            "random_road_repetitions": int(RANDOM_ROAD_REPETITIONS),
                            "bootstrap": {"n": int(values["bootstrap"]["n"]), "seed": seed},
                        },
                    ),
                    sort_keys=True,
                )
            )
            curve_path = _image_file(curves_dir, image_id)
            curve_digest = atomic_savez(curve_path, curves_arrays)
            curve_files += 1
            curve_index_rows.append(
                {
                    "image_id": image_id,
                    "cohort": cohort,
                    "stage": stage,
                    "fold": fold,
                    "seed": seed,
                    "model_seed": None,
                    "road_seed": road_seed,
                    "file": str(curve_path),
                    "file_sha256": curve_digest,
                    "created_utc": created,
                }
            )

        identity = hirescam_identity(net, x, rtol=identity_rtol)
        identity_rows.append(
            {
                "image_id": image_id,
                "fold": fold,
                "ok": bool(identity.ok),
                "max_abs_residual": float(
                    np.max(np.abs(identity.sum_raw - identity.score_minus_bias))
                ),
            }
        )
        pearson = float(np.asarray(divergence(g0_result.raw, h_result.raw)).reshape(-1)[0])
        divergence_rows.append(
            {
                "image_id": image_id,
                "fold": fold,
                "g0_h_pearson": pearson,
                "status": str(classify_divergence(np.array([pearson]))[0]),
            }
        )

    _write_frame(localization_rows, localization_path, ROW_COLUMNS + ["fold"])
    _write_frame(
        sensitivity_records,
        output_root / SENSITIVITY_CSV,
        SENSITIVITY_COLUMNS + ["fold"],
    )
    if faithfulness:
        _write_frame(
            faithfulness_rows,
            output_root / FAITHFULNESS_CSV,
            [
                "image_id",
                "fold",
                "method",
                "seed",
                "road_seed",
                "prob",
                "road_morf",
                "road_lerf",
                "road_morf_full",
                "road_lerf_full",
                "deletion_auc",
                "insertion_auc",
                "random_deletion_auc",
                "random_insertion_auc",
                "random_road_morf",
                "random_road_lerf",
                "random_road_morf_full",
                "random_road_lerf_full",
            ],
        )
    _write_frame(
        divergence_rows,
        output_root / DIVERGENCE_CSV,
        ["image_id", "fold", "g0_h_pearson", "status"],
    )
    # B1/§9.5: applicability is recomputed for every (model, cohort); each fold has
    # its own checkpoint, so each fold gets its own verdict. A fold whose HiResCAM
    # identity failed is "sınanmadı", never an applicability result. The pooled
    # summary is descriptive and carries no status.
    identity_all_ok = bool(all(row["ok"] for row in identity_rows))
    divergence_by_fold: Dict[str, Any] = {}
    for fold in sorted({row["fold"] for row in divergence_rows}):
        fold_report = divergence_summary(
            np.array(
                [r["g0_h_pearson"] for r in divergence_rows if r["fold"] == fold],
                dtype=np.float64,
            )
        )
        if not all(r["ok"] for r in identity_rows if r["fold"] == fold):
            fold_report = {"status": "sınanmadı"}
        divergence_by_fold[str(fold)] = fold_report
    pooled = divergence_summary(
        np.array([row["g0_h_pearson"] for row in divergence_rows], dtype=np.float64)
    )
    pooled.pop("status")
    divergence_report = {"by_fold": divergence_by_fold, "pooled_descriptive": pooled}
    _write_json(output_root / IDENTITY_JSON, {"rtol": identity_rtol, "rows": identity_rows})

    atomic_write_frame(
        pd.DataFrame(map_index_rows, columns=MAP_INDEX_COLUMNS),
        output_root / MAPS_INDEX_CSV,
    )
    maps_index_path = output_root / MAPS_INDEX_CSV
    if faithfulness:
        atomic_write_frame(
            pd.DataFrame(curve_index_rows, columns=CURVE_INDEX_COLUMNS),
            curves_dir / CURVES_INDEX_CSV,
        )
        curves_index_path = curves_dir / CURVES_INDEX_CSV
    else:
        curves_index_path = None

    pair_count = int(n_pairs) if n_pairs is not None else int(values["bootstrap"]["n"])
    ordered_maps = _SavedMaps(
        [map_files[key] for key in sorted(map_files)],
        "raw|G0",
        relu=True,
    )
    sanity = {
        "ssim_grid": ssim_grid,
        "n_maps": len(ordered_maps),
        "n_pairs": pair_count,
        "random_pair_ssim": None,
    }
    if len(ordered_maps) >= 2:
        sanity["random_pair_ssim"] = random_pair_ssim(
            ordered_maps, pair_count, seed, ssim_grid
        )
    _write_json(output_root / SANITY_JSON, sanity)

    _write_json(
        output_root / TERTILES_JSON,
        {"bounds": bounds, "n_images": len(area_fractions), "method": "percentile_1_3_2_3"},
    )

    # XAI cost (P §11.3, M §15.12, M §16 #9, B6) runs only after every scientific
    # artefact above is on disk, under fork_rng, and never fails the pilot. The
    # measurement itself is allowed only in a full (faithfulness) run; a smoke pilot
    # records the skip instead.
    cost_path = output_root / XAI_COST_JSON
    cost_digest: Optional[str] = None
    cost_write_error: Optional[str] = None
    if not faithfulness:
        cost_payload: Optional[Dict[str, Any]] = {
            "status": "skipped",
            "reason": "smoke run (faithfulness=False); XAI cost is measured only in full runs",
            "protocol": {"spec": XAI_COST_SPEC},
        }
    else:
        positive_index = {image_id: index for index, image_id in positives}

        def _measure_oof_cost() -> Dict[str, Any]:
            subset = select_xai_cost_subset(
                [image_id for _index, image_id in positives],
                manifest_sha256=frozen_manifest_sha256(FOLD_MANIFEST_NAME),
            )
            cost_samples = [
                (
                    image_id,
                    _as_batch(dataset[positive_index[image_id]]["data"]),
                )
                for image_id in subset["image_ids"]
            ]

            def _on_own_fold(
                explain: Callable[[Any, torch.Tensor], Any]
            ) -> Callable[[str, torch.Tensor], Any]:
                def run(image_id: str, x: torch.Tensor) -> Any:
                    net = loaded["nets"][int(fold_lookup[image_id])]
                    return explain(net, x)

                return run

            def _plain(image_id: str, x: torch.Tensor) -> Any:
                net = loaded["nets"][int(fold_lookup[image_id])]
                return net(x)

            methods: Dict[str, Callable[[str, torch.Tensor], Any]] = {
                G0_METHOD: _on_own_fold(g0),
                H_METHOD: _on_own_fold(hirescam),
            }
            for label, layers, is_fusion in l_entries:

                def _explain_l(
                    net: Any,
                    x: torch.Tensor,
                    _layers: Sequence[str] = tuple(layers),
                    _is_fusion: bool = bool(is_fusion),
                ) -> Any:
                    results = layercam(net, x, _layers)
                    if _is_fusion:
                        input_maps = [
                            map_on_input_grid(
                                result.vis[0],
                                net,
                                layer,
                                resolved_img_size,
                                rule,
                            )
                            for result, layer in zip(results, _layers)
                        ]
                        return layercam_fusion(input_maps)
                    return results[0]

                methods[str(label)] = _on_own_fold(_explain_l)

            record = measure_xai_cost(
                methods,
                cost_samples,
                resolve_device(device),
                subset=subset,
                plain_inference=_plain,
                resident_models=len(loaded["nets"]),
            )
            record["cohort"] = cohort
            record["methods"]["mean_mask"] = {
                "status": "not_measured",
                "method": "mean_mask",
                "reason": (
                    "the B-gate mean-mask baseline is a stored reference map, not a "
                    "model explanation: it has no forward/backward to time"
                ),
            }
            return record

        cost_payload = run_xai_cost(_measure_oof_cost, resolve_device(device))
        try:
            cost_digest = publish_xai_cost(cost_path, cost_payload)
        except Exception as exc:  # recording the failure must not fail the pilot
            cost_write_error = "{}: {}".format(type(exc).__name__, exc)

    summary = {
        "winner": loaded["winner"],
        "cv_record_folds": [
            int(entry["fold"]) for entry in loaded["record"]["folds"]
        ],
        "n_positive_images": len(positives),
        "n_folds": len(loaded["nets"]),
        "thresholds": thresholds,
        "geometry": rule,
        "road_seed": road_seed,
        "l_candidates": [label for label, _layers, _fusion in l_entries],
        "faithfulness": bool(faithfulness),
        "identity_all_ok": identity_all_ok,
        "divergence": divergence_report,
        "mean_mask_folds_skipped": skipped_baseline_folds,
        "overlap": overlap_summary(localization_rows, thresholds),
        # Canonical copy of every input the lock freezes, so an edited xai.yaml or a
        # different fd plan is refused before `xai.yaml` can be locked.
        "settings": {
            "road_seed": road_seed,
            "road_percentiles": percentiles,
            "deletion_steps": steps,
            "deletion_baseline": baseline,
            "atom_px": int(ATOM_PX),
            "random_repetitions": int(MIN_RANDOM_REPETITIONS),
            "identity_rtol": identity_rtol,
            "sanity": {
                "ssim_grid": ssim_grid,
                "randomization": [str(value) for value in values["sanity"]["randomization"]],
            },
            "bootstrap": {"n": int(values["bootstrap"]["n"]), "seed": seed},
            "fusion_layers": fusion_layers,
            "cv_record_sha256": loaded["cv_record_sha256"],
        },
        "outputs": {
            "localization_csv": str(localization_path),
            "faithfulness_csv": (
                str(output_root / FAITHFULNESS_CSV) if faithfulness else None
            ),
            "divergence_csv": str(output_root / DIVERGENCE_CSV),
            "threshold_sensitivity_csv": str(output_root / SENSITIVITY_CSV),
            "identity_json": str(output_root / IDENTITY_JSON),
            "sanity_json": str(output_root / SANITY_JSON),
            "area_tertiles_json": str(output_root / TERTILES_JSON),
            "maps_dir": str(maps_dir),
            "maps_index_csv": str(maps_index_path),
            "curves_dir": str(curves_dir) if faithfulness else None,
            "curves_index_csv": (
                str(curves_index_path) if curves_index_path is not None else None
            ),
            "baselines_dir": str(baselines_dir),
            "n_map_files": len(map_files),
            "n_curve_files": curve_files,
            "xai_cost_json": str(cost_path) if cost_digest is not None else None,
            "xai_cost_sha256": cost_digest,
            "xai_cost_status": (cost_payload or {}).get("status"),
            "xai_cost_write_error": cost_write_error,
        },
    }
    _write_json(output_root / SUMMARY_JSON, summary)
    summary["out_dir"] = str(output_root)
    return summary
