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

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from sharpness_matters.config.load_config import cfg as stage2_cfg
from sharpness_matters.ptx.corrected.cv_record import load_cv_record
from sharpness_matters.ptx.corrected.frozen import sha256_file
from sharpness_matters.ptx.corrected.make_fold_manifest import load_fold_manifest
from sharpness_matters.ptx.utils.saliency_eval import resize_to_gt_grid

from ptx3.config import XaiConfig, load_xai
from ptx3.model.classifier import PTXClassifier
from ptx3.provenance import pipeline_root
from ptx3.transforms import build_eval_transform
from ptx3.xai.cams import (
    divergence,
    g0,
    hirescam,
    hirescam_identity,
    layercam,
    layercam_fusion,
)
from ptx3.xai.faithfulness import deletion_insertion, road_scores
from ptx3.xai.geometry import RULES as GEOMETRY_RULES
from ptx3.xai.geometry import layer_stride_offset, to_gt_grid, to_input_grid
from ptx3.xai.localization import ROW_COLUMNS, score_image
from ptx3.xai.sanity import random_pair_ssim
from ptx3.xai.targets import parse_l_candidate

LOCALIZATION_CSV = "localization.csv"
FAITHFULNESS_CSV = "faithfulness.csv"
DIVERGENCE_CSV = "divergence.csv"
IDENTITY_JSON = "identity.json"
SANITY_JSON = "sanity.json"
TERTILES_JSON = "area_tertiles.json"
MAPS_DIR = "maps"
SUMMARY_JSON = "summary.json"

BASELINE_METHOD = "mean_mask"
G0_METHOD = "g0"
H_METHOD = "hirescam"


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


def faithfulness_values(
    net: Any,
    x: torch.Tensor,
    input_map: np.ndarray,
    percentiles: Sequence[float],
    steps: int,
    baseline: str,
    road_seed: int,
    image_id: str,
) -> Dict[str, float]:
    """ROAD MoRF/LeRF and deletion/insertion AUC of one method for one image."""
    road = road_scores(
        net,
        x,
        np.asarray(input_map, dtype=np.float32)[None],
        percentiles,
        road_seed,
        [str(image_id)],
    )
    curves = deletion_insertion(
        net, x, np.asarray(input_map, dtype=np.float32)[None], int(steps), str(baseline)
    )
    return {
        "road_morf": float(np.asarray(road["road_morf"]).reshape(-1)[0]),
        "road_lerf": float(np.asarray(road["road_lerf"]).reshape(-1)[0]),
        "deletion_auc": float(np.asarray(curves["deletion_auc"]).reshape(-1)[0]),
        "insertion_auc": float(np.asarray(curves["insertion_auc"]).reshape(-1)[0]),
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


def _map_file(maps_dir: Path, image_id: str) -> Path:
    """Per-image map file; an id that cannot name a file is refused, not sanitised."""
    if not image_id or Path(image_id).name != image_id:
        raise RuntimeError(f"image id {image_id!r} cannot name a map file")
    return maps_dir / "{}.npz".format(image_id)


class _SavedMaps(Sequence):
    """Random access to one saved map per image, holding only ``cache_size`` in RAM.

    The random-pair SSIM reference needs two random maps per pair; keeping every
    GT-grid map of ~2,100 images in memory would cost ~8 GB, so pairs are read from the
    per-image npz files instead. Results are identical to passing the arrays.
    """

    def __init__(self, paths: Sequence[Path], key: str, cache_size: int = 8):
        self._paths = list(paths)
        self._key = str(key)
        self._cache_size = int(cache_size)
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

    thresholds = [float(value) for value in values["thresholds"]]
    identity_rtol = float(values["identity_rtol"])
    seed = int(values["bootstrap"]["seed"])
    road_seed = int(values["road"]["seed"])
    percentiles = [float(value) for value in values["road_percentiles"]]
    steps = int(values["deletion"]["steps"])
    baseline = str(values["deletion"]["baseline"])
    ssim_grid = int(values["sanity"]["ssim_grid"])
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

    # One pass over the labels only (no pixel decoding for negatives). Each positive's
    # mask is folded into a per-fold float64 sum, so the fold-mean baselines never need
    # the whole mask set in memory: mean(f != f0) = (total - sum_f0) / (n - n_f0).
    positives: List[Tuple[int, str]] = []
    fold_sum: Dict[int, np.ndarray] = {}
    fold_count: Dict[int, int] = {}
    total_sum: Optional[np.ndarray] = None
    total_count = 0
    grid_shape: Optional[Tuple[int, int]] = None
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

    # B gate (protokol §9.7): fold f's reference map averages the positives of the
    # OTHER folds only, so a scored image never sees its own mask. Computed once here.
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
    identity_rows: List[Dict[str, Any]] = []
    map_files: Dict[str, Path] = {}
    area_fractions: List[float] = []
    maps_dir = output_root / MAPS_DIR
    maps_dir.mkdir(parents=True, exist_ok=True)

    for index, image_id in positives:
        fold = int(fold_lookup[image_id])
        if fold not in loaded["nets"]:
            raise RuntimeError(f"{image_id}: fold {fold} has no checkpoint in the record")
        net = loaded["nets"][fold]
        item = dataset[index]
        x = _as_batch(item["data"]).to(net_device(net))
        probability = float(torch.sigmoid(net(x)).reshape(-1)[0].detach().cpu())
        ground_truth = _mask_for(dataset, image_id, index)
        if ground_truth.ndim != 2:
            raise RuntimeError(
                f"{image_id}: GT mask must be 2-D on its annotation grid, got "
                f"{ground_truth.shape}"
            )
        gt_shape = tuple(ground_truth.shape)
        area_fractions.append(float((ground_truth > 0).mean()))

        g0_result = g0(net, x)
        h_result = hirescam(net, x)
        maps: Dict[str, Tuple[np.ndarray, Optional[str]]] = {
            G0_METHOD: (g0_result.vis[0], "head_conv"),
            H_METHOD: (h_result.vis[0], "head_conv"),
        }
        for label, layers, is_fusion in l_entries:
            results = layercam(net, x, layers)
            if is_fusion:
                input_maps = [
                    map_on_input_grid(result.vis[0], net, layer, resolved_img_size, rule)
                    for result, layer in zip(results, layers)
                ]
                maps[label] = (layercam_fusion(input_maps), None)
            else:
                maps[label] = (results[0].vis[0], layers[0])

        image_maps: Dict[str, np.ndarray] = {}
        for method, (cam, layer) in maps.items():
            cam_gt = map_on_gt_grid(
                cam, net, layer, gt_shape, resolved_img_size, rule
            )
            image_maps["gt|{}".format(method)] = cam_gt.astype(np.float32)
            image_maps["raw|{}".format(method)] = np.asarray(cam, dtype=np.float32)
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
            )
            for row in rows:
                row["fold"] = fold
                localization_rows.append(row)
            if faithfulness:
                input_cam = map_on_input_grid(
                    cam, net, layer, resolved_img_size, rule
                )
                scores = faithfulness_values(
                    net,
                    x,
                    input_cam,
                    percentiles,
                    steps,
                    baseline,
                    road_seed,
                    image_id,
                )
                entry = {
                    "image_id": image_id,
                    "fold": fold,
                    "method": method,
                    "seed": seed,
                    "prob": probability,
                }
                entry.update(scores)
                faithfulness_rows.append(entry)

        if fold in baseline_by_fold:
            baseline_gt = resize_to_gt_grid(baseline_by_fold[fold], gt_shape)
            image_maps["gt|{}".format(BASELINE_METHOD)] = baseline_gt.astype(np.float32)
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
            )
            for row in rows:
                row["fold"] = fold
                localization_rows.append(row)

        # Maps are written per image and never accumulated (protokol §9.3: ~2,100
        # positives x ~10 methods x two grids would not fit in memory).
        map_path = _map_file(maps_dir, image_id)
        np.savez_compressed(str(map_path), **image_maps)
        map_files[image_id] = map_path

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
        pearson = divergence(g0_result.raw, h_result.raw)
        divergence_rows.append(
            {
                "image_id": image_id,
                "fold": fold,
                "g0_h_pearson": float(np.asarray(pearson).reshape(-1)[0]),
            }
        )

    _write_frame(localization_rows, localization_path, ROW_COLUMNS + ["fold"])
    if faithfulness:
        _write_frame(
            faithfulness_rows,
            output_root / FAITHFULNESS_CSV,
            [
                "image_id",
                "fold",
                "method",
                "seed",
                "prob",
                "road_morf",
                "road_lerf",
                "deletion_auc",
                "insertion_auc",
            ],
        )
    _write_frame(
        divergence_rows,
        output_root / DIVERGENCE_CSV,
        ["image_id", "fold", "g0_h_pearson"],
    )
    _write_json(output_root / IDENTITY_JSON, {"rtol": identity_rtol, "rows": identity_rows})

    pair_count = int(n_pairs) if n_pairs is not None else int(values["bootstrap"]["n"])
    ordered_maps = _SavedMaps(
        [map_files[key] for key in sorted(map_files)], "gt|{}".format(G0_METHOD)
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

    bounds = (
        np.percentile(np.asarray(area_fractions), [100.0 / 3.0, 200.0 / 3.0])
        .astype(float)
        .tolist()
    )
    _write_json(
        output_root / TERTILES_JSON,
        {"bounds": bounds, "n_images": len(area_fractions), "method": "percentile_1_3_2_3"},
    )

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
        "identity_all_ok": bool(all(row["ok"] for row in identity_rows)),
        "mean_mask_folds_skipped": skipped_baseline_folds,
        # Canonical copy of every input the lock freezes, so an edited xai.yaml or a
        # different fd plan is refused before `xai.yaml` can be locked.
        "settings": {
            "road_seed": road_seed,
            "road_percentiles": percentiles,
            "deletion_steps": steps,
            "deletion_baseline": baseline,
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
            "identity_json": str(output_root / IDENTITY_JSON),
            "sanity_json": str(output_root / SANITY_JSON),
            "area_tertiles_json": str(output_root / TERTILES_JSON),
            "maps_dir": str(maps_dir),
            "n_map_files": len(map_files),
        },
    }
    _write_json(output_root / SUMMARY_JSON, summary)
    summary["out_dir"] = str(output_root)
    return summary
