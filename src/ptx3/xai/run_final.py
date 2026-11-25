"""Final-cohort XAI and the ``xai.yaml`` lock (protokol §9.1, §9.6, §9.7).

``run_final_xai`` scores the locked E3/E4 explanation cohorts with the three final
FD seeds, using the XAI settings a human approved after the OOF pilot:

- the exported ``InferenceNet`` of each seed checkpoint (never the LightningModule:
  its EMA ``forward`` would bypass the CAM hooks);
- G0, HiResCAM (only when the identity check passes for that seed), the selected
  LayerCAM L and the selected ``G0_blur``; every per-image CSV also carries the
  B-gate mean-mask baseline (all development positives, no fold split any more);
- one CSV per method with ``image_id`` and a ``threshold`` column, so stage 2's
  ``analysis.saliency_paired`` can name ``inputs.threshold``. Threshold-free metrics
  (hit, pixel_auprc, ROAD, deletion/insertion) repeat on every threshold row.

A failed HiResCAM identity is not fatal at this stage: the seed is recorded as
``h_identity: not_tested`` and H4-H is reported as not tested for that seed
(protokol §9.5), never silently replaced by another map.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from sharpness_matters.ptx.corrected.frozen import manifest_dir, sha256_file
from sharpness_matters.ptx.corrected.make_chexlocalize import (
    XAI_MANIFEST_NAME as CHEXLOCALIZE_XAI_MANIFEST,
)
from sharpness_matters.ptx.datasets.chexlocalize_dataset import CheXlocalizeDataset

from ptx3.config import load_xai, recipe_sha256, xai_lock_ready
from ptx3.lock import LockError, lock_file, require_locked
from ptx3.model.classifier import PTXClassifier
from ptx3.provenance import pipeline_root
from ptx3.transforms import build_eval_transform
from ptx3.xai.cams import (
    g0,
    g0_blur,
    hirescam,
    hirescam_identity,
    layercam,
    layercam_fusion,
)
from ptx3.xai.localization import ROW_COLUMNS, score_image
from ptx3.xai.run_oof import (
    blur_method_name,
    mean_mask_stream,
    net_device,
    resolve_device,
    faithfulness_values,
    map_on_gt_grid,
    map_on_input_grid,
    xai_values,
)
from ptx3.xai.targets import parse_l_candidate

FD_RECORD_NAME = "fd_record.json"
IDENTITY_JSON = "identity.json"
SUMMARY_JSON = "summary.json"

G0_METHOD = "g0"
H_METHOD = "hirescam"
L_METHOD = "l"
BASELINE_METHOD = "mean_mask"
FAITHFULNESS_COLUMNS = ["road_morf", "road_lerf", "deletion_auc", "insertion_auc"]
EXTRA_COLUMNS = ["patient_id", "split"]


def lock_xai(xai_path: Any) -> str:
    """Lock ``xai.yaml`` once its status and every post-OOF field are approved."""
    path = Path(xai_path)
    config = load_xai(path)
    if config.status != "approved":
        raise LockError(
            f"{path}: status is {config.status!r}; the XAI settings must be approved "
            "by the team before they are locked (protokol §9.7)"
        )
    missing = xai_lock_ready(config)
    if missing:
        raise LockError(
            f"{path}: cannot lock; the OOF pilot fields are still null: "
            + ", ".join(missing)
        )
    return lock_file(path)


def selected_l_entry(values: Dict[str, Any], backbone: str) -> Any:
    """The ``l_candidates`` entry named by ``selected.l_option``."""
    selected = values["selected"]["l_option"]
    for entry in values["l_candidates"][backbone]:
        label, _layers, _fusion = parse_l_candidate(entry)
        if label == selected:
            return entry
    # A plain layer name that is not itself a listed candidate is still a valid
    # single-layer choice; it can never be a fusion label.
    parsed = parse_l_candidate(selected)
    if parsed[2]:
        raise ValueError(
            f"selected.l_option {selected!r} is not one of the configured candidates "
            f"{[parse_l_candidate(entry)[0] for entry in values['l_candidates'][backbone]]}"
        )
    return selected


def _plan_for(fd_root: Path, plan_path: Optional[Any]) -> Dict[str, Any]:
    path = (
        Path(plan_path)
        if plan_path is not None
        else fd_root.parent / "selection" / "fd_plan.json"
    )
    if not path.is_file():
        raise RuntimeError(
            f"{path} is missing; pass the locked `fd_plan.json` with `plan_path`"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _final_datasets(
    recipe: Dict[str, Any],
    cohorts: Sequence[str],
    overrides: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    overrides = overrides or {}
    datasets: Dict[str, Any] = {}
    for name in cohorts:
        if name in overrides:
            datasets[name] = overrides[name]
            continue
        if name == "ptx498":
            from ptx3.data import build_cohort

            datasets[name] = build_cohort("ptx498", recipe).dataset
        elif name == "chexlocalize":
            manifest_csv = Path(manifest_dir()) / CHEXLOCALIZE_XAI_MANIFEST
            datasets[name] = CheXlocalizeDataset(
                str(manifest_csv),
                int(recipe["img_size"]),
                with_mask=True,
                transform=build_eval_transform(recipe),
            )
        else:
            raise ValueError(
                f"XAI final cohorts are 'ptx498' and 'chexlocalize', got {name!r}"
            )
    return datasets


def _dev_positive_masks(recipe: Dict[str, Any]) -> Iterable[np.ndarray]:
    """Reference-grid masks of all GT-positive development images, streamed.

    Uses the OOF pilot's positives-only masked loader (no ~9.6 GB of negative masks).
    """
    from ptx3.xai.run_oof import _masked_dev_dataset

    dataset, _ = _masked_dev_dataset(recipe)
    for image_id in dataset.image_ids:
        entry = dataset.labels[image_id]
        if int(entry["label"]) != 1:
            raise RuntimeError(f"{image_id}: positives-only loader returned a negative")
        yield np.asarray(entry["mask"])


def _seed_record(fd_root: Path, winner: str, seed: int) -> Dict[str, Any]:
    path = fd_root / winner / "seed_{}".format(int(seed)) / FD_RECORD_NAME
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; train FD seed {seed} first")
    record = json.loads(path.read_text(encoding="utf-8"))
    if int(record["seed"]) != int(seed):
        raise RuntimeError(f"{path}: records seed {record['seed']}, expected {seed}")
    checkpoint = Path(record["checkpoint_path"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"FD seed {seed} checkpoint is missing: {checkpoint}")
    if sha256_file(checkpoint) != record["checkpoint_sha256"]:
        raise RuntimeError(
            f"{checkpoint}: sha256 does not match the fd record; the checkpoint "
            "changed after the run was recorded"
        )
    return record


def _model_net(checkpoint: Path, device: str):
    model = PTXClassifier.load_from_checkpoint(
        str(checkpoint), pretrained=False, map_location=device
    )
    model.eval()
    return model.export_inference_net()


def _as_batch(data: Any) -> torch.Tensor:
    tensor = torch.as_tensor(np.asarray(data), dtype=torch.float32)
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 3:
        raise ValueError(f"one image must be (C, H, W), got shape {tuple(tensor.shape)}")
    return tensor.unsqueeze(0)


def run_final_xai(
    fd_root: Any,
    seeds: Sequence[int],
    xai_lock: Any,
    cohorts: Sequence[str] = ("ptx498", "chexlocalize"),
    out_dir: Optional[Any] = None,
    plan_path: Optional[Any] = None,
    datasets: Optional[Dict[str, Any]] = None,
    dev_masks: Optional[Sequence[np.ndarray]] = None,
    device: Optional[str] = None,
    faithfulness: bool = True,
) -> Dict[str, Any]:
    """Score the locked E3/E4 XAI cohorts with every FD seed and write per-method CSVs.

    Args:
        fd_root: ``runs/fd`` (the directory holding ``<winner>/seed_<s>/``).
        seeds: the approved FD seeds to score.
        xai_lock: locked ``configs/xai.yaml`` (approved, every pilot field filled).
        cohorts: locked explanation cohorts; ``ptx498`` and/or ``chexlocalize``.
        out_dir: output root; defaults to ``outputs/xai_final``.
        plan_path: locked ``fd_plan.json``; defaults to ``<fd_root>/../selection``.
        datasets: cohort dataset overrides (tests), keyed by cohort name.
        dev_masks: development positive masks for the B gate; read from SIIM when
            omitted (all development positives, never fold-split).
        device: torch device for inference; defaults to cuda when available, else cpu.
        faithfulness: compute ROAD/deletion/insertion (off only for smoke runs).

    Returns:
        A summary dict naming the per-seed artefacts and the identity verdicts.
    """
    fd_dir = Path(fd_root)
    config_path = Path(xai_lock)
    require_locked(config_path)
    values = xai_values(load_xai(config_path))
    plan = _plan_for(fd_dir, plan_path)
    recipe = plan["recipe"]
    if recipe_sha256(recipe) != plan["recipe_sha256"]:
        raise RuntimeError(
            "the fd plan's embedded recipe does not match its recipe_sha256"
        )
    winner = str(plan["winner"])
    img_size = int(recipe["img_size"])
    resolved_device = resolve_device(device)

    rule = str(values["selected"]["geometry"])
    thresholds = [float(value) for value in values["thresholds"]]
    cam_threshold = float(values["selected"]["cam_threshold"])
    if not any(abs(cam_threshold - value) <= 1e-9 for value in thresholds):
        raise RuntimeError(
            f"selected.cam_threshold {cam_threshold} is not one of the configured "
            f"thresholds {thresholds}; the registered comparison would match no row"
        )
    sigma = float(values["selected"]["blur_sigma_px"])
    l_entry = selected_l_entry(values, str(recipe["backbone"]))
    l_label, l_layers, l_fusion = parse_l_candidate(l_entry)
    percentiles = [float(value) for value in values["road_percentiles"]]
    steps = int(values["deletion"]["steps"])
    deletion_baseline = str(values["deletion"]["baseline"])
    rtol = float(values["identity_rtol"])

    overrides = datasets or {}
    if not list(cohorts):
        raise ValueError("at least one XAI cohort is required")
    cohort_datasets = _final_datasets(recipe, cohorts, overrides)
    if dev_masks is None:
        dev_masks = _dev_positive_masks(recipe)
    baseline_map = mean_mask_stream(dev_masks)

    resolved_seeds = [int(seed) for seed in seeds]
    if not resolved_seeds:
        raise ValueError("at least one FD seed is required")
    root = (
        Path(out_dir)
        if out_dir is not None
        else pipeline_root() / "outputs" / "xai_final"
    )
    root.mkdir(parents=True, exist_ok=True)

    # Every seed is checked before anything is written: a rerun must not replace the
    # registered analysis inputs, and it must not leave a partly rewritten seed set.
    existing = [
        str(root / "seed_{}".format(seed) / SUMMARY_JSON)
        for seed in resolved_seeds
        if (root / "seed_{}".format(seed) / SUMMARY_JSON).exists()
    ]
    if existing:
        raise RuntimeError(
            f"XAI outputs already exist: {existing}; a seed's outputs are the registered "
            "analysis inputs, so `xai final` never overwrites them (rerun under a new "
            "out_dir)"
        )

    seed_summaries: List[Dict[str, Any]] = []
    for seed in resolved_seeds:
        seed_dir = root / "seed_{}".format(seed)
        record = _seed_record(fd_dir, winner, seed)
        if str(record.get("recipe_sha256")) != str(plan["recipe_sha256"]):
            raise RuntimeError(
                f"{fd_dir / winner / 'seed_{}'.format(seed)}/fd_record.json: recipe "
                f"sha256 {record.get('recipe_sha256')!r} is not the plan's "
                f"{plan['recipe_sha256']!r}; the seed was not trained from the locked "
                "winner recipe"
            )
        tau = float(record["tau"])
        checkpoint = Path(record["checkpoint_path"])
        seed_dir.mkdir(parents=True, exist_ok=True)
        net = _model_net(checkpoint, resolved_device)

        first_cohort = list(cohorts)[0]
        first_dataset = cohort_datasets[first_cohort]
        probe_id = str(first_dataset.image_ids[0])
        probe_x = _as_batch(first_dataset[0]["data"]).to(net_device(net))
        identity = hirescam_identity(net, probe_x, rtol=rtol)
        h_identity = "ok" if identity.ok else "not_tested"
        identity_payload = {
            "seed": seed,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": record["checkpoint_sha256"],
            "probe_image_id": probe_id,
            "h_identity": h_identity,
            "rtol": rtol,
            "max_abs_residual": float(
                np.max(np.abs(identity.sum_raw - identity.score_minus_bias))
            ),
        }
        (seed_dir / IDENTITY_JSON).write_text(
            json.dumps(identity_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        cohort_summaries: Dict[str, Any] = {}
        for cohort_name in cohorts:
            dataset = cohort_datasets[cohort_name]
            image_ids = [str(value) for value in dataset.image_ids]
            rows_by_method: Dict[str, List[Dict[str, Any]]] = {}
            for index, image_id in enumerate(image_ids):
                item = dataset[index]
                label = int(item["label"])
                if label != 1:
                    raise RuntimeError(
                        f"{cohort_name}/{image_id}: the XAI cohort must be GT-positive, "
                        f"got label {label}"
                    )
                ground_truth = np.asarray(item["mask"])
                if ground_truth.ndim != 2:
                    raise RuntimeError(
                        f"{cohort_name}/{image_id}: mask must be 2-D, got "
                        f"{ground_truth.shape}"
                    )
                gt_shape = tuple(ground_truth.shape)
                x = _as_batch(item["data"]).to(net_device(net))
                probability = float(
                    torch.sigmoid(net(x)).reshape(-1)[0].detach().cpu()
                )

                g0_result = g0(net, x)
                maps: Dict[str, Any] = {
                    G0_METHOD: (g0_result.vis[0], "head_conv", g0_result.raw[0]),
                }
                if h_identity == "ok":
                    h_result = hirescam(net, x)
                    maps[H_METHOD] = (h_result.vis[0], "head_conv", h_result.raw[0])
                if l_fusion:
                    results = layercam(net, x, l_layers)
                    input_maps = [
                        map_on_input_grid(
                            result.vis[0], net, layer, img_size, rule
                        )
                        for result, layer in zip(results, l_layers)
                    ]
                    maps[L_METHOD] = (layercam_fusion(input_maps), None, None)
                else:
                    result = layercam(net, x, l_layers)[0]
                    maps[L_METHOD] = (result.vis[0], l_layers[0], result.raw[0])
                blurred = g0_blur(maps[G0_METHOD][2], sigma)
                maps[blur_method_name(sigma)] = (blurred, "head_conv", blurred)

                for method, (cam, layer, _raw) in maps.items():
                    cam_gt = map_on_gt_grid(
                        cam, net, layer, gt_shape, img_size, rule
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
                    )
                    scores: Dict[str, float] = {}
                    if faithfulness:
                        input_cam = map_on_input_grid(
                            cam, net, layer, img_size, rule
                        )
                        scores = faithfulness_values(
                            net, x, input_cam, percentiles, steps, deletion_baseline
                        )
                    for row in rows:
                        row.update(scores)
                        if item.get("pid") is not None:
                            row["patient_id"] = str(item["pid"])
                        if "split" in item:
                            row["split"] = str(item["split"])
                        rows_by_method.setdefault(method, []).append(row)

                baseline_gt = map_on_gt_grid(
                    baseline_map, net, None, gt_shape, img_size, "full_extent"
                )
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
                    if item.get("pid") is not None:
                        row["patient_id"] = str(item["pid"])
                    if "split" in item:
                        row["split"] = str(item["split"])
                    rows_by_method.setdefault(BASELINE_METHOD, []).append(row)

            written: Dict[str, str] = {}
            for method, rows in rows_by_method.items():
                filename = {
                    G0_METHOD: "g0",
                    H_METHOD: "hirescam",
                    L_METHOD: "l",
                    BASELINE_METHOD: "mean_mask",
                }.get(method, method)
                path = seed_dir / "{}_{}.csv".format(cohort_name, filename)
                columns = list(ROW_COLUMNS) + FAITHFULNESS_COLUMNS + EXTRA_COLUMNS
                pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
                lock_file(path)
                written[method] = str(path)
            cohort_summaries[cohort_name] = {
                "n_images": len(image_ids),
                "methods": written,
            }

        summary = {
            "seed": seed,
            "winner": winner,
            "tau": tau,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": record["checkpoint_sha256"],
            "h_identity": h_identity,
            "l_option": l_label,
            "blur_sigma_px": sigma,
            "geometry": rule,
            "thresholds": thresholds,
            "faithfulness": bool(faithfulness),
            "cam_threshold": cam_threshold,
            "margins": dict(values["margins"]),
            "cohorts": cohort_summaries,
        }
        (seed_dir / SUMMARY_JSON).write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        seed_summaries.append(summary)

    return {
        "winner": winner,
        "out_dir": str(root),
        "seeds": resolved_seeds,
        "h_identity": {
            str(summary["seed"]): summary["h_identity"] for summary in seed_summaries
        },
        "seed_summaries": seed_summaries,
    }
