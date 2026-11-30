"""Final-cohort XAI and the ``xai.yaml`` lock (protokol §9.1, §9.6, §9.7).

``run_final_xai`` scores the locked E3/E4 explanation cohorts with the one approved
FD seed, using the XAI settings a human approved after the OOF pilot:

- the exported ``InferenceNet`` of the seed checkpoint (never the LightningModule:
  its EMA ``forward`` would bypass the CAM hooks);
- G0, HiResCAM (only when the identity check passes for that seed) and the one
  selected LayerCAM L; every per-image CSV also carries the B-gate mean-mask
  baseline (all development positives, no fold split any more);
- one CSV per method with ``image_id`` and a ``threshold`` column, so stage 2's
  ``analysis.saliency_paired`` can name ``inputs.threshold``. Threshold-free metrics
  (hit, pixel_auprc, ROAD, deletion/insertion) repeat on every threshold row.

Before any plan, dataset or checkpoint is read, the run applies the same common lock
check as ``predict.require_evaluation_locks``: the locked main analysis plan, its
locked HiResCAM sibling (``_h``) and the locked ``configs/xai.yaml`` must exist. The
``xai.yaml`` lock must also carry the ``xai_lock_record.json`` that ``xai lock``
writes beside it, and that record's ``fd_plan_sha256`` must equal the fd plan this run
reads, so an old lock without the record is refused.

``--no-faithfulness`` (smoke runs) is accepted only with an explicit ``out_dir``
outside the registered ``outputs/xai_final`` root: the registered CSVs are the
analysis inputs, so a smoke run can never fill their ROAD/deletion columns with empty
values under the registered path.

A failed HiResCAM identity is not fatal at this stage: the seed is recorded as
``h_identity: not_tested`` and H4-H is reported as not tested for that seed
(protokol §9.5), never silently replaced by another map.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from sharpness_matters.ptx.corrected.frozen import manifest_dir, sha256_file
from sharpness_matters.ptx.corrected.make_chexlocalize import (
    XAI_MANIFEST_NAME as CHEXLOCALIZE_XAI_MANIFEST,
)
from sharpness_matters.ptx.datasets.chexlocalize_dataset import CheXlocalizeDataset

from ptx3.config import load_xai, recipe_sha256, xai_lock_ready
from ptx3.lock import LockError, lock_file, require_locked, write_once_json
from ptx3.model.classifier import PTXClassifier
from ptx3.provenance import pipeline_root
from ptx3.transforms import build_eval_transform
from ptx3.xai.cams import (
    g0,
    hirescam,
    hirescam_identity,
    layercam,
    layercam_fusion,
)
from ptx3.xai.geometry import RULES
from ptx3.xai.localization import ROW_COLUMNS, score_image
from ptx3.xai.run_oof import (
    TERTILES_JSON,
    mean_mask_stream,
    net_device,
    resolve_device,
    faithfulness_values,
    map_on_gt_grid,
    map_on_input_grid,
    xai_values,
)
from ptx3.xai.targets import parse_l_candidate

FD_PLAN_NAME = "fd_plan.json"
FD_RECORD_NAME = "fd_record.json"
IDENTITY_JSON = "identity.json"
SUMMARY_JSON = "summary.json"
XAI_LOCK_RECORD_NAME = "xai_lock_record.json"
REGISTERED_XAI_OUTPUT_DIR = Path("outputs") / "xai_final"

G0_METHOD = "g0"
H_METHOD = "hirescam"
L_METHOD = "l"
BASELINE_METHOD = "mean_mask"
FAITHFULNESS_COLUMNS = ["road_morf", "road_lerf", "deletion_auc", "insertion_auc"]
EXTRA_COLUMNS = ["patient_id", "split"]


def require_geometry_rule(rule: Any, source: str) -> str:
    """The CAM→GT geometry rule, checked against ``geometry.RULES``.

    ``geometry.to_gt_grid`` only rejects an unknown rule when the first map is
    resampled, deep inside a run; the lock and the final run fail early instead.
    The value is not coerced: only the exact strings in ``RULES`` pass, so a null,
    number or list from YAML is reported as the unknown rule it is.
    """
    if not isinstance(rule, str) or rule not in RULES:
        raise ValueError(
            f"{source}: unknown XAI geometry rule {rule!r}; expected one of {RULES}"
        )
    return rule


def _pilot_summary(oof_dir: Any) -> Tuple[Path, Dict[str, Any]]:
    """The OOF pilot's ``summary.json``: its path and parsed payload.

    Every post-OOF field the lock freezes is checked against this record, so a
    missing or malformed summary fails here before ``xai.yaml`` can be locked.
    """
    summary_path = Path(oof_dir) / SUMMARY_JSON
    if not summary_path.is_file():
        raise LockError(
            f"{summary_path} is missing; pass the OOF pilot output directory (oof_dir) "
            f"that holds its {SUMMARY_JSON}"
        )
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise LockError(
            f"{summary_path}: not a valid JSON summary ({error})"
        ) from error
    if not isinstance(summary, dict):
        raise LockError(f"{summary_path}: the OOF pilot summary is not a JSON object")
    if summary.get("geometry") is None:
        raise LockError(
            f"{summary_path}: the OOF pilot summary records no geometry rule; the lock "
            "cannot confirm the coordinate rule the pilot's maps were scored under"
        )
    try:
        require_geometry_rule(summary["geometry"], f"{summary_path}: geometry")
    except ValueError as error:
        raise LockError(str(error)) from error
    return summary_path, summary


def _pilot_numbers(summary: Dict[str, Any], key: str, source: Path) -> List[float]:
    """A numeric list the pilot recorded; the lock compares selected values to it."""
    values = summary.get(key)
    if not isinstance(values, (list, tuple)) or not values:
        raise LockError(
            f"{source}: the OOF pilot summary records no {key} list; the lock cannot "
            f"confirm the selected value was one the pilot scored"
        )
    try:
        return [float(value) for value in values]
    except (TypeError, ValueError) as error:
        raise LockError(
            f"{source}: {key} is not a list of numbers ({values!r})"
        ) from error


def _pilot_labels(summary: Dict[str, Any], source: Path) -> List[str]:
    """The pilot's registered L labels (fusion entries as their ``"fusion"`` label)."""
    values = summary.get("l_candidates")
    if not isinstance(values, (list, tuple)) or not values:
        raise LockError(
            f"{source}: the OOF pilot summary records no l_candidates list; the lock "
            "cannot confirm selected.l_option was scored in the pilot"
        )
    return [str(value) for value in values]


_SETTINGS_KEYS = (
    "road_seed",
    "road_percentiles",
    "deletion_steps",
    "deletion_baseline",
    "identity_rtol",
    "sanity",
    "bootstrap",
    "fusion_layers",
    "cv_record_sha256",
)


def _same(value_a: Any, value_b: Any) -> bool:
    """Canonical equality of two settings values (numbers compared to 1e-9)."""
    if isinstance(value_a, (list, tuple)) or isinstance(value_b, (list, tuple)):
        if not isinstance(value_a, (list, tuple)) or not isinstance(
            value_b, (list, tuple)
        ):
            return False
        return len(value_a) == len(value_b) and all(
            _same(left, right) for left, right in zip(value_a, value_b)
        )
    if isinstance(value_a, dict) or isinstance(value_b, dict):
        if not isinstance(value_a, dict) or not isinstance(value_b, dict):
            return False
        return set(value_a) == set(value_b) and all(
            _same(value_a[key], value_b[key]) for key in value_a
        )
    numeric = (int, float)
    if (
        isinstance(value_a, numeric)
        and not isinstance(value_a, bool)
        and isinstance(value_b, numeric)
        and not isinstance(value_b, bool)
    ):
        return abs(float(value_a) - float(value_b)) <= 1e-9 * max(
            1.0, abs(float(value_a)), abs(float(value_b))
        )
    return value_a == value_b


def _pilot_settings(summary: Dict[str, Any], source: Path) -> Dict[str, Any]:
    """The pilot's canonical ``settings`` block, checked for every frozen key."""
    settings = summary.get("settings")
    if not isinstance(settings, dict):
        raise LockError(
            f"{source}: the OOF pilot summary records no settings block; the lock "
            "cannot confirm the pilot and xai.yaml used the same road/deletion/sanity/"
            "bootstrap settings (rerun `ptx3 xai oof` with the current code)"
        )
    missing = [key for key in _SETTINGS_KEYS if key not in settings]
    if missing:
        raise LockError(
            f"{source}: the OOF pilot settings block is missing "
            + ", ".join(missing)
            + "; rerun the pilot with the current code"
        )
    if not isinstance(settings["sanity"], dict) or not {
        "ssim_grid",
        "randomization",
    } <= set(settings["sanity"]):
        raise LockError(f"{source}: settings.sanity must hold ssim_grid and randomization")
    if not isinstance(settings["bootstrap"], dict) or not {
        "n",
        "seed",
    } <= set(settings["bootstrap"]):
        raise LockError(f"{source}: settings.bootstrap must hold n and seed")
    if not isinstance(settings["road_percentiles"], (list, tuple)) or not settings[
        "road_percentiles"
    ]:
        raise LockError(f"{source}: settings.road_percentiles is not a non-empty list")
    if settings["fusion_layers"] is not None and (
        not isinstance(settings["fusion_layers"], (list, tuple))
        or not settings["fusion_layers"]
    ):
        raise LockError(f"{source}: settings.fusion_layers is neither null nor a list")
    return settings


def _configured_fusion_layers(values: Dict[str, Any], backbone: str) -> Optional[List[str]]:
    """The ``xai.yaml``-registered fusion layer list of ``backbone``, or ``None``."""
    entries = values["l_candidates"].get(backbone)
    if not isinstance(entries, (list, tuple)):
        return None
    for entry in entries:
        _label, layers, is_fusion = parse_l_candidate(entry)
        if is_fusion:
            return [str(layer) for layer in layers]
    return None


def _record_target_conflict(record_path: Path, payload: Dict[str, Any]) -> None:
    """Refuse before locking when the lock record already says something else.

    ``write_once_json`` cannot be undone, so a differing record is detected before
    ``xai.yaml`` is locked instead of leaving a locked file without its record.
    """
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    hash_file = Path(str(record_path) + ".sha256")
    if record_path.is_file():
        if record_path.read_text(encoding="utf-8") != text:
            raise LockError(
                f"{record_path}: already written with different content; the lock "
                "record is write-once (use another xai.yaml copy for a new lock)"
            )
    elif hash_file.exists():
        raise LockError(
            f"{record_path}: {hash_file.name} exists but the record file is missing; "
            "refusing to write a new lock record over an old lock"
        )


def lock_xai(
    xai_path: Any, oof_dir: Any, fd_plan_path: Optional[Any] = None
) -> str:
    """Lock ``xai.yaml`` once its status and every post-OOF field are approved.

    The OOF pilot output directory is mandatory: its ``summary.json`` records the
    winner, the geometry rule every pilot map (L, fusion included) was scored under,
    the threshold/L lists the selected values came from, and a canonical ``settings``
    block (road seed/percentiles, deletion, identity rtol, sanity, bootstrap, fusion
    layers and the winner's CV-record digest); ``area_tertiles.json`` in the same
    directory holds the GT-area bounds. The lock refuses unless every one of them
    equals the current ``xai.yaml`` (and, for the CV-record digest, the locked
    ``fd_plan.json``), the winner matches the plan, and the pilot ran with
    faithfulness on. The final run then cannot apply a configuration the pilot never
    scored (protokol §9.5, §9.7).

    ``fd_plan_path`` defaults to ``runs/selection/fd_plan.json`` (where
    ``ptx3 select final`` writes it) and must already be locked. Its embedded
    ``recipe.backbone`` names the ``l_candidates`` list ``selected.l_option`` must
    belong to, and its ``winner_record_sha256`` must equal the pilot's CV-record
    digest.

    On success ``xai_lock_record.json`` is written beside ``xai.yaml`` (write-once)
    with the pilot-summary, fd-plan and xai.yaml digests, the winner and the frozen
    settings; ``run_final_xai`` later refuses to run without it.
    """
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
    values = config.values
    summary_path, summary = _pilot_summary(oof_dir)
    pilot_rule = require_geometry_rule(
        summary["geometry"], f"{summary_path}: geometry"
    )
    try:
        selected_rule = require_geometry_rule(
            values["selected"]["geometry"], f"{path}: selected.geometry"
        )
    except ValueError as error:
        raise LockError(str(error)) from error
    if selected_rule != pilot_rule:
        raise LockError(
            f"{path}: selected.geometry {selected_rule!r} does not match the OOF "
            f"pilot's geometry {pilot_rule!r} (from {summary_path}); the pilot's "
            "L/threshold choices were made under the pilot rule, so the final "
            "run must use the same one (protokol §9.5, §9.7)"
        )

    plan_file = (
        Path(fd_plan_path)
        if fd_plan_path is not None
        else pipeline_root() / "runs" / "selection" / FD_PLAN_NAME
    )
    require_locked(plan_file)
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("winner") is None:
        raise LockError(
            f"{plan_file}: the locked fd plan records no winner; the lock cannot "
            "confirm the pilot scored the same winner"
        )
    if summary.get("winner") is None:
        raise LockError(
            f"{summary_path}: the OOF pilot summary records no winner; the lock cannot "
            "confirm the pilot scored the locked plan's winner"
        )
    if str(summary["winner"]) != str(plan["winner"]):
        raise LockError(
            f"{summary_path}: the OOF pilot was run for winner {summary['winner']!r}, "
            f"but the locked fd plan's winner is {plan['winner']!r}; the pilot's "
            "choices cannot be frozen for a different winner (protokol §9.5, §9.7)"
        )
    if summary.get("faithfulness") is not True:
        raise LockError(
            f"{summary_path}: the OOF pilot recorded faithfulness "
            f"{summary.get('faithfulness')!r}; a smoke run (`--no-faithfulness`) "
            "cannot lock xai.yaml (protokol §9.4, §9.7)"
        )
    recipe = plan.get("recipe")
    backbone = recipe.get("backbone") if isinstance(recipe, dict) else None
    if not isinstance(backbone, str) or not backbone:
        raise LockError(
            f"{plan_file}: the locked fd plan embeds no recipe.backbone; the lock "
            "cannot confirm selected.l_option belongs to the winner's l_candidates"
        )
    candidates = values["l_candidates"].get(backbone)
    if not isinstance(candidates, list) or not candidates:
        raise LockError(
            f"{path}: l_candidates.{backbone} lists no L candidates; "
            "selected.l_option cannot name a registered L method"
        )

    selected = values["selected"]
    thresholds = _pilot_numbers(summary, "thresholds", summary_path)
    cam_threshold = float(selected["cam_threshold"])
    if not any(abs(cam_threshold - value) <= 1e-9 for value in thresholds):
        raise LockError(
            f"{path}: selected.cam_threshold {cam_threshold} is not one of the pilot's "
            f"thresholds {thresholds} (from {summary_path}); the final comparison "
            "would match no pilot row (protokol §9.7)"
        )

    registered = [parse_l_candidate(entry)[0] for entry in candidates]
    selected_l = selected["l_option"]
    if selected_l not in registered:
        raise LockError(
            f"{path}: selected.l_option {selected_l!r} is not a registered L candidate "
            f"of the winner's l_candidates.{backbone} {registered}; only a candidate "
            "scored in the OOF pilot can be locked (protokol §9.1, §9.7)"
        )
    pilot_labels = _pilot_labels(summary, summary_path)
    if selected_l not in pilot_labels:
        raise LockError(
            f"{path}: selected.l_option {selected_l!r} is not among the pilot's "
            f"l_candidates {pilot_labels} (from {summary_path}); the pilot never "
            "scored that L choice (protokol §9.1, §9.7)"
        )

    settings = _pilot_settings(summary, summary_path)
    winner_record = plan.get("winner_record_sha256")
    if not isinstance(winner_record, str) or len(winner_record.strip()) != 64:
        raise LockError(
            f"{plan_file}: no valid winner_record_sha256; the plan does not bind the "
            "winner's CV record, so the pilot's CV-record digest cannot be checked"
        )
    if str(settings["cv_record_sha256"]).strip().lower() != winner_record.strip().lower():
        raise LockError(
            f"{summary_path}: the OOF pilot scored CV record "
            f"{settings['cv_record_sha256']!r}, but the locked fd plan binds "
            f"{winner_record!r} ({plan_file}); the pilot is not the locked winner's "
            "(protokol §9.5, §9.7)"
        )

    comparisons = (
        ("road.seed", int(values["road"]["seed"]), settings["road_seed"]),
        (
            "road_percentiles",
            [float(value) for value in values["road_percentiles"]],
            settings["road_percentiles"],
        ),
        (
            "deletion.steps",
            int(values["deletion"]["steps"]),
            settings["deletion_steps"],
        ),
        (
            "deletion.baseline",
            str(values["deletion"]["baseline"]),
            settings["deletion_baseline"],
        ),
        (
            "identity_rtol",
            float(values["identity_rtol"]),
            settings["identity_rtol"],
        ),
        (
            "sanity.ssim_grid",
            int(values["sanity"]["ssim_grid"]),
            settings["sanity"]["ssim_grid"],
        ),
        (
            "sanity.randomization",
            [str(value) for value in values["sanity"]["randomization"]],
            settings["sanity"]["randomization"],
        ),
        (
            "bootstrap.n",
            int(values["bootstrap"]["n"]),
            settings["bootstrap"]["n"],
        ),
        (
            "bootstrap.seed",
            int(values["bootstrap"]["seed"]),
            settings["bootstrap"]["seed"],
        ),
        (
            "fusion layers",
            _configured_fusion_layers(values, backbone),
            settings["fusion_layers"],
        ),
    )
    for name, configured, recorded in comparisons:
        if not _same(configured, recorded):
            raise LockError(
                f"{path}: {name} is {configured!r}, but the OOF pilot recorded "
                f"{recorded!r} (from {summary_path}); the lock refuses to freeze a "
                "configuration the pilot never scored (protokol §9.7)"
            )

    tertiles_path = Path(oof_dir) / TERTILES_JSON
    if not tertiles_path.is_file():
        raise LockError(
            f"{tertiles_path} is missing; the lock cannot compare xai.yaml "
            "area_tertiles with the pilot's GT-area bounds"
        )
    try:
        tertiles = json.loads(tertiles_path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise LockError(f"{tertiles_path}: not valid JSON ({error})") from error
    bounds = tertiles.get("bounds") if isinstance(tertiles, dict) else None
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise LockError(
            f"{tertiles_path}: the pilot's area_tertiles bounds are not a two-value list"
        )
    if not _same([float(value) for value in values["area_tertiles"]], bounds):
        raise LockError(
            f"{path}: area_tertiles {values['area_tertiles']!r} differ from the pilot's "
            f"bounds {list(bounds)!r} (from {tertiles_path}); the tertile split must "
            "be the one measured on the development positives (protokol §9.7)"
        )

    record_path = path.parent / XAI_LOCK_RECORD_NAME
    payload = {
        "pilot_summary": str(summary_path),
        "pilot_summary_sha256": sha256_file(summary_path),
        "fd_plan": str(plan_file),
        "fd_plan_sha256": sha256_file(plan_file),
        "winner": str(plan["winner"]),
        "xai_yaml": str(path),
        "xai_yaml_sha256": sha256_file(path),
        "settings": dict(settings),
    }
    # Both targets are pre-checked, then the record is written before the settings are
    # locked: a refusal leaves no locked xai.yaml without its record, and a retry sees
    # an identical record (write_once_json is idempotent for equal content).
    if Path(str(path) + ".sha256").exists():
        require_locked(path)
    _record_target_conflict(record_path, payload)
    write_once_json(record_path, payload)
    digest = lock_file(path)
    if digest != payload["xai_yaml_sha256"]:
        raise LockError(
            f"{path}: the file changed while it was being locked; rerun `ptx3 xai lock`"
        )
    return digest


def selected_l_entry(values: Dict[str, Any], backbone: str) -> Any:
    """The ``l_candidates`` entry of ``backbone`` named by ``selected.l_option``.

    Only a preregistered candidate may be scored: ``selected.l_option`` is the frozen
    post-OOF choice from ``configs/xai.yaml``, so a plain layer name that was never
    listed is not a registered L method, even when the layer exists on the net
    (protokol §9.1, §9.7). The fusion mapping is matched by its ``"fusion"`` label.
    """
    candidates = values["l_candidates"].get(str(backbone))
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(
            f"l_candidates.{backbone} lists no L candidates; "
            "selected.l_option cannot name a registered L method"
        )
    parsed = [(parse_l_candidate(entry), entry) for entry in candidates]
    selected = values["selected"]["l_option"]
    for (label, _layers, _fusion), entry in parsed:
        if label == selected:
            return entry
    raise ValueError(
        f"selected.l_option {selected!r} is not one of the registered "
        f"l_candidates.{backbone} {[label for (label, _, _), _ in parsed]}; only a "
        "preregistered candidate may be scored"
    )


def _plan_for(
    fd_root: Path, plan_path: Optional[Any]
) -> Tuple[Dict[str, Any], Path]:
    """Read the locked ``fd_plan.json`` and return it with the file it came from."""
    path = (
        Path(plan_path)
        if plan_path is not None
        else fd_root.parent / "selection" / FD_PLAN_NAME
    )
    if not path.is_file():
        raise RuntimeError(
            f"{path} is missing; pass the locked `fd_plan.json` with `plan_path`"
        )
    require_locked(path)
    plan = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict):
        raise RuntimeError(f"{path}: the fd plan is not a JSON object")
    return plan, path


def _winner_record_sha256(plan: Dict[str, Any], plan_path: Path) -> str:
    """The CV-record digest the locked plan binds; a half-locked plan is rejected."""
    value = plan.get("winner_record_sha256")
    if not isinstance(value, str) or len(value.strip()) != 64:
        raise RuntimeError(
            f"{plan_path}: no valid winner_record_sha256; the plan does not bind the "
            "winner's CV record (rerun `ptx3 select final`)"
        )
    return value.strip().lower()


def _check_seed_winner_record(
    record: Dict[str, Any], record_path: Path, expected: str
) -> str:
    """The seed record must bind the same CV record as the locked plan.

    Same rule as ``predict._verify_fd_identity``: an FD record written before the
    field existed is a half-locked entry and is refused rather than trusted.
    """
    value = record.get("winner_record_sha256")
    if not isinstance(value, str) or len(value.strip()) != 64:
        raise RuntimeError(
            f"{record_path}: no valid winner_record_sha256; it does not bind the "
            "winner's CV record (retrain with the current `ptx3 fd`)"
        )
    actual = value.strip().lower()
    if actual != expected:
        raise RuntimeError(
            f"{record_path}: winner_record_sha256 ({actual}) does not match the locked "
            f"fd plan's ({expected}); the seed record does not bind the same CV record "
            "as the plan"
        )
    return actual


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
    require_locked(path)
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise RuntimeError(f"{path}: the fd record is not a JSON object")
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


def _require_xai_lock_record(
    config_path: Path,
    xai_digest: str,
    plan_file: Path,
    plan_digest: str,
    winner: str,
) -> Dict[str, Any]:
    """The ``xai_lock_record.json`` beside xai.yaml, bound to this plan and file."""
    record_path = config_path.parent / XAI_LOCK_RECORD_NAME
    if not record_path.is_file():
        raise RuntimeError(
            f"{record_path} is missing; {config_path.name} was locked without the "
            "record `ptx3 xai lock` writes (an old lock). Rerun `ptx3 xai lock "
            "--oof-dir <pilot>`; the final run refuses an unrecorded lock"
        )
    require_locked(record_path)
    payload = json.loads(record_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"{record_path}: the lock record is not a JSON object")
    if payload.get("xai_yaml_sha256") != xai_digest:
        raise RuntimeError(
            f"{record_path}: xai_yaml_sha256 does not match the locked "
            f"{config_path.name}; rerun `ptx3 xai lock`"
        )
    if payload.get("fd_plan_sha256") != plan_digest:
        raise RuntimeError(
            f"{record_path}: fd_plan_sha256 {payload.get('fd_plan_sha256')!r} does not "
            f"match the fd plan in use ({plan_digest}, {plan_file}); the xai.yaml lock "
            "was made for another plan (rerun `ptx3 xai lock --fd-plan <plan>`)"
        )
    if str(payload.get("winner")) != str(winner):
        raise RuntimeError(
            f"{record_path}: records winner {payload.get('winner')!r}, but the fd plan "
            f"winner is {winner!r}"
        )
    return payload


def _registered_xai_roots(analysis_plan: Optional[Any]) -> List[Path]:
    """XAI output roots the locked main plan registers, plus the default root.

    A plan is written from naming rules, so a saliency comparison's ``inputs.a/b`` is
    ``<root>/seed_<n>/<cohort>_<method>.csv`` and the root is two levels up. Reading
    the plan ties the smoke guard to the registered paths even when
    ``report plan --xai-root`` pointed somewhere other than ``outputs/xai_final``.
    """
    from ptx3.predict import default_lock_paths

    roots = {(pipeline_root() / REGISTERED_XAI_OUTPUT_DIR).resolve()}
    try:
        payload = json.loads(
            default_lock_paths(plan_path=analysis_plan)["plan"].read_text(
                encoding="utf-8"
            )
        )
    except (OSError, ValueError):
        return sorted(roots)
    families = payload.get("families") if isinstance(payload, dict) else None
    for family in families or []:
        if not isinstance(family, dict):
            continue
        for comparison in family.get("comparisons") or []:
            if (
                not isinstance(comparison, dict)
                or comparison.get("kind") != "saliency_paired"
            ):
                continue
            inputs = comparison.get("inputs")
            if not isinstance(inputs, dict):
                continue
            for side in ("a", "b"):
                value = inputs.get(side)
                if isinstance(value, str):
                    path = Path(value).expanduser()
                    if path.parent.name.startswith("seed_"):
                        roots.add(path.parent.parent.resolve())
    return sorted(roots)


def _require_smoke_out_dir(
    out_dir: Optional[Any], analysis_plan: Optional[Any]
) -> None:
    """``--no-faithfulness`` needs an explicit out_dir outside the registered roots."""
    roots = _registered_xai_roots(analysis_plan)
    registered = ", ".join(str(root) for root in roots)
    if out_dir is None:
        raise RuntimeError(
            "`--no-faithfulness` writes empty ROAD/deletion columns, so it is only "
            "allowed with an explicit --out-dir outside the registered XAI root(s) "
            f"({registered}); the default root holds the registered analysis inputs"
        )
    target = Path(out_dir).resolve()
    for root in roots:
        if target == root or root in target.parents:
            raise RuntimeError(
                f"`--no-faithfulness` may not write under the registered {root}; "
                "the registered CSVs are the analysis inputs (use an explicit out_dir "
                "outside it, or drop the flag)"
            )


def run_final_xai(
    fd_root: Any,
    seeds: Sequence[int],
    xai_lock: Any,
    cohorts: Sequence[str] = ("ptx498", "chexlocalize"),
    out_dir: Optional[Any] = None,
    plan_path: Optional[Any] = None,
    analysis_plan: Optional[Any] = None,
    datasets: Optional[Dict[str, Any]] = None,
    dev_masks: Optional[Sequence[np.ndarray]] = None,
    device: Optional[str] = None,
    faithfulness: bool = True,
) -> Dict[str, Any]:
    """Score the locked E3/E4 XAI cohorts with the one FD seed.

    Args:
        fd_root: ``runs/fd`` (the directory holding ``<winner>/seed_<s>/``).
        seeds: the one approved FD seed to score; it must be the locked plan's seed.
            Repeated values are deduplicated and anything but one distinct seed is
            refused (protokol §5.4).
        xai_lock: locked ``configs/xai.yaml`` (approved, every pilot field filled,
            carrying the ``xai_lock_record.json`` ``xai lock`` wrote).
        cohorts: locked explanation cohorts; ``ptx498`` and/or ``chexlocalize``.
        out_dir: output root; defaults to ``outputs/xai_final``.
        plan_path: locked ``fd_plan.json``; defaults to ``<fd_root>/../selection``.
            Its ``winner_record_sha256`` must equal the seed record's, and the xai
            lock record must bind the same file.
        analysis_plan: locked main analysis plan; defaults to
            ``runs/selection/analysis_plan.json`` (its ``_h`` sibling is checked too).
        datasets: cohort dataset overrides (tests), keyed by cohort name.
        dev_masks: development positive masks for the B gate; read from SIIM when
            omitted (all development positives, never fold-split).
        device: torch device for inference; defaults to cuda when available, else cpu.
        faithfulness: compute ROAD/deletion/insertion; off only for smoke runs with
            an explicit ``out_dir`` outside the XAI roots the locked analysis plan
            registers (plus ``outputs/xai_final``).

    Returns:
        A summary dict naming the per-seed artefacts and the identity verdicts.
    """
    fd_dir = Path(fd_root)
    config_path = Path(xai_lock)
    # Same common check as `predict`: no fd plan, cohort, mask or checkpoint is read
    # before the main analysis plan, its _h sibling and xai.yaml are locked
    # (protokol §13.2). Imported here because report.plans imports this module.
    from ptx3.predict import require_evaluation_locks

    require_evaluation_locks(plan_path=analysis_plan, xai_config=config_path)
    xai_digest = require_locked(config_path)
    if not faithfulness:
        _require_smoke_out_dir(out_dir, analysis_plan)
    values = xai_values(load_xai(config_path))
    # The final run's rule must be one geometry.to_gt_grid accepts; checked before the
    # plan, cohorts, masks or checkpoints are read so an unknown rule fails fast.
    rule = require_geometry_rule(
        (values["selected"] or {}).get("geometry"), f"{config_path}: selected.geometry"
    )
    plan, plan_file = _plan_for(fd_dir, plan_path)
    recipe = plan["recipe"]
    if recipe_sha256(recipe) != plan["recipe_sha256"]:
        raise RuntimeError(
            "the fd plan's embedded recipe does not match its recipe_sha256"
        )
    winner = str(plan["winner"])
    winner_record_sha256 = _winner_record_sha256(plan, plan_file)
    plan_digest = sha256_file(plan_file)
    _require_xai_lock_record(
        config_path, xai_digest, plan_file, plan_digest, winner
    )

    resolved_seeds = list(dict.fromkeys(int(seed) for seed in seeds))
    if not resolved_seeds:
        raise ValueError("at least one FD seed is required")
    if len(resolved_seeds) != 1:
        raise ValueError(
            f"seed selection {resolved_seeds}: the protocol fixes exactly one FD seed "
            "(protokol §5.4); `xai final` refuses a seed-averaged run"
        )
    plan_seeds = plan.get("seeds")
    if not isinstance(plan_seeds, (list, tuple)) or not plan_seeds:
        raise RuntimeError(
            f"{plan_file}: the locked fd plan records no approved FD seeds; "
            "`xai final` scores only the plan's seed"
        )
    approved_seeds = list(dict.fromkeys(int(seed) for seed in plan_seeds))
    if len(approved_seeds) != 1:
        raise RuntimeError(
            f"{plan_file}: the locked fd plan registers {len(approved_seeds)} FD seeds "
            f"{approved_seeds}; the protocol fixes exactly one (protokol §5.4)"
        )
    outside = [seed for seed in resolved_seeds if seed not in approved_seeds]
    if outside:
        raise RuntimeError(
            f"seed {outside[0] if len(outside) == 1 else outside} is not the locked "
            f"plan's approved seed {approved_seeds[0]} ({plan_file}); `xai final` "
            "scores only the plan's seed"
        )
    img_size = int(recipe["img_size"])
    resolved_device = resolve_device(device)

    thresholds = [float(value) for value in values["thresholds"]]
    cam_threshold = float(values["selected"]["cam_threshold"])
    if not any(abs(cam_threshold - value) <= 1e-9 for value in thresholds):
        raise RuntimeError(
            f"selected.cam_threshold {cam_threshold} is not one of the configured "
            f"thresholds {thresholds}; the registered comparison would match no row"
        )
    l_entry = selected_l_entry(values, str(recipe["backbone"]))
    l_label, l_layers, l_fusion = parse_l_candidate(l_entry)
    percentiles = [float(value) for value in values["road_percentiles"]]
    road_seed = int(values["road"]["seed"])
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

    root = (
        Path(out_dir)
        if out_dir is not None
        else pipeline_root() / "outputs" / "xai_final"
    )
    root.mkdir(parents=True, exist_ok=True)

    # The seed's record is locked and bound to the plan's CV record before anything is
    # written: a rerun must not replace the registered analysis inputs, and a bad
    # record must not leave a partly written seed directory.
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

    # The seed's record is locked and bound to the plan's CV record before the loop
    # writes, so a mismatching record leaves no outputs behind.
    records: Dict[int, Dict[str, Any]] = {}
    for seed in resolved_seeds:
        record_path = fd_dir / winner / "seed_{}".format(seed) / FD_RECORD_NAME
        record = _seed_record(fd_dir, winner, seed)
        _check_seed_winner_record(record, record_path, winner_record_sha256)
        if str(record.get("recipe_sha256")) != str(plan["recipe_sha256"]):
            raise RuntimeError(
                f"{record_path}: recipe sha256 {record.get('recipe_sha256')!r} is not "
                f"the plan's {plan['recipe_sha256']!r}; the seed was not trained from "
                "the locked winner recipe"
            )
        records[seed] = record

    seed_summaries: List[Dict[str, Any]] = []
    for seed in resolved_seeds:
        seed_dir = root / "seed_{}".format(seed)
        record = records[seed]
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
                    G0_METHOD: (g0_result.vis[0], "head_conv"),
                }
                if h_identity == "ok":
                    maps[H_METHOD] = (hirescam(net, x).vis[0], "head_conv")
                if l_fusion:
                    results = layercam(net, x, l_layers)
                    input_maps = [
                        map_on_input_grid(
                            result.vis[0], net, layer, img_size, rule
                        )
                        for result, layer in zip(results, l_layers)
                    ]
                    maps[L_METHOD] = (layercam_fusion(input_maps), None)
                else:
                    result = layercam(net, x, l_layers)[0]
                    maps[L_METHOD] = (result.vis[0], l_layers[0])

                for method, (cam, layer) in maps.items():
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
                            net,
                            x,
                            input_cam,
                            percentiles,
                            steps,
                            deletion_baseline,
                            road_seed,
                            image_id,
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
            "winner_record_sha256": winner_record_sha256,
            "xai_config": str(config_path),
            "xai_sha256": xai_digest,
            "plan": str(plan_file),
            "plan_sha256": plan_digest,
            "recipe_sha256": plan["recipe_sha256"],
            "h_identity": h_identity,
            "l_option": l_label,
            "geometry": rule,
            "thresholds": thresholds,
            "faithfulness": bool(faithfulness),
            "road_seed": road_seed,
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
        "xai_config": str(config_path),
        "xai_sha256": xai_digest,
        "plan": str(plan_file),
        "plan_sha256": plan_digest,
        "recipe_sha256": plan["recipe_sha256"],
        "winner_record_sha256": winner_record_sha256,
        "h_identity": {
            str(summary["seed"]): summary["h_identity"] for summary in seed_summaries
        },
        "seed_summaries": seed_summaries,
    }
