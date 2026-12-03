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

import functools
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from sharpness_matters.ptx.corrected.frozen import manifest_dir, sha256_file
from sharpness_matters.ptx.corrected.make_chexlocalize import (
    XAI_MANIFEST_NAME as CHEXLOCALIZE_XAI_MANIFEST,
)
from sharpness_matters.ptx.datasets.chexlocalize_dataset import CheXlocalizeDataset
from sharpness_matters.ptx.datasets.ptx498_dataset import (
    COHORT_MANIFEST_NAME as PTX498_COHORT_MANIFEST,
)

from ptx3.config import (
    FIXED_CAM_THRESHOLDS,
    load_xai,
    recipe_sha256,
    xai_lock_ready,
)
from ptx3.lock import LockError, lock_file, require_locked, write_once_json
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
from ptx3.xai.geometry import RULES
from ptx3.xai.faithfulness import (
    ATOM_PX,
    MIN_RANDOM_REPETITIONS,
    RANDOM_ROAD_REPETITIONS,
)
from ptx3.xai.localization import (
    ROW_COLUMNS,
    fixed_thresholds,
    overlap_summary,
    score_image,
)
from ptx3.xai.run_oof import (
    CURVE_INDEX_COLUMNS,
    MAP_INDEX_COLUMNS,
    TERTILES_JSON,
    XAI_COST_JSON,
    XAI_COST_SPEC,
    _NormalizedInputNet,
    _image_file,
    atomic_savez,
    atomic_write_frame,
    curve_meta,
    faithfulness_curves,
    frozen_manifest_sha256,
    map_index_row,
    selected_id_digest,
    map_on_gt_grid,
    map_on_input_grid,
    mean_mask_stream,
    measure_xai_cost,
    net_device,
    normalization_pair,
    publish_xai_cost,
    random_baseline,
    random_curve_arrays,
    raw_map_key,
    raw_map_meta,
    require_full_road_curve,
    resolve_device,
    run_xai_cost,
    select_xai_cost_subset,
    to_raw_input,
    utc_now,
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
E3_COHORT = "ptx498"
BASELINE_MODEL_NAME = "densenet"
BASELINE_IMG_SIZE = 512
BASELINE_FOLDS = 5
BASELINE_LAYER = "features.denseblock4"
# Stage 2 replays the baseline CAM by averaging folds on the input grid and a bilinear
# full-frame resize to the GT grid (`saliency_eval.resize_to_gt_grid`) -- the
# ``full_extent`` rule -- whatever the FD run's selected geometry is.
BASELINE_GEOMETRY = "full_extent"
BASELINE_STAGE = "baseline_cv_final"
BASELINE_DIR = "baseline_cv"
BASELINE_SUMMARY_JSON = "baseline_cv.json"
FAITHFULNESS_COLUMNS = [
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
    "road_seed",
]
EXTRA_COLUMNS = ["patient_id", "split"]

#: Frozen manifest file that defines each XAI cohort's ids and order.
_COHORT_MANIFESTS = {
    E3_COHORT: PTX498_COHORT_MANIFEST,
    # `_final_datasets` builds the final E4-XAI cohort from the XAI manifest with
    # masks, not from the classification-only `chexlocalize_cls.csv`.
    "chexlocalize": CHEXLOCALIZE_XAI_MANIFEST,
}


def cohort_manifest_sha256(cohort: str) -> Optional[str]:
    """Real SHA-256 of the cohort's frozen manifest, or ``None`` when it is absent.

    The XAI-cost subset order is derived from this digest. A missing manifest is
    recorded as missing; the ids are never hashed and passed off as a manifest hash.
    """
    name = _COHORT_MANIFESTS.get(str(cohort))
    return None if name is None else frozen_manifest_sha256(name)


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
    "atom_px",
    "random_repetitions",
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
    for key in ("atom_px", "random_repetitions"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise LockError(f"{source}: settings.{key} must be a positive integer")
    if settings["random_repetitions"] < 5:
        raise LockError(f"{source}: settings.random_repetitions must be at least 5")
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
    configured_thresholds = fixed_thresholds(values["thresholds"], f"{path}: thresholds")
    if not _same(
        sorted(configured_thresholds), sorted(float(value) for value in thresholds)
    ):
        raise LockError(
            f"{path}: thresholds {configured_thresholds} differ from the pilot's "
            f"{thresholds} (from {summary_path}); A7 fixes them at "
            f"{list(FIXED_CAM_THRESHOLDS)}, so the lock cannot freeze a different grid"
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
        ("atom_px", int(ATOM_PX), settings["atom_px"]),
        (
            "random_repetitions",
            int(MIN_RANDOM_REPETITIONS),
            settings["random_repetitions"],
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


def _checkpoint_snapshot(checkpoint: Path, expected_sha256: Optional[str]) -> Any:
    """One in-memory byte snapshot of a checkpoint, verified against its recorded hash.

    The bytes that are hashed are the very bytes handed to the loader, so a file swapped
    (even temporarily) around the load can never be labelled with the recorded SHA-256.
    """
    import hashlib
    import io

    data = Path(checkpoint).read_bytes()
    if expected_sha256 is not None:
        actual = hashlib.sha256(data).hexdigest()
        if actual != str(expected_sha256):
            raise RuntimeError(
                f"{checkpoint}: sha256 mismatch at load time: recorded "
                f"{expected_sha256}, loaded bytes hash to {actual}"
            )
    return io.BytesIO(data)


def _model_net(checkpoint: Path, device: str, expected_sha256: Optional[str] = None):
    model = PTXClassifier.load_from_checkpoint(
        _checkpoint_snapshot(checkpoint, expected_sha256),
        pretrained=False,
        map_location=device,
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


class _BaselineNet(torch.nn.Module):
    """Stage-2 baseline timm network under the name ``backbone`` the CAM hooks resolve.

    ``cams.g0`` addresses a layer as ``net.backbone.get_submodule(name)``; the baseline
    is the author's plain GAP + FC timm model, so the one layer G0 explains is a
    backbone layer (``BASELINE_LAYER``), not a Draelos ``head_conv``.
    """

    def __init__(self, backbone: torch.nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def _load_baseline_net(
    checkpoint: Path, device: str, expected_sha256: Optional[str] = None
) -> torch.nn.Module:
    """Rebuild one stage-2 baseline fold network from its Lightning checkpoint.

    ``CNNBinaryClassifier`` wraps ``timm.create_model(name, in_chans=1, num_classes=1)``
    as ``self.model``; loading the checkpoint through ``load_from_checkpoint`` would
    re-download ImageNet weights only to overwrite them, so the identical timm model is
    built without pretraining and the ``model.`` state is loaded strictly.
    """
    import timm

    payload = torch.load(
        _checkpoint_snapshot(checkpoint, expected_sha256), map_location=device
    )
    hyper = payload.get("hyper_parameters") or {}
    model_name = hyper.get("model_name")
    if not model_name:
        raise RuntimeError(
            f"{checkpoint}: the checkpoint records no model_name hyper-parameter; "
            "the baseline architecture cannot be established"
        )
    state = {
        key[len("model."):]: value
        for key, value in payload["state_dict"].items()
        if key.startswith("model.")
    }
    model = timm.create_model(
        str(model_name), pretrained=False, num_classes=1, in_chans=1
    )
    model.load_state_dict(state, strict=True)
    net = _BaselineNet(model).to(device)
    net.eval()
    return net


def _baseline_cv_record(baseline_cv_root: Any) -> Dict[str, Any]:
    """Verified stage-2 CV record of the corrected baseline B (five fold identities).

    The record is read byte-for-byte from ``<root>/densenet/densenet_512_logs``. A
    bundle trained on another machine stores that machine's absolute (e.g. Windows)
    checkpoint paths, so each fold's file is looked up at the recorded path only when it
    exists here and otherwise at the canonical bundle location
    ``<run dir>/checkpoints/fold_<k>/<recorded file name>``; only the recorded *file
    name* is reused, never its directories. Either way the file's SHA-256 must equal
    the recorded one. Exactly folds 0..4 are required (protokol §7.3).
    """
    from pathlib import PureWindowsPath

    run = (
        Path(baseline_cv_root)
        / BASELINE_MODEL_NAME
        / "{}_{}_logs".format(BASELINE_MODEL_NAME, BASELINE_IMG_SIZE)
    )
    record_path = run / "cv_record.json"
    if not record_path.is_file():
        raise RuntimeError(f"baseline cv record not found: {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    entries = record.get("folds")
    if not isinstance(entries, list) or [
        int(entry["fold"]) for entry in sorted(entries, key=lambda e: int(e["fold"]))
    ] != list(range(BASELINE_FOLDS)):
        raise RuntimeError(
            f"{record_path}: the baseline cv record must hold exactly the fold "
            f"indices 0..{BASELINE_FOLDS - 1}"
        )
    if int(record.get("k_folds", -1)) != BASELINE_FOLDS:
        raise RuntimeError(f"{record_path}: k_folds must be {BASELINE_FOLDS}")
    folds = []
    for entry in sorted(entries, key=lambda e: int(e["fold"])):
        fold = int(entry["fold"])
        recorded = str(entry["checkpoint_path"])
        name = PureWindowsPath(recorded).name
        candidates = [Path(recorded)] if "\\" not in recorded else []
        candidates.append(run / "checkpoints" / "fold_{}".format(fold) / name)
        checkpoint = next((path for path in candidates if path.is_file()), None)
        if checkpoint is None or not name:
            raise RuntimeError(
                f"fold {fold}: baseline checkpoint is missing; recorded "
                f"{recorded!r}, looked for {[str(path) for path in candidates]}"
            )
        actual = sha256_file(checkpoint)
        if actual != str(entry["sha256"]):
            raise RuntimeError(
                f"fold {fold}: sha256 mismatch for {checkpoint}: recorded "
                f"{entry['sha256']}, file has {actual}"
            )
        resolved = dict(entry)
        resolved["recorded_checkpoint_path"] = recorded
        resolved["checkpoint_path"] = str(checkpoint)
        folds.append(resolved)
    if len({entry["checkpoint_path"] for entry in folds}) != BASELINE_FOLDS or len(
        {str(entry["sha256"]) for entry in folds}
    ) != BASELINE_FOLDS:
        raise RuntimeError(
            f"{record_path}: the five fold checkpoints must be five distinct files with "
            "five distinct SHA-256 values (one checkpoint cannot stand for several folds)"
        )
    return {
        "record": record,
        "record_path": record_path,
        "record_sha256": sha256_file(record_path),
        "folds": folds,
    }


def _baseline_e3_dataset() -> Any:
    """E3 images exactly as B's own saliency evaluation reads them.

    The baseline was trained on stage 2's per-image min-max input, not on the FD
    recipe's transform, so its G0 must be computed from stage 2's default
    ``OODTestDataset`` pipeline at B's 512 input size.
    """
    from sharpness_matters.ptx.datasets.ptx498_dataset import OODTestDataset

    return OODTestDataset(img_size=BASELINE_IMG_SIZE)


def _write_baseline_g0(
    baseline: Dict[str, Any],
    dataset: Any,
    expected_ids: Sequence[str],
    out_root: Path,
    stage_root: Path,
    *,
    code_commit: str,
    device: str,
) -> Dict[str, Any]:
    """Write the five fold signed raw G0 maps of every E3 image (protokol §13.1, B4).

    One compressed ``.npz`` per image holds ``raw|G0|fold<k>`` (float32, ReLU öncesi,
    the layer's natural grid) for k = 0..4 and a ``meta`` JSON per key with the fold and
    that fold's checkpoint SHA-256. Fold averaging, per-image min-max and thresholds are
    stage-2 scoring and are never applied here. Returns the archive summary.
    """
    ids = [str(value) for value in dataset.image_ids]
    if sorted(ids) != sorted(str(value) for value in expected_ids):
        raise RuntimeError(
            "the baseline E3 loader and the FD E3 cohort do not hold the same images "
            f"({len(ids)} vs {len(expected_ids)})"
        )
    index_of = {image_id: position for position, image_id in enumerate(ids)}
    ordered = [str(value) for value in expected_ids]
    maps_dir = stage_root / "maps" / E3_COHORT
    img_size = int(baseline["record"]["img_size"])
    created = utc_now()
    files: Dict[str, str] = {}
    arrays_by_image: Dict[str, Dict[str, np.ndarray]] = {}
    meta_by_image: Dict[str, Dict[str, Dict[str, Any]]] = {}
    probs: Dict[Tuple[str, int], float] = {}
    for entry in baseline["folds"]:
        fold = int(entry["fold"])
        checkpoint = Path(entry["checkpoint_path"])
        net = _load_baseline_net(checkpoint, device, str(entry["sha256"]))
        for image_id in ordered:
            item = dataset[index_of[image_id]]
            x = _as_batch(item["data"]).to(net_device(net))
            with torch.no_grad():
                probs[(image_id, fold)] = float(
                    torch.sigmoid(net(x)).reshape(-1)[0].detach().cpu()
                )
            raw = np.asarray(g0(net, x, BASELINE_LAYER).raw[0], dtype=np.float32)
            key = "raw|G0|fold{}".format(fold)
            arrays_by_image.setdefault(image_id, {})[key] = raw
            meta_by_image.setdefault(image_id, {})[key] = raw_map_meta(
                "G0",
                BASELINE_LAYER,
                raw.shape,
                BASELINE_GEOMETRY,
                img_size,
                str(entry["sha256"]),
                fold,
                code_commit,
                None,
            )
        del net
    index_rows: List[Dict[str, Any]] = []
    for image_id in ordered:
        arrays = dict(arrays_by_image[image_id])
        meta = meta_by_image[image_id]
        arrays["meta"] = np.asarray(json.dumps(meta, sort_keys=True))
        path = _image_file(maps_dir, image_id)
        digest = atomic_savez(path, arrays)
        files[image_id] = str(out_root / path.relative_to(stage_root))
        for key, raw in arrays_by_image[image_id].items():
            entry_meta = meta[key]
            index_rows.append(
                map_index_row(
                    image_id=image_id,
                    cohort=E3_COHORT,
                    stage=BASELINE_STAGE,
                    fold=entry_meta["fold"],
                    method="G0",
                    layer=BASELINE_LAYER,
                    array=raw,
                    prob=probs[(image_id, int(entry_meta["fold"]))],
                    checkpoint_sha256=entry_meta["checkpoint_sha256"],
                    geometry=BASELINE_GEOMETRY,
                    img_size=img_size,
                    file=out_root / path.relative_to(stage_root),
                    file_sha256=digest,
                    created_utc=created,
                )
            )
    index_path = out_root / "maps_index_{}.csv".format(E3_COHORT)
    atomic_write_frame(
        pd.DataFrame(index_rows, columns=MAP_INDEX_COLUMNS),
        stage_root / index_path.name,
    )
    summary = {
        "cohort": E3_COHORT,
        "model_name": BASELINE_MODEL_NAME,
        "img_size": img_size,
        "target_layer": BASELINE_LAYER,
        "geometry": BASELINE_GEOMETRY,
        "cv_record": str(baseline["record_path"]),
        "cv_record_sha256": baseline["record_sha256"],
        "folds": [
            {
                "fold": int(entry["fold"]),
                "checkpoint": str(entry["checkpoint_path"]),
                "recorded_checkpoint_path": entry["recorded_checkpoint_path"],
                "checkpoint_sha256": str(entry["sha256"]),
            }
            for entry in baseline["folds"]
        ],
        "n_images": len(ordered),
        "n_map_files": len(files),
        "maps_index_csv": str(index_path),
        "code_commit": code_commit,
        "created_utc": created,
    }
    summary_path = stage_root / BASELINE_SUMMARY_JSON
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lock_file(summary_path)
    return summary


def _archive_baseline_g0(
    baseline: Dict[str, Any],
    dataset: Any,
    expected_ids: Sequence[str],
    out_root: Path,
    **options: Any,
) -> Dict[str, Any]:
    """Build the baseline archive in a staging directory and publish it atomically.

    The archive is complete only once ``baseline_cv.json`` exists under ``out_root``: a
    failure removes this invocation's own staging directory and publishes nothing, so a
    retry never meets write-once files carrying another run's timestamps. Staging
    directories left by killed runs are never touched.
    """
    import os
    import shutil

    import tempfile

    out_root.parent.mkdir(parents=True, exist_ok=True)
    # A directory this invocation alone owns: pre-existing staging paths (an earlier
    # killed run's) are left untouched and only our own is ever removed.
    stage_root = Path(
        tempfile.mkdtemp(prefix=out_root.name + ".staging-", dir=str(out_root.parent))
    )
    try:
        summary = _write_baseline_g0(
            baseline, dataset, expected_ids, out_root, stage_root, **options
        )
        os.replace(stage_root, out_root)
    except BaseException:
        shutil.rmtree(stage_root, ignore_errors=True)
        raise
    return summary


def _publish_mean_mask(path: Path, arrays: Dict[str, Any]) -> None:
    """Write the B-gate mean mask, or accept an identical locked earlier copy.

    The ``.npz`` bytes carry timestamps, so a retry after a failure that came later in
    the run cannot republish them byte-identically. A published copy is reused only when
    its lock hash verifies and its arrays and geometry equal this run's; anything else
    is refused and left untouched.
    """
    if not path.exists():
        atomic_savez(path, arrays)
        return
    sidecar_missing = not Path(str(path) + ".sha256").exists()
    if not sidecar_missing:
        require_locked(path)
    with np.load(path) as stored:
        same = (
            np.array_equal(stored["mean_mask"], arrays["mean_mask"])
            and int(stored["n_masks"]) == int(arrays["n_masks"])
        )
        old_meta = json.loads(str(stored["meta"]))
    new_meta = json.loads(str(arrays["meta"]))
    for key in ("stage", "geometry", "img_size"):
        same = same and old_meta.get(key) == new_meta.get(key)
    if not same:
        raise RuntimeError(
            f"{path}: a locked mean mask from another run differs from this run's; "
            "refusing to overwrite it (use a new out_dir)"
        )
    if sidecar_missing:
        # An interrupted publish left the data without its hash file. The content equals
        # this run's, so only the missing sidecar is written; the data is not touched.
        lock_file(path)


def _reuse_baseline_archive(
    baseline: Dict[str, Any],
    expected_ids: Sequence[str],
    out_root: Path,
    *,
    code_commit: str,
) -> Dict[str, Any]:
    """Validate an already published baseline-CV G0 archive against this run's inputs."""
    summary_path = out_root / BASELINE_SUMMARY_JSON
    require_locked(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_folds = [
        (int(entry["fold"]), str(entry["checkpoint_path"]), str(entry["sha256"]))
        for entry in baseline["folds"]
    ]
    stored_folds = [
        (int(entry["fold"]), str(entry["checkpoint"]), str(entry["checkpoint_sha256"]))
        for entry in summary.get("folds", [])
    ]
    checks = {
        "cohort": E3_COHORT,
        "model_name": BASELINE_MODEL_NAME,
        "img_size": int(baseline["record"]["img_size"]),
        "target_layer": BASELINE_LAYER,
        "geometry": BASELINE_GEOMETRY,
        "cv_record_sha256": baseline["record_sha256"],
        "code_commit": code_commit,
        "n_images": len(expected_ids),
    }
    wrong = [key for key, value in checks.items() if summary.get(key) != value]
    if stored_folds != expected_folds:
        wrong.append("folds")
    if wrong:
        raise RuntimeError(
            f"{summary_path}: the published baseline archive does not match this run "
            f"({wrong}); it was left untouched (use a new out_dir)"
        )
    index_path = out_root / "maps_index_{}.csv".format(E3_COHORT)
    require_locked(index_path)
    index = pd.read_csv(index_path, dtype={"image_id": str})
    if sorted(set(index["image_id"])) != sorted(str(value) for value in expected_ids) or len(
        index
    ) != len(expected_ids) * BASELINE_FOLDS:
        raise RuntimeError(f"{index_path}: the published index does not cover this E3 cohort")
    shas = {fold: sha for fold, _path, sha in expected_folds}
    maps_dir = out_root / "maps" / E3_COHORT
    for image_id in expected_ids:
        path = _image_file(maps_dir, str(image_id))
        require_locked(path)
        with np.load(path) as stored:
            meta = json.loads(str(stored["meta"]))
            for fold in range(BASELINE_FOLDS):
                key = "raw|G0|fold{}".format(fold)
                if key not in stored.files or meta[key]["checkpoint_sha256"] != shas[fold]:
                    raise RuntimeError(
                        f"{path}: {key} is missing or bound to another checkpoint"
                    )
    return summary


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


def _final_baseline_cost(
    baseline: Optional[Dict[str, Any]],
    baseline_data: Any,
    subset: Dict[str, Any],
    device: Any,
) -> Dict[str, Any]:
    """XAI cost of the corrected baseline-CV G0 map (best effort, never fatal).

    The cost table lists the baseline cam next to G0/H/L. Its G0 is explained on stage
    2's own 512 pipeline, so the subset ids are matched against the baseline dataset
    and fold 0's checkpoint stands for the five-fold archive (the archive itself still
    computes every fold). Any failure is recorded, never raised into the run.
    """
    if baseline is None or baseline_data is None:
        return {
            "status": "not_measured",
            "reason": "no corrected baseline-CV model in this run",
        }
    try:
        baseline_ids = [str(value) for value in baseline_data.image_ids]
        index = {image_id: position for position, image_id in enumerate(baseline_ids)}
        present = [
            image_id for image_id in subset["image_ids"] if image_id in index
        ]
        missing = [
            image_id for image_id in subset["image_ids"] if image_id not in index
        ]
        if not present:
            return {
                "status": "not_measured",
                "reason": (
                    "no subset image id is present in the baseline dataset; "
                    f"{len(missing)} id(s) unmatched"
                ),
            }
        baseline_subset = dict(subset)
        baseline_subset["image_ids"] = present
        baseline_subset["n"] = len(present)
        baseline_subset["id_digest"] = selected_id_digest(present)
        samples = [
            (image_id, _as_batch(baseline_data[index[image_id]]["data"]))
            for image_id in present
        ]
        fold = baseline["folds"][0]
        net = _load_baseline_net(
            Path(fold["checkpoint_path"]), device, str(fold["sha256"])
        )
        record = measure_xai_cost(
            {"baseline_g0": lambda _image_id, x: g0(net, x, BASELINE_LAYER)},
            samples,
            device,
            subset=baseline_subset,
            plain_inference=lambda _image_id, x: net(x),
            resident_models=1,
        )
        record.update(
            {
                "model": "corrected baseline B",
                "fold": int(fold["fold"]),
                "checkpoint_sha256": str(fold["sha256"]),
                "missing_ids": missing,
                "note": (
                    "fold 0 stands for the baseline's G0 map; the B4 archive still "
                    "computes all five folds"
                ),
            }
        )
        return record
    except Exception as exc:
        return {"status": "failed", "error": "{}: {}".format(type(exc).__name__, exc)}


def _run_final_xai(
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
    baseline_cv_root: Optional[Any] = None,
    baseline_dataset: Optional[Any] = None,
    _guards: Optional[List[Any]] = None,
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
        baseline_cv_root: stage-2 checkpoint root of the corrected baseline B (the
            directory holding ``densenet/densenet_512_logs/cv_record.json``). With E3
            (``ptx498``) in a registered run it is required: the five fold checkpoints
            and their SHA-256 come from that verified record and the five signed raw G0
            maps of every E3 image are archived under ``<out_dir>/baseline_cv``
            (protokol §13.1, B4). Smoke runs may omit it.
        baseline_dataset: E3 dataset as B reads it (tests); defaults to stage 2's
            ``OODTestDataset`` at 512.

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
    # Lesion-size groups use the locked pilot bounds (the ones the OOF run wrote to
    # area_tertiles.json and the lock compared against xai.yaml), never a
    # recomputation from the E3/E4 cohort masks (M §15.9, protokol §11.3).
    area_bounds = values.get("area_tertiles")
    if not isinstance(area_bounds, (list, tuple)) or len(area_bounds) != 2:
        raise RuntimeError(
            f"{config_path}: area_tertiles must hold the pilot's two locked GT-area "
            f"bounds, got {area_bounds!r}"
        )
    area_bounds = [float(value) for value in area_bounds]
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

    thresholds = fixed_thresholds(values["thresholds"], f"{config_path}: thresholds")
    l_entry = selected_l_entry(values, str(recipe["backbone"]))
    l_label, l_layers, l_fusion = parse_l_candidate(l_entry)
    percentiles = require_full_road_curve(values["road_percentiles"])
    normalization_mean, normalization_std = normalization_pair(recipe)
    code_commit, _code_dirty = git_commit(pipeline_root())
    road_seed = int(values["road"]["seed"])
    steps = int(values["deletion"]["steps"])
    deletion_baseline = str(values["deletion"]["baseline"])
    rtol = float(values["identity_rtol"])

    overrides = datasets or {}
    if not list(cohorts):
        raise ValueError("at least one XAI cohort is required")
    cohort_datasets = _final_datasets(recipe, cohorts, overrides)
    # protokol §13.1/B4: E3 keeps the five baseline-CV fold G0 arrays. The source is B's
    # own stage-2 CV record (fold identities + checkpoint SHA-256, verified against the
    # files); nothing is guessed, so a registered run without it is refused before any
    # cohort, mask or checkpoint is read. Only smoke runs may omit it.
    baseline = None
    baseline_data = None
    if E3_COHORT in cohorts and (faithfulness or baseline_cv_root is not None):
        if baseline_cv_root is None:
            raise ValueError(
                "E3 (ptx498) needs the corrected baseline-CV G0 archive (protokol "
                "§13.1); pass baseline_cv_root, the stage-2 checkpoint root holding "
                f"{BASELINE_MODEL_NAME}/{BASELINE_MODEL_NAME}_{BASELINE_IMG_SIZE}_logs/"
                "cv_record.json"
            )
        baseline = _baseline_cv_record(baseline_cv_root)
        baseline_data = (
            baseline_dataset if baseline_dataset is not None else _baseline_e3_dataset()
        )
    if dev_masks is None:
        dev_masks = _dev_positive_masks(recipe)
    mask_count = 0

    def _counted_masks() -> Iterable[np.ndarray]:
        nonlocal mask_count
        for mask in dev_masks:
            mask_count += 1
            yield mask

    baseline_map = mean_mask_stream(_counted_masks())

    root = (
        Path(out_dir)
        if out_dir is not None
        else pipeline_root() / "outputs" / "xai_final"
    )
    root.mkdir(parents=True, exist_ok=True)
    _acquire_run_guard(root, _guards)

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

    # A seed directory without its summary is an earlier run that failed part-way. Its
    # files are locked and carry that run's timestamps, so they can be neither reused
    # nor overwritten, and they are not user data this run may rename or delete.
    for seed in resolved_seeds:
        stale = root / "seed_{}".format(seed)
        if stale.exists() and not (stale / SUMMARY_JSON).exists():
            raise RuntimeError(
                f"{stale} holds partial outputs of an earlier run that did not finish; "
                "this run does not delete or rename them. Move that directory aside "
                "yourself or rerun under a new out_dir"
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


    baseline_summary = None
    if baseline is not None:
        # B4 / protokol §13.1: E3's five baseline-CV fold G0 arrays are archived once per
        # run (they do not depend on the FD seed), before any FD output is published, so a failure leaves a clean retry.
        if (root / BASELINE_DIR / BASELINE_SUMMARY_JSON).exists():
            # An earlier run published the archive and then failed before its seed
            # summary: reuse it only if every locked hash and provenance field matches
            # this run's inputs; it is never overwritten or deleted.
            baseline_summary = _reuse_baseline_archive(
                baseline,
                [str(value) for value in cohort_datasets[E3_COHORT].image_ids],
                root / BASELINE_DIR,
                code_commit=code_commit,
            )
        else:
            baseline_summary = _archive_baseline_g0(
                baseline,
                baseline_data,
                [str(value) for value in cohort_datasets[E3_COHORT].image_ids],
                root / BASELINE_DIR,
                code_commit=code_commit,
                device=resolved_device,
            )

    # The B-gate baseline is the all-development-positives mean and is identical for
    # every image/seed; B4 keeps it as a derived GT-grid reference, not a CAM slot.
    _publish_mean_mask(
        root / "baselines" / "mean_mask.npz",
        {
            "mean_mask": np.asarray(baseline_map, dtype=np.float32),
            "n_masks": np.asarray(mask_count, dtype=np.int64),
            "meta": np.asarray(
                json.dumps(
                    {
                        "stage": "xai_final",
                        "geometry": "full_extent",
                        "img_size": img_size,
                        "created_utc": utc_now(),
                    },
                    sort_keys=True,
                )
            ),
        },
    )

    seed_summaries: List[Dict[str, Any]] = []
    for seed in resolved_seeds:
        seed_dir = root / "seed_{}".format(seed)
        record = records[seed]
        tau = float(record["tau"])
        checkpoint = Path(record["checkpoint_path"])
        seed_dir.mkdir(parents=True, exist_ok=True)
        net = _model_net(
            checkpoint, resolved_device, str(record["checkpoint_sha256"])
        )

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
        bootstrap_seed = int(values["bootstrap"]["seed"])
        for cohort_name in cohorts:
            dataset = cohort_datasets[cohort_name]
            image_ids = [str(value) for value in dataset.image_ids]
            rows_by_method: Dict[str, List[Dict[str, Any]]] = {}
            map_index_rows: List[Dict[str, Any]] = []
            curve_index_rows: List[Dict[str, Any]] = []
            divergence_rows: List[Dict[str, Any]] = []
            maps_dir = seed_dir / "maps" / cohort_name
            curves_dir = seed_dir / "curves" / cohort_name
            curve_files = 0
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
                # Model-space x for CAMs/probability; raw [0, 1] for perturbation with
                # the declared normalisation re-applied inside the model forward only.
                x = _as_batch(item["data"]).to(net_device(net))
                probability = float(
                    torch.sigmoid(net(x)).reshape(-1)[0].detach().cpu()
                )

                g0_result = g0(net, x)
                maps: Dict[str, Dict[str, Any]] = {
                    G0_METHOD: {
                        "vis": g0_result.vis[0],
                        "raw": g0_result.raw[0],
                        "layer": "head_conv",
                        "fusion_inputs": None,
                    },
                }
                if h_identity == "ok":
                    h_result = hirescam(net, x)
                    maps[H_METHOD] = {
                        "vis": h_result.vis[0],
                        "raw": h_result.raw[0],
                        "layer": "head_conv",
                        "fusion_inputs": None,
                    }
                    pearson = float(
                        np.asarray(divergence(g0_result.raw, h_result.raw)).reshape(-1)[0]
                    )
                    divergence_rows.append(
                        {
                            "image_id": image_id,
                            "g0_h_pearson": pearson,
                            "status": str(classify_divergence(np.array([pearson]))[0]),
                        }
                    )
                if l_fusion:
                    results = layercam(net, x, l_layers)
                    input_maps = [
                        map_on_input_grid(
                            result.vis[0], net, layer, img_size, rule
                        )
                        for result, layer in zip(results, l_layers)
                    ]
                    maps[L_METHOD] = {
                        "vis": layercam_fusion(input_maps),
                        "raw": None,
                        "layer": None,
                        "fusion_inputs": [
                            {"layer": layer, "raw": result.raw[0]}
                            for layer, result in zip(l_layers, results)
                        ],
                    }
                else:
                    result = layercam(net, x, l_layers)[0]
                    maps[L_METHOD] = {
                        "vis": result.vis[0],
                        "raw": result.raw[0],
                        "layer": l_layers[0],
                        "fusion_inputs": None,
                    }

                if faithfulness:
                    x_raw = to_raw_input(x, normalization_mean, normalization_std)
                    perturbation_net = _NormalizedInputNet(
                        net, normalization_mean, normalization_std
                    )
                    random_curves = random_baseline(
                        perturbation_net, x_raw, steps, deletion_baseline, road_seed,
                        image_id,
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
                        entry["vis"], net, entry["layer"], gt_shape, img_size, rule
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
                        area_bounds=area_bounds,
                    )
                    scores: Dict[str, float] = {}
                    if faithfulness:
                        input_cam = map_on_input_grid(
                            entry["vis"], net, entry["layer"], img_size, rule
                        )
                        scores, arrays = faithfulness_curves(
                            perturbation_net,
                            x_raw,
                            input_cam,
                            steps,
                            deletion_baseline,
                            road_seed,
                            image_id,
                        )
                        for suffix, array in arrays.items():
                            curves_arrays["{}|{}".format(method, suffix)] = np.asarray(
                                array, dtype=np.float64
                            )
                        scores["road_seed"] = road_seed
                        scores["random_deletion_auc"] = random_deletion_auc
                        scores["random_insertion_auc"] = random_insertion_auc
                        scores["random_road_morf"] = random_road_morf
                        scores["random_road_lerf"] = random_road_lerf
                        scores["random_road_morf_full"] = random_road_morf_full
                        scores["random_road_lerf_full"] = random_road_lerf_full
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
                    area_bounds=area_bounds,
                )
                for row in rows:
                    if item.get("pid") is not None:
                        row["patient_id"] = str(item["pid"])
                    if "split" in item:
                        row["split"] = str(item["split"])
                    rows_by_method.setdefault(BASELINE_METHOD, []).append(row)

                raw_arrays: Dict[str, np.ndarray] = {}
                raw_meta: Dict[str, Dict[str, Any]] = {}
                display = {G0_METHOD: "G0", H_METHOD: "H", L_METHOD: "L"}
                for method, entry in maps.items():
                    if entry["fusion_inputs"] is None:
                        key = raw_map_key(method, entry["layer"], False)
                        raw = np.asarray(entry["raw"], dtype=np.float32)
                        raw_arrays[key] = raw
                        raw_meta[key] = raw_map_meta(
                            display.get(method, method),
                            entry["layer"],
                            raw.shape,
                            rule,
                            img_size,
                            str(record["checkpoint_sha256"]),
                            None,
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
                                img_size,
                                str(record["checkpoint_sha256"]),
                                None,
                                code_commit,
                                l_layers,
                            )
                map_path = _image_file(maps_dir, image_id)
                created = utc_now()
                raw_arrays["meta"] = np.asarray(json.dumps(raw_meta, sort_keys=True))
                digest = atomic_savez(map_path, raw_arrays)
                for key, raw in raw_arrays.items():
                    if key == "meta":
                        continue
                    meta = raw_meta[key]
                    map_index_rows.append(
                        map_index_row(
                            image_id=image_id,
                            cohort=cohort_name,
                            stage="xai_final",
                            fold=None,
                            method=meta["method"],
                            layer=meta["target_layer"],
                            array=raw,
                            prob=probability,
                            checkpoint_sha256=meta["checkpoint_sha256"],
                            geometry=rule,
                            img_size=img_size,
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
                                cohort=cohort_name,
                                stage="xai_final",
                                fold=None,
                                bootstrap_seed=bootstrap_seed,
                                model_seed=seed,
                                road_seed=road_seed,
                                road_percentiles=percentiles,
                                steps=steps,
                                baseline=deletion_baseline,
                                geometry=rule,
                                img_size=img_size,
                                checkpoint_sha256=str(record["checkpoint_sha256"]),
                                settings={
                                    "road_seed": road_seed,
                                    "road_percentiles": percentiles,
                                    "deletion_steps": steps,
                                    "deletion_baseline": deletion_baseline,
                                    "atom_px": ATOM_PX,
                                    "random_repetitions": MIN_RANDOM_REPETITIONS,
                                    "random_road_repetitions": int(
                                        RANDOM_ROAD_REPETITIONS
                                    ),
                                    "bootstrap": {
                                        "n": int(values["bootstrap"]["n"]),
                                        "seed": bootstrap_seed,
                                    },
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
                            "cohort": cohort_name,
                            "stage": "xai_final",
                            "fold": None,
                            "seed": bootstrap_seed,
                            "model_seed": seed,
                            "road_seed": road_seed,
                            "file": str(curve_path),
                            "file_sha256": curve_digest,
                            "created_utc": created,
                        }
                    )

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
            maps_index_path = seed_dir / "maps_index_{}.csv".format(cohort_name)
            atomic_write_frame(
                pd.DataFrame(map_index_rows, columns=MAP_INDEX_COLUMNS),
                maps_index_path,
            )
            curve_index_path = None
            if faithfulness:
                curve_index_path = seed_dir / "curves_index_{}.csv".format(cohort_name)
                atomic_write_frame(
                    pd.DataFrame(curve_index_rows, columns=CURVE_INDEX_COLUMNS),
                    curve_index_path,
                )
            # B1/§9.5: applicability is recomputed mechanically for every
            # (checkpoint, cohort); a failed identity is "sınanmadı", never a verdict.
            divergence_path = None
            if h_identity == "ok":
                divergence_path = seed_dir / "{}_divergence.csv".format(cohort_name)
                atomic_write_frame(
                    pd.DataFrame(
                        divergence_rows, columns=["image_id", "g0_h_pearson", "status"]
                    ),
                    divergence_path,
                )
                divergence_report = divergence_summary(
                    np.array(
                        [row["g0_h_pearson"] for row in divergence_rows],
                        dtype=np.float64,
                    )
                )
            else:
                divergence_report = {"status": "sınanmadı"}
            cohort_summaries[cohort_name] = {
                "divergence": divergence_report,
                "divergence_csv": (
                    str(divergence_path) if divergence_path is not None else None
                ),
                "n_images": len(image_ids),
                "methods": written,
                "overlap": overlap_summary(
                    [row for rows in rows_by_method.values() for row in rows],
                    thresholds,
                ),
                "maps_index_csv": str(maps_index_path),
                "curves_index_csv": (
                    str(curve_index_path) if curve_index_path is not None else None
                ),
                "n_map_files": len(image_ids),
                "n_curve_files": curve_files,
            }

        # XAI cost (P §11.3, M §15.12, M §16 #9, B6): every scientific artefact of the
        # seed is on disk before this runs; it is measured under fork_rng and can never
        # fail the run. Only a full (faithfulness) run measures it; smoke runs record
        # the skip, exactly like `faithfulness=False` itself is gated.
        cost_path = seed_dir / XAI_COST_JSON
        cost_digest: Optional[str] = None
        cost_write_error: Optional[str] = None
        if not faithfulness:
            cost_payload: Optional[Dict[str, Any]] = {
                "status": "skipped",
                "reason": (
                    "smoke run (faithfulness=False); XAI cost is measured only in full "
                    "runs"
                ),
                "protocol": {"spec": XAI_COST_SPEC},
            }
        else:
            cost_cohort = (
                E3_COHORT if E3_COHORT in cohorts else str(list(cohorts)[0])
            )
            cost_dataset = cohort_datasets[cost_cohort]

            def _measure_final_cost() -> Dict[str, Any]:
                subset = select_xai_cost_subset(
                    [str(value) for value in cost_dataset.image_ids],
                    manifest_sha256=cohort_manifest_sha256(cost_cohort),
                )
                cost_index = {
                    str(cost_dataset.image_ids[position]): position
                    for position in range(len(cost_dataset))
                }
                cost_samples = [
                    (
                        image_id,
                        _as_batch(cost_dataset[cost_index[image_id]]["data"]),
                    )
                    for image_id in subset["image_ids"]
                ]

                def _explain_l(_image_id: str, x: torch.Tensor) -> Any:
                    results = layercam(net, x, l_layers)
                    if l_fusion:
                        input_maps = [
                            map_on_input_grid(result.vis[0], net, layer, img_size, rule)
                            for result, layer in zip(results, l_layers)
                        ]
                        return layercam_fusion(input_maps)
                    return results[0]

                methods: Dict[str, Callable[[str, torch.Tensor], Any]] = {
                    G0_METHOD: lambda _image_id, x: g0(net, x),
                }
                if h_identity == "ok":
                    methods[H_METHOD] = lambda _image_id, x: hirescam(net, x)
                methods[L_METHOD] = _explain_l
                record = measure_xai_cost(
                    methods,
                    cost_samples,
                    resolved_device,
                    subset=subset,
                    plain_inference=lambda _image_id, x: net(x),
                    resident_models=1,
                )
                record["cohort"] = cost_cohort
                record["seed"] = seed
                if h_identity != "ok":
                    record["methods"][H_METHOD] = {
                        "status": "not_tested",
                        "method": H_METHOD,
                        "reason": (
                            "HiResCAM identity failed for this seed (protokol §9.5); "
                            "no H map is produced, so it has no measured cost"
                        ),
                    }
                record["methods"]["mean_mask"] = {
                    "status": "not_measured",
                    "method": "mean_mask",
                    "reason": (
                        "the B-gate mean-mask baseline is a stored reference map, not a "
                        "model explanation: it has no forward/backward to time"
                    ),
                }
                record["baseline_cv"] = _final_baseline_cost(
                    baseline,
                    baseline_data,
                    subset,
                    resolved_device,
                )
                return record

            cost_payload = run_xai_cost(_measure_final_cost, resolved_device)
            try:
                cost_digest = publish_xai_cost(cost_path, cost_payload)
            except Exception as exc:  # recording the failure must not fail the run
                cost_write_error = "{}: {}".format(type(exc).__name__, exc)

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
            "atom_px": int(ATOM_PX),
            "random_repetitions": int(MIN_RANDOM_REPETITIONS),
            "margins": dict(values["margins"]),
            "cohorts": cohort_summaries,
            "outputs": {
                "xai_cost_json": str(cost_path) if cost_digest is not None else None,
                "xai_cost_sha256": cost_digest,
                "xai_cost_status": (cost_payload or {}).get("status"),
                "xai_cost_write_error": cost_write_error,
            },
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
        "baseline_cv": baseline_summary,
    }


_RUN_LOCK_NAME = ".xai_final.lock"


def _acquire_run_guard(root: Path, guards: Optional[List[Any]]) -> None:
    """Exclusive non-blocking lock on one output root for the whole run.

    Two runs on the same root would each build staging directories and publish the same
    write-once artefacts; the second one fails immediately instead, touching nothing of
    the first. The lock file is a permanent sibling and is never deleted.
    """
    import fcntl

    handle = open(root / _RUN_LOCK_NAME, "a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError(
            f"{root} is being written by another `xai final` run; wait for it or use a "
            "different out_dir"
        )
    if guards is not None:
        guards.append(handle)


@functools.wraps(_run_final_xai)
def run_final_xai(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    guards: List[Any] = []
    try:
        return _run_final_xai(*args, _guards=guards, **kwargs)
    finally:
        for handle in guards:
            handle.close()
