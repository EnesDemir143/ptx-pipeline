"""Stage-2 ``analysis`` plans from naming rules alone (protokol §5.5, §9.7).

A plan is a **pre-registration**: it is written and locked by stage 2 *before* the
prediction and XAI outputs exist, so nothing here reads those outputs. Every input path
is derived from a naming rule plus the locked `fd_plan.json` (winner) and the locked
`xai.yaml` (selected L / blur width / cam threshold):

- classification B side: ``<baseline_dir>/<cohort>pred_densenet_512_ids.csv``;
- classification FD side: ``<fd_pred_root>/<run_id>/<cohort>pred_<run_id>_512_ids.csv``
  with ``run_id = run_id_template.format(winner=..., seed=...)``;
- XAI: ``<xai_root>/seed_<seed>/<cohort>_<method>.csv``.

Two files are produced because a seed whose HiResCAM identity check fails cannot produce
an ``<cohort>_hirescam.csv``; keeping the H-vs-G0 faithfulness families in their own
plan means such a failure blocks only that plan (reported as H4-H not tested), never the
classification or localization families.

Families (one comparison per seed, except the faithfulness family which carries one
comparison per seed and metric):

- ``e1_classification`` (holdout), ``e2_classification`` (VinDr test),
  ``e2wide_main`` (``label``) and ``e2wide_sensitivity`` (``label_any``) on the wide
  VinDr cohort, ``e4_classification`` (CheXlocalize, patient unit);
- XAI localization: L vs G0 and L vs the selected ``G0_blur`` on PTX-498 (image unit,
  ``p_method: approx``) and CheXlocalize (patient unit, ``permutation``, frozen patient
  map ``manifests/chexlocalize_xai.csv``);
- XAI faithfulness (second file): HiResCAM vs G0, ROAD MoRF and deletion AUC.

``b - a`` is the registered direction, so ``a`` is the baseline (B, G0) and ``b`` the FD
seed / the compared method. Both plans are checked with stage 2's ``validate_plan``
before they are written. Neither is locked here: locking is the separate human step
``python -m sharpness_matters.ptx.corrected.analysis lock <plan>``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sharpness_matters.ptx.corrected.analysis import validate_plan
from sharpness_matters.ptx.corrected.frozen import manifest_dir

from ptx3.config import load_xai
from ptx3.lock import require_locked
from ptx3.provenance import pipeline_root
from ptx3.xai.run_oof import blur_method_name

PLAN_VERSION = 1
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42
ALPHA = 0.05
CORRECTION = "bh"
PAIRED_DIFFERENCE = "b - a"
BASELINE_RUN_ID = "densenet"
DEFAULT_RUN_ID_TEMPLATE = "fd_{winner}_seed{seed}"
HIRESCAM_PLAN_SUFFIX = "_h"
CHEXLOCALIZE_CLS_MANIFEST = "chexlocalize_cls.csv"
CHEXLOCALIZE_XAI_MANIFEST = "chexlocalize_xai.csv"
G0_METHOD = "g0"
H_METHOD = "hirescam"
L_METHOD = "l"
G0_BLUR_METHOD = "g0_blur"

# (family name, cohort, label column, uncertainty unit)
CLASSIFICATION_FAMILIES: Tuple[Tuple[str, str, str, str], ...] = (
    ("e1_classification", "holdout", "label", "image"),
    ("e2_classification", "vindr_test", "label", "image"),
    ("e2wide_main", "vindr_wide", "label", "image"),
    ("e2wide_sensitivity", "vindr_wide", "label_any", "image"),
    ("e4_classification", "chexlocalize", "label", "patient"),
)

# (family suffix, metric column, side a method, side b method)
LOCALIZATION_PAIRS: Tuple[Tuple[str, str, str, str], ...] = (
    ("l_vs_g0_auprc", "pixel_auprc", G0_METHOD, L_METHOD),
    ("l_vs_g0blur_auprc", "pixel_auprc", G0_BLUR_METHOD, L_METHOD),
)

# (family suffix, metric columns, side a method, side b method) -- second plan file
FAITHFULNESS_PAIRS: Tuple[Tuple[str, Tuple[str, ...], str, str], ...] = (
    ("h_vs_g0_faithfulness", ("road_morf", "deletion_auc"), G0_METHOD, H_METHOD),
)

# cohort -> (p_method, uncertainty unit, patient manifest name or None)
SALIENCY_COHORTS: Dict[str, Tuple[str, str, Optional[str]]] = {
    "ptx498": ("approx", "image", None),
    "chexlocalize": ("permutation", "patient", CHEXLOCALIZE_XAI_MANIFEST),
}


# --------------------------------------------------------------------------- naming


def format_run_id(template: str, winner: str, seed: int) -> str:
    """`run_id` of one FD seed's prediction run, from the registered template."""
    text = str(template)
    if "{seed}" not in text:
        raise ValueError(
            f"run_id_template {template!r} must contain {{seed}} so each seed's "
            "predictions live in their own directory"
        )
    try:
        run_id = text.format(winner=str(winner), seed=int(seed))
    except (KeyError, IndexError, ValueError) as error:
        raise ValueError(
            f"run_id_template {template!r} is not formattable with "
            "winner/seed: " + str(error)
        ) from error
    if not run_id or Path(run_id).name != run_id:
        raise ValueError(
            f"run_id_template {template!r} produced {run_id!r}, which is not a single "
            "path component"
        )
    return run_id


def prediction_csv(directory: Any, cohort: str, run_id: str, img_size: int = 512) -> str:
    """`<directory>/<run_id>/<cohort>pred_<run_id>_<img_size>_ids.csv` (stage-2 naming)."""
    path = Path(directory) / str(run_id) / "{}pred_{}_{}_ids.csv".format(
        cohort, run_id, int(img_size)
    )
    return str(path.expanduser().resolve())


def baseline_csv(baseline_dir: Any, cohort: str, img_size: int = 512) -> str:
    """The B (stage-2 baseline) prediction CSV of one cohort, already in its run dir."""
    path = Path(baseline_dir) / "{}pred_{}_{}_ids.csv".format(
        cohort, BASELINE_RUN_ID, int(img_size)
    )
    return str(path.expanduser().resolve())


def xai_csv(xai_root: Any, seed: int, cohort: str, stem: str) -> str:
    """`<xai_root>/seed_<seed>/<cohort>_<stem>.csv` (written by `run_final_xai`)."""
    path = Path(xai_root) / "seed_{}".format(int(seed)) / "{}_{}.csv".format(
        cohort, stem
    )
    return str(path.expanduser().resolve())


def h_plan_path(out: Any) -> Path:
    """Path of the HiResCAM-vs-G0 faithfulness plan (second file)."""
    path = Path(out)
    return path.with_name(path.stem + HIRESCAM_PLAN_SUFFIX + path.suffix)


def _bootstrap() -> Dict[str, int]:
    return {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED}


def _locked_fd_plan(plan_path: Optional[Any]) -> Tuple[Path, Dict[str, Any]]:
    """The locked `fd_plan.json` and its payload (winner and approved seeds)."""
    path = (
        Path(plan_path)
        if plan_path is not None
        else pipeline_root() / "runs" / "selection" / "fd_plan.json"
    )
    require_locked(path)
    plan = json.loads(path.read_text(encoding="utf-8"))
    if not plan.get("winner"):
        raise ValueError(f"{path}: the locked plan names no winner")
    return path, plan


def _locked_xai(xai_config: Optional[Any]) -> Tuple[Path, Dict[str, Any]]:
    """The locked `xai.yaml` and the selected post-pilot values the plan registers."""
    path = (
        Path(xai_config)
        if xai_config is not None
        else pipeline_root() / "configs" / "xai.yaml"
    )
    require_locked(path)
    values = load_xai(path).to_dict()
    selected = values["selected"]
    if not isinstance(selected, dict):
        raise ValueError(
            f"{path}: selected is null; the OOF pilot's selection must be approved and "
            "locked before a plan can register its cam threshold and blur width"
        )
    for key in ("cam_threshold", "blur_sigma_px", "l_option"):
        if selected.get(key) is None:
            raise ValueError(f"{path}: selected.{key} is null")
    return path, values


# --------------------------------------------------------------------- comparisons


def _classification_payload(
    family: str,
    cohort: str,
    label_column: str,
    uncertainty_unit: str,
    seed: int,
    side_a: str,
    side_b: str,
    patient_manifest: Optional[Path],
) -> Dict[str, Any]:
    inputs: Dict[str, Any] = {
        "a": side_a,
        "b": side_b,
        "prob_column_a": "prob",
        "prob_column_b": "prob",
        "label_column": label_column,
    }
    if uncertainty_unit == "patient":
        inputs["patient_manifest"] = str(patient_manifest)
    return {
        "id": "{}_{}".format(family, _seed_token(seed)),
        "kind": "classification_auroc",
        "endpoint_class": "classification",
        "description": "FD seed {} minus B on {} ({} units)".format(
            seed, cohort, uncertainty_unit
        ),
        "inputs": inputs,
        "paired_difference": PAIRED_DIFFERENCE,
        "uncertainty_unit": uncertainty_unit,
        "bootstrap": _bootstrap(),
    }


def _seed_token(seed: int) -> str:
    return "seed{}".format(int(seed))


def _saliency_payload(
    family: str,
    endpoint_class: str,
    metric: str,
    uncertainty_unit: str,
    p_method: str,
    seed: int,
    side_a: str,
    side_b: str,
    cam_threshold: float,
    patient_manifest: Optional[Path],
    description: str,
) -> Dict[str, Any]:
    inputs: Dict[str, Any] = {
        "a": side_a,
        "b": side_b,
        "metric_column": metric,
        "threshold": {"column": "threshold", "value": float(cam_threshold)},
    }
    if uncertainty_unit == "patient":
        inputs["patient_manifest"] = str(patient_manifest)
    return {
        "id": "{}_{}_{}".format(family, metric, _seed_token(seed)),
        "kind": "saliency_paired",
        "endpoint_class": endpoint_class,
        "description": description,
        "inputs": inputs,
        "paired_difference": PAIRED_DIFFERENCE,
        "zero_method": "wilcox",
        "p_method": p_method,
        "uncertainty_unit": uncertainty_unit,
        "bootstrap": _bootstrap(),
    }


# ------------------------------------------------------------------------- the plan


def build_final_plan(
    baseline_dir: Any,
    fd_pred_root: Any,
    xai_root: Any,
    seeds: Optional[Sequence[int]],
    out: Any,
    run_id_template: str = DEFAULT_RUN_ID_TEMPLATE,
    plan_path: Optional[Any] = None,
    xai_config: Optional[Any] = None,
) -> Dict[str, str]:
    """Write the classification/localization plan and its HiResCAM faithfulness plan.

    Nothing is read from ``baseline_dir``, ``fd_pred_root`` or ``xai_root``: those files
    do not exist yet (the plan is locked before any prediction or XAI run). Missing
    inputs are refused later by stage 2's ``run_plan``, which never drops a registered
    comparison.

    Args:
        baseline_dir: root of the B (stage-2) prediction runs.
        fd_pred_root: root of the FD prediction runs (`outputs/predictions`).
        xai_root: root of the final-XAI outputs (`outputs/xai_final`).
        seeds: the approved FD seeds; ``None`` reads them from the locked fd plan.
        out: main plan path; the H plan is written next to it as ``<stem>_h<suffix>``.
        run_id_template: FD prediction run id, formatted with ``winner`` and ``seed``.
        plan_path: locked `fd_plan.json`; defaults to `runs/selection/fd_plan.json`.
        xai_config: locked `configs/xai.yaml`; defaults to the pipeline's copy.

    Returns:
        ``{"plan": main plan path, "plan_h": HiResCAM faithfulness plan path}``.
    """
    fd_plan_path, fd_plan = _locked_fd_plan(plan_path)
    xai_path, xai_values = _locked_xai(xai_config)
    winner = str(fd_plan["winner"])
    selected = xai_values["selected"]
    cam_threshold = float(selected["cam_threshold"])
    blur_sigma = float(selected["blur_sigma_px"])
    l_option = str(selected["l_option"])

    approved = [int(seed) for seed in fd_plan.get("seeds") or []]
    resolved_seeds = approved if seeds is None else [int(seed) for seed in seeds]
    if not resolved_seeds:
        raise ValueError(f"{fd_plan_path}: no approved FD seed to register")
    if len(set(resolved_seeds)) != len(resolved_seeds):
        raise ValueError(f"duplicated FD seed(s) in {resolved_seeds}")
    if approved and resolved_seeds != approved:
        raise ValueError(
            f"seeds {resolved_seeds} differ from the locked plan's approved seeds "
            f"{approved}; the registered comparison set is the approved one"
        )

    run_ids = {
        seed: format_run_id(run_id_template, winner, seed) for seed in resolved_seeds
    }

    main_out = Path(out)
    h_out = h_plan_path(main_out)
    for target in (main_out, h_out):
        if target.exists():
            raise FileExistsError(
                f"{target} already exists; a written analysis plan is never silently "
                "replaced (lock it, or register a new plan file)"
            )

    chex_cls = (Path(manifest_dir()) / CHEXLOCALIZE_CLS_MANIFEST).resolve()
    chex_xai = (Path(manifest_dir()) / CHEXLOCALIZE_XAI_MANIFEST).resolve()

    created_utc = datetime.now(timezone.utc).isoformat()
    description = (
        "FD effect ({} seeds vs B) and the locked XAI endpoints; written from naming "
        "rules before any E1-E5/XAI output existed. fd_plan={} winner={}; xai.yaml={} "
        "selected: L={}, blur_sigma_px={}, cam_threshold={}.".format(
            len(resolved_seeds),
            fd_plan_path.resolve(),
            winner,
            xai_path.resolve(),
            l_option,
            blur_sigma,
            cam_threshold,
        )
    )

    families: List[Dict[str, Any]] = []
    for family, cohort, label_column, unit in CLASSIFICATION_FAMILIES:
        comparisons = [
            _classification_payload(
                family,
                cohort,
                label_column,
                unit,
                seed,
                baseline_csv(baseline_dir, cohort),
                prediction_csv(fd_pred_root, cohort, run_ids[seed]),
                chex_cls if unit == "patient" else None,
            )
            for seed in resolved_seeds
        ]
        families.append(
            {
                "name": family,
                "correction": CORRECTION,
                "alpha": ALPHA,
                "endpoint_class": "classification",
                "description": "FD seeds vs B on cohort {}".format(cohort),
                "comparisons": comparisons,
            }
        )

    localization_families: List[Dict[str, Any]] = []
    faithfulness_families: List[Dict[str, Any]] = []
    for cohort, (p_method, unit, patient_name) in SALIENCY_COHORTS.items():
        patient_path = (
            (Path(manifest_dir()) / patient_name).resolve()
            if patient_name is not None
            else None
        )
        for suffix, metric, side_a_method, side_b_method in LOCALIZATION_PAIRS:
            family = "{}_{}".format(cohort, suffix)
            stem_a = blur_method_name(blur_sigma) if side_a_method == G0_BLUR_METHOD else side_a_method
            comparisons = [
                _saliency_payload(
                    family,
                    "localization",
                    metric,
                    unit,
                    p_method,
                    seed,
                    xai_csv(xai_root, seed, cohort, stem_a),
                    xai_csv(xai_root, seed, cohort, L_METHOD),
                    cam_threshold,
                    patient_path,
                    "L ({}) vs {} on {} ({})".format(
                        l_option, stem_a, metric, cohort
                    ),
                )
                for seed in resolved_seeds
            ]
            localization_families.append(
                {
                    "name": family,
                    "correction": CORRECTION,
                    "alpha": ALPHA,
                    "endpoint_class": "localization",
                    "description": "L={} vs {} on {} ({})".format(
                        l_option, stem_a, metric, cohort
                    ),
                    "comparisons": comparisons,
                }
            )
        for suffix, metrics, side_a_method, side_b_method in FAITHFULNESS_PAIRS:
            family = "{}_{}".format(cohort, suffix)
            comparisons = [
                _saliency_payload(
                    family,
                    "faithfulness",
                    metric,
                    unit,
                    p_method,
                    seed,
                    xai_csv(xai_root, seed, cohort, side_a_method),
                    xai_csv(xai_root, seed, cohort, side_b_method),
                    cam_threshold,
                    patient_path,
                    "{} vs {} on {} ({})".format(
                        side_b_method, side_a_method, metric, cohort
                    ),
                )
                for seed in resolved_seeds
                for metric in metrics
            ]
            faithfulness_families.append(
                {
                    "name": family,
                    "correction": CORRECTION,
                    "alpha": ALPHA,
                    "endpoint_class": "faithfulness",
                    "description": "HiResCAM vs G0 on {} ({})".format(
                        "/".join(metrics), cohort
                    ),
                    "comparisons": comparisons,
                }
            )

    main_payload = {
        "plan_version": PLAN_VERSION,
        "description": description
        + " This file holds the classification and localization families.",
        "created_utc": created_utc,
        "families": families + localization_families,
    }
    h_payload = {
        "plan_version": PLAN_VERSION,
        "description": description
        + " This file holds ONLY the HiResCAM-vs-G0 faithfulness families, so a seed "
        "that fails the HiResCAM identity check blocks no other endpoint.",
        "created_utc": created_utc,
        "families": faithfulness_families,
    }
    validate_plan(main_payload)
    validate_plan(h_payload)

    _write(main_out, main_payload)
    _write(h_out, h_payload)
    return {"plan": str(main_out), "plan_h": str(h_out)}


def _write(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
