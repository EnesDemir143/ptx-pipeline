"""Stage-2 ``analysis`` plans from naming rules alone (protokol §9.7, §11.2).

A plan is a **pre-registration**: it is written before the prediction and XAI outputs
exist, so nothing here reads those outputs; a plan whose FD-side prediction CSV or XAI
CSV already exists is refused (the B baseline CSVs may pre-exist under the A/B rule).
Every input path is derived from a naming rule plus the locked `fd_plan.json` (winner
and the one approved FD seed) and the locked `xai.yaml` (selected L / cam
threshold, and the bootstrap n/seed the plan registers):

- classification B side: ``<baseline_dir>/<cohort>pred_densenet_512_ids.csv``;
- classification FD side: ``<fd_pred_root>/<run_id>/<cohort>pred_<run_id>_512_ids.csv``
  with ``run_id = run_id_template.format(winner=..., seed=...)``;
- XAI: ``<xai_root>/seed_<seed>/<cohort>_<method>.csv``.

Two files are produced because a failed HiResCAM identity check produces no
``<cohort>_hirescam.csv``; keeping the H-vs-G0 faithfulness families in their own plan
means such a failure blocks only that plan (reported as H4-H not tested), never the
classification or localization families.

The protocol fixes ONE FD seed (protokol §5.4), so every family carries exactly one
comparison (one per metric for the faithfulness family); there is no seed loop and no
seed-averaged plan.

Families:

- ``e1_classification`` (holdout), ``e2_official_test_subset`` (the VinDr official-test
  subset, registered as ``split == "test"`` over the SAME ``vindr_wide`` prediction
  CSVs as ``e2_main`` / ``e2_label_any``; no separate ``vindr_test``
  inference run exists), ``e2_main`` (``label``) and ``e2_label_any``
  (``label_any``) on the wide VinDr cohort, ``e4_classification`` (CheXlocalize,
  patient unit);
- XAI localization: L vs G0 on PTX-498 (image unit, ``p_method: approx``) and
  CheXlocalize (patient unit, ``permutation``, frozen patient map
  ``manifests/chexlocalize_xai.csv``);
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
from ptx3.xai.run_final import selected_l_entry

PLAN_VERSION = 1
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

# (family name, cohort, label column, uncertainty unit, cohort row filter or None)
#
# `e2_official_test_subset` is the VinDr official-test subset of the SAME wide
# prediction files as `e2_main` / `e2_label_any`: stage 2 registers `split == "test"`
# in the comparison's cohort filter and applies it to both sides, so no separate
# `vindr_test` inference run exists. `e2_main` is the whole 18,000-image E2 cohort
# under the main `label` rule and `e2_label_any` the same cohort under the sensitivity
# rule. Stage 2 derives one output file per family from the family name, so these names
# are the CSV/JSON stems downstream reporting reads.
#
# E3 (PTX-498) registers NO classification family here: its classification endpoint is
# sensitivity at the fixed OOF threshold, and stage 2's plan schema cannot express a
# paired sensitivity test on a single-class cohort. `classification_auroc` needs both
# classes and computes AUROC; `saliency_paired`'s `threshold` selects rows (it never
# binarises a probability column), and `mcnemar_exact` needs a pre-binarised 0/1
# `metric_column`, which `predict.py` does not write. Adding a family stage 2 cannot
# run would fabricate a registered comparison, so the B<->FD sensitivity pair stays an
# open item; E3's pixel-AUPRC localization family is registered below.
CLASSIFICATION_FAMILIES: Tuple[
    Tuple[str, str, str, str, Optional[Dict[str, Any]]], ...
] = (
    ("e1_classification", "holdout", "label", "image", None),
    ("e2_official_test_subset", "vindr_wide", "label", "image", {"split": "test"}),
    ("e2_main", "vindr_wide", "label", "image", None),
    ("e2_label_any", "vindr_wide", "label_any", "image", None),
    ("e4_classification", "chexlocalize", "label", "patient", None),
)

# (family suffix, metric column, side a method, side b method)
LOCALIZATION_PAIRS: Tuple[Tuple[str, str, str, str], ...] = (
    ("l_vs_g0_auprc", "pixel_auprc", G0_METHOD, L_METHOD),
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


def _locked_fd_plan(plan_path: Optional[Any]) -> Tuple[Path, Dict[str, Any]]:
    """The locked `fd_plan.json` and its payload (winner, the one seed, backbone)."""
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
            "locked before a plan can register its cam threshold"
        )
    for key in ("cam_threshold", "l_option"):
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
    bootstrap: Dict[str, int],
    cohort_filter: Optional[Dict[str, Any]] = None,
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
    description = "FD seed {} minus B on {} ({} units)".format(
        seed, cohort, uncertainty_unit
    )
    payload: Dict[str, Any] = {
        "id": "{}_{}".format(family, _seed_token(seed)),
        "kind": "classification_auroc",
        "endpoint_class": "classification",
        "description": description,
        "inputs": inputs,
        "paired_difference": PAIRED_DIFFERENCE,
        "uncertainty_unit": uncertainty_unit,
        "bootstrap": dict(bootstrap),
    }
    if cohort_filter:
        # Stage 2 applies this filter to BOTH sides before ID alignment, so the two
        # prediction files stay the shared wide-cohort outputs.
        conditions = ", ".join(
            "{} == {!r}".format(column, value)
            for column, value in cohort_filter.items()
        )
        payload["cohort"] = {
            "description": "{} rows of the frozen {} cohort".format(
                conditions, cohort
            ),
            "where": dict(cohort_filter),
        }
        payload["description"] = "{} [{}]".format(description, conditions)
    return payload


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
    bootstrap: Dict[str, int],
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
        "bootstrap": dict(bootstrap),
    }


# ------------------------------------------------------------------------- the plan


def _registered_output_paths(payload: Dict[str, Any]) -> List[str]:
    """FD-side prediction and XAI paths a plan registers (B baseline excluded).

    A classification comparison's ``a`` side is the pre-existing B baseline CSV (the
    A/B rule lets it exist before the plan), so only ``b`` is checked. A saliency
    comparison compares two XAI CSVs, so both sides must be absent.
    """
    paths: List[str] = []
    for family in payload["families"]:
        for comparison in family["comparisons"]:
            inputs = comparison["inputs"]
            paths.append(str(inputs["b"]))
            if comparison["kind"] == "saliency_paired":
                paths.append(str(inputs["a"]))
    return paths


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
    do not exist yet (the plan is locked before any prediction or XAI run). If an
    FD-side prediction CSV or an XAI CSV the plan would register already exists, the
    plan is refused and not written; the B baseline CSVs may pre-exist under the A/B
    rule. Missing inputs are refused later by stage 2's ``run_plan``, which never
    drops a registered comparison.

    Args:
        baseline_dir: root of the B (stage-2) prediction runs.
        fd_pred_root: root of the FD prediction runs (`outputs/predictions`).
        xai_root: root of the final-XAI outputs (`outputs/xai_final`).
        seeds: the one approved FD seed; ``None`` reads it from the locked fd plan.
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
    recipe = fd_plan.get("recipe")
    if not isinstance(recipe, dict) or not recipe.get("backbone"):
        raise ValueError(
            f"{fd_plan_path}: the locked plan embeds no recipe.backbone; the winner's "
            "backbone is needed to check selected.l_option against xai.yaml "
            "l_candidates"
        )
    try:
        # Only a preregistered candidate may be scored downstream, so a plan that
        # registered a plain layer name (or another backbone's candidate) is refused
        # here instead of after the lock, when `run_final` would reject it.
        selected_l_entry(xai_values, str(recipe["backbone"]))
    except ValueError as error:
        raise ValueError(f"{xai_path}: {error}") from error
    selected = xai_values["selected"]
    cam_threshold = float(selected["cam_threshold"])
    l_option = str(selected["l_option"])
    # The plan registers xai.yaml's own bootstrap, so the locked settings and the
    # written plan cannot disagree about n/seed.
    bootstrap = {
        "n": int(xai_values["bootstrap"]["n"]),
        "seed": int(xai_values["bootstrap"]["seed"]),
    }

    approved = [int(seed) for seed in fd_plan.get("seeds") or []]
    if len(approved) != 1:
        raise ValueError(
            f"{fd_plan_path}: the locked plan registers {len(approved)} FD seeds "
            f"{approved}; the protocol fixes exactly one FD seed (protokol §5.4)"
        )
    resolved_seeds = approved if seeds is None else [int(seed) for seed in seeds]
    if len(resolved_seeds) != 1:
        raise ValueError(
            f"seeds {resolved_seeds}: the protocol fixes exactly one FD seed "
            "(protokol §5.4)"
        )
    if resolved_seeds != approved:
        raise ValueError(
            f"seeds {resolved_seeds} differ from the locked plan's approved seed "
            f"{approved}; the registered comparison set is the approved one"
        )
    seed = resolved_seeds[0]
    run_id = format_run_id(run_id_template, winner, seed)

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
        "FD effect (1 seed vs B) and the locked XAI endpoints; written from naming "
        "rules before any E1-E4/XAI output existed. fd_plan={} winner={}; xai.yaml={} "
        "selected: L={}, cam_threshold={}.".format(
            fd_plan_path.resolve(),
            winner,
            xai_path.resolve(),
            l_option,
            cam_threshold,
        )
    )

    families: List[Dict[str, Any]] = []
    for family, cohort, label_column, unit, cohort_filter in CLASSIFICATION_FAMILIES:
        comparison = _classification_payload(
            family,
            cohort,
            label_column,
            unit,
            seed,
            baseline_csv(baseline_dir, cohort),
            prediction_csv(fd_pred_root, cohort, run_id),
            chex_cls if unit == "patient" else None,
            bootstrap,
            cohort_filter,
        )
        family_description = "FD (1 seed) vs B on cohort {}".format(cohort)
        if cohort_filter:
            family_description = "{} rows of {}".format(
                ", ".join(
                    "{} == {!r}".format(column, value)
                    for column, value in cohort_filter.items()
                ),
                family_description,
            )
        families.append(
            {
                "name": family,
                "correction": CORRECTION,
                "alpha": ALPHA,
                "endpoint_class": "classification",
                "description": family_description,
                "comparisons": [comparison],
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
            comparison = _saliency_payload(
                family,
                "localization",
                metric,
                unit,
                p_method,
                seed,
                xai_csv(xai_root, seed, cohort, side_a_method),
                xai_csv(xai_root, seed, cohort, side_b_method),
                cam_threshold,
                patient_path,
                bootstrap,
                "L ({}) vs {} on {} ({})".format(l_option, side_a_method, metric, cohort),
            )
            localization_families.append(
                {
                    "name": family,
                    "correction": CORRECTION,
                    "alpha": ALPHA,
                    "endpoint_class": "localization",
                    "description": "L={} vs {} on {} ({})".format(
                        l_option, side_a_method, metric, cohort
                    ),
                    "comparisons": [comparison],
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
                    bootstrap,
                    "{} vs {} on {} ({})".format(
                        side_b_method, side_a_method, metric, cohort
                    ),
                )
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
        + " This file holds ONLY the HiResCAM-vs-G0 faithfulness families, so a "
        "failed HiResCAM identity check blocks no other endpoint.",
        "created_utc": created_utc,
        "families": faithfulness_families,
    }
    registered = sorted(
        {
            path
            for payload in (main_payload, h_payload)
            for path in _registered_output_paths(payload)
        }
    )
    existing = [path for path in registered if Path(path).is_file()]
    if existing:
        raise ValueError(
            "refusing to pre-register the analysis plan: these FD/XAI output files "
            "already exist: {}. The plan must be written before any FD prediction or "
            "XAI output (protokol §11.2); only the B baseline CSVs may pre-exist "
            "(A/B rule).".format(existing)
        )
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
