"""Stage-2 ``analysis`` plans from naming rules alone (protokol §9.7, §11.2).

A plan is a **pre-registration**: it is written before the prediction and XAI outputs
exist, so nothing here reads those outputs; a plan whose FD-side prediction CSV or XAI
CSV already exists is refused (the B baseline CSVs may pre-exist under the A/B rule).
Every input path is derived from a naming rule plus the locked `fd_plan.json` (winner
and the one approved FD seed) and the locked `xai.yaml` (the selected L option, the
bootstrap n/seed and the four gate margins):

- classification B side: ``<baseline_dir>/<cohort>pred_densenet_512_ids.csv``;
- classification FD side: ``<fd_pred_root>/<run_id>/<cohort>pred_<run_id>_512_ids.csv``
  with ``run_id = run_id_template.format(winner=..., seed=...)``;
- XAI: ``<xai_root>/seed_<seed>/<cohort>_<method>.csv``.

Two files are produced. The main file holds the classification families and the L arm;
the ``_h`` sibling holds the H arm, and every H family is registered ``optional_arm`` so
a failed HiResCAM identity check (no ``<cohort>_hirescam.csv``) is recorded as
``not_tested`` instead of blocking the classification or L-arm families.

Gate scheme (A1/A2, protokol §9.7). Each gate is its own family because stage 2 tests a
gate at its fixed one-sided level and never pools it with another comparison kind. Every
gate carries its ``arm`` label (``H`` or ``L``); stage 2 reports each arm as the
intersection of its gates (``p_arm = max p_gate``, ``arms.csv``/``arms.json``):

- H arm: B (H vs ``mean_mask``), F (ROAD-MoRF superiority, ``delta_F``) and
  localization (pixel-AUPRC non-inferiority, ``-eps_AUPRC``);
- L arm: B (L vs ``mean_mask``), F (ROAD-MoRF non-inferiority, ``-eps_F``) and
  localization (pixel-AUPRC superiority, ``delta_L``).

The gates are ``saliency_gate`` at ``alpha = 0.025`` with a fixed ``B = 10,000`` paired
bootstrap. There is no correction between the two arms. mIoU/Dice are in no gate, and
pixel-AUPRC is threshold-free: no selected CAM threshold is registered. Stage 2's
saliency schema still requires a ``threshold`` row selector, so a fixed value from the
protocol's ``{0.25, 0.5, 0.75}`` set only picks rows and never selects or optimises a
threshold. Kapi S is not registered (open item A3), so the arm results stage 2 writes
are explicitly conditional on it.

H gating (B1, protokol §9.5). Every E3 (PTX-498) H comparison is ``optional_arm`` and
``requires`` the final run's ``seed_<seed>/summary.json``: ``h_identity == "ok"`` and
``cohorts.ptx498.divergence.status == "uygulanabilir"``. ``"uygulanamaz"`` records the
comparison ``not_applicable`` (kept apart from "not tested"); anything else, including a
missing file or key, is ``not_tested``. An H CSV that merely exists is never enough. The
E4-XAI (CheXlocalize) H comparison is descriptive (protokol §4.4, §9.5), so its only
``requires`` condition is ``h_identity == "ok"``: it must not read the E3 divergence
verdict, its own CheXlocalize divergence status is reported from ``summary.json``
(``cohorts.chexlocalize.divergence``) without a pass/fail rule, and no strict E4
publication rule is declared.

Secondary metrics (A1) form ONE ``xai_secondary`` Holm family on PTX-498 (image unit):
hit rate, insertion AUC, deletion AUC and ROAD-LeRF, for L and for H. A comparison that
is not run keeps its place in the family (p = 1), so the family size is the registered
one. E4-XAI (CheXlocalize, patient unit) is descriptive: those comparisons are CI-only,
register no p-method and belong to no correction family.

``b - a`` is the registered direction and positive must mean "method better". ROAD-MoRF
and deletion AUC are lower-is-better, so those comparisons register ``a`` = method and
``b`` = G0; pixel-AUPRC is higher-is-better, so ``a`` = comparator and ``b`` = method.

The four margins are pending (open item A4); they are read from the locked
``xai.yaml`` ``margins`` block and the builder fails closed when any is missing, so no
numeric margin is fabricated here. Neither plan is locked here: locking is the separate
human step ``python -m sharpness_matters.ptx.corrected.analysis lock <plan>``.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sharpness_matters.ptx.corrected.analysis import validate_plan
from sharpness_matters.ptx.corrected.frozen import manifest_dir

from ptx3.config import load_xai
from ptx3.lock import require_locked
from ptx3.provenance import pipeline_root
from ptx3.xai.run_final import SUMMARY_JSON, selected_l_entry

PLAN_VERSION = 1
ALPHA = 0.05
SECONDARY_CORRECTION = "holm"
# Inert for a gate family: it holds exactly one comparison, and stage 2 never corrects
# a gate (its `reject` repeats the one-sided gate decision at `alpha`).
GATE_CORRECTION = "bh"
GATE_ALPHA = 0.025
GATE_BOOTSTRAP_N = 10000
GATE_SUPERIORITY = "superiority"
GATE_NON_INFERIORITY = "non_inferiority"
MARGIN_KEYS = ("delta_F", "eps_F", "eps_AUPRC", "delta_L")
# Stage 2's saliency input schema still requires a `threshold` row selector. A7 removed
# the single selected CAM threshold, and pixel-AUPRC (like ROAD/deletion) repeats
# identically on every row of the fixed set {0.25, 0.5, 0.75}, so this value only picks
# rows; it never selects or optimises a CAM threshold.
PLAN_THRESHOLD_COLUMN = "threshold"
PLAN_THRESHOLD_VALUE = 0.5
PAIRED_DIFFERENCE = "b - a"
BASELINE_RUN_ID = "densenet"
DEFAULT_RUN_ID_TEMPLATE = "fd_{winner}_seed{seed}"
HIRESCAM_PLAN_SUFFIX = "_h"
CHEXLOCALIZE_CLS_MANIFEST = "chexlocalize_cls.csv"
CHEXLOCALIZE_XAI_MANIFEST = "chexlocalize_xai.csv"
PTX498_COHORT = "ptx498"
CHEXLOCALIZE_COHORT = "chexlocalize"
G0_METHOD = "g0"
H_METHOD = "hirescam"
L_METHOD = "l"
MEAN_MASK_METHOD = "mean_mask"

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
# open item; E3's pixel-AUPRC gates are registered below.
CLASSIFICATION_FAMILIES: Tuple[
    Tuple[str, str, str, str, Optional[Dict[str, Any]]], ...
] = (
    ("e1_classification", "holdout", "label", "image", None),
    ("e2_official_test_subset", "vindr_wide", "label", "image", {"split": "test"}),
    ("e2_main", "vindr_wide", "label", "image", None),
    ("e2_label_any", "vindr_wide", "label_any", "image", None),
    ("e4_classification", "chexlocalize", "label", "patient", None),
)

# Family names downstream reporting reads. The L arm lives in the main plan, the H arm
# in the `_h` sibling. Each gate family holds exactly one gate.
L_ARM_FAMILIES: Tuple[str, ...] = (
    "ptx498_l_vs_g0_auprc",
    "ptx498_l_vs_mean_mask_auprc",
    "ptx498_l_vs_g0_faithfulness",
    "chexlocalize_l_vs_g0_auprc",
)
H_ARM_FAMILIES: Tuple[str, ...] = (
    "ptx498_h_vs_g0_auprc",
    "ptx498_h_vs_mean_mask_auprc",
    "ptx498_h_vs_g0_faithfulness",
    "chexlocalize_h_vs_g0_faithfulness",
)
# The single pre-registered Holm family of the XAI secondary metrics (main plan).
SECONDARY_FAMILY = "xai_secondary"
# (metric column, endpoint class, registered p-method, higher is better). `hit` is the
# per-image 0/1 hit indicator, so its registered test is the exact McNemar on the
# discordant pairs; ROAD-MoRF and deletion are the lower-is-better scores, LeRF and
# insertion are not sign-flipped (protocol A2).
SECONDARY_METRICS: Tuple[Tuple[str, str, str, bool], ...] = (
    ("hit", "localization", "mcnemar_exact", True),
    ("insertion_auc", "faithfulness", "approx", True),
    ("deletion_auc", "faithfulness", "approx", False),
    ("road_lerf", "faithfulness", "approx", True),
)
H_IDENTITY_KEY = "h_identity"
H_IDENTITY_PASS = "ok"
DIVERGENCE_STATUS_PASS = "uygulanabilir"
DIVERGENCE_STATUS_NOT_APPLICABLE = "uygulanamaz"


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
    """Path of the H-arm plan (second file)."""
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
            "locked before a plan can register its L option"
        )
    if selected.get("l_option") is None:
        raise ValueError(f"{path}: selected.l_option is null")
    return path, values


def _locked_margins(values: Dict[str, Any], path: Path) -> Dict[str, float]:
    """The four gate margins, or a fail-closed error when any is still pending (A4)."""
    margins = values.get("margins")
    if not isinstance(margins, dict):
        raise ValueError(
            f"{path}: margins are null; the gate margins (delta_F, eps_F, eps_AUPRC, "
            "delta_L) must be fixed from the OOF pilot and locked before a plan can "
            "register the gate comparisons (protokol §9.7; open item A4)"
        )
    missing = [key for key in MARGIN_KEYS if margins.get(key) is None]
    if missing:
        raise ValueError(
            "{}: margins.{} are null; every gate margin must be locked before the plan "
            "is written (no numeric margin is fabricated here)".format(
                path, ", margins.".join(missing)
            )
        )
    invalid = [
        key
        for key in MARGIN_KEYS
        if not math.isfinite(float(margins[key])) or float(margins[key]) < 0.0
    ]
    if invalid:
        # The sign is applied here (non-inferiority registers -eps), so a negative
        # magnitude would silently turn a superiority gate into a benefit-negative one.
        raise ValueError(
            "{}: margins.{} must be finite and >= 0 (magnitudes; the plan applies the "
            "sign)".format(path, ", margins.".join(invalid))
        )
    return {key: float(margins[key]) for key in MARGIN_KEYS}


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
    p_method: Optional[str],
    seed: int,
    side_a: str,
    side_b: str,
    patient_manifest: Optional[Path],
    bootstrap: Dict[str, int],
    description: str,
) -> Dict[str, Any]:
    """One descriptive saliency comparison; no selected CAM threshold.

    An image-unit comparison registers its p-method (a secondary-family member). A
    patient-unit comparison (E4-XAI) is CI-only and registers none.
    """
    inputs: Dict[str, Any] = {
        "a": side_a,
        "b": side_b,
        "metric_column": metric,
        "threshold": {
            "column": PLAN_THRESHOLD_COLUMN,
            "value": PLAN_THRESHOLD_VALUE,
        },
    }
    payload: Dict[str, Any] = {
        "id": "{}_{}_{}".format(family, metric, _seed_token(seed)),
        "kind": "saliency_paired",
        "endpoint_class": endpoint_class,
        "description": description,
        "inputs": inputs,
        "paired_difference": PAIRED_DIFFERENCE,
        "uncertainty_unit": uncertainty_unit,
        "bootstrap": dict(bootstrap),
    }
    if uncertainty_unit == "patient":
        if p_method is not None:
            raise ValueError("a patient-unit (E4-XAI) comparison is CI-only: no p-method")
        inputs["patient_manifest"] = str(patient_manifest)
    else:
        if p_method is None:
            raise ValueError("an image-unit saliency comparison needs a registered p-method")
        payload["zero_method"] = "wilcox"
        payload["p_method"] = p_method
    return payload


def _h_gate_requires(summary_json: str) -> List[Dict[str, Any]]:
    """Status an E3 (PTX-498) H gate needs from the final run's ``summary.json`` (B1).

    An E3 H gate is confirmed only when the HiResCAM identity check passed and the
    PTX-498 applicability rule (the one-sided Clopper-Pearson lower bound of f is > 0)
    holds; ``uygulanamaz`` records ``not_applicable`` and is kept apart from "not tested".
    """
    return [
        {"file": summary_json, "key": H_IDENTITY_KEY, "pass": [H_IDENTITY_PASS]},
        {
            "file": summary_json,
            "key": "cohorts.{}.divergence.status".format(PTX498_COHORT),
            "pass": [DIVERGENCE_STATUS_PASS],
            "not_applicable": [DIVERGENCE_STATUS_NOT_APPLICABLE],
        },
    ]


def _h_descriptive_requires(summary_json: str) -> List[Dict[str, Any]]:
    """Status an E4-XAI descriptive H comparison needs: the identity check only.

    E4-XAI is complementary and descriptive (protokol §4.4, §9.5), so it must not be
    gated on the E3 (PTX-498) divergence verdict and must not carry a strict publication
    rule. Production depends only on ``h_identity == "ok"``. Its own CheXlocalize
    divergence status is written by the final run to ``summary.json`` under
    ``cohorts.chexlocalize.divergence`` and is reported alongside the descriptive
    result; it is deliberately not a ``requires`` item, so a missing or inapplicable
    status can never suppress the descriptive output.
    """
    return [{"file": summary_json, "key": H_IDENTITY_KEY, "pass": [H_IDENTITY_PASS]}]


def _gate_payload(
    family: str,
    endpoint_class: str,
    metric: str,
    direction: str,
    margin: float,
    seed: int,
    bootstrap_seed: int,
    side_a: str,
    side_b: str,
    description: str,
    arm: str,
    requires: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """One pre-registered one-sided gate; margin is in positive = method-better units."""
    payload: Dict[str, Any] = {
        "id": "{}_{}".format(family, _seed_token(seed)),
        "kind": "saliency_gate",
        "endpoint_class": endpoint_class,
        "description": description,
        "inputs": {
            "a": side_a,
            "b": side_b,
            "metric_column": metric,
            "threshold": {
                "column": PLAN_THRESHOLD_COLUMN,
                "value": PLAN_THRESHOLD_VALUE,
            },
        },
        "paired_difference": PAIRED_DIFFERENCE,
        "gate": {"direction": direction, "margin": float(margin)},
        "alpha": GATE_ALPHA,
        "uncertainty_unit": "image",
        "bootstrap": {"n": GATE_BOOTSTRAP_N, "seed": int(bootstrap_seed)},
        "arm": arm,
    }
    if requires is not None:
        payload["requires"] = [dict(item) for item in requires]
    return payload


def _gate_family(
    name: str,
    endpoint_class: str,
    description: str,
    metric: str,
    direction: str,
    margin: float,
    seed: int,
    bootstrap_seed: int,
    side_a: str,
    side_b: str,
    comparison_description: str,
    arm: str,
    requires: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """A gate family: exactly one gate; an H gate is ``optional_arm`` with ``requires``."""
    comparison = _gate_payload(
        name,
        endpoint_class,
        metric,
        direction,
        margin,
        seed,
        bootstrap_seed,
        side_a,
        side_b,
        comparison_description,
        arm,
        requires,
    )
    return _family_payload(
        name,
        endpoint_class,
        description,
        [comparison],
        GATE_CORRECTION,
        GATE_ALPHA,
        optional_arm=requires is not None,
    )


def _family_payload(
    name: str,
    endpoint_class: str,
    description: str,
    comparisons: List[Dict[str, Any]],
    correction: str,
    alpha: float,
    optional_arm: bool = False,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "name": name,
        "correction": correction,
        "alpha": alpha,
        "endpoint_class": endpoint_class,
        "description": description,
        "comparisons": comparisons,
    }
    if optional_arm:
        payload["optional_arm"] = True
    return payload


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
            if comparison["kind"] != "classification_auroc":
                paths.append(str(inputs["a"]))
            for requirement in comparison.get("requires") or []:
                paths.append(str(requirement["file"]))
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
    """Write the classification/L-arm plan and its H-arm sibling.

    Nothing is read from ``baseline_dir``, ``fd_pred_root`` or ``xai_root``: those files
    do not exist yet (the plan is locked before any prediction or XAI run). If an
    FD-side prediction CSV or an XAI CSV the plan would register already exists, the
    plan is refused and not written; the B baseline CSVs may pre-exist under the A/B
    rule. Missing inputs are refused later by stage 2's ``run_plan``, except the H arm,
    whose families are ``optional_arm`` and record ``not_tested`` instead.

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
        ``{"plan": main plan path, "plan_h": H-arm plan path}``.
    """
    fd_plan_path, fd_plan = _locked_fd_plan(plan_path)
    xai_path, xai_values = _locked_xai(xai_config)
    margins = _locked_margins(xai_values, xai_path)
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
    l_option = str(selected["l_option"])
    # The plan registers xai.yaml's own bootstrap for the descriptive families, so the
    # locked settings and the written plan cannot disagree about n/seed. The gates use
    # the protocol's fixed B = 10,000 with that same seed.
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
        "FD effect (1 seed vs B) and the locked XAI gates, written from naming rules "
        "before any E1-E4/XAI output existed. fd_plan={} winner={}; xai.yaml={} "
        "selected: L={}; margins: delta_F={}, eps_F={}, eps_AUPRC={}, delta_L={}; "
        "gate bootstrap B={} seed={}.".format(
            fd_plan_path.resolve(),
            winner,
            xai_path.resolve(),
            l_option,
            margins["delta_F"],
            margins["eps_F"],
            margins["eps_AUPRC"],
            margins["delta_L"],
            GATE_BOOTSTRAP_N,
            bootstrap["seed"],
        )
    )

    classification_families: List[Dict[str, Any]] = []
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
        classification_families.append(
            _family_payload(
                family,
                "classification",
                family_description,
                [comparison],
                SECONDARY_CORRECTION,
                ALPHA,
            )
        )

    g0_ptx = xai_csv(xai_root, seed, PTX498_COHORT, G0_METHOD)
    h_ptx = xai_csv(xai_root, seed, PTX498_COHORT, H_METHOD)
    l_ptx = xai_csv(xai_root, seed, PTX498_COHORT, L_METHOD)
    mean_mask_ptx = xai_csv(xai_root, seed, PTX498_COHORT, MEAN_MASK_METHOD)
    g0_chex = xai_csv(xai_root, seed, CHEXLOCALIZE_COHORT, G0_METHOD)
    l_chex = xai_csv(xai_root, seed, CHEXLOCALIZE_COHORT, L_METHOD)
    h_chex = xai_csv(xai_root, seed, CHEXLOCALIZE_COHORT, H_METHOD)
    summary_json = str(
        (Path(xai_root) / "seed_{}".format(seed) / SUMMARY_JSON).expanduser().resolve()
    )
    h_requires = _h_gate_requires(summary_json)
    h_descriptive_requires = _h_descriptive_requires(summary_json)

    # L arm: pixel-AUPRC is higher-is-better, so a = comparator and b = L; ROAD-MoRF is
    # lower-is-better, so a = L and b = G0 (positive still means "L is better").
    l_arm_families: List[Dict[str, Any]] = [
        _gate_family(
            "ptx498_l_vs_g0_auprc",
            "localization",
            "L vs G0 pixel-AUPRC on ptx498 (superiority, margin delta_L)",
            "pixel_auprc",
            GATE_SUPERIORITY,
            margins["delta_L"],
            seed,
            bootstrap["seed"],
            g0_ptx,
            l_ptx,
            "L - G0 pixel-AUPRC on ptx498 (positive = L better)",
            "L",
        ),
        _gate_family(
            "ptx498_l_vs_mean_mask_auprc",
            "localization",
            "L vs mean_mask pixel-AUPRC on ptx498 (B gate, margin 0)",
            "pixel_auprc",
            GATE_SUPERIORITY,
            0.0,
            seed,
            bootstrap["seed"],
            mean_mask_ptx,
            l_ptx,
            "L - mean_mask pixel-AUPRC on ptx498 (positive = L better)",
            "L",
        ),
        _gate_family(
            "ptx498_l_vs_g0_faithfulness",
            "faithfulness",
            "L vs G0 ROAD-MoRF on ptx498 (non-inferiority, margin -eps_F)",
            "road_morf",
            GATE_NON_INFERIORITY,
            -margins["eps_F"],
            seed,
            bootstrap["seed"],
            l_ptx,
            g0_ptx,
            "L - G0 ROAD-MoRF on ptx498 (sign-flipped: positive = L better)",
            "L",
        ),
        _family_payload(
            "chexlocalize_l_vs_g0_auprc",
            "localization",
            "L vs G0 pixel-AUPRC on chexlocalize (E4-XAI, descriptive, CI-only)",
            [
                _saliency_payload(
                    "chexlocalize_l_vs_g0_auprc",
                    "localization",
                    "pixel_auprc",
                    "patient",
                    None,
                    seed,
                    g0_chex,
                    l_chex,
                    chex_xai,
                    bootstrap,
                    "L - G0 pixel-AUPRC on chexlocalize (positive = L better)",
                )
            ],
            SECONDARY_CORRECTION,
            ALPHA,
        ),
    ]

    # H arm: ROAD-MoRF is lower-is-better, so a = H and b = G0; pixel-AUPRC is
    # higher-is-better, so a = comparator and b = H. Every H family is optional_arm and
    # requires the B1 identity/divergence status, so a failed HiResCAM identity check or
    # an inapplicable divergence is never read as a tested gate.
    h_arm_families: List[Dict[str, Any]] = [
        _gate_family(
            "ptx498_h_vs_g0_auprc",
            "localization",
            "H vs G0 pixel-AUPRC on ptx498 (non-inferiority, margin -eps_AUPRC)",
            "pixel_auprc",
            GATE_NON_INFERIORITY,
            -margins["eps_AUPRC"],
            seed,
            bootstrap["seed"],
            g0_ptx,
            h_ptx,
            "H - G0 pixel-AUPRC on ptx498 (positive = H better)",
            "H",
            h_requires,
        ),
        _gate_family(
            "ptx498_h_vs_mean_mask_auprc",
            "localization",
            "H vs mean_mask pixel-AUPRC on ptx498 (B gate, margin 0)",
            "pixel_auprc",
            GATE_SUPERIORITY,
            0.0,
            seed,
            bootstrap["seed"],
            mean_mask_ptx,
            h_ptx,
            "H - mean_mask pixel-AUPRC on ptx498 (positive = H better)",
            "H",
            h_requires,
        ),
        _gate_family(
            "ptx498_h_vs_g0_faithfulness",
            "faithfulness",
            "H vs G0 ROAD-MoRF on ptx498 (superiority, margin delta_F)",
            "road_morf",
            GATE_SUPERIORITY,
            margins["delta_F"],
            seed,
            bootstrap["seed"],
            h_ptx,
            g0_ptx,
            "H - G0 ROAD-MoRF on ptx498 (sign-flipped: positive = H better)",
            "H",
            h_requires,
        ),
    ]
    chex_h_comparisons = [
        _saliency_payload(
            "chexlocalize_h_vs_g0_faithfulness",
            "faithfulness",
            metric,
            "patient",
            None,
            seed,
            h_chex,
            g0_chex,
            chex_xai,
            bootstrap,
            "H - G0 {} on chexlocalize (sign-flipped: positive = H better)".format(
                metric
            ),
        )
        for metric in ("road_morf", "deletion_auc")
    ]
    for comparison in chex_h_comparisons:
        comparison["requires"] = [dict(item) for item in h_descriptive_requires]
    h_arm_families.append(
        _family_payload(
            "chexlocalize_h_vs_g0_faithfulness",
            "faithfulness",
            "H vs G0 ROAD-MoRF/deletion AUC on chexlocalize (E4-XAI, descriptive, "
            "CI-only; its own CheXlocalize divergence status is reported from "
            "summary.json and is not a condition)",
            chex_h_comparisons,
            SECONDARY_CORRECTION,
            ALPHA,
            optional_arm=True,
        )
    )

    # The XAI secondary metrics are ONE Holm family (A1): hit, insertion, deletion and
    # ROAD-LeRF for L and for H on PTX-498. The H members are optional and gated like
    # the H gates, and keep their place in the family when they are not run.
    secondary_comparisons: List[Dict[str, Any]] = []
    for arm_name, method_csv, requires in (
        ("l", l_ptx, None),
        ("h", h_ptx, h_requires),
    ):
        for metric, metric_class, p_method, higher_is_better in SECONDARY_METRICS:
            side_a, side_b = (
                (g0_ptx, method_csv) if higher_is_better else (method_csv, g0_ptx)
            )
            comparison = _saliency_payload(
                "{}_{}".format(SECONDARY_FAMILY, arm_name),
                metric_class,
                metric,
                "image",
                p_method,
                seed,
                side_a,
                side_b,
                None,
                bootstrap,
                "{0} - G0 {1} on ptx498 (positive = {0} better)".format(
                    arm_name.upper(), metric
                ),
            )
            if requires is not None:
                comparison["optional_arm"] = True
                comparison["requires"] = [dict(item) for item in requires]
            secondary_comparisons.append(comparison)
    secondary_family = _family_payload(
        SECONDARY_FAMILY,
        "xai_secondary",
        "XAI secondary metrics (hit, insertion, deletion, ROAD-LeRF) of L and H vs G0 "
        "on ptx498: one pre-registered Holm family",
        secondary_comparisons,
        SECONDARY_CORRECTION,
        ALPHA,
    )

    main_payload = {
        "plan_version": PLAN_VERSION,
        "description": description
        + " This file holds the classification families, the L arm (B, F and "
        "localization gates) and the single Holm family of the XAI secondary metrics.",
        "created_utc": created_utc,
        "families": classification_families + l_arm_families + [secondary_family],
    }
    h_payload = {
        "plan_version": PLAN_VERSION,
        "description": description
        + " This file holds ONLY the H-arm gates and the descriptive E4-XAI H "
        "comparison. Every family is optional_arm: the E3 gates require the final "
        "run's identity and PTX-498 divergence status, so a failed HiResCAM identity "
        "check or an inapplicable E3 divergence records not_tested/not_applicable and "
        "blocks no other endpoint; the E4-XAI comparison requires only the identity "
        "check, is reported descriptively with its own CheXlocalize divergence status, "
        "and declares no pass/fail or publication rule.",
        "created_utc": created_utc,
        "families": h_arm_families,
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
