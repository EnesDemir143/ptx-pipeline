"""Locked-cohort prediction with one FD model and the E1 exposure log (§5, §7.1).

`predict_cohort` scores one locked cohort with one checkpoint -- never an ensemble:
the FD winner is a single model trained on the whole development split, so the E1-E4
rows carry `prob` from that model alone. The CSV column order is stage 2's
(`evaluate_kfold` prediction writer: `image_id, source, [split], label,
[label_any], prob, [patient_id]`) minus the per-fold probability columns, so the
downstream `analysis` plan reads the same schema.

Before the checkpoint is loaded, its `fd_record.json` is loaded from beside the
checkpoint and `require_locked` is applied to it. The record must name this
checkpoint, its `checkpoint_sha256` must equal the file's hash, its `recipe_sha256`
must equal the recipe used for the cohort transforms, its `winner` must equal the
recipe's `candidate_id`, its `tau` must equal the tau passed in, and its
`winner_record_sha256` must be present. The `run_id` must be the one the record's
`winner`/`seed` format to, so a checkpoint cannot be written under another seed's
name. For the holdout the CV record named by `record_path` is hashed and must still
equal that field before the cohort is built, so the split cannot change between
selection, FD training and prediction. This is the final XAI runner's rule plus the
lock the FD run writes, so a swapped, edited or substituted record can never score a
checkpoint quietly. The evaluation loader uses stage 2's `classification_collate`,
which ignores the heterogeneous `mask` entries some cohort datasets carry.

Before the cohort is built, `require_evaluation_locks` demands the locked main
analysis plan, its locked HiResCAM sibling and the locked `configs/xai.yaml`
(protokol §13.2), and the main plan must register this run id for a classification
cohort. Nothing is created when a lock is missing. The three outputs this cohort
would write (CSV, `metrics.json` and its prediction record) and their `.sha256`
siblings must then all be absent, so a half-finished earlier run of the same cohort
is refused rather than half-overwritten. Each completed prediction then writes a
locked, write-once `<cohort>_prediction_record_<run_id>_<img_size>.json` binding the
run id, cohort, checkpoint/FD-record/recipe hashes, the cohort manifest, the CSV and
metrics hashes, both git checkouts and the environment; `metrics.json` is locked
beside its CSV.

`tau` is the winner's OOF target-sensitivity threshold, passed in and recorded as an
exact float. Metrics come from stage 2's `binary_classification_metrics` plus a
seeded bootstrap AUROC interval; E3 (PTX-498) is all-positive, so it reports
sensitivity, TP/FN and a Clopper-Pearson interval instead of undefined ranking
metrics. Two-class cohorts also report TP/FP/FN/TN and exact sensitivity/specificity
intervals at `tau`; every cohort reports the fixed 0.5 operating point as
`threshold_0_5` (same `p >= threshold` rule), and E2-wide adds the `label_any` view
scored with the same probabilities and bootstrap policy.

The holdout (E1) is the one cohort that must be announced: an `event: "start"` row is
appended to `logs/e1_exposure.jsonl` *before* the model runs, and an `event:
"complete"` row with the CSV/metrics hashes is appended once the run finishes. The
log is the append-only proof of when the holdout was first looked at
(`init_exposure_log` creates the file; every earlier CV run refuses to start without
it), and a failed run's start row cannot be hidden by a retry.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from sharpness_matters.ptx.corrected.frozen import sha256_file
from sharpness_matters.ptx.utils.classification_eval import (
    auroc_confidence_interval,
    binary_classification_metrics,
    classification_collate,
)

from ptx3.config import recipe_sha256
from ptx3.data import COHORTS, Cohort, build_cohort
from ptx3.lock import lock_file, require_locked, write_once_json
from ptx3.model.classifier import PTXClassifier
from ptx3.provenance import (
    environment,
    git_commit,
    pipeline_root,
    stage2_root,
)

EXPOSURE_LOG_NAME = "e1_exposure.jsonl"
FD_RECORD_NAME = "fd_record.json"


def prediction_record_name(cohort_name: str, run_id: str, img_size: int) -> str:
    """The per-cohort write-once record name, beside this cohort's CSV/metrics.

    One run directory holds every cohort's outputs, so the record name carries the
    cohort, run id and image size exactly like
    ``{cohort}_metrics_{run_id}_{img_size}.json``; a fixed name would make the
    second cohort collide with the first.
    """
    return f"{cohort_name}_prediction_record_{run_id}_{img_size}.json"


EXPOSURE_KEYS = (
    "utc",
    "event",
    "run_id",
    "checkpoint_sha256",
    "output_csv_sha256",
    "metrics_sha256",
    "pipeline_commit",
    "dirty",
    "stage2_commit",
    "seen_by",
)


def init_exposure_log(path: Any) -> Path:
    """Create the append-only E1 exposure log (no-op when it already exists)."""
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.exists():
        log_path.write_text("", encoding="utf-8")
    return log_path


def _append_exposure(log_path: Path, row: Dict[str, Any]) -> None:
    """Append exactly one complete JSON line; the file is never rewritten."""
    ordered = {key: row[key] for key in EXPOSURE_KEYS}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(ordered, sort_keys=True) + "\n")


# ------------------------------------------------------------------ lock checks

ANALYSIS_PLAN_NAME = "analysis_plan.json"
ANALYSIS_PLAN_DIR = Path("runs") / "selection"


def default_lock_paths(
    plan_path: Optional[Any] = None,
    xai_config: Optional[Any] = None,
) -> Dict[str, Path]:
    """Resolve the two locked analysis plans and the locked `xai.yaml`.

    Defaults follow the layout `report plan` documents: the main plan is
    ``runs/selection/analysis_plan.json`` and its HiResCAM sibling is derived with
    the plan module's own ``h_plan_path``; the XAI settings are ``configs/xai.yaml``.
    """
    from ptx3.report.plans import h_plan_path

    root = pipeline_root()
    plan = (
        Path(plan_path)
        if plan_path is not None
        else root / ANALYSIS_PLAN_DIR / ANALYSIS_PLAN_NAME
    )
    return {
        "plan": plan,
        "plan_h": h_plan_path(plan),
        "xai": (
            Path(xai_config)
            if xai_config is not None
            else root / "configs" / "xai.yaml"
        ),
    }


def require_evaluation_locks(
    plan_path: Optional[Any] = None,
    xai_config: Optional[Any] = None,
    cohort_name: Optional[str] = None,
    csv_path: Optional[Any] = None,
) -> Dict[str, str]:
    """Refuse to open any E1-E4 cohort until the final locks exist (protokol §13.2).

    Both analysis plans and `configs/xai.yaml` must be locked *before* the cohort is
    built or the checkpoint is loaded, so a final-evaluation run cannot start from
    unlocked settings. When a classification cohort and its target CSV are given, the
    main plan must register exactly that run id and cohort file (the plan's ``inputs.b``
    parent directory is the run id), proving the run was pre-registered.
    """
    paths = default_lock_paths(plan_path, xai_config)
    for name in ("plan", "plan_h", "xai"):
        require_locked(paths[name])
    if cohort_name is not None and csv_path is not None:
        _verify_plan_registers_run(paths["plan"], str(cohort_name), Path(csv_path))
    return {name: str(path) for name, path in paths.items()}


def _verify_plan_registers_run(
    plan_path: Path, cohort_name: str, csv_path: Path
) -> None:
    """The locked main plan must name this run's exact prediction CSV.

    Only classification cohorts are registered with a prediction CSV. The plan's
    ``inputs.b`` is an absolute path built by `report.plans.prediction_csv`; it must
    resolve to the same file this run is about to write, so the plan cannot have
    registered another run id, root or image size.
    """
    from ptx3.report.plans import CLASSIFICATION_FAMILIES

    classification_cohorts = {row[1] for row in CLASSIFICATION_FAMILIES}
    if cohort_name not in classification_cohorts:
        return
    payload = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    families = payload.get("families")
    if not isinstance(families, list):
        raise RuntimeError(
            f"{plan_path}: the analysis plan has no families list; it cannot register "
            f"{csv_path}"
        )
    target_path = Path(csv_path).resolve()
    for family in families:
        if (
            not isinstance(family, dict)
            or family.get("endpoint_class") != "classification"
        ):
            continue
        for comparison in family.get("comparisons") or []:
            inputs = comparison.get("inputs") or {}
            target = inputs.get("b")
            if not target:
                continue
            if Path(str(target)).resolve() == target_path:
                return
    raise RuntimeError(
        f"{plan_path}: no classification comparison registers {csv_path}; the locked "
        f"plan must name this exact prediction file for cohort {cohort_name!r} before "
        "the cohort is opened"
    )


def _cohort_manifest_path(cohort_name: str) -> Optional[Path]:
    """The frozen manifest a built cohort was read from (``None`` for an override)."""
    from sharpness_matters.ptx.corrected.frozen import manifest_dir

    if cohort_name == "ptx498":
        from sharpness_matters.ptx.datasets.ptx498_dataset import default_cohort_manifest

        return Path(default_cohort_manifest())
    if cohort_name == "holdout":
        from ptx3.data import HOLDOUT_MANIFEST_NAME as name
    elif cohort_name == "chexlocalize":
        from ptx3.data import CHEXLOCALIZE_CLS_MANIFEST as name
    elif cohort_name == "vindr_wide":
        from ptx3.data import VINDR_WIDE_MANIFEST as name
    else:
        return None
    return Path(manifest_dir()) / str(name)


def _prediction_record(
    *,
    run_id: str,
    cohort_name: str,
    tau: float,
    img_size: int,
    n: int,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    fd_record_sha256: str,
    recipe: Dict[str, Any],
    fd_record: Dict[str, Any],
    cohort_source: str,
    cohort_manifest: Optional[Path],
    cohort_manifest_sha256: Optional[str],
    csv_path: Path,
    csv_sha256: str,
    metrics_path: Path,
    metrics_sha256: str,
    pipeline_commit: Optional[str],
    pipeline_dirty: bool,
    stage2_commit: Optional[str],
    stage2_dirty: bool,
    environment_payload: Dict[str, Any],
) -> Dict[str, Any]:
    """The write-once per-cohort prediction record body.

    Written to ``<cohort>_prediction_record_<run_id>_<img_size>.json``.
    ``environment_payload`` is computed before the CSV is written, so a failing
    import/version lookup cannot strand locked CSV/metrics without this record.
    """
    return {
        "record_version": 1,
        "utc": datetime.now(timezone.utc).isoformat(),
        "run_id": str(run_id),
        "cohort": cohort_name,
        "tau": float(tau),
        "img_size": int(img_size),
        "n": int(n),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": str(checkpoint_sha256),
        "fd_record_sha256": str(fd_record_sha256),
        "recipe_sha256": recipe_sha256(recipe),
        "winner": fd_record.get("winner"),
        "seed": fd_record.get("seed"),
        "cohort_source": cohort_source,
        "cohort_manifest": None if cohort_manifest is None else str(cohort_manifest),
        "cohort_manifest_sha256": cohort_manifest_sha256,
        "csv_path": str(csv_path),
        "csv_sha256": str(csv_sha256),
        "metrics_path": str(metrics_path),
        "metrics_sha256": str(metrics_sha256),
        "pipeline_commit": pipeline_commit,
        "pipeline_dirty": bool(pipeline_dirty),
        "stage2_commit": stage2_commit,
        "stage2_dirty": bool(stage2_dirty),
        "environment": environment_payload,
    }


def _clopper_pearson(
    successes: int, failures: int, confidence: float = 0.95
) -> List[Optional[float]]:
    """Exact binomial interval for `successes / (successes + failures)`."""
    from scipy.stats import beta

    alpha = 1.0 - float(confidence)
    lower = (
        0.0
        if successes == 0
        else float(beta.ppf(alpha / 2.0, successes, failures + 1))
    )
    upper = (
        1.0
        if failures == 0
        else float(beta.ppf(1.0 - alpha / 2.0, successes + 1, failures))
    )
    return [lower, upper]


def _decision_metrics(
    labels: np.ndarray, probs: np.ndarray, threshold: float
) -> Dict[str, Any]:
    """Confusion counts and exact intervals at the `p >= threshold` rule.

    The single implementation of an operating point for `metrics.json`: the raw
    TP/FP/FN/TN counts plus sensitivity/specificity and their Clopper-Pearson
    intervals. A rate whose denominator is empty is `None`, and so is its interval.
    """
    decision = np.asarray(probs, dtype=np.float64) >= float(threshold)
    truth = np.asarray(labels).astype(int) == 1
    tp = int(np.count_nonzero(decision & truth))
    fp = int(np.count_nonzero(decision & ~truth))
    fn = int(np.count_nonzero(~decision & truth))
    tn = int(np.count_nonzero(~decision & ~truth))
    positives = tp + fn
    negatives = tn + fp
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": (float(tp) / positives) if positives else None,
        "sensitivity_ci": _clopper_pearson(tp, fn) if positives else None,
        "specificity": (float(tn) / negatives) if negatives else None,
        "specificity_ci": _clopper_pearson(tn, fp) if negatives else None,
    }


def _threshold_block(
    labels: np.ndarray, probs: np.ndarray, threshold: float
) -> Dict[str, Any]:
    """A named operating point: its threshold plus `_decision_metrics`."""
    block: Dict[str, Any] = {"threshold": float(threshold)}
    block.update(_decision_metrics(labels, probs, threshold))
    return block


def _seeded_auroc_ci(
    labels: np.ndarray, probs: np.ndarray, n_bootstrap: int, seed: int
) -> List[Optional[float]]:
    """Bootstrap AUROC interval with numpy seeded first (and its state restored)."""
    state = np.random.get_state()
    np.random.seed(int(seed))
    try:
        lower, upper = auroc_confidence_interval(
            labels, probs, n_bootstrap=int(n_bootstrap)
        )
    finally:
        np.random.set_state(state)
    return [
        None if lower is None else float(lower),
        None if upper is None else float(upper),
    ]


def _load_fd_record(checkpoint: Path) -> Tuple[Dict[str, Any], str]:
    """The locked FD record written next to this checkpoint and its digest.

    The record is loaded *only* from ``checkpoint.parent`` and its ``.sha256`` lock
    must match, so a caller cannot substitute a different record (or a record from
    another checkpoint) through an argument.
    """
    path = checkpoint.parent / FD_RECORD_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing; `predict` binds the checkpoint to the FD record "
            "written next to it (recipe, tau and checkpoint sha256)"
        )
    digest = require_locked(path)
    return json.loads(path.read_text(encoding="utf-8")), digest


def _verify_fd_identity(
    checkpoint: Path, recipe: Dict[str, Any], tau: float, record: Dict[str, Any]
) -> Tuple[str, str]:
    """Refuse a checkpoint/recipe/tau the locked FD record does not bind.

    Same rule as the final XAI runner: the record's checkpoint path must name this
    checkpoint, its checkpoint hash must match the bytes about to be loaded and the
    recipe must hash to the record's ``recipe_sha256``. ``winner`` and ``tau`` are
    mandatory (``train_fd`` writes both) and must agree with the recipe and the
    threshold passed in. ``winner_record_sha256`` is mandatory too; it is returned
    so the holdout's CV record can be checked against it before the cohort is built,
    together with the checkpoint's verified SHA-256 for the run records.
    """
    recorded_path = record.get("checkpoint_path")
    if not recorded_path:
        raise RuntimeError(
            "the FD record has no checkpoint_path; cannot prove "
            f"{checkpoint} is the checkpoint it was written for"
        )
    if Path(str(recorded_path)).resolve() != checkpoint.resolve():
        raise RuntimeError(
            f"{checkpoint}: the FD record names checkpoint {recorded_path}; refusing "
            "to pair a record with a different checkpoint"
        )
    recorded_sha = record.get("checkpoint_sha256")
    if not recorded_sha:
        raise RuntimeError(
            "the FD record has no checkpoint_sha256; cannot prove "
            f"{checkpoint} is unchanged"
        )
    actual_sha = sha256_file(checkpoint)
    if str(actual_sha) != str(recorded_sha):
        raise RuntimeError(
            f"{checkpoint}: sha256 does not match the FD record; the checkpoint "
            "changed after the run was recorded"
        )
    actual_recipe = recipe_sha256(recipe)
    if str(record.get("recipe_sha256")) != actual_recipe:
        raise RuntimeError(
            f"the recipe passed for {checkpoint} hashes to {actual_recipe}, but the "
            f"FD record says {record.get('recipe_sha256')!r}; the checkpoint would be "
            "scored with a recipe it was not trained from"
        )
    if record.get("winner") is None:
        raise RuntimeError(
            "the FD record has no winner; cannot prove the checkpoint was trained "
            "for this recipe"
        )
    if str(record["winner"]) != str(recipe.get("candidate_id")):
        raise RuntimeError(
            f"{checkpoint}: the FD record was written for winner "
            f"{record['winner']!r}, not the recipe's {recipe.get('candidate_id')!r}"
        )
    if record.get("tau") is None:
        raise RuntimeError(
            "the FD record has no tau; the winner's OOF threshold must be recorded"
        )
    if float(record["tau"]) != float(tau):
        raise ValueError(
            f"{checkpoint}: tau {tau} is not the FD record's {record['tau']}; the "
            "winner's OOF threshold must be the recorded one"
        )
    winner_record_sha256 = record.get("winner_record_sha256")
    if (
        not isinstance(winner_record_sha256, str)
        or len(winner_record_sha256.strip()) != 64
    ):
        raise RuntimeError(
            "the FD record has no valid winner_record_sha256; it does not bind the "
            "winner's CV record (retrain with the current `ptx3 fd`)"
        )
    return winner_record_sha256.strip().lower(), str(actual_sha)


def _metrics_payload(
    cohort_name: str,
    run_id: str,
    labels: np.ndarray,
    probs: np.ndarray,
    tau: float,
    boot_n: int,
    boot_seed: int,
    label_any: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """`metrics.json` body; E3 gets the all-positive row of protokol §4.4.

    `tau` is the primary operating point. Two-class cohorts add the confusion
    counts and exact sensitivity/specificity intervals at `tau`, and every cohort
    reports the fixed 0.5 point as `threshold_0_5`. When the cohort carries a
    `label_any` column (E2-wide), that view is scored with the same probabilities,
    the same `p >= threshold` rule and the same bootstrap policy.
    """
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    payload: Dict[str, Any] = {
        "cohort": cohort_name,
        "run_id": run_id,
        "tau": float(tau),
        "n": int(labels.size),
    }
    if cohort_name == "ptx498":
        positives = int(np.count_nonzero(labels == 1))
        tp = int(np.count_nonzero((probs >= float(tau)) & (labels == 1)))
        fn = int(positives - tp)
        tp_05 = int(np.count_nonzero((probs >= 0.5) & (labels == 1)))
        fn_05 = int(positives - tp_05)
        payload.update(
            {
                "n_pos": positives,
                "tp": tp,
                "fn": fn,
                "sensitivity": (float(tp) / positives) if positives else None,
                "sensitivity_ci": _clopper_pearson(tp, fn),
                "threshold_0_5": {
                    "threshold": 0.5,
                    "tp": tp_05,
                    "fn": fn_05,
                    "sensitivity": (float(tp_05) / positives) if positives else None,
                    "sensitivity_ci": _clopper_pearson(tp_05, fn_05),
                },
            }
        )
        return payload
    payload.update(binary_classification_metrics(labels, probs, tau))
    at_tau = _decision_metrics(labels, probs, tau)
    for key in ("tp", "fp", "fn", "tn", "sensitivity_ci", "specificity_ci"):
        payload[key] = at_tau[key]
    payload["auroc_ci"] = _seeded_auroc_ci(labels, probs, boot_n, boot_seed)
    payload["threshold_0_5"] = _threshold_block(labels, probs, 0.5)
    if label_any is not None:
        label_any = np.asarray(label_any).astype(int)
        label_metrics = binary_classification_metrics(label_any, probs, tau)
        payload["label_any"] = {
            "n_pos": int(label_metrics["n_pos"]),
            "auroc": label_metrics["auc"],
            "auroc_ci": _seeded_auroc_ci(label_any, probs, boot_n, boot_seed),
            "auprc": label_metrics["auprc"],
            "prevalence": label_metrics["prevalence"],
            "tau": _threshold_block(label_any, probs, tau),
            "threshold_0_5": _threshold_block(label_any, probs, 0.5),
        }
    return payload


def _resolve_cohort(
    cohort_name: str,
    recipe: Dict[str, Any],
    cohort: Optional[Cohort],
    dataset: Optional[Any],
    record: Optional[Dict[str, Any]],
) -> Cohort:
    """The locked cohort in dataset order, from an explicit override or stage 2."""
    if cohort is not None:
        return cohort
    if dataset is not None:
        ids = [str(value) for value in dataset.image_ids]
        labels = np.asarray([int(dataset.labels[i]) for i in ids], dtype=int)
        return Cohort(
            dataset=dataset,
            ids=ids,
            labels=labels,
            sources=["dataset"] * len(ids),
            extra_columns=[],
            label_columns=["label"],
        )
    if cohort_name == "holdout" and record is None:
        raise ValueError(
            "holdout predictions need the development cv record (`record` or "
            "`record_path`): stage 2 verifies the holdout is the complement of the "
            "manifest the checkpoint was trained on"
        )
    return build_cohort(cohort_name, recipe, record=record)


def _classification_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Stage 2's classification collate plus the ids the alignment check needs.

    Stage 2's ``classification_collate`` stacks only ``data``/``label``, so a batch
    spanning sources with different ``mask`` types and grids never reaches the
    classifier; the ids are re-attached here so the loader order can still be proved
    against the frozen cohort.
    """
    collated = classification_collate(batch)
    if all("image_id" in item for item in batch):
        collated["image_id"] = [str(item["image_id"]) for item in batch]
    return collated


def _prediction_frame(
    cohort: Cohort, probs: List[float]
) -> pd.DataFrame:
    """stage-2 column order (minus `prob_fold*`) with the single model's probability."""
    if len(probs) != len(cohort.ids):
        raise RuntimeError(
            f"prediction count {len(probs)} does not match the cohort's "
            f"{len(cohort.ids)} ids"
        )
    frame = pd.DataFrame(
        {
            "image_id": list(cohort.ids),
            "label": np.asarray(cohort.labels).astype(int),
            "prob": np.asarray(probs, dtype=np.float64),
        }
    )
    frame.insert(1, "source", list(cohort.sources))
    for position, column, values in cohort.extra_columns:
        if position is None:
            frame[column] = values
        else:
            frame.insert(int(position), column, list(values))
    return frame


def _require_absent_outputs(
    cohort_name: str,
    csv_path: Path,
    metrics_path: Path,
    prediction_record_path: Path,
) -> None:
    """Refuse to start when this cohort's three outputs (or their locks) exist.

    One run directory holds every cohort's outputs, and each name carries the cohort
    and run id, so this is the single place that proves none of this cohort's
    write-once artefacts (CSV, metrics, prediction record) or their ``.sha256``
    siblings is already on disk. A leftover lock alone also refuses, catching a
    half-finished earlier run before anything new is created.
    """
    outputs = (
        ("CSV", csv_path),
        ("metrics", metrics_path),
        ("prediction record", prediction_record_path),
    )
    existing = [
        f"{label} {candidate}"
        for label, path in outputs
        for candidate in (path, Path(str(path) + ".sha256"))
        if candidate.exists()
    ]
    if existing:
        raise RuntimeError(
            f"{cohort_name}: refusing to open the cohort because "
            + "; ".join(existing)
            + " already exists; a locked-cohort prediction is written once per "
            "cohort (rerun under a new run id)"
        )


def predict_cohort(
    checkpoint: Any,
    cohort_name: str,
    run_id: str,
    tau: float,
    recipe: Dict[str, Any],
    cohort: Optional[Cohort] = None,
    dataset: Optional[Any] = None,
    record: Optional[Dict[str, Any]] = None,
    record_path: Optional[Any] = None,
    out_dir: Optional[Any] = None,
    logs_dir: Optional[Any] = None,
    seen_by: Optional[str] = None,
    plan_path: Optional[Any] = None,
    xai_config: Optional[Any] = None,
    run_id_template: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 0,
    device: Optional[str] = None,
    boot_n: int = 2000,
    boot_seed: int = 42,
) -> Path:
    """Score one locked cohort with one checkpoint and write the prediction CSV.

    The final-evaluation locks are checked *before* the cohort is built or the model
    is loaded: both analysis plans and `configs/xai.yaml` must be locked, and the main
    plan must register this run id for a classification cohort (protokol §13.2). The
    holdout's exposure row is appended before inference, so a failure mid-run cannot
    leave holdout probabilities on disk unrecorded; a second row records the output
    hashes once the run completes. Before either, all three of this cohort's outputs
    (CSV, `metrics.json`, `<cohort>_prediction_record_<run_id>_<img_size>.json`) and
    their `.sha256` siblings must be absent, so one run directory can hold every
    cohort of the same run id and a half-finished cohort is refused.

    Args:
        checkpoint: `final.ckpt` of one FD seed; its locked `fd_record.json` must
            sit next to it (an OOF fold checkpoint is not a prediction input).
        cohort_name: one of `ptx3.data.COHORTS`.
        run_id: output key (`outputs/predictions/<run_id>/`), e.g. `fd_D07_seed11`.
            Must equal `format_run_id(run_id_template, winner, seed)` from the FD
            record, so a checkpoint cannot be labelled with another seed's run id.
        tau: OOF target-sensitivity threshold of the winner; exact float.
        recipe: the winner's recipe dict (img_size, eval transform, head).
        cohort: explicit cohort override (tests / already-built cohorts).
        dataset: dataset override when no `Cohort` is supplied.
        record: the development CV record, required by the holdout complement check.
            Pass `record_path` for a holdout built from stage 2 so its bytes can be
            checked against the FD record, not just its parsed content.
        record_path: path to that record; read when `record` is omitted. For the FD
            winner this is `fd_plan.json["winner_record"]` (also copied into every
            `fd_record.json`), so the complement check runs against the manifest the
            checkpoint was trained on. Its SHA-256 must equal the locked FD record's
            `winner_record_sha256`.
        out_dir: prediction root; defaults to `outputs/predictions`.
        logs_dir: exposure-log directory; defaults to `logs/`.
        seen_by: name of the person who authorised the holdout run (E1 only).
        plan_path: locked main analysis plan; defaults to
            `runs/selection/analysis_plan.json`, whose `_h` sibling must be locked too.
        xai_config: locked `xai.yaml`; defaults to `configs/xai.yaml`.
        run_id_template: registered run-id template; defaults to the plan module's
            `DEFAULT_RUN_ID_TEMPLATE`.
        batch_size / num_workers / device: inference settings.
        boot_n / boot_seed: bootstrap AUROC interval settings.

    Returns:
        Path of the written prediction CSV.
    """
    cohort_name = str(cohort_name)
    if cohort_name not in COHORTS:
        # Also applies to the `cohort`/`dataset` overrides, so a retired E5 or
        # standalone vindr_test run cannot be produced under its old name.
        raise ValueError(
            "Invalid validation mode: Choose one of " + ", ".join(COHORTS)
        )
    if cohort_name == "holdout" and not (seen_by and str(seen_by).strip()):
        raise ValueError(
            "holdout predictions need `seen_by`: the E1 exposure log records who "
            "authorised looking at the holdout (protokol §7.1)"
        )
    root = pipeline_root()
    out_root = Path(out_dir) if out_dir is not None else root / "outputs" / "predictions"
    log_root = Path(logs_dir) if logs_dir is not None else root / "logs"

    # Integrity before any dataset work or checkpoint load: the record binds the
    # exact bytes and recipe this run would use.
    checkpoint_path = Path(checkpoint)
    record_payload, fd_record_sha256 = _load_fd_record(checkpoint_path)
    winner_record_sha256, checkpoint_sha256 = _verify_fd_identity(
        checkpoint_path, recipe, tau, record_payload
    )

    # The holdout is the complement of the CV split, so the exact record bytes the
    # selection and FD run used must still be the record handed to the cohort builder.
    if cohort_name == "holdout" and record_path is not None:
        record_path = Path(record_path)
        record_bytes = record_path.read_bytes()
        actual_record_sha256 = hashlib.sha256(record_bytes).hexdigest()
        if actual_record_sha256 != winner_record_sha256:
            raise RuntimeError(
                f"{record_path}: the CV record does not match the FD record's "
                f"winner_record_sha256 ({winner_record_sha256}, file "
                f"{actual_record_sha256}); refusing to build the holdout from a "
                "changed split"
            )
        if record is None:
            record = json.loads(record_bytes.decode("utf-8"))
    elif (
        cohort_name == "holdout"
        and record is not None
        and cohort is None
        and dataset is None
    ):
        raise RuntimeError(
            "the holdout CV record was passed as data without `record_path`; pass "
            "the path so its bytes can be checked against the FD record"
        )

    # The run id is a property of the winner and seed the FD record binds, not a free
    # label: otherwise a seed-11 checkpoint could be written under seed 12's name.
    from ptx3.report.plans import DEFAULT_RUN_ID_TEMPLATE, format_run_id

    template = (
        DEFAULT_RUN_ID_TEMPLATE if run_id_template is None else str(run_id_template)
    )
    seed = record_payload.get("seed")
    if seed is None:
        raise RuntimeError(
            "the FD record has no seed; cannot bind run_id to the winner's seed"
        )
    expected_run_id = format_run_id(
        template, str(record_payload["winner"]), int(seed)
    )
    if str(run_id) != expected_run_id:
        raise ValueError(
            f"run_id {run_id!r} does not match format_run_id({template!r}, "
            f"winner={record_payload['winner']!r}, seed={seed}) = "
            f"{expected_run_id!r}; the FD record fixes the registered run id"
        )

    img_size = int(recipe["img_size"])
    run_directory = out_root / str(run_id)
    csv_path = run_directory / f"{cohort_name}pred_{run_id}_{img_size}_ids.csv"
    metrics_path = run_directory / f"{cohort_name}_metrics_{run_id}_{img_size}.json"
    prediction_record_path = run_directory / prediction_record_name(
        cohort_name, str(run_id), img_size
    )

    # Final-evaluation locks before the cohort is opened: nothing is created when a
    # plan, its HiResCAM sibling or xai.yaml is missing or changed after locking.
    require_evaluation_locks(
        plan_path,
        xai_config,
        cohort_name=cohort_name,
        csv_path=csv_path,
    )

    # Preflight before the cohort is built, the model is loaded or the holdout's
    # exposure row is written: none of this cohort's write-once outputs may exist.
    _require_absent_outputs(
        cohort_name, csv_path, metrics_path, prediction_record_path
    )

    resolved = _resolve_cohort(cohort_name, recipe, cohort, dataset, record)

    resolved_device = device
    if resolved_device is None:
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

    # Everything that does not need the predictions is computed before the CSV is
    # written and locked: a failing manifest hash or environment lookup must not
    # leave locked CSV/metrics behind without a prediction record.
    built_from_stage2 = cohort is None and dataset is None
    cohort_manifest = (
        _cohort_manifest_path(cohort_name) if built_from_stage2 else None
    )
    cohort_manifest_sha256 = (
        sha256_file(cohort_manifest)
        if cohort_manifest is not None and cohort_manifest.is_file()
        else None
    )
    environment_payload = environment(str(resolved_device))

    pipeline_commit, pipeline_dirty = git_commit(pipeline_root())
    stage2_commit, stage2_dirty = git_commit(stage2_root())

    exposure_log = log_root / EXPOSURE_LOG_NAME
    if cohort_name == "holdout":
        # Written before the model touches the holdout: if inference fails, the
        # exposure is already on disk and a retry cannot hide that first look.
        _append_exposure(
            exposure_log,
            {
                "utc": datetime.now(timezone.utc).isoformat(),
                "event": "start",
                "run_id": str(run_id),
                "checkpoint_sha256": checkpoint_sha256,
                "output_csv_sha256": None,
                "metrics_sha256": None,
                "pipeline_commit": pipeline_commit,
                "dirty": bool(pipeline_dirty),
                "stage2_commit": stage2_commit,
                "seen_by": str(seen_by).strip(),
            },
        )

    model = PTXClassifier.load_from_checkpoint(
        str(checkpoint_path), pretrained=False, map_location=resolved_device
    )
    model.eval()
    model.to(resolved_device)

    loader = DataLoader(
        resolved.dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        collate_fn=_classification_collate,
    )
    probs: List[float] = []
    seen_ids: List[str] = []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["data"].to(resolved_device))
            probs.extend(
                torch.sigmoid(logits).reshape(-1).double().cpu().numpy().tolist()
            )
            if "image_id" in batch:
                seen_ids.extend(str(value) for value in batch["image_id"])

    if seen_ids and seen_ids != list(resolved.ids):
        raise RuntimeError(
            f"{cohort_name}: the loader returned {len(seen_ids)} ids whose order "
            "differs from the frozen cohort; predictions would be misaligned"
        )

    frame = _prediction_frame(resolved, probs)
    labels = frame["label"].to_numpy().astype(int)
    probs_array = frame["prob"].to_numpy().astype(np.float64)

    run_directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    csv_sha256 = lock_file(csv_path)

    label_any = (
        frame["label_any"].to_numpy().astype(int)
        if "label_any" in frame.columns
        else None
    )
    metrics = _metrics_payload(
        cohort_name,
        str(run_id),
        labels,
        probs_array,
        tau,
        boot_n,
        boot_seed,
        label_any=label_any,
    )
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    metrics_sha256 = lock_file(metrics_path)

    prediction_record = _prediction_record(
        run_id=str(run_id),
        cohort_name=cohort_name,
        tau=tau,
        img_size=img_size,
        n=int(labels.size),
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        fd_record_sha256=fd_record_sha256,
        recipe=recipe,
        fd_record=record_payload,
        cohort_source=(
            "stage2"
            if built_from_stage2
            else ("cohort" if cohort is not None else "dataset")
        ),
        cohort_manifest=cohort_manifest,
        cohort_manifest_sha256=cohort_manifest_sha256,
        csv_path=csv_path,
        csv_sha256=csv_sha256,
        metrics_path=metrics_path,
        metrics_sha256=metrics_sha256,
        pipeline_commit=pipeline_commit,
        pipeline_dirty=pipeline_dirty,
        stage2_commit=stage2_commit,
        stage2_dirty=stage2_dirty,
        environment_payload=environment_payload,
    )
    write_once_json(prediction_record_path, prediction_record)

    if cohort_name == "holdout":
        _append_exposure(
            exposure_log,
            {
                "utc": datetime.now(timezone.utc).isoformat(),
                "event": "complete",
                "run_id": str(run_id),
                "checkpoint_sha256": checkpoint_sha256,
                "output_csv_sha256": csv_sha256,
                "metrics_sha256": metrics_sha256,
                "pipeline_commit": pipeline_commit,
                "dirty": bool(pipeline_dirty),
                "stage2_commit": stage2_commit,
                "seen_by": str(seen_by).strip(),
            },
        )
    return csv_path
