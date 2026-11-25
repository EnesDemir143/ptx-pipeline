"""Locked-cohort prediction with one FD model and the E1 exposure log (§5, §7.1).

`predict_cohort` scores one locked cohort with one checkpoint -- never an ensemble:
the FD winner is a single model trained on the whole development split, so the E1-E5
rows carry `prob` from that model alone. The CSV column order is stage 2's
(`evaluate_kfold` prediction writer: `image_id, source, [split], label,
[label_any], prob, [patient_id]`) minus the per-fold probability columns, so the
downstream `analysis` plan reads the same schema.

`tau` is the winner's OOF target-sensitivity threshold, passed in and recorded as an
exact float. Metrics come from stage 2's `binary_classification_metrics` plus a
seeded bootstrap AUROC interval; E3 (PTX-498) is all-positive, so it reports
sensitivity, TP/FN and a Clopper-Pearson interval instead of undefined ranking
metrics.

The holdout (E1) is the one cohort that must be announced: writing its predictions
appends a row to `logs/e1_exposure.jsonl`, the append-only proof of when the holdout
was first looked at (`init_exposure_log` creates the file; every earlier CV run
refuses to start without it).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from sharpness_matters.ptx.corrected.frozen import sha256_file
from sharpness_matters.ptx.utils.classification_eval import (
    auroc_confidence_interval,
    binary_classification_metrics,
)

from ptx3.data import Cohort, build_cohort
from ptx3.lock import lock_file
from ptx3.model.classifier import PTXClassifier
from ptx3.provenance import git_commit, pipeline_root, stage2_root

EXPOSURE_LOG_NAME = "e1_exposure.jsonl"
EXPOSURE_KEYS = (
    "utc",
    "run_id",
    "checkpoint_sha256",
    "output_csv_sha256",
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


def _metrics_payload(
    cohort_name: str,
    run_id: str,
    labels: np.ndarray,
    probs: np.ndarray,
    tau: float,
    boot_n: int,
    boot_seed: int,
) -> Dict[str, Any]:
    """`metrics.json` body; E3 gets the all-positive row of protokol §4.4."""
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
        payload.update(
            {
                "n_pos": positives,
                "tp": tp,
                "fn": fn,
                "sensitivity": (float(tp) / positives) if positives else None,
                "sensitivity_ci": _clopper_pearson(tp, fn),
            }
        )
        return payload
    payload.update(binary_classification_metrics(labels, probs, tau))
    payload["auroc_ci"] = _seeded_auroc_ci(labels, probs, boot_n, boot_seed)
    return payload


def _resolve_cohort(
    cohort_name: str,
    recipe: Dict[str, Any],
    cohort: Optional[Cohort],
    dataset: Optional[Any],
    record: Optional[Dict[str, Any]],
    e5_manifest: Optional[Any],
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
    return build_cohort(cohort_name, recipe, e5_manifest=e5_manifest, record=record)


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
    e5_manifest: Optional[Any] = None,
    out_dir: Optional[Any] = None,
    logs_dir: Optional[Any] = None,
    seen_by: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 0,
    device: Optional[str] = None,
    boot_n: int = 2000,
    boot_seed: int = 42,
) -> Path:
    """Score one locked cohort with one checkpoint and write the prediction CSV.

    Args:
        checkpoint: `final.ckpt` of one FD seed (or one CV fold for OOF work).
        cohort_name: one of `ptx3.data.COHORTS`.
        run_id: output key (`outputs/predictions/<run_id>/`), e.g. `fd_D07_seed11`.
        tau: OOF target-sensitivity threshold of the winner; exact float.
        recipe: the winner's recipe dict (img_size, eval transform, head).
        cohort: explicit cohort override (tests / already-built cohorts).
        dataset: dataset override when no `Cohort` is supplied.
        record: the development CV record, required by the holdout complement check.
        record_path: path to that record; read when `record` is omitted. For the FD
            winner this is `fd_plan.json["winner_record"]` (also copied into every
            `fd_record.json`), so the complement check runs against the manifest the
            checkpoint was trained on.
        e5_manifest: required for the two E5 cohorts (stage 2 refuses to guess).
        out_dir: prediction root; defaults to `outputs/predictions`.
        logs_dir: exposure-log directory; defaults to `logs/`.
        seen_by: name of the person who authorised the holdout run (E1 only).
        batch_size / num_workers / device: inference settings.
        boot_n / boot_seed: bootstrap AUROC interval settings.

    Returns:
        Path of the written prediction CSV.
    """
    cohort_name = str(cohort_name)
    if cohort_name == "holdout" and not (seen_by and str(seen_by).strip()):
        raise ValueError(
            "holdout predictions need `seen_by`: the E1 exposure log records who "
            "authorised looking at the holdout (protokol §7.1)"
        )
    if cohort_name == "holdout" and record is None and record_path is not None:
        record = json.loads(Path(record_path).read_text(encoding="utf-8"))

    root = pipeline_root()
    out_root = Path(out_dir) if out_dir is not None else root / "outputs" / "predictions"
    log_root = Path(logs_dir) if logs_dir is not None else root / "logs"

    resolved = _resolve_cohort(
        cohort_name, recipe, cohort, dataset, record, e5_manifest
    )

    resolved_device = device
    if resolved_device is None:
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

    model = PTXClassifier.load_from_checkpoint(
        str(checkpoint), pretrained=False, map_location=resolved_device
    )
    model.eval()
    model.to(resolved_device)

    loader = DataLoader(
        resolved.dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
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

    img_size = int(recipe["img_size"])
    run_directory = out_root / str(run_id)
    csv_path = run_directory / f"{cohort_name}pred_{run_id}_{img_size}_ids.csv"
    if csv_path.exists():
        raise RuntimeError(
            f"{csv_path} already exists; a locked-cohort prediction is written once "
            "(the analysis plan points at this exact file). Rerun under a new run id."
        )
    run_directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    lock_file(csv_path)

    metrics = _metrics_payload(
        cohort_name, str(run_id), labels, probs_array, tau, boot_n, boot_seed
    )
    metrics_path = run_directory / f"{cohort_name}_metrics_{run_id}_{img_size}.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if cohort_name == "holdout":
        pipeline_commit, pipeline_dirty = git_commit(pipeline_root())
        stage2_commit, _ = git_commit(stage2_root())
        _append_exposure(
            log_root / EXPOSURE_LOG_NAME,
            {
                "utc": datetime.now(timezone.utc).isoformat(),
                "run_id": str(run_id),
                "checkpoint_sha256": sha256_file(Path(checkpoint)),
                "output_csv_sha256": sha256_file(csv_path),
                "pipeline_commit": pipeline_commit,
                "dirty": bool(pipeline_dirty),
                "stage2_commit": stage2_commit,
                "seen_by": str(seen_by).strip(),
            },
        )
    return csv_path
