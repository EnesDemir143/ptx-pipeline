"""Publication tables and figures from the recorded E1-E4 artifacts.

The module is a *reader*: it takes the CSV/JSON files the locked pipeline already
wrote and emits the tables and figures the metric/figure documents require. It never
trains, never scores a checkpoint and never recomputes a registered inferential
decision. Missing inputs raise with the file and the command that writes it; a missing
HiResCAM CSV is recorded as ``not_tested`` (the identity gate failed and no H map
exists), never as a zero.

Outputs (CSV unless stated), all relative to ``output_dir``:

- E1/E2/E4 classification, one block per view (``main``, E2's ``label_any`` and
  ``test_subset``): ``<section>_<view>_roc.csv``, ``<section>_<view>_pr.csv``,
  ``<section>_<view>_confusion.csv`` and ``<section>_<view>_summary.csv``. ROC/PR rows
  are threshold-level curve points; the confusion rows are the locked-``tau`` 2x2
  cells (verified against ``metrics.json``) with row-normalised rates.
- E3 two-model sensitivity: ``e3_sensitivity.csv`` (baseline-CV and optimize-FD at
  each model's locked ``tau`` and at 0.5) and ``e3_sensitivity_by_area.csv`` (the same
  rows split by the locked GT-area tertile recorded in the XAI CSV).
- E3/E4 XAI: ``<section>_xai_summary.csv`` (pixel-AUPRC, hit rate, ``mIoU_3``,
  ``mIoU@0.50``, Dice), ``<section>_xai_by_area.csv`` and
  ``<section>_xai_differences.csv`` (paired method - reference means; no gate, no
  margin).
- Optional E3 system comparison: when
  ``inputs["xai"]["ptx498"]["baseline_g0"]`` points at stage 2's
  ``saliency_<dataset>_<model>_<img>_main.csv``, ``e3_xai_system_comparison.csv``
  pairs baseline-CV G0 against optimize-FD G0 (pooled and by area tertile).
- Figures: ``fig3_roc_pr.png`` / ``fig4_confusion.png`` for E1+E2,
  ``s_e2_<view>_roc_pr.png`` / ``s_e2_<view>_confusion.png`` for E2's
  ``label_any`` and ``test_subset`` supplements, and
  ``s_e4_cls_roc_pr.png`` / ``s_e4_cls_confusion.png`` for E4.
- ``publication_manifest.json``: SHA-256 of every input read and every output written,
  plus the open decisions this module deliberately does not resolve.

Deliberately not produced here: gate p-values/margins (A2/A4), the Kapı S rule (A3),
the K4 bridge (A6), CAM geometry selection (A8), calibration extensions (A9), the
figure-6 case-selection algorithm (A10), the E1 decision rule (A11) and the E2
second-label metric scope (A12). Those belong to the locked stage-2 analysis plan or
to an open protocol decision; this module only tabulates recorded point estimates.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from sharpness_matters.ptx.utils.classification_eval import clopper_pearson_interval

from ptx3.config import FIXED_CAM_THRESHOLDS
from ptx3.xai.localization import dice_from_iou

PUBLICATION_VERSION = 1
SECTION_COHORTS: Dict[str, str] = {
    "e1": "holdout",
    "e2": "vindr_wide",
    "e3": "ptx498",
    "e4": "chexlocalize",
}
COHORT_SECTIONS = {cohort: section for section, cohort in SECTION_COHORTS.items()}
MODEL_ROLES = ("baseline", "fd")
DEFAULT_MODEL_LABELS = {"baseline": "baseline_cv", "fd": "optimize_fd"}
XAI_METHODS = ("g0", "hirescam", "l", "mean_mask")
REQUIRED_XAI_METHODS = ("g0", "l", "mean_mask")
OPTIONAL_XAI_METHODS = ("hirescam",)
FIXED_THRESHOLDS = tuple(float(value) for value in FIXED_CAM_THRESHOLDS)
XAI_METRICS = ("pixel_auprc", "hit", "miou_3", "dice_3")
XAI_PAIRS = (
    ("hirescam", "g0"),
    ("l", "g0"),
    ("hirescam", "mean_mask"),
    ("l", "mean_mask"),
)
VIEWS: Dict[str, Tuple[str, ...]] = {
    "e1": ("main",),
    "e2": ("main", "label_any", "test_subset"),
    "e4": ("main",),
}
OPEN_ITEMS: Dict[str, str] = {
    "A3": "Kapi S gecme kurali (p'siz on kosul) acik; bu modul sanity karari uretmez.",
    "A4": "Kapi B esigi ve pratik marjlar acik; bu modul marj kullanmaz.",
    "A6": "K4 koprusu (payda/FN/esik ortalamasi) acik; S13 ile birebir kiyas kurulmaz.",
    "A8": "CAM->GT geometrisi / L'nin G0 tensoru acik; bu modul hazir CSV'leri okur.",
    "A9": "Kalibrasyon kapsami (Brier otesi) acik; ek kalibrasyon olcusu uretilmez.",
    "A10": "Nitel vaka secim algoritmasi acik; Fig. 6 secimi uretilmez.",
    "A11": "E1 karar kurali (H2) acik; E1 tablolari betimseldir, karar tasimaz.",
    "A12": (
        "E2 ikinci etiket kuralinin metrik kapsami acik; label_any ek blokta "
        "verilir."
    ),
}


# --------------------------------------------------------------------- file helpers


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_file(path: Any, role: str, producer: str) -> Path:
    target = Path(path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(
            f"{role}: {target} was not found; it is written by {producer}"
        )
    return target


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _metrics_path(directory: Any, cohort: str, run_id: str, img_size: int) -> Path:
    return Path(directory) / str(run_id) / (
        "{}_metrics_{}_{}.json".format(cohort, run_id, int(img_size))
    )


def default_input_paths(
    baseline_prediction_dir: Any,
    fd_prediction_dir: Any,
    xai_root: Any,
    seed: int,
    run_id: str,
    img_size: int = 512,
) -> Dict[str, Dict[str, Any]]:
    """Resolve the recorded artifacts of one FD run from the pipeline's layout.

    Args:
        baseline_prediction_dir: B's own run directory (``report plan
            --baseline-dir``), holding ``<cohort>pred_densenet_<size>_ids.csv`` and
            ``<cohort>_metrics_densenet_<size>.json`` directly.
        fd_prediction_dir: the FD prediction root; outputs sit under ``<run_id>/``.
        xai_root: the ``xai final`` root; CSVs sit under ``seed_<seed>/``.

    Returns:
        The ``inputs`` mapping :func:`publish_report` consumes:
        ``predictions[cohort][role]``, ``metrics[cohort][role]`` for
        ``role in {"baseline", "fd"}``, and ``xai[cohort][method]`` for E3/E4.
        Paths are only formatted, not checked; :func:`publish_report` raises for a
        missing file the requested section needs.
    """
    from ptx3.report.plans import (
        BASELINE_RUN_ID,
        baseline_csv,
        prediction_csv,
        xai_csv,
    )

    paths: Dict[str, Dict[str, Any]] = {
        "predictions": {},
        "metrics": {},
        "xai": {},
    }
    for cohort in SECTION_COHORTS.values():
        # `baseline_prediction_dir` is B's own run directory (the `report plan
        # --baseline-dir` convention); `baseline_csv` already encodes the flat
        # layout and the fixed baseline run id.
        baseline_dir = Path(baseline_prediction_dir)
        paths["predictions"][cohort] = {
            "baseline": baseline_csv(baseline_prediction_dir, cohort, img_size),
            "fd": prediction_csv(fd_prediction_dir, cohort, run_id, img_size),
        }
        paths["metrics"][cohort] = {
            "baseline": str(
                baseline_dir
                / "{}_metrics_{}_{}.json".format(
                    cohort, BASELINE_RUN_ID, int(img_size)
                )
            ),
            "fd": str(_metrics_path(fd_prediction_dir, cohort, run_id, img_size)),
        }
    for cohort in ("ptx498", "chexlocalize"):
        paths["xai"][cohort] = {
            method: xai_csv(xai_root, seed, cohort, method)
            for method in XAI_METHODS
        }
    return paths


# ------------------------------------------------------------------------ reading


def _read_predictions(path: Path, role: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"image_id": str})
    required = {"image_id", "label", "prob"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{role} {path}: missing column(s) {missing}")
    if frame["image_id"].duplicated().any():
        duplicated = frame.loc[frame["image_id"].duplicated(), "image_id"].tolist()
        raise ValueError(f"{role} {path}: duplicated image_id {duplicated[:5]}")
    if not np.isfinite(frame["prob"].to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{role} {path}: non-finite probabilities")
    if not np.isin(frame["label"].to_numpy(), (0, 1)).all():
        raise ValueError(f"{role} {path}: labels must be binary {{0, 1}}")
    return frame


def _read_metrics(path: Path, role: str) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"{role} {path}: metrics JSON must be an object")
    if "tau" not in payload:
        raise RuntimeError(f"{role} {path}: metrics JSON has no 'tau'")
    return payload


def _read_xai(path: Path, method: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"image_id": str})
    required = {
        "image_id",
        "method",
        "threshold",
        "iou",
        "hit",
        "pixel_auprc",
        "coverage",
        "area_tertile",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"XAI {path}: missing column(s) {missing}")
    found = set(frame["method"].astype(str))
    if found != {method}:
        raise RuntimeError(
            f"XAI {path}: method column is {sorted(found)}, expected {method!r}"
        )
    return frame


def _read_baseline_xai(path: Path) -> pd.DataFrame:
    """Stage 2's ``saliency_<dataset>_<model>_<img>_main.csv`` (no method/dice)."""
    frame = pd.read_csv(path, dtype={"image_id": str})
    required = {
        "image_id",
        "threshold",
        "iou",
        "hit",
        "pixel_auprc",
        "coverage",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"baseline XAI {path}: missing column(s) {missing}")
    return frame


# ------------------------------------------------------------------- classification


def _view_frame(
    cohort: str, view: str, frame: pd.DataFrame, metrics: Dict[str, Any]
) -> Tuple[pd.DataFrame, str, float, Dict[str, Any], Dict[str, Any]]:
    """The view's rows, label column, locked tau, confusion block and ranking block."""
    if view == "main":
        return (
            frame,
            "label",
            float(metrics["tau"]),
            metrics,
            {
                "auroc": metrics.get("auc"),
                "auroc_ci": metrics.get("auroc_ci"),
                "auprc": metrics.get("auprc"),
                "auprc_ci": metrics.get("auprc_ci"),
                "n_pos": metrics.get("n_pos"),
                "prevalence": metrics.get("prevalence"),
            },
        )
    if view == "label_any":
        if "label_any" not in frame.columns:
            raise KeyError(f"{cohort}: the prediction CSV has no 'label_any' column")
        block = metrics.get("label_any")
        if not isinstance(block, dict) or not isinstance(block.get("tau"), dict):
            raise RuntimeError(
                f"{cohort}: metrics JSON has no 'label_any.tau' block"
            )
        tau_block = block["tau"]
        rows = frame.assign(label=frame["label_any"].astype(int))
        return (
            rows,
            "label",
            float(tau_block["threshold"]),
            tau_block,
            {
                "auroc": block.get("auroc"),
                "auroc_ci": block.get("auroc_ci"),
                "auprc": block.get("auprc"),
                "auprc_ci": None,
                "n_pos": block.get("n_pos"),
                "prevalence": block.get("prevalence"),
            },
        )
    if view == "test_subset":
        if "split" not in frame.columns:
            raise KeyError(f"{cohort}: the prediction CSV has no 'split' column")
        block = metrics.get("subset_test")
        if not isinstance(block, dict):
            raise RuntimeError(f"{cohort}: metrics JSON has no 'subset_test' block")
        rows = frame.loc[frame["split"].astype(str) == "test"].copy()
        if rows.empty:
            raise RuntimeError(f"{cohort}: the 'test' split is empty")
        return (
            rows,
            "label",
            float(block["threshold"]),
            block,
            {
                "auroc": None,
                "auroc_ci": None,
                "auprc": None,
                "auprc_ci": None,
                "n_pos": block.get("n_pos"),
                "prevalence": block.get("prevalence"),
            },
        )
    raise ValueError(f"unknown classification view {view!r}")


def _confusion(labels: np.ndarray, probs: np.ndarray, tau: float) -> Tuple[int, ...]:
    decision = probs >= float(tau)
    truth = labels == 1
    return (
        int(np.count_nonzero(decision & truth)),
        int(np.count_nonzero(decision & ~truth)),
        int(np.count_nonzero(~decision & truth)),
        int(np.count_nonzero(~decision & ~truth)),
    )


def _check_recorded_counts(
    source: str, block: Dict[str, Any], computed: Tuple[int, ...]
) -> None:
    keys = ("tp", "fp", "fn", "tn")
    missing = [key for key in keys if key not in block]
    if missing:
        raise RuntimeError(f"{source}: metrics block lacks confusion key(s) {missing}")
    recorded = tuple(int(block[key]) for key in keys)
    if recorded != computed:
        raise RuntimeError(
            f"{source}: metrics.json confusion {recorded} disagrees with the "
            f"prediction CSV {computed}; the artifact is stale or misaligned"
        )


def _curve_tables(
    labels: np.ndarray, probs: np.ndarray
) -> Tuple[pd.DataFrame, pd.DataFrame, float, float]:
    if np.unique(labels).size < 2:
        raise RuntimeError("ROC/PR are undefined for a single-class view")
    fpr, tpr, roc_thresholds = roc_curve(
        labels, probs, drop_intermediate=False
    )
    precision, recall, pr_thresholds = precision_recall_curve(labels, probs)
    roc = pd.DataFrame(
        {
            "fpr": fpr,
            "tpr": tpr,
            "threshold": np.where(
                np.isfinite(roc_thresholds), roc_thresholds, np.nan
            ),
        }
    )
    pr = pd.DataFrame(
        {
            "recall": recall,
            "precision": precision,
            "threshold": np.concatenate(
                [pr_thresholds, np.asarray([np.nan], dtype=np.float64)]
            ),
        }
    )
    return (
        roc,
        pr,
        float(roc_auc_score(labels, probs)),
        float(average_precision_score(labels, probs)),
    )


def _ci_pair(value: Any) -> Tuple[Optional[float], Optional[float]]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None, None
    low, high = value
    return (
        None if low is None else float(low),
        None if high is None else float(high),
    )


def _classification_block(
    section: str,
    cohort: str,
    loaded: Dict[str, Any],
    model_labels: Mapping[str, str],
    out_dir: Path,
    artifacts: List[Dict[str, Any]],
    curve_store: Dict[str, Dict[str, Any]],
) -> None:
    frames = loaded["predictions"][cohort]
    metrics = loaded["metrics"][cohort]
    for view in VIEWS[section]:
        roc_frames: Dict[str, pd.DataFrame] = {}
        pr_frames: Dict[str, pd.DataFrame] = {}
        confusion_rows: List[Dict[str, Any]] = []
        summary_rows: List[Dict[str, Any]] = []
        for role in MODEL_ROLES:
            label = str(model_labels[role])
            rows, label_col, tau, block, ranking = _view_frame(
                f"{section} {role}", view, frames[role], metrics[role]
            )
            labels = rows[label_col].to_numpy(dtype=int)
            probs = rows["prob"].to_numpy(dtype=np.float64)
            computed = _confusion(labels, probs, tau)
            _check_recorded_counts(
                f"{section} {view} {role} ({cohort})", block, computed
            )
            roc, pr, auroc, auprc = _curve_tables(labels, probs)
            roc.insert(0, "model", label)
            pr.insert(0, "model", label)
            roc.insert(0, "view", view)
            pr.insert(0, "view", view)
            roc.insert(0, "cohort", section.upper())
            pr.insert(0, "cohort", section.upper())
            pr["prevalence"] = float(np.count_nonzero(labels == 1)) / labels.size
            roc_frames[role] = roc
            pr_frames[role] = pr

            recorded_auroc = ranking.get("auroc")
            recorded_auprc = ranking.get("auprc")
            if recorded_auroc is not None and not np.isclose(
                float(recorded_auroc), auroc, atol=1e-9
            ):
                raise RuntimeError(
                    f"{section} {view} {role}: metrics AUROC {recorded_auroc} "
                    f"disagrees with the prediction CSV {auroc}"
                )
            if recorded_auprc is not None and not np.isclose(
                float(recorded_auprc), auprc, atol=1e-9
            ):
                raise RuntimeError(
                    f"{section} {view} {role}: metrics AUPRC {recorded_auprc} "
                    f"disagrees with the prediction CSV {auprc}"
                )
            auroc_ci = _ci_pair(ranking.get("auroc_ci"))
            auprc_ci = _ci_pair(ranking.get("auprc_ci"))
            tp, fp, fn, tn = computed
            n_pos, n_neg = tp + fn, tn + fp
            summary_rows.append(
                {
                    "cohort": section.upper(),
                    "view": view,
                    "model": label,
                    "n": int(labels.size),
                    "n_pos": int(n_pos),
                    "n_neg": int(n_neg),
                    "prevalence": float(n_pos) / float(labels.size),
                    "auroc": auroc,
                    "auroc_ci_low": auroc_ci[0],
                    "auroc_ci_high": auroc_ci[1],
                    "auprc": auprc,
                    "auprc_ci_low": auprc_ci[0],
                    "auprc_ci_high": auprc_ci[1],
                    "auroc_source": (
                        "metrics_json" if recorded_auroc is not None else "computed"
                    ),
                    "auprc_source": (
                        "metrics_json" if recorded_auprc is not None else "computed"
                    ),
                    "tau": float(tau),
                }
            )
            sensitivity = block.get("sensitivity")
            specificity = block.get("specificity")
            sens_ci = _ci_pair(block.get("sensitivity_ci"))
            spec_ci = _ci_pair(block.get("specificity_ci"))
            confusion_rows.append(
                {
                    "cohort": section.upper(),
                    "view": view,
                    "model": label,
                    "tau": float(tau),
                    "n": int(labels.size),
                    "n_pos": int(n_pos),
                    "n_neg": int(n_neg),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                    "sensitivity": (
                        float(sensitivity)
                        if sensitivity is not None
                        else (float(tp) / n_pos if n_pos else None)
                    ),
                    "sensitivity_ci_low": sens_ci[0],
                    "sensitivity_ci_high": sens_ci[1],
                    "specificity": (
                        float(specificity)
                        if specificity is not None
                        else (float(tn) / n_neg if n_neg else None)
                    ),
                    "specificity_ci_low": spec_ci[0],
                    "specificity_ci_high": spec_ci[1],
                    "ppv": block.get("ppv"),
                    "npv": block.get("npv"),
                    "acc": block.get("acc"),
                }
            )

        roc_all = pd.concat(roc_frames.values(), ignore_index=True)
        pr_all = pd.concat(pr_frames.values(), ignore_index=True)
        _write_frame(roc_all, out_dir / f"{section}_{view}_roc.csv", artifacts,
                     kind="roc", section=section, view=view)
        _write_frame(pr_all, out_dir / f"{section}_{view}_pr.csv", artifacts,
                     kind="pr", section=section, view=view)
        _write_frame(pd.DataFrame(confusion_rows),
                     out_dir / f"{section}_{view}_confusion.csv", artifacts,
                     kind="confusion", section=section, view=view)
        _write_frame(pd.DataFrame(summary_rows),
                     out_dir / f"{section}_{view}_summary.csv", artifacts,
                     kind="summary", section=section, view=view)
        curve_store.setdefault(section, {})[view] = {
            "roc": roc_frames,
            "pr": pr_frames,
            "summary": summary_rows,
            "confusion": confusion_rows,
        }


# ------------------------------------------------------------------------- XAI


def _xai_per_image(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per image with fixed-threshold overlap aggregates (A7)."""
    fixed = tuple(sorted(FIXED_THRESHOLDS))
    records: List[Dict[str, Any]] = []
    for image_id, group in frame.groupby("image_id", sort=True):
        thresholds = tuple(sorted({float(value) for value in group["threshold"]}))
        if thresholds != fixed:
            raise RuntimeError(
                f"XAI image {image_id}: thresholds {thresholds} are not the fixed "
                f"A7 set {list(fixed)}"
            )
        if group.shape[0] != len(fixed):
            raise RuntimeError(
                f"XAI image {image_id}: {group.shape[0]} rows for {len(fixed)} "
                "fixed thresholds"
            )
        by_threshold = {
            float(row["threshold"]): row for _, row in group.iterrows()
        }
        hit_values = {float(value) for value in group["hit"]}
        auprc_values = {float(value) for value in group["pixel_auprc"]}
        tertiles = {int(value) for value in group["area_tertile"]}
        if len(hit_values) != 1 or len(auprc_values) != 1:
            raise RuntimeError(
                f"XAI image {image_id}: hit/pixel_auprc must be constant across "
                "the fixed threshold rows"
            )
        if len(tertiles) != 1 or not tertiles <= {0, 1, 2}:
            raise RuntimeError(
                f"XAI image {image_id}: area_tertile must be one of 0/1/2"
            )
        ious = [float(by_threshold[value]["iou"]) for value in fixed]
        if "dice" in group.columns:
            recorded_dice = [
                float(by_threshold[value]["dice"]) for value in fixed
            ]
            expected_dice = [dice_from_iou(value) for value in ious]
            if not np.allclose(recorded_dice, expected_dice, atol=1e-9, rtol=0):
                raise RuntimeError(
                    f"XAI image {image_id}: recorded Dice is not 2*IoU/(1+IoU)"
                )
            dice_scores = recorded_dice
        else:
            dice_scores = [dice_from_iou(value) for value in ious]
        records.append(
            {
                "image_id": str(image_id),
                "hit": float(next(iter(hit_values))),
                "pixel_auprc": float(next(iter(auprc_values))),
                "miou_3": float(np.mean(ious)),
                "miou_at_0_5": float(by_threshold[0.5]["iou"]),
                "dice_3": float(np.mean(dice_scores)),
                "dice_at_0_5": float(by_threshold[0.5]["dice"])
                if "dice" in group.columns
                else dice_from_iou(float(by_threshold[0.5]["iou"])),
                "coverage_at_0_5": float(by_threshold[0.5]["coverage"]),
                "area_tertile": int(next(iter(tertiles))),
                "area_fraction": float(by_threshold[0.5]["area_fraction"]),
            }
        )
    return pd.DataFrame(records)


def _xai_summary_rows(
    section: str,
    method_scores: Dict[str, pd.DataFrame],
    status: Dict[str, str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for method in XAI_METHODS:
        scores = method_scores.get(method)
        if scores is None:
            rows.append(
                {
                    "cohort": section.upper(),
                    "method": method,
                    "n_images": 0,
                    "status": status.get(method, "not_tested"),
                    "pixel_auprc_mean": None,
                    "hit_rate": None,
                    "miou_3_mean": None,
                    "miou_at_0_5_mean": None,
                    "dice_3_mean": None,
                    "dice_at_0_5_mean": None,
                    "mean_coverage_at_0_5": None,
                }
            )
            continue
        rows.append(
            {
                "cohort": section.upper(),
                "method": method,
                "n_images": int(scores.shape[0]),
                "status": "ok",
                "pixel_auprc_mean": float(scores["pixel_auprc"].mean()),
                "hit_rate": float(scores["hit"].mean()),
                "miou_3_mean": float(scores["miou_3"].mean()),
                "miou_at_0_5_mean": float(scores["miou_at_0_5"].mean()),
                "dice_3_mean": float(scores["dice_3"].mean()),
                "dice_at_0_5_mean": float(scores["dice_at_0_5"].mean()),
                "mean_coverage_at_0_5": float(scores["coverage_at_0_5"].mean()),
            }
        )
    return rows


def _xai_area_rows(
    section: str,
    method_scores: Dict[str, pd.DataFrame],
    status: Dict[str, str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for method in XAI_METHODS:
        scores = method_scores.get(method)
        for tertile in (0, 1, 2):
            if scores is None:
                rows.append(
                    {
                        "cohort": section.upper(),
                        "method": method,
                        "area_tertile": tertile,
                        "n_images": 0,
                        "status": status.get(method, "not_tested"),
                        "pixel_auprc_mean": None,
                        "hit_rate": None,
                        "miou_3_mean": None,
                        "dice_3_mean": None,
                    }
                )
                continue
            group = scores.loc[scores["area_tertile"] == tertile]
            rows.append(
                {
                    "cohort": section.upper(),
                    "method": method,
                    "area_tertile": tertile,
                    "n_images": int(group.shape[0]),
                    "status": "ok",
                    "pixel_auprc_mean": (
                        float(group["pixel_auprc"].mean()) if not group.empty else None
                    ),
                    "hit_rate": (
                        float(group["hit"].mean()) if not group.empty else None
                    ),
                    "miou_3_mean": (
                        float(group["miou_3"].mean()) if not group.empty else None
                    ),
                    "dice_3_mean": (
                        float(group["dice_3"].mean()) if not group.empty else None
                    ),
                }
            )
    return rows


def _paired_difference(
    method: pd.DataFrame, reference: pd.DataFrame, metric: str
) -> Tuple[int, Optional[float]]:
    if method.empty or reference.empty:
        return 0, None
    merged = method[["image_id", metric]].merge(
        reference[["image_id", metric]],
        on="image_id",
        how="inner",
        suffixes=("_method", "_reference"),
    )
    if merged.shape[0] != method.shape[0] or merged.shape[0] != reference.shape[0]:
        raise RuntimeError(
            f"paired XAI difference needs identical image sets, got "
            f"{method.shape[0]} and {reference.shape[0]} with "
            f"{merged.shape[0]} shared images"
        )
    difference = (
        merged[f"{metric}_method"].to_numpy(dtype=np.float64)
        - merged[f"{metric}_reference"].to_numpy(dtype=np.float64)
    )
    return int(difference.size), float(difference.mean())


def _xai_difference_rows(
    section: str, method_scores: Dict[str, pd.DataFrame]
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for method, reference in XAI_PAIRS:
        if method not in method_scores or reference not in method_scores:
            continue
        for tertile in (None, 0, 1, 2):
            if tertile is None:
                method_rows = method_scores[method]
                reference_rows = method_scores[reference]
            else:
                method_rows = method_scores[method].loc[
                    method_scores[method]["area_tertile"] == tertile
                ]
                reference_rows = method_scores[reference].loc[
                    method_scores[reference]["area_tertile"] == tertile
                ]
            for metric in XAI_METRICS:
                n, mean = _paired_difference(method_rows, reference_rows, metric)
                rows.append(
                    {
                        "cohort": section.upper(),
                        "comparison": "{} - {}".format(method, reference),
                        "area_tertile": tertile,
                        "metric": metric,
                        "n_images": n,
                        "mean_difference": mean,
                        "direction": "positive = method higher",
                    }
                )
    return rows


def _xai_block(
    section: str,
    cohort: str,
    loaded: Dict[str, Any],
    out_dir: Path,
    artifacts: List[Dict[str, Any]],
    notes: List[str],
) -> None:
    frames = loaded["xai"][cohort]
    method_scores: Dict[str, pd.DataFrame] = {}
    status: Dict[str, str] = {}
    for method, frame in frames.items():
        if method == "baseline_g0":
            continue
        if frame is None:
            status[method] = "not_tested"
            notes.append(
                f"{section.upper()} {method}: no CSV; recorded not_tested (the H "
                "identity gate failed, so this is not a zero)."
            )
            continue
        method_scores[method] = _xai_per_image(frame)
        status[method] = "ok"
    _write_frame(
        pd.DataFrame(_xai_summary_rows(section, method_scores, status)),
        out_dir / f"{section}_xai_summary.csv",
        artifacts,
        kind="xai_summary",
        section=section,
    )
    _write_frame(
        pd.DataFrame(_xai_area_rows(section, method_scores, status)),
        out_dir / f"{section}_xai_by_area.csv",
        artifacts,
        kind="xai_by_area",
        section=section,
    )
    _write_frame(
        pd.DataFrame(_xai_difference_rows(section, method_scores)),
        out_dir / f"{section}_xai_differences.csv",
        artifacts,
        kind="xai_differences",
        section=section,
    )


def _baseline_xai_scores(
    frame: pd.DataFrame, mapping: pd.DataFrame
) -> pd.DataFrame:
    """Per-image baseline-G0 scores with the FD g0 tertile mapping."""
    merged = frame.merge(
        mapping, on="image_id", how="left", validate="many_to_one"
    )
    if merged["area_tertile"].isna().any():
        missing = merged.loc[merged["area_tertile"].isna(), "image_id"].unique()
        raise RuntimeError(
            "baseline XAI image_id(s) {} have no area tertile in ptx498_g0.csv".format(
                list(missing[:5])
            )
        )
    merged["area_tertile"] = merged["area_tertile"].astype(int)
    return _xai_per_image(merged)


def _xai_system_comparison_rows(
    section: str,
    baseline_scores: pd.DataFrame,
    fd_g0_scores: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """Paired baseline-CV G0 vs optimize-FD G0 (figure doc table line 237)."""
    rows: List[Dict[str, Any]] = []
    for tertile in (None, 0, 1, 2):
        if tertile is None:
            baseline_group = baseline_scores
            fd_group = fd_g0_scores
        else:
            baseline_group = baseline_scores.loc[
                baseline_scores["area_tertile"] == tertile
            ]
            fd_group = fd_g0_scores.loc[fd_g0_scores["area_tertile"] == tertile]
        for metric in XAI_METRICS:
            n, difference = _paired_difference(fd_group, baseline_group, metric)
            rows.append(
                {
                    "cohort": section.upper(),
                    "area_tertile": tertile,
                    "metric": metric,
                    "n_images": n,
                    "baseline_cv_g0_mean": (
                        float(baseline_group[metric].mean())
                        if not baseline_group.empty
                        else None
                    ),
                    "optimize_fd_g0_mean": (
                        float(fd_group[metric].mean()) if not fd_group.empty else None
                    ),
                    "mean_difference": difference,
                    "direction": "positive = optimize-FD higher",
                }
            )
    return rows


# --------------------------------------------------------------------------- E3


def _e3_sensitivity(
    loaded: Dict[str, Any],
    model_labels: Mapping[str, str],
    out_dir: Path,
    artifacts: List[Dict[str, Any]],
) -> None:
    cohort = "ptx498"
    frames = loaded["predictions"][cohort]
    metrics = loaded["metrics"][cohort]
    rows: List[Dict[str, Any]] = []
    for role in MODEL_ROLES:
        label = str(model_labels[role])
        frame = frames[role]
        payload = metrics[role]
        labels = frame["label"].to_numpy(dtype=int)
        probs = frame["prob"].to_numpy(dtype=np.float64)
        if int(labels.size) != int(payload.get("n", -1)):
            raise RuntimeError(
                f"E3 {role}: metrics n={payload.get('n')} does not match the "
                f"prediction CSV n={labels.size}"
            )
        if not np.all(labels == 1):
            raise RuntimeError(
                f"E3 {role}: PTX-498 must be all-positive; found non-positive rows"
            )
        if int(payload.get("n_pos", -1)) != int(labels.size):
            raise RuntimeError(
                f"E3 {role}: metrics n_pos={payload.get('n_pos')} is not the "
                f"all-positive n={labels.size}"
            )
        points = (
            ("tau", payload),
            ("0.5", payload.get("threshold_0_5")),
        )
        for point_name, block in points:
            if not isinstance(block, dict):
                raise RuntimeError(
                    f"E3 {role}: metrics JSON has no '{point_name}' block"
                )
            threshold = (
                float(payload["tau"])
                if point_name == "tau"
                else float(block["threshold"])
            )
            recorded = (
                int(block["tp"]),
                int(block["fn"]),
            )
            decision = probs >= threshold
            computed = (
                int(np.count_nonzero(decision)),
                int(np.count_nonzero(~decision)),
            )
            if recorded != computed:
                raise RuntimeError(
                    f"E3 {role} {point_name}: metrics TP/FN {recorded} disagrees "
                    f"with the prediction CSV {computed}"
                )
            ci = _ci_pair(block.get("sensitivity_ci"))
            rows.append(
                {
                    "cohort": "E3",
                    "model": label,
                    "operating_point": point_name,
                    "threshold": threshold,
                    "n": int(labels.size),
                    "tp": recorded[0],
                    "fn": recorded[1],
                    "sensitivity": block.get("sensitivity"),
                    "sensitivity_ci_low": ci[0],
                    "sensitivity_ci_high": ci[1],
                }
            )
    _write_frame(
        pd.DataFrame(rows),
        out_dir / "e3_sensitivity.csv",
        artifacts,
        kind="e3_sensitivity",
        section="e3",
    )


def _area_mapping(loaded: Dict[str, Any]) -> pd.DataFrame:
    g0 = loaded["xai"]["ptx498"].get("g0")
    if g0 is None:
        raise FileNotFoundError(
            "E3 lesion-size tables need ptx498_g0.csv (it carries the locked GT-area "
            "tertile); it is written by `ptx3 xai final`"
        )
    scores = _xai_per_image(g0)
    return scores[["image_id", "area_tertile", "area_fraction"]]


def _e3_sensitivity_by_area(
    loaded: Dict[str, Any],
    model_labels: Mapping[str, str],
    out_dir: Path,
    artifacts: List[Dict[str, Any]],
) -> None:
    mapping = _area_mapping(loaded)
    rows: List[Dict[str, Any]] = []
    for role in MODEL_ROLES:
        label = str(model_labels[role])
        frame = loaded["predictions"]["ptx498"][role]
        payload = loaded["metrics"]["ptx498"][role]
        joined = frame.merge(mapping, on="image_id", how="left", validate="one_to_one")
        if joined["area_tertile"].isna().any():
            missing = joined.loc[
                joined["area_tertile"].isna(), "image_id"
            ].tolist()
            raise RuntimeError(
                f"E3 {role}: image_id(s) {missing[:5]} have no area tertile in "
                "ptx498_g0.csv"
            )
        joined["area_tertile"] = joined["area_tertile"].astype(int)
        points = (
            ("tau", payload),
            ("0.5", payload.get("threshold_0_5")),
        )
        for point_name, block in points:
            if not isinstance(block, dict):
                raise RuntimeError(
                    f"E3 {role}: metrics JSON has no '{point_name}' block"
                )
            threshold = (
                float(payload["tau"])
                if point_name == "tau"
                else float(block["threshold"])
            )
            for tertile in (0, 1, 2):
                group = joined.loc[joined["area_tertile"] == tertile]
                n = int(group.shape[0])
                if n == 0:
                    rows.append(
                        {
                            "cohort": "E3",
                            "model": label,
                            "operating_point": point_name,
                            "threshold": threshold,
                            "area_tertile": tertile,
                            "n": 0,
                            "tp": None,
                            "fn": None,
                            "sensitivity": None,
                            "sensitivity_ci_low": None,
                            "sensitivity_ci_high": None,
                        }
                    )
                    continue
                tp = int(np.count_nonzero(group["prob"].to_numpy() >= threshold))
                fn = n - tp
                low, high = clopper_pearson_interval(tp, n)
                rows.append(
                    {
                        "cohort": "E3",
                        "model": label,
                        "operating_point": point_name,
                        "threshold": threshold,
                        "area_tertile": tertile,
                        "n": n,
                        "tp": tp,
                        "fn": fn,
                        "sensitivity": float(tp) / float(n),
                        "sensitivity_ci_low": low,
                        "sensitivity_ci_high": high,
                    }
                )
    _write_frame(
        pd.DataFrame(rows),
        out_dir / "e3_sensitivity_by_area.csv",
        artifacts,
        kind="e3_sensitivity_by_area",
        section="e3",
    )


# ------------------------------------------------------------------------ writing


def _write_frame(
    frame: pd.DataFrame,
    path: Path,
    artifacts: List[Dict[str, Any]],
    **meta: Any,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    record = {
        "path": str(path),
        "rows": int(frame.shape[0]),
        "sha256": _sha256_file(path),
    }
    record.update(meta)
    artifacts.append(record)


def _prepare_output_dir(output_dir: Any, overwrite: bool) -> Path:
    out = Path(output_dir).expanduser()
    if out.exists():
        if not out.is_dir():
            raise RuntimeError(f"output path {out} exists and is not a directory")
        if any(out.iterdir()) and not overwrite:
            raise RuntimeError(
                f"output directory {out} is not empty; pass overwrite=True to "
                "replace the derived files (they are not locked artifacts)"
            )
    out.mkdir(parents=True, exist_ok=True)
    return out


# ------------------------------------------------------------------------- figures


def _save_roc_pr_figure(
    path: Path,
    panels: Sequence[Dict[str, Any]],
    model_labels: Mapping[str, str],
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    ncols = max(1, len(panels))
    fig, axes = plt.subplots(2, ncols, figsize=(5.2 * ncols, 8.4), squeeze=False)
    colors = {"baseline": "#1f5fa8", "fd": "#c0392b"}
    for column, panel in enumerate(panels):
        roc_axis = axes[0][column]
        pr_axis = axes[1][column]
        for role in MODEL_ROLES:
            label = str(model_labels[role])
            roc = panel["roc"][role]
            pr = panel["pr"][role]
            roc_axis.plot(
                roc["fpr"].to_numpy(dtype=float),
                roc["tpr"].to_numpy(dtype=float),
                color=colors[role],
                linewidth=1.5,
                label=label,
            )
            pr_axis.plot(
                pr["recall"].to_numpy(dtype=float),
                pr["precision"].to_numpy(dtype=float),
                color=colors[role],
                linewidth=1.5,
                label=label,
            )
        roc_axis.plot([0, 1], [0, 1], color="#888888", linestyle=":", linewidth=1)
        roc_axis.set_title(f"{panel['title']} — ROC")
        roc_axis.set_xlabel("1 − specificity")
        roc_axis.set_ylabel("sensitivity")
        roc_axis.set_xlim(0.0, 1.0)
        roc_axis.set_ylim(0.0, 1.0)
        roc_axis.legend(loc="lower right", fontsize=8, frameon=False)
        pr_axis.axhline(
            float(panel["prevalence"]),
            color="#888888",
            linestyle=":",
            linewidth=1,
            label=f"prevalence {panel['prevalence']:.3f}",
        )
        pr_axis.set_title(f"{panel['title']} — PR")
        pr_axis.set_xlabel("recall")
        pr_axis.set_ylabel("precision")
        pr_axis.set_xlim(0.0, 1.0)
        pr_axis.set_ylim(0.0, 1.05)
        pr_axis.legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _save_confusion_figure(
    path: Path,
    panels: Sequence[Dict[str, Any]],
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    ncols = max(1, len(panels))
    fig, axes = plt.subplots(1, ncols, figsize=(4.2 * ncols, 4.4), squeeze=False)
    for column, panel in enumerate(panels):
        axis = axes[0][column]
        row = panel["row"]
        matrix = np.asarray(
            [[row["tn"], row["fp"]], [row["fn"], row["tp"]]],
            dtype=np.float64,
        )
        totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix, totals, out=np.zeros_like(matrix), where=totals != 0
        )
        axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(2):
            for j in range(2):
                axis.text(
                    j,
                    i,
                    "{:.0f}\n{:.1%}".format(matrix[i, j], normalized[i, j]),
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="black" if normalized[i, j] < 0.6 else "white",
                )
        axis.set_xticks([0, 1])
        axis.set_yticks([0, 1])
        axis.set_xticklabels(["pred −", "pred +"])
        axis.set_yticklabels(["true −", "true +"])
        axis.set_title(
            "{} (τ={:.3g})".format(panel["title"], float(row["tau"]))
        )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _emit_classification_figures(
    sections: Sequence[str],
    curve_store: Dict[str, Dict[str, Any]],
    model_labels: Mapping[str, str],
    out_dir: Path,
    artifacts: List[Dict[str, Any]],
    notes: List[str],
) -> None:
    present = [section for section in ("e1", "e2") if section in sections]
    if present and all(section in curve_store for section in present):
        panels = []
        for section in present:
            block = curve_store[section]["main"]
            summary = {row["model"]: row for row in block["summary"]}
            panels.append(
                {
                    "title": section.upper(),
                    "roc": block["roc"],
                    "pr": block["pr"],
                    "prevalence": (
                        summary[str(model_labels["baseline"])]["prevalence"]
                    ),
                }
            )
        fig_path = out_dir / "figures" / "fig3_roc_pr.png"
        _save_roc_pr_figure(fig_path, panels, model_labels)
        artifacts.append(
            {
                "path": str(fig_path),
                "kind": "figure",
                "section": "+".join(present),
                "sha256": _sha256_file(fig_path),
            }
        )
        confusion_panels = []
        for section in present:
            for row in curve_store[section]["main"]["confusion"]:
                confusion_panels.append(
                    {
                        "title": "{} {}".format(section.upper(), row["model"]),
                        "row": row,
                    }
                )
        fig_path = out_dir / "figures" / "fig4_confusion.png"
        _save_confusion_figure(fig_path, confusion_panels)
        artifacts.append(
            {
                "path": str(fig_path),
                "kind": "figure",
                "section": "+".join(present),
                "sha256": _sha256_file(fig_path),
            }
        )
    if "e2" in sections and "e2" in curve_store:
        for view in ("label_any", "test_subset"):
            block = curve_store["e2"].get(view)
            if block is None:
                continue
            summary = {row["model"]: row for row in block["summary"]}
            panel = [
                {
                    "title": "E2 {}".format(view),
                    "roc": block["roc"],
                    "pr": block["pr"],
                    "prevalence": summary[str(model_labels["baseline"])][
                        "prevalence"
                    ],
                }
            ]
            fig_path = out_dir / "figures" / (
                "s_e2_{}_roc_pr.png".format(view)
            )
            _save_roc_pr_figure(fig_path, panel, model_labels)
            artifacts.append(
                {
                    "path": str(fig_path),
                    "kind": "figure",
                    "section": "e2/{}".format(view),
                    "sha256": _sha256_file(fig_path),
                }
            )
            fig_path = out_dir / "figures" / (
                "s_e2_{}_confusion.png".format(view)
            )
            _save_confusion_figure(
                fig_path,
                [
                    {
                        "title": "E2 {} {}".format(view, row["model"]),
                        "row": row,
                    }
                    for row in block["confusion"]
                ],
            )
            artifacts.append(
                {
                    "path": str(fig_path),
                    "kind": "figure",
                    "section": "e2/{}".format(view),
                    "sha256": _sha256_file(fig_path),
                }
            )
    if "e4" in sections and "e4" in curve_store:
        block = curve_store["e4"]["main"]
        summary = {row["model"]: row for row in block["summary"]}
        panel = [
            {
                "title": "E4 supplement",
                "roc": block["roc"],
                "pr": block["pr"],
                "prevalence": summary[str(model_labels["baseline"])]["prevalence"],
            }
        ]
        fig_path = out_dir / "figures" / "s_e4_cls_roc_pr.png"
        _save_roc_pr_figure(fig_path, panel, model_labels)
        artifacts.append(
            {
                "path": str(fig_path),
                "kind": "figure",
                "section": "e4",
                "sha256": _sha256_file(fig_path),
            }
        )
        fig_path = out_dir / "figures" / "s_e4_cls_confusion.png"
        _save_confusion_figure(
            fig_path,
            [
                {
                    "title": "E4 {} at locked τ".format(row["model"]),
                    "row": row,
                }
                for row in block["confusion"]
            ],
        )
        artifacts.append(
            {
                "path": str(fig_path),
                "kind": "figure",
                "section": "e4",
                "sha256": _sha256_file(fig_path),
            }
        )
    notes.append(
        "XAI figures are not drawn: the recorded CSVs carry point estimates only; "
        "gate/CI figures belong to the locked stage-2 analysis plan."
    )


# -------------------------------------------------------------------------- API


def _load_inputs(
    inputs: Mapping[str, Any],
    sections: Sequence[str],
) -> Dict[str, Any]:
    loaded: Dict[str, Any] = {"predictions": {}, "metrics": {}, "xai": {}}
    for section in sections:
        cohort = SECTION_COHORTS[section]
        for role in MODEL_ROLES:
            role_name = "baseline-CV" if role == "baseline" else "optimize-FD"
            try:
                pred_path = inputs["predictions"][cohort][role]
            except KeyError as error:
                raise KeyError(
                    f"inputs.predictions[{cohort!r}][{role!r}] is required for "
                    f"{section.upper()}"
                ) from error
            pred_path = _require_file(
                pred_path,
                f"{section.upper()} {role_name} predictions",
                "`ptx3 predict` for that cohort and run id",
            )
            loaded["predictions"].setdefault(cohort, {})[role] = _read_predictions(
                pred_path, f"{section.upper()} {role_name}"
            )
            try:
                metrics_path = inputs["metrics"][cohort][role]
            except KeyError as error:
                raise KeyError(
                    f"inputs.metrics[{cohort!r}][{role!r}] is required for "
                    f"{section.upper()}"
                ) from error
            metrics_path = _require_file(
                metrics_path,
                f"{section.upper()} {role_name} metrics",
                "`ptx3 predict` beside the prediction CSV",
            )
            loaded["metrics"].setdefault(cohort, {})[role] = _read_metrics(
                metrics_path, f"{section.upper()} {role_name}"
            )
        if section in ("e3", "e4"):
            cohort_xai = inputs.get("xai", {}).get(cohort, {})
            loaded["xai"][cohort] = {}
            for method in REQUIRED_XAI_METHODS:
                path = cohort_xai.get(method)
                if path is None:
                    raise KeyError(
                        f"inputs.xai[{cohort!r}][{method!r}] is required for "
                        f"{section.upper()}"
                    )
                path = _require_file(
                    path,
                    f"{section.upper()} XAI {method}",
                    f"`ptx3 xai final` ({cohort}_{method}.csv)",
                )
                loaded["xai"][cohort][method] = _read_xai(path, method)
            if cohort == "ptx498":
                baseline_path = cohort_xai.get("baseline_g0")
                if baseline_path is None or not Path(
                    baseline_path
                ).expanduser().is_file():
                    loaded["xai"][cohort]["baseline_g0"] = None
                else:
                    loaded["xai"][cohort]["baseline_g0"] = _read_baseline_xai(
                        Path(baseline_path)
                    )
            for method in OPTIONAL_XAI_METHODS:
                path = cohort_xai.get(method)
                if path is None or not Path(path).expanduser().is_file():
                    loaded["xai"][cohort][method] = None
                    continue
                identity_path = Path(path).expanduser().parent / "identity.json"
                if identity_path.is_file():
                    identity = json.loads(
                        identity_path.read_text(encoding="utf-8")
                    )
                    if str(identity.get("h_identity")) != "ok":
                        raise RuntimeError(
                            f"{path}: a HiResCAM CSV exists but {identity_path} "
                            f"records h_identity={identity.get('h_identity')!r}; "
                            "the H arm must stay not_tested"
                        )
                loaded["xai"][cohort][method] = _read_xai(Path(path), method)
    return loaded


def publish_report(
    inputs: Mapping[str, Any],
    output_dir: Any,
    *,
    sections: Sequence[str] = ("e1", "e2", "e3", "e4"),
    model_labels: Optional[Mapping[str, str]] = None,
    figures: bool = True,
    overwrite: bool = False,
    require_baseline_xai: bool = False,
) -> Dict[str, Any]:
    """Write the E1-E4 publication tables/figures from recorded artifacts.

    Args:
        inputs: the mapping :func:`default_input_paths` returns (or the same shape
            assembled by hand). Every file a requested section needs must exist; a
            missing one raises ``FileNotFoundError`` naming the producer.
        output_dir: target directory; refuses a non-empty directory unless
            ``overwrite=True``.
        sections: any of ``e1``, ``e2``, ``e3``, ``e4``.
        model_labels: display labels for the ``baseline``/``fd`` roles; defaults to
            ``baseline_cv`` / ``optimize_fd``.
        figures: also write PNG figures where the recorded data supports them.
        overwrite: replace an existing non-empty output directory's derived files.
        require_baseline_xai: raise when the optional E3 baseline-CV G0 score CSV
            (``inputs["xai"]["ptx498"]["baseline_g0"]``) is absent instead of
            recording the system comparison as not produced.

    Returns:
        The manifest dict (also written to ``publication_manifest.json``).
    """
    sections = tuple(dict.fromkeys(str(value).lower() for value in sections))
    unknown = [value for value in sections if value not in SECTION_COHORTS]
    if unknown:
        raise ValueError(
            f"unknown section(s) {unknown}; choose from {list(SECTION_COHORTS)}"
        )
    if not sections:
        raise ValueError("at least one section is required")
    labels = dict(DEFAULT_MODEL_LABELS)
    if model_labels:
        labels.update({str(key): str(value) for key, value in model_labels.items()})
    missing_roles = [role for role in MODEL_ROLES if role not in labels]
    if missing_roles:
        raise ValueError(f"model_labels lacks role(s) {missing_roles}")

    # Read and validate every required artifact before creating any output, so a
    # missing/misaligned input leaves no half-published directory behind.
    loaded = _load_inputs(inputs, sections)
    if (
        require_baseline_xai
        and "e3" in sections
        and loaded["xai"].get("ptx498", {}).get("baseline_g0") is None
    ):
        raise FileNotFoundError(
            "inputs['xai']['ptx498']['baseline_g0'] is required for the E3 "
            "baseline-CV G0 <-> optimize-FD G0 system comparison; it is stage 2's "
            "`saliency_<dataset>_<model>_<img>_main.csv`"
        )

    out_dir = _prepare_output_dir(output_dir, overwrite)
    artifacts: List[Dict[str, Any]] = []
    notes: List[str] = [
        "E3 is single-class (PTX-498): AUROC and specificity are undefined and are "
        "not produced.",
        "E4 is complementary/descriptive; it does not replace E2 or E3.",
        "E2 label_any and the official test subset are separate supplement blocks.",
        "Confusion matrices use p >= tau with each model's own locked tau; the "
        "recorded metrics.json cells were cross-checked against the CSVs.",
    ]
    curve_store: Dict[str, Dict[str, Any]] = {}

    if "e1" in sections:
        _classification_block(
            "e1", "holdout", loaded, labels, out_dir, artifacts, curve_store
        )
    if "e2" in sections:
        _classification_block(
            "e2", "vindr_wide", loaded, labels, out_dir, artifacts, curve_store
        )
    if "e3" in sections:
        _e3_sensitivity(loaded, labels, out_dir, artifacts)
        _e3_sensitivity_by_area(loaded, labels, out_dir, artifacts)
        _xai_block("e3", "ptx498", loaded, out_dir, artifacts, notes)
        baseline_xai = loaded["xai"]["ptx498"].get("baseline_g0")
        if baseline_xai is None:
            if require_baseline_xai:
                raise FileNotFoundError(
                    "inputs['xai']['ptx498']['baseline_g0'] is required for the "
                    "E3 baseline-CV G0 <-> optimize-FD G0 system comparison; it is "
                    "stage 2's `saliency_<dataset>_<model>_<img>_main.csv`"
                )
            notes.append(
                "E3 system comparison not produced: no baseline_g0 XAI score CSV was "
                "supplied (stage 2 `write_saliency_outputs` main CSV)."
            )
        else:
            mapping = _area_mapping(loaded)
            baseline_scores = _baseline_xai_scores(baseline_xai, mapping)
            fd_g0 = _xai_per_image(loaded["xai"]["ptx498"]["g0"])
            _write_frame(
                pd.DataFrame(
                    _xai_system_comparison_rows(
                        "e3", baseline_scores, fd_g0
                    )
                ),
                out_dir / "e3_xai_system_comparison.csv",
                artifacts,
                kind="e3_xai_system_comparison",
                section="e3",
            )
    if "e4" in sections:
        _classification_block(
            "e4", "chexlocalize", loaded, labels, out_dir, artifacts, curve_store
        )
        _xai_block("e4", "chexlocalize", loaded, out_dir, artifacts, notes)
    if figures:
        _emit_classification_figures(
            sections, curve_store, labels, out_dir, artifacts, notes
        )

    inputs_record: List[Dict[str, Any]] = []
    for cohort, roles in loaded["predictions"].items():
        for role, frame in roles.items():
            input_path = Path(inputs["predictions"][cohort][role])
            inputs_record.append(
                {
                    "role": f"{cohort}/{role}/predictions",
                    "path": str(input_path),
                    "rows": int(frame.shape[0]),
                    "sha256": _sha256_file(input_path),
                }
            )
    for cohort, roles in loaded["metrics"].items():
        for role, _payload in roles.items():
            input_path = Path(inputs["metrics"][cohort][role])
            inputs_record.append(
                {
                    "role": f"{cohort}/{role}/metrics",
                    "path": str(input_path),
                    "sha256": _sha256_file(input_path),
                }
            )
    for cohort, methods in loaded["xai"].items():
        for method, frame in methods.items():
            if frame is None:
                continue
            input_path = Path(inputs["xai"][cohort][method])
            inputs_record.append(
                {
                    "role": f"{cohort}/{method}/xai",
                    "path": str(input_path),
                    "rows": int(frame.shape[0]),
                    "sha256": _sha256_file(input_path),
                }
            )

    not_produced = [
        "gate p-values, bootstrap gates and arm decisions (A1/A2)",
        "gate margins and the Kapi B threshold (A4)",
        "Kapi S sanity verdict (A3)",
        "K4 decision-conditioned precision/coverage bridge (A6)",
        "CAM geometry / L G0 tensor selection (A8)",
        "calibration-in-the-large, slope and other A9 extensions",
        "figure-6 qualitative case selection (A10)",
        "E1 H2 decision rule (A11) and the E2 second-label metric scope (A12)",
        "XAI uncertainty intervals and gate figures (stage-2 analysis plan)",
    ]
    if (
        "e3" in sections
        and loaded["xai"].get("ptx498", {}).get("baseline_g0") is None
    ):
        not_produced.append(
            "the E3 baseline-CV+G0 <-> optimize-FD+G0 XAI system comparison: no "
            "baseline XAI score CSV was supplied"
        )
    manifest = {
        "publication_version": PUBLICATION_VERSION,
        "created_utc": _utc_now(),
        "sections": list(sections),
        "model_labels": {role: labels[role] for role in MODEL_ROLES},
        "inputs": inputs_record,
        "artifacts": artifacts,
        "open_items": OPEN_ITEMS,
        "notes": notes,
        "not_produced_here": not_produced,
    }
    manifest_path = out_dir / "publication_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_sha256"] = _sha256_file(manifest_path)
    return manifest


def publish_run(
    baseline_prediction_dir: Any,
    fd_prediction_dir: Any,
    xai_root: Any,
    seed: int,
    run_id: str,
    output_dir: Any,
    *,
    img_size: int = 512,
    sections: Sequence[str] = ("e1", "e2", "e3", "e4"),
    model_labels: Optional[Mapping[str, str]] = None,
    figures: bool = True,
    overwrite: bool = False,
    require_baseline_xai: bool = False,
    baseline_xai_csv: Optional[Any] = None,
) -> Dict[str, Any]:
    """Resolve the pipeline layout and call :func:`publish_report`.

    ``baseline_xai_csv`` is stage 2's per-image baseline-G0 main CSV
    (``saliency_<dataset>_<model>_<img>_main.csv``); when omitted the optional E3
    system comparison is recorded as not produced (or raises with
    ``require_baseline_xai=True``).
    """
    inputs = default_input_paths(
        baseline_prediction_dir,
        fd_prediction_dir,
        xai_root,
        seed,
        run_id,
        img_size=img_size,
    )
    if baseline_xai_csv is not None:
        inputs["xai"]["ptx498"]["baseline_g0"] = str(baseline_xai_csv)
    return publish_report(
        inputs,
        output_dir,
        sections=sections,
        model_labels=model_labels,
        figures=figures,
        overwrite=overwrite,
        require_baseline_xai=require_baseline_xai,
    )
