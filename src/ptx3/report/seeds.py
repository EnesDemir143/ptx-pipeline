"""Descriptive three-seed summary of the FD effect (protokol §5.3, §11.2).

For every FD seed the summary reports the pooled AUROC on the paired image set, the
difference against the frozen B baseline (``FD - B``) on the same images, the
three-seed mean and sample standard deviation, and an image-level paired bootstrap
interval for the **mean** seed difference. The bootstrap resamples images (the
independent unit of the classification endpoints) and, inside each resample, averages
only the seeds whose resample still holds both classes; ``n_used`` records that count.

No p-value is produced: the registered inferential comparison is stage 2's locked
``analysis`` plan, and this summary is descriptive (protokol §11.2).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CI_LEVEL = 0.95


def _read(frame_path: Union[str, Path]) -> pd.DataFrame:
    frame = pd.read_csv(frame_path, dtype={"image_id": str})
    required = {"image_id", "prob"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{frame_path}: missing column(s) {missing}")
    if frame["image_id"].duplicated().any():
        raise ValueError(f"{frame_path}: duplicated image_id")
    return frame


def _auroc(labels: np.ndarray, probs: np.ndarray) -> Optional[float]:
    if labels.size == 0 or np.unique(labels).size < 2:
        return None
    return float(roc_auc_score(labels, probs))


def summarize(
    baseline_csv: Union[str, Path],
    fd_csvs: Dict[int, Union[str, Path]],
    label_column: str = "label",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired per-seed AUROC/ΔAUC summary plus a bootstrap CI of the mean ΔAUC.

    Args:
        baseline_csv: stage-2 B prediction CSV (``image_id``, ``label``, ``prob``).
        fd_csvs: ``seed -> FD prediction CSV`` (``image_id``, ``prob``).
        label_column: label column of the baseline/seed CSVs.
        n_bootstrap: image-level paired bootstrap resamples.
        seed: bootstrap RNG seed (``xai.yaml``/``analysis`` bootstrap seed).

    Returns:
        ``{"per_seed", "mean_delta", "sd_delta", "mean_seed_delta_ci", ...}``.
    """
    if not fd_csvs:
        raise ValueError("summarize needs at least one FD seed CSV")
    if int(n_bootstrap) < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}")

    baseline = _read(baseline_csv)
    if label_column not in baseline.columns:
        raise KeyError(f"{baseline_csv}: missing label column {label_column!r}")
    baseline = baseline[["image_id", label_column, "prob"]].rename(
        columns={label_column: "label", "prob": "prob_b"}
    )
    labels = baseline["label"].to_numpy().astype(int)
    if np.unique(labels).size < 2:
        raise ValueError(f"{baseline_csv}: the paired set has a single class")

    ordered_seeds: List[int] = sorted(int(value) for value in fd_csvs)
    probs_by_seed: Dict[int, np.ndarray] = {}
    per_seed: List[Dict[str, Any]] = []
    for seed_value in ordered_seeds:
        frame = _read(fd_csvs[seed_value])
        # The seed file is paired by image_id, never by row position: its row order may
        # differ from the baseline's. `label_column` is also read from the seed file
        # (e.g. `label_any` for the E2-wide sensitivity view) so a label-rule mismatch is
        # caught after the merge, on aligned rows.
        columns = ["image_id", "prob"]
        has_labels = label_column in frame.columns
        if has_labels:
            columns.insert(1, label_column)
        merged = baseline.merge(
            frame[columns].rename(
                columns={label_column: "label_s", "prob": "prob_s"}
            ),
            on="image_id",
            how="inner",
            validate="one_to_one",
        )
        if len(merged) != len(baseline) or len(merged) != len(frame):
            raise ValueError(
                f"seed {seed_value}: {len(merged)} paired images, but the baseline has "
                f"{len(baseline)} and the seed CSV {len(frame)}; the comparison must be "
                "on one image set"
            )
        seed_labels = merged["label"].to_numpy().astype(int)
        if has_labels:
            seed_side = merged["label_s"].to_numpy().astype(int)
            mismatch = np.flatnonzero(seed_side != seed_labels)
            if mismatch.size:
                examples = [
                    (
                        str(merged["image_id"].iloc[index]),
                        int(seed_labels[index]),
                        int(seed_side[index]),
                    )
                    for index in mismatch[:5]
                ]
                raise ValueError(
                    f"{fd_csvs[seed_value]}: {label_column!r} disagrees with "
                    f"{baseline_csv} on {int(mismatch.size)} of {seed_labels.size} "
                    f"paired image(s); first (image_id, baseline, seed) = {examples}"
                )
        prob_b = merged["prob_b"].to_numpy().astype(float)
        prob_s = merged["prob_s"].to_numpy().astype(float)
        probs_by_seed[seed_value] = prob_s
        auroc_b = _auroc(seed_labels, prob_b)
        auroc_s = _auroc(seed_labels, prob_s)
        per_seed.append(
            {
                "seed": seed_value,
                "n": int(len(merged)),
                "n_pos": int(np.count_nonzero(seed_labels == 1)),
                "n_neg": int(np.count_nonzero(seed_labels == 0)),
                "auroc_baseline": auroc_b,
                "auroc_fd": auroc_s,
                "delta_auc": (
                    None if auroc_b is None or auroc_s is None else auroc_s - auroc_b
                ),
            }
        )

    deltas = [entry["delta_auc"] for entry in per_seed if entry["delta_auc"] is not None]
    mean_delta = float(np.mean(deltas)) if deltas else None
    sd_delta = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None

    rng = np.random.RandomState(int(seed))
    prob_b_all = baseline["prob_b"].to_numpy().astype(float)
    resampled_means: List[float] = []
    n_used: List[int] = []
    total = int(labels.size)
    for _ in range(int(n_bootstrap)):
        index = rng.randint(0, total, size=total)
        sample_labels = labels[index]
        if np.unique(sample_labels).size < 2:
            continue
        auroc_b = float(roc_auc_score(sample_labels, prob_b_all[index]))
        values: List[float] = []
        for seed_value in ordered_seeds:
            prob_s = probs_by_seed[seed_value][index]
            values.append(float(roc_auc_score(sample_labels, prob_s)) - auroc_b)
        if not values:
            continue
        resampled_means.append(float(np.mean(values)))
        n_used.append(len(values))

    ci = None
    if resampled_means:
        alpha = (1.0 - CI_LEVEL) / 2.0 * 100.0
        low, high = np.percentile(
            np.asarray(resampled_means), [alpha, 100.0 - alpha]
        )
        ci = [float(low), float(high)]

    return {
        "baseline_csv": str(baseline_csv),
        "label_column": label_column,
        "seeds": ordered_seeds,
        "per_seed": per_seed,
        "mean_delta": mean_delta,
        "sd_delta": sd_delta,
        "sd_ddof": 1,
        "mean_seed_delta_ci": ci,
        "ci_level": CI_LEVEL,
        "bootstrap": {
            "n_registered": int(n_bootstrap),
            "n_used": len(resampled_means),
            "seed": int(seed),
            "unit": "image",
            "mean_seeds_per_resample": (
                float(np.mean(n_used)) if n_used else None
            ),
        },
    }
