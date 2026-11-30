"""Descriptive paired summary of the one locked FD seed (protokol §5.4, §11.2).

The protocol fixes a single FD training seed and forbids seed-averaged predictions, a
seed-averaged test or a mean/SD across seeds. This summary therefore reports ONE FD
seed against the frozen B baseline on the same images: the pooled AUROC of each side,
their paired difference (``FD - B``) and an image-level paired bootstrap interval for
that difference. It is descriptive only -- the registered inferential comparison is
stage 2's locked ``analysis`` plan -- and it produces no p-value.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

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
    fd_csv: Union[str, Path],
    label_column: str = "label",
    n_bootstrap: int = 2000,
    seed: int = 42,
    fd_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Paired AUROC/ΔAUC of the one FD seed plus an image-level bootstrap interval.

    Args:
        baseline_csv: stage-2 B prediction CSV (``image_id``, ``label``, ``prob``).
        fd_csv: the one FD prediction CSV (``image_id``, ``prob``).
        label_column: label column of the baseline/FD CSVs.
        n_bootstrap: image-level paired bootstrap resamples.
        seed: bootstrap RNG seed (the ``analysis`` bootstrap seed).
        fd_seed: the FD seed label, recorded in the output (not a second seed).

    Returns:
        ``{"seed", "auroc_baseline", "auroc_fd", "delta_auc", "delta_auc_ci", ...}``.
    """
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

    frame = _read(fd_csv)
    # The FD file is paired by image_id, never by row position: its row order may
    # differ from the baseline's. `label_column` is also read from the FD file (e.g.
    # `label_any` for the E2-wide sensitivity view) so a label-rule mismatch is caught
    # after the merge, on aligned rows.
    columns = ["image_id", "prob"]
    has_labels = label_column in frame.columns
    if has_labels:
        columns.insert(1, label_column)
    merged = baseline.merge(
        frame[columns].rename(columns={label_column: "label_s", "prob": "prob_s"}),
        on="image_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(baseline) or len(merged) != len(frame):
        raise ValueError(
            f"{fd_csv}: {len(merged)} paired images, but the baseline has "
            f"{len(baseline)} and the FD CSV {len(frame)}; the comparison must be "
            "on one image set"
        )
    seed_labels = merged["label"].to_numpy().astype(int)
    if has_labels:
        fd_side = merged["label_s"].to_numpy().astype(int)
        mismatch = np.flatnonzero(fd_side != seed_labels)
        if mismatch.size:
            examples = [
                (
                    str(merged["image_id"].iloc[index]),
                    int(seed_labels[index]),
                    int(fd_side[index]),
                )
                for index in mismatch[:5]
            ]
            raise ValueError(
                f"{fd_csv}: {label_column!r} disagrees with {baseline_csv} on "
                f"{int(mismatch.size)} of {seed_labels.size} paired image(s); first "
                f"(image_id, baseline, fd) = {examples}"
            )
    prob_b = merged["prob_b"].to_numpy().astype(float)
    prob_fd = merged["prob_s"].to_numpy().astype(float)

    auroc_b = _auroc(seed_labels, prob_b)
    auroc_fd = _auroc(seed_labels, prob_fd)
    delta = None if auroc_b is None or auroc_fd is None else auroc_fd - auroc_b

    rng = np.random.RandomState(int(seed))
    resampled: list = []
    total = int(seed_labels.size)
    for _ in range(int(n_bootstrap)):
        index = rng.randint(0, total, size=total)
        sample_labels = seed_labels[index]
        if np.unique(sample_labels).size < 2:
            continue
        auroc_b_sample = float(roc_auc_score(sample_labels, prob_b[index]))
        auroc_fd_sample = float(roc_auc_score(sample_labels, prob_fd[index]))
        resampled.append(auroc_fd_sample - auroc_b_sample)
    if not resampled:
        raise ValueError(
            f"{fd_csv}: the paired bootstrap produced no resample with both classes; "
            "the paired set is too small or too imbalanced for this interval"
        )
    alpha = (1.0 - CI_LEVEL) / 2.0 * 100.0
    low, high = np.percentile(np.asarray(resampled), [alpha, 100.0 - alpha])

    return {
        "baseline_csv": str(baseline_csv),
        "fd_csv": str(fd_csv),
        "seed": None if fd_seed is None else int(fd_seed),
        "label_column": label_column,
        "n": int(len(merged)),
        "n_pos": int(np.count_nonzero(seed_labels == 1)),
        "n_neg": int(np.count_nonzero(seed_labels == 0)),
        "auroc_baseline": auroc_b,
        "auroc_fd": auroc_fd,
        "delta_auc": delta,
        "delta_auc_ci": [float(low), float(high)],
        "ci_level": CI_LEVEL,
        "bootstrap": {
            "n_registered": int(n_bootstrap),
            "n_used": len(resampled),
            "seed": int(seed),
            "unit": "image",
        },
        "descriptive_only": True,
    }
