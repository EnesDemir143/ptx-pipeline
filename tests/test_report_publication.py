"""Publication tables/figures from recorded artifacts (report/publication.py).

The fixtures write the real CSV/JSON schemas (`predict.py`, `xai/run_final.py`) with
small hand-computable numbers, so the module is exercised end to end without a
checkpoint, a dataset or a locked plan. The assertions pin the recorded counts, the
curve endpoints, the A7 fixed-threshold aggregates and the fail-closed behaviour for
a missing/misaligned input.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from sharpness_matters.ptx.utils.classification_eval import (
    clopper_pearson_interval,
)

from ptx3.report.plans import baseline_csv, prediction_csv, xai_csv
from ptx3.report.publication import default_input_paths, publish_report

TAU = 0.5
FIXED = (0.25, 0.5, 0.75)
E1_IDS = ["e1-{}".format(index) for index in range(8)]
E1_LABELS = [0, 0, 0, 0, 1, 1, 1, 1]
E1_BASE = [0.20, 0.40, 0.30, 0.60, 0.70, 0.50, 0.80, 0.90]
E1_FD = [0.10, 0.50, 0.35, 0.65, 0.75, 0.60, 0.85, 0.95]

E2_IDS = ["e2-{}".format(index) for index in range(12)]
E2_LABELS = [0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1]
E2_LABEL_ANY = [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0]
E2_SPLITS = ["train"] * 6 + ["test"] * 6
E2_BASE = [0.10, 0.80, 0.20, 0.40, 0.30, 0.70, 0.60, 0.45, 0.35, 0.55, 0.65, 0.50]
E2_FD = [0.15, 0.85, 0.25, 0.45, 0.35, 0.75, 0.65, 0.40, 0.30, 0.60, 0.70, 0.55]

E3_IDS = ["e3-{}".format(index) for index in range(6)]
E3_BASE = [0.60, 0.55, 0.45, 0.70, 0.50, 0.65]
E3_FD = [0.65, 0.60, 0.50, 0.75, 0.55, 0.70]
E3_IOU = [0.50, 0.60, 0.70, 0.40, 0.80, 0.30]
E3_TERTILE = [0, 0, 1, 1, 2, 2]

E4_IDS = ["e4-{}".format(index) for index in range(8)]
E4_LABELS = [0, 0, 0, 0, 1, 1, 1, 1]
E4_BASE = [0.20, 0.40, 0.30, 0.60, 0.70, 0.50, 0.80, 0.90]
E4_FD = [0.10, 0.50, 0.35, 0.65, 0.75, 0.60, 0.85, 0.95]
E4_IOU = [0.40, 0.50, 0.60, 0.70, 0.30, 0.45, 0.55, 0.65]
E4_TERTILE = [0, 0, 0, 1, 1, 1, 2, 2]


def _decision(labels, probs, threshold):
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    decision = probs >= float(threshold)
    truth = labels == 1
    tp = int(np.count_nonzero(decision & truth))
    fp = int(np.count_nonzero(decision & ~truth))
    fn = int(np.count_nonzero(~decision & truth))
    tn = int(np.count_nonzero(~decision & ~truth))
    n_pos = tp + fn
    n_neg = tn + fp
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": (tp / n_pos) if n_pos else None,
        "sensitivity_ci": list(clopper_pearson_interval(tp, n_pos)) if n_pos else None,
        "specificity": (tn / n_neg) if n_neg else None,
        "specificity_ci": list(clopper_pearson_interval(tn, n_neg)) if n_neg else None,
    }


def _two_class_metrics(labels, probs, label_any=None, splits=None):
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    payload = {
        "cohort": "test",
        "run_id": "test",
        "tau": TAU,
        "n": int(labels.size),
        "n_pos": int(np.count_nonzero(labels == 1)),
        "n_neg": int(np.count_nonzero(labels == 0)),
        "auc": float(roc_auc_score(labels, probs)),
        "auprc": float(average_precision_score(labels, probs)),
        "auroc_ci": [0.5, 0.9],
        "auprc_ci": [0.4, 0.8],
        "prevalence": float(np.count_nonzero(labels == 1)) / labels.size,
    }
    payload.update(_decision(labels, probs, TAU))
    payload["threshold_0_5"] = _decision(labels, probs, 0.5)
    if label_any is not None:
        any_labels = np.asarray(label_any, dtype=int)
        any_block = {
            "auroc": float(roc_auc_score(any_labels, probs)),
            "auroc_ci": [0.5, 0.9],
            "auprc": float(average_precision_score(any_labels, probs)),
            "n_pos": int(np.count_nonzero(any_labels == 1)),
            "prevalence": float(np.count_nonzero(any_labels == 1)) / any_labels.size,
            "tau": _decision(any_labels, probs, TAU),
        }
        payload["label_any"] = any_block
    if splits is not None:
        test_rows = np.asarray(splits) == "test"
        test_labels = labels[test_rows]
        test_probs = probs[test_rows]
        subset = {
            "n": int(test_labels.size),
            "n_pos": int(np.count_nonzero(test_labels == 1)),
            "prevalence": float(np.count_nonzero(test_labels == 1))
            / test_labels.size,
        }
        subset.update(_decision(test_labels, test_probs, TAU))
        payload["subset_test"] = subset
    return payload


def _e3_metrics(probs):
    probs = np.asarray(probs, dtype=float)
    count = probs.size
    tp = int(np.count_nonzero(probs >= TAU))
    fn = count - tp
    block = {
        "threshold": TAU,
        "tp": tp,
        "fn": fn,
        "sensitivity": tp / count,
        "sensitivity_ci": list(clopper_pearson_interval(tp, count)),
    }
    return {
        "cohort": "ptx498",
        "run_id": "test",
        "tau": TAU,
        "n": int(count),
        "n_pos": int(count),
        "tp": tp,
        "fn": fn,
        "sensitivity": tp / count,
        "sensitivity_ci": list(clopper_pearson_interval(tp, count)),
        "threshold_0_5": block,
    }


def _write_predictions(path, ids, labels, probs, **extra):
    frame = pd.DataFrame({"image_id": ids, "label": labels, "prob": probs})
    for column, values in extra.items():
        frame[column] = values
    frame.to_csv(path, index=False)


def _xai_rows(ids, method, ious, hits, tertiles):
    rows = []
    for image_id, iou, hit, tertile in zip(ids, ious, hits, tertiles):
        for threshold in FIXED:
            rows.append(
                {
                    "image_id": image_id,
                    "prob": 0.7,
                    "decision": 1,
                    "threshold": threshold,
                    "iou": iou,
                    "precision": iou,
                    "coverage": 0.2,
                    "empty_pred_mask": 0,
                    "hit": hit,
                    "pixel_auprc": iou,
                    "method": method,
                    "seed": 11,
                    "area_fraction": 0.1 + 0.1 * tertile,
                    "k4_included": 1,
                    "area_tertile": tertile,
                    "dice": 2.0 * iou / (1.0 + iou),
                }
            )
    return pd.DataFrame(rows)


def _write_xai(
    directory,
    cohort,
    ids,
    ious,
    hits,
    tertiles,
    methods=("g0", "l", "hirescam", "mean_mask"),
):
    directory.mkdir(parents=True, exist_ok=True)
    for method in methods:
        delta = {"g0": 0.0, "l": 0.10, "hirescam": 0.05, "mean_mask": -0.05}[method]
        values = [min(1.0, max(0.0, value + delta)) for value in ious]
        frame = _xai_rows(ids, method, values, hits, tertiles)
        frame.to_csv(directory / "{}_{}.csv".format(cohort, method), index=False)


def _write_baseline_xai(path, ids, ious, hits):
    rows = []
    for image_id, iou, hit in zip(ids, ious, hits):
        for threshold in FIXED:
            rows.append(
                {
                    "image_id": image_id,
                    "prob": 0.7,
                    "decision": 1,
                    "threshold": threshold,
                    "iou": iou,
                    "precision": iou,
                    "coverage": 0.2,
                    "empty_pred_mask": 0,
                    "hit": hit,
                    "pixel_auprc": iou,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def _build_inputs(tmp_path, include_hirescam=True):
    pred = tmp_path / "predictions"
    metrics_dir = tmp_path / "metrics"
    xai = tmp_path / "xai" / "seed_11"
    pred.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    paths = {"predictions": {}, "metrics": {}, "xai": {}}

    def add_cohort(cohort, ids, labels, base, fd):
        paths["predictions"][cohort] = {
            "baseline": pred / "{}_baseline.csv".format(cohort),
            "fd": pred / "{}_fd.csv".format(cohort),
        }
        paths["metrics"][cohort] = {
            "baseline": metrics_dir / "{}_baseline.json".format(cohort),
            "fd": metrics_dir / "{}_fd.json".format(cohort),
        }
        _write_predictions(paths["predictions"][cohort]["baseline"], ids, labels, base)
        _write_predictions(paths["predictions"][cohort]["fd"], ids, labels, fd)
        for role, probs in (("baseline", base), ("fd", fd)):
            payload = _two_class_metrics(labels, probs)
            paths["metrics"][cohort][role].write_text(
                json.dumps(payload), encoding="utf-8"
            )

    add_cohort("holdout", E1_IDS, E1_LABELS, E1_BASE, E1_FD)
    add_cohort("chexlocalize", E4_IDS, E4_LABELS, E4_BASE, E4_FD)

    # E2: one wide CSV per model with split + label_any and the three metric views.
    paths["predictions"]["vindr_wide"] = {
        "baseline": pred / "vindr_baseline.csv",
        "fd": pred / "vindr_fd.csv",
    }
    paths["metrics"]["vindr_wide"] = {
        "baseline": metrics_dir / "vindr_baseline.json",
        "fd": metrics_dir / "vindr_fd.json",
    }
    for role, probs in (("baseline", E2_BASE), ("fd", E2_FD)):
        _write_predictions(
            paths["predictions"]["vindr_wide"][role],
            E2_IDS,
            E2_LABELS,
            probs,
            label_any=E2_LABEL_ANY,
            split=E2_SPLITS,
        )
        payload = _two_class_metrics(
            E2_LABELS, probs, label_any=E2_LABEL_ANY, splits=E2_SPLITS
        )
        paths["metrics"]["vindr_wide"][role].write_text(
            json.dumps(payload), encoding="utf-8"
        )

    # E3: all-positive predictions, no ranking metrics.
    paths["predictions"]["ptx498"] = {
        "baseline": pred / "ptx_baseline.csv",
        "fd": pred / "ptx_fd.csv",
    }
    paths["metrics"]["ptx498"] = {
        "baseline": metrics_dir / "ptx_baseline.json",
        "fd": metrics_dir / "ptx_fd.json",
    }
    for role, probs in (("baseline", E3_BASE), ("fd", E3_FD)):
        _write_predictions(
            paths["predictions"]["ptx498"][role],
            E3_IDS,
            [1] * len(E3_IDS),
            probs,
        )
        paths["metrics"]["ptx498"][role].write_text(
            json.dumps(_e3_metrics(probs)), encoding="utf-8"
        )

    methods = ("g0", "l", "hirescam", "mean_mask") if include_hirescam else (
        "g0",
        "l",
        "mean_mask",
    )
    _write_xai(xai, "ptx498", E3_IDS, E3_IOU, [1, 1, 0, 1, 0, 1], E3_TERTILE, methods)
    _write_xai(
        xai,
        "chexlocalize",
        E4_IDS,
        E4_IOU,
        [1, 0, 1, 0, 1, 0, 1, 0],
        E4_TERTILE,
        methods,
    )
    paths["xai"]["ptx498"] = {
        method: xai / "ptx498_{}.csv".format(method) for method in methods
    }
    paths["xai"]["chexlocalize"] = {
        method: xai / "chexlocalize_{}.csv".format(method) for method in methods
    }
    return paths


def _read(path):
    return pd.read_csv(path, dtype={"image_id": str})


def test_publishes_e1_e2_tables_and_figures(tmp_path):
    inputs = _build_inputs(tmp_path)
    manifest = publish_report(
        inputs, tmp_path / "out", sections=("e1", "e2"), figures=True
    )
    out = tmp_path / "out"

    confusion = _read(out / "e1_main_confusion.csv")
    baseline = confusion.loc[confusion["model"] == "baseline_cv"].iloc[0]
    fd = confusion.loc[confusion["model"] == "optimize_fd"].iloc[0]
    assert (
        baseline["tp"],
        baseline["fp"],
        baseline["fn"],
        baseline["tn"],
    ) == (4, 1, 0, 3)
    assert (fd["tp"], fd["fp"], fd["fn"], fd["tn"]) == (4, 2, 0, 2)
    assert baseline["sensitivity"] == 1.0
    assert baseline["specificity"] == pytest.approx(0.75)

    summary = _read(out / "e1_main_summary.csv")
    base_row = summary.loc[summary["model"] == "baseline_cv"].iloc[0]
    assert base_row["auroc"] == pytest.approx(roc_auc_score(E1_LABELS, E1_BASE))
    assert base_row["auprc"] == pytest.approx(
        average_precision_score(E1_LABELS, E1_BASE)
    )
    assert base_row["n_pos"] == 4 and base_row["n_neg"] == 4

    roc = _read(out / "e1_main_roc.csv")
    assert set(roc["model"]) == {"baseline_cv", "optimize_fd"}
    assert roc["fpr"].min() == 0.0 and roc["fpr"].max() == 1.0
    assert roc["tpr"].min() == 0.0 and roc["tpr"].max() == 1.0

    pr = _read(out / "e1_main_pr.csv")
    assert pr["prevalence"].dropna().unique().tolist() == [0.5]

    assert (out / "figures" / "fig3_roc_pr.png").stat().st_size > 1000
    assert (out / "figures" / "fig4_confusion.png").stat().st_size > 1000
    for view in ("label_any", "test_subset"):
        assert (
            out / "figures" / "s_e2_{}_roc_pr.png".format(view)
        ).stat().st_size > 1000
        assert (
            out / "figures" / "s_e2_{}_confusion.png".format(view)
        ).stat().st_size > 1000
    manifest_path = out / "publication_manifest.json"
    assert manifest_path.is_file()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["sections"] == ["e1", "e2"]
    assert "A4" in payload["open_items"]
    assert any(item["kind"] == "figure" for item in payload["artifacts"])
    assert len(payload["inputs"]) >= 8


def test_e2_label_any_and_official_subset_are_separate_views(tmp_path):
    inputs = _build_inputs(tmp_path)
    publish_report(inputs, tmp_path / "out", sections=("e2",), figures=False)
    out = tmp_path / "out"

    for view in ("main", "label_any", "test_subset"):
        assert (out / "e2_{}_roc.csv".format(view)).is_file()
        assert (out / "e2_{}_pr.csv".format(view)).is_file()
        assert (out / "e2_{}_confusion.csv".format(view)).is_file()

    subset = _read(out / "e2_test_subset_confusion.csv")
    assert set(subset["n"]) == {6}
    assert set(subset["n_pos"]) == {3}

    label_any = _read(out / "e2_label_any_confusion.csv")
    assert set(label_any["n"]) == {12}
    any_counts = label_any.loc[
        label_any["model"] == "baseline_cv"
    ].iloc[0]
    assert any_counts["tp"] + any_counts["fn"] == 6


def test_missing_required_input_raises_before_creating_output(tmp_path):
    inputs = _build_inputs(tmp_path)
    Path(inputs["predictions"]["holdout"]["fd"]).unlink()
    with pytest.raises(FileNotFoundError, match="optimize-FD predictions"):
        publish_report(inputs, tmp_path / "out", sections=("e1",), figures=False)
    assert not (tmp_path / "out").exists()


def test_confusion_disagreement_with_metrics_raises(tmp_path):
    inputs = _build_inputs(tmp_path)
    path = Path(inputs["metrics"]["holdout"]["fd"])
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["tp"] = 99
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="disagrees"):
        publish_report(inputs, tmp_path / "out", sections=("e1",), figures=False)


def test_e3_two_model_sensitivity_and_xai_tables(tmp_path):
    inputs = _build_inputs(tmp_path, include_hirescam=False)
    manifest = publish_report(
        inputs, tmp_path / "out", sections=("e3",), figures=False
    )
    out = tmp_path / "out"

    sensitivity = _read(out / "e3_sensitivity.csv")
    assert sensitivity.shape[0] == 4
    base_tau = sensitivity.loc[
        (sensitivity["model"] == "baseline_cv")
        & (sensitivity["operating_point"] == "tau")
    ].iloc[0]
    fd_tau = sensitivity.loc[
        (sensitivity["model"] == "optimize_fd")
        & (sensitivity["operating_point"] == "tau")
    ].iloc[0]
    assert (base_tau["tp"], base_tau["fn"]) == (5, 1)
    assert (fd_tau["tp"], fd_tau["fn"]) == (6, 0)
    assert base_tau["sensitivity"] == pytest.approx(5 / 6)

    by_area = _read(out / "e3_sensitivity_by_area.csv")
    assert by_area.shape[0] == 12
    empty = by_area.loc[by_area["n"] == 0]
    assert empty.empty, "all three hand-made tertiles have images"
    base_area = by_area.loc[
        (by_area["model"] == "baseline_cv")
        & (by_area["operating_point"] == "tau")
        & (by_area["area_tertile"] == 2)
    ].iloc[0]
    assert (base_area["n"], base_area["tp"], base_area["fn"]) == (2, 2, 0)

    xai = _read(out / "e3_xai_summary.csv")
    g0 = xai.loc[xai["method"] == "g0"].iloc[0]
    assert g0["n_images"] == 6
    assert g0["miou_3_mean"] == pytest.approx(float(np.mean(E3_IOU)))
    assert g0["hit_rate"] == pytest.approx(4 / 6)
    hirescam = xai.loc[xai["method"] == "hirescam"].iloc[0]
    assert hirescam["status"] == "not_tested"
    assert pd.isna(hirescam["miou_3_mean"])
    assert any("not_tested" in note for note in manifest["notes"])

    differences = _read(out / "e3_xai_differences.csv")
    l_minus_g0 = differences.loc[
        (differences["comparison"] == "l - g0")
        & (differences["metric"] == "miou_3")
    ].iloc[0]
    assert l_minus_g0["mean_difference"] == pytest.approx(0.10, abs=1e-9)
    assert l_minus_g0["n_images"] == 6


def test_hirescam_csv_with_failed_identity_is_refused(tmp_path):
    inputs = _build_inputs(tmp_path)
    identity = Path(inputs["xai"]["ptx498"]["hirescam"]).parent / "identity.json"
    identity.write_text(json.dumps({"h_identity": "not_tested"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="must stay not_tested"):
        publish_report(inputs, tmp_path / "out", sections=("e3",), figures=False)


def test_e4_supplement_tables_and_figures(tmp_path):
    inputs = _build_inputs(tmp_path)
    publish_report(inputs, tmp_path / "out", sections=("e4",), figures=True)
    out = tmp_path / "out"
    for name in (
        "e4_main_roc.csv",
        "e4_main_pr.csv",
        "e4_main_confusion.csv",
        "e4_main_summary.csv",
        "e4_xai_summary.csv",
        "e4_xai_by_area.csv",
        "e4_xai_differences.csv",
    ):
        assert (out / name).is_file(), name
    assert (out / "figures" / "s_e4_cls_roc_pr.png").stat().st_size > 1000
    assert (out / "figures" / "s_e4_cls_confusion.png").stat().st_size > 1000

    xai = _read(out / "e4_xai_summary.csv")
    assert set(xai["n_images"]) == {8}


def test_e3_optional_baseline_g0_system_comparison(tmp_path):
    inputs = _build_inputs(tmp_path)
    path = tmp_path / "xai" / "seed_11" / "saliency_ptx498_densenet_512_main.csv"
    baseline_ious = [max(0.0, value - 0.05) for value in E3_IOU]
    _write_baseline_xai(path, E3_IDS, baseline_ious, [1, 1, 0, 1, 0, 1])
    inputs["xai"]["ptx498"]["baseline_g0"] = str(path)

    publish_report(inputs, tmp_path / "out", sections=("e3",), figures=False)
    table = _read(tmp_path / "out" / "e3_xai_system_comparison.csv")
    pooled = table.loc[
        (table["metric"] == "miou_3") & (table["area_tertile"].isna())
    ].iloc[0]
    assert pooled["n_images"] == 6
    assert pooled["baseline_cv_g0_mean"] == pytest.approx(
        float(np.mean(baseline_ious))
    )
    assert pooled["optimize_fd_g0_mean"] == pytest.approx(float(np.mean(E3_IOU)))
    assert pooled["mean_difference"] == pytest.approx(0.05)


def test_e3_baseline_g0_comparison_can_be_required(tmp_path):
    inputs = _build_inputs(tmp_path)
    with pytest.raises(FileNotFoundError, match="baseline_g0"):
        publish_report(
            inputs,
            tmp_path / "out",
            sections=("e3",),
            figures=False,
            require_baseline_xai=True,
        )
    assert not (tmp_path / "out").exists()


def test_missing_required_xai_method_raises(tmp_path):
    inputs = _build_inputs(tmp_path)
    Path(inputs["xai"]["ptx498"]["l"]).unlink()
    with pytest.raises(FileNotFoundError, match="XAI l"):
        publish_report(inputs, tmp_path / "out", sections=("e3",), figures=False)
    assert not (tmp_path / "out").exists()


def test_refuses_nonempty_output_directory(tmp_path):
    inputs = _build_inputs(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not empty"):
        publish_report(inputs, out, sections=("e1",), figures=False)


def test_default_input_paths_follows_the_pipeline_layout(tmp_path):
    paths = default_input_paths(
        tmp_path / "baseline",
        tmp_path / "pred",
        tmp_path / "xai",
        11,
        "fd_D01_seed11",
    )
    baseline_dir = tmp_path / "baseline"
    fd_root = tmp_path / "pred"
    assert paths["predictions"]["holdout"]["baseline"] == baseline_csv(
        baseline_dir, "holdout"
    )
    assert paths["predictions"]["holdout"]["fd"] == prediction_csv(
        fd_root, "holdout", "fd_D01_seed11"
    )
    assert paths["predictions"]["holdout"]["fd"].endswith(
        "fd_D01_seed11/holdoutpred_fd_D01_seed11_512_ids.csv"
    )
    assert paths["predictions"]["chexlocalize"]["baseline"].endswith(
        "chexlocalizepred_densenet_512_ids.csv"
    )
    assert paths["metrics"]["chexlocalize"]["baseline"].endswith(
        "chexlocalize_metrics_densenet_512.json"
    )
    assert paths["metrics"]["ptx498"]["fd"].endswith(
        "ptx498_metrics_fd_D01_seed11_512.json"
    )
    for cohort in ("ptx498", "chexlocalize"):
        for method in ("g0", "l", "mean_mask"):
            assert paths["xai"][cohort][method] == xai_csv(
                tmp_path / "xai", 11, cohort, method
            )
