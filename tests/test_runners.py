"""V5 (part 1): OOF XAI pilot, the xai.yaml lock and the final-cohort XAI run.

Everything runs on synthetic 128 px data (4 x 4 atoms of 32 px, the smallest grid where ROAD at 90 % keeps an observed atom) with randomly initialised DenseNet-121 nets,
two folds and one epoch (``pretrained=False`` forced by conftest). The winner used here
is D01, whose config sets ``ema: false``; the fold-checkpoint path is identical for an
EMA winner, and the EMA export now keeps gradients on the inference copy for the
gradient-based XAI metrics.
"""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

import pytorch_lightning as pl

from sharpness_matters.ptx.corrected.frozen import sha256_file

from ptx3.config import compose_recipe, load_candidate, load_common, recipe_sha256
from ptx3.lock import LockError, lock_file, require_locked, write_once_json
from ptx3.model.classifier import PTXClassifier
from ptx3.predict import init_exposure_log
from ptx3.train.cv import run_candidate_cv
import ptx3.xai.run_final as run_final_module
import ptx3.xai.run_oof as run_oof_module
from ptx3.xai.localization import area_tertile
from ptx3.xai.run_final import lock_xai, run_final_xai, selected_l_entry
from ptx3.xai.run_oof import (
    XAI_COST_JSON,
    measure_xai_cost,
    run_oof_xai,
    select_xai_cost_subset,
)


@pytest.fixture(autouse=True)
def _fast_xai_cost_protocol(monkeypatch):
    """Shrink the XAI cost block rule in runner tests to one iteration per block.

    The protocol arithmetic (warm-up >=10, 50-iteration blocks, >=5 blocks) is part of
    ``ptx3.cost``'s tested timers and is recorded in every cost record; running it in
    full on the synthetic 128 px models would make dozens of runner tests take minutes.
    These overrides only change the block sizes; selection, determinism, fields and
    failure handling stay exactly the runner's. Tests of the rule itself pass explicit
    arguments to ``measure_xai_cost``.
    """
    for name, value in {
        "XAI_COST_WARMUP_ITERATIONS": 1,
        "XAI_COST_WARMUP_SECONDS": 0.0,
        "XAI_COST_BLOCK_ITERATIONS": 1,
        "XAI_COST_MIN_BLOCKS": 1,
        "XAI_COST_MAX_BLOCK_SECONDS": 0.0,
    }.items():
        monkeypatch.setattr(run_oof_module, name, value)

REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
WINNER = "D01"
IMG_SIZE = 128
TRAINER = {
    "accelerator": "cpu",
    "devices": 1,
    "logger": False,
    "enable_progress_bar": False,
}
DEV_LABELS = (1, 0, 0, 0, 1, 0, 0, 0)


class _DevDataset(Dataset):
    """Eight 64 px images; img-00 (fold 0) and img-04 (fold 1) are positive."""

    def __init__(self, labels=DEV_LABELS, img_size=IMG_SIZE, seed=0, mask=False):
        generator = torch.Generator().manual_seed(seed)
        self.image_ids = ["img-{:02d}".format(index) for index in range(len(labels))]
        self.x = torch.rand(len(labels), 1, img_size, img_size, generator=generator)
        if mask:
            self.labels = {}
            for position, image_id in enumerate(self.image_ids):
                # One region per image: a fold-mean mask built from the wrong fold is
                # visibly different from the right one.
                ground_truth = np.zeros((img_size, img_size), dtype=np.float32)
                start = 4 + 2 * position
                ground_truth[start : start + 16, start : start + 20] = 1.0
                self.labels[image_id] = {
                    "label": int(labels[position]),
                    "mask": ground_truth,
                }
        else:
            self.labels = {
                image_id: int(label)
                for image_id, label in zip(self.image_ids, labels)
            }

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        entry = self.labels[image_id]
        item = {
            "data": self.x[index],
            "label": torch.tensor(
                int(entry["label"] if isinstance(entry, dict) else entry),
                dtype=torch.long,
            ),
            "pid": image_id,
            "image_id": image_id,
        }
        if isinstance(entry, dict):
            item["mask"] = torch.from_numpy(entry["mask"])
        return item


def _write_common(configs_dir: Path) -> Path:
    payload = yaml.safe_load((REPO_CONFIGS / "common.yaml").read_text(encoding="utf-8"))
    payload["status"] = "approved"
    payload["img_size"] = IMG_SIZE
    payload["cv"].update({"k_folds": 2, "max_epochs": 1, "patience": 5})
    payload["train"].update({"batch_size": 4, "num_workers": 0})
    path = configs_dir / "common.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _copy_candidate(configs_dir: Path, candidate_id: str = WINNER) -> Path:
    source = REPO_CONFIGS / "candidates" / "{}.yaml".format(candidate_id)
    target = configs_dir / "candidates" / "{}.yaml".format(candidate_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return target


def _fold_frame(dataset: _DevDataset) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": list(dataset.image_ids),
            "label": [int(dataset.labels[image_id]) for image_id in dataset.image_ids],
            "fold": [index // 4 for index in range(len(dataset))],
        }
    )


def _xai_values() -> dict:
    """The settings dict the pilot reads (a draft config until the pilot is read)."""
    return {
        "status": "draft",
        "thresholds": [0.25, 0.5, 0.75],
        "geometry": {"head_conv": "full_extent"},
        "l_candidates": {
            "densenet121": ["head_conv"],
            "efficientnet_b3": ["blocks.6"],
        },
        "road_percentiles": [10, 20, 30, 40, 50, 60, 70, 80, 90],
        "road": {"seed": 7},
        "deletion": {"steps": 2, "baseline": "zero"},
        "sanity": {"ssim_grid": 8, "randomization": ["cascading"]},
        "identity_rtol": 1.0e-4,
        "bootstrap": {"n": 4, "seed": 0},
        "selected": None,
        "margins": None,
        "area_tertiles": None,
    }


def _approved_values() -> dict:
    values = _xai_values()
    values["status"] = "approved"
    values["selected"] = {
        "l_option": "head_conv",
        "geometry": "full_extent",
    }
    values["margins"] = {
        "delta_F": 0.01,
        "eps_F": 0.01,
        "eps_AUPRC": 0.01,
        "delta_L": 0.01,
    }
    values["area_tertiles"] = [0.02, 0.06]
    return values


def _write_yaml(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


WINNER_RECORD_SHA256 = hashlib.sha256(b"winner-cv-record").hexdigest()


def _pilot_settings(**overrides) -> dict:
    """The canonical settings block matching ``_approved_values``."""
    settings = {
        "road_seed": 7,
        "road_percentiles": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0],
        "deletion_steps": 2,
        "deletion_baseline": "zero",
        "atom_px": 32,
        "random_repetitions": 5,
        "identity_rtol": 1.0e-4,
        "sanity": {"ssim_grid": 8, "randomization": ["cascading"]},
        "bootstrap": {"n": 4, "seed": 0},
        "fusion_layers": None,
        "cv_record_sha256": WINNER_RECORD_SHA256,
    }
    settings.update(overrides)
    return settings


def _pilot_dir(
    tmp_path: Path,
    geometry: str = "full_extent",
    winner: str = WINNER,
    thresholds=(0.25, 0.5, 0.75),
    l_candidates=("head_conv",),
    faithfulness: bool = True,
    area_tertiles=(0.02, 0.06),
    settings: Optional[dict] = None,
    name: Optional[str] = None,
) -> Path:
    """A minimal OOF pilot output dir recording every field the lock checks."""
    oof_dir = tmp_path / (name or "oof_{}".format(geometry))
    oof_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "winner": winner,
        "geometry": geometry,
        "thresholds": list(thresholds),
        "l_candidates": list(l_candidates),
        "faithfulness": faithfulness,
        "settings": dict(settings) if settings is not None else _pilot_settings(),
    }
    (oof_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (oof_dir / "area_tertiles.json").write_text(
        json.dumps({"bounds": list(area_tertiles), "n_images": 2}), encoding="utf-8"
    )
    return oof_dir


def _locked_plan(
    tmp_path: Path, winner: str = WINNER, seeds=(11,)
) -> Path:
    """The locked-shape ``fd_plan.json`` the xai lock and final run bind against."""
    path = tmp_path / "selection" / "fd_plan.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "winner": winner,
                "seeds": list(seeds),
                "recipe": {"backbone": "densenet121"},
                "winner_record_sha256": WINNER_RECORD_SHA256,
            }
        ),
        encoding="utf-8",
    )
    lock_file(path)
    return path


def _locked_analysis_plan(tmp_path: Path) -> Path:
    """A locked main analysis plan plus its locked ``_h`` sibling (content unused)."""
    plan = tmp_path / "selection" / "analysis_plan.json"
    plan.parent.mkdir(parents=True, exist_ok=True)
    for path in (plan, plan.with_name(plan.stem + "_h" + plan.suffix)):
        path.write_text(json.dumps({"families": []}), encoding="utf-8")
        lock_file(path)
    return plan


# --------------------------------------------------------------- shared CV artefacts


@pytest.fixture(scope="module")
def cv_run(tmp_path_factory):
    """One real 2-fold / 1-epoch CV run of D01 on the synthetic development split."""
    base = tmp_path_factory.mktemp("cv_run")
    configs_dir = base / "configs"
    common_path = _write_common(configs_dir)
    lock_file(common_path)
    candidate_path = _copy_candidate(configs_dir)
    logs_dir = base / "logs"
    init_exposure_log(logs_dir / "e1_exposure.jsonl")

    dataset = _DevDataset()
    frame = _fold_frame(dataset)
    manifest_path = base / "fold_manifest.csv"
    frame.to_csv(manifest_path, index=False)

    result = run_candidate_cv(
        candidate_path,
        common_path,
        out_root=base / "cv",
        logs_dir=logs_dir,
        datasets=(dataset, dataset),
        trainer_overrides=TRAINER,
        fold_manifest=frame,
        fold_manifest_path=manifest_path,
    )
    recipe = compose_recipe(load_common(common_path), load_candidate(candidate_path)).to_dict()
    return {
        "base": base,
        "cv_root": base / "cv",
        "record": result["record"],
        "record_path": Path(result["record_path"]),
        "recipe": recipe,
        "folds": {
            str(image_id): int(fold)
            for image_id, fold in zip(frame["image_id"], frame["fold"])
        },
    }


def _masked(positives=(0,)) -> _DevDataset:
    dataset = _DevDataset(mask=True)
    for index, image_id in enumerate(dataset.image_ids):
        dataset.labels[image_id]["label"] = 1 if index in positives else 0
    return dataset


# --------------------------------------------------------------------- OOF pilot


def test_oof_pilot_scores_each_positive_with_its_own_fold(cv_run, tmp_path):
    out_dir = tmp_path / "xai_oof"
    summary = run_oof_xai(
        cv_run["cv_root"],
        _xai_values(),
        out_dir=out_dir,
        winner=WINNER,
        dataset=_masked((0, 4)),
        folds=cv_run["folds"],
        faithfulness=True,
        device="cpu",
        n_pairs=2,
    )

    assert summary["winner"] == WINNER
    assert summary["n_positive_images"] == 2
    assert summary["n_folds"] == 2
    assert summary["thresholds"] == [0.25, 0.5, 0.75]
    assert summary["road_seed"] == 7
    assert summary["identity_all_ok"] is True
    div = summary["divergence"]
    assert set(div["by_fold"]) == {"0", "1"}
    assert "status" not in div["pooled_descriptive"]
    assert div["pooled_descriptive"]["n"] == summary["n_positive_images"]
    for fold_report in div["by_fold"].values():
        assert fold_report["n_tanimli"] + fold_report["n_tanimsiz"] == fold_report["n"]
        assert fold_report["status"] in {"uygulanabilir", "uygulanamaz"}
    sweep = pd.read_csv(Path(summary["outputs"]["threshold_sensitivity_csv"]))
    assert sorted(sweep["threshold"].unique()) == pytest.approx(
        [round(0.05 * k, 2) for k in range(1, 20)]
    )
    assert set(sweep["image_id"]) == {"img-00", "img-04"}
    assert len(sweep) == 19 * sweep[["image_id", "method"]].drop_duplicates().shape[0]
    divergence_csv = pd.read_csv(Path(summary["out_dir"]) / "divergence.csv")
    assert set(divergence_csv["status"]) <= {"özdeş", "farklı", "tanımsız"}

    localization = pd.read_csv(out_dir / "localization.csv")
    assert set(localization["image_id"]) == {"img-00", "img-04"}
    oof = pd.read_csv(
        cv_run["record_path"].parent / "oof_predictions.csv", dtype={"image_id": str}
    )
    oof_prob = oof.set_index("image_id")["prob"]
    for image_id, group in localization.groupby("image_id"):
        # every row is scored by that image's own validation fold model: the recorded
        # OOF probability is that fold model's output, so a wrong-fold model would fail
        assert set(group["fold"]) == {cv_run["folds"][image_id]}
        assert set(group["threshold"]) == {0.25, 0.5, 0.75}
        assert set(group["seed"]) == {0}
        probabilities = {round(float(value), 6) for value in group["prob"]}
        assert len(probabilities) == 1
        assert probabilities.pop() == pytest.approx(
            float(oof_prob[image_id]), abs=1e-4
        )
    # one row per (image, method, threshold); the fixed A7 grid has three thresholds
    counts = localization.groupby(["image_id", "method"]).size()
    assert set(counts.unique()) == {3}
    assert {"g0", "hirescam", "head_conv", "mean_mask"} <= set(
        localization["method"]
    )
    assert "g0_blur_2" not in set(localization["method"])
    assert summary["mean_mask_folds_skipped"] == []
    # The summary freezes the canonical settings the lock compares against xai.yaml.
    assert summary["settings"]["road_seed"] == 7
    assert summary["settings"]["deletion_baseline"] == "zero"
    assert summary["settings"]["bootstrap"] == {"n": 4, "seed": 0}
    assert summary["settings"]["atom_px"] == 32
    assert summary["settings"]["random_repetitions"] == 5
    assert summary["settings"]["fusion_layers"] is None
    assert "blur_sigmas_px" not in summary

    assert summary["outputs"]["n_map_files"] == 2
    maps = np.load(out_dir / "maps" / "img-00.npz")
    # B4: signed pre-ReLU raw CAMs on their native grids only; no GT-grid/vis slots.
    assert {"raw|G0", "raw|H", "raw|head_conv", "meta"} <= set(maps.files)
    assert not any(name.startswith("gt|") for name in maps.files)
    raw_g0 = maps["raw|G0"]
    assert raw_g0.dtype == np.float32 and raw_g0.ndim == 2
    assert raw_g0.shape != (IMG_SIZE, IMG_SIZE)
    meta = json.loads(str(maps["meta"]))
    assert meta["raw|G0"]["method"] == "G0"
    assert meta["raw|G0"]["target_layer"] == "head_conv"
    assert meta["raw|G0"]["cam_def_version"] == "b4-2026-12-02"
    assert meta["raw|G0"]["fold"] == 0
    index = pd.read_csv(out_dir / "maps_index.csv")
    assert list(index.columns) == [
        "image_id", "cohort", "stage", "fold", "method", "target_layer",
        "grid_h", "grid_w", "dtype", "min", "max", "nan_count", "prob",
        "checkpoint_sha256", "geometry", "img_size", "file", "file_sha256",
        "created_utc",
    ]
    first = index.iloc[0]
    assert first["dtype"] == "float32"
    assert first["file_sha256"] == sha256_file(Path(first["file"]))
    assert first["nan_count"] == 0

    faithfulness = pd.read_csv(out_dir / "faithfulness.csv")
    assert {
        "road_morf", "road_lerf", "road_morf_full", "road_lerf_full",
        "deletion_auc", "insertion_auc", "random_deletion_auc",
        "random_insertion_auc", "random_road_morf", "random_road_lerf",
        "random_road_morf_full", "random_road_lerf_full", "road_seed",
    } <= set(faithfulness.columns)
    assert {"g0", "hirescam", "head_conv"} <= set(faithfulness["method"])
    assert set(faithfulness["fold"]) == {0, 1}
    # the random-order control is method-independent: identical across methods
    for image_id, group in faithfulness.groupby("image_id"):
        assert group["random_deletion_auc"].nunique() == 1
        assert group["random_insertion_auc"].nunique() == 1
        assert group["random_road_morf"].nunique() == 1
        assert group["random_road_lerf"].nunique() == 1
    # every curve is persisted per image, with the full {10..90} ROAD curve
    curves = np.load(out_dir / "curves" / "img-00.npz")
    assert "g0|road_morf_curve" in curves.files
    assert curves["g0|road_morf_full_curve"].shape[0] == 9
    # the realised (not nominal) deleted shares ride along with every ROAD curve
    for method in ("morf", "lerf"):
        assert curves["g0|road_realized_deleted_percents_" + method].shape == (5,)
        full = curves["g0|road_full_realized_deleted_percents_" + method]
        assert full.shape == (9,)
        assert np.all(np.diff(full) > 0.0) and 0.0 < full[0] and full[-1] < 100.0
    assert curves["g0|deletion_curve"].shape[0] == 3  # steps=2 -> 3 points
    assert curves["random|deletion_curve"].shape[0] == 5
    # the random-order ROAD control uses the same A5 percent grids and imputer; the
    # existing random deletion/insertion arrays stay in the same file
    assert curves["random|road_morf_curve"].shape == (5, 5)
    assert curves["random|road_morf_full_curve"].shape == (5, 9)
    assert curves["random|road_morf_repeats"].shape == (5,)
    assert curves["random|road_morf_full_repeats"].shape == (5,)
    assert np.allclose(
        curves["random|road_morf"], curves["random|road_morf_repeats"].mean()
    )
    assert curves["random|road_morf"].shape == ()
    assert curves["random|deletion_auc"].shape == ()
    assert curves["random|insertion_auc"].shape == ()
    assert (out_dir / "curves" / "curves_index.csv").is_file()

    identity = json.loads((out_dir / "identity.json").read_text(encoding="utf-8"))
    assert len(identity["rows"]) == 2
    assert all(row["ok"] for row in identity["rows"])

    sanity = json.loads((out_dir / "sanity.json").read_text(encoding="utf-8"))
    assert sanity["n_maps"] == 2 and sanity["n_pairs"] == 2
    assert sanity["random_pair_ssim"] is not None

    tertiles = json.loads((out_dir / "area_tertiles.json").read_text(encoding="utf-8"))
    assert len(tertiles["bounds"]) == 2
    assert tertiles["n_images"] == 2


def test_oof_rows_use_the_area_tertiles_boundaries_written_to_disk(cv_run, tmp_path):
    dataset = _masked((0, 4))
    # two distinct GT areas: 32*32 px (high) and 8*8 px (low) of IMG_SIZE**2
    for image_id, extent in (("img-00", 32), ("img-04", 8)):
        mask = dataset.labels[image_id]["mask"]
        mask[:] = 0.0
        mask[:extent, :extent] = 1.0
    out_dir = tmp_path / "xai_oof_tertiles"
    run_oof_xai(
        cv_run["cv_root"],
        _xai_values(),
        out_dir=out_dir,
        winner=WINNER,
        dataset=dataset,
        folds=cv_run["folds"],
        faithfulness=False,
        device="cpu",
        n_pairs=2,
    )

    tertiles = json.loads((out_dir / "area_tertiles.json").read_text(encoding="utf-8"))
    fractions = {"img-00": 32 * 32 / float(IMG_SIZE**2), "img-04": 8 * 8 / float(IMG_SIZE**2)}
    expected_bounds = (
        np.percentile(np.asarray(list(fractions.values())), [100.0 / 3.0, 200.0 / 3.0])
        .astype(float)
        .tolist()
    )
    assert tertiles["n_images"] == 2
    assert tertiles["bounds"] == pytest.approx(expected_bounds)

    rows = pd.read_csv(out_dir / "localization.csv")
    assert "area_tertile" in rows.columns
    assert {"g0", "hirescam", "head_conv", "mean_mask"} <= set(rows["method"])
    for image_id, group in rows.groupby("image_id"):
        assert len(set(group["area_fraction"])) == 1
        expected = area_tertile(fractions[image_id], tertiles["bounds"])
        assert set(group["area_tertile"]) == {expected}
    assert set(rows.loc[rows["image_id"] == "img-00", "area_tertile"]) == {2}
    assert set(rows.loc[rows["image_id"] == "img-04", "area_tertile"]) == {0}


def test_oof_mean_mask_baseline_never_uses_the_scored_folds_masks(cv_run, tmp_path):
    out_dir = tmp_path / "xai_oof_single_fold"
    # both positives sit in fold 0, so fold 0 has no other-fold mask to average
    summary = run_oof_xai(
        cv_run["cv_root"],
        _xai_values(),
        out_dir=out_dir,
        winner=WINNER,
        dataset=_masked((0, 1)),
        folds=cv_run["folds"],
        faithfulness=False,
        device="cpu",
        n_pairs=2,
    )
    assert summary["mean_mask_folds_skipped"] == [0]
    localization = pd.read_csv(out_dir / "localization.csv")
    assert "mean_mask" not in set(localization["method"])
    assert set(localization["image_id"]) == {"img-00", "img-01"}
    assert not (out_dir / "maps" / "img-00.npz").read_bytes() == b""
    stored = np.load(out_dir / "maps" / "img-00.npz")
    assert not any(name.startswith("gt|") for name in stored.files)
    # a fold with no other-fold positive has no B-gate baseline file
    assert not (out_dir / "baselines" / "fold_0.npz").exists()


def test_oof_mean_mask_baseline_is_the_other_folds_mean(cv_run, tmp_path):
    dataset = _masked((0, 4))
    out_dir = tmp_path / "xai_oof_baseline"
    run_oof_xai(
        cv_run["cv_root"],
        _xai_values(),
        out_dir=out_dir,
        winner=WINNER,
        dataset=dataset,
        folds=cv_run["folds"],
        faithfulness=False,
        device="cpu",
        n_pairs=2,
    )
    # img-00 is fold 0, so its B-gate map is the mean of the fold-1 positives only:
    # img-04's mask (binarised), and certainly not img-00's own mask.
    expected = (dataset.labels["img-04"]["mask"] > 0).astype(np.float32)
    own = (dataset.labels["img-00"]["mask"] > 0).astype(np.float32)
    stored = np.load(out_dir / "baselines" / "fold_0.npz")
    np.testing.assert_allclose(stored["mean_mask"], expected, atol=1e-6)
    assert not np.allclose(stored["mean_mask"], own)
    assert Path(str(out_dir / "baselines" / "fold_0.npz") + ".sha256").is_file()


def test_oof_baseline_n_masks_counts_the_masks_that_form_the_mean(cv_run, tmp_path):
    dataset = _masked((0, 4, 5))
    out_dir = tmp_path / "xai_oof_n_masks"
    run_oof_xai(
        cv_run["cv_root"],
        _xai_values(),
        out_dir=out_dir,
        winner=WINNER,
        dataset=dataset,
        folds=cv_run["folds"],
        faithfulness=False,
        device="cpu",
        n_pairs=2,
    )
    # fold 0 holds one positive but its baseline averages the two fold-1 positives
    stored = np.load(out_dir / "baselines" / "fold_0.npz")
    assert int(stored["n_masks"]) == 2
    expected = np.mean(
        [(dataset.labels[i]["mask"] > 0).astype(np.float32) for i in ("img-04", "img-05")],
        axis=0,
    )
    np.testing.assert_allclose(stored["mean_mask"], expected, atol=1e-6)
    assert int(np.load(out_dir / "baselines" / "fold_1.npz")["n_masks"]) == 1


def test_oof_b1_applicability_is_decided_per_fold_checkpoint(
    cv_run, tmp_path, monkeypatch
):
    values = iter([np.array([1.0]), np.array([0.0])])  # img-00 (fold 0), img-04 (fold 1)
    monkeypatch.setattr(
        "ptx3.xai.run_oof.divergence", lambda *args, **kwargs: next(values)
    )
    summary = run_oof_xai(
        cv_run["cv_root"],
        _xai_values(),
        out_dir=tmp_path / "xai_oof_b1",
        winner=WINNER,
        dataset=_masked((0, 4)),
        folds=cv_run["folds"],
        faithfulness=False,
        device="cpu",
        n_pairs=2,
    )
    by_fold = summary["divergence"]["by_fold"]
    assert by_fold["0"]["status"] == "uygulanamaz" and by_fold["0"]["f_lower"] == 0.0
    assert by_fold["1"]["status"] == "uygulanabilir" and by_fold["1"]["f_lower"] > 0.0


def test_oof_b1_failed_identity_marks_only_that_fold_not_tested(
    cv_run, tmp_path, monkeypatch
):
    outcomes = iter([True, False])  # img-00 (fold 0) passes, img-04 (fold 1) fails

    def _identity(*args, **kwargs):
        ok = next(outcomes)
        return SimpleNamespace(
            ok=ok, sum_raw=np.zeros(1), score_minus_bias=np.zeros(1) if ok else np.ones(1)
        )

    monkeypatch.setattr("ptx3.xai.run_oof.hirescam_identity", _identity)
    summary = run_oof_xai(
        cv_run["cv_root"],
        _xai_values(),
        out_dir=tmp_path / "xai_oof_b1_identity",
        winner=WINNER,
        dataset=_masked((0, 4)),
        folds=cv_run["folds"],
        faithfulness=False,
        device="cpu",
        n_pairs=2,
    )
    by_fold = summary["divergence"]["by_fold"]
    assert by_fold["0"]["status"] in {"uygulanabilir", "uygulanamaz"}
    assert by_fold["1"] == {"status": "sınanmadı"}
    assert summary["identity_all_ok"] is False


def test_oof_pilot_requires_loader_and_manifest_to_agree(cv_run, tmp_path):
    dataset = _masked((0,))
    extra = _DevDataset()
    dataset.image_ids.append("img-99")
    dataset.x = torch.cat([dataset.x, extra.x[:1]], dim=0)
    dataset.labels["img-99"] = {"label": 0, "mask": np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)}

    with pytest.raises(RuntimeError, match="same images"):
        run_oof_xai(
            cv_run["cv_root"],
            _xai_values(),
            out_dir=tmp_path / "xai_oof_mismatch",
            winner=WINNER,
            dataset=dataset,
            folds=cv_run["folds"],
            faithfulness=False,
            device="cpu",
        )


def test_oof_pilot_refuses_to_overwrite(cv_run, tmp_path):
    out_dir = tmp_path / "xai_oof_twice"
    kwargs = dict(
        out_dir=out_dir,
        winner=WINNER,
        dataset=_masked((0,)),
        folds=cv_run["folds"],
        faithfulness=False,
        device="cpu",
        n_pairs=2,
    )
    run_oof_xai(cv_run["cv_root"], _xai_values(), **kwargs)
    with pytest.raises(RuntimeError, match="already exists"):
        run_oof_xai(cv_run["cv_root"], _xai_values(), **kwargs)


def test_oof_pilot_uses_the_config_geometry_without_an_override(cv_run, tmp_path):
    values = _xai_values()
    values["geometry"]["head_conv"] = "center_aligned"
    summary = run_oof_xai(
        cv_run["cv_root"],
        values,
        out_dir=tmp_path / "xai_oof_config_geometry",
        winner=WINNER,
        dataset=_masked((0,)),
        folds=cv_run["folds"],
        faithfulness=False,
        device="cpu",
        n_pairs=2,
    )
    assert summary["geometry"] == "center_aligned"
    stored = json.loads(
        (tmp_path / "xai_oof_config_geometry" / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert stored["geometry"] == "center_aligned"


def test_oof_pilot_geometry_override_wins_without_rewriting_the_config(
    cv_run, tmp_path
):
    values = _xai_values()
    values["geometry"]["head_conv"] = "center_aligned"
    config_path = _write_yaml(tmp_path / "xai.yaml", values)
    before = config_path.read_bytes()
    summary = run_oof_xai(
        cv_run["cv_root"],
        config_path,
        out_dir=tmp_path / "xai_oof_geometry_override",
        winner=WINNER,
        dataset=_masked((0,)),
        folds=cv_run["folds"],
        faithfulness=False,
        device="cpu",
        n_pairs=2,
        geometry="full_extent",
    )
    assert summary["geometry"] == "full_extent"
    stored = json.loads(
        (tmp_path / "xai_oof_geometry_override" / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert stored["geometry"] == "full_extent"
    assert config_path.read_bytes() == before


def test_oof_pilot_rejects_an_unknown_geometry_before_loading_data(
    cv_run, tmp_path, monkeypatch
):
    def _unexpected(*args, **kwargs):
        raise AssertionError("data or model was loaded before the geometry check")

    monkeypatch.setattr("ptx3.xai.run_oof._load_winner", _unexpected)
    monkeypatch.setattr("ptx3.xai.run_oof._masked_dev_dataset", _unexpected)
    with pytest.raises(ValueError, match="geometry"):
        run_oof_xai(
            cv_run["cv_root"],
            _xai_values(),
            out_dir=tmp_path / "xai_oof_bad_geometry",
            winner=WINNER,
            device="cpu",
            geometry="corner_aligned",
        )


def test_oof_faithfulness_perturbs_raw_unit_inputs_under_imagenet_normalization(
    cv_run, tmp_path
):
    """The declared normalisation is applied at the model forward, not to the perturbation.

    `item["data"]` is model-space (imagenet_gray here); faithfulness must invert it to
    the raw [0, 1] image, delete/impute there, and re-apply the same normalisation
    inside the model forward. The guard stays: normalised input is never clamped.
    """
    dataset = _masked((0,))
    mean, std = 0.449, 0.226
    dataset.x = (dataset.x - mean) / std
    recipe = dict(cv_run["recipe"])
    recipe["input"] = dict(recipe["input"])
    recipe["input"]["normalization"] = "imagenet_gray"
    out_dir = tmp_path / "xai_oof_imagenet"

    summary = run_oof_xai(
        cv_run["cv_root"],
        _xai_values(),
        out_dir=out_dir,
        winner=WINNER,
        recipe=recipe,
        dataset=dataset,
        folds=cv_run["folds"],
        faithfulness=True,
        device="cpu",
        n_pairs=2,
    )
    assert summary["n_positive_images"] == 1

    faithfulness = pd.read_csv(out_dir / "faithfulness.csv")
    assert set(faithfulness["method"]) == {"g0", "hirescam", "head_conv"}
    for column in (
        "road_morf",
        "road_lerf",
        "deletion_auc",
        "insertion_auc",
        "random_deletion_auc",
    ):
        assert np.isfinite(faithfulness[column].to_numpy(dtype=float)).all(), column
    curves = np.load(out_dir / "curves" / "img-00.npz")
    meta = json.loads(str(curves["meta"]))
    assert meta["img_size"] == IMG_SIZE


def test_faithfulness_rejects_normalized_inputs_instead_of_clamping():
    """Regression: a normalised batch must raise, never be clamped into [0, 1]."""
    from ptx3.xai.faithfulness import road_scores

    class _Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 1, 1)

        def forward(self, batch):
            return self.conv(batch).mean(dim=(2, 3)).reshape(batch.shape[0], 1)

    net = _Tiny()
    normalised = torch.full((1, 1, 32, 32), 2.0)
    cams = np.ones((1, 32, 32), dtype=np.float32)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        road_scores(
            net,
            normalised,
            cams,
            [10.0],
            seed=0,
            image_ids=["img-00"],
            atom_px=16,
        )


# ----------------------------------------------------------------------- xai lock


def test_xai_lock_requires_approval_and_every_pilot_field(tmp_path):
    path = tmp_path / "xai.yaml"
    oof_dir = _pilot_dir(tmp_path)
    plan = _locked_plan(tmp_path)

    draft = _approved_values()
    draft["status"] = "draft"
    _write_yaml(path, draft)
    with pytest.raises(LockError, match="approved"):
        lock_xai(path, oof_dir, plan)

    approved_but_null = _approved_values()
    approved_but_null["margins"] = None
    _write_yaml(path, approved_but_null)
    with pytest.raises(LockError, match="margins.delta_F"):
        lock_xai(path, oof_dir, plan)

    _write_yaml(path, _approved_values())
    digest = lock_xai(path, oof_dir, plan)
    assert require_locked(path) == digest


def test_xai_lock_requires_a_registered_l_option(tmp_path):
    """An approved xai.yaml still cannot lock an unregistered L choice."""
    oof_dir = _pilot_dir(tmp_path)
    plan = _locked_plan(tmp_path)
    values = _approved_values()
    values["selected"]["l_option"] = "features.denseblock4"
    rejected = tmp_path / "rejected" / "xai.yaml"
    _write_yaml(rejected, values)
    with pytest.raises(LockError, match="features.denseblock4"):
        lock_xai(rejected, oof_dir, plan)
    assert not Path(str(rejected) + ".sha256").exists()

    # the winner's backbone comes from the locked fd plan: another backbone's
    # registration is not enough (the plan here is DenseNet-121)
    values["l_candidates"]["efficientnet_b3"] = ["features.denseblock4"]
    permissive = tmp_path / "permissive" / "xai.yaml"
    _write_yaml(permissive, values)
    permissive_pilot = _pilot_dir(
        tmp_path,
        l_candidates=("head_conv", "features.denseblock4"),
        name="oof_permissive",
    )
    with pytest.raises(LockError, match="l_candidates.densenet121"):
        lock_xai(permissive, permissive_pilot, plan)
    assert not Path(str(permissive) + ".sha256").exists()

    # registering it for the plan's backbone makes the same choice lockable
    values["l_candidates"]["densenet121"] = ["head_conv", "features.denseblock4"]
    _write_yaml(permissive, values)
    assert lock_xai(permissive, permissive_pilot, plan)
    record = json.loads(
        (permissive.parent / "xai_lock_record.json").read_text(encoding="utf-8")
    )
    assert record["winner"] == WINNER
    assert record["xai_yaml_sha256"] == require_locked(permissive)
    assert record["fd_plan_sha256"] == require_locked(plan)
    assert record["pilot_summary_sha256"] == hashlib.sha256(
        (permissive_pilot / "summary.json").read_bytes()
    ).hexdigest()

    # a registered fusion entry is lockable under its normalised "fusion" label; the
    # pilot must have recorded the same fusion layer list
    fusion_values = _approved_values()
    fusion_values["l_candidates"]["densenet121"] = [
        "head_conv",
        {"fusion": ["features.norm5", "head_conv"]},
    ]
    fusion_values["selected"]["l_option"] = "fusion"
    fusion_path = tmp_path / "fusion" / "xai.yaml"
    _write_yaml(fusion_path, fusion_values)
    fusion_pilot = _pilot_dir(
        tmp_path,
        l_candidates=("head_conv", "fusion"),
        settings=_pilot_settings(fusion_layers=["features.norm5", "head_conv"]),
        name="oof_fusion",
    )
    assert lock_xai(fusion_path, fusion_pilot, plan)


def test_xai_lock_requires_the_pilot_summary_geometry(tmp_path):
    """Without the pilot's summary, the lock cannot confirm the coordinate rule."""
    path = _write_yaml(tmp_path / "xai.yaml", _approved_values())

    with pytest.raises(LockError, match="summary.json"):
        lock_xai(path, tmp_path / "missing_pilot")
    assert not Path(str(path) + ".sha256").exists()

    no_geometry = tmp_path / "pilot_without_geometry"
    no_geometry.mkdir()
    (no_geometry / "summary.json").write_text(
        json.dumps({"winner": WINNER}), encoding="utf-8"
    )
    with pytest.raises(LockError, match="geometry"):
        lock_xai(path, no_geometry)
    assert not Path(str(path) + ".sha256").exists()


def test_xai_lock_rejects_a_pilot_geometry_that_differs_from_selected(tmp_path):
    values = _approved_values()
    values["selected"]["geometry"] = "center_aligned"
    path = _write_yaml(tmp_path / "xai.yaml", values)

    with pytest.raises(LockError, match="does not match"):
        lock_xai(path, _pilot_dir(tmp_path, "full_extent"))
    assert not Path(str(path) + ".sha256").exists()

    values["selected"]["geometry"] = "full_extent"
    _write_yaml(path, values)
    digest = lock_xai(path, _pilot_dir(tmp_path, "full_extent"), _locked_plan(tmp_path))
    assert require_locked(path) == digest


def test_xai_lock_rejects_an_unknown_geometry_rule(tmp_path):
    values = _approved_values()
    values["selected"]["geometry"] = "corner_aligned"
    path = _write_yaml(tmp_path / "xai.yaml", values)

    with pytest.raises(LockError, match="selected.geometry.*corner_aligned"):
        lock_xai(path, _pilot_dir(tmp_path, "full_extent"))
    assert not Path(str(path) + ".sha256").exists()

    # the pilot must have written a rule geometry.to_gt_grid knows, too
    ambiguous = tmp_path / "pilot_ambiguous"
    ambiguous.mkdir()
    (ambiguous / "summary.json").write_text(
        json.dumps({"winner": WINNER, "geometry": ["full_extent"]}), encoding="utf-8"
    )
    values["selected"]["geometry"] = "full_extent"
    _write_yaml(path, values)
    with pytest.raises(LockError, match="geometry"):
        lock_xai(path, ambiguous)
    assert not Path(str(path) + ".sha256").exists()


def test_xai_lock_requires_a_locked_fd_plan(tmp_path):
    """The pilot's winner is frozen against the locked plan, never an unlocked one."""
    path = _write_yaml(tmp_path / "xai.yaml", _approved_values())
    plan = _locked_plan(tmp_path)
    Path(str(plan) + ".sha256").unlink()

    with pytest.raises(LockError, match="not locked"):
        lock_xai(path, _pilot_dir(tmp_path), plan)
    assert not Path(str(path) + ".sha256").exists()


def test_xai_lock_rejects_a_pilot_winner_that_differs_from_the_plan(tmp_path):
    path = _write_yaml(tmp_path / "xai.yaml", _approved_values())
    plan = _locked_plan(tmp_path, winner="D02")

    with pytest.raises(LockError, match="winner"):
        lock_xai(path, _pilot_dir(tmp_path, winner=WINNER), plan)
    assert not Path(str(path) + ".sha256").exists()


def test_xai_lock_rejects_a_smoke_pilot_without_faithfulness(tmp_path):
    path = _write_yaml(tmp_path / "xai.yaml", _approved_values())
    plan = _locked_plan(tmp_path)

    with pytest.raises(LockError, match="faithfulness"):
        lock_xai(path, _pilot_dir(tmp_path, faithfulness=False), plan)
    assert not Path(str(path) + ".sha256").exists()


def test_xai_lock_rejects_selected_values_the_pilot_never_recorded(tmp_path):
    path = tmp_path / "xai.yaml"
    plan = _locked_plan(tmp_path)
    pilot = _pilot_dir(tmp_path)

    # A7 fixes the threshold grid: a pilot that recorded another grid cannot lock.
    _write_yaml(path, _approved_values())
    wrong_grid = _pilot_dir(
        tmp_path, thresholds=(0.25, 0.5, 0.9), name="oof_wrong_thresholds"
    )
    with pytest.raises(LockError, match="thresholds"):
        lock_xai(path, wrong_grid, plan)
    assert not Path(str(path) + ".sha256").exists()

    unrecorded_l = _approved_values()
    unrecorded_l["l_candidates"]["densenet121"] = ["head_conv", "features.norm5"]
    unrecorded_l["selected"]["l_option"] = "features.norm5"
    _write_yaml(path, unrecorded_l)
    with pytest.raises(LockError, match="l_candidates"):
        lock_xai(path, pilot, plan)
    assert not Path(str(path) + ".sha256").exists()


def test_xai_lock_rejects_pilot_settings_the_config_no_longer_has(tmp_path):
    """Every frozen pre-pilot setting must equal what the pilot actually ran."""
    plan = _locked_plan(tmp_path)
    cases = (
        ("road_seed", {"road_seed": 8}, "road.seed"),
        ("percentiles", {"road_percentiles": [10.0, 20.0, 30.0]}, "road_percentiles"),
        ("steps", {"deletion_steps": 5}, "deletion.steps"),
        ("baseline", {"deletion_baseline": "mean"}, "deletion.baseline"),
        ("rtol", {"identity_rtol": 1.0e-3}, "identity_rtol"),
        (
            "sanity",
            {"sanity": {"ssim_grid": 16, "randomization": ["cascading"]}},
            "sanity.ssim_grid",
        ),
        (
            "randomization",
            {"sanity": {"ssim_grid": 8, "randomization": ["independent"]}},
            "sanity.randomization",
        ),
        ("bootstrap", {"bootstrap": {"n": 9, "seed": 0}}, "bootstrap.n"),
        ("bootstrap_seed", {"bootstrap": {"n": 4, "seed": 3}}, "bootstrap.seed"),
        ("fusion", {"fusion_layers": ["head_conv"]}, "fusion layers"),
    )
    for name, override, match in cases:
        path = _write_yaml(tmp_path / name / "xai.yaml", _approved_values())
        pilot = _pilot_dir(
            tmp_path,
            settings=_pilot_settings(**override),
            name="oof_{}".format(name),
        )
        with pytest.raises(LockError, match=match):
            lock_xai(path, pilot, plan)
        assert not Path(str(path) + ".sha256").exists()

    path = _write_yaml(tmp_path / "ok" / "xai.yaml", _approved_values())
    assert lock_xai(path, _pilot_dir(tmp_path, name="oof_ok"), plan)


def test_xai_lock_requires_the_pilots_settings_block(tmp_path):
    """A pilot written before the settings block existed cannot lock xai.yaml."""
    path = _write_yaml(tmp_path / "xai.yaml", _approved_values())
    plan = _locked_plan(tmp_path)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "summary.json").write_text(
        json.dumps(
            {
                "winner": WINNER,
                "geometry": "full_extent",
                "thresholds": [0.25, 0.5, 0.75],
                "l_candidates": ["head_conv"],
                "faithfulness": True,
            }
        ),
        encoding="utf-8",
    )
    (legacy / "area_tertiles.json").write_text(
        json.dumps({"bounds": [0.02, 0.06]}), encoding="utf-8"
    )
    with pytest.raises(LockError, match="settings"):
        lock_xai(path, legacy, plan)
    assert not Path(str(path) + ".sha256").exists()


def test_xai_lock_rejects_area_tertiles_that_differ_from_the_pilot(tmp_path):
    path = _write_yaml(tmp_path / "xai.yaml", _approved_values())
    plan = _locked_plan(tmp_path)
    pilot = _pilot_dir(tmp_path, area_tertiles=(0.03, 0.09))
    with pytest.raises(LockError, match="area_tertiles"):
        lock_xai(path, pilot, plan)
    assert not Path(str(path) + ".sha256").exists()


def test_xai_lock_binds_the_pilots_cv_record_to_the_lock_record(tmp_path):
    path = _write_yaml(tmp_path / "xai.yaml", _approved_values())
    plan = _locked_plan(tmp_path)
    pilot = _pilot_dir(
        tmp_path, settings=_pilot_settings(cv_record_sha256="a" * 64)
    )
    with pytest.raises(LockError, match="CV record"):
        lock_xai(path, pilot, plan)
    assert not Path(str(path) + ".sha256").exists()
    assert not (tmp_path / "xai_lock_record.json").exists()


# ------------------------------------------------------------------- final XAI


def _tiny_fd(tmp_path: Path, recipe: dict):
    """One FD-seed checkpoint + its record + the locked-shape plan next to it."""
    model = PTXClassifier(recipe, pos_weight=1.0, pretrained=False)
    trainer = pl.Trainer(
        max_epochs=1,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        logger=False,
        enable_progress_bar=False,
        accelerator="cpu",
        devices=1,
        default_root_dir=str(tmp_path / "trainer"),
    )
    tiny = _DevDataset(labels=(1, 0), seed=5)
    trainer.fit(model, DataLoader(tiny, batch_size=2))

    out = tmp_path / "runs" / "fd" / WINNER / "seed_11"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "final.ckpt"
    trainer.save_checkpoint(str(checkpoint))
    record = {
        "winner": WINNER,
        "seed": 11,
        "tau": 0.5,
        "recipe_sha256": recipe_sha256(recipe),
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "winner_record_sha256": WINNER_RECORD_SHA256,
    }
    record_path = out / "fd_record.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    lock_file(record_path)

    plan = {
        "winner": WINNER,
        "recipe": recipe,
        "recipe_sha256": recipe_sha256(recipe),
        "tau": 0.5,
        "seeds": [11],
        "e_fd": 1,
        "winner_record_sha256": WINNER_RECORD_SHA256,
    }
    plan_path = tmp_path / "selection" / "fd_plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    lock_file(plan_path)
    return tmp_path / "runs" / "fd", plan_path


def _cohort_dataset(count: int, seed: int, with_split: bool) -> Dataset:
    class _Cohort(Dataset):
        def __init__(self):
            generator = torch.Generator().manual_seed(seed)
            self.image_ids = ["cohort-{:02d}".format(index) for index in range(count)]
            self.x = torch.rand(count, 1, IMG_SIZE, IMG_SIZE, generator=generator)
            self.masks = []
            for index in range(count):
                mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
                mask[4 + index:20 + index, 8:30] = 1.0
                self.masks.append(mask)

        def __len__(self):
            return len(self.image_ids)

        def __getitem__(self, index):
            item = {
                "data": self.x[index],
                "label": 1,
                "mask": self.masks[index],
                "image_id": self.image_ids[index],
                "pid": "patient{}".format(index % 3),
            }
            if with_split:
                item["split"] = "val"
            return item

    return _Cohort()


# --------------------------------------------- the frozen LayerCAM L candidate


def test_selected_l_option_must_be_a_preregistered_candidate():
    values = _approved_values()
    values["l_candidates"]["densenet121"] = ["head_conv", "features.norm5"]

    assert selected_l_entry(values, "densenet121") == "head_conv"

    # features.denseblock4 exists on the net, but it was never registered as an L
    # candidate, so it cannot be frozen as the post-OOF choice.
    values["selected"]["l_option"] = "features.denseblock4"
    with pytest.raises(ValueError, match="l_candidates.densenet121"):
        selected_l_entry(values, "densenet121")

    # the membership is per backbone: an efficientnet candidate is not a densenet one
    values["l_candidates"]["efficientnet_b3"] = ["blocks.6"]
    values["selected"]["l_option"] = "blocks.6"
    assert selected_l_entry(values, "efficientnet_b3") == "blocks.6"
    with pytest.raises(ValueError, match="l_candidates.densenet121"):
        selected_l_entry(values, "densenet121")


def test_selected_l_option_accepts_the_registered_fusion_entry():
    fusion = {"fusion": ["features.norm5", "head_conv"]}
    values = _approved_values()
    values["l_candidates"]["densenet121"] = ["head_conv", fusion]

    values["selected"]["l_option"] = "fusion"
    assert selected_l_entry(values, "densenet121") == fusion

    # a layer of the fusion is not itself a registered single-layer candidate
    values["selected"]["l_option"] = "features.norm5"
    with pytest.raises(ValueError, match="registered"):
        selected_l_entry(values, "densenet121")


def test_selected_l_entry_requires_candidates_for_the_recipe_backbone():
    values = _approved_values()
    del values["l_candidates"]["efficientnet_b3"]
    with pytest.raises(ValueError, match="l_candidates.efficientnet_b3"):
        selected_l_entry(values, "efficientnet_b3")


def test_final_xai_rejects_an_unregistered_l_option_before_building_the_data(
    tmp_path, monkeypatch
):
    """The frozen L choice is checked before cohorts, masks or checkpoints load."""
    recipe = {"img_size": IMG_SIZE, "backbone": "densenet121"}
    plan_path = tmp_path / "selection" / "fd_plan.json"
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(
        json.dumps(
            {
                "winner": WINNER,
                "recipe": recipe,
                "recipe_sha256": recipe_sha256(recipe),
                "tau": 0.5,
                "seeds": [11],
                "e_fd": 1,
                "winner_record_sha256": WINNER_RECORD_SHA256,
            }
        ),
        encoding="utf-8",
    )
    lock_file(plan_path)
    values = _approved_values()
    # A hand-made lock can register a label only on another backbone; the densenet
    # plan below must still reject it through the per-backbone guard before data.
    values["l_candidates"]["efficientnet_b3"] = ["features.denseblock4"]
    values["selected"]["l_option"] = "features.denseblock4"
    config_path = _write_yaml(tmp_path / "xai.yaml", values)
    lock_file(config_path)
    write_once_json(
        config_path.parent / "xai_lock_record.json",
        {
            "pilot_summary": "pilot/summary.json",
            "pilot_summary_sha256": "0" * 64,
            "fd_plan": str(plan_path),
            "fd_plan_sha256": require_locked(plan_path),
            "winner": WINNER,
            "xai_yaml": str(config_path),
            "xai_yaml_sha256": require_locked(config_path),
            "settings": {},
        },
    )
    analysis_plan = _locked_analysis_plan(tmp_path)

    def _unexpected(*_args, **_kwargs):
        raise AssertionError("no cohort dataset or development mask may be loaded")

    monkeypatch.setattr("ptx3.xai.run_final._final_datasets", _unexpected)
    monkeypatch.setattr("ptx3.xai.run_final._dev_positive_masks", _unexpected)

    with pytest.raises(ValueError, match="features.denseblock4"):
        run_final_xai(
            tmp_path / "runs" / "fd",
            [11],
            config_path,
            plan_path=plan_path,
            analysis_plan=analysis_plan,
            device="cpu",
        )


def test_final_xai_rejects_an_unknown_geometry_rule_before_building_the_data(
    tmp_path, monkeypatch
):
    """selected.geometry is checked before the plan, cohorts, masks or checkpoints."""
    values = _approved_values()
    values["selected"]["geometry"] = "corner_aligned"
    config_path = _write_yaml(tmp_path / "xai.yaml", values)
    # a lock file bypassing lock_xai's own check, as if it had been written by hand
    lock_file(config_path)
    analysis_plan = _locked_analysis_plan(tmp_path)

    def _unexpected(*_args, **_kwargs):
        raise AssertionError("no plan, dataset, mask or checkpoint may be read")

    monkeypatch.setattr("ptx3.xai.run_final._plan_for", _unexpected)
    monkeypatch.setattr("ptx3.xai.run_final._final_datasets", _unexpected)
    monkeypatch.setattr("ptx3.xai.run_final._dev_positive_masks", _unexpected)
    monkeypatch.setattr("ptx3.xai.run_final._seed_record", _unexpected)

    with pytest.raises(ValueError, match="corner_aligned"):
        run_final_xai(
            tmp_path / "runs" / "fd",
            [11],
            config_path,
            analysis_plan=analysis_plan,
            device="cpu",
        )


def _final_ready(cv_run, tmp_path):
    """A locked plan/record/xai config and the cheap overrides for the binding tests."""
    fd_root, plan_path = _tiny_fd(tmp_path, cv_run["recipe"])
    config_path = _write_yaml(tmp_path / "xai.yaml", _approved_values())
    lock_xai(config_path, _pilot_dir(tmp_path), plan_path)
    kwargs = dict(
        cohorts=("ptx498",),
        plan_path=plan_path,
        analysis_plan=_locked_analysis_plan(tmp_path),
        datasets={"ptx498": _cohort_dataset(1, 6, with_split=False)},
        dev_masks=[_masked((0,)).labels["img-00"]["mask"]],
        faithfulness=False,
        device="cpu",
    )
    return fd_root, plan_path, config_path, kwargs


def test_final_xai_requires_the_xai_lock_record(cv_run, tmp_path):
    """An old lock without `xai_lock_record.json` cannot drive the final run."""
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    record_path = config_path.parent / "xai_lock_record.json"
    Path(str(record_path) + ".sha256").unlink()
    record_path.unlink()
    out_dir = tmp_path / "xai_final_no_record"

    with pytest.raises(RuntimeError, match="xai_lock_record.json"):
        run_final_xai(fd_root, [11], config_path, out_dir=out_dir, **kwargs)
    assert not (out_dir / "seed_11").exists()

    # a record made for another fd plan does not bind this run
    other_plan = tmp_path / "selection" / "other_plan.json"
    other_plan.write_text(json.dumps({"winner": WINNER}), encoding="utf-8")
    lock_file(other_plan)
    write_once_json(
        record_path,
        {
            "pilot_summary": "pilot/summary.json",
            "pilot_summary_sha256": "0" * 64,
            "fd_plan": str(other_plan),
            "fd_plan_sha256": require_locked(other_plan),
            "winner": WINNER,
            "xai_yaml": str(config_path),
            "xai_yaml_sha256": require_locked(config_path),
            "settings": {},
        },
    )
    other_out = tmp_path / "xai_final_other_plan"
    with pytest.raises(RuntimeError, match="fd_plan_sha256"):
        run_final_xai(fd_root, [11], config_path, out_dir=other_out, **kwargs)
    assert not (other_out / "seed_11").exists()


def test_final_xai_requires_the_locked_analysis_plans_and_xai_yaml(cv_run, tmp_path):
    """Same common lock check as `predict`: both plans and xai.yaml before data."""
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    analysis_plan = kwargs["analysis_plan"]
    main_hash = Path(str(analysis_plan) + ".sha256")
    h_path = analysis_plan.with_name(analysis_plan.stem + "_h" + analysis_plan.suffix)
    h_hash = Path(str(h_path) + ".sha256")

    main_hash.unlink()
    out_dir = tmp_path / "xai_final_unlocked_analysis"
    with pytest.raises(LockError, match="not locked"):
        run_final_xai(fd_root, [11], config_path, out_dir=out_dir, **kwargs)
    assert not out_dir.exists()
    lock_file(analysis_plan)

    Path(str(config_path) + ".sha256").unlink()
    with pytest.raises(LockError, match="not locked"):
        run_final_xai(fd_root, [11], config_path, out_dir=out_dir, **kwargs)
    assert not out_dir.exists()
    lock_file(config_path)

    h_hash.unlink()
    with pytest.raises(LockError, match="not locked"):
        run_final_xai(fd_root, [11], config_path, out_dir=out_dir, **kwargs)
    assert not out_dir.exists()


def test_final_xai_smoke_runs_need_an_out_dir_outside_the_registered_root(
    cv_run, tmp_path
):
    """`--no-faithfulness` must never fill the registered CSVs with empty columns."""
    from ptx3.provenance import pipeline_root

    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    kwargs = dict(kwargs)
    kwargs.pop("dev_masks")

    with pytest.raises(RuntimeError, match="out-dir"):
        run_final_xai(
            fd_root, [11], config_path, plan_path=plan_path, device="cpu",
            cohorts=("ptx498",), faithfulness=False,
            analysis_plan=kwargs["analysis_plan"],
        )

    registered = pipeline_root() / "outputs" / "xai_final" / "smoke"
    with pytest.raises(RuntimeError, match="registered"):
        run_final_xai(
            fd_root, [11], config_path, plan_path=plan_path, device="cpu",
            cohorts=("ptx498",), faithfulness=False, out_dir=registered,
            analysis_plan=kwargs["analysis_plan"],
        )
    assert not registered.exists()

    # `report plan --xai-root` is free, so the plan's own registered root is guarded
    custom_root = tmp_path / "custom_xai"
    custom_plan = tmp_path / "custom" / "analysis_plan.json"
    custom_plan.parent.mkdir(parents=True)
    payload = {
        "families": [
            {
                "name": "custom",
                "comparisons": [
                    {
                        "kind": "saliency_paired",
                        "inputs": {"b": str(custom_root / "seed_11" / "x_l.csv")},
                    }
                ],
            }
        ]
    }
    for path in (
        custom_plan,
        custom_plan.with_name(custom_plan.stem + "_h" + custom_plan.suffix),
    ):
        path.write_text(json.dumps(payload), encoding="utf-8")
        lock_file(path)
    with pytest.raises(RuntimeError, match="registered"):
        run_final_xai(
            fd_root, [11], config_path, plan_path=plan_path, device="cpu",
            cohorts=("ptx498",), faithfulness=False, out_dir=custom_root,
            analysis_plan=custom_plan,
        )
    assert not custom_root.exists()


def test_final_xai_scores_the_one_seed_and_rejects_a_seed_average(
    cv_run, tmp_path, monkeypatch
):
    """Repeated seed flags collapse to one; distinct seeds are refused before data."""
    fd_root, plan_path = _tiny_fd(tmp_path, cv_run["recipe"])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["seeds"] = [11, 22]
    Path(str(plan_path) + ".sha256").unlink()
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    lock_file(plan_path)

    analysis_plan = _locked_analysis_plan(tmp_path)
    two_dir = tmp_path / "two_seeds"
    config_two = _write_yaml(two_dir / "xai.yaml", _approved_values())
    lock_xai(config_two, _pilot_dir(tmp_path), plan_path)
    kwargs = dict(
        cohorts=("ptx498",),
        plan_path=plan_path,
        analysis_plan=analysis_plan,
        datasets={"ptx498": _cohort_dataset(1, 6, with_split=False)},
        dev_masks=[_masked((0,)).labels["img-00"]["mask"]],
        faithfulness=False,
        device="cpu",
    )
    out_dir = tmp_path / "xai_final_two_seeds"
    with pytest.raises(ValueError, match="one FD seed"):
        run_final_xai(fd_root, [11, 22], config_two, out_dir=out_dir, **kwargs)
    assert not (out_dir / "seed_11").exists()
    assert not list(out_dir.rglob("*.sha256"))

    # the plan itself may not register a seed average either
    with pytest.raises(RuntimeError, match="one"):
        run_final_xai(fd_root, [11], config_two, out_dir=out_dir, **kwargs)
    assert not list(out_dir.rglob("*.sha256"))

    plan["seeds"] = [11]
    Path(str(plan_path) + ".sha256").unlink()
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    lock_file(plan_path)
    config_one = _write_yaml(tmp_path / "one_seed" / "xai.yaml", _approved_values())
    lock_xai(config_one, _pilot_dir(tmp_path), plan_path)
    kwargs["plan_path"] = plan_path

    seen = []
    real_net = run_final_module._model_net

    def _recording_net(checkpoint, device, expected_sha256=None):
        seen.append(str(checkpoint))
        return real_net(checkpoint, device, expected_sha256)

    monkeypatch.setattr(run_final_module, "_model_net", _recording_net)
    summary = run_final_xai(
        fd_root,
        [11, 11],
        config_one,
        out_dir=tmp_path / "xai_final_dup_seed",
        **kwargs,
    )
    assert summary["seeds"] == [11]
    assert len(seen) == 1


def test_final_xai_requires_a_locked_plan(cv_run, tmp_path):
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    Path(str(plan_path) + ".sha256").unlink()
    out_dir = tmp_path / "xai_final_unlocked_plan"

    with pytest.raises(LockError, match="not locked"):
        run_final_xai(fd_root, [11], config_path, out_dir=out_dir, **kwargs)
    assert not (out_dir / "seed_11").exists()
    assert not list(out_dir.rglob("*.sha256"))


def test_final_xai_requires_a_locked_seed_record(cv_run, tmp_path):
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    record_path = fd_root / WINNER / "seed_11" / "fd_record.json"
    Path(str(record_path) + ".sha256").unlink()
    out_dir = tmp_path / "xai_final_unlocked_record"

    with pytest.raises(LockError, match="not locked"):
        run_final_xai(fd_root, [11], config_path, out_dir=out_dir, **kwargs)
    assert not (out_dir / "seed_11").exists()
    assert not list(out_dir.rglob("*.sha256"))


def test_final_xai_rejects_a_seed_record_bound_to_another_cv_record(cv_run, tmp_path):
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    record_path = fd_root / WINNER / "seed_11" / "fd_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["winner_record_sha256"] = "c" * 64
    Path(str(record_path) + ".sha256").unlink()
    record_path.write_text(json.dumps(record), encoding="utf-8")
    lock_file(record_path)
    out_dir = tmp_path / "xai_final_wrong_cv_record"

    with pytest.raises(RuntimeError, match="winner_record_sha256"):
        run_final_xai(fd_root, [11], config_path, out_dir=out_dir, **kwargs)
    assert not (out_dir / "seed_11").exists()
    assert not list(out_dir.rglob("*.sha256"))

    # a record written before the winner-binding field existed is half-locked too
    record.pop("winner_record_sha256")
    Path(str(record_path) + ".sha256").unlink()
    record_path.write_text(json.dumps(record), encoding="utf-8")
    lock_file(record_path)
    old_out_dir = tmp_path / "xai_final_half_locked_record"
    with pytest.raises(RuntimeError, match="winner_record_sha256"):
        run_final_xai(fd_root, [11], config_path, out_dir=old_out_dir, **kwargs)
    assert not (old_out_dir / "seed_11").exists()
    assert not list(old_out_dir.rglob("*.sha256"))


def test_final_xai_rejects_a_plan_without_the_cv_record_binding(cv_run, tmp_path):
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan.pop("winner_record_sha256")
    Path(str(plan_path) + ".sha256").unlink()
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    lock_file(plan_path)
    out_dir = tmp_path / "xai_final_half_locked_plan"

    with pytest.raises(RuntimeError, match="winner_record_sha256"):
        run_final_xai(fd_root, [11], config_path, out_dir=out_dir, **kwargs)
    assert not (out_dir / "seed_11").exists()
    assert not list(out_dir.rglob("*.sha256"))


def test_final_xai_scores_only_the_locked_plans_seeds(cv_run, tmp_path):
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    out_dir = tmp_path / "xai_final_seed_guard"

    with pytest.raises(RuntimeError, match="approved seed"):
        run_final_xai(fd_root, [22], config_path, out_dir=out_dir, **kwargs)
    assert not (out_dir / "seed_22").exists()
    assert not list(out_dir.rglob("*.sha256"))


def test_final_rows_use_the_locked_area_tertiles(cv_run, tmp_path):
    """E3/E4 rows are bucketed with the locked pilot bounds, never recomputed."""
    fd_root, plan_path = _tiny_fd(tmp_path, cv_run["recipe"])
    # the cohort mask is 16*22/IMG_SIZE**2; these locked bounds put it mid. A
    # recomputation from the single E3 image would put it at the bound -> low (0).
    values = _approved_values()
    values["area_tertiles"] = [0.0, 0.5]
    config_path = _write_yaml(tmp_path / "xai.yaml", values)
    lock_xai(config_path, _pilot_dir(tmp_path, area_tertiles=(0.0, 0.5)), plan_path)
    out_dir = tmp_path / "xai_final_tertiles"
    run_final_xai(
        fd_root,
        [11],
        config_path,
        cohorts=("ptx498",),
        out_dir=out_dir,
        plan_path=plan_path,
        analysis_plan=_locked_analysis_plan(tmp_path),
        datasets={"ptx498": _cohort_dataset(1, 6, with_split=False)},
        dev_masks=[_masked((0,)).labels["img-00"]["mask"]],
        faithfulness=False,
        device="cpu",
    )

    for method in ("g0", "l", "mean_mask"):
        rows = pd.read_csv(out_dir / "seed_11" / "ptx498_{}.csv".format(method))
        assert "area_tertile" in rows.columns
        np.testing.assert_allclose(
            rows["area_fraction"].to_numpy(dtype=float), 352 / float(IMG_SIZE**2)
        )
        expected = area_tertile(rows["area_fraction"].iloc[0], values["area_tertiles"])
        assert expected == 1
        assert set(rows["area_tertile"]) == {expected}


def test_final_xai_writes_threshold_rows_and_skips_a_failed_identity(
    cv_run, tmp_path, monkeypatch
):
    fd_root, plan_path = _tiny_fd(tmp_path, cv_run["recipe"])
    config_path = _write_yaml(tmp_path / "xai.yaml", _approved_values())
    out_dir = tmp_path / "xai_final"
    kwargs = dict(
        cohorts=("ptx498", "chexlocalize"),
        out_dir=out_dir,
        plan_path=plan_path,
        analysis_plan=_locked_analysis_plan(tmp_path),
        datasets={
            "ptx498": _cohort_dataset(2, 1, with_split=False),
            "chexlocalize": _cohort_dataset(3, 2, with_split=True),
        },
        dev_masks=[_masked((0,)).labels["img-00"]["mask"], _masked((0,)).labels["img-04"]["mask"]],
        faithfulness=False,
        device="cpu",
    )

    with pytest.raises(LockError):
        run_final_xai(fd_root, [11], config_path, **kwargs)

    lock_xai(config_path, _pilot_dir(tmp_path), plan_path)
    monkeypatch.setattr(
        "ptx3.xai.run_final.hirescam_identity",
        lambda *args, **index: SimpleNamespace(
            ok=False, sum_raw=np.zeros(1), score_minus_bias=np.ones(1)
        ),
    )

    summary = run_final_xai(fd_root, [11], config_path, **kwargs)
    assert summary["h_identity"] == {"11": "not_tested"}
    assert summary["seeds"] == [11]

    seed_dir = out_dir / "seed_11"
    identity = json.loads((seed_dir / "identity.json").read_text(encoding="utf-8"))
    assert identity["h_identity"] == "not_tested"
    seed_summary = json.loads((seed_dir / "summary.json").read_text(encoding="utf-8"))
    assert seed_summary["tau"] == 0.5
    assert seed_summary["faithfulness"] is False
    assert seed_summary["margins"]["delta_F"] == pytest.approx(0.01)
    # the summary records the exact locked inputs the CSVs were produced from
    assert seed_summary["xai_sha256"] == sha256_file(config_path)
    assert summary["xai_sha256"] == sha256_file(config_path)
    assert seed_summary["plan_sha256"] == sha256_file(plan_path)
    assert summary["plan_sha256"] == sha256_file(plan_path)
    assert seed_summary["recipe_sha256"] == recipe_sha256(cv_run["recipe"])
    assert summary["winner_record_sha256"] == WINNER_RECORD_SHA256

    assert not (seed_dir / "ptx498_hirescam.csv").exists()
    for cohort in ("ptx498", "chexlocalize"):
        # failed identity is "sınanmadı", not an applicability verdict, and no H score
        assert seed_summary["cohorts"][cohort]["divergence"] == {"status": "sınanmadı"}
        assert seed_summary["cohorts"][cohort]["divergence_csv"] is None
        assert not (seed_dir / "{}_divergence.csv".format(cohort)).exists()
    for cohort, images in (("ptx498", 2), ("chexlocalize", 3)):
        g0 = pd.read_csv(seed_dir / "{}_g0.csv".format(cohort))
        assert {"image_id", "threshold", "pixel_auprc", "hit"} <= set(g0.columns)
        assert len(g0) == images * 3  # fixed A7 grid -> three rows per image
        assert set(g0["threshold"]) == {0.25, 0.5, 0.75}
        assert set(g0["image_id"]) == set(
            ["cohort-{:02d}".format(index) for index in range(images)]
        )
        for method in ("g0", "l", "mean_mask"):
            path = seed_dir / "{}_{}.csv".format(cohort, method)
            assert path.is_file()
            # every registered input carries its own lock hash
            assert Path(str(path) + ".sha256").is_file()

    assert not (seed_dir / "ptx498_g0_blur_2.csv").exists()
    assert not any("g0_blur" in path.name for path in seed_dir.glob("*.csv"))

    chex = pd.read_csv(seed_dir / "chexlocalize_g0.csv")
    assert set(chex["patient_id"].dropna()) == {"patient0", "patient1", "patient2"}
    assert set(chex["split"]) == {"val"}

    # the registered inputs are write-once: a second run refuses instead of replacing them
    with pytest.raises(RuntimeError, match="already exist"):
        run_final_xai(fd_root, [11], config_path, **kwargs)


def test_final_xai_with_a_passing_identity_writes_the_hirescam_faithfulness_rows(
    cv_run, tmp_path, monkeypatch
):
    monkeypatch.setattr(run_final_module, "_load_baseline_net", _fake_baseline_loader)
    fd_root, plan_path = _tiny_fd(tmp_path, cv_run["recipe"])
    config_path = _write_yaml(tmp_path / "xai.yaml", _approved_values())
    lock_xai(config_path, _pilot_dir(tmp_path), plan_path)
    out_dir = tmp_path / "xai_final_ok"
    kwargs = dict(
        cohorts=("ptx498",),
        out_dir=out_dir,
        plan_path=plan_path,
        analysis_plan=_locked_analysis_plan(tmp_path),
        datasets={"ptx498": _cohort_dataset(2, 9, with_split=False)},
        dev_masks=[
            _masked((0,)).labels["img-00"]["mask"],
            _masked((0,)).labels["img-04"]["mask"],
        ],
        faithfulness=True,
        device="cpu",
        baseline_cv_root=_baseline_cv_root(tmp_path),
        baseline_dataset=_cohort_dataset(2, 3, with_split=False),
    )

    summary = run_final_xai(fd_root, [11], config_path, **kwargs)
    assert summary["h_identity"] == {"11": "ok"}
    assert summary["baseline_cv"]["n_map_files"] == 2
    assert (out_dir / "baseline_cv" / "baseline_cv.json").is_file()

    seed_dir = out_dir / "seed_11"
    identity = json.loads((seed_dir / "identity.json").read_text(encoding="utf-8"))
    assert identity["h_identity"] == "ok"
    seed_summary = json.loads((seed_dir / "summary.json").read_text(encoding="utf-8"))
    assert seed_summary["faithfulness"] is True
    assert seed_summary["road_seed"] == 7

    hirescam = pd.read_csv(seed_dir / "ptx498_hirescam.csv")
    assert len(hirescam) == 2 * 3
    for column in ("road_morf", "road_lerf", "deletion_auc", "insertion_auc"):
        values = hirescam[column].to_numpy(dtype=float)
        assert np.isfinite(values).all(), column
    assert Path(str(seed_dir / "ptx498_hirescam.csv") + ".sha256").is_file()

    # B1: applicability is recomputed for this (checkpoint, cohort)
    cohort_div = seed_summary["cohorts"]["ptx498"]["divergence"]
    assert cohort_div["n"] == 2
    assert cohort_div["n_tanimli"] + cohort_div["n_tanimsiz"] == 2
    assert cohort_div["status"] in {"uygulanabilir", "uygulanamaz"}
    div_csv = pd.read_csv(seed_dir / "ptx498_divergence.csv")
    assert len(div_csv) == 2
    assert set(div_csv["status"]) <= {"özdeş", "farklı", "tanımsız"}

    # faithfulness off for one seed and on for another would silently register empty
    # columns, so the summary records the switch and the run stays write-once
    with pytest.raises(RuntimeError, match="already exist"):
        run_final_xai(fd_root, [11], config_path, **kwargs)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="needs MPS as a non-CPU stand-in for the cuda-default inference path",
)
def test_final_xai_moves_the_inputs_to_the_net_device(cv_run, tmp_path, monkeypatch):
    """Review2 finding 3: a non-CPU net crashed on the direct `net(x)` call.

    The identity probe is stubbed because `cams.hirescam_identity` wraps
    `torch.autocast(device_type="mps", ...)`, which torch rejects regardless of the
    runner; the subject here is the input/device plumbing of the CAM and scoring path.
    """
    monkeypatch.setattr(
        "ptx3.xai.run_final.hirescam_identity",
        lambda *args, **index: SimpleNamespace(
            ok=True, sum_raw=np.zeros(1), score_minus_bias=np.zeros(1)
        ),
    )
    fd_root, plan_path = _tiny_fd(tmp_path, cv_run["recipe"])
    config_path = _write_yaml(tmp_path / "xai.yaml", _approved_values())
    lock_xai(config_path, _pilot_dir(tmp_path), plan_path)
    out_dir = tmp_path / "xai_final_mps"

    summary = run_final_xai(
        fd_root,
        [11],
        config_path,
        cohorts=("ptx498",),
        out_dir=out_dir,
        plan_path=plan_path,
        analysis_plan=_locked_analysis_plan(tmp_path),
        datasets={"ptx498": _cohort_dataset(1, 4, with_split=False)},
        dev_masks=[_masked((0,)).labels["img-00"]["mask"]],
        faithfulness=False,
        device="mps",
    )
    assert summary["h_identity"]["11"] in ("ok", "not_tested")
    rows = pd.read_csv(out_dir / "seed_11" / "ptx498_g0.csv")
    assert len(rows) == 1
    assert np.isfinite(rows["prob"].to_numpy(dtype=float)).all()



# ------------------------------------------- E3 five-fold baseline-CV G0 archive


class _TinyBaselineBackbone(torch.nn.Module):
    """Stand-in for the stage-2 timm DenseNet: has ``features.denseblock4`` and a fc."""

    def __init__(self):
        super().__init__()
        from collections import OrderedDict

        self.features = torch.nn.Sequential(
            OrderedDict([("denseblock4", torch.nn.Conv2d(1, 3, 3, padding=1))])
        )
        self.fc = torch.nn.Linear(3, 1)

    def forward(self, x):
        return self.fc(self.features(x).mean(dim=(2, 3)))


def _fake_baseline_loader(checkpoint, device, expected_sha256=None):
    torch.manual_seed(int(Path(checkpoint).stem[-1]) + 100)
    return run_final_module._BaselineNet(_TinyBaselineBackbone())


def _baseline_cv_root(tmp_path: Path, folds: int = 5) -> Path:
    """A stage-2 checkpoint root holding B's cv record: ``densenet/densenet_512_logs``."""
    root = tmp_path / "ptx_stage2"
    run = root / "densenet" / "densenet_512_logs"
    run.mkdir(parents=True)
    entries = []
    for fold in range(folds):
        checkpoint = run / "fold{}.ckpt".format(fold)
        checkpoint.write_bytes("baseline-fold-{}".format(fold).encode())
        entries.append(
            {
                "fold": fold,
                "best_epoch": 3,
                "stopped_epoch": 5,
                "checkpoint_path": str(checkpoint),
                "sha256": sha256_file(checkpoint),
                "val_auroc": 0.9,
                "n_train": 10,
                "n_val": 2,
                "pos_weight": 1.0,
            }
        )
    record = {"model_name": "densenet", "img_size": 512, "k_folds": 5, "folds": entries}
    (run / "cv_record.json").write_text(json.dumps(record), encoding="utf-8")
    return root


def test_final_xai_archives_the_five_baseline_fold_g0_maps_of_every_e3_image(
    cv_run, tmp_path, monkeypatch
):
    monkeypatch.setattr(run_final_module, "_load_baseline_net", _fake_baseline_loader)
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    kwargs["datasets"] = {"ptx498": _cohort_dataset(2, 6, with_split=False)}
    root = _baseline_cv_root(tmp_path)
    out_dir = tmp_path / "xai_baseline"

    summary = run_final_xai(
        fd_root,
        [11],
        config_path,
        out_dir=out_dir,
        baseline_cv_root=root,
        baseline_dataset=_cohort_dataset(2, 3, with_split=False),
        **kwargs,
    )

    record = json.loads(
        (root / "densenet" / "densenet_512_logs" / "cv_record.json").read_text(
            encoding="utf-8"
        )
    )
    archive = summary["baseline_cv"]
    # five fold identities and their checkpoint hashes come from the verified record
    assert [entry["fold"] for entry in archive["folds"]] == [0, 1, 2, 3, 4]
    assert [entry["checkpoint_sha256"] for entry in archive["folds"]] == [
        entry["sha256"] for entry in record["folds"]
    ]
    assert archive["n_images"] == 2 and archive["n_map_files"] == 2
    baseline_dir = out_dir / "baseline_cv"
    summary_path = baseline_dir / "baseline_cv.json"
    assert Path(str(summary_path) + ".sha256").is_file()

    index = pd.read_csv(baseline_dir / "maps_index_ptx498.csv")
    assert len(index) == 2 * 5
    assert set(index["fold"]) == {0, 1, 2, 3, 4}
    assert set(index["method"]) == {"G0"}
    assert set(index["stage"]) == {"baseline_cv_final"}
    assert set(index["target_layer"]) == {"features.denseblock4"}

    for image_id in ("cohort-00", "cohort-01"):
        path = Path(index[index["image_id"] == image_id]["file"].iloc[0])
        assert Path(str(path) + ".sha256").is_file()
        with np.load(path) as stored:
            keys = sorted(key for key in stored.files if key != "meta")
            assert keys == ["raw|G0|fold{}".format(fold) for fold in range(5)]
            meta = json.loads(str(stored["meta"]))
            for fold in range(5):
                key = "raw|G0|fold{}".format(fold)
                assert stored[key].dtype == np.float32
                assert meta[key]["fold"] == fold
                assert meta[key]["checkpoint_sha256"] == record["folds"][fold]["sha256"]
                assert meta[key]["target_layer"] == "features.denseblock4"
            # signed ReLU-pre maps: no relu or min-max was applied, folds differ
            assert (stored["raw|G0|fold0"] < 0).any()
            assert not np.allclose(stored["raw|G0|fold0"], stored["raw|G0|fold1"])

    # write-once: the baseline archive is a registered artefact too
    with pytest.raises(RuntimeError, match="already exist"):
        run_final_xai(
            fd_root,
            [11],
            config_path,
            out_dir=out_dir,
            baseline_cv_root=root,
            baseline_dataset=_cohort_dataset(2, 3, with_split=False),
            **kwargs,
        )


def test_final_xai_baseline_archive_failure_publishes_nothing_and_can_be_retried(
    cv_run, tmp_path, monkeypatch
):
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    kwargs["datasets"] = {"ptx498": _cohort_dataset(2, 6, with_split=False)}
    root = _baseline_cv_root(tmp_path)
    out_dir = tmp_path / "xai_retry"
    run = dict(
        out_dir=out_dir,
        baseline_cv_root=root,
        baseline_dataset=_cohort_dataset(2, 3, with_split=False),
        **kwargs,
    )

    def failing_loader(checkpoint, device, expected_sha256=None):
        if Path(checkpoint).stem == "fold3":
            raise RuntimeError("fold 3 failed")
        return _fake_baseline_loader(checkpoint, device)

    monkeypatch.setattr(run_final_module, "_load_baseline_net", failing_loader)
    with pytest.raises(RuntimeError, match="fold 3 failed"):
        run_final_xai(fd_root, [11], config_path, **run)
    # the FD completion marker is never written and no half archive is left behind
    assert not (out_dir / "seed_11" / "summary.json").exists()
    assert not (out_dir / "baseline_cv").exists()
    assert not list(out_dir.glob("baseline_cv.staging*"))

    monkeypatch.setattr(run_final_module, "_load_baseline_net", _fake_baseline_loader)
    summary = run_final_xai(fd_root, [11], config_path, **run)
    assert summary["baseline_cv"]["n_map_files"] == 2
    assert (out_dir / "seed_11" / "summary.json").is_file()
    assert (out_dir / "baseline_cv" / "baseline_cv.json").is_file()


def test_baseline_cv_record_resolves_windows_paths_to_the_canonical_bundle_layout(
    tmp_path,
):
    """A bundle trained on Windows: recorded absolute paths, canonical checkpoints/fold_k."""
    root = tmp_path / "ptx_stage2"
    run = root / "densenet" / "densenet_512_logs"
    entries = []
    for fold in range(5):
        checkpoint = run / "checkpoints" / "fold_{}".format(fold) / "best-epoch={}.ckpt".format(fold + 1)
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes("fold-{}".format(fold).encode())
        entries.append(
            {
                "fold": fold,
                "checkpoint_path": "E:\\bitirme_tezi\\runs\\ckpt\\ptx_stage2\\densenet\\"
                "densenet_512_logs\\checkpoints\\fold_{}\\best-epoch={}.ckpt".format(fold, fold + 1),
                "sha256": sha256_file(checkpoint),
            }
        )
    record_path = run / "cv_record.json"
    record_path.write_text(
        json.dumps({"model_name": "densenet", "img_size": 512, "k_folds": 5, "folds": entries}),
        encoding="utf-8",
    )
    before = record_path.read_bytes()

    resolved = run_final_module._baseline_cv_record(root)

    assert record_path.read_bytes() == before
    assert [Path(e["checkpoint_path"]) for e in resolved["folds"]] == [
        run / "checkpoints" / "fold_{}".format(f) / "best-epoch={}.ckpt".format(f + 1)
        for f in range(5)
    ]
    assert resolved["folds"][0]["recorded_checkpoint_path"].startswith("E:\\")

    tampered = run / "checkpoints" / "fold_2" / "best-epoch=3.ckpt"
    tampered.write_bytes(b"other")
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        run_final_module._baseline_cv_record(root)
    tampered.unlink()
    with pytest.raises(RuntimeError, match="checkpoint is missing"):
        run_final_module._baseline_cv_record(root)


def test_baseline_cv_record_refuses_copies_of_one_checkpoint_as_five_folds(tmp_path):
    root = _baseline_cv_root(tmp_path)
    run = root / "densenet" / "densenet_512_logs"
    first = (run / "fold0.ckpt").read_bytes()
    (run / "fold1.ckpt").write_bytes(first)
    record = json.loads((run / "cv_record.json").read_text(encoding="utf-8"))
    record["folds"][1]["sha256"] = record["folds"][0]["sha256"]
    (run / "cv_record.json").write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(RuntimeError, match="distinct"):
        run_final_module._baseline_cv_record(root)


def test_final_xai_reuses_a_verified_baseline_archive_after_a_later_failure(
    cv_run, tmp_path, monkeypatch
):
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    kwargs["datasets"] = {"ptx498": _cohort_dataset(2, 6, with_split=False)}
    out_dir = tmp_path / "xai_reuse"
    run = dict(
        out_dir=out_dir,
        baseline_cv_root=_baseline_cv_root(tmp_path),
        baseline_dataset=_cohort_dataset(2, 3, with_split=False),
        **kwargs,
    )
    monkeypatch.setattr(run_final_module, "_load_baseline_net", _fake_baseline_loader)

    def broken(*args, **options):
        raise RuntimeError("mean mask publish failed")

    monkeypatch.setattr(run_final_module, "_publish_mean_mask", broken)
    with pytest.raises(RuntimeError, match="mean mask publish failed"):
        run_final_xai(fd_root, [11], config_path, **run)
    summary_path = out_dir / "baseline_cv" / "baseline_cv.json"
    published = summary_path.read_bytes()
    assert not (out_dir / "seed_11" / "summary.json").exists()
    monkeypatch.undo()
    monkeypatch.setattr(
        run_final_module,
        "_load_baseline_net",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must reuse, not recompute")),
    )

    summary = run_final_xai(fd_root, [11], config_path, **run)

    assert summary["baseline_cv"]["n_map_files"] == 2
    assert summary_path.read_bytes() == published
    assert (out_dir / "seed_11" / "summary.json").is_file()


def test_final_xai_refuses_a_published_baseline_archive_from_other_checkpoints(
    cv_run, tmp_path, monkeypatch
):
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    kwargs["datasets"] = {"ptx498": _cohort_dataset(1, 6, with_split=False)}
    out_dir = tmp_path / "xai_other"
    root = _baseline_cv_root(tmp_path)
    run = dict(
        out_dir=out_dir,
        baseline_cv_root=root,
        baseline_dataset=_cohort_dataset(1, 3, with_split=False),
        **kwargs,
    )
    monkeypatch.setattr(run_final_module, "_load_baseline_net", _fake_baseline_loader)
    monkeypatch.setattr(
        run_final_module, "_publish_mean_mask", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x"))
    )
    with pytest.raises(RuntimeError, match="x"):
        run_final_xai(fd_root, [11], config_path, **run)
    monkeypatch.undo()
    # another cv record: the published archive no longer matches and is kept untouched
    record_path = root / "densenet" / "densenet_512_logs" / "cv_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["best_note"] = "different record"
    record_path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(RuntimeError, match="does not match this run"):
        run_final_xai(fd_root, [11], config_path, **run)
    assert (out_dir / "baseline_cv" / "baseline_cv.json").is_file()


def test_final_xai_retries_after_a_mid_seed_failure_without_deleting_partial_outputs(
    cv_run, tmp_path, monkeypatch
):
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    kwargs["datasets"] = {"ptx498": _cohort_dataset(2, 6, with_split=False)}
    out_dir = tmp_path / "xai_mid"
    run = dict(
        out_dir=out_dir,
        baseline_cv_root=_baseline_cv_root(tmp_path),
        baseline_dataset=_cohort_dataset(2, 3, with_split=False),
        **kwargs,
    )
    monkeypatch.setattr(run_final_module, "_load_baseline_net", _fake_baseline_loader)
    real_g0 = run_final_module.g0
    calls = {"n": 0}

    def flaky_g0(net, x, *args, **options):
        calls["n"] += 1
        if calls["n"] == 2:  # second FD image: the first image's map file is locked
            raise RuntimeError("mid-seed failure")
        return real_g0(net, x, *args, **options)

    # the baseline archive uses g0 too; count only after it has been published
    monkeypatch.setattr(run_final_module, "g0", real_g0)
    original_archive = run_final_module._archive_baseline_g0

    def archive_then_arm(*args, **options):
        result = original_archive(*args, **options)
        monkeypatch.setattr(run_final_module, "g0", flaky_g0)
        return result

    monkeypatch.setattr(run_final_module, "_archive_baseline_g0", archive_then_arm)
    with pytest.raises(RuntimeError, match="mid-seed failure"):
        run_final_xai(fd_root, [11], config_path, **run)
    partial = list((out_dir / "seed_11" / "maps" / "ptx498").glob("*.npz"))
    assert partial and not (out_dir / "seed_11" / "summary.json").exists()

    monkeypatch.setattr(run_final_module, "g0", real_g0)
    before = sorted(path.name for path in partial)
    # the partial seed directory is neither renamed nor deleted nor overwritten
    with pytest.raises(RuntimeError, match="partial outputs"):
        run_final_xai(fd_root, [11], config_path, **run)
    assert sorted(
        path.name for path in (out_dir / "seed_11" / "maps" / "ptx498").glob("*.npz")
    ) == before
    assert not list(out_dir.glob("seed_11.incomplete-*"))


def test_final_xai_baseline_archive_uses_the_stage2_replay_geometry(
    cv_run, tmp_path, monkeypatch
):
    monkeypatch.setattr(run_final_module, "_load_baseline_net", _fake_baseline_loader)
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    out_dir = tmp_path / "xai_geometry"
    summary = run_final_xai(
        fd_root,
        [11],
        config_path,
        out_dir=out_dir,
        baseline_cv_root=_baseline_cv_root(tmp_path),
        baseline_dataset=_cohort_dataset(1, 3, with_split=False),
        **kwargs,
    )
    fd_geometry = summary["seed_summaries"][0]["geometry"]
    assert summary["baseline_cv"]["geometry"] == "full_extent"
    index = pd.read_csv(out_dir / "baseline_cv" / "maps_index_ptx498.csv")
    assert set(index["geometry"]) == {"full_extent"}
    with np.load(Path(index["file"].iloc[0])) as stored:
        meta = json.loads(str(stored["meta"]))
    assert {entry["geometry"] for entry in meta.values()} == {"full_extent"}
    assert fd_geometry in ("full_extent", "center_aligned")


def test_checkpoint_loaders_hash_and_load_one_byte_snapshot(tmp_path):
    import hashlib

    checkpoint = tmp_path / "fold0.ckpt"
    checkpoint.write_bytes(b"verified bytes")
    good = hashlib.sha256(b"verified bytes").hexdigest()

    # the snapshot handed to the loader is exactly the hashed bytes
    assert run_final_module._checkpoint_snapshot(checkpoint, good).read() == b"verified bytes"
    # bytes that differ from the record never reach a loader, whatever the file is later
    checkpoint.write_bytes(b"swapped")
    with pytest.raises(RuntimeError, match="sha256 mismatch at load time"):
        run_final_module._checkpoint_snapshot(checkpoint, good)
    with pytest.raises(RuntimeError, match="sha256 mismatch at load time"):
        run_final_module._load_baseline_net(checkpoint, "cpu", good)
    with pytest.raises(RuntimeError, match="sha256 mismatch at load time"):
        run_final_module._model_net(checkpoint, "cpu", good)


def test_mean_mask_publish_completes_a_missing_sidecar_only_for_identical_content(
    tmp_path,
):
    path = tmp_path / "baselines" / "mean_mask.npz"
    arrays = {
        "mean_mask": np.arange(4, dtype=np.float32).reshape(2, 2),
        "n_masks": np.asarray(3, dtype=np.int64),
        "meta": np.asarray(
            json.dumps({"stage": "xai_final", "geometry": "full_extent", "img_size": 8})
        ),
    }
    run_final_module._publish_mean_mask(path, arrays)
    sidecar = Path(str(path) + ".sha256")
    data = path.read_bytes()
    sidecar.unlink()  # interrupted publish: data without its hash file

    run_final_module._publish_mean_mask(path, arrays)
    assert path.read_bytes() == data and sidecar.is_file()

    sidecar.unlink()
    different = dict(arrays, mean_mask=arrays["mean_mask"] + 1)
    with pytest.raises(RuntimeError, match="differs"):
        run_final_module._publish_mean_mask(path, different)
    assert path.read_bytes() == data and not sidecar.exists()


def test_final_xai_refuses_a_second_run_on_a_locked_output_root(cv_run, tmp_path):
    import fcntl

    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    out_dir = tmp_path / "xai_busy"
    out_dir.mkdir()
    with open(out_dir / ".xai_final.lock", "a") as other_run:
        fcntl.flock(other_run, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="another `xai final` run"):
            run_final_xai(fd_root, [11], config_path, out_dir=out_dir, **kwargs)
    assert not (out_dir / "seed_11").exists()
    assert not (out_dir / "baselines").exists()


def test_final_xai_refuses_a_registered_e3_run_without_the_baseline_checkpoints(
    cv_run, tmp_path
):
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    kwargs["faithfulness"] = True
    out_dir = tmp_path / "xai_no_baseline"

    with pytest.raises(ValueError, match="baseline_cv_root"):
        run_final_xai(fd_root, [11], config_path, out_dir=out_dir, **kwargs)
    assert not out_dir.exists()


def test_final_xai_refuses_a_baseline_checkpoint_that_changed(cv_run, tmp_path):
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    root = _baseline_cv_root(tmp_path)
    (root / "densenet" / "densenet_512_logs" / "fold3.ckpt").write_bytes(b"tampered")
    out_dir = tmp_path / "xai_tampered"

    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        run_final_xai(
            fd_root,
            [11],
            config_path,
            out_dir=out_dir,
            baseline_cv_root=root,
            baseline_dataset=_cohort_dataset(1, 3, with_split=False),
            **kwargs,
        )
    assert not out_dir.exists()


def test_final_xai_refuses_a_baseline_record_without_five_folds(cv_run, tmp_path):
    fd_root, plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    root = _baseline_cv_root(tmp_path, folds=4)
    out_dir = tmp_path / "xai_four_folds"

    with pytest.raises(RuntimeError, match="fold indices"):
        run_final_xai(
            fd_root,
            [11],
            config_path,
            out_dir=out_dir,
            baseline_cv_root=root,
            baseline_dataset=_cohort_dataset(1, 3, with_split=False),
            **kwargs,
        )
    assert not out_dir.exists()


def test_baseline_net_loader_reproduces_the_stage2_checkpoint_logits(tmp_path):
    import timm

    model = timm.create_model("densenet121", pretrained=False, num_classes=1, in_chans=1)
    model.eval()
    checkpoint = tmp_path / "fold0.ckpt"
    torch.save(
        {
            "state_dict": {"model." + key: value for key, value in model.state_dict().items()},
            "hyper_parameters": {"model_name": "densenet121"},
        },
        checkpoint,
    )
    x = torch.rand(1, 1, 64, 64)

    net = run_final_module._load_baseline_net(checkpoint, "cpu")

    assert not net.training
    torch.testing.assert_close(net(x), model(x))
    from ptx3.xai.cams import g0

    raw = g0(net, x, "features.denseblock4").raw
    assert raw.shape == (1, 2, 2) and np.isfinite(raw).all()

@pytest.mark.real_data
def test_masked_dev_loader_holds_exactly_the_fold_manifest_positives():
    from sharpness_matters.ptx.corrected.make_fold_manifest import load_fold_manifest

    from ptx3.xai.run_oof import _masked_dev_dataset

    configs = Path(__file__).resolve().parents[1] / "configs"
    recipe = compose_recipe(
        load_common(configs / "common.yaml"),
        load_candidate(configs / "candidates" / "D01.yaml"),
    ).to_dict()
    dataset, expected = _masked_dev_dataset(recipe)
    frame = load_fold_manifest()
    positives = [
        str(image_id)
        for image_id, label in zip(frame["image_id"], frame["label"].astype(int))
        if label == 1
    ]
    assert len(positives) > 1000
    assert list(dataset.image_ids) == expected == positives
    assert all(int(dataset.labels[image_id]["label"]) == 1 for image_id in dataset.image_ids)
    assert dataset.labels[expected[0]]["mask"].shape == (1024, 1024)


# ------------------------------------------------------------------- XAI cost (#9)


def test_xai_cost_subset_is_deterministic_and_bound_to_the_real_manifest_hash():
    cohort = ["img-{:03d}".format(index) for index in range(150)]
    manifest = hashlib.sha256(b"frozen-siim-folds").hexdigest()

    first = select_xai_cost_subset(
        reversed(cohort), size=100, seed=7, manifest_sha256=manifest
    )
    second = select_xai_cost_subset(
        cohort, size=100, seed=7, manifest_sha256=manifest
    )

    assert first == second
    assert first["seed"] == 7
    assert first["requested_n"] == 100
    assert first["n"] == 100
    assert first["cohort_n"] == 150
    assert first["uses_all_images"] is False
    assert first["manifest_sha256"] == manifest
    assert first["selection_basis"] == "frozen_manifest_sha256"
    # the id digest covers the selected ids in measurement order, not the cohort
    expected = hashlib.sha256(
        ("\n".join(first["image_ids"]) + "\n").encode("utf-8")
    ).hexdigest()
    assert first["id_digest"] == expected

    # a different real manifest hash changes the derived order/subset
    other_manifest = hashlib.sha256(b"another-frozen-manifest").hexdigest()
    other = select_xai_cost_subset(
        cohort, size=100, seed=7, manifest_sha256=other_manifest
    )
    assert other["image_ids"] != first["image_ids"]
    assert other["id_digest"] != first["id_digest"]

    # no manifest hash is recorded as missing, never fabricated from the ids
    unbound = select_xai_cost_subset(cohort, size=100, seed=7)
    assert unbound["manifest_sha256"] is None
    assert unbound["selection_basis"] == "seed_only"
    assert len(unbound["id_digest"]) == 64
    assert unbound["id_digest"] != first["manifest_sha256"]

    # a cohort under the fixed size uses every image and records the real n
    small = select_xai_cost_subset(cohort[:7], manifest_sha256=manifest)
    assert small["n"] == small["cohort_n"] == 7
    assert small["uses_all_images"] is True
    assert set(small["image_ids"]) == set(cohort[:7])

    with pytest.raises(ValueError, match="64-character hex"):
        select_xai_cost_subset(cohort, manifest_sha256="not-a-sha256")


def test_measure_xai_cost_records_per_method_time_or_peak_and_failures():
    samples = [
        (image_id, torch.zeros(1, 1, 4, 4)) for image_id in ("a", "b", "c", "d")
    ]

    def _explain(_image_id, x):
        return x.sum()

    def _boom(_image_id, _x):
        raise RuntimeError("method-exploded")

    subset = select_xai_cost_subset([image_id for image_id, _ in samples], size=3, seed=5)
    record = measure_xai_cost(
        {"g0": _explain, "bad": _boom},
        samples,
        "cpu",
        subset=subset,
        plain_inference=_explain,
        warmup_iterations=2,
        warmup_seconds=0.0,
        block_iterations=3,
        min_blocks=2,
        max_block_seconds=0.0,
    )

    assert record["status"] == "ok"
    assert record["subset"]["n"] == 3 and record["subset"]["seed"] == 5
    assert record["failed_methods"] == ["bad"]
    assert record["hardware"]["precision"] is None
    assert "g0" in record["methods"] and "bad" in record["methods"]

    good = record["methods"]["g0"]
    assert good["status"] == "ok"
    assert good["batch_size"] == 1
    assert good["n_images"] == 3
    timing = good["time_per_image_s"]
    assert timing["blocks"] >= 2 and timing["iterations"] >= 6
    assert timing["median_s"] >= 0.0 and timing["iqr_s"] >= 0.0
    assert timing["p50_s"] >= 0.0 and timing["p90_s"] >= timing["p50_s"]
    assert good["peak_memory"]["max_memory_allocated_bytes"] is None
    assert good["peak_memory"]["max_memory_reserved_bytes"] is None
    # M §15.12: the baseline-relative peak is a labelled difference, never the same
    # number as the total window peak
    assert good["peak_delta_vs_plain_inference"]["max_memory_allocated_bytes"] is None
    assert "duz cikarima gore tepe farki" in good["peak_delta_vs_plain_inference"]["label"]

    failed = record["methods"]["bad"]
    assert failed["status"] == "failed"
    assert "method-exploded" in failed["error"]


def test_measure_xai_cost_reports_failed_when_every_method_fails():
    def _boom(_image_id, _x):
        raise RuntimeError("all-broken")

    record = measure_xai_cost(
        {"g0": _boom},
        [("a", torch.zeros(1, 1, 2, 2))],
        "cpu",
        warmup_iterations=1,
        warmup_seconds=0.0,
        block_iterations=1,
        min_blocks=1,
        max_block_seconds=0.0,
    )
    assert record["status"] == "failed"
    assert record["failed_methods"] == ["g0"]
    assert record["error"]


def test_cohort_manifest_hash_uses_the_manifest_that_defined_the_cohort(
    tmp_path, monkeypatch
):
    for name in ("chexlocalize_xai.csv", "chexlocalize_cls.csv", "ptx498_cohort.csv"):
        (tmp_path / name).write_text("image_id\n{}\n".format(name), encoding="utf-8")
    monkeypatch.setattr(run_oof_module, "manifest_dir", lambda: tmp_path)

    assert run_final_module.cohort_manifest_sha256("chexlocalize") == sha256_file(
        tmp_path / "chexlocalize_xai.csv"
    )
    assert run_final_module.cohort_manifest_sha256("ptx498") == sha256_file(
        tmp_path / "ptx498_cohort.csv"
    )
    assert run_final_module.cohort_manifest_sha256("unknown") is None
    (tmp_path / "ptx498_cohort.csv").unlink()
    # a missing manifest is recorded as missing, never hashed from other files
    assert run_final_module.cohort_manifest_sha256("ptx498") is None


def test_random_baseline_records_both_existing_and_road_controls():
    from ptx3.xai.run_oof import random_baseline, random_curve_arrays

    class _Mean(torch.nn.Module):
        def forward(self, x):
            return x.mean(dim=(1, 2, 3)).reshape(x.shape[0], 1)

    x = torch.rand(1, 1, 32, 32)
    curves = random_baseline(
        _Mean(), x, steps=2, baseline="zero", road_seed=7, image_id="a", atom_px=8
    )

    # the pre-existing random deletion/insertion control is unchanged
    assert curves["random_deletion_auc"].shape == (1,)
    assert curves["random_insertion_auc"].shape == (1,)
    assert curves["random_deletion_curve"].shape == (5, 3)
    assert curves["curve_fractions"].shape == (3,)
    # the random-order ROAD control uses the same A5 percent grids
    assert curves["random_road_morf"].shape == (1,)
    assert curves["random_road_morf_full"].shape == (1,)
    assert curves["random_road_morf_curve"].shape == (5, 5)
    assert curves["random_road_morf_full_curve"].shape == (5, 9)
    np.testing.assert_allclose(
        curves["random_road_morf_full"][0],
        curves["random_road_morf_full_curve"].mean(axis=1).mean(axis=0),
    )
    assert curves["road_deleted_percents"].tolist() == [10.0, 20.0, 30.0, 40.0, 50.0]
    assert curves["road_full_deleted_percents"].tolist() == [
        10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0
    ]
    arrays = random_curve_arrays(curves)
    assert {
        "random|deletion_curve",
        "random|insertion_curve",
        "random|road_morf_curve",
        "random|road_morf_full_curve",
        "random|road_deleted_percents",
    } <= set(arrays)


def test_per_image_faithfulness_payload_merges_method_and_random_control_keys():
    from ptx3.xai.run_final import FAITHFULNESS_COLUMNS
    from ptx3.xai.run_oof import (
        faithfulness_curves,
        random_baseline,
        random_curve_arrays,
    )

    class _Mean(torch.nn.Module):
        def forward(self, x):
            return x.mean(dim=(1, 2, 3)).reshape(x.shape[0], 1)

    net = _Mean()
    x = torch.rand(1, 1, 32, 32)
    summary, arrays = faithfulness_curves(
        net, x, x.numpy()[0, 0], steps=2, baseline="zero",
        road_seed=7, image_id="a", atom_px=8,
    )
    random_curves = random_baseline(
        net, x, steps=2, baseline="zero", road_seed=7, image_id="a", atom_px=8
    )
    payload = {
        "prob": np.asarray(0.5, dtype=np.float64),
        **arrays,
        **random_curve_arrays(random_curves),
    }

    # method ROAD/deletion curves are present, and the two control families coexist
    assert payload["road_morf_curve"].shape == (5,)
    assert payload["road_morf_full_curve"].shape == (9,)
    assert payload["deletion_curve"].shape == (3,)
    assert payload["random|deletion_curve"].shape == (5, 3)
    assert payload["random|road_morf_curve"].shape == (5, 5)
    assert payload["random|road_morf_full_curve"].shape == (5, 9)
    # the per-image records stay 0-d scalars for both control families
    assert payload["random|deletion_auc"].shape == ()
    assert payload["random|road_morf"].shape == ()
    assert payload["random|road_morf_full"].shape == ()
    # the ROAD axes are separate from the deletion fraction axis
    assert payload["random|road_deleted_percents"].shape == (5,)
    assert payload["random|road_full_deleted_percents"].shape == (9,)
    # every new CSV column has a value in the per-method summary row
    assert set(FAITHFULNESS_COLUMNS) >= {
        "random_deletion_auc",
        "random_insertion_auc",
        "random_road_morf",
        "random_road_lerf",
        "random_road_morf_full",
        "random_road_lerf_full",
    }
    row = dict(summary)
    row.update(
        {
            "random_deletion_auc": random_curves["random_deletion_auc"][0],
            "random_insertion_auc": random_curves["random_insertion_auc"][0],
            "random_road_morf": random_curves["random_road_morf"][0],
            "random_road_lerf": random_curves["random_road_lerf"][0],
            "random_road_morf_full": random_curves["random_road_morf_full"][0],
            "random_road_lerf_full": random_curves["random_road_lerf_full"][0],
            "road_seed": 7,
        }
    )
    assert set(FAITHFULNESS_COLUMNS) <= set(row)


def test_measure_xai_cost_restarts_the_fixed_order_after_warmup():
    seen = []

    def _explain(image_id, x):
        seen.append(image_id)
        return x.sum()

    samples = [("a", torch.zeros(1, 1, 2, 2)), ("b", torch.zeros(1, 1, 2, 2))]
    subset = select_xai_cost_subset(["a", "b"], size=2, seed=0)
    order = list(subset["image_ids"])
    record = measure_xai_cost(
        {"g0": _explain},
        samples,
        "cpu",
        subset=subset,
        warmup_iterations=3,
        warmup_seconds=0.0,
        block_iterations=4,
        min_blocks=1,
        max_block_seconds=0.0,
        max_iqr_ratio=1.0,
    )

    assert record["methods"]["g0"]["time_per_image_s"]["warmup_iterations"] == 3
    # warm-up walks the fixed order 1.5 times; the measured window restarts at the
    # first image and keeps the same order instead of continuing the rotated cycle
    assert seen[:3] == [order[0], order[1], order[0]]
    assert seen[3:7] == [order[0], order[1], order[0], order[1]]


def test_measure_xai_cost_records_no_plain_reference_on_cpu():
    subset = select_xai_cost_subset(["a"], size=1, seed=0)
    record = measure_xai_cost(
        {"g0": lambda _image_id, x: x.sum()},
        [("a", torch.zeros(1, 1, 2, 2))],
        "cpu",
        subset=subset,
        plain_inference=lambda _image_id, x: x.sum(),
        warmup_iterations=1,
        warmup_seconds=0.0,
        block_iterations=1,
        min_blocks=1,
        max_block_seconds=0.0,
    )
    assert record["status"] == "ok"
    # CUDA-style peak fields are not measured on CPU, so the reference is not run
    assert record["plain_inference"]["status"] == "not_measured"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_measure_xai_cost_plain_reference_uses_cuda_float32_and_failure_is_partial():
    seen = []

    def _plain(_image_id, x):
        seen.append((x.device.type, x.dtype))
        return x.sum()

    def _boom(_image_id, _x):
        raise RuntimeError("plain-reference-broken")

    samples = [("a", torch.zeros(1, 1, 2, 2, dtype=torch.float64))]
    subset = select_xai_cost_subset(["a"], size=1, seed=0)
    settings = dict(
        subset=subset,
        warmup_iterations=1,
        warmup_seconds=0.0,
        block_iterations=1,
        min_blocks=1,
        max_block_seconds=0.0,
    )

    ok = measure_xai_cost(
        {"g0": lambda _image_id, x: x.sum()},
        samples,
        "cuda",
        plain_inference=_plain,
        **settings,
    )
    assert ok["status"] == "ok"
    assert ok["plain_inference"]["status"] == "ok"
    assert seen and all(device == "cuda" and dtype == torch.float32 for device, dtype in seen)

    partial = measure_xai_cost(
        {"g0": lambda _image_id, x: x.sum()},
        samples,
        "cuda",
        plain_inference=_boom,
        **settings,
    )
    assert partial["methods"]["g0"]["status"] == "ok"
    assert partial["plain_inference"]["status"] == "failed"
    assert "plain-reference-broken" in partial["plain_inference"]["peak_memory"]["error"]
    assert partial["status"] == "partial"
    assert "partial" in partial["error"] or "plain reference" in partial["error"]


def _scientific_files(root):
    """Every written artefact except the run summary, the cost record and path hashes.

    The two runs write different out_dir paths, so the absolute path they embed in the
    index CSVs is normalised away; ``.sha256`` sidecars of those CSVs would then differ
    by construction and are skipped (every map/curve/CSV payload is still compared).
    """
    excluded = {"summary.json"}
    prefix = str(root).encode("utf-8")
    files = {}
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file():
            continue
        name = path.name
        if name in excluded or name.startswith(XAI_COST_JSON) or name.endswith(".sha256"):
            continue
        files[path.relative_to(root)] = path.read_bytes().replace(prefix, b"<root>")
    return files


def test_oof_xai_cost_record_is_wired_and_measurement_never_changes_science(
    cv_run, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        run_oof_module, "utc_now", lambda: "2026-01-01T00:00:00+00:00"
    )
    common = dict(
        winner=WINNER,
        dataset=_masked((0, 4)),
        folds=cv_run["folds"],
        faithfulness=True,
        device="cpu",
        n_pairs=2,
    )
    measured_dir = tmp_path / "cost_measured"
    summary = run_oof_xai(cv_run["cv_root"], _xai_values(), out_dir=measured_dir, **common)

    cost_path = measured_dir / XAI_COST_JSON
    assert summary["outputs"]["xai_cost_json"] == str(cost_path)
    assert summary["outputs"]["xai_cost_sha256"] == sha256_file(cost_path)
    assert summary["outputs"]["xai_cost_status"] == "ok"
    record = json.loads(cost_path.read_text(encoding="utf-8"))
    assert record["status"] == "ok"
    assert record["subset"]["n"] == 2 and record["subset"]["seed"] == 0
    assert {"g0", "hirescam", "head_conv", "mean_mask"} <= set(record["methods"])
    for method in ("g0", "hirescam", "head_conv"):
        entry = record["methods"][method]
        assert entry["status"] == "ok"
        assert entry["time_per_image_s"]["median_s"] >= 0.0
        assert "peak_memory" in entry
        assert "peak_delta_vs_plain_inference" in entry
    assert record["methods"]["mean_mask"]["status"] == "not_measured"

    # A measurement failure is recorded and the run continues; the scientific files
    # are byte-identical to the fully measured run (fixed clock so timestamps match).
    fail_dir = tmp_path / "cost_failed"

    def _boom(*_args, **_kwargs):
        raise RuntimeError("cost-boom")

    monkeypatch.setattr(run_oof_module, "measure_xai_cost", _boom)
    failed_summary = run_oof_xai(
        cv_run["cv_root"], _xai_values(), out_dir=fail_dir, **common
    )
    assert failed_summary["outputs"]["xai_cost_status"] == "failed"
    failed_record = json.loads(
        (fail_dir / XAI_COST_JSON).read_text(encoding="utf-8")
    )
    assert failed_record["status"] == "failed"
    assert "cost-boom" in failed_record["error"]

    assert _scientific_files(measured_dir) == _scientific_files(fail_dir)


def test_final_xai_records_the_cost_next_to_the_seed_summary(
    cv_run, tmp_path, monkeypatch
):
    monkeypatch.setattr(run_final_module, "_load_baseline_net", _fake_baseline_loader)
    fd_root, plan_path = _tiny_fd(tmp_path, cv_run["recipe"])
    config_path = _write_yaml(tmp_path / "xai.yaml", _approved_values())
    lock_xai(config_path, _pilot_dir(tmp_path), plan_path)
    out_dir = tmp_path / "xai_final_cost"
    kwargs = dict(
        cohorts=("ptx498",),
        out_dir=out_dir,
        plan_path=plan_path,
        analysis_plan=_locked_analysis_plan(tmp_path),
        datasets={"ptx498": _cohort_dataset(2, 9, with_split=False)},
        dev_masks=[
            _masked((0,)).labels["img-00"]["mask"],
            _masked((0,)).labels["img-04"]["mask"],
        ],
        faithfulness=True,
        device="cpu",
        baseline_cv_root=_baseline_cv_root(tmp_path),
        baseline_dataset=_cohort_dataset(2, 3, with_split=False),
    )

    run_final_xai(fd_root, [11], config_path, **kwargs)

    seed_dir = out_dir / "seed_11"
    seed_summary = json.loads((seed_dir / "summary.json").read_text(encoding="utf-8"))
    cost_path = seed_dir / XAI_COST_JSON
    assert seed_summary["outputs"]["xai_cost_json"] == str(cost_path)
    assert seed_summary["outputs"]["xai_cost_sha256"] == sha256_file(cost_path)
    record = json.loads(cost_path.read_text(encoding="utf-8"))
    assert record["status"] == "ok"
    assert record["cohort"] == "ptx498" and record["seed"] == 11
    assert record["subset"]["n"] == 2
    assert {"g0", "hirescam", "l", "mean_mask"} <= set(record["methods"])
    assert record["methods"]["g0"]["time_per_image_s"]["median_s"] >= 0.0
    assert record["methods"]["mean_mask"]["status"] == "not_measured"
    # the baseline cam is measured on its own stage-2 input pipeline, never silently
    # reported as an FD-net measurement
    assert record["baseline_cv"]["status"] == "ok"
    assert record["baseline_cv"]["methods"]["baseline_g0"]["status"] == "ok"


def test_final_xai_smoke_run_records_a_skipped_cost_without_writing_it(
    cv_run, tmp_path
):
    fd_root, _plan_path, config_path, kwargs = _final_ready(cv_run, tmp_path)
    out_dir = tmp_path / "xai_final_smoke_no_cost"

    run_final_xai(fd_root, [11], config_path, out_dir=out_dir, **kwargs)

    seed_dir = out_dir / "seed_11"
    seed_summary = json.loads((seed_dir / "summary.json").read_text(encoding="utf-8"))
    assert seed_summary["outputs"]["xai_cost_json"] is None
    assert seed_summary["outputs"]["xai_cost_status"] == "skipped"
    assert not (seed_dir / XAI_COST_JSON).exists()
