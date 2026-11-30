"""V5 (part 1): OOF XAI pilot, the xai.yaml lock and the final-cohort XAI run.

Everything runs on synthetic 64 px data with randomly initialised DenseNet-121 nets,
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
from ptx3.xai.run_final import lock_xai, run_final_xai, selected_l_entry
from ptx3.xai.run_oof import run_oof_xai

REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
WINNER = "D01"
IMG_SIZE = 64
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
        "thresholds": [0.5],
        "geometry": {"head_conv": "full_extent"},
        "l_candidates": {
            "densenet121": ["head_conv"],
            "efficientnet_b3": ["blocks.6"],
        },
        "road_percentiles": [50],
        "road": {"seed": 7},
        "deletion": {"steps": 2, "baseline": "zero"},
        "sanity": {"ssim_grid": 8, "randomization": ["cascading"]},
        "identity_rtol": 1.0e-4,
        "bootstrap": {"n": 4, "seed": 0},
        "selected": None,
        "margins": None,
        "divergence_min_fraction": None,
        "area_tertiles": None,
    }


def _approved_values() -> dict:
    values = _xai_values()
    values["status"] = "approved"
    values["selected"] = {
        "l_option": "head_conv",
        "geometry": "full_extent",
        "cam_threshold": 0.5,
    }
    values["margins"] = {
        "delta_F": 0.01,
        "eps_F": 0.01,
        "eps_AUPRC": 0.01,
        "delta_L": 0.01,
    }
    values["divergence_min_fraction"] = 0.5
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
        "road_percentiles": [50.0],
        "deletion_steps": 2,
        "deletion_baseline": "zero",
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
    thresholds=(0.5,),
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
    assert summary["thresholds"] == [0.5]
    assert summary["road_seed"] == 7
    assert summary["identity_all_ok"] is True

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
        assert set(group["threshold"]) == {0.5}
        assert set(group["seed"]) == {0}
        probabilities = {round(float(value), 6) for value in group["prob"]}
        assert len(probabilities) == 1
        assert probabilities.pop() == pytest.approx(
            float(oof_prob[image_id]), abs=1e-4
        )
    # one row per (image, method, threshold): threshold-free metrics repeat, not multiply
    counts = localization.groupby(["image_id", "method"]).size()
    assert set(counts.unique()) == {1}
    assert {"g0", "hirescam", "head_conv", "mean_mask"} <= set(
        localization["method"]
    )
    assert "g0_blur_2" not in set(localization["method"])
    assert summary["mean_mask_folds_skipped"] == []
    # The summary freezes the canonical settings the lock compares against xai.yaml.
    assert summary["settings"]["road_seed"] == 7
    assert summary["settings"]["deletion_baseline"] == "zero"
    assert summary["settings"]["bootstrap"] == {"n": 4, "seed": 0}
    assert summary["settings"]["fusion_layers"] is None
    assert "blur_sigmas_px" not in summary

    assert summary["outputs"]["n_map_files"] == 2
    maps = np.load(out_dir / "maps" / "img-00.npz")
    assert {"gt|g0", "raw|g0", "gt|mean_mask"} <= set(maps.files)
    assert maps["gt|g0"].shape == (IMG_SIZE, IMG_SIZE)

    faithfulness = pd.read_csv(out_dir / "faithfulness.csv")
    assert {"road_morf", "road_lerf", "deletion_auc", "insertion_auc"} <= set(
        faithfulness.columns
    )
    assert {"g0", "hirescam", "head_conv"} <= set(faithfulness["method"])
    assert set(faithfulness["fold"]) == {0, 1}

    identity = json.loads((out_dir / "identity.json").read_text(encoding="utf-8"))
    assert len(identity["rows"]) == 2
    assert all(row["ok"] for row in identity["rows"])

    sanity = json.loads((out_dir / "sanity.json").read_text(encoding="utf-8"))
    assert sanity["n_maps"] == 2 and sanity["n_pairs"] == 2
    assert sanity["random_pair_ssim"] is not None

    tertiles = json.loads((out_dir / "area_tertiles.json").read_text(encoding="utf-8"))
    assert len(tertiles["bounds"]) == 2
    assert tertiles["n_images"] == 2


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
    assert "gt|mean_mask" not in stored.files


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
    stored = np.load(out_dir / "maps" / "img-00.npz")
    np.testing.assert_allclose(stored["gt|mean_mask"], expected, atol=1e-6)
    assert not np.allclose(stored["gt|mean_mask"], own)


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

    wrong_threshold = _approved_values()
    wrong_threshold["selected"]["cam_threshold"] = 0.7
    _write_yaml(path, wrong_threshold)
    with pytest.raises(LockError, match="cam_threshold"):
        lock_xai(path, pilot, plan)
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
        ("percentiles", {"road_percentiles": [25.0]}, "road_percentiles"),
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
                "thresholds": [0.5],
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

    def _recording_net(checkpoint, device):
        seen.append(str(checkpoint))
        return real_net(checkpoint, device)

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
    assert seed_summary["cam_threshold"] == 0.5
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
    for cohort, images in (("ptx498", 2), ("chexlocalize", 3)):
        g0 = pd.read_csv(seed_dir / "{}_g0.csv".format(cohort))
        assert {"image_id", "threshold", "pixel_auprc", "hit"} <= set(g0.columns)
        assert len(g0) == images  # one configured threshold -> one row per image
        assert set(g0["threshold"]) == {0.5}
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
    cv_run, tmp_path
):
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
    )

    summary = run_final_xai(fd_root, [11], config_path, **kwargs)
    assert summary["h_identity"] == {"11": "ok"}

    seed_dir = out_dir / "seed_11"
    identity = json.loads((seed_dir / "identity.json").read_text(encoding="utf-8"))
    assert identity["h_identity"] == "ok"
    seed_summary = json.loads((seed_dir / "summary.json").read_text(encoding="utf-8"))
    assert seed_summary["faithfulness"] is True
    assert seed_summary["road_seed"] == 7

    hirescam = pd.read_csv(seed_dir / "ptx498_hirescam.csv")
    assert len(hirescam) == 2
    for column in ("road_morf", "road_lerf", "deletion_auc", "insertion_auc"):
        values = hirescam[column].to_numpy(dtype=float)
        assert np.isfinite(values).all(), column
    assert Path(str(seed_dir / "ptx498_hirescam.csv") + ".sha256").is_file()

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
