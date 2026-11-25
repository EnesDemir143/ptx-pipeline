"""V3 (part 1): candidate CV through stage-2's trainer, cost accounting, guards."""

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import Dataset

from sharpness_matters.config.load_config import cfg

from ptx3.lock import LockError, lock_file
from ptx3.predict import init_exposure_log
from ptx3.train.cv import run_candidate_cv

REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
IMG_SIZE = 64
TRAINER = {
    "accelerator": "cpu",
    "devices": 1,
    "logger": False,
    "enable_progress_bar": False,
}


class _Synthetic(Dataset):
    """Eight images, two positives; fold 0 and fold 1 each hold both classes."""

    def __init__(self, labels=(1, 0, 0, 0, 1, 0, 0, 0), img_size=IMG_SIZE):
        generator = torch.Generator().manual_seed(0)
        self.image_ids = ["img-{:02d}".format(index) for index in range(len(labels))]
        self.labels = {
            image_id: int(label) for image_id, label in zip(self.image_ids, labels)
        }
        self.x = torch.rand(len(labels), 1, img_size, img_size, generator=generator)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        return {
            "data": self.x[index],
            "label": torch.tensor(self.labels[image_id], dtype=torch.long),
            "pid": image_id,
            "image_id": image_id,
        }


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


def _copy_candidate(configs_dir: Path, candidate_id: str) -> Path:
    source = REPO_CONFIGS / "candidates" / "{}.yaml".format(candidate_id)
    target = configs_dir / "candidates" / "{}.yaml".format(candidate_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return target


def _fold_files(tmp_path: Path):
    dataset = _Synthetic()
    folds = [index // 4 for index in range(len(dataset))]
    frame = pd.DataFrame(
        {
            "image_id": list(dataset.image_ids),
            "label": [dataset.labels[i] for i in dataset.image_ids],
            "fold": folds,
        }
    )
    path = tmp_path / "fold_manifest.csv"
    frame.to_csv(path, index=False)
    return dataset, frame, path


def _prepare(tmp_path: Path):
    configs_dir = tmp_path / "configs"
    common_path = _write_common(configs_dir)
    lock_file(common_path)
    candidate_path = _copy_candidate(configs_dir, "D01")
    logs_dir = tmp_path / "logs"
    init_exposure_log(logs_dir / "e1_exposure.jsonl")
    return common_path, candidate_path, logs_dir


def test_cv_writes_record_meta_and_cost(tmp_path):
    common_path, candidate_path, logs_dir = _prepare(tmp_path)
    dataset, frame, manifest_path = _fold_files(tmp_path)
    before = cfg.ptx.model.checkpoint_dir

    result = run_candidate_cv(
        candidate_path,
        common_path,
        out_root=tmp_path / "cv",
        logs_dir=logs_dir,
        datasets=(dataset, dataset),
        trainer_overrides=TRAINER,
        fold_manifest=frame,
        fold_manifest_path=manifest_path,
    )

    assert cfg.ptx.model.checkpoint_dir == before, "the global seam must be restored"

    record = result["record"]
    meta = result["run_meta"]
    assert Path(result["record_path"]).is_file()
    assert Path(result["meta_path"]).is_file()
    assert record["model_name"] == "D01"
    assert record["k_folds"] == 2
    assert [entry["fold"] for entry in record["folds"]] == [0, 1]
    assert record["S_h"] == pytest.approx(
        sum(entry["val_auroc"] for entry in record["folds"]) / 2.0
    )

    assert meta["candidate_id"] == "D01"
    assert meta["recipe"]["candidate_id"] == "D01"
    assert len(meta["common_sha256"]) == 64
    assert len(meta["recipe_sha256"]) == 64
    assert len(meta["candidate_sha256"]) == 64
    assert isinstance(meta["pretrained_tag"], str) and meta["pretrained_tag"]

    cost = meta["cost"]
    assert len(cost["folds"]) == 2
    assert cost["folds"][0]["optimizer_steps"] >= 1
    assert cost["folds"][0]["n_trainable_params"] > 0
    assert cost["cost_total"] == sum(
        entry["optimizer_steps"] * entry["n_trainable_params"]
        for entry in cost["folds"]
    )
    assert cost["cost_total"] > 0
    assert cost["rule"] == "optimizer_steps_x_params"
    # `select.final` reads steps per epoch and the fold's best/stopped epoch here.
    for index, entry in enumerate(cost["folds"]):
        assert entry["fold"] == index
        assert entry["best_epoch"] >= 1
        assert entry["stopped_epoch"] >= entry["best_epoch"]
    assert (Path(result["run_dir"]) / "oof_predictions.csv").is_file()

    # fold-train of each fold is 1 positive + 3 negatives -> pos_weight 3.0
    assert meta["effective_pos_weight"] == pytest.approx([3.0, 3.0])
    assert [entry["pos_weight"] for entry in record["folds"]] == pytest.approx(
        [3.0, 3.0]
    )


def test_cv_records_the_exact_comparison_to_the_locked_common(tmp_path):
    common_path, candidate_path, logs_dir = _prepare(tmp_path)
    dataset, frame, manifest_path = _fold_files(tmp_path)
    locked_sha = Path(str(common_path) + ".sha256").read_text().split()[0]

    result = run_candidate_cv(
        candidate_path,
        common_path,
        out_root=tmp_path / "cv",
        logs_dir=logs_dir,
        datasets=(dataset, dataset),
        trainer_overrides=TRAINER,
        fold_manifest=frame,
        fold_manifest_path=manifest_path,
    )
    assert result["run_meta"]["common_sha256"] == locked_sha


def test_d08_effective_pos_weight_is_one(tmp_path):
    common_path, _, logs_dir = _prepare(tmp_path)
    candidate_path = _copy_candidate(tmp_path / "configs", "D08")
    dataset, frame, manifest_path = _fold_files(tmp_path)

    result = run_candidate_cv(
        candidate_path,
        common_path,
        out_root=tmp_path / "cv",
        logs_dir=logs_dir,
        datasets=(dataset, dataset),
        trainer_overrides=TRAINER,
        fold_manifest=frame,
        fold_manifest_path=manifest_path,
    )
    assert result["run_meta"]["effective_pos_weight"] == pytest.approx([1.0, 1.0])
    assert result["record"]["model_name"] == "D08"


def test_second_cv_run_of_the_same_candidate_is_refused(tmp_path):
    common_path, candidate_path, logs_dir = _prepare(tmp_path)
    dataset, frame, manifest_path = _fold_files(tmp_path)
    kwargs = dict(
        out_root=tmp_path / "cv",
        logs_dir=logs_dir,
        datasets=(dataset, dataset),
        trainer_overrides=TRAINER,
        fold_manifest=frame,
        fold_manifest_path=manifest_path,
    )
    run_candidate_cv(candidate_path, common_path, **kwargs)
    with pytest.raises(RuntimeError, match="already exists"):
        run_candidate_cv(candidate_path, common_path, **kwargs)


def test_unlocked_common_is_refused(tmp_path):
    configs_dir = tmp_path / "configs"
    common_path = _write_common(configs_dir)
    candidate_path = _copy_candidate(configs_dir, "D01")
    logs_dir = tmp_path / "logs"
    init_exposure_log(logs_dir / "e1_exposure.jsonl")
    dataset, frame, manifest_path = _fold_files(tmp_path)

    with pytest.raises(LockError):
        run_candidate_cv(
            candidate_path,
            common_path,
            out_root=tmp_path / "cv",
            logs_dir=logs_dir,
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
            fold_manifest=frame,
            fold_manifest_path=manifest_path,
        )
    assert not (tmp_path / "cv" / "D01").exists()


def test_missing_exposure_log_is_refused(tmp_path):
    common_path, candidate_path, _ = _prepare(tmp_path)
    dataset, frame, manifest_path = _fold_files(tmp_path)

    with pytest.raises(RuntimeError, match="exposure log"):
        run_candidate_cv(
            candidate_path,
            common_path,
            out_root=tmp_path / "cv",
            logs_dir=tmp_path / "empty-logs",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
            fold_manifest=frame,
            fold_manifest_path=manifest_path,
        )
