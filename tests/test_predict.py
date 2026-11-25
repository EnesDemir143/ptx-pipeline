"""V3 (part 4): single-model cohort prediction, stage-2 column order, E1 log."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

import pytorch_lightning as pl

from sharpness_matters.ptx.corrected.frozen import sha256_file

from ptx3.config import compose_recipe, load_candidate, load_common
from ptx3.data import Cohort
from ptx3.model.classifier import PTXClassifier
from ptx3.predict import EXPOSURE_KEYS, init_exposure_log, predict_cohort

REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
IMG_SIZE = 64


class _Synthetic(Dataset):
    def __init__(self, labels=(1, 0, 1, 0), img_size=IMG_SIZE):
        generator = torch.Generator().manual_seed(3)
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


def _recipe() -> dict:
    common = load_common(REPO_CONFIGS / "common.yaml")
    candidate = load_candidate(REPO_CONFIGS / "candidates" / "D01.yaml")
    recipe = compose_recipe(common, candidate).to_dict()
    recipe["img_size"] = IMG_SIZE
    recipe["train"]["batch_size"] = 4
    recipe["train"]["num_workers"] = 0
    return recipe


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    recipe = _recipe()
    dataset = _Synthetic()
    model = PTXClassifier(recipe, pos_weight=1.0, pretrained=False)
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        logger=False,
        enable_progress_bar=False,
    )
    trainer.fit(model, DataLoader(dataset, batch_size=4))
    checkpoint = tmp_path_factory.mktemp("checkpoint") / "final.ckpt"
    trainer.save_checkpoint(str(checkpoint))
    return checkpoint, recipe, dataset


def _cohort(dataset, extra_columns=(), sources=None) -> Cohort:
    ids = list(dataset.image_ids)
    labels = np.asarray([dataset.labels[i] for i in ids], dtype=int)
    return Cohort(
        dataset=dataset,
        ids=ids,
        labels=labels,
        sources=list(sources) if sources else ["synthetic"] * len(ids),
        extra_columns=list(extra_columns),
        label_columns=["label"],
    )


def _metrics_path(csv_path: Path, cohort: str, run_id: str) -> Path:
    return csv_path.parent / "{}_metrics_{}_{}.json".format(cohort, run_id, IMG_SIZE)


def test_chexlocalize_columns_metrics_and_dataset_order(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    cohort = _cohort(
        dataset,
        extra_columns=[
            (None, "split", ["val", "val", "test", "test"]),
            (None, "patient_id", ["p0", "p0", "p1", "p1"]),
        ],
        sources=["chexlocalize_val"] * 2 + ["chexlocalize_test"] * 2,
    )

    csv_path = predict_cohort(
        checkpoint,
        "chexlocalize",
        "fd_D01_seed11",
        0.5,
        recipe,
        cohort=cohort,
        out_dir=tmp_path / "predictions",
        logs_dir=tmp_path / "logs",
        device="cpu",
    )

    frame = pd.read_csv(csv_path)
    assert list(frame.columns) == [
        "image_id",
        "source",
        "label",
        "prob",
        "split",
        "patient_id",
    ]
    assert frame["image_id"].tolist() == list(dataset.image_ids)
    assert frame["label"].tolist() == [dataset.labels[i] for i in dataset.image_ids]
    assert frame["source"].tolist() == cohort.sources
    assert frame["prob"].between(0.0, 1.0).all()
    assert [name for name in frame.columns if name.startswith("prob_fold")] == []

    metrics = json.loads(
        _metrics_path(csv_path, "chexlocalize", "fd_D01_seed11").read_text()
    )
    for key in (
        "acc",
        "auc",
        "auprc",
        "sensitivity",
        "specificity",
        "prevalence",
        "n_pos",
        "n_neg",
        "tau",
        "auroc_ci",
        "n",
        "cohort",
    ):
        assert key in metrics, key
    assert metrics["tau"] == 0.5
    assert metrics["n"] == len(dataset)
    assert metrics["n_pos"] == 2 and metrics["n_neg"] == 2
    low, high = metrics["auroc_ci"]
    assert 0.0 <= low <= high <= 1.0


def test_wide_columns_keep_stage2_insert_positions(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    cohort = _cohort(
        dataset,
        extra_columns=[
            (2, "split", ["test"] * len(dataset)),
            (4, "label_any", [1, 1, 0, 0]),
        ],
        sources=["vindr_wide_test"] * len(dataset),
    )

    csv_path = predict_cohort(
        checkpoint,
        "vindr_wide",
        "fd_D01_seed11",
        0.4,
        recipe,
        cohort=cohort,
        out_dir=tmp_path / "predictions",
        logs_dir=tmp_path / "logs",
        device="cpu",
    )
    frame = pd.read_csv(csv_path)
    assert list(frame.columns) == [
        "image_id",
        "source",
        "split",
        "label",
        "label_any",
        "prob",
    ]


def test_holdout_without_seen_by_is_refused(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    with pytest.raises(ValueError, match="seen_by"):
        predict_cohort(
            checkpoint,
            "holdout",
            "fd_D01_seed11",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


def test_holdout_from_stage2_without_cv_record_is_refused(trained, tmp_path):
    checkpoint, recipe, _ = trained
    with pytest.raises(ValueError, match="cv record"):
        predict_cohort(
            checkpoint,
            "holdout",
            "fd_D01_seed11",
            0.5,
            recipe,
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            seen_by="tester",
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()
    assert not (tmp_path / "logs").exists()


def test_holdout_appends_one_complete_exposure_row(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    logs_dir = tmp_path / "logs"
    init_exposure_log(logs_dir / "e1_exposure.jsonl")
    cohort = _cohort(dataset)

    csv_path = predict_cohort(
        checkpoint,
        "holdout",
        "fd_D01_seed11",
        0.5,
        recipe,
        cohort=cohort,
        out_dir=tmp_path / "predictions",
        logs_dir=logs_dir,
        seen_by="enes",
        device="cpu",
    )
    second = predict_cohort(
        checkpoint,
        "holdout",
        "fd_D01_seed12",
        0.5,
        recipe,
        cohort=cohort,
        out_dir=tmp_path / "predictions",
        logs_dir=logs_dir,
        seen_by="enes",
        device="cpu",
    )
    assert second != csv_path

    lines = (logs_dir / "e1_exposure.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert set(first) == set(EXPOSURE_KEYS)
    assert first["run_id"] == "fd_D01_seed11"
    assert first["seen_by"] == "enes"
    assert len(first["checkpoint_sha256"]) == 64
    assert len(first["output_csv_sha256"]) == 64
    assert first["dirty"] in (True, False)
    assert "T" in first["utc"]


def test_prediction_csv_is_write_once_and_locked(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    cohort = _cohort(dataset)
    kwargs = dict(
        cohort=cohort,
        out_dir=tmp_path / "predictions",
        logs_dir=tmp_path / "logs",
        device="cpu",
    )
    csv_path = predict_cohort(
        checkpoint, "vindr_test", "fd_D01_seed11", 0.5, recipe, **kwargs
    )
    digest = sha256_file(csv_path)
    hash_file = Path(str(csv_path) + ".sha256")
    assert hash_file.is_file()
    assert hash_file.read_text().split()[0] == digest
    written = csv_path.read_bytes()

    with pytest.raises(RuntimeError, match="already exists"):
        predict_cohort(
            checkpoint, "vindr_test", "fd_D01_seed11", 0.5, recipe, **kwargs
        )
    assert csv_path.read_bytes() == written


def test_ptx498_reports_sensitivity_tp_fn_and_exact_interval(trained, tmp_path):
    checkpoint, recipe, _ = trained
    positives = _Synthetic(labels=(1, 1, 1, 1))
    cohort = _cohort(positives, sources=["ptx498"] * len(positives))

    csv_path = predict_cohort(
        checkpoint,
        "ptx498",
        "fd_D01_seed11",
        0.5,
        recipe,
        cohort=cohort,
        out_dir=tmp_path / "predictions",
        logs_dir=tmp_path / "logs",
        device="cpu",
    )
    frame = pd.read_csv(csv_path)
    metrics = json.loads(_metrics_path(csv_path, "ptx498", "fd_D01_seed11").read_text())

    expected_tp = int((frame["prob"].to_numpy() >= 0.5).sum())
    assert metrics["tp"] == expected_tp
    assert metrics["fn"] == len(frame) - expected_tp
    assert metrics["n_pos"] == len(frame)
    assert metrics["sensitivity"] == pytest.approx(expected_tp / len(frame))
    assert "auc" not in metrics and "auprc" not in metrics
    low, high = metrics["sensitivity_ci"]
    assert 0.0 <= low <= metrics["sensitivity"] <= high <= 1.0
