"""V3 (part 4): single-model cohort prediction, stage-2 column order, E1 log."""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader, Dataset

import pytorch_lightning as pl

from sharpness_matters.ptx.corrected.frozen import sha256_file

from ptx3.config import compose_recipe, load_candidate, load_common, recipe_sha256
from ptx3.data import Cohort
from ptx3.lock import LockError, lock_file, write_once_json
from ptx3.model.classifier import PTXClassifier
from ptx3.predict import (
    EXPOSURE_KEYS,
    FD_RECORD_NAME,
    _metrics_payload,
    init_exposure_log,
    predict_cohort,
    prediction_record_name,
)
from ptx3.report.plans import h_plan_path

REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
IMG_SIZE = 64


def _lock_settings(tmp_path, entries):
    """Lock a minimal main plan, its `_h` sibling and `xai.yaml`.

    `entries` is a list of ``(cohort, run_id)`` the main plan must register as a
    classification comparison pointing at ``<tmp_path>/predictions/<run_id>/...``,
    which is the ``out_dir`` every test passes to `predict_cohort`.
    """
    settings = tmp_path / "settings"
    settings.mkdir(parents=True, exist_ok=True)
    families = []
    for cohort, run_id in entries:
        target = (
            tmp_path
            / "predictions"
            / run_id
            / "{}pred_{}_{}_ids.csv".format(cohort, run_id, IMG_SIZE)
        )
        families.append(
            {
                "name": "{}_{}_classification".format(cohort, run_id),
                "endpoint_class": "classification",
                "comparisons": [
                    {"inputs": {"a": str(tmp_path / "baseline.csv"), "b": str(target)}}
                ],
            }
        )
    plan = settings / "analysis_plan.json"
    plan.write_text(
        json.dumps({"plan_version": 1, "families": families}), encoding="utf-8"
    )
    lock_file(plan)
    plan_h = h_plan_path(plan)
    plan_h.write_text(json.dumps({"plan_version": 1, "families": []}), encoding="utf-8")
    lock_file(plan_h)
    xai = settings / "xai.yaml"
    xai.write_text("status: approved\n", encoding="utf-8")
    lock_file(xai)
    return plan, xai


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
    cv_record = checkpoint.parent / "cv_record.json"
    cv_record.write_text(
        json.dumps({"model_name": recipe["candidate_id"], "img_size": IMG_SIZE}),
        encoding="utf-8",
    )
    record = {
        "winner": recipe["candidate_id"],
        "seed": 11,
        "tau": 0.5,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "recipe_sha256": recipe_sha256(recipe),
        "winner_record_sha256": sha256_file(cv_record),
    }
    (checkpoint.parent / FD_RECORD_NAME).write_text(
        json.dumps(record), encoding="utf-8"
    )
    lock_file(checkpoint.parent / FD_RECORD_NAME)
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
    plan, xai = _lock_settings(tmp_path, [("chexlocalize", "fd_D01_seed11")])

    csv_path = predict_cohort(
        checkpoint,
        "chexlocalize",
        "fd_D01_seed11",
        0.5,
        recipe,
        cohort=cohort,
        out_dir=tmp_path / "predictions",
        logs_dir=tmp_path / "logs",
        plan_path=plan,
        xai_config=xai,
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
        "tp",
        "fp",
        "fn",
        "tn",
        "sensitivity_ci",
        "specificity_ci",
        "threshold_0_5",
        "n",
        "cohort",
    ):
        assert key in metrics, key
    assert metrics["tau"] == 0.5
    assert metrics["n"] == len(dataset)
    assert metrics["n_pos"] == 2 and metrics["n_neg"] == 2
    low, high = metrics["auroc_ci"]
    assert 0.0 <= low <= high <= 1.0
    low, high = metrics["sensitivity_ci"]
    assert 0.0 <= low <= metrics["sensitivity"] <= high <= 1.0
    low, high = metrics["specificity_ci"]
    assert 0.0 <= low <= metrics["specificity"] <= high <= 1.0
    assert metrics["threshold_0_5"]["threshold"] == 0.5
    assert "label_any" not in metrics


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
    plan, xai = _lock_settings(tmp_path, [("vindr_wide", "fd_D01_seed11")])

    csv_path = predict_cohort(
        checkpoint,
        "vindr_wide",
        "fd_D01_seed11",
        0.5,
        recipe,
        cohort=cohort,
        out_dir=tmp_path / "predictions",
        logs_dir=tmp_path / "logs",
        plan_path=plan,
        xai_config=xai,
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

    metrics = json.loads(
        _metrics_path(csv_path, "vindr_wide", "fd_D01_seed11").read_text()
    )
    view = metrics["label_any"]
    assert view["n_pos"] == 2
    assert set(view) == {
        "n_pos",
        "auroc",
        "auroc_ci",
        "auprc",
        "prevalence",
        "tau",
        "threshold_0_5",
    }
    assert view["tau"]["threshold"] == metrics["tau"]
    assert view["threshold_0_5"]["threshold"] == 0.5
    assert metrics["threshold_0_5"]["threshold"] == 0.5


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
    plan, xai = _lock_settings(tmp_path, [("holdout", "fd_D01_seed11")])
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
            plan_path=plan,
            xai_config=xai,
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()
    assert not (tmp_path / "logs").exists()


def test_holdout_writes_start_before_inference_and_completes_with_hashes(
    trained, tmp_path
):
    checkpoint, recipe, dataset = trained
    logs_dir = tmp_path / "logs"
    init_exposure_log(logs_dir / "e1_exposure.jsonl")
    plan, xai = _lock_settings(tmp_path, [("holdout", "fd_D01_seed11")])

    csv_path = predict_cohort(
        checkpoint,
        "holdout",
        "fd_D01_seed11",
        0.5,
        recipe,
        cohort=_cohort(dataset),
        out_dir=tmp_path / "predictions",
        logs_dir=logs_dir,
        seen_by="enes",
        plan_path=plan,
        xai_config=xai,
        device="cpu",
    )

    rows = [
        json.loads(line)
        for line in (logs_dir / "e1_exposure.jsonl").read_text().strip().splitlines()
    ]
    assert [row["event"] for row in rows] == ["start", "complete"]
    start, complete = rows
    for row in rows:
        assert set(row) == set(EXPOSURE_KEYS)
        assert row["run_id"] == "fd_D01_seed11"
        assert row["seen_by"] == "enes"
        assert row["dirty"] in (True, False)
        assert "T" in row["utc"]
        assert len(row["checkpoint_sha256"]) == 64
    assert start["output_csv_sha256"] is None
    assert start["metrics_sha256"] is None
    assert complete["output_csv_sha256"] == sha256_file(csv_path)
    metrics_path = _metrics_path(csv_path, "holdout", "fd_D01_seed11")
    assert complete["metrics_sha256"] == sha256_file(metrics_path)
    assert complete["checkpoint_sha256"] == start["checkpoint_sha256"]


class _FailingDataset(Dataset):
    """A dataset whose first read fails, after the exposure row was written."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        raise RuntimeError("inference failed")


def test_holdout_exposure_precedes_inference_and_retry_cannot_hide_it(
    trained, tmp_path
):
    checkpoint, recipe, dataset = trained
    logs_dir = tmp_path / "logs"
    init_exposure_log(logs_dir / "e1_exposure.jsonl")
    plan, xai = _lock_settings(tmp_path, [("holdout", "fd_D01_seed11")])
    base = _cohort(dataset)
    failing = Cohort(
        dataset=_FailingDataset(dataset),
        ids=base.ids,
        labels=base.labels,
        sources=base.sources,
        extra_columns=base.extra_columns,
        label_columns=base.label_columns,
    )
    kwargs = dict(
        out_dir=tmp_path / "predictions",
        logs_dir=logs_dir,
        seen_by="enes",
        plan_path=plan,
        xai_config=xai,
        device="cpu",
    )

    with pytest.raises(RuntimeError, match="inference failed"):
        predict_cohort(
            checkpoint, "holdout", "fd_D01_seed11", 0.5, recipe, cohort=failing, **kwargs
        )

    assert not (tmp_path / "predictions" / "fd_D01_seed11").exists()
    rows = [
        json.loads(line)
        for line in (logs_dir / "e1_exposure.jsonl").read_text().strip().splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["event"] == "start"
    assert rows[0]["output_csv_sha256"] is None

    # A successful retry appends its own start row: the failed look is not hidden.
    predict_cohort(
        checkpoint,
        "holdout",
        "fd_D01_seed11",
        0.5,
        recipe,
        cohort=_cohort(dataset),
        **kwargs,
    )
    events = [
        json.loads(line)["event"]
        for line in (logs_dir / "e1_exposure.jsonl").read_text().strip().splitlines()
    ]
    assert events == ["start", "start", "complete"]


def _second_seed_checkpoint(trained, tmp_path, seed):
    """A copy of the trained checkpoint with a locked FD record for another seed."""
    checkpoint, _, _ = trained
    directory = tmp_path / "seed_{}".format(seed)
    directory.mkdir()
    copied = directory / "final.ckpt"
    copied.write_bytes(checkpoint.read_bytes())
    record = json.loads((checkpoint.parent / FD_RECORD_NAME).read_text())
    record["seed"] = int(seed)
    record["checkpoint_path"] = str(copied)
    (directory / FD_RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")
    lock_file(directory / FD_RECORD_NAME)
    return copied


def test_new_run_id_appends_its_own_exposure_rows(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    other = _second_seed_checkpoint(trained, tmp_path, 12)
    logs_dir = tmp_path / "logs"
    init_exposure_log(logs_dir / "e1_exposure.jsonl")
    plan, xai = _lock_settings(
        tmp_path,
        [("holdout", "fd_D01_seed11"), ("holdout", "fd_D01_seed12")],
    )
    kwargs = dict(
        cohort=_cohort(dataset),
        out_dir=tmp_path / "predictions",
        logs_dir=logs_dir,
        seen_by="enes",
        plan_path=plan,
        xai_config=xai,
        device="cpu",
    )

    predict_cohort(checkpoint, "holdout", "fd_D01_seed11", 0.5, recipe, **kwargs)
    predict_cohort(other, "holdout", "fd_D01_seed12", 0.5, recipe, **kwargs)

    rows = [
        json.loads(line)
        for line in (logs_dir / "e1_exposure.jsonl").read_text().strip().splitlines()
    ]
    assert [(row["event"], row["run_id"]) for row in rows] == [
        ("start", "fd_D01_seed11"),
        ("complete", "fd_D01_seed11"),
        ("start", "fd_D01_seed12"),
        ("complete", "fd_D01_seed12"),
    ]


def test_prediction_csv_is_write_once_and_locked(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    cohort = _cohort(dataset)
    plan, xai = _lock_settings(tmp_path, [("vindr_wide", "fd_D01_seed11")])
    kwargs = dict(
        cohort=cohort,
        out_dir=tmp_path / "predictions",
        logs_dir=tmp_path / "logs",
        plan_path=plan,
        xai_config=xai,
        device="cpu",
    )
    csv_path = predict_cohort(
        checkpoint, "vindr_wide", "fd_D01_seed11", 0.5, recipe, **kwargs
    )
    digest = sha256_file(csv_path)
    hash_file = Path(str(csv_path) + ".sha256")
    assert hash_file.is_file()
    assert hash_file.read_text().split()[0] == digest
    written = csv_path.read_bytes()

    with pytest.raises(RuntimeError, match="already exists"):
        predict_cohort(
            checkpoint, "vindr_wide", "fd_D01_seed11", 0.5, recipe, **kwargs
        )
    assert csv_path.read_bytes() == written


def test_prediction_record_binds_hashes_and_is_write_once(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    plan, xai = _lock_settings(tmp_path, [("chexlocalize", "fd_D01_seed11")])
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
        plan_path=plan,
        xai_config=xai,
        device="cpu",
    )
    run_directory = csv_path.parent
    record_path = run_directory / prediction_record_name(
        "chexlocalize", "fd_D01_seed11", IMG_SIZE
    )
    assert record_path.name == "chexlocalize_prediction_record_fd_D01_seed11_64.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    metrics_path = _metrics_path(csv_path, "chexlocalize", "fd_D01_seed11")

    assert record["run_id"] == "fd_D01_seed11"
    assert record["cohort"] == "chexlocalize"
    assert record["checkpoint_sha256"] == sha256_file(checkpoint)
    assert record["fd_record_sha256"] == sha256_file(
        checkpoint.parent / FD_RECORD_NAME
    )
    assert record["recipe_sha256"] == recipe_sha256(recipe)
    assert record["winner"] == recipe["candidate_id"]
    assert record["seed"] == 11
    assert record["csv_sha256"] == sha256_file(csv_path)
    assert record["metrics_sha256"] == sha256_file(metrics_path)
    assert record["cohort_source"] == "cohort"
    assert record["cohort_manifest"] is None
    assert record["cohort_manifest_sha256"] is None
    assert record["pipeline_dirty"] in (True, False)
    assert record["stage2_dirty"] in (True, False)
    assert record["environment"]["device"] == "cpu"
    assert Path(str(record_path) + ".sha256").is_file()
    assert Path(str(metrics_path) + ".sha256").is_file()

    with pytest.raises(LockError, match="different content"):
        write_once_json(record_path, dict(record, n=record["n"] + 1))


def test_two_cohorts_share_a_run_id_and_write_one_record_each(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    logs_dir = tmp_path / "logs"
    init_exposure_log(logs_dir / "e1_exposure.jsonl")
    plan, xai = _lock_settings(
        tmp_path,
        [("holdout", "fd_D01_seed11"), ("ptx498", "fd_D01_seed11")],
    )
    kwargs = dict(
        out_dir=tmp_path / "predictions",
        logs_dir=logs_dir,
        plan_path=plan,
        xai_config=xai,
        device="cpu",
    )

    holdout_csv = predict_cohort(
        checkpoint,
        "holdout",
        "fd_D01_seed11",
        0.5,
        recipe,
        cohort=_cohort(dataset),
        seen_by="enes",
        **kwargs,
    )
    ptx_csv = predict_cohort(
        checkpoint,
        "ptx498",
        "fd_D01_seed11",
        0.5,
        recipe,
        cohort=_cohort(dataset),
        **kwargs,
    )

    run_directory = tmp_path / "predictions" / "fd_D01_seed11"
    assert holdout_csv.parent == ptx_csv.parent == run_directory
    assert holdout_csv != ptx_csv
    holdout_record_path = run_directory / prediction_record_name(
        "holdout", "fd_D01_seed11", IMG_SIZE
    )
    ptx_record_path = run_directory / prediction_record_name(
        "ptx498", "fd_D01_seed11", IMG_SIZE
    )
    assert holdout_record_path != ptx_record_path
    holdout_record = json.loads(holdout_record_path.read_text(encoding="utf-8"))
    ptx_record = json.loads(ptx_record_path.read_text(encoding="utf-8"))
    assert holdout_record["cohort"] == "holdout"
    assert ptx_record["cohort"] == "ptx498"
    assert holdout_record["csv_path"] == str(holdout_csv)
    assert ptx_record["csv_path"] == str(ptx_csv)
    assert holdout_record["csv_sha256"] == sha256_file(holdout_csv)
    assert ptx_record["csv_sha256"] == sha256_file(ptx_csv)

    rows = [
        json.loads(line)
        for line in (logs_dir / "e1_exposure.jsonl").read_text().strip().splitlines()
    ]
    assert [(row["event"], row["run_id"]) for row in rows] == [
        ("start", "fd_D01_seed11"),
        ("complete", "fd_D01_seed11"),
    ]


@pytest.mark.parametrize("leftover", ["record", "metrics", "metrics_lock"])
def test_existing_output_refuses_before_the_cohort_and_exposure_start(
    trained, tmp_path, leftover
):
    checkpoint, recipe, dataset = trained
    logs_dir = tmp_path / "logs"
    init_exposure_log(logs_dir / "e1_exposure.jsonl")
    plan, xai = _lock_settings(tmp_path, [("holdout", "fd_D01_seed11")])
    run_directory = tmp_path / "predictions" / "fd_D01_seed11"
    run_directory.mkdir(parents=True)
    csv_path = run_directory / "holdoutpred_fd_D01_seed11_64_ids.csv"
    metrics_path = run_directory / "holdout_metrics_fd_D01_seed11_64.json"
    record_path = run_directory / prediction_record_name(
        "holdout", "fd_D01_seed11", IMG_SIZE
    )
    if leftover == "record":
        record_path.write_text("{}", encoding="utf-8")
        expected = record_path.name
    elif leftover == "metrics":
        metrics_path.write_text("{}", encoding="utf-8")
        expected = metrics_path.name
    else:
        Path(str(metrics_path) + ".sha256").write_text(
            "0" * 64 + "\n", encoding="utf-8"
        )
        expected = metrics_path.name + ".sha256"

    with pytest.raises(RuntimeError, match="already exists") as excinfo:
        predict_cohort(
            checkpoint,
            "holdout",
            "fd_D01_seed11",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=logs_dir,
            seen_by="enes",
            plan_path=plan,
            xai_config=xai,
            device="cpu",
        )
    assert expected in str(excinfo.value)
    assert not csv_path.exists()
    assert (logs_dir / "e1_exposure.jsonl").read_text() == ""


def test_predict_refuses_an_unlocked_analysis_plan(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    plan, xai = _lock_settings(tmp_path, [("ptx498", "fd_D01_seed11")])
    Path(str(plan) + ".sha256").unlink()

    with pytest.raises(LockError, match="not locked") as excinfo:
        predict_cohort(
            checkpoint,
            "ptx498",
            "fd_D01_seed11",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            plan_path=plan,
            xai_config=xai,
            device="cpu",
        )
    assert "analysis_plan.json" in str(excinfo.value)
    assert not (tmp_path / "predictions").exists()


def test_predict_refuses_a_missing_analysis_plan_sibling(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    plan, xai = _lock_settings(tmp_path, [("ptx498", "fd_D01_seed11")])
    plan_h = h_plan_path(plan)
    Path(str(plan_h) + ".sha256").unlink()

    with pytest.raises(LockError, match="not locked") as excinfo:
        predict_cohort(
            checkpoint,
            "ptx498",
            "fd_D01_seed11",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            plan_path=plan,
            xai_config=xai,
            device="cpu",
        )
    assert "analysis_plan_h.json" in str(excinfo.value)
    assert not (tmp_path / "predictions").exists()


def test_predict_refuses_an_unlocked_xai_config(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    plan, xai = _lock_settings(tmp_path, [("ptx498", "fd_D01_seed11")])
    Path(str(xai) + ".sha256").unlink()

    with pytest.raises(LockError, match="not locked") as excinfo:
        predict_cohort(
            checkpoint,
            "ptx498",
            "fd_D01_seed11",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            plan_path=plan,
            xai_config=xai,
            device="cpu",
        )
    assert "xai.yaml" in str(excinfo.value)
    assert not (tmp_path / "predictions").exists()


def test_predict_refuses_a_plan_that_does_not_register_the_run(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    plan, xai = _lock_settings(tmp_path, [("chexlocalize", "fd_D01_seed99")])

    with pytest.raises(RuntimeError, match="no classification comparison registers"):
        predict_cohort(
            checkpoint,
            "chexlocalize",
            "fd_D01_seed11",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            plan_path=plan,
            xai_config=xai,
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


def test_run_id_must_match_the_fd_record_winner_and_seed(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    plan, xai = _lock_settings(tmp_path, [("chexlocalize", "fd_D01_seed12")])

    with pytest.raises(ValueError, match="does not match format_run_id"):
        predict_cohort(
            checkpoint,
            "chexlocalize",
            "fd_D01_seed12",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            plan_path=plan,
            xai_config=xai,
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


def test_ptx498_reports_sensitivity_tp_fn_and_exact_interval(trained, tmp_path):
    checkpoint, recipe, _ = trained
    positives = _Synthetic(labels=(1, 1, 1, 1))
    cohort = _cohort(positives, sources=["ptx498"] * len(positives))
    plan, xai = _lock_settings(tmp_path, [("ptx498", "fd_D01_seed11")])

    csv_path = predict_cohort(
        checkpoint,
        "ptx498",
        "fd_D01_seed11",
        0.5,
        recipe,
        cohort=cohort,
        out_dir=tmp_path / "predictions",
        logs_dir=tmp_path / "logs",
        plan_path=plan,
        xai_config=xai,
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
    assert "specificity" not in metrics and "specificity_ci" not in metrics
    low, high = metrics["sensitivity_ci"]
    assert 0.0 <= low <= metrics["sensitivity"] <= high <= 1.0
    half = metrics["threshold_0_5"]
    assert set(half) == {
        "threshold",
        "tp",
        "fn",
        "sensitivity",
        "sensitivity_ci",
    }
    assert half["threshold"] == 0.5
    assert half["tp"] + half["fn"] == len(frame)
    low, high = half["sensitivity_ci"]
    assert 0.0 <= low <= half["sensitivity"] <= high <= 1.0


def test_metrics_tau_and_fixed_half_are_separate_operating_points():
    labels = np.asarray([1, 1, 0, 0, 0, 0])
    probs = np.asarray([0.9, 0.55, 0.4, 0.7, 0.52, 0.2])
    metrics = _metrics_payload(
        "chexlocalize", "fd_D01_seed11", labels, probs, 0.6, 50, 7
    )

    # p >= 0.6: TP=1 (0.9), FP=1 (0.7), FN=1 (0.55), TN=3.
    assert (metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]) == (1, 1, 1, 3)
    assert metrics["sensitivity"] == pytest.approx(0.5)
    assert metrics["specificity"] == pytest.approx(0.75)
    assert metrics["auc"] == pytest.approx(0.875)
    low, high = metrics["sensitivity_ci"]
    assert 0.0 <= low <= metrics["sensitivity"] <= high <= 1.0
    low, high = metrics["specificity_ci"]
    assert 0.0 <= low <= metrics["specificity"] <= high <= 1.0

    # The same probabilities at p >= 0.5: TP=2, FP=2, FN=0, TN=2.
    half = metrics["threshold_0_5"]
    assert half["threshold"] == 0.5
    assert (half["tp"], half["fp"], half["fn"], half["tn"]) == (2, 2, 0, 2)
    assert half["sensitivity"] == pytest.approx(1.0)
    assert half["specificity"] == pytest.approx(0.5)
    assert (half["tp"], half["fp"]) != (metrics["tp"], metrics["fp"])
    assert "label_any" not in metrics


def test_metrics_ptx498_half_threshold_has_no_ranking_keys():
    labels = np.ones(3, dtype=int)
    probs = np.asarray([0.9, 0.55, 0.4])
    metrics = _metrics_payload("ptx498", "fd_D01_seed11", labels, probs, 0.6, 20, 3)

    # p >= 0.6: TP=1 (0.9), FN=2 (0.55, 0.4).
    assert (metrics["tp"], metrics["fn"]) == (1, 2)
    assert metrics["sensitivity"] == pytest.approx(1.0 / 3.0)
    low, high = metrics["sensitivity_ci"]
    assert 0.0 <= low <= metrics["sensitivity"] <= high <= 1.0

    # p >= 0.5: TP=2 (0.9, 0.55), FN=1 (0.4).
    half = metrics["threshold_0_5"]
    assert set(half) == {
        "threshold",
        "tp",
        "fn",
        "sensitivity",
        "sensitivity_ci",
    }
    assert half["threshold"] == 0.5
    assert (half["tp"], half["fn"]) == (2, 1)
    assert half["sensitivity"] == pytest.approx(2.0 / 3.0)
    low, high = half["sensitivity_ci"]
    assert 0.0 <= low <= half["sensitivity"] <= high <= 1.0

    for key in ("auc", "auprc", "specificity", "specificity_ci", "label_any"):
        assert key not in metrics


def test_metrics_label_any_view_uses_its_own_labels():
    labels = np.asarray([1, 1, 0, 0, 0, 0])
    label_any = np.asarray([1, 0, 1, 0, 1, 0])
    probs = np.asarray([0.9, 0.55, 0.4, 0.7, 0.52, 0.2])
    metrics = _metrics_payload(
        "vindr_wide",
        "fd_D01_seed11",
        labels,
        probs,
        0.6,
        50,
        7,
        label_any=label_any,
    )

    assert metrics["auc"] == pytest.approx(0.875)
    assert metrics["auprc"] == pytest.approx(5.0 / 6.0)
    view = metrics["label_any"]
    assert view["n_pos"] == 3
    assert view["prevalence"] == pytest.approx(0.5)
    assert view["auroc"] == pytest.approx(5.0 / 9.0)
    assert abs(view["auroc"] - metrics["auc"]) > 1e-6
    assert view["auprc"] == pytest.approx(0.7)
    # p >= 0.6: TP=1 (0.9), FP=1 (0.7), FN=2 (0.4, 0.52), TN=2.
    assert (view["tau"]["tp"], view["tau"]["fp"]) == (1, 1)
    assert (view["tau"]["fn"], view["tau"]["tn"]) == (2, 2)
    assert view["tau"]["sensitivity"] == pytest.approx(1.0 / 3.0)
    assert view["tau"]["specificity"] == pytest.approx(2.0 / 3.0)
    # p >= 0.5: TP=2 (0.9, 0.52), FP=2 (0.7, 0.55), FN=1 (0.4), TN=1 (0.2).
    assert (view["threshold_0_5"]["tp"], view["threshold_0_5"]["fp"]) == (2, 2)
    assert (view["threshold_0_5"]["fn"], view["threshold_0_5"]["tn"]) == (1, 1)
    assert view["threshold_0_5"]["sensitivity"] == pytest.approx(2.0 / 3.0)
    assert view["threshold_0_5"]["specificity"] == pytest.approx(1.0 / 3.0)
    for point in (view["tau"], view["threshold_0_5"]):
        low, high = point["sensitivity_ci"]
        assert 0.0 <= low <= point["sensitivity"] <= high <= 1.0
        low, high = point["specificity_ci"]
        assert 0.0 <= low <= point["specificity"] <= high <= 1.0


def test_metrics_empty_denominator_has_no_interval():
    probs = np.asarray([0.9, 0.7, 0.3, 0.1])
    positives = _metrics_payload(
        "chexlocalize", "run", np.ones(4, dtype=int), probs, 0.6, 50, 7
    )
    assert positives["specificity"] is None
    assert positives["specificity_ci"] is None
    assert positives["sensitivity_ci"] is not None
    assert positives["threshold_0_5"]["specificity_ci"] is None

    negatives = _metrics_payload(
        "chexlocalize", "run", np.zeros(4, dtype=int), probs, 0.6, 50, 7
    )
    assert negatives["sensitivity"] is None
    assert negatives["sensitivity_ci"] is None
    assert negatives["specificity_ci"] is not None
    assert negatives["threshold_0_5"]["sensitivity_ci"] is None


def test_metrics_threshold_rule_is_inclusive_at_both_points():
    labels = np.asarray([1, 0])
    probs = np.asarray([0.6, 0.5])
    metrics = _metrics_payload("chexlocalize", "run", labels, probs, 0.6, 20, 3)

    assert (metrics["tp"], metrics["fp"]) == (1, 0)
    assert (metrics["fn"], metrics["tn"]) == (0, 1)
    half = metrics["threshold_0_5"]
    assert (half["tp"], half["fp"]) == (1, 1)
    assert (half["fn"], half["tn"]) == (0, 0)


def _copied_checkpoint(trained, target_dir: Path):
    """A private copy of the trained checkpoint plus its FD record, retargeted."""
    checkpoint, recipe, dataset = trained
    copied = target_dir / "final.ckpt"
    copied.write_bytes(checkpoint.read_bytes())
    record = json.loads((checkpoint.parent / FD_RECORD_NAME).read_text())
    record["checkpoint_path"] = str(copied)
    return copied, recipe, dataset, record


def _write_record(directory: Path, record) -> None:
    path = directory / FD_RECORD_NAME
    path.write_text(json.dumps(record), encoding="utf-8")
    lock_file(path)


def test_predict_requires_the_fd_record_next_to_the_checkpoint(tmp_path):
    checkpoint = tmp_path / "final.ckpt"
    checkpoint.write_bytes(b"not a checkpoint")
    with pytest.raises(FileNotFoundError, match=FD_RECORD_NAME):
        predict_cohort(
            checkpoint,
            "ptx498",
            "fd_D01_seed11",
            0.5,
            _recipe(),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


def test_predict_rejects_a_retired_cohort_name_even_with_an_override(
    trained, tmp_path
):
    checkpoint, recipe, dataset = trained
    for name in ("vindr_test", "ood_reference_like", "ood_clean"):
        with pytest.raises(ValueError, match="Invalid validation mode"):
            predict_cohort(
                checkpoint,
                name,
                "fd_D01_seed11",
                0.5,
                recipe,
                cohort=_cohort(dataset),
                out_dir=tmp_path / "predictions",
                logs_dir=tmp_path / "logs",
                device="cpu",
            )
    assert not (tmp_path / "predictions").exists()


def test_predict_rejects_a_tampered_checkpoint_before_loading(trained, tmp_path):
    checkpoint, recipe, dataset, record = _copied_checkpoint(trained, tmp_path)
    # Deliberately un-loadable bytes: the hash check must reject them first.
    checkpoint.write_bytes(b"not a torch checkpoint")
    _write_record(tmp_path, record)

    with pytest.raises(RuntimeError, match="sha256 does not match"):
        predict_cohort(
            checkpoint,
            "ptx498",
            "fd_D01_seed11",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


def test_predict_rejects_a_recipe_the_fd_record_does_not_bind(trained, tmp_path):
    checkpoint, recipe, dataset, record = _copied_checkpoint(trained, tmp_path)
    _write_record(tmp_path, record)
    other_recipe = copy.deepcopy(recipe)
    other_recipe["img_size"] = IMG_SIZE * 2

    with pytest.raises(RuntimeError, match="hashes to"):
        predict_cohort(
            checkpoint,
            "ptx498",
            "fd_D01_seed11",
            0.5,
            other_recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


def test_predict_rejects_a_record_naming_another_checkpoint(trained, tmp_path):
    checkpoint, recipe, dataset, record = _copied_checkpoint(trained, tmp_path)
    other = tmp_path / "other.ckpt"
    other.write_bytes(b"x")
    record["checkpoint_path"] = str(other)
    _write_record(tmp_path, record)

    with pytest.raises(RuntimeError, match="names checkpoint"):
        predict_cohort(
            checkpoint,
            "ptx498",
            "fd_D01_seed11",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


def test_predict_rejects_a_tau_the_fd_record_does_not_bind(trained, tmp_path):
    checkpoint, recipe, dataset, record = _copied_checkpoint(trained, tmp_path)
    _write_record(tmp_path, record)

    with pytest.raises(ValueError, match="tau"):
        predict_cohort(
            checkpoint,
            "ptx498",
            "fd_D01_seed11",
            0.4,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


class _MaskedSynthetic(Dataset):
    """The synthetic cohort with a source-specific ``mask`` entry (never read)."""

    def __init__(self, base, kind):
        self.base = base
        self.kind = kind

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = self.base[index]
        if self.kind == "tensor":
            item["mask"] = torch.zeros(1, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
        else:
            item["mask"] = np.zeros((IMG_SIZE // 2, IMG_SIZE // 3), dtype=np.uint8)
        return item


def test_heterogeneous_masks_reach_the_batch_without_breaking_collation(
    trained, tmp_path
):
    from torch.utils.data import default_collate

    checkpoint, recipe, dataset = trained
    tensor_part = _MaskedSynthetic(dataset, "tensor")
    numpy_part = _MaskedSynthetic(dataset, "numpy")
    # Default collation fails on the mixed mask type/grid; stage 2's collate ignores it.
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        default_collate([tensor_part[0], numpy_part[0]])

    combined = ConcatDataset([tensor_part, numpy_part])
    ids = list(dataset.image_ids) * 2
    labels = np.asarray([dataset.labels[i] for i in ids], dtype=int)
    cohort = Cohort(
        dataset=combined,
        ids=ids,
        labels=labels,
        sources=["masked"] * len(ids),
        extra_columns=[],
        label_columns=["label"],
    )
    plan, xai = _lock_settings(tmp_path, [("ptx498", "fd_D01_seed11")])

    csv_path = predict_cohort(
        checkpoint,
        "ptx498",
        "fd_D01_seed11",
        0.5,
        recipe,
        cohort=cohort,
        out_dir=tmp_path / "predictions",
        logs_dir=tmp_path / "logs",
        plan_path=plan,
        xai_config=xai,
        device="cpu",
    )
    frame = pd.read_csv(csv_path)
    assert frame["image_id"].tolist() == ids
    assert frame["prob"].between(0.0, 1.0).all()


def test_predict_rejects_a_tampered_fd_record(trained, tmp_path):
    checkpoint, recipe, dataset, record = _copied_checkpoint(trained, tmp_path)
    _write_record(tmp_path, record)
    record_path = tmp_path / FD_RECORD_NAME
    tampered = dict(record, tau=0.9)
    record_path.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(LockError, match="hash mismatch"):
        predict_cohort(
            checkpoint,
            "ptx498",
            "fd_D01_seed11",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


def test_predict_rejects_an_unlocked_fd_record(trained, tmp_path):
    checkpoint, recipe, dataset, record = _copied_checkpoint(trained, tmp_path)
    (tmp_path / FD_RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(LockError, match="not locked"):
        predict_cohort(
            checkpoint,
            "ptx498",
            "fd_D01_seed11",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


def test_predict_rejects_a_record_injected_from_another_checkpoint(trained, tmp_path):
    original, recipe, dataset = trained
    copied = tmp_path / "final.ckpt"
    copied.write_bytes(original.read_bytes())
    # The genuine, still-locked record of the original checkpoint: its hashes match
    # this copy's bytes, so only the recorded checkpoint_path can (and must) reject it.
    record = json.loads((original.parent / FD_RECORD_NAME).read_text())
    _write_record(tmp_path, record)

    with pytest.raises(RuntimeError, match="names checkpoint"):
        predict_cohort(
            copied,
            "ptx498",
            "fd_D01_seed11",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


@pytest.mark.parametrize(
    "missing,message",
    [
        ("winner", "no winner"),
        ("tau", "no tau"),
        ("winner_record_sha256", "winner_record_sha256"),
    ],
)
def test_predict_requires_winner_and_tau_in_the_fd_record(
    trained, tmp_path, missing, message
):
    checkpoint, recipe, dataset, record = _copied_checkpoint(trained, tmp_path)
    record.pop(missing)
    _write_record(tmp_path, record)

    with pytest.raises(RuntimeError, match=message):
        predict_cohort(
            checkpoint,
            "ptx498",
            "fd_D01_seed11",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


def test_predict_rejects_a_holdout_cv_record_the_fd_record_does_not_bind(
    trained, tmp_path
):
    checkpoint, recipe, dataset, record = _copied_checkpoint(trained, tmp_path)
    cv_record = tmp_path / "cv_record.json"
    cv_record.write_text(
        json.dumps({"model_name": "D01", "img_size": IMG_SIZE}), encoding="utf-8"
    )
    record["winner_record_sha256"] = "a" * 64
    _write_record(tmp_path, record)

    with pytest.raises(RuntimeError, match="winner_record_sha256"):
        predict_cohort(
            checkpoint,
            "holdout",
            "fd_D01_seed11",
            0.5,
            recipe,
            record_path=cv_record,
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            seen_by="enes",
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()
