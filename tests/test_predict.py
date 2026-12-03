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
from sharpness_matters.ptx.utils.classification_eval import (
    auroc_confidence_interval,
    bootstrap_metric_ci,
    cluster_bootstrap_metric_ci,
    threshold_metrics,
)

from ptx3.config import compose_recipe, load_candidate, load_common, recipe_sha256
from ptx3.data import Cohort
from ptx3.lock import LockError, lock_file, write_once_json
from ptx3.model.classifier import PTXClassifier
from ptx3.predict import (
    EXPOSURE_KEYS,
    FD_RECORD_NAME,
    _metrics_payload,
    _patient_ids,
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


def test_metrics_extended_threshold_cells_are_hand_computed():
    labels = np.asarray([1, 1, 0, 0, 0, 0])
    probs = np.asarray([0.9, 0.55, 0.4, 0.7, 0.52, 0.2])
    metrics = _metrics_payload("chexlocalize", "run", labels, probs, 0.6, 50, 7)

    # p >= 0.6: TP=1 (0.9), FP=1 (0.7), FN=1 (0.55), TN=3.
    assert metrics["ppv"] == pytest.approx(0.5)
    assert metrics["npv"] == pytest.approx(0.75)
    assert metrics["ppv_ci"] == pytest.approx([0.012579117093425, 0.987420882906575])
    assert metrics["npv_ci"] == pytest.approx([0.194120449683243, 0.993690536790290])
    assert metrics["acc"] == pytest.approx(4.0 / 6.0)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["mcc"] == pytest.approx(0.25)
    assert metrics["balanced_acc"] == pytest.approx(0.625)

    # The same probabilities at p >= 0.5: TP=2, FP=2, FN=0, TN=2.
    half = metrics["threshold_0_5"]
    assert half["ppv"] == pytest.approx(0.5)
    assert half["npv"] == pytest.approx(1.0)
    assert half["ppv_ci"] == pytest.approx([0.067585986488543, 0.932414013511457])
    assert half["npv_ci"] == pytest.approx([0.158113883008419, 1.0])
    assert half["acc"] == pytest.approx(4.0 / 6.0)
    assert half["f1"] == pytest.approx(4.0 / 6.0)
    assert half["mcc"] == pytest.approx(0.5)
    assert half["balanced_acc"] == pytest.approx(0.75)


def test_metrics_cells_agree_with_the_stage2_threshold_metrics():
    labels = np.asarray([1, 1, 0, 0, 0, 0])
    probs = np.asarray([0.9, 0.55, 0.4, 0.7, 0.52, 0.2])
    metrics = _metrics_payload("chexlocalize", "run", labels, probs, 0.6, 50, 7)
    cells = threshold_metrics(labels, probs, 0.6)

    # The existing counts/rates/intervals keep their own code path but must equal
    # the stage-2 cells of the same operating point, cell by cell.
    for key in (
        "tp",
        "fp",
        "fn",
        "tn",
        "sensitivity",
        "sensitivity_ci",
        "specificity",
        "specificity_ci",
        "ppv",
        "npv",
        "ppv_ci",
        "npv_ci",
        "acc",
        "f1",
        "mcc",
        "balanced_acc",
    ):
        assert metrics[key] == pytest.approx(cells[key]), key
    half_cells = threshold_metrics(labels, probs, 0.5)
    half = metrics["threshold_0_5"]
    for key in (
        "tp",
        "fp",
        "fn",
        "tn",
        "sensitivity",
        "sensitivity_ci",
        "specificity",
        "specificity_ci",
        "ppv",
        "npv",
        "ppv_ci",
        "npv_ci",
        "acc",
        "f1",
        "mcc",
        "balanced_acc",
    ):
        assert half[key] == pytest.approx(half_cells[key]), key


def test_metrics_extended_cells_are_none_when_a_denominator_is_empty():
    labels = np.asarray([1, 1])
    probs = np.asarray([0.2, 0.3])
    metrics = _metrics_payload("chexlocalize", "run", labels, probs, 0.5, 20, 3)

    # No predicted positive at p >= 0.5: TP=FP=0, FN=2, TN=0.
    assert metrics["ppv"] is None
    assert metrics["ppv_ci"] is None
    assert metrics["npv"] == pytest.approx(0.0)
    assert metrics["npv_ci"] == pytest.approx([0.0, 0.841886116991581])
    assert metrics["acc"] == pytest.approx(0.0)
    assert metrics["f1"] == pytest.approx(0.0)
    # mcc needs all four confusion sums non-zero; balanced accuracy needs specificity.
    assert metrics["mcc"] is None
    assert metrics["balanced_acc"] is None


def test_metrics_extended_cells_on_a_single_class_cohort():
    labels = np.zeros(2, dtype=int)
    probs = np.asarray([0.2, 0.8])
    metrics = _metrics_payload("chexlocalize", "run", labels, probs, 0.5, 20, 3)

    # p >= 0.5: TP=0, FP=1, FN=0, TN=1.
    half = metrics["threshold_0_5"]
    assert half["ppv"] == pytest.approx(0.0)
    assert half["npv"] == pytest.approx(1.0)
    assert half["f1"] == pytest.approx(0.0)
    assert half["mcc"] is None
    assert half["balanced_acc"] is None
    assert metrics["auc"] is None and metrics["auprc"] is None
    # A single-class cohort leaves no usable resample for the ranking/Brier intervals.
    assert metrics["auroc_ci"] == [None, None]
    assert metrics["auprc_ci"] is None
    assert metrics["brier_ci"] is None
    assert metrics["bootstrap"]["n_used"] == {"auroc": 0, "auprc": 0, "brier": 0}


def test_metrics_brier_and_bootstrap_block_are_hand_computed():
    labels = np.asarray([1, 1, 0, 0, 0, 0])
    probs = np.asarray([0.9, 0.55, 0.4, 0.7, 0.52, 0.2])
    metrics = _metrics_payload("chexlocalize", "run", labels, probs, 0.6, 200, 7)

    squared = np.asarray([0.1, 0.45, 0.4, 0.7, 0.52, 0.2]) ** 2
    assert metrics["brier"] == pytest.approx(float(squared.mean()))
    assert metrics["brier_reference"] == pytest.approx((2.0 / 6.0) * (4.0 / 6.0))
    assert metrics["acc_always_negative"] == pytest.approx(4.0 / 6.0)

    auprc_boot = bootstrap_metric_ci(labels, probs, "auprc", n_bootstrap=200, seed=7)
    brier_boot = bootstrap_metric_ci(labels, probs, "brier", n_bootstrap=200, seed=7)
    assert metrics["auprc_ci"] == auprc_boot["ci"]
    assert metrics["brier_ci"] == brier_boot["ci"]
    assert metrics["bootstrap"]["n"] == 200
    assert metrics["bootstrap"]["seed"] == 7
    assert metrics["bootstrap"]["unit"] == "image"
    assert metrics["bootstrap"]["n_clusters"] is None
    assert metrics["bootstrap"]["ci_level"] == 0.95
    assert metrics["bootstrap"]["auroc_unit"] == "image"
    assert metrics["bootstrap"]["n_used"]["auprc"] == auprc_boot["n_used"]
    assert metrics["bootstrap"]["n_used"]["brier"] == brier_boot["n_used"]
    # Two positives out of six: single-class resamples occur and are counted out.
    assert 0 < metrics["bootstrap"]["n_used"]["auprc"] < 200
    low, high = metrics["brier_ci"]
    assert 0.0 <= low <= high <= 1.0


def test_metrics_bootstrap_n_used_auroc_matches_its_actual_draws():
    labels = np.asarray([1, 1, 0, 0, 0, 0])
    probs = np.asarray([0.9, 0.55, 0.4, 0.7, 0.52, 0.2])
    metrics = _metrics_payload("chexlocalize", "run", labels, probs, 0.6, 50, 7)
    reported = metrics["bootstrap"]["n_used"]["auroc"]

    # Count the resamples stage 2's AUROC helper actually draws (spying on the
    # `np.random.choice` it calls after `np.random.seed(seed)`), so the `auroc` cell
    # is verified against real draws instead of being trusted because it is copied
    # from the AUPRC count.
    observed = []
    real_choice = np.random.choice
    state = np.random.get_state()

    def spy(a, size=None, replace=True, p=None):
        indices = real_choice(a, size=size, replace=replace, p=p)
        observed.append(np.asarray(indices))
        return indices

    try:
        np.random.seed(7)
        np.random.choice = spy
        lower, upper = auroc_confidence_interval(labels, probs, n_bootstrap=50)
    finally:
        np.random.choice = real_choice
        np.random.set_state(state)

    assert lower is not None and upper is not None
    assert len(observed) == 50
    usable = sum(
        1 for indices in observed if np.unique(labels[indices]).size >= 2
    )
    assert usable == reported
    # Two positives out of six: the count is a real subset, not the requested 50.
    assert 0 < reported < 50


def test_metrics_vindr_wide_subset_test_counts_hand_computed():
    labels = np.asarray([1, 0, 1, 0, 0, 0])
    probs = np.asarray([0.9, 0.8, 0.4, 0.7, 0.52, 0.2])
    splits = np.asarray(["test", "test", "test", "val", "test", "val"])
    metrics = _metrics_payload(
        "vindr_wide", "run", labels, probs, 0.6, 50, 7, splits=splits
    )

    # test rows: (1, 0.9), (0, 0.8), (1, 0.4), (0, 0.52) -> n=4, n_pos=2.
    subset = metrics["subset_test"]
    assert subset["n"] == 4
    assert subset["n_pos"] == 2
    assert subset["prevalence"] == pytest.approx(0.5)
    assert subset["threshold"] == 0.6
    # p >= 0.6: TP=1 (0.9), FP=1 (0.8), FN=1 (0.4), TN=1 (0.52).
    assert (subset["tp"], subset["fp"], subset["fn"], subset["tn"]) == (1, 1, 1, 1)
    assert subset["sensitivity"] == pytest.approx(0.5)
    assert subset["specificity"] == pytest.approx(0.5)
    cp_half = [0.012579117093425, 0.987420882906575]
    assert subset["sensitivity_ci"] == pytest.approx(cp_half)
    assert subset["specificity_ci"] == pytest.approx(cp_half)
    # p >= 0.5 on the test rows: TP=1, FP=2 (0.8, 0.52), FN=1, TN=0.
    half = subset["threshold_0_5"]
    assert (half["tp"], half["fp"], half["fn"], half["tn"]) == (1, 2, 1, 0)
    assert half["sensitivity"] == pytest.approx(0.5)
    assert half["specificity"] == pytest.approx(0.0)
    assert half["specificity_ci"] == pytest.approx([0.0, 0.841886116991581])

    # E1/E4 (and an E2-wide frame without the split column) carry no subset block.
    assert "subset_test" not in _metrics_payload(
        "chexlocalize", "run", labels, probs, 0.6, 20, 3, splits=splits
    )
    assert "subset_test" not in _metrics_payload(
        "vindr_wide", "run", labels, probs, 0.6, 20, 3
    )


def test_metrics_label_any_view_keeps_its_plain_threshold_blocks():
    labels = np.asarray([1, 1, 0, 0, 0, 0])
    probs = np.asarray([0.9, 0.55, 0.4, 0.7, 0.52, 0.2])
    metrics = _metrics_payload(
        "vindr_wide",
        "run",
        labels,
        probs,
        0.6,
        20,
        3,
        label_any=np.asarray([1, 0, 1, 0, 1, 0]),
    )

    view = metrics["label_any"]
    for point in (view["tau"], view["threshold_0_5"]):
        assert set(point) == {
            "threshold",
            "tp",
            "fp",
            "fn",
            "tn",
            "sensitivity",
            "sensitivity_ci",
            "specificity",
            "specificity_ci",
        }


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


def test_metrics_patient_unit_clusters_ap_brier_and_rates_not_auroc():
    labels = np.asarray([1, 0, 1, 0, 1, 1])
    probs = np.asarray([0.9, 0.2, 0.8, 0.7, 0.55, 0.4])
    patients = np.asarray(["p0", "p0", "p1", "p1", "p2", "p2"])
    metrics = _metrics_payload(
        "chexlocalize", "run", labels, probs, 0.6, 40, 9, patients=patients
    )

    assert metrics["uncertainty_unit"] == "patient"
    assert metrics["bootstrap"]["unit"] == "patient"
    assert metrics["bootstrap"]["n"] == 40
    assert metrics["bootstrap"]["seed"] == 9
    assert metrics["bootstrap"]["n_clusters"] == 3
    # The single-model AUROC interval stays image-level by design.
    assert metrics["bootstrap"]["auroc_unit"] == "image"
    assert len(metrics["auroc_ci"]) == 2

    auprc = cluster_bootstrap_metric_ci(
        labels, probs, patients, "auprc", n_bootstrap=40, seed=9
    )
    brier = cluster_bootstrap_metric_ci(
        labels, probs, patients, "brier", n_bootstrap=40, seed=9
    )
    assert metrics["auprc_ci"] == auprc["ci"]
    assert metrics["brier_ci"] == brier["ci"]
    assert metrics["bootstrap"]["n_used"]["auprc"] == auprc["n_used"]
    assert metrics["bootstrap"]["n_used"]["brier"] == brier["n_used"]

    # Rate intervals at both thresholds come from the same patient resamples, not
    # from image-independent Clopper-Pearson.
    from sharpness_matters.ptx.utils.classification_eval import (
        cluster_bootstrap_threshold_ci,
    )

    tau_rates = cluster_bootstrap_threshold_ci(
        labels, probs, patients, 0.6, n_bootstrap=40, seed=9
    )
    for name in ("sensitivity", "specificity", "ppv", "npv"):
        assert metrics[f"{name}_ci"] == tau_rates[f"{name}_ci"]
    half_rates = cluster_bootstrap_threshold_ci(
        labels, probs, patients, 0.5, n_bootstrap=40, seed=9
    )
    assert metrics["threshold_0_5"]["sensitivity_ci"] == half_rates["sensitivity_ci"]
    assert metrics["threshold_0_5"]["specificity_ci"] == half_rates["specificity_ci"]


def test_metrics_vindr_wide_subset_test_reuses_scores_and_ci_policy():
    labels = np.asarray([1, 0, 1, 0, 0, 0])
    probs = np.asarray([0.9, 0.8, 0.4, 0.7, 0.52, 0.2])
    splits = np.asarray(["test", "test", "test", "val", "test", "val"])
    metrics = _metrics_payload(
        "vindr_wide", "run", labels, probs, 0.6, 50, 7, splits=splits
    )
    subset = metrics["subset_test"]
    test_labels = labels[splits == "test"]
    test_probs = probs[splits == "test"]

    from sklearn.metrics import roc_auc_score
    from sharpness_matters.ptx.utils.classification_eval import (
        average_precision_score,
    )

    assert subset["auroc"] == pytest.approx(
        roc_auc_score(test_labels, test_probs), rel=1e-12
    )
    assert subset["auprc"] == pytest.approx(
        average_precision_score(test_labels, test_probs), rel=1e-12
    )
    expected_boot = bootstrap_metric_ci(
        test_labels, test_probs, "brier", n_bootstrap=50, seed=7
    )
    assert subset["brier_ci"] == expected_boot["ci"]
    expected_auprc = bootstrap_metric_ci(
        test_labels, test_probs, "auprc", n_bootstrap=50, seed=7
    )
    assert subset["auprc_ci"] == expected_auprc["ci"]
    # The same extended confusion schema as the wide row's 0.5 block.
    assert subset["threshold_0_5"]["threshold"] == 0.5
    for key in ("ppv", "npv", "acc", "f1", "mcc", "balanced_acc"):
        assert key in subset and key in subset["threshold_0_5"]


def test_predict_rejects_nonpositive_boot_n_before_writing(trained, tmp_path):
    checkpoint, recipe, dataset = trained
    with pytest.raises(ValueError, match="positive"):
        predict_cohort(
            checkpoint,
            "chexlocalize",
            "fd_D01_seed11",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            boot_n=0,
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()
    assert not (tmp_path / "logs").exists()


def test_predict_verifies_fd_tau_against_the_winner_record(trained, tmp_path):
    checkpoint, recipe, dataset, fd_record = _copied_checkpoint(trained, tmp_path)
    plan, xai = _lock_settings(tmp_path, [("chexlocalize", "fd_D01_seed11")])
    cv_record = tmp_path / "cv_record.json"
    cv_record.write_text(
        json.dumps(
            {
                "model_name": recipe["candidate_id"],
                "img_size": IMG_SIZE,
                "tau": 0.6,
            }
        ),
        encoding="utf-8",
    )
    fd_record["winner_record"] = str(cv_record)
    fd_record["winner_record_sha256"] = sha256_file(cv_record)
    _write_record(tmp_path, fd_record)

    with pytest.raises(RuntimeError, match="tau"):
        predict_cohort(
            checkpoint,
            "chexlocalize",
            "fd_D01_seed11",
            0.5,
            recipe,
            cohort=_cohort(dataset),
            record_path=cv_record,
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            plan_path=plan,
            xai_config=xai,
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


def test_predict_verifies_a_frozen_cohort_audit_before_building(trained, tmp_path, monkeypatch):
    checkpoint, recipe, _ = trained
    plan, xai = _lock_settings(tmp_path, [("chexlocalize", "fd_D01_seed11")])
    manifest = tmp_path / "chexlocalize_cls.csv"
    manifest.write_text("image_id,label\nx,1\n", encoding="utf-8")

    import ptx3.predict as predict_module

    monkeypatch.setattr(predict_module, "_cohort_manifest_path", lambda name: manifest)

    def refuse(*args, **kwargs):
        raise RuntimeError("audit not ready")

    from sharpness_matters.ptx.corrected import data_checks

    monkeypatch.setattr(
        data_checks, "verify_existing_cohort_audit", refuse, raising=False
    )
    with pytest.raises(RuntimeError, match="audit not ready"):
        predict_cohort(
            checkpoint,
            "chexlocalize",
            "fd_D01_seed11",
            0.5,
            recipe,
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            plan_path=plan,
            xai_config=xai,
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


def test_predict_does_not_audit_an_explicit_cohort_override(trained, tmp_path, monkeypatch):
    checkpoint, recipe, dataset = trained
    plan, xai = _lock_settings(tmp_path, [("chexlocalize", "fd_D01_seed11")])
    from sharpness_matters.ptx.corrected import data_checks

    def fail(*args, **kwargs):
        raise AssertionError("override must not require a frozen audit")

    monkeypatch.setattr(
        data_checks, "verify_existing_cohort_audit", fail, raising=False
    )
    csv_path = predict_cohort(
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
    assert csv_path.is_file()


def test_predict_verifies_locked_oof_artifacts_for_a_stage2_cohort(
    trained, tmp_path, monkeypatch
):
    checkpoint, recipe, dataset, fd_record = _copied_checkpoint(trained, tmp_path)
    plan, xai = _lock_settings(tmp_path, [("chexlocalize", "fd_D01_seed11")])
    manifest = tmp_path / "chexlocalize_cls.csv"
    manifest.write_text("image_id,label\nx,1\n", encoding="utf-8")
    cv_record = tmp_path / "cv_record.json"
    cv_record.write_text(
        json.dumps(
            {
                "model_name": recipe["candidate_id"],
                "img_size": IMG_SIZE,
                "tau": 0.5,
            }
        ),
        encoding="utf-8",
    )
    fd_record["winner_record"] = str(cv_record)
    fd_record["winner_record_sha256"] = sha256_file(cv_record)
    _write_record(tmp_path, fd_record)

    import ptx3.predict as predict_module
    from sharpness_matters.ptx.corrected import data_checks, threshold

    monkeypatch.setattr(predict_module, "_cohort_manifest_path", lambda name: manifest)
    monkeypatch.setattr(
        predict_module,
        "_resolve_cohort",
        lambda *args, **kwargs: _cohort(dataset),
    )
    monkeypatch.setattr(
        data_checks,
        "verify_existing_cohort_audit",
        lambda *args, **kwargs: {
            "record": {},
            "path": str(tmp_path / "audit.json"),
            "manifest_sha256": "x",
            "ready": True,
            "blocking": [],
            "unverified": [],
        },
        raising=False,
    )

    def refuse(*args, **kwargs):
        raise RuntimeError("OOF artifacts missing")

    monkeypatch.setattr(threshold, "verify_oof_artifacts", refuse)

    with pytest.raises(RuntimeError, match="OOF artifacts"):
        predict_cohort(
            checkpoint,
            "chexlocalize",
            "fd_D01_seed11",
            0.5,
            recipe,
            record_path=cv_record,
            out_dir=tmp_path / "predictions",
            logs_dir=tmp_path / "logs",
            plan_path=plan,
            xai_config=xai,
            device="cpu",
        )
    assert not (tmp_path / "predictions").exists()


def test_patient_ids_reject_missing_values_before_inference():
    base = dict(
        dataset=None,
        ids=[],
        labels=np.asarray([], dtype=int),
        sources=[],
        label_columns=[],
    )
    good = Cohort(
        extra_columns=[(None, "patient_id", ["p0", "p0"])],
        **base,
    )
    assert _patient_ids(good, "chexlocalize").tolist() == ["p0", "p0"]
    for values in (["p0", None], ["p0", float("nan")], ["p0", ""], ["p0", "nan"]):
        bad = Cohort(extra_columns=[(None, "patient_id", values)], **base)
        with pytest.raises(ValueError, match="patient_id"):
            _patient_ids(bad, "chexlocalize")
    assert _patient_ids(Cohort(extra_columns=[], **base), "holdout") is None
