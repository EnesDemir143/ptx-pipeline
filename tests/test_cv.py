"""V3 (part 1): candidate CV through stage-2's trainer, cost accounting, guards."""

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, Subset

from sharpness_matters.config.load_config import cfg
from sharpness_matters.ptx.corrected.frozen import sha256_file

from ptx3.config import compose_recipe, load_candidate, load_common
from ptx3.cost import forward_macs
from ptx3.lock import LockError, lock_file
from ptx3.model.classifier import PTXClassifier
from ptx3.predict import init_exposure_log
from ptx3.train.cv import init_weights_sha256, run_candidate_cv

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


def _write_common(configs_dir: Path, batch_size: int = 4) -> Path:
    payload = yaml.safe_load((REPO_CONFIGS / "common.yaml").read_text(encoding="utf-8"))
    payload["status"] = "approved"
    payload["img_size"] = IMG_SIZE
    payload["cv"].update({"k_folds": 2, "max_epochs": 1, "patience": 5})
    payload["train"].update({"batch_size": int(batch_size), "num_workers": 0})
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


def _fold_files(tmp_path: Path, dataset=None):
    dataset = dataset or _Synthetic()
    half = len(dataset) // 2
    folds = [index // half for index in range(len(dataset))]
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


def _prepare(tmp_path: Path, batch_size: int = 4):
    configs_dir = tmp_path / "configs"
    common_path = _write_common(configs_dir, batch_size=batch_size)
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
    assert len(meta["init_weights_sha256"]) == 64
    int(meta["init_weights_sha256"], 16)

    # The run metadata binds the exact record bytes and the frozen fold manifest.
    manifest_sha256 = sha256_file(manifest_path)
    assert record["fold_manifest_sha256"] == manifest_sha256
    assert record["fold_manifest_provenance_version"] == 1
    assert meta["fold_manifest_sha256"] == manifest_sha256
    assert Path(meta["fold_manifest_path"]) == manifest_path.resolve()
    assert meta["cv_record_sha256"] == sha256_file(result["record_path"])

    cost = meta["cost"]
    assert len(cost["folds"]) == 2
    assert cost["folds"][0]["optimizer_steps"] >= 1
    assert cost["folds"][0]["n_trainable_params"] > 0
    assert cost["rule"] == "train_flops"
    assert cost["batch_size"] == 4  # batch 4 x accumulate 1
    # F_fwd is the candidate's full-model count, recorded once (never per fold).
    model = PTXClassifier(meta["recipe"], pos_weight=1.0, pretrained=False)
    assert cost["forward_flops"] == 2 * forward_macs(model.net, (1, IMG_SIZE, IMG_SIZE))
    # Every fold trains its 4 images for one epoch: cost is actual images, not
    # steps x nominal batch (here the two coincide, which the next test breaks).
    assert [entry["train_images"] for entry in cost["folds"]] == [4, 4]
    assert cost["cost_total"] == (
        sum(entry["train_images"] for entry in cost["folds"])
        * 3
        * cost["forward_flops"]
    )
    assert cost["cost_total"] > 0
    # `select.final` reads steps per epoch and the fold's best/stopped epoch here.
    for index, entry in enumerate(cost["folds"]):
        assert entry["fold"] == index
        assert entry["best_epoch"] >= 1
        assert entry["stopped_epoch"] >= entry["best_epoch"]
    oof_path = Path(result["run_dir"]) / "oof_predictions.csv"
    assert oof_path.is_file()

    # M §15.6.2/§15.6.3: the restored best checkpoint is scored on the fold-train
    # split, and the per-image Train record covers exactly those rows.
    train_file = Path(result["run_dir"]) / meta["train_log"]["predictions"]["file"]
    assert train_file.name == "trainpred_D01_{}_ids.csv".format(IMG_SIZE)
    assert meta["train_log"]["predictions"]["sha256"] == sha256_file(train_file)
    assert meta["train_log"]["predictions"]["columns"] == [
        "image_id", "label", "prob", "fold", "checkpoint"
    ]
    train_frame = pd.read_csv(train_file, dtype={"image_id": str})
    assert list(train_frame.columns) == [
        "image_id", "label", "prob", "fold", "checkpoint"
    ]
    oof_frame = pd.read_csv(oof_path, dtype={"image_id": str})
    fold_of = dict(zip(oof_frame["image_id"], oof_frame["fold"]))
    assert len(train_frame) == sum(
        entry["n_train"] for entry in record["folds"]
    )
    for fold in record["folds"]:
        index = int(fold["fold"])
        expected_ids = {
            image_id for image_id, value in fold_of.items() if value != index
        }
        rows = train_frame[train_frame["fold"] == index]
        assert set(rows["image_id"]) == expected_ids
        assert set(rows["checkpoint"]) == {fold["checkpoint_path"]}
        best = meta["train_log"]["folds"][index]["best"]
        assert best["checkpoint_sha256"] == fold["sha256"]
        assert best["tau"] == pytest.approx(record["tau"])
        assert best["threshold_0_5"]["tau"] == pytest.approx(0.5)
        assert best["n"] == fold["n_train"]

    # The locked pooled-OOF τ diagnostics are bound by hash, not recomputed here.
    diagnostics = meta["oof_diagnostics"]
    assert diagnostics["tau"] == pytest.approx(record["tau"])
    assert diagnostics["predictions"]["sha256"] == sha256_file(oof_path)
    assert diagnostics["metrics"]["sha256"] == sha256_file(
        Path(result["run_dir"]) / "oof_metrics.json"
    )
    assert diagnostics["predictions"]["n_rows"] == len(oof_frame)

    # fold-train of each fold is 1 positive + 3 negatives -> pos_weight 3.0
    assert meta["effective_pos_weight"] == pytest.approx([3.0, 3.0])
    assert [entry["pos_weight"] for entry in record["folds"]] == pytest.approx(
        [3.0, 3.0]
    )

    # P §11.3 cost: every fold carries the wall-clock seconds and peak memory.
    for entry in cost["folds"]:
        assert entry["train_seconds"] >= 0.0
        assert entry["peak_memory_bytes"] is None  # CPU run

    # M §15.6.2: one 0.5-threshold block per epoch, per fold, in run_meta.
    train_log = meta["train_log"]
    assert train_log["config"] == {"threshold": 0.5, "every_n_epochs": 1}
    assert [fold["fold"] for fold in train_log["folds"]] == [0, 1]
    for fold in train_log["folds"]:
        assert len(fold["epochs"]) == 1
        entry = fold["epochs"][0]
        assert entry["epoch"] == 1
        assert entry["tau"] == 0.5
        assert entry["n"] == 4 and entry["n_pos"] == 1 and entry["n_neg"] == 3
        for key in (
            "auc",
            "auprc",
            "sensitivity",
            "sensitivity_ci",
            "specificity",
            "specificity_ci",
            "ppv",
            "npv",
            "acc",
            "f1",
            "mcc",
            "balanced_acc",
            "brier",
            "brier_reference",
            "acc_always_negative",
        ):
            assert key in entry


def test_cost_charges_actual_images_when_the_tail_batch_is_partial(tmp_path):
    # 10 images -> 5 fold-train images per fold; batch 3 gives batches 3 + 2, i.e.
    # two optimizer steps but only 5 images. The nominal product overcounts 5 -> 6.
    common_path, candidate_path, logs_dir = _prepare(tmp_path, batch_size=3)
    labels = (1, 0, 0, 0, 1, 0, 0, 0, 1, 0)
    dataset, frame, manifest_path = _fold_files(tmp_path, _Synthetic(labels=labels))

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

    cost = result["run_meta"]["cost"]
    assert cost["batch_size"] == 3
    for entry in cost["folds"]:
        assert entry["optimizer_steps"] == 2
        assert entry["train_images"] == 5
        assert entry["optimizer_steps"] * cost["batch_size"] == 6  # nominal overcount
    assert cost["cost_total"] == 10 * 3 * cost["forward_flops"]
    nominal_total = (
        sum(entry["optimizer_steps"] for entry in cost["folds"])
        * cost["batch_size"]
        * 3
        * cost["forward_flops"]
    )
    assert cost["cost_total"] < nominal_total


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


def test_cv_refuses_a_frame_that_is_not_the_hashed_manifest(tmp_path):
    common_path, candidate_path, logs_dir = _prepare(tmp_path)
    dataset, frame, manifest_path = _fold_files(tmp_path)
    other_frame = frame.copy()
    other_frame["fold"] = 1 - other_frame["fold"]
    other_path = tmp_path / "other_folds.csv"
    other_frame.to_csv(other_path, index=False)

    with pytest.raises(RuntimeError, match="fold manifest provenance mismatch"):
        run_candidate_cv(
            candidate_path,
            common_path,
            out_root=tmp_path / "cv",
            logs_dir=logs_dir,
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
            fold_manifest=frame,
            fold_manifest_path=other_path,
        )
    run_path = tmp_path / "cv" / "D01" / "D01_64_logs"
    assert not (run_path / "cv_record.json").exists()
    assert not (run_path / "run_meta.json").exists()


def test_init_weights_hash_covers_the_pretrained_body_only():
    from ptx3.model.classifier import PTXClassifier

    common = load_common(REPO_CONFIGS / "common.yaml")
    candidate = load_candidate(REPO_CONFIGS / "candidates" / "D01.yaml")
    recipe = compose_recipe(common, candidate).to_dict()
    recipe["img_size"] = IMG_SIZE
    model = PTXClassifier(recipe, pos_weight=1.0, pretrained=False)
    baseline = init_weights_sha256(model.net)
    assert len(baseline) == 64
    int(baseline, 16)

    # The head is seeded per run, so it must not participate in the shared start.
    with torch.no_grad():
        for parameter in model.net.head.parameters():
            parameter.add_(1.0)
    assert init_weights_sha256(model.net) == baseline

    # A body weight change must change the digest.
    with torch.no_grad():
        next(model.net.backbone.parameters()).view(-1)[0].add_(1.0)
    assert init_weights_sha256(model.net) != baseline



def test_cv_train_predictions_replay_from_the_recorded_checkpoint(tmp_path):
    common_path, candidate_path, logs_dir = _prepare(tmp_path)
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
    meta = result["run_meta"]
    record = result["record"]
    run_path = Path(result["run_dir"])
    frame = pd.read_csv(
        run_path / meta["train_log"]["predictions"]["file"],
        dtype={"image_id": str},
    )
    assert not frame["fold"].isna().any()

    fold = record["folds"][0]
    fold_index = int(fold["fold"])
    checkpoint = torch.load(fold["checkpoint_path"], map_location="cpu")
    replayed = PTXClassifier(
        meta["recipe"],
        pos_weight=float(fold["pos_weight"]),
        pretrained=False,
    )
    replayed.load_state_dict(checkpoint["state_dict"])
    replayed.eval()

    rows = frame[frame["fold"] == fold_index]
    indices = [
        index
        for index, image_id in enumerate(dataset.image_ids)
        if image_id in set(rows["image_id"])
    ]
    replayed_probs = {}
    with torch.no_grad():
        for batch in DataLoader(
            Subset(dataset, indices),
            batch_size=4,
            shuffle=False,
            num_workers=0,
        ):
            probs = torch.sigmoid(replayed(batch["data"]).reshape(-1)).tolist()
            for image_id, prob in zip(batch["pid"], probs):
                replayed_probs[str(image_id)] = float(prob)
    csv_probs = dict(zip(rows["image_id"], rows["prob"]))
    assert set(replayed_probs) == set(csv_probs)
    for image_id, prob in csv_probs.items():
        assert replayed_probs[image_id] == pytest.approx(prob, abs=1e-6)


def test_cv_train_diagnostic_failure_still_writes_run_meta(tmp_path, monkeypatch):
    import ptx3.train.cv as cv_module

    common_path, candidate_path, logs_dir = _prepare(tmp_path)
    dataset, frame, manifest_path = _fold_files(tmp_path)

    def boom(*args, **kwargs):
        raise RuntimeError("diagnostic boom")

    monkeypatch.setattr(cv_module, "classification_metric_blocks", boom)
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
    meta = result["run_meta"]
    run_path = Path(result["run_dir"])
    assert Path(result["meta_path"]).is_file()
    predictions = meta["train_log"]["predictions"]
    assert predictions["status"] == "failed"
    assert "diagnostic boom" in predictions["error"]
    assert predictions["file"] is None
    assert all("best" not in fold for fold in meta["train_log"]["folds"])
    assert not (
        run_path / "trainpred_D01_{}_ids.csv".format(IMG_SIZE)
    ).exists()
    assert meta["oof_diagnostics"]["tau"] == pytest.approx(result["record"]["tau"])
