"""V3 (part 2): FD training from a locked plan -- weights, LR curve, EMA decay."""

import json
import os
from pathlib import Path

import pandas as pd
import pytest
import yaml

from sharpness_matters.ptx.corrected.frozen import sha256_file

from ptx3.config import compose_recipe, load_candidate, load_common, recipe_sha256
from ptx3.lock import LockError, lock_file, write_once_json
from ptx3.train.fd import FD_RECORD_NAME, FINAL_CHECKPOINT_NAME, train_fd
from ptx3.train.schedule import cosine_epoch_lambda

REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TRAINER = {
    "accelerator": "cpu",
    "devices": 1,
    "logger": False,
    "enable_progress_bar": False,
}


class _Synthetic:
    """Minimal development-split stand-in: 8 images, 2 positives."""

    def __init__(self, labels=(1, 0, 0, 0, 1, 0, 0, 0), img_size=64):
        import torch

        generator = torch.Generator().manual_seed(1)
        self.image_ids = ["img-{:02d}".format(index) for index in range(len(labels))]
        self.labels = {
            image_id: int(label) for image_id, label in zip(self.image_ids, labels)
        }
        self.x = torch.rand(len(labels), 1, img_size, img_size, generator=generator)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        import torch

        image_id = self.image_ids[index]
        return {
            "data": self.x[index],
            "label": torch.tensor(self.labels[image_id], dtype=torch.long),
            "pid": image_id,
            "image_id": image_id,
        }


def _recipe(candidate_id: str) -> dict:
    common = load_common(REPO_CONFIGS / "common.yaml")
    candidate = load_candidate(
        REPO_CONFIGS / "candidates" / "{}.yaml".format(candidate_id)
    )
    recipe = compose_recipe(common, candidate).to_dict()
    recipe["img_size"] = 64
    recipe["train"]["batch_size"] = 4
    recipe["train"]["num_workers"] = 0
    recipe["cv"]["max_epochs"] = 2
    return recipe


def _write_winner_run_meta(
    recipe: dict,
    record_path: Path,
    init_sha_override=None,
    include_init: bool = True,
):
    """The winner's CV run_meta; returns the (init hash, tag) the model really has."""
    from ptx3.model.classifier import PTXClassifier
    from ptx3.train.cv import init_weights_sha256

    model = PTXClassifier(recipe, pos_weight=1.0, pretrained=True)
    actual_init = init_weights_sha256(model.net)
    actual_tag = model.net.pretrained_tag
    meta = {
        "candidate_id": recipe["candidate_id"],
        "recipe": recipe,
        "recipe_sha256": recipe_sha256(recipe),
        "pretrained_tag": actual_tag,
        "cv_record_sha256": sha256_file(record_path),
    }
    if include_init:
        meta["init_weights_sha256"] = (
            init_sha_override if init_sha_override is not None else actual_init
        )
    write_once_json(record_path.parent / "run_meta.json", meta)
    return actual_init, actual_tag


def _plan(
    tmp_path: Path,
    recipe: dict,
    seeds=(11, 22, 33),
    e_fd=2,
    spc=4.0,
    with_record_sha256=True,
    init_sha_override=None,
    include_init=True,
    plan_init_sha_override=None,
    include_plan_init=True,
    plan_tag_override=None,
    include_plan_tag=True,
):
    winner_record = (
        tmp_path
        / "cv"
        / recipe["candidate_id"]
        / "{}_64_logs".format(recipe["candidate_id"])
        / "cv_record.json"
    )
    winner_record.parent.mkdir(parents=True, exist_ok=True)
    winner_record.write_text(
        json.dumps({"model_name": recipe["candidate_id"], "img_size": 64}),
        encoding="utf-8",
    )
    actual_init, actual_tag = _write_winner_run_meta(
        recipe,
        winner_record,
        init_sha_override=init_sha_override,
        include_init=include_init,
    )
    # `select final` reads the start from the winner's metadata; a fixture can break
    # that link to exercise each rejection.
    payload = {
        "winner": recipe["candidate_id"],
        "recipe": recipe,
        "recipe_sha256": recipe_sha256(recipe),
        "S_h": 0.8,
        "best_epochs": [1, 1, 1, 1, 1],
        "e_fd": int(e_fd),
        "tau": 0.37250000000000005,
        "target_sensitivity": 0.95,
        "seeds": [int(seed) for seed in seeds],
        "steps_per_epoch_cv": float(spc),
        "cv_root": str(tmp_path / "cv"),
        "winner_record": str(winner_record),
        "cv_runs": {},
        "cv_runs_sha256": {},
        "ranking": [recipe["candidate_id"]],
        "opened": [],
    }
    if include_plan_init:
        payload["init_weights_sha256"] = (
            plan_init_sha_override
            if plan_init_sha_override is not None
            else actual_init
        )
    if include_plan_tag:
        payload["pretrained_tag"] = (
            plan_tag_override if plan_tag_override is not None else actual_tag
        )
    if with_record_sha256:
        payload["winner_record_sha256"] = sha256_file(winner_record)
    path = tmp_path / "selection" / "fd_plan.json"
    write_once_json(path, payload)
    lock_file(path)
    return path, payload


def _write_marker(
    out_dir: Path,
    pid: int = 424242,
    host: str = "test-host",
    utc: str = "2026-01-01T00:00:00+00:00",
    seed: int = 11,
) -> Path:
    marker = out_dir.with_name(out_dir.name + ".inprogress")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps({"pid": pid, "host": host, "utc": utc, "seed": seed}),
        encoding="utf-8",
    )
    return marker


def test_fd_trains_the_plan_and_records_lr_curve_and_checkpoint(tmp_path):
    recipe = _recipe("D01")
    plan_path, plan = _plan(tmp_path, recipe)
    dataset = _Synthetic()

    record = train_fd(
        plan_path,
        11,
        out_root=tmp_path / "fd",
        datasets=(dataset, dataset),
        trainer_overrides=TRAINER,
    )

    out_dir = tmp_path / "fd" / "D01" / "seed_11"
    assert (out_dir / FD_RECORD_NAME).is_file()
    checkpoint = out_dir / FINAL_CHECKPOINT_NAME
    assert checkpoint.is_file()

    assert record["winner"] == "D01"
    assert record["seed"] == 11
    assert record["e_fd"] == 2
    assert record["schedule_horizon"] == recipe["schedule"]["horizon_epochs"]
    assert record["recipe_sha256"] == plan["recipe_sha256"]
    cv_meta = json.loads(
        (Path(plan["winner_record"]).parent / "run_meta.json").read_text(
            encoding="utf-8"
        )
    )
    assert record["init_weights_sha256"] == cv_meta["init_weights_sha256"]
    assert record["pretrained_tag"] == cv_meta["pretrained_tag"]
    # The plan is the binding the FD record must reproduce.
    assert record["init_weights_sha256"] == plan["init_weights_sha256"]
    assert record["pretrained_tag"] == plan["pretrained_tag"]
    assert isinstance(record["pretrained_tag"], str) and record["pretrained_tag"]
    assert len(record["init_weights_sha256"]) == 64
    assert record["winner_record_sha256"] == plan["winner_record_sha256"]
    assert record["winner_record_sha256"] == sha256_file(Path(plan["winner_record"]))
    assert record["n_train"] == len(dataset)
    assert record["n_pos"] == 2
    assert record["n_neg"] == 6
    assert record["pos_weight"] == pytest.approx(3.0)
    assert record["effective_pos_weight"] == pytest.approx(3.0)
    assert record["tau"] == plan["tau"]
    assert record["checkpoint_path"] == str(checkpoint)
    assert record["checkpoint_sha256"] == sha256_file(checkpoint)
    assert record["ema_decay_used"] is None
    assert record["ema_updates"] == 0
    assert record["optimizer_steps"] >= 2
    assert record["steps_per_epoch_fd"] == pytest.approx(2.0)

    # P §11.3 cost and M §15.6.2 train log are recorded like the CV fold records.
    assert record["train_seconds"] >= 0.0
    assert record["peak_memory_bytes"] is None  # CPU run
    train_log = record["train_log"]
    assert train_log["config"] == {"threshold": 0.5, "every_n_epochs": 1}
    assert [entry["epoch"] for entry in train_log["epochs"]] == [1, 2]
    for entry in train_log["epochs"]:
        assert entry["tau"] == 0.5
        assert entry["n"] == len(dataset) and entry["n_pos"] == 2
    assert train_log["final"]["tau"] == plan["tau"]
    assert train_log["final"]["n"] == len(dataset)
    assert train_log["final"]["threshold_0_5"]["tau"] == 0.5

    # M §15.6.3: the saved final checkpoint also yields the per-image Train record.
    predictions = train_log["predictions"]
    assert predictions["file"] == "trainpred_fd_D01_seed_11_64_ids.csv"
    assert predictions["sha256"] == sha256_file(out_dir / predictions["file"])
    assert predictions["checkpoint"] == str(checkpoint)
    frame = pd.read_csv(out_dir / predictions["file"], dtype={"image_id": str})
    assert list(frame.columns) == [
        "image_id", "label", "prob", "fold", "checkpoint"
    ]
    assert set(frame["image_id"]) == set(dataset.image_ids)
    assert set(frame["label"]) == {0, 1}
    assert frame["prob"].between(0.0, 1.0).all()
    # A single FD model has no fold identity; the CSV keeps the cell empty.
    assert frame["fold"].isna().all()
    assert set(frame["checkpoint"]) == {str(checkpoint)}

    # The FD run keeps the CV horizon, so the applied curve is its first e_fd values.
    base_lr = float(recipe["optim"]["lr"])
    horizon = int(recipe["schedule"]["horizon_epochs"])
    lr_lambda = cosine_epoch_lambda(horizon, 0, 0.0)
    expected = [base_lr * lr_lambda(epoch) for epoch in range(2)]
    assert record["lr_per_epoch"] == pytest.approx(expected)

    on_disk = json.loads((out_dir / FD_RECORD_NAME).read_text(encoding="utf-8"))
    assert on_disk == record
    assert record["recovered_attempts"] == []
    # The in-progress claim is released only once the record is durable.
    assert not out_dir.with_name("seed_11.inprogress").exists()


def test_fd_scales_the_ema_decay_and_records_the_original_recipe_hash(tmp_path):
    recipe = _recipe("D05")
    assert recipe["ema_enabled"] is True
    recipe["ema"]["fd_decay_rule"] = "scale_by_steps"
    plan_path, plan = _plan(tmp_path, recipe, seeds=(11,), spc=4.0)
    dataset = _Synthetic()

    record = train_fd(
        plan_path,
        11,
        out_root=tmp_path / "fd",
        datasets=(dataset, dataset),
        trainer_overrides=TRAINER,
    )

    expected_decay = float(recipe["ema"]["decay"]) ** (4.0 / 2.0)
    assert record["ema_decay_used"] == pytest.approx(expected_decay)
    assert record["ema_decay_used"] != pytest.approx(float(recipe["ema"]["decay"]))
    assert record["recipe_sha256"] == plan["recipe_sha256"]
    assert record["ema_updates"] >= 1


def test_fd_refuses_unknown_seed_and_a_second_run(tmp_path):
    recipe = _recipe("D01")
    plan_path, _ = _plan(tmp_path, recipe)
    dataset = _Synthetic()

    with pytest.raises(ValueError, match="not in the locked plan"):
        train_fd(
            plan_path,
            99,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    assert not (tmp_path / "fd" / "D01").exists()

    train_fd(
        plan_path,
        11,
        out_root=tmp_path / "fd",
        datasets=(dataset, dataset),
        trainer_overrides=TRAINER,
    )
    out_dir = tmp_path / "fd" / "D01" / "seed_11"
    record_path = out_dir / FD_RECORD_NAME
    hash_path = Path(str(record_path) + ".sha256")
    record_bytes = record_path.read_bytes()
    hash_bytes = hash_path.read_bytes()

    with pytest.raises(RuntimeError, match="already trained"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    # The recovery flag does not retrain a recorded seed either.
    with pytest.raises(RuntimeError, match="never retrained in place"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
            recover_crashed=True,
        )
    assert record_path.read_bytes() == record_bytes
    assert hash_path.read_bytes() == hash_bytes
    assert not list(out_dir.parent.glob("seed_11.crashed-*"))


def test_fd_needs_a_locked_plan(tmp_path):
    recipe = _recipe("D01")
    plan_path, _ = _plan(tmp_path, recipe)
    Path(str(plan_path) + ".sha256").unlink()
    dataset = _Synthetic()

    with pytest.raises(LockError):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    assert not (tmp_path / "fd").exists()


def test_fd_refuses_a_cv_record_changed_since_the_plan(tmp_path):
    recipe = _recipe("D01")
    plan_path, plan = _plan(tmp_path, recipe)
    Path(plan["winner_record"]).write_text(
        json.dumps({"model_name": "D01", "S_h": 0.99}), encoding="utf-8"
    )
    dataset = _Synthetic()

    with pytest.raises(RuntimeError, match="modified after"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    assert not (tmp_path / "fd").exists()


def test_fd_requires_the_plan_to_bind_the_winner_record(tmp_path):
    recipe = _recipe("D01")
    plan_path, _ = _plan(tmp_path, recipe, with_record_sha256=False)
    dataset = _Synthetic()

    with pytest.raises(RuntimeError, match="winner_record_sha256"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    assert not (tmp_path / "fd").exists()


def test_fd_refuses_a_different_pretrained_start_before_training(tmp_path):
    recipe = _recipe("D01")
    plan_path, _ = _plan(
        tmp_path,
        recipe,
        init_sha_override="0" * 64,
        plan_init_sha_override="0" * 64,
    )
    dataset = _Synthetic()

    with pytest.raises(RuntimeError, match="pretrained initialisation"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    # The guard fires before the output directory exists and before any step.
    assert not (tmp_path / "fd").exists()


def test_fd_init_mismatch_leaves_a_half_written_seed_untouched(tmp_path):
    recipe = _recipe("D01")
    plan_path, _ = _plan(
        tmp_path,
        recipe,
        init_sha_override="0" * 64,
        plan_init_sha_override="0" * 64,
    )
    out_dir = tmp_path / "fd" / "D01" / "seed_11"
    out_dir.mkdir(parents=True)
    (out_dir / "partial.txt").write_text("crashed\n", encoding="utf-8")
    dataset = _Synthetic()

    with pytest.raises(RuntimeError, match="pretrained initialisation"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    # Validation precedes the crashed-directory move: the evidence stays in place.
    assert (out_dir / "partial.txt").read_text(encoding="utf-8") == "crashed\n"
    assert not list(out_dir.parent.glob("seed_11.crashed-*"))
    assert not (out_dir / FD_RECORD_NAME).exists()


def test_fd_requires_the_cv_run_meta_to_record_the_pretrained_start(tmp_path):
    recipe = _recipe("D01")
    plan_path, _ = _plan(tmp_path, recipe, include_init=False)
    dataset = _Synthetic()

    with pytest.raises(
        RuntimeError, match="run_meta.json: no valid init_weights_sha256"
    ):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    assert not (tmp_path / "fd").exists()


def test_fd_requires_the_plan_to_bind_the_pretrained_start(tmp_path):
    recipe = _recipe("D01")
    plan_path, _ = _plan(tmp_path, recipe, include_plan_init=False)
    dataset = _Synthetic()

    with pytest.raises(RuntimeError, match="no valid init_weights_sha256"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    assert not (tmp_path / "fd").exists()


def test_fd_requires_the_plan_to_bind_the_pretrained_tag(tmp_path):
    recipe = _recipe("D01")
    plan_path, _ = _plan(tmp_path, recipe, include_plan_tag=False)
    dataset = _Synthetic()

    with pytest.raises(RuntimeError, match="no pretrained_tag"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    assert not (tmp_path / "fd").exists()


def test_fd_refuses_a_plan_start_the_cv_run_does_not_confirm(tmp_path):
    recipe = _recipe("D01")
    # The plan binds one start; the winner's locked metadata records another.
    plan_path, _ = _plan(tmp_path, recipe, plan_init_sha_override="0" * 64)
    dataset = _Synthetic()

    with pytest.raises(RuntimeError, match="CV metadata disagree"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    assert not (tmp_path / "fd").exists()


def test_fd_refuses_a_plan_tag_the_cv_run_does_not_confirm(tmp_path):
    recipe = _recipe("D01")
    plan_path, _ = _plan(tmp_path, recipe, plan_tag_override="imagenet-other")
    dataset = _Synthetic()

    with pytest.raises(RuntimeError, match="pretrained_tag"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    assert not (tmp_path / "fd").exists()


def test_fd_moves_a_half_written_seed_and_retrains_the_same_seed(tmp_path):
    recipe = _recipe("D01")
    plan_path, _ = _plan(tmp_path, recipe)
    out_dir = tmp_path / "fd" / "D01" / "seed_11"
    (out_dir / "csv").mkdir(parents=True)
    (out_dir / "partial.txt").write_text("crashed\n", encoding="utf-8")
    dataset = _Synthetic()

    record = train_fd(
        plan_path,
        11,
        out_root=tmp_path / "fd",
        datasets=(dataset, dataset),
        trainer_overrides=TRAINER,
        recover_crashed=True,
    )

    assert record["seed"] == 11
    assert (out_dir / FD_RECORD_NAME).is_file()
    crashed = sorted(out_dir.parent.glob("seed_11.crashed-*"))
    assert len(crashed) == 1
    assert crashed[0].is_dir()
    assert (crashed[0] / "partial.txt").read_text(encoding="utf-8") == "crashed\n"
    assert not (crashed[0] / FD_RECORD_NAME).exists()
    # An unmarked half-written directory is still recorded as a recovered attempt.
    assert record["recovered_attempts"] == [
        {
            "moved_to": str(crashed[0]),
            "marker": None,
            "had_final_ckpt": False,
            "final_ckpt_sha256": None,
        }
    ]
    assert not out_dir.with_name("seed_11.inprogress").exists()


def test_fd_refuses_a_crashed_name_collision(tmp_path, monkeypatch):
    recipe = _recipe("D01")
    plan_path, _ = _plan(tmp_path, recipe)
    out_dir = tmp_path / "fd" / "D01" / "seed_11"
    out_dir.mkdir(parents=True)
    (out_dir / "partial.txt").write_text("still here\n", encoding="utf-8")
    crashed = out_dir.with_name("seed_11.crashed-20260101T000000Z")
    crashed.mkdir()

    class _FrozenDatetime:
        @staticmethod
        def now(tz=None):
            from datetime import datetime as real_datetime

            return real_datetime(2026, 1, 1, tzinfo=tz)

    monkeypatch.setattr("ptx3.train.fd.datetime", _FrozenDatetime)
    dataset = _Synthetic()

    with pytest.raises(RuntimeError, match="already exists"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
            recover_crashed=True,
        )
    # Nothing was moved or overwritten.
    assert (out_dir / "partial.txt").read_text(encoding="utf-8") == "still here\n"
    assert crashed.is_dir() and not any(crashed.iterdir())
    assert not (out_dir / FD_RECORD_NAME).exists()


def test_fd_refuses_a_marked_seed_and_does_not_touch_it(tmp_path):
    recipe = _recipe("D01")
    plan_path, _ = _plan(tmp_path, recipe)
    out_dir = tmp_path / "fd" / "D01" / "seed_11"
    out_dir.mkdir(parents=True)
    (out_dir / "partial.txt").write_text("live\n", encoding="utf-8")
    marker = _write_marker(out_dir)
    marker_bytes = marker.read_bytes()
    dataset = _Synthetic()

    with pytest.raises(RuntimeError, match="marked in progress") as excinfo:
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    message = str(excinfo.value)
    # The marker's own evidence and the recovery flag are in the refusal.
    assert "424242" in message
    assert "test-host" in message
    assert "2026-01-01T00:00:00+00:00" in message
    assert "--recover-crashed" in message
    assert (out_dir / "partial.txt").read_text(encoding="utf-8") == "live\n"
    assert marker.read_bytes() == marker_bytes
    assert not list(out_dir.parent.glob("seed_11.crashed-*"))
    assert not (out_dir / FD_RECORD_NAME).exists()


def test_fd_recover_crashed_moves_the_marker_and_records_the_attempt(tmp_path):
    recipe = _recipe("D01")
    plan_path, _ = _plan(tmp_path, recipe)
    out_dir = tmp_path / "fd" / "D01" / "seed_11"
    out_dir.mkdir(parents=True)
    (out_dir / "partial.txt").write_text("crashed\n", encoding="utf-8")
    old_checkpoint = out_dir / FINAL_CHECKPOINT_NAME
    old_checkpoint.write_bytes(b"old checkpoint bytes")
    old_sha = sha256_file(old_checkpoint)
    marker = _write_marker(out_dir)
    marker_payload = json.loads(marker.read_text(encoding="utf-8"))
    dataset = _Synthetic()

    record = train_fd(
        plan_path,
        11,
        out_root=tmp_path / "fd",
        datasets=(dataset, dataset),
        trainer_overrides=TRAINER,
        recover_crashed=True,
    )

    assert len(record["recovered_attempts"]) == 1
    attempt = record["recovered_attempts"][0]
    assert attempt["marker"] == marker_payload
    assert attempt["had_final_ckpt"] is True
    assert attempt["final_ckpt_sha256"] == old_sha
    moved = Path(attempt["moved_to"])
    assert moved.is_dir()
    assert (moved / "partial.txt").read_text(encoding="utf-8") == "crashed\n"
    assert (moved / FINAL_CHECKPOINT_NAME).read_bytes() == b"old checkpoint bytes"
    moved_markers = sorted(out_dir.parent.glob("seed_11.inprogress.crashed-*"))
    assert len(moved_markers) == 1
    assert json.loads(moved_markers[0].read_text(encoding="utf-8")) == marker_payload
    assert not marker.exists()
    assert not (out_dir / "partial.txt").exists()
    new_checkpoint = out_dir / FINAL_CHECKPOINT_NAME
    assert record["checkpoint_sha256"] == sha256_file(new_checkpoint)
    assert record["checkpoint_sha256"] != old_sha
    on_disk = json.loads((out_dir / FD_RECORD_NAME).read_text(encoding="utf-8"))
    assert on_disk["recovered_attempts"] == record["recovered_attempts"]


def test_fd_recover_crashed_moves_a_marker_without_a_directory(tmp_path):
    recipe = _recipe("D01")
    plan_path, _ = _plan(tmp_path, recipe)
    out_dir = tmp_path / "fd" / "D01" / "seed_11"
    marker = _write_marker(out_dir)
    marker_payload = json.loads(marker.read_text(encoding="utf-8"))
    assert not out_dir.exists()
    dataset = _Synthetic()

    record = train_fd(
        plan_path,
        11,
        out_root=tmp_path / "fd",
        datasets=(dataset, dataset),
        trainer_overrides=TRAINER,
        recover_crashed=True,
    )

    assert record["recovered_attempts"] == [
        {
            "moved_to": None,
            "marker": marker_payload,
            "had_final_ckpt": False,
            "final_ckpt_sha256": None,
        }
    ]
    assert not marker.exists()
    assert len(list(out_dir.parent.glob("seed_11.inprogress.crashed-*"))) == 1
    assert (out_dir / FD_RECORD_NAME).is_file()
    assert not out_dir.with_name("seed_11.inprogress").exists()


def test_fd_refuses_a_half_written_seed_without_the_flag(tmp_path):
    recipe = _recipe("D01")
    plan_path, _ = _plan(tmp_path, recipe)
    out_dir = tmp_path / "fd" / "D01" / "seed_11"
    out_dir.mkdir(parents=True)
    (out_dir / "partial.txt").write_text("crashed\n", encoding="utf-8")
    dataset = _Synthetic()

    with pytest.raises(RuntimeError, match="--recover-crashed"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    assert (out_dir / "partial.txt").read_text(encoding="utf-8") == "crashed\n"
    assert not list(out_dir.parent.glob("seed_11.crashed-*"))
    assert not out_dir.with_name("seed_11.inprogress").exists()
    assert not (out_dir / FD_RECORD_NAME).exists()


def test_fd_second_start_leaves_a_crashed_run_untouched(tmp_path, monkeypatch):
    recipe = _recipe("D01")
    plan_path, _ = _plan(tmp_path, recipe)
    out_dir = tmp_path / "fd" / "D01" / "seed_11"
    dataset = _Synthetic()

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated crash")

    monkeypatch.setattr("ptx3.train.fd.pl.Trainer.fit", _boom)
    with pytest.raises(RuntimeError, match="simulated crash"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )

    # A Python failure leaves the claim and the half-written directory in place.
    marker = out_dir.with_name("seed_11.inprogress")
    assert marker.is_file()
    marker_payload = json.loads(marker.read_text(encoding="utf-8"))
    assert marker_payload["pid"] == os.getpid()
    assert marker_payload["seed"] == 11
    assert marker_payload["host"]
    assert marker_payload["utc"]
    before = sorted(str(path.relative_to(out_dir)) for path in out_dir.rglob("*"))

    with pytest.raises(RuntimeError, match="marked in progress"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )
    after = sorted(str(path.relative_to(out_dir)) for path in out_dir.rglob("*"))
    assert after == before
    assert json.loads(marker.read_text(encoding="utf-8")) == marker_payload
    assert not list(out_dir.parent.glob("seed_11.crashed-*"))
    assert not (out_dir / FD_RECORD_NAME).exists()
