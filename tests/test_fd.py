"""V3 (part 2): FD training from a locked plan -- weights, LR curve, EMA decay."""

import json
from pathlib import Path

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


def _plan(tmp_path: Path, recipe: dict, seeds=(11, 22, 33), e_fd=2, spc=4.0):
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
        "winner_record": str(
            tmp_path / "cv" / "D01" / "D01_64_logs" / "cv_record.json"
        ),
        "cv_runs": {},
        "ranking": [recipe["candidate_id"]],
        "opened": [],
    }
    path = tmp_path / "selection" / "fd_plan.json"
    write_once_json(path, payload)
    lock_file(path)
    return path, payload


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

    # The FD run keeps the CV horizon, so the applied curve is its first e_fd values.
    base_lr = float(recipe["optim"]["lr"])
    horizon = int(recipe["schedule"]["horizon_epochs"])
    lr_lambda = cosine_epoch_lambda(horizon, 0, 0.0)
    expected = [base_lr * lr_lambda(epoch) for epoch in range(2)]
    assert record["lr_per_epoch"] == pytest.approx(expected)

    on_disk = json.loads((out_dir / FD_RECORD_NAME).read_text(encoding="utf-8"))
    assert on_disk == record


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
    with pytest.raises(RuntimeError, match="already exists"):
        train_fd(
            plan_path,
            11,
            out_root=tmp_path / "fd",
            datasets=(dataset, dataset),
            trainer_overrides=TRAINER,
        )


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
