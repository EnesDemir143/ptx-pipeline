"""FD training: the selected candidate on the whole development split (§5.3).

The FD plan written by `ptx3.select.final` fixes everything except the seed: the
winning recipe, `E_FD = ceil(mean(best_epoch))`, the winner's OOF `tau` and the
approved seed list. `train_fd` therefore takes no tuning arguments. It trains one
model on every development image with no validation split, keeps the *last* weights
(no checkpoint selection without a validation signal) and records the applied
learning-rate curve, the EMA decay actually used and the final checkpoint hash.

The recipe's `ema.decay` is the CV guard; for the longer FD run
`recipe.ema.fd_decay_rule` decides whether it is carried over (`same`) or rescaled to
the same fraction of an epoch (`scale_by_steps`, protokol §13.4.4). Because the model
module builds its EMA copy from the recipe, the FD run passes a deep copy with the
rescaled decay and records the *original* `recipe_sha256` alongside
`ema_decay_used`.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

from sharpness_matters.ptx.corrected.frozen import sha256_file

from ptx3.config import recipe_sha256
from ptx3.lock import require_locked, write_once_json
from ptx3.model.classifier import PTXClassifier
from ptx3.model.ema import fd_decay
from ptx3.provenance import commit_fields, environment, pipeline_root, stage2_root

FD_RECORD_NAME = "fd_record.json"
FINAL_CHECKPOINT_NAME = "final.ckpt"


class _LrRecorder(Callback):
    """Record the learning rate actually applied at every epoch start."""

    def __init__(self, sink: List[float]):
        super().__init__()
        self.sink = sink

    def on_train_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        optimizer = trainer.optimizers[0]
        self.sink.append(float(optimizer.param_groups[0]["lr"]))


def _pos_weight(dataset: Any) -> Tuple[float, int, int]:
    """N_neg / N_pos over the whole development split (protokol §5.2)."""
    labels = [int(value) for value in dataset.labels.values()]
    n_pos = int(sum(1 for label in labels if label == 1))
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0:
        raise RuntimeError(
            "the development split has no positive image; pos_weight is undefined"
        )
    return float(n_neg) / float(n_pos), n_pos, n_neg


def train_fd(
    fd_plan_path: Any,
    seed: int,
    out_root: Optional[Any] = None,
    datasets: Optional[Tuple[Any, Any]] = None,
    trainer_overrides: Optional[Dict[str, Any]] = None,
    accelerator: str = "auto",
) -> Dict[str, Any]:
    """Train one FD seed of the locked winner and write `fd_record.json`.

    Args:
        fd_plan_path: locked `runs/selection/fd_plan.json`.
        seed: one of the plan's approved seeds.
        out_root: FD root; defaults to `runs/fd` (`<root>/<winner>/seed_<s>/`).
        datasets: `(train_ds, eval_ds)` override for synthetic tests; the FD run only
            reads the train instance, which must cover the whole development split.
        trainer_overrides: merged over the protocol Trainer arguments.
        accelerator: Lightning accelerator for the default Trainer arguments.

    Returns:
        The `fd_record.json` payload (also returned as written).
    """
    plan_path = Path(fd_plan_path)
    require_locked(plan_path)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    seed = int(seed)
    seeds = [int(value) for value in plan["seeds"]]
    if seed not in seeds:
        raise ValueError(
            f"FD seed {seed} is not in the locked plan's seeds {seeds}; approve and "
            "lock `fd_seeds.yaml`, then re-run `ptx3 select final`"
        )

    recipe = plan["recipe"]
    winner = str(plan["winner"])
    if recipe_sha256(recipe) != plan["recipe_sha256"]:
        raise RuntimeError(
            f"{plan_path}: the embedded recipe does not match the plan's "
            "recipe_sha256; the plan was edited after `select final`"
        )
    img_size = int(recipe["img_size"])
    e_fd = int(plan["e_fd"])
    if e_fd < 1:
        raise ValueError(f"fd plan e_fd must be >= 1, got {e_fd}")

    root = pipeline_root()
    fd_root = Path(out_root) if out_root is not None else root / "runs" / "fd"
    out_dir = fd_root / winner / "seed_{}".format(seed)
    if out_dir.exists():
        raise RuntimeError(
            f"{out_dir} already exists; an FD seed is trained once. Delete nothing -- "
            "train under a new seed list instead."
        )

    if datasets is None:
        from ptx3.data import dev_datasets

        train_ds, _ = dev_datasets(recipe)
    else:
        train_ds, _ = datasets

    pos_weight, n_pos, n_neg = _pos_weight(train_ds)
    n_train = len(train_ds)
    batch_size = int(recipe["train"]["batch_size"])
    accumulate = int(recipe["train"]["accumulate_grad_batches"])
    # Optimizer steps (not micro-batches), the unit `steps_per_epoch_cv` is counted in.
    steps_per_epoch_fd = float(
        math.ceil(math.ceil(n_train / float(batch_size)) / float(accumulate))
    )
    steps_per_epoch_cv = float(plan["steps_per_epoch_cv"])

    ema_decay_used: Optional[float] = None
    model_recipe = copy.deepcopy(recipe)
    if bool(recipe["ema_enabled"]):
        ema_cfg = recipe["ema"]
        ema_decay_used = fd_decay(
            float(ema_cfg["decay"]),
            str(ema_cfg["fd_decay_rule"]),
            steps_per_epoch_cv,
            steps_per_epoch_fd,
        )
        model_recipe["ema"]["decay"] = ema_decay_used

    pl.seed_everything(seed, workers=True)

    cost_folds: List[Dict[str, Any]] = []
    model = PTXClassifier(
        model_recipe,
        pos_weight=pos_weight,
        pretrained=True,
        schedule_horizon=int(recipe["schedule"]["horizon_epochs"]),
        cost_sink=cost_folds,
    )

    lr_per_epoch: List[float] = []
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(recipe["train"]["num_workers"]),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer_kwargs: Dict[str, Any] = {
        "max_epochs": e_fd,
        "limit_val_batches": 0,
        "num_sanity_val_steps": 0,
        "enable_checkpointing": False,
        "enable_progress_bar": False,
        "accelerator": accelerator,
        "devices": 1,
        "precision": recipe["train"]["precision"],
        "accumulate_grad_batches": int(recipe["train"]["accumulate_grad_batches"]),
        "deterministic": bool(recipe["train"]["deterministic"]),
        "default_root_dir": str(out_dir),
        "logger": CSVLogger(save_dir=str(out_dir), name="csv"),
        "callbacks": [_LrRecorder(lr_per_epoch)],
    }
    if trainer_overrides:
        trainer_kwargs.update(trainer_overrides)

    trainer = pl.Trainer(**trainer_kwargs)
    trainer.fit(model, loader)

    checkpoint_path = out_dir / FINAL_CHECKPOINT_NAME
    trainer.save_checkpoint(str(checkpoint_path))
    if len(cost_folds) != 1:
        raise RuntimeError(
            f"FD training reported {len(cost_folds)} cost records; expected exactly one"
        )
    cost = cost_folds[0]

    record: Dict[str, Any] = {
        "winner": winner,
        "winner_record": plan.get("winner_record"),
        "cv_root": plan.get("cv_root"),
        "recipe_sha256": plan["recipe_sha256"],
        "seed": seed,
        "e_fd": e_fd,
        "schedule_horizon": int(recipe["schedule"]["horizon_epochs"]),
        "lr_per_epoch": [float(value) for value in lr_per_epoch],
        "optimizer_steps": int(cost["optimizer_steps"]),
        "ema_updates": int(cost["ema_updates"]),
        "ema_decay_used": ema_decay_used,
        "n_train": int(n_train),
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
        "pos_weight": float(pos_weight),
        "effective_pos_weight": float(model.effective_pos_weight),
        "steps_per_epoch_cv": steps_per_epoch_cv,
        "steps_per_epoch_fd": steps_per_epoch_fd,
        "tau": float(plan["tau"]),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "env": environment(str(model.device)),
    }
    record.update(commit_fields(stage2_root(), "stage2"))
    record.update(commit_fields(pipeline_root(), "pipeline"))

    write_once_json(out_dir / FD_RECORD_NAME, record)
    return record
