"""FD training: the selected candidate on the whole development split (§5.3).

The FD plan written by `ptx3.select.final` fixes everything except the seed: the
winning recipe, `E_FD = ceil(mean(best_epoch))`, the winner's OOF `tau` and the
approved seed list. The plan also binds the winner's CV record bytes
(`winner_record_sha256`); `train_fd` re-hashes `winner_record` before it creates the
output directory and refuses a plan whose record changed after `select final`.
`train_fd` therefore takes no tuning arguments. It trains one
model on every development image with no validation split, keeps the *last* weights
(no checkpoint selection without a validation signal) and records the applied
learning-rate curve, the EMA decay actually used and the final checkpoint hash.

The recipe's `ema.decay` is the CV guard; for the longer FD run
`recipe.ema.fd_decay_rule` decides whether it is carried over (`same`) or rescaled to
the same fraction of an epoch (`scale_by_steps`, protokol §13.4.4). Because the model
module builds its EMA copy from the recipe, the FD run passes a deep copy with the
rescaled decay and records the *original* `recipe_sha256` alongside
`ema_decay_used`.

Before training starts, the FD model's pretrained backbone is hashed with the same
function CV used (`ptx3.train.cv.init_weights_sha256`) and compared against the
plan's `init_weights_sha256`/`pretrained_tag`; the plan, in turn, must agree with the
winner's locked `run_meta.json`, from which `select final` read those values. Protokol
§5.3 requires CV and FD to start from the same defined pretrained initialisation, so
a plan older than the CV run, a plan missing the start, or a metadata file edited
after the plan was locked all abort before the first optimiser step and before the
output directory is created.

An FD run owns its seed directory through `<out_dir>.inprogress`, a marker created
with `O_CREAT|O_EXCL` before the directory is moved or created. Its content (pid,
host, UTC start, seed) is shown when a start is refused, so a live run and a dead one
are told apart by evidence rather than by guessing. The marker is removed only after
`fd_record.json` is written; an exception leaves it in place on purpose, and the next
start refuses until the operator passes `--recover-crashed`. Only then is the marked
(or unmarked but half-written) seed directory moved aside to
`<out_dir>.crashed-<UTC timestamp>` -- together with the marker, renamed to
`<out_dir>.inprogress.crashed-<UTC timestamp>` -- and the same seed retrained. A
directory that already holds `fd_record.json` is never retrained, with or without
the flag.
"""

from __future__ import annotations

import copy
import json
import math
import os
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

from sharpness_matters.ptx.corrected.frozen import sha256_file

from ptx3.config import recipe_sha256
from ptx3.lock import require_locked, write_once_json
from ptx3.model.classifier import TRAIN_PREDICTION_COLUMNS, PTXClassifier
from ptx3.model.ema import fd_decay
from ptx3.provenance import commit_fields, environment, pipeline_root, stage2_root
from ptx3.train.cv import init_weights_sha256, write_train_predictions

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


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _read_marker(marker_path: Path) -> Optional[Dict[str, Any]]:
    """The marker payload, or None when it is unreadable or not a JSON object."""
    try:
        payload = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _marker_progress(marker: Optional[Dict[str, Any]]) -> str:
    """One line of pid/host/UTC evidence for refusal messages."""
    if marker is None:
        return "unreadable marker content"
    pid = marker.get("pid")
    host = marker.get("host")
    started = marker.get("utc")
    text = "pid {!r}, host {!r}, started {!r}".format(pid, host, started)
    if host == socket.gethostname():
        try:
            os.kill(int(pid), 0)
        except (OSError, TypeError, ValueError):
            text += "; that pid is not running on this host"
        else:
            text += "; that pid is still running on this host"
    return text


def _marker_in_progress_error(
    out_dir: Path, marker_path: Path, seed: int
) -> RuntimeError:
    marker = _read_marker(marker_path)
    return RuntimeError(
        f"{out_dir}: FD seed {seed} is marked in progress ({marker_path}: "
        f"{_marker_progress(marker)}). A marked run is never started twice. If that "
        "run is dead, re-run with --recover-crashed to move it aside and retrain the "
        "same seed; if it is alive, wait for it to finish (or stop it) first"
    )


def _prepare_recovery(
    out_dir: Path, marker_path: Path
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Validate recovery names and capture the crashed attempt's evidence."""
    stamp = _utc_stamp()
    crashed_dir = out_dir.with_name(f"{out_dir.name}.crashed-{stamp}")
    marker_target = marker_path.with_name(f"{marker_path.name}.crashed-{stamp}")
    if out_dir.exists() and crashed_dir.exists():
        raise RuntimeError(
            f"{crashed_dir} already exists; refusing to move the half-written "
            f"{out_dir} onto it. Inspect both runs before freeing the name"
        )
    if marker_path.exists() and marker_target.exists():
        raise RuntimeError(
            f"{marker_target} already exists; refusing to move the in-progress "
            f"marker {marker_path} onto it. Inspect both runs before freeing the name"
        )
    checkpoint = out_dir / FINAL_CHECKPOINT_NAME
    had_final_ckpt = checkpoint.is_file()
    attempt: Dict[str, Any] = {
        "moved_to": None,
        "marker": _read_marker(marker_path) if marker_path.exists() else None,
        "had_final_ckpt": had_final_ckpt,
        "final_ckpt_sha256": sha256_file(checkpoint) if had_final_ckpt else None,
    }
    return crashed_dir, marker_target, attempt


def _create_marker(marker_path: Path, seed: int, out_dir: Path) -> None:
    """Claim the seed with `O_CREAT|O_EXCL`; refuse if another run got there first."""
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(
            marker_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644
        )
    except FileExistsError as error:
        raise _marker_in_progress_error(out_dir, marker_path, seed) from error
    payload = {
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
    }
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def train_fd(
    fd_plan_path: Any,
    seed: int,
    out_root: Optional[Any] = None,
    datasets: Optional[Tuple[Any, Any]] = None,
    trainer_overrides: Optional[Dict[str, Any]] = None,
    accelerator: str = "auto",
    recover_crashed: bool = False,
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
        recover_crashed: move a marked or half-written seed directory aside to
            `<out_dir>.crashed-<UTC>` (recording the attempt in
            `recovered_attempts`) before training; without it such a directory is
            refused. A directory holding `fd_record.json` is refused either way.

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
    # The plan is authoritative for the pretrained start: `select final` read these
    # values from the winner's locked run_meta.json, so a plan written before that
    # check (or edited afterwards) cannot silently train from another initialisation.
    plan_init_sha256 = plan.get("init_weights_sha256")
    if (
        not isinstance(plan_init_sha256, str)
        or len(plan_init_sha256.strip()) != 64
    ):
        raise RuntimeError(
            f"{plan_path}: no valid init_weights_sha256; the plan does not bind the "
            "pretrained initialisation FD must reproduce (re-run `ptx3 select final`)"
        )
    plan_init_sha256 = plan_init_sha256.strip().lower()
    if any(char not in "0123456789abcdef" for char in plan_init_sha256):
        raise RuntimeError(
            f"{plan_path}: init_weights_sha256 {plan_init_sha256!r} is not a SHA-256 "
            "hex digest; the plan cannot bind a pretrained start"
        )
    plan_pretrained_tag = plan.get("pretrained_tag")
    if not isinstance(plan_pretrained_tag, str) or not plan_pretrained_tag.strip():
        raise RuntimeError(
            f"{plan_path}: no pretrained_tag; the plan does not name the pretrained "
            "initialisation FD must reproduce (re-run `ptx3 select final`)"
        )
    plan_pretrained_tag = plan_pretrained_tag.strip()
    winner_record_sha256 = plan.get("winner_record_sha256")
    if (
        not isinstance(winner_record_sha256, str)
        or len(winner_record_sha256.strip()) != 64
    ):
        raise RuntimeError(
            f"{plan_path}: no valid winner_record_sha256; the plan does not bind the "
            "CV record it was selected from (re-run `ptx3 select final`)"
        )
    winner_record = plan.get("winner_record")
    if not isinstance(winner_record, str) or not winner_record.strip():
        raise RuntimeError(
            f"{plan_path}: no winner_record path; the winner's CV record cannot be "
            "re-checked"
        )
    winner_record_path = Path(winner_record)
    if not winner_record_path.is_file():
        raise RuntimeError(
            f"{winner_record_path}: the winner's CV record named by {plan_path} is "
            "missing; restore it, do not retrain"
        )
    actual_record_sha256 = sha256_file(winner_record_path)
    if actual_record_sha256 != winner_record_sha256.strip().lower():
        raise RuntimeError(
            f"{winner_record_path}: the winner's CV record was modified after "
            f"`select final` (plan {winner_record_sha256}, file "
            f"{actual_record_sha256}); refusing to train on a changed selection"
        )
    run_meta_path = winner_record_path.parent / "run_meta.json"
    if not run_meta_path.is_file():
        raise RuntimeError(
            f"{run_meta_path}: the winner's run_meta.json is missing; FD needs the "
            "CV run's recorded pretrained initialisation (protokol §5.3)"
        )
    require_locked(run_meta_path)
    try:
        cv_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"{run_meta_path}: unreadable run_meta.json: {error}"
        ) from error
    if not isinstance(cv_meta, dict):
        raise RuntimeError(
            f"{run_meta_path}: run_meta.json is not a JSON object"
        )
    if cv_meta.get("cv_record_sha256") != actual_record_sha256:
        raise RuntimeError(
            f"{run_meta_path}: this run_meta belongs to CV record "
            f"{cv_meta.get('cv_record_sha256')!r}, not to {actual_record_sha256}"
        )
    cv_init_sha256 = cv_meta.get("init_weights_sha256")
    if not isinstance(cv_init_sha256, str) or len(cv_init_sha256.strip()) != 64:
        raise RuntimeError(
            f"{run_meta_path}: no valid init_weights_sha256; the winner's CV run was "
            "made before the pretrained-start check -- re-run `ptx3 cv` for the winner"
        )
    cv_pretrained_tag = cv_meta.get("pretrained_tag")
    if not isinstance(cv_pretrained_tag, str) or not cv_pretrained_tag.strip():
        raise RuntimeError(
            f"{run_meta_path}: the CV run did not start from pretrained weights "
            f"(pretrained_tag={cv_pretrained_tag!r}); FD cannot reproduce it"
        )
    cv_init_sha256 = cv_init_sha256.strip().lower()
    cv_pretrained_tag = cv_pretrained_tag.strip()
    if cv_init_sha256 != plan_init_sha256:
        raise RuntimeError(
            f"{run_meta_path}: the CV run started from init_weights_sha256 "
            f"{cv_init_sha256}, but {plan_path} binds {plan_init_sha256}; the plan and "
            "the CV metadata disagree (re-run `ptx3 select final`) -- refusing to train"
        )
    if cv_pretrained_tag != plan_pretrained_tag:
        raise RuntimeError(
            f"{run_meta_path}: the CV run's pretrained_tag {cv_pretrained_tag!r} "
            f"differs from the plan's {plan_pretrained_tag!r}; refusing to train"
        )
    img_size = int(recipe["img_size"])
    e_fd = int(plan["e_fd"])
    if e_fd < 1:
        raise ValueError(f"fd plan e_fd must be >= 1, got {e_fd}")

    root = pipeline_root()
    fd_root = Path(out_root) if out_root is not None else root / "runs" / "fd"
    out_dir = fd_root / winner / "seed_{}".format(seed)
    record_path = out_dir / FD_RECORD_NAME
    if record_path.exists() or Path(str(record_path) + ".sha256").exists():
        raise RuntimeError(
            f"{out_dir}: seed {seed} is already trained (fd_record.json exists); an "
            "FD seed is trained once and is never retrained in place, even with "
            "--recover-crashed. Archive that seed directory deliberately if a retrain "
            "is truly required."
        )

    if datasets is None:
        from ptx3.data import dev_datasets

        train_ds, eval_ds = dev_datasets(recipe)
    else:
        train_ds, eval_ds = datasets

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
    train_log_epochs: List[Dict[str, Any]] = []
    model = PTXClassifier(
        model_recipe,
        pos_weight=pos_weight,
        pretrained=True,
        schedule_horizon=int(recipe["schedule"]["horizon_epochs"]),
        cost_sink=cost_folds,
        # M §15.6.2: the same development split built without augmentation.
        train_eval_dataset=eval_ds,
        train_log_sink=train_log_epochs,
    )
    fd_init_sha256 = init_weights_sha256(model.net)
    fd_pretrained_tag = model.net.pretrained_tag
    if fd_pretrained_tag != plan_pretrained_tag:
        raise RuntimeError(
            f"FD starts from pretrained tag {fd_pretrained_tag!r}, but the plan binds "
            f"{plan_pretrained_tag!r}; refusing to train"
        )
    if fd_init_sha256 != plan_init_sha256:
        raise RuntimeError(
            f"FD backbone hash {fd_init_sha256} differs from the plan's "
            f"{plan_init_sha256}; protokol §5.3 requires the same defined pretrained "
            "initialisation -- refusing to train"
        )

    lr_per_epoch: List[float] = []
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(recipe["train"]["num_workers"]),
    )
    marker_path = out_dir.with_name(f"{out_dir.name}.inprogress")
    recovered_attempts: List[Dict[str, Any]] = []
    marker_exists = marker_path.exists()
    if record_path.exists() or Path(str(record_path) + ".sha256").exists():
        raise RuntimeError(
            f"{out_dir}: seed {seed} is already trained (fd_record.json exists); an "
            "FD seed is trained once and is never retrained in place, even with "
            "--recover-crashed"
        )
    if marker_exists:
        if not recover_crashed:
            raise _marker_in_progress_error(out_dir, marker_path, seed)
    elif out_dir.exists() and not recover_crashed:
        raise RuntimeError(
            f"{out_dir}: exists without fd_record.json (a crashed or incomplete FD "
            "run); refusing to reuse it. Re-run with --recover-crashed to move it to "
            f"{out_dir}.crashed-<UTC> and retrain the same seed"
        )
    if marker_exists or out_dir.exists():
        crashed_dir, marker_target, attempt = _prepare_recovery(out_dir, marker_path)
        if marker_exists and marker_path.exists():
            # Free the claim name; the crashed marker itself is kept as evidence.
            os.rename(marker_path, marker_target)
        # Claim the seed before touching its directory, exactly like a fresh start.
        _create_marker(marker_path, seed, out_dir)
        if out_dir.exists():
            # Keep the crashed output as evidence, then retrain the same seed.
            os.rename(out_dir, crashed_dir)
            attempt["moved_to"] = str(crashed_dir)
        recovered_attempts.append(attempt)
    else:
        _create_marker(marker_path, seed, out_dir)
    try:
        out_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise RuntimeError(
            f"{out_dir}: appeared while this FD run was starting; another run is "
            "writing the same seed. Refusing to share an output directory"
        ) from error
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

    # M §15.6.2: once on the final checkpoint, the locked tau is also reported (the
    # per-epoch series stayed at 0.5). The same pass yields the per-image Train rows
    # (M §15.6.3) from the augmentation-free development split. Diagnostic only;
    # selection never reads either value.
    blocks, train_prediction_rows = model.diagnose_train(
        [float(plan["tau"]), 0.5],
        fold=None,
        checkpoint=str(checkpoint_path),
    )
    train_log_final = dict(blocks[0])
    train_log_final["threshold_0_5"] = blocks[1]
    if len(train_prediction_rows) != int(n_train):
        raise RuntimeError(
            f"FD train diagnostic returned {len(train_prediction_rows)} rows for "
            f"{n_train} development images"
        )
    if not isinstance(getattr(train_ds, "labels", None), dict):
        raise RuntimeError(
            "the development split does not expose image_id -> label; the train "
            "prediction rows cannot be verified against the training labels"
        )
    # Stage 2 normalises the keys with `str(...)`; do the same so an int-keyed
    # mapping cannot turn this diagnostic into a KeyError after training.
    labels_by_id = {str(key): int(value) for key, value in train_ds.labels.items()}
    for row in train_prediction_rows:
        if row["label"] != labels_by_id[row["image_id"]]:
            raise RuntimeError(
                f"FD train label for {row['image_id']} disagrees with the dataset"
            )
    predictions_path = out_dir / (
        f"trainpred_fd_{winner}_seed_{seed}_{img_size}_ids.csv"
    )
    predictions_sha256 = write_train_predictions(
        predictions_path, train_prediction_rows
    )

    record: Dict[str, Any] = {
        "winner": winner,
        "winner_record": plan.get("winner_record"),
        "winner_record_sha256": actual_record_sha256,
        "cv_root": plan.get("cv_root"),
        "recipe_sha256": plan["recipe_sha256"],
        "pretrained_tag": fd_pretrained_tag,
        "init_weights_sha256": fd_init_sha256,
        "seed": seed,
        "e_fd": e_fd,
        "schedule_horizon": int(recipe["schedule"]["horizon_epochs"]),
        "lr_per_epoch": [float(value) for value in lr_per_epoch],
        "optimizer_steps": int(cost["optimizer_steps"]),
        "train_seconds": float(cost["train_seconds"]),
        "peak_memory_bytes": cost["peak_memory_bytes"],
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
        "train_log": {
            "config": {
                "threshold": float(model.train_log_threshold),
                "every_n_epochs": int(model.train_log_every_n_epochs),
            },
            "epochs": train_log_epochs,
            "final": train_log_final,
            "predictions": {
                "file": predictions_path.name,
                "sha256": predictions_sha256,
                "columns": list(TRAIN_PREDICTION_COLUMNS),
                "n_rows": len(train_prediction_rows),
                "checkpoint": str(checkpoint_path),
                "source": "the saved final checkpoint on the augmentation-free split",
            },
        },
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "recovered_attempts": recovered_attempts,
        "env": environment(str(model.device)),
    }
    record.update(commit_fields(stage2_root(), "stage2"))
    record.update(commit_fields(pipeline_root(), "pipeline"))

    write_once_json(out_dir / FD_RECORD_NAME, record)
    # The record is the durable completion proof; only now may the claim be released.
    marker_path.unlink()
    return record
