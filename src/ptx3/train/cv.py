"""Aşama 3a candidate cross-validation on top of stage 2's k-fold trainer (§5).

`run_candidate_cv` adds nothing to the training loop: fold membership, best-epoch
selection, OOF probabilities, `tau` and the checkpoint hashes all come from
`sharpness_matters.ptx.train.train_kfold.train_with_kfold` and its `cv_record`. What
this module adds is (a) the preconditions the protocol puts in front of a CV run, (b)
the recipe -> `PTXClassifier` factory, (c) the cost accounting used to break S(h) ties
(`optimizer steps x trainable parameters`, summed over folds) and (d) the immutable
`run_meta.json` that binds the record to the recipe, the locked common settings and
both git checkouts.

Preconditions (protokol §7.1, §13.1):
- `common.yaml` is locked (`ptx3 lock common`) and unchanged since;
- the E1 exposure log exists, so no holdout image is looked at before the CV runs;
- the candidate's run directory holds no `cv_record.json` yet: a finished run is
  never silently repeated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pytorch_lightning.loggers import CSVLogger

from sharpness_matters.config.load_config import cfg
from sharpness_matters.ptx.corrected.cv_record import CV_RECORD_NAME, run_dir
from sharpness_matters.ptx.corrected.frozen import sha256_file
from sharpness_matters.ptx.train.train_kfold import train_with_kfold

from ptx3.config import compose_recipe, load_candidate, load_common, recipe_sha256
from ptx3.lock import require_locked, write_once_json
from ptx3.model.classifier import PTXClassifier
from ptx3.predict import EXPOSURE_LOG_NAME
from ptx3.provenance import commit_fields, environment, pipeline_root, stage2_root

RUN_META_NAME = "run_meta.json"


def _resolve_common(common_path: Optional[Any]) -> Path:
    if common_path is not None:
        return Path(common_path)
    return pipeline_root() / "configs" / "common.yaml"


def _resolve_root(value: Optional[Any], default: Path) -> Path:
    return Path(value) if value is not None else default


def _build_meta(
    candidate_id: str,
    recipe: Dict[str, Any],
    candidate_path: Path,
    common_sha256: str,
    built: List[PTXClassifier],
    cost_folds: List[Dict[str, Any]],
    record: Dict[str, Any],
    device: Optional[str],
) -> Dict[str, Any]:
    """The write-once record that ties one CV run to its recipe and its code.

    The per-fold cost entries are merged with the fold entries of the CV record so
    that `optimizer_steps / stopped_epoch` (the CV steps-per-epoch the FD EMA rule
    needs) is readable from this one file.
    """
    folds = sorted(record["folds"], key=lambda entry: int(entry["fold"]))
    if len(folds) != len(cost_folds):
        raise RuntimeError(
            f"{candidate_id}: {len(cost_folds)} cost records for {len(folds)} folds"
        )
    merged_folds: List[Dict[str, Any]] = []
    for cost, fold in zip(cost_folds, folds):
        entry = dict(cost)
        entry["fold"] = int(fold["fold"])
        entry["best_epoch"] = int(fold["best_epoch"])
        entry["stopped_epoch"] = int(fold["stopped_epoch"])
        merged_folds.append(entry)

    cost_total = sum(
        int(entry["optimizer_steps"]) * int(entry["n_trainable_params"])
        for entry in merged_folds
    )
    meta: Dict[str, Any] = {
        "candidate_id": candidate_id,
        "recipe": recipe,
        "recipe_sha256": recipe_sha256(recipe),
        "common_sha256": common_sha256,
        "candidate_sha256": sha256_file(candidate_path),
        "pretrained_tag": built[0].net.pretrained_tag if built else None,
        "effective_pos_weight": [float(model.effective_pos_weight) for model in built],
        "cost": {
            "rule": recipe["cost_rule"],
            "folds": merged_folds,
            "cost_total": int(cost_total),
        },
        "env": environment(device),
    }
    meta.update(commit_fields(stage2_root(), "stage2"))
    meta.update(commit_fields(pipeline_root(), "pipeline"))
    return meta


def run_candidate_cv(
    candidate_path: Any,
    common_path: Optional[Any] = None,
    out_root: Optional[Any] = None,
    logs_dir: Optional[Any] = None,
    datasets: Optional[Tuple[Any, Any]] = None,
    trainer_overrides: Optional[Dict[str, Any]] = None,
    accelerator: str = "auto",
    fold_manifest: Optional[Any] = None,
    fold_manifest_path: Optional[Any] = None,
) -> Dict[str, Any]:
    """Cross-validate one candidate and write `cv_record.json` + `run_meta.json`.

    Args:
        candidate_path: `configs/candidates/Dxx.yaml`.
        common_path: locked shared settings; defaults to `configs/common.yaml`.
        out_root: checkpoint root (`cfg.ptx.model.checkpoint_dir` seam); defaults to
            `runs/cv`.
        logs_dir: directory holding `e1_exposure.jsonl`; defaults to `logs/`.
        datasets: `(train_ds, eval_ds)` override for synthetic tests; defaults to
            `ptx3.data.dev_datasets(recipe)`.
        trainer_overrides: merged over the protocol Trainer arguments (tests pass
            `accelerator="cpu"`, `logger=False`, batch limits).
        accelerator: Lightning accelerator for the default Trainer arguments.
        fold_manifest / fold_manifest_path: fold membership and the file that is
            hashed into the record; default to the frozen manifest inside stage 2.

    Returns:
        ``{"record", "run_meta", "run_dir", "record_path", "meta_path"}``.
    """
    common_file = _resolve_common(common_path)
    root = pipeline_root()
    out_root = _resolve_root(out_root, root / "runs" / "cv")
    logs_dir = _resolve_root(logs_dir, root / "logs")
    candidate_file = Path(candidate_path)

    common_sha256 = require_locked(common_file)
    common = load_common(common_file)
    candidate = load_candidate(candidate_file)
    recipe = compose_recipe(common, candidate).to_dict()
    img_size = int(recipe["img_size"])
    # Stage 2 derives tau from cfg.ptx.corrected.target_sensitivity, not from the recipe;
    # refuse a recipe whose value would silently disagree with the recorded tau.
    stage2_target = float(cfg.ptx.corrected.target_sensitivity)
    if float(recipe["cv"]["target_sensitivity"]) != stage2_target:
        raise RuntimeError(
            f"common cv.target_sensitivity={recipe['cv']['target_sensitivity']} differs "
            f"from stage 2 cfg.ptx.corrected.target_sensitivity={stage2_target}; "
            "train_with_kfold computes tau from the stage-2 value"
        )
    candidate_id = str(recipe["candidate_id"])

    exposure_log = logs_dir / EXPOSURE_LOG_NAME
    if not exposure_log.is_file():
        raise RuntimeError(
            f"E1 exposure log not found: {exposure_log}; open it with "
            "`ptx3 init-exposure-log` before any development CV run (protokol §7.1)"
        )

    if datasets is None:
        from ptx3.data import dev_datasets

        train_ds, eval_ds = dev_datasets(recipe)
    else:
        train_ds, eval_ds = datasets

    previous_checkpoint_dir = cfg.ptx.model.checkpoint_dir
    cfg.ptx.model.checkpoint_dir = str(out_root)
    try:
        run_path = run_dir(candidate_id, img_size)
        record_path = run_path / CV_RECORD_NAME
        if record_path.exists():
            raise RuntimeError(
                f"{candidate_id}: {record_path} already exists; a completed CV run is "
                "never repeated. Re-run under a new candidate id instead."
            )

        cost_folds: List[Dict[str, Any]] = []
        built: List[PTXClassifier] = []

        def factory(
            pos_weight: float, lr: float, img_size: int, model_name: str
        ) -> PTXClassifier:
            # `lr`/`model_name` come from stage 2's factory protocol; the recipe owns
            # the learning rate and `pos_weight` is per fold.
            model = PTXClassifier(
                recipe, pos_weight=float(pos_weight), pretrained=True,
                cost_sink=cost_folds,
            )
            built.append(model)
            return model

        trainer_kwargs: Dict[str, Any] = {
            "accelerator": accelerator,
            "devices": 1,
            "precision": recipe["train"]["precision"],
            "accumulate_grad_batches": int(recipe["train"]["accumulate_grad_batches"]),
            "deterministic": bool(recipe["train"]["deterministic"]),
            "logger": CSVLogger(save_dir=str(run_path), name="csv"),
            "enable_progress_bar": False,
        }
        if trainer_overrides:
            trainer_kwargs.update(trainer_overrides)

        record = train_with_kfold(
            dataset=train_ds,
            eval_dataset=eval_ds,
            k_folds=int(recipe["cv"]["k_folds"]),
            batch_size=int(recipe["train"]["batch_size"]),
            num_epochs=int(recipe["cv"]["max_epochs"]),
            lr=float(recipe["optim"]["lr"]),
            img_size=img_size,
            seed=int(recipe["cv"]["seed"]),
            patience=int(recipe["cv"]["patience"]),
            min_delta=float(recipe["cv"]["min_delta"]),
            model_name=candidate_id,
            num_workers=int(recipe["train"]["num_workers"]),
            fold_manifest=fold_manifest,
            fold_manifest_path=fold_manifest_path,
            model_factory=factory,
            trainer_kwargs=trainer_kwargs,
        )

        if len(cost_folds) != int(record["k_folds"]) or len(built) != len(cost_folds):
            raise RuntimeError(
                f"{candidate_id}: {len(built)} model(s) and {len(cost_folds)} cost "
                f"record(s) for {record['k_folds']} folds; cost accounting and the CV "
                "record disagree"
            )

        meta = _build_meta(
            candidate_id,
            recipe,
            candidate_file,
            common_sha256,
            built,
            cost_folds,
            record,
            str(built[0].device) if built else None,
        )
        meta_path = run_path / RUN_META_NAME
        write_once_json(meta_path, meta)
    finally:
        cfg.ptx.model.checkpoint_dir = previous_checkpoint_dir

    return {
        "record": record,
        "run_meta": meta,
        "run_dir": str(run_path),
        "record_path": str(record_path),
        "meta_path": str(meta_path),
    }
