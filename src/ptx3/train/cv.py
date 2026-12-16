"""Aşama 3a candidate cross-validation on top of stage 2's k-fold trainer (§5).

`run_candidate_cv` does not change the training loop: fold membership, best-epoch
selection, OOF probabilities, `tau` and the checkpoint hashes all come from
`sharpness_matters.ptx.train.train_kfold.train_with_kfold` and its `cv_record`. What
this module adds is (a) the preconditions the protocol puts in front of a CV run, (b)
the recipe -> `PTXClassifier` factory, (c) the cost accounting used to break S(h) ties
(total training FLOPs: `sum_f train_images_f * 3 * F_fwd`; `train_images_f` is the
number of images the fold's training loop actually consumed -- counted per
micro-batch in `PTXClassifier`, so a partial tail batch or an incomplete
gradient-accumulation window is not rounded up -- and `F_fwd = 2 * MACs` of the
candidate's full model, counted once per candidate), (d) the immutable
`run_meta.json` that binds the record to the recipe, the locked common settings and
both git checkouts, and (e) the M §15.6 diagnostic record: per-image train
predictions from every fold's restored best checkpoint on the augmentation-free
split (`trainpred_*_ids.csv`), the best-checkpoint train metric blocks at 0.5 and
the locked OOF τ, and the hashed pooled-OOF summary (`oof_predictions.csv`,
`oof_metrics.json`).

The run metadata also binds the *bytes* of the produced `cv_record.json`
(`cv_record_sha256`) and the frozen fold manifest (`fold_manifest_sha256`,
`fold_manifest_path`). `select` verifies that binding before ranking, so a record
edited after the run is rejected even though the record itself is not a locked file.

Preconditions (protokol §7.1, §13.1):
- `common.yaml` is locked (`ptx3 lock common`) and unchanged since;
- the E1 exposure log exists, so no holdout image is looked at before the CV runs;
- the candidate's run directory holds no `cv_record.json` yet: a finished run is
  never silently repeated.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
from pytorch_lightning.loggers import CSVLogger

from sharpness_matters.config.load_config import cfg
from sharpness_matters.ptx.corrected.cv_record import (
    CV_RECORD_NAME,
    FOLD_MANIFEST_PROVENANCE_VERSION,
    run_dir,
)
from sharpness_matters.ptx.corrected.frozen import manifest_dir, sha256_file
from sharpness_matters.ptx.corrected.make_fold_manifest import FOLD_MANIFEST_NAME
from sharpness_matters.ptx.corrected.threshold import verify_oof_artifacts
from sharpness_matters.ptx.train.train_kfold import train_with_kfold

from ptx3.config import compose_recipe, load_candidate, load_common, recipe_sha256
from ptx3.cost import forward_macs, training_cost_total
from ptx3.lock import publish_staged, require_locked, write_once_json
from ptx3.model.classifier import (
    TRAIN_PREDICTION_COLUMNS,
    PTXClassifier,
    classification_metric_blocks,
    train_prediction_rows,
)
from ptx3.model.heads import InferenceNet
from ptx3.predict import EXPOSURE_LOG_NAME
from ptx3.provenance import commit_fields, environment, pipeline_root, stage2_root

RUN_META_NAME = "run_meta.json"
TRAIN_PREDICTIONS_NAME = "trainpred_{run_id}_{img_size}_ids.csv"
OOF_PREDICTIONS_NAME = "oof_predictions.csv"
OOF_METRICS_NAME = "oof_metrics.json"

# M §15.6.3: the locked-τ and 0.5 blocks share one cell set.
THRESHOLD_CELLS: Tuple[str, ...] = (
    "tp",
    "fp",
    "fn",
    "tn",
    "sensitivity",
    "sensitivity_ci",
    "specificity",
    "specificity_ci",
    "ppv",
    "ppv_ci",
    "npv",
    "npv_ci",
    "acc",
    "f1",
    "mcc",
    "balanced_acc",
)


def write_train_predictions(path: Path, rows: List[Dict[str, Any]]) -> str:
    """Write the per-image train CSV atomically and lock it; return its SHA-256.

    Rows keep the locked column order ``image_id,label,prob,fold,checkpoint`` and are
    never rewritten: the published file is a primary record (M §15.6.3), so it goes
    through the same staged-publish lock as the other write-once artefacts.
    """
    frame = pd.DataFrame(rows, columns=list(TRAIN_PREDICTION_COLUMNS))
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            # `nan` (not an empty cell) keeps a diverged probability explicit; the
            # missing FD fold identity is also an actual NaN, never a made-up index.
            frame.to_csv(handle, index=False, na_rep="nan")
            handle.flush()
            os.fsync(handle.fileno())
        return publish_staged(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _oof_diagnostics(run_path: Path, record: Dict[str, Any]) -> Dict[str, Any]:
    """Bind the OOF predictions and the locked-τ summary written by stage 2.

    The trainer writes ``oof_predictions.csv`` and ``oof_metrics.json`` from the same
    OOF frame. This re-reads both, proves the summary's τ is the record's locked τ,
    and proves every development image appears exactly once with the fold count the
    record reports, so the run metadata cannot claim diagnostics from another frame.
    """
    metrics_path = run_path / OOF_METRICS_NAME
    predictions_path = run_path / OOF_PREDICTIONS_NAME
    # Stage 2 owns the hash-verified OOF CSV/grid/summary/completion contract; this
    # reuses its verifier instead of parsing a second, drifting schema.
    completion = verify_oof_artifacts(record, directory=run_path)
    artifacts = completion["artifacts"]
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    tau = float(record["tau"])
    if float(payload.get("tau")) != tau:
        raise RuntimeError(
            f"{metrics_path}: summary tau {payload.get('tau')!r} differs from the "
            f"locked CV tau {tau}"
        )
    oof = pd.read_csv(predictions_path, dtype={"image_id": str})
    expected_columns = ["image_id", "label", "fold", "prob"]
    if list(oof.columns) != expected_columns:
        raise RuntimeError(
            f"{predictions_path}: columns {list(oof.columns)} differ from "
            f"{expected_columns}"
        )
    if len(oof) != sum(int(entry["n_val"]) for entry in record["folds"]):
        raise RuntimeError(
            f"{predictions_path}: {len(oof)} rows do not cover the "
            f"{sum(int(entry['n_val']) for entry in record['folds'])} fold-validation "
            "images the record reports"
        )
    if bool(oof["image_id"].duplicated().any()):
        raise RuntimeError(
            f"{predictions_path}: an image_id appears more than once in the OOF frame"
        )
    standard = payload.get("threshold_0_5") or {}
    n = int(payload.get("n", len(oof)))
    n_pos = int(payload.get("n_pos", int((oof["label"] == 1).sum())))
    return {
        "tau": tau,
        "target_sensitivity": payload.get("target_sensitivity"),
        "threshold_selection_rule": payload.get("threshold_selection_rule"),
        "n": n,
        "n_pos": n_pos,
        "n_neg": int(payload.get("n_neg", n - n_pos)),
        "prevalence": payload.get("prevalence"),
        "auc": payload.get("auc"),
        "auroc_ci": payload.get("auroc_ci"),
        "auprc": payload.get("auprc"),
        "auprc_ci": payload.get("auprc_ci"),
        "brier": payload.get("brier"),
        "brier_reference": payload.get("brier_reference"),
        "threshold_locked_tau": {
            key: payload.get(key) for key in THRESHOLD_CELLS
        },
        "threshold_0_5": {key: standard.get(key) for key in THRESHOLD_CELLS},
        "predictions": {
            "file": OOF_PREDICTIONS_NAME,
            "sha256": artifacts["oof_csv"]["sha256"],
            "n_rows": len(oof),
        },
        "metrics": {
            "file": OOF_METRICS_NAME,
            "sha256": artifacts["oof_metrics"]["sha256"],
            "tau": tau,
            "tau_selection": payload.get("tau_selection"),
        },
    }


_INIT_HASH_DOMAIN = b"ptx3.init_weights.v1\0"


def init_weights_sha256(net: InferenceNet) -> str:
    """SHA-256 of the pretrained backbone tensors at model construction time.

    Hashes **only** ``net.backbone`` -- the ImageNet-initialised body. The head is
    randomly initialised from the run seed, so including it would make the digest
    differ between the CV folds and the FD seed even when both start from the same
    pretrained weights. Buffers (BatchNorm running statistics) belong to the body
    and are hashed too.

    The digest is process- and device-independent: entries are ordered by state-dict
    key, each contributes its key, dtype, shape and raw CPU bytes, so a different
    weight, dtype or shape changes the hash. It must be computed before the first
    optimiser step; after training the body no longer describes the initialisation.
    """
    digest = hashlib.sha256(_INIT_HASH_DOMAIN)
    state = net.backbone.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(tensor.dtype).encode("ascii") + b"\0")
        digest.update(str(tuple(tensor.shape)).encode("ascii") + b"\0")
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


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
    init_sha: str,
    cost_folds: List[Dict[str, Any]],
    forward_flops: int,
    batch_size: int,
    record: Dict[str, Any],
    device: Optional[str],
    record_path: Path,
    manifest_path: Path,
) -> Dict[str, Any]:
    """The write-once record that ties one CV run to its recipe and its code.

    The per-fold cost entries are merged with the fold entries of the CV record so
    that `optimizer_steps / stopped_epoch` (the CV steps-per-epoch the FD EMA rule
    needs) is readable from this one file. `cv_record_sha256` binds the record bytes
    and `fold_manifest_sha256`/`fold_manifest_path` bind the fold split; `select`
    refuses a run whose record or manifest no longer matches this locked file.
    `init_weights_sha256` is the pretrained body the folds started from, captured
    before the first optimiser step; FD compares its own model against it.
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
        # Actual images processed (per micro-batch), not steps x nominal batch.
        entry["train_images"] = int(cost["train_images"])
        merged_folds.append(entry)

    cost_total = training_cost_total(merged_folds, forward_flops)
    meta: Dict[str, Any] = {
        "candidate_id": candidate_id,
        "recipe": recipe,
        "recipe_sha256": recipe_sha256(recipe),
        "common_sha256": common_sha256,
        "candidate_sha256": sha256_file(candidate_path),
        "pretrained_tag": built[0].net.pretrained_tag if built else None,
        "init_weights_sha256": init_sha,
        "effective_pos_weight": [float(model.effective_pos_weight) for model in built],
        "fold_manifest_sha256": str(record["fold_manifest_sha256"]),
        "fold_manifest_path": str(Path(manifest_path).resolve()),
        "cv_record_sha256": sha256_file(record_path),
        "cost": {
            "rule": recipe["cost_rule"],
            "folds": merged_folds,
            "forward_flops": int(forward_flops),
            "batch_size": int(batch_size),
            "cost_total": int(cost_total),
        },
        "env": environment(device),
    }
    meta.update(commit_fields(stage2_root(), "stage2"))
    meta.update(commit_fields(pipeline_root(), "pipeline"))
    return meta


def _verify_written_record(
    record: Dict[str, Any],
    candidate_id: str,
    img_size: int,
    k_folds: int,
    manifest_sha256: str,
) -> None:
    """Prove the file stage 2 wrote is the run `run_meta.json` is about to bind.

    Stage 2 already verified the fold frame against the manifest and wrote
    `fold_manifest_sha256`; this re-reads the file so `cv_record_sha256` binds what
    is actually on disk, and refuses a record whose identity or split disagrees with
    the recipe before `run_meta.json` is written.
    """

    def _int(key: str) -> int:
        try:
            return int(record[key])
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(
                f"{candidate_id}: cv record has no integer {key!r}: {error}"
            ) from error

    if record.get("model_name") != candidate_id:
        raise RuntimeError(
            f"{candidate_id}: cv record names model {record.get('model_name')!r}; "
            "the run and the record identity disagree"
        )
    if _int("img_size") != int(img_size):
        raise RuntimeError(
            f"{candidate_id}: cv record img_size {record.get('img_size')!r} differs "
            f"from the recipe's {img_size}"
        )
    if _int("k_folds") != int(k_folds):
        raise RuntimeError(
            f"{candidate_id}: cv record k_folds {record.get('k_folds')!r} differs "
            f"from the recipe's {k_folds}"
        )
    if record.get("fold_manifest_sha256") != manifest_sha256:
        raise RuntimeError(
            f"{candidate_id}: cv record binds fold manifest "
            f"{record.get('fold_manifest_sha256')!r}, but {manifest_sha256!r} is the "
            "manifest the run was given"
        )
    version = record.get("fold_manifest_provenance_version")
    if version != FOLD_MANIFEST_PROVENANCE_VERSION:
        raise RuntimeError(
            f"{candidate_id}: cv record fold-manifest provenance is {version!r}, not "
            f"{FOLD_MANIFEST_PROVENANCE_VERSION}; the trainer did not prove the split"
        )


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

    manifest_path = (
        Path(fold_manifest_path)
        if fold_manifest_path is not None
        else Path(manifest_dir()) / FOLD_MANIFEST_NAME
    )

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
        # Counted once per candidate, never per fold: MACs are a property of the
        # architecture at the recipe's resolution, not of the fold's weights.
        candidate_forward_flops: Optional[int] = None
        # Images per optimizer step: micro-batch times gradient accumulation.
        optimizer_batch = int(recipe["train"]["batch_size"]) * int(
            recipe["train"]["accumulate_grad_batches"]
        )
        init_hashes: List[str] = []
        train_log_folds: List[Dict[str, Any]] = []

        def factory(
            pos_weight: float, lr: float, img_size: int, model_name: str
        ) -> PTXClassifier:
            # `lr`/`model_name` come from stage 2's factory protocol; the recipe owns
            # the learning rate and `pos_weight` is per fold.
            fold_log: List[Dict[str, Any]] = []
            fold_index = len(built)
            model = PTXClassifier(
                recipe, pos_weight=float(pos_weight), pretrained=True,
                cost_sink=cost_folds,
                # M §15.6.2: the fold's train indices on the augmentation-free split.
                train_eval_dataset=eval_ds,
                train_log_sink=fold_log,
            )
            train_log_folds.append({"fold": fold_index, "epochs": fold_log})
            # Captured here, before stage 2 trains the fold: the backbone must still
            # be the pretrained ImageNet body that FD has to reproduce. A later fold
            # that starts differently aborts before it trains, so no cv_record is
            # written for a run whose folds disagrees on the shared start.
            nonlocal candidate_forward_flops
            if candidate_forward_flops is None:
                candidate_forward_flops = 2 * forward_macs(
                    model.net, (1, img_size, img_size)
                )
            fold_init_sha = init_weights_sha256(model.net)
            if init_hashes and fold_init_sha != init_hashes[0]:
                raise RuntimeError(
                    f"{candidate_id}: fold start hash {fold_init_sha} differs from the "
                    f"first fold's {init_hashes[0]}; CV requires one shared pretrained "
                    "initialisation"
                )
            init_hashes.append(fold_init_sha)
            built.append(model)
            return model

        # Ticket 12A / stage-2 public hook: once per fold, stage 2 hands over the
        # restored best checkpoint and that fold's exact `train_idx`. The raw
        # predictions are threshold-free; the locked-τ blocks are derived after all
        # folds have determined the pooled OOF τ.
        fold_diagnostics: Dict[int, Dict[str, Any]] = {}

        def fold_diagnostic(payload: Dict[str, Any]) -> None:
            fold = int(payload["fold"])
            if fold in fold_diagnostics:
                raise RuntimeError(
                    f"{candidate_id}: fold {fold} diagnostic was called twice"
                )
            if payload["eval_dataset"] is not eval_ds:
                raise RuntimeError(
                    f"{candidate_id} fold {fold}: the trainer's evaluation dataset is "
                    "not the augmentation-free instance the factory was given"
                )
            model = payload["model"]
            # Lightning's teardown leaves the module on CPU (stage 2 returns it
            # there after its OOF pass); run this pass on the accelerator, then
            # give the VRAM back so memory does not accumulate across folds.
            device = torch.device(
                "cuda" if accelerator != "cpu" and torch.cuda.is_available() else "cpu"
            )
            model.to(device)
            try:
                ids, labels, probs = model.collect_train_predictions(
                    payload["train_idx"]
                )
            finally:
                model.to(torch.device("cpu"))
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            # The hook contract hands over an eval-mode module; leave it that way
            # even though the collector already restores the mode it observed.
            model.eval()
            fold_diagnostics[fold] = {
                "ids": ids,
                "labels": labels,
                "probs": probs,
                "checkpoint_path": str(payload["checkpoint_path"]),
                "checkpoint_sha256": str(payload["checkpoint_sha256"]),
            }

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
            fold_manifest_path=manifest_path,
            model_factory=factory,
            trainer_kwargs=trainer_kwargs,
            fold_diagnostic=fold_diagnostic,
        )

        if len(cost_folds) != int(record["k_folds"]) or len(built) != len(cost_folds):
            raise RuntimeError(
                f"{candidate_id}: {len(built)} model(s) and {len(cost_folds)} cost "
                f"record(s) for {record['k_folds']} folds; cost accounting and the CV "
                "record disagree"
            )
        if len(init_hashes) != len(built) or not init_hashes:
            raise RuntimeError(
                f"{candidate_id}: captured {len(init_hashes)} init-weights hash(es) "
                f"for {len(built)} fold model(s); the pretrained start was not recorded"
            )
        if any(int(entry["train_images"]) < 1 for entry in cost_folds):
            raise RuntimeError(
                f"{candidate_id}: a fold reported no training image; the cost "
                "accounting did not observe the training loop"
            )

        if not record_path.is_file():
            raise RuntimeError(
                f"{candidate_id}: stage 2 reported a CV record but {record_path} is "
                "missing; refusing to write run_meta.json without it"
            )
        written = json.loads(record_path.read_text(encoding="utf-8"))
        _verify_written_record(
            written,
            candidate_id,
            img_size,
            int(recipe["cv"]["k_folds"]),
            sha256_file(manifest_path),
        )
        record = written

        # M §15.6.2/§15.6.3: stage 2's `fold_diagnostic` hook captured each restored
        # best checkpoint's threshold-free train predictions on the fold-train split.
        # The locked-τ blocks are derived here, now that the pooled OOF τ is known.
        oof_diagnostics = _oof_diagnostics(run_path, record)
        folds_by_index = {int(entry["fold"]): entry for entry in record["folds"]}
        if not train_log_folds:
            raise RuntimeError(
                f"{candidate_id}: no train-log fold was created; the diagnostic hook "
                "never observed the factory"
            )
        if set(fold_diagnostics) != set(folds_by_index):
            raise RuntimeError(
                f"{candidate_id}: diagnostic folds {sorted(fold_diagnostics)} do not "
                f"match the CV record folds {sorted(folds_by_index)}"
            )
        oof_frame = pd.read_csv(
            run_path / OOF_PREDICTIONS_NAME, dtype={"image_id": str}
        )
        fold_of = {
            str(image_id): int(fold)
            for image_id, fold in zip(oof_frame["image_id"], oof_frame["fold"])
        }
        label_of = {
            str(image_id): int(label)
            for image_id, label in zip(oof_frame["image_id"], oof_frame["label"])
        }
        # A diagnostic-only failure must not strand a completed CV record: stage 2
        # has already written `cv_record.json`, and the precondition refuses a rerun.
        # The OOF binding above stays fatal (it guards the locked τ), but every train
        # diagnostic step below degrades to an explicit `failed` status in run_meta.
        predictions_meta: Dict[str, Any]
        all_train_rows: List[Dict[str, Any]] = []
        try:
            for fold_index in sorted(folds_by_index):
                diagnostic = fold_diagnostics[fold_index]
                fold_record = folds_by_index[fold_index]
                checkpoint_path = str(fold_record["checkpoint_path"])
                if (
                    diagnostic["checkpoint_path"] != checkpoint_path
                    or diagnostic["checkpoint_sha256"] != str(fold_record["sha256"])
                ):
                    raise RuntimeError(
                        f"{candidate_id} fold {fold_index}: the diagnostic checkpoint "
                        "does not match the CV record's restored best checkpoint"
                    )
                ids = diagnostic["ids"]
                labels = diagnostic["labels"]
                probs = diagnostic["probs"]
                expected = {
                    image_id
                    for image_id, fold in fold_of.items()
                    if fold != fold_index
                }
                returned = {str(image_id) for image_id in ids}
                if returned != expected or len(ids) != len(expected):
                    raise RuntimeError(
                        f"{candidate_id} fold {fold_index}: train diagnostic covers "
                        f"{len(returned)} images, expected the {len(expected)} "
                        "fold-train members exactly once"
                    )
                if len(ids) != int(fold_record["n_train"]):
                    raise RuntimeError(
                        f"{candidate_id} fold {fold_index}: {len(ids)} train rows for "
                        f"n_train={fold_record['n_train']}"
                    )
                for image_id, label in zip(ids, labels):
                    if int(label) != label_of[str(image_id)]:
                        raise RuntimeError(
                            f"{candidate_id} fold {fold_index}: train label for "
                            f"{image_id} disagrees with the OOF frame"
                        )
                blocks = classification_metric_blocks(
                    labels, probs, [float(record["tau"]), 0.5]
                )
                all_train_rows.extend(
                    train_prediction_rows(
                        ids,
                        labels,
                        probs,
                        fold=fold_index,
                        checkpoint=checkpoint_path,
                    )
                )
                train_log_folds[fold_index]["best"] = {
                    "fold": fold_index,
                    "checkpoint_path": checkpoint_path,
                    "checkpoint_sha256": str(fold_record["sha256"]),
                    "best_epoch": int(fold_record["best_epoch"]),
                    "tau": float(record["tau"]),
                    **blocks[0],
                    "threshold_0_5": blocks[1],
                }
            if len(all_train_rows) != sum(
                int(entry["n_train"]) for entry in record["folds"]
            ):
                raise RuntimeError(
                    f"{candidate_id}: {len(all_train_rows)} train prediction rows "
                    "do not cover every fold's train split"
                )
            predictions_path = run_path / TRAIN_PREDICTIONS_NAME.format(
                run_id=candidate_id, img_size=img_size
            )
            predictions_sha256 = write_train_predictions(
                predictions_path, all_train_rows
            )
            predictions_meta = {
                "status": "ok",
                "file": predictions_path.name,
                "sha256": predictions_sha256,
                "columns": list(TRAIN_PREDICTION_COLUMNS),
                "n_rows": len(all_train_rows),
                "source": (
                    "each fold's restored best val/loss checkpoint on that fold's "
                    "augmentation-free train split"
                ),
            }
        except Exception as error:  # diagnostic only; never strand the CV record
            for fold_entry in train_log_folds:
                fold_entry.pop("best", None)
            predictions_meta = {
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
                "file": None,
                "sha256": None,
            }

        meta = _build_meta(
            candidate_id,
            recipe,
            candidate_file,
            common_sha256,
            built,
            init_hashes[0],
            cost_folds,
            int(candidate_forward_flops),
            optimizer_batch,
            record,
            str(built[0].device) if built else None,
            record_path,
            manifest_path,
        )
        meta["train_log"] = {
            "config": copy.deepcopy(
                recipe.get("train_log", {"threshold": 0.5, "every_n_epochs": 1})
            ),
            "folds": train_log_folds,
            "predictions": predictions_meta,
        }
        meta["oof_diagnostics"] = oof_diagnostics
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
