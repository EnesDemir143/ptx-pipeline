"""Lightning module shared by every stage-3 candidate (protocol §7.2, §13.4).

Batch contract matches stage 2: ``{"data", "label", "pid"|"image_id"}``. The
module is used verbatim by stage-2's ``train_with_kfold``, which restores the
best ``val/loss`` checkpoint with ``load_state_dict`` and then calls
``model.eval(); model(batch["data"])`` -- the EMA copy therefore lives in the
state dict as a submodule and ``forward`` switches to it in eval mode.
"""

import copy
import time
from contextlib import nullcontext
from functools import partial
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytorch_lightning as pl
import scipy.stats as scipy_stats
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import DataLoader, Subset
from torch.utils.hooks import RemovableHandle

from sharpness_matters.ptx.utils.classification_eval import classification_collate

from ptx3.model.ema import EmaWeights
from ptx3.model.heads import InferenceNet, build_net
from ptx3.model.losses import make_loss
from ptx3.model.mixstyle import install_mixstyle
from ptx3.train.schedule import cosine_epoch_lambda

BN_MODES = ("train", "frozen")

TRAIN_LOG_DEFAULTS: Dict[str, Any] = {"threshold": 0.5, "every_n_epochs": 1}

# M §15.6.3: the train-side primary record is a per-image CSV. The stage-2 collate
# drops every non-input key, so the diagnostic loader keeps the ID explicitly.
TRAIN_PREDICTION_COLUMNS: Tuple[str, ...] = (
    "image_id",
    "label",
    "prob",
    "fold",
    "checkpoint",
)


def _train_eval_collate(
    batch: List[Dict[str, Any]], *, require_ids: bool = True
) -> Dict[str, Any]:
    """Stage-2 classification collate plus the image ID (never fabricated).

    The shared ``classification_collate`` keeps only ``data`` and ``label`` because
    evaluation batches may carry masks of different types. The per-image train
    diagnostic needs the ID of every row, so with ``require_ids`` it is read from the
    batch contract (``pid`` or ``image_id``) and a sample without either aborts
    instead of writing an anonymous row. The per-epoch curve passes
    ``require_ids=False`` and never requires an ID, so it cannot abort training.
    """
    collated = classification_collate(batch)
    if not require_ids:
        return collated
    image_ids: List[str] = []
    for item in batch:
        value = item["pid"] if "pid" in item else item.get("image_id")
        if value is None:
            raise RuntimeError(
                "train diagnostic batch has neither 'pid' nor 'image_id'; an image "
                "prediction cannot be keyed and will not be written"
            )
        image_ids.append(str(value))
    collated["pid"] = image_ids
    return collated


def _ratio_or_none(numerator: int, denominator: int) -> Optional[float]:
    """`numerator / denominator`, or `None` when the denominator is empty."""
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def _clopper_pearson(
    successes: int, n: int, alpha: float = 0.05
) -> Optional[List[float]]:
    """Two-sided exact Clopper-Pearson interval for `successes / n`.

    Contract bounds: `k == 0` -> lower `0.0`, `k == n` -> upper `1.0`, `n == 0` ->
    `None`. Values are not rounded.
    """
    successes = int(successes)
    n = int(n)
    if n == 0:
        return None
    lower = (
        0.0
        if successes == 0
        else float(scipy_stats.beta.ppf(alpha / 2.0, successes, n - successes + 1))
    )
    upper = (
        1.0
        if successes == n
        else float(
            scipy_stats.beta.ppf(1.0 - alpha / 2.0, successes + 1, n - successes)
        )
    )
    return [lower, upper]


def _classification_metrics_at_threshold(
    labels: Any, probs: Any, threshold: float
) -> Dict[str, Any]:
    """M §15.6 metric block at ``p >= threshold`` with the shared contract keys.

    This is the train-set counterpart of stage 2's ``binary_classification_metrics``
    (which stage 2 extended with the same cells while this ticket ran); it is kept
    private here so the train-series record shape (`tau` instead of `threshold`, all
    `None` for n=0) is fixed and can be swapped for the shared helpers later.
    Every undefined cell is `None` (never 0 and never NaN): an empty input, a
    single-class cohort (no AUROC/AUPRC), or a zero confusion-matrix denominator.
    Values are not rounded. ``sensitivity_ci``/``specificity_ci`` are two-sided exact
    Clopper-Pearson at 95% (M §15.6.1 checks both for Train).
    """
    y_true = np.asarray(labels).reshape(-1).astype(int)
    probabilities = np.asarray(probs, dtype=np.float64).reshape(-1)
    if y_true.shape != probabilities.shape:
        raise ValueError(
            f"labels and probs must have the same length, got {y_true.size} and "
            f"{probabilities.size}"
        )
    if y_true.size and not np.isin(y_true, (0, 1)).all():
        raise ValueError("labels must be binary {0, 1}")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    tau = float(threshold)
    if not np.isfinite(tau):
        raise ValueError(f"threshold must be finite, got {threshold!r}")

    n = int(y_true.size)
    if n == 0:
        return {
            "auc": None,
            "auprc": None,
            "prevalence": None,
            "sensitivity": None,
            "sensitivity_ci": None,
            "specificity": None,
            "specificity_ci": None,
            "tp": None,
            "fp": None,
            "fn": None,
            "tn": None,
            "ppv": None,
            "npv": None,
            "acc": None,
            "f1": None,
            "mcc": None,
            "balanced_acc": None,
            "brier": None,
            "brier_reference": None,
            "acc_always_negative": None,
            "n": 0,
            "n_pos": 0,
            "n_neg": 0,
            "non_finite_probs": 0,
            "tau": tau,
        }

    n_pos = int(np.count_nonzero(y_true == 1))
    n_neg = n - n_pos
    decision = probabilities >= tau
    tp = int(np.count_nonzero(decision & (y_true == 1)))
    fp = int(np.count_nonzero(decision & (y_true == 0)))
    fn = int(np.count_nonzero(~decision & (y_true == 1)))
    tn = int(np.count_nonzero(~decision & (y_true == 0)))
    sensitivity = _ratio_or_none(tp, tp + fn)
    specificity = _ratio_or_none(tn, tn + fp)
    balanced_acc = (
        None
        if sensitivity is None or specificity is None
        else (sensitivity + specificity) / 2.0
    )
    mcc_denominator = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (
        None
        if mcc_denominator == 0.0
        else (tp * tn - fp * fn) / float(np.sqrt(mcc_denominator))
    )
    both_classes = n_pos > 0 and n_neg > 0
    prevalence = float(n_pos) / float(n)
    brier = float(np.mean((probabilities - y_true.astype(np.float64)) ** 2))
    return {
        "auc": float(roc_auc_score(y_true, probabilities)) if both_classes else None,
        "auprc": (
            float(average_precision_score(y_true, probabilities))
            if both_classes
            else None
        ),
        "prevalence": prevalence,
        "sensitivity": sensitivity,
        "sensitivity_ci": _clopper_pearson(tp, tp + fn),
        "specificity": specificity,
        "specificity_ci": _clopper_pearson(tn, tn + fp),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "ppv": _ratio_or_none(tp, tp + fp),
        "npv": _ratio_or_none(tn, tn + fn),
        "acc": _ratio_or_none(tp + tn, n),
        "f1": _ratio_or_none(2 * tp, 2 * tp + fp + fn),
        "mcc": mcc,
        "balanced_acc": balanced_acc,
        "brier": brier,
        "brier_reference": prevalence * (1.0 - prevalence),
        "acc_always_negative": _ratio_or_none(n_neg, n),
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "non_finite_probs": 0,
        "tau": tau,
    }


def classification_metric_blocks(
    labels: Any, probs: Any, thresholds: Sequence[float]
) -> List[Dict[str, Any]]:
    """Metric blocks for a diagnostic pass, tolerating a diverged run.

    A diverged run can produce non-finite probabilities. Because the train
    diagnostics are not used for selection, that must never abort training (the old
    path let EarlyStopping handle the NaN `val/loss`); such an entry records
    `non_finite_probs` and leaves every metric `None` instead of raising.
    """
    label_array = np.asarray(labels).reshape(-1)
    prob_array = np.asarray(probs, dtype=np.float64).reshape(-1)
    if label_array.shape != prob_array.shape:
        raise ValueError(
            f"labels and probs must have the same length, got {label_array.size} and "
            f"{prob_array.size}"
        )
    finite = np.isfinite(prob_array)
    if not finite.all():
        n = int(label_array.size)
        n_pos = int(np.count_nonzero(label_array == 1))
        n_non_finite = int(np.count_nonzero(~finite))
        blocks: List[Dict[str, Any]] = []
        for threshold in thresholds:
            block = _classification_metrics_at_threshold([], [], float(threshold))
            block["n"] = n
            block["n_pos"] = n_pos
            block["n_neg"] = n - n_pos
            block["non_finite_probs"] = n_non_finite
            blocks.append(block)
        return blocks
    return [
        _classification_metrics_at_threshold(
            label_array, prob_array, float(threshold)
        )
        for threshold in thresholds
    ]


def train_prediction_rows(
    image_ids: Any,
    labels: Any,
    probs: Any,
    *,
    fold: Optional[int] = None,
    checkpoint: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Per-image rows for the M §15.6.3 Train record in its locked column order.

    ``fold``/``checkpoint`` are copied into every row; both stay ``None`` when a
    single model has no fold identity. A non-finite probability is preserved as NaN,
    never replaced with a fabricated number.
    """
    identifiers = list(image_ids)
    label_array = np.asarray(labels).reshape(-1)
    prob_array = np.asarray(probs, dtype=np.float64).reshape(-1)
    if len(identifiers) != label_array.size or len(identifiers) != prob_array.size:
        raise ValueError(
            f"{len(identifiers)} image ids for {label_array.size} labels and "
            f"{prob_array.size} probabilities"
        )
    return [
        {
            "image_id": str(image_id),
            "label": int(label),
            "prob": float(prob),
            "fold": None if fold is None else int(fold),
            "checkpoint": None if checkpoint is None else str(checkpoint),
        }
        for image_id, label, prob in zip(identifiers, label_array, prob_array)
    ]


def _is_bias_or_norm(net: nn.Module, name: str) -> bool:
    """True when the parameter is a bias or belongs to a BatchNorm module."""
    if name == "bias" or name.endswith(".bias"):
        return True
    parent_name = name.rsplit(".", 1)[0] if "." in name else ""
    try:
        parent = net.get_submodule(parent_name) if parent_name else net
    except AttributeError:
        return False
    return isinstance(parent, _BatchNorm)


class PTXClassifier(pl.LightningModule):
    """Single-logit classifier built from a ``Recipe`` dict."""

    def __init__(
        self,
        recipe: Dict[str, Any],
        pos_weight: float,
        pretrained: bool = True,
        schedule_horizon: Optional[int] = None,
        cost_sink: Optional[List[Dict[str, Any]]] = None,
        train_eval_dataset: Optional[Any] = None,
        train_eval_indices: Optional[Sequence[int]] = None,
        train_log_sink: Optional[List[Dict[str, Any]]] = None,
    ):
        super().__init__()
        self.save_hyperparameters(
            ignore=[
                "cost_sink",
                "train_eval_dataset",
                "train_eval_indices",
                "train_log_sink",
            ]
        )

        self.recipe = recipe
        self.img_size = int(recipe["img_size"])
        self.schedule_horizon = (
            int(schedule_horizon)
            if schedule_horizon is not None
            else int(recipe["schedule"]["horizon_epochs"])
        )
        self.net = build_net(
            recipe["backbone"],
            recipe["timm_name"],
            recipe["head"],
            self.img_size,
            pretrained=bool(pretrained),
        )

        loss_name = str(recipe["loss"])
        effective = 1.0 if loss_name == "unweighted_bce" else float(pos_weight)
        self.register_buffer("pos_weight", torch.tensor(effective, dtype=torch.float32))
        self._criterion = make_loss(loss_name, self.pos_weight)
        self.effective_pos_weight = float(self._criterion.effective_pos_weight)

        bn_mode = str(recipe["train"]["bn_mode"])
        if bn_mode not in BN_MODES:
            raise ValueError(f"unknown bn_mode {bn_mode!r}; expected one of {BN_MODES}")
        self._bn_mode = bn_mode

        self._cost_sink = cost_sink
        self._mixstyle_handles: List[RemovableHandle] = []
        self._train_start: Optional[float] = None
        self._train_images_seen = 0
        self._last_ema_step: Optional[int] = None
        self.val_preds: List[torch.Tensor] = []
        self.val_labels: List[torch.Tensor] = []

        # M §15.6.2: train-set diagnostics only. `train_eval_dataset` must be the
        # same split built without augmentation; the per-epoch series is appended to
        # `train_log_sink` (the run record), never used for selection or early stop.
        train_log_cfg = dict(TRAIN_LOG_DEFAULTS)
        configured_log = recipe.get("train_log") or {}
        for key in ("threshold", "every_n_epochs"):
            if key in configured_log:
                train_log_cfg[key] = configured_log[key]
        self.train_log_threshold = float(train_log_cfg["threshold"])
        self.train_log_every_n_epochs = int(train_log_cfg["every_n_epochs"])
        if self.train_log_every_n_epochs < 1:
            raise ValueError("train_log.every_n_epochs must be >= 1")
        self._train_eval_dataset = train_eval_dataset
        self._train_eval_indices = (
            [int(index) for index in train_eval_indices]
            if train_eval_indices is not None
            else None
        )
        self._train_eval_indices_explicit = train_eval_indices is not None
        self._train_log_sink = train_log_sink
        self._train_eval_seconds = 0.0

        # EMA copy first (protocol §13.4.4): the deepcopy must not carry MixStyle
        # hooks, and `install_mixstyle` only ever touches `self.net`.
        ema_module: Optional[EmaWeights] = None
        if bool(recipe["ema_enabled"]):
            ema_cfg = recipe["ema"]
            if int(ema_cfg["update_every_steps"]) < 1:
                raise ValueError(
                    "ema.update_every_steps must be >= 1, got "
                    f"{ema_cfg['update_every_steps']!r}"
                )
            ema_module = EmaWeights(
                self.net,
                decay=float(ema_cfg["decay"]),
                buffers=str(ema_cfg["buffers"]),
            )
        self.ema = ema_module

        if bool(recipe["mixstyle_enabled"]):
            layers = recipe["mixstyle"]["layers"][recipe["backbone"]]
            self._mixstyle_handles = install_mixstyle(
                self.net, layers, recipe["mixstyle"]
            )

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not self.training
            and self.ema is not None
            and str(self.recipe["ema"]["eval_weights"]) == "ema"
        ):
            return self.ema.module(x)
        return self.net(x)

    def train(self, mode: bool = True) -> "PTXClassifier":
        super().train(mode)
        if self.ema is not None:
            self.ema.eval()
        if mode and self._bn_mode == "frozen":
            for module in self.net.modules():
                if isinstance(module, _BatchNorm):
                    module.eval()
        return self

    # ------------------------------------------------------------------- steps
    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        logits = self(batch["data"]).reshape(-1)
        loss = self._criterion(logits, batch["label"])
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        logits = self(batch["data"]).reshape(-1)
        loss = self._criterion(logits, batch["label"])
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.val_preds.append(torch.sigmoid(logits).detach().cpu())
        self.val_labels.append(batch["label"].detach().reshape(-1).cpu())
        return loss

    def on_validation_epoch_start(self) -> None:
        if self.ema is not None and str(self.recipe["ema"]["buffers"]) == "recompute":
            train_loader = self.trainer.train_dataloader
            if train_loader is not None:
                self.ema.recompute_bn(train_loader, device=self.device)

    def on_validation_epoch_end(self) -> None:
        if not self.val_preds:
            return
        preds = torch.cat(self.val_preds).numpy()
        labels = torch.cat(self.val_labels).numpy()
        self.val_preds.clear()
        self.val_labels.clear()
        try:
            auc = float(roc_auc_score(labels, preds))
        except ValueError:
            auc = float("nan")
        self.log("val/auc", auc, on_step=False, on_epoch=True, prog_bar=True)

    # -------------------------------------------------------------- train log
    def _train_eval_loader(
        self,
        indices: Optional[Sequence[int]] = None,
        require_ids: bool = True,
    ) -> DataLoader:
        """Augmentation-free loader over this fold's train indices (M §15.6.2)."""
        dataset = self._train_eval_dataset
        if dataset is None:
            raise RuntimeError(
                "train evaluation needs the augmentation-free train-split dataset"
            )
        if indices is not None:
            indices = [int(index) for index in indices]
        else:
            indices = self._train_eval_indices
        if indices is None:
            try:
                trainer = self.trainer
            except RuntimeError:  # direct diagnostic call outside a Trainer
                trainer = None
            train_loader = getattr(trainer, "train_dataloader", None)
            train_dataset = getattr(train_loader, "dataset", None)
            subset_indices = getattr(train_dataset, "indices", None)
            indices = (
                [int(index) for index in subset_indices]
                if subset_indices is not None
                else list(range(len(dataset)))
            )
        return DataLoader(
            Subset(dataset, list(indices)),
            batch_size=int(self.recipe["train"]["batch_size"]),
            shuffle=False,
            num_workers=int(self.recipe["train"]["num_workers"]),
            collate_fn=(
                partial(_train_eval_collate, require_ids=True)
                if require_ids
                else classification_collate
            ),
            # A private generator keeps DataLoader worker seeding off the global RNG.
            generator=torch.Generator().manual_seed(0),
        )

    def _collect_train_predictions(
        self,
        indices: Optional[Sequence[int]] = None,
        require_ids: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One eval-mode pass returning ``(image_ids, labels, probs)``.

        The pass is diagnostic, so it must not perturb the training trajectory: the
        loader never shuffles, its RNG is private, the model's mode is restored and
        both torch and CUDA RNG states are saved and put back around it. The pass runs
        under the trainer's precision context so a mixed-precision run is scored on
        the same footing as validation. IDs come from the batch contract and are
        required: an unkeyed prediction row is never written.
        """
        loader = self._train_eval_loader(indices, require_ids=require_ids)
        device = self.device
        was_training = self.training
        cpu_rng = torch.get_rng_state()
        cuda_rng = (
            torch.cuda.get_rng_state_all() if device.type == "cuda" else None
        )
        try:
            trainer = self.trainer
        except RuntimeError:  # not attached (direct diagnostic call in a unit test)
            trainer = None
        precision_plugin = getattr(trainer, "precision_plugin", None)
        precision_context = (
            precision_plugin.forward_context()
            if precision_plugin is not None
            else nullcontext()
        )
        probs: List[torch.Tensor] = []
        labels: List[torch.Tensor] = []
        image_ids: List[str] = []
        try:
            self.eval()
            with precision_context:
                with torch.no_grad():
                    for batch in loader:
                        logits = self(batch["data"].to(device)).reshape(-1)
                        probs.append(torch.sigmoid(logits).detach().cpu())
                        labels.append(batch["label"].detach().reshape(-1).cpu())
                        if require_ids:
                            image_ids.extend(str(value) for value in batch["pid"])
        finally:
            self.train(was_training)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
        if not probs:
            return (
                np.empty(0, dtype=object),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
            )
        ids = (
            np.asarray(image_ids, dtype=object)
            if require_ids
            else np.empty(0, dtype=object)
        )
        label_array = torch.cat(labels).numpy()
        prob_array = torch.cat(probs).numpy()
        if require_ids and (
            ids.size != label_array.size or ids.size != prob_array.size
        ):
            raise RuntimeError(
                f"train diagnostic collected {ids.size} ids for "
                f"{label_array.size} labels and {prob_array.size} probabilities"
            )
        if require_ids and len(set(image_ids)) != len(image_ids):
            raise RuntimeError(
                "train diagnostic collected a duplicate image_id; per-image rows "
                "must be uniquely keyed"
            )
        return ids, label_array, prob_array

    def collect_train_predictions(
        self, indices: Optional[Sequence[int]] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Public one-pass ``(image_ids, labels, probs)`` with the diagnostic timer.

        ``indices`` selects the augmentation-free dataset rows; it is how a stage-2
        fold callback passes its exact ``train_idx`` without mutating the module.
        """
        started = time.monotonic()
        try:
            return self._collect_train_predictions(indices)
        finally:
            self._train_eval_seconds += time.monotonic() - started

    def evaluate_train(self, thresholds: Sequence[float]) -> List[Dict[str, Any]]:
        """Train-set metric blocks, one per threshold, from a single eval pass.

        The single timer here spans the whole diagnostic operation -- data pass plus
        metric computation -- and is excluded from `train_seconds` (P §11.3). Timing
        only the data pass would leave the AUROC/AP/interval math in the cost.
        """
        started = time.monotonic()
        try:
            _, labels, probs = self._collect_train_predictions(require_ids=False)
            return classification_metric_blocks(labels, probs, thresholds)
        finally:
            self._train_eval_seconds += time.monotonic() - started

    def diagnose_train(
        self,
        thresholds: Sequence[float],
        *,
        fold: Optional[int] = None,
        checkpoint: Optional[str] = None,
        indices: Optional[Sequence[int]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Metric blocks plus per-image rows from one eval-mode train pass.

        Used for the best-checkpoint train scores and the M §15.6.3 per-image
        ``trainpred`` record. ``fold`` and ``checkpoint`` are copied into every row;
        both stay ``None`` when a single model has no fold identity. ``indices``
        overrides the fold-train rows for a stage-2 ``fold_diagnostic`` callback.
        """
        started = time.monotonic()
        try:
            ids, labels, probs = self._collect_train_predictions(indices)
            blocks = classification_metric_blocks(labels, probs, thresholds)
            rows = train_prediction_rows(
                ids, labels, probs, fold=fold, checkpoint=checkpoint
            )
            return blocks, rows
        finally:
            self._train_eval_seconds += time.monotonic() - started

    def on_train_epoch_end(self) -> None:
        if self._train_eval_dataset is None or self._train_log_sink is None:
            return
        epoch = int(self.trainer.current_epoch) + 1
        if epoch % self.train_log_every_n_epochs != 0:
            return
        metrics = self.evaluate_train([self.train_log_threshold])[0]
        metrics["epoch"] = epoch
        self._train_log_sink.append(metrics)

    # --------------------------------------------------------------------- EMA
    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        # Exact training cost (P §11.3 / spec #9): every micro-batch contributes its
        # real image count, so a partial tail batch or an incomplete accumulation
        # window is never rounded up to `steps x batch`.
        if self._cost_sink is not None:
            self._train_images_seen += int(batch["data"].shape[0])
        if self.ema is None:
            return
        cfg = self.recipe["ema"]
        step = int(self.trainer.global_step)
        # One update per optimizer step: with gradient accumulation `global_step` stays
        # put across micro-batches (and is 0 before the first optimizer step), and
        # averaging each micro-batch would shrink the window.
        if step == 0 or step == self._last_ema_step:
            return
        if step % int(cfg["update_every_steps"]) == 0 and step >= int(cfg["start_step"]):
            self.ema.update(self.net)
            self._last_ema_step = step

    def on_train_start(self) -> None:
        self._train_start = time.monotonic()
        self._train_eval_seconds = 0.0
        self._train_images_seen = 0
        # Stage 2 hands each fold a `Subset(dataset, train_idx)`; capture its indices
        # while the trainer is attached so a best-checkpoint diagnostic after `fit`
        # scores the same fold-train split instead of the whole evaluation dataset.
        if self._train_eval_dataset is not None and not self._train_eval_indices_explicit:
            train_dataset = getattr(
                getattr(self.trainer, "train_dataloader", None), "dataset", None
            )
            subset_indices = getattr(train_dataset, "indices", None)
            self._train_eval_indices = (
                [int(index) for index in subset_indices]
                if subset_indices is not None
                else None
            )
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def on_train_end(self) -> None:
        # `buffers: recompute` otherwise only runs at validation start, which the FD run
        # (limit_val_batches=0) never reaches; the final EMA weights need their own stats.
        if self.ema is not None and str(self.recipe["ema"]["buffers"]) == "recompute":
            train_loader = self.trainer.train_dataloader
            if train_loader is None:
                raise RuntimeError("buffers=recompute needs the training dataloader")
            self.ema.recompute_bn(train_loader, device=self.device)
        if self._cost_sink is None:
            return
        n_trainable = sum(
            p.numel() for p in self.net.parameters() if p.requires_grad
        )
        elapsed = (
            float(time.monotonic() - self._train_start)
            if self._train_start is not None
            else 0.0
        )
        # Diagnostic train-eval passes are not training cost (P §11.3).
        train_seconds = max(0.0, elapsed - self._train_eval_seconds)
        self._cost_sink.append(
            {
                "optimizer_steps": int(self.trainer.global_step),
                "train_images": int(self._train_images_seen),
                "n_trainable_params": int(n_trainable),
                "train_seconds": train_seconds,
                "ema_updates": int(self.ema.n_updates) if self.ema is not None else 0,
                "peak_memory_bytes": (
                    int(torch.cuda.max_memory_allocated(self.device))
                    if self.device.type == "cuda"
                    else None
                ),
            }
        )

    # --------------------------------------------------------------- optimizer
    def _parameter_groups(self, weight_decay: float) -> List[Dict[str, Any]]:
        scope = str(self.recipe["optim"]["weight_decay_scope"])
        if scope == "all":
            return [{"params": [p for p in self.net.parameters() if p.requires_grad]}]
        if scope != "no_bias_norm":
            raise ValueError(
                f"unknown weight_decay_scope {scope!r}; expected 'all' or 'no_bias_norm'"
            )
        decay, no_decay = [], []
        for name, param in self.net.named_parameters():
            if not param.requires_grad:
                continue
            (no_decay if _is_bias_or_norm(self.net, name) else decay).append(param)
        return [
            {"params": decay, "weight_decay": float(weight_decay)},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def configure_optimizers(self) -> Dict[str, Any]:
        optim_cfg = self.recipe["optim"]
        if str(optim_cfg["name"]) != "adamw":
            raise ValueError(f"unknown optimizer {optim_cfg['name']!r}; expected 'adamw'")
        schedule_cfg = self.recipe["schedule"]
        if str(schedule_cfg["name"]) != "cosine_epoch":
            raise ValueError(
                f"unknown schedule {schedule_cfg['name']!r}; expected 'cosine_epoch'"
            )

        weight_decay = float(optim_cfg["weight_decay"])
        optimizer = torch.optim.AdamW(
            self._parameter_groups(weight_decay),
            lr=float(optim_cfg["lr"]),
            betas=tuple(float(beta) for beta in optim_cfg["betas"]),
            eps=float(optim_cfg["eps"]),
            weight_decay=weight_decay,
        )
        lr_lambda = cosine_epoch_lambda(
            self.schedule_horizon,
            int(schedule_cfg["warmup_epochs"]),
            float(schedule_cfg["min_lr_ratio"]),
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }

    # -------------------------------------------------------------------- export
    def export_inference_net(self) -> InferenceNet:
        """Weights-only copy for prediction and XAI (EMA weights when enabled)."""
        use_ema = (
            self.ema is not None
            and str(self.recipe["ema"]["eval_weights"]) == "ema"
        )
        source = self.ema.module if use_ema else self.net
        net = copy.deepcopy(source)
        # The EMA copy is frozen during training; the export is a separate copy and
        # gradient-based XAI (G0/HiResCAM/LayerCAM, sanity) needs dz/dA through it.
        net.requires_grad_(True)
        for module in net.modules():
            module._forward_hooks.clear()
        net.eval()
        return net
