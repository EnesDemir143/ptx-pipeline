"""Lightning module shared by every stage-3 candidate (protocol §7.2, §13.4).

Batch contract matches stage 2: ``{"data", "label", "pid"|"image_id"}``. The
module is used verbatim by stage-2's ``train_with_kfold``, which restores the
best ``val/loss`` checkpoint with ``load_state_dict`` and then calls
``model.eval(); model(batch["data"])`` -- the EMA copy therefore lives in the
state dict as a submodule and ``forward`` switches to it in eval mode.
"""

import copy
import time
from typing import Any, Dict, List, Optional

import pytorch_lightning as pl
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.hooks import RemovableHandle

from ptx3.model.ema import EmaWeights
from ptx3.model.heads import InferenceNet, build_net
from ptx3.model.losses import make_loss
from ptx3.model.mixstyle import install_mixstyle
from ptx3.train.schedule import cosine_epoch_lambda

BN_MODES = ("train", "frozen")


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
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["cost_sink"])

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
        self._last_ema_step: Optional[int] = None
        self.val_preds: List[torch.Tensor] = []
        self.val_labels: List[torch.Tensor] = []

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

    # --------------------------------------------------------------------- EMA
    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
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
        self._cost_sink.append(
            {
                "optimizer_steps": int(self.trainer.global_step),
                "n_trainable_params": int(n_trainable),
                "train_seconds": (
                    float(time.monotonic() - self._train_start)
                    if self._train_start is not None
                    else 0.0
                ),
                "ema_updates": int(self.ema.n_updates) if self.ema is not None else 0,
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
