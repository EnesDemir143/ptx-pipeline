"""EMA weights and BatchNorm buffer policies (protocol §8.4.2 flag A, §13.4.4).

``EmaWeights`` wraps ``torch.optim.swa_utils.AveragedModel`` so the averaged copy
is an ordinary submodule: it enters the Lightning ``state_dict`` and stage-2's
``model.load_state_dict(torch.load(best)["state_dict"])`` restores it, after which
``model.eval()`` scores the EMA weights.
"""

from typing import Any, Iterable, Optional

import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn, update_bn

BUFFER_POLICIES = ("ema", "copy", "recompute")


class EmaWeights(AveragedModel):
    """Exponential moving average of a network's parameters and buffers."""

    def __init__(self, net: nn.Module, decay: float, buffers: str = "ema"):
        buffers = str(buffers)
        if buffers not in BUFFER_POLICIES:
            raise ValueError(
                f"unknown EMA buffer policy {buffers!r}; expected one of {BUFFER_POLICIES}"
            )
        super().__init__(
            net,
            multi_avg_fn=get_ema_multi_avg_fn(float(decay)),
            use_buffers=(buffers == "ema"),
        )
        self.buffers_mode = buffers
        self.n_updates = 0
        # The averaged copy is only ever evaluated: no gradients, eval-mode BN.
        self.module.requires_grad_(False)
        self.eval()

    def update(self, net: nn.Module) -> None:
        """Fold the current raw weights into the average and count the update."""
        super().update_parameters(net)
        self.n_updates += 1

    def recompute_bn(
        self, loader: Iterable[Any], device: Optional[torch.device] = None
    ) -> None:
        """Recompute BatchNorm statistics of the averaged copy (``buffers=recompute``)."""
        update_bn(_input_batches(loader), self.module, device=device)


def _input_batches(loader: Iterable[Any]) -> Iterable[torch.Tensor]:
    """Yield the image tensor of each batch (dict / tuple loaders included)."""
    for batch in loader:
        if isinstance(batch, dict):
            yield batch["data"]
        elif isinstance(batch, (list, tuple)):
            yield batch[0]
        else:
            yield batch


def fd_decay(
    decay: float, rule: str, steps_per_epoch_cv: float, steps_per_epoch_fd: float
) -> float:
    """Translate the CV EMA decay to the FD run (protocol §13.4.4 options a/b).

    ``same`` keeps the value; ``scale_by_steps`` rescales the effective window
    so it spans the same fraction of an epoch.
    """
    decay = float(decay)
    rule = str(rule)
    if rule == "same":
        return decay
    if rule == "scale_by_steps":
        cv_steps = float(steps_per_epoch_cv)
        fd_steps = float(steps_per_epoch_fd)
        if cv_steps <= 0.0 or fd_steps <= 0.0:
            raise ValueError(
                "fd_decay needs positive optimizer steps per epoch, got "
                f"cv={steps_per_epoch_cv!r} fd={steps_per_epoch_fd!r}"
            )
        return decay ** (cv_steps / fd_steps)
    raise ValueError(f"unknown fd_decay_rule {rule!r}; expected 'same' or 'scale_by_steps'")
