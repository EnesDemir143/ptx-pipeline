"""Candidate losses for D01-D10 (protocol §8.4.2).

``weighted_focal`` carries no alpha term: the protocol's focal candidate is the
pos-weight-weighted focal loss with ``gamma = 2``.
"""

from typing import Callable, Union

import torch
import torch.nn.functional as F

PosWeight = Union[float, torch.Tensor]


def _pos_weight_tensor(pos_weight: PosWeight, logits: torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(pos_weight):
        if pos_weight.device != logits.device or pos_weight.dtype != logits.dtype:
            return pos_weight.to(device=logits.device, dtype=logits.dtype)
        return pos_weight
    return torch.as_tensor(float(pos_weight), dtype=logits.dtype, device=logits.device)


def weighted_bce(
    logits: torch.Tensor, targets: torch.Tensor, pos_weight: PosWeight
) -> torch.Tensor:
    """Mean BCE-with-logits where ``pos_weight`` scales the positive term."""
    return F.binary_cross_entropy_with_logits(
        logits,
        targets.float(),
        pos_weight=_pos_weight_tensor(pos_weight, logits),
    )


def weighted_focal(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: PosWeight,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Mean focal loss with a pos-weight-weighted positive term (no alpha)."""
    targets = targets.float()
    weight = _pos_weight_tensor(pos_weight, logits)
    prob = torch.sigmoid(logits)
    positive = (1.0 - prob).pow(float(gamma)) * F.softplus(-logits)
    negative = prob.pow(float(gamma)) * F.softplus(logits)
    return (weight * targets * positive + (1.0 - targets) * negative).mean()


def make_loss(
    name: str, pos_weight: PosWeight
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Build the loss callable for ``name``.

    ``unweighted_bce`` ignores the factory-provided weight; the effective value
    is exposed as ``fn.effective_pos_weight`` so run records can state it.
    """
    name = str(name)
    if name == "unweighted_bce":
        effective = 1.0
        weight: PosWeight = 1.0

        def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return weighted_bce(logits, targets, weight)

    elif name == "weighted_bce":
        effective = float(pos_weight)
        weight = pos_weight

        def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return weighted_bce(logits, targets, weight)

    elif name == "weighted_focal":
        effective = float(pos_weight)
        weight = pos_weight

        def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return weighted_focal(logits, targets, weight)

    else:
        raise ValueError(
            f"unknown loss {name!r}; expected 'weighted_bce', 'unweighted_bce' or "
            "'weighted_focal'"
        )

    loss_fn.effective_pos_weight = effective
    return loss_fn
