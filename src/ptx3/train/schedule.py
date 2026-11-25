"""Epoch-indexed cosine learning-rate schedule (protocol §8.4.1).

The schedule is validation-free (epoch count only) and pinned to
``horizon_epochs``; a shorter FD run reuses the CV horizon and therefore takes
the first ``E_FD`` values of the same curve.
"""

import math
from typing import Callable


def cosine_epoch_lambda(
    horizon: int, warmup: int = 0, min_lr_ratio: float = 0.0
) -> Callable[[int], float]:
    """Return ``lr_lambda(epoch)`` for ``LambdaLR``.

    Args:
        horizon: epoch count the cosine anneals over (``horizon_epochs``).
        warmup: linear warm-up epochs; 0 disables it.
        min_lr_ratio: floor as a fraction of the base learning rate.
    """
    horizon = int(horizon)
    warmup = int(warmup)
    min_lr_ratio = float(min_lr_ratio)
    if horizon < 1:
        raise ValueError(f"schedule horizon must be >= 1 epoch, got {horizon}")
    if warmup < 0 or warmup >= horizon:
        raise ValueError(
            f"warmup must satisfy 0 <= warmup < horizon, got warmup={warmup}, "
            f"horizon={horizon}"
        )
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")

    def lr_lambda(epoch: int) -> float:
        epoch = int(epoch)
        if warmup and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = float(epoch - warmup) / float(horizon - warmup)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    return lr_lambda
