"""MixStyle (Zhou et al. 2021) applied with forward hooks, train mode only.

Protocol §8.4.2 candidate flag M. The hooks stay inert whenever the owning
network is in eval mode, so validation, checkpoint scoring and export see the
plain backbone.
"""

from typing import Any, Dict, List, Sequence

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle


class MixStyle(nn.Module):
    """Channel-wise statistic mixing between batch members.

    ``p`` is the probability of applying the mix at all, ``alpha`` sets the
    ``Beta(alpha, alpha)`` mixing coefficient and ``eps`` stabilises the
    standard deviation. Statistics are detached (no gradient through them).
    """

    def __init__(
        self,
        p: float = 0.5,
        alpha: float = 0.1,
        eps: float = 1e-6,
        mix: str = "random",
    ):
        super().__init__()
        if mix not in ("random", "crossdomain"):
            raise ValueError(f"unknown mixstyle mix {mix!r}; expected 'random' or 'crossdomain'")
        self.p = float(p)
        self.eps = float(eps)
        self.mix = str(mix)
        self._beta = torch.distributions.Beta(float(alpha), float(alpha))

    def _permutation(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.mix == "random":
            return torch.randperm(batch_size, device=device)
        # crossdomain: reverse the batch and shuffle each half (author's variant)
        perm = torch.arange(batch_size - 1, -1, -1, device=device)
        perm_b, perm_a = perm.chunk(2)
        perm_b = perm_b[torch.randperm(perm_b.shape[0], device=device)]
        perm_a = perm_a[torch.randperm(perm_a.shape[0], device=device)]
        return torch.cat([perm_b, perm_a], 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0:
            return x
        if x.dim() != 4:
            raise ValueError(f"MixStyle expects (B, C, H, W) features, got {tuple(x.shape)}")
        if torch.rand(()) > self.p:
            return x
        batch_size = x.size(0)
        if batch_size < 2:
            # No second style to mix with: mu_mix == mu and sig_mix == sig.
            return x

        mu = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), unbiased=False, keepdim=True)
        sig = (var + self.eps).sqrt()
        mu = mu.detach()
        sig = sig.detach()
        x_normed = (x - mu) / sig

        lam = self._beta.sample((batch_size, 1, 1, 1)).to(device=x.device, dtype=x.dtype)
        perm = self._permutation(batch_size, x.device)
        mu_mix = mu * lam + mu[perm] * (1.0 - lam)
        sig_mix = sig * lam + sig[perm] * (1.0 - lam)
        return x_normed * sig_mix + mu_mix


def install_mixstyle(
    net: nn.Module, layer_names: Sequence[str], cfg: Dict[str, Any]
) -> List[RemovableHandle]:
    """Register one MixStyle forward hook per backbone layer.

    Unknown layer names raise ``KeyError``. Hooks return the untouched output
    whenever ``net.training`` is false.
    """
    mixstyle = MixStyle(
        p=float(cfg["p"]),
        alpha=float(cfg["alpha"]),
        eps=float(cfg["eps"]),
        mix=str(cfg["mix"]),
    )
    handles: List[RemovableHandle] = []
    for name in layer_names:
        try:
            target = net.backbone.get_submodule(str(name))
        except AttributeError as error:
            raise KeyError(f"unknown mixstyle layer on backbone: {name!r}") from error

        def hook(module, inputs, output, _net=net, _mixstyle=mixstyle):
            if not _net.training:
                return output
            _mixstyle.train(True)
            return _mixstyle(output)

        handles.append(target.register_forward_hook(hook))
    return handles
