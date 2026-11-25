"""V1(d): MixStyle is identity in eval/p=0 and mixes batch statistics in train."""

import pytest
import torch
from torch import nn

from ptx3.model.mixstyle import MixStyle, install_mixstyle


class _TinyNet(nn.Module):
    """Minimal backbone holder so ``get_submodule("blocks.0")`` resolves."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.blocks = nn.ModuleList([nn.Identity(), nn.Identity()])

    def forward(self, x):
        return self.backbone.blocks[0](x)


def _batch(batch_size=8, channels=4, size=5):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(batch_size, channels, size, size, generator=generator)
    scale = torch.arange(1, batch_size + 1, dtype=torch.float32).reshape(-1, 1, 1, 1)
    return x * scale


def _train_output_changes(sample):
    mixstyle = MixStyle(p=1.0, alpha=0.1, eps=1e-6, mix="random")
    mixstyle.train()
    for seed in range(4):
        torch.manual_seed(seed)
        if not torch.equal(mixstyle(sample), sample):
            return True
    return False


def test_mixstyle_is_identity_in_eval_mode():
    sample = _batch()
    mixstyle = MixStyle(p=1.0)
    mixstyle.eval()
    for seed in range(3):
        torch.manual_seed(seed)
        assert torch.equal(mixstyle(sample), sample)


def test_mixstyle_changes_train_output_and_keeps_shape():
    sample = _batch()
    assert _train_output_changes(sample)
    mixstyle = MixStyle(p=1.0).train()
    torch.manual_seed(0)
    out = mixstyle(sample)
    assert out.shape == sample.shape
    assert out.dtype == sample.dtype


def test_mixstyle_p_zero_is_identity_in_train_mode():
    sample = _batch()
    assert torch.equal(MixStyle(p=0.0).train()(sample), sample)


def test_mixstyle_single_sample_is_unchanged():
    sample = _batch(batch_size=1)
    assert torch.equal(MixStyle(p=1.0).train()(sample), sample)


def test_install_mixstyle_is_active_only_while_training():
    sample = _batch()
    net = _TinyNet()
    net.train()
    handles = install_mixstyle(
        net, ["blocks.0"], {"p": 1.0, "alpha": 0.1, "eps": 1e-6, "mix": "random"}
    )
    try:
        changed = False
        for seed in range(4):
            torch.manual_seed(seed)
            if not torch.equal(net(sample), sample):
                changed = True
                break
        assert changed

        net.eval()
        for seed in range(3):
            torch.manual_seed(seed)
            assert torch.equal(net(sample), sample)
    finally:
        for handle in handles:
            handle.remove()

    net.train()
    assert torch.equal(net(sample), sample)


def test_install_mixstyle_rejects_unknown_layer():
    net = _TinyNet()
    with pytest.raises(KeyError):
        install_mixstyle(
            net, ["blocks.9"], {"p": 0.5, "alpha": 0.1, "eps": 1e-6, "mix": "random"}
        )


def test_mixstyle_rejects_unknown_mix_and_bad_rank():
    with pytest.raises(ValueError):
        MixStyle(mix="shuffle")
    with pytest.raises(ValueError):
        MixStyle(p=1.0).train()(torch.randn(4, 8))
