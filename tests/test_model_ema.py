"""V1(e): EMA weights, buffer policies, BN recompute and the FD decay rule."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ptx3.model.ema import EmaWeights, fd_decay


class _LinearNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        return self.fc(x)


class _BnNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4, bias=False)
        self.bn = nn.BatchNorm1d(4)

    def forward(self, x):
        return self.bn(self.fc(x))


def _bump(net, value):
    with torch.no_grad():
        net.fc.weight.add_(value)


def test_decay_zero_tracks_the_last_raw_weights():
    torch.manual_seed(0)
    net = _LinearNet()
    ema = EmaWeights(net, decay=0.0, buffers="ema")
    for step in range(3):
        _bump(net, 1.0 + step)
        ema.update(net)
    assert ema.n_updates == 3
    for averaged, raw in zip(ema.module.parameters(), net.parameters()):
        assert torch.equal(averaged, raw)


def test_ema_parameter_average_matches_the_recurrence():
    torch.manual_seed(0)
    net = _LinearNet()
    ema = EmaWeights(net, decay=0.5, buffers="ema")
    first = net.fc.weight.detach().clone()
    ema.update(net)
    _bump(net, 1.0)
    second = net.fc.weight.detach().clone()
    ema.update(net)
    expected = 0.5 * first + 0.5 * second
    assert torch.allclose(ema.module.fc.weight, expected)


def test_buffer_policy_ema_averages_running_statistics():
    torch.manual_seed(0)
    net = _BnNet()
    ema = EmaWeights(net, decay=0.5, buffers="ema")
    expected = None
    for scale in (1.0, 3.0, 5.0):
        net(torch.randn(8, 4) * scale)
        ema.update(net)
        current = net.bn.running_mean.detach().clone()
        expected = current if expected is None else 0.5 * expected + 0.5 * current
    assert torch.allclose(ema.module.bn.running_mean, expected, atol=1e-6)


def test_buffer_policy_copy_keeps_running_statistics_in_sync():
    torch.manual_seed(0)
    net = _BnNet()
    ema = EmaWeights(net, decay=0.5, buffers="copy")
    for scale in (1.0, 3.0):
        net(torch.randn(8, 4) * scale)
        ema.update(net)
        assert torch.equal(ema.module.bn.running_mean, net.bn.running_mean)


def test_buffer_policy_recompute_rebuilds_bn_from_the_loader():
    torch.manual_seed(0)
    net = _BnNet()
    ema = EmaWeights(net, decay=0.5, buffers="recompute")
    generator = torch.Generator().manual_seed(1)
    data = torch.randn(24, 4, generator=generator) * 7.0

    net(data[:8])
    ema.update(net)
    with torch.no_grad():
        ema.module.bn.running_mean.fill_(123.0)

    loader = DataLoader(TensorDataset(data), batch_size=8, shuffle=False)
    ema.recompute_bn(loader, device=None)

    with torch.no_grad():
        expected = net.fc(data).mean(dim=0)
    assert torch.allclose(ema.module.bn.running_mean, expected, atol=1e-5)
    assert ema.module.training is False


def test_recompute_bn_accepts_dict_batches():
    torch.manual_seed(0)
    net = _BnNet()
    ema = EmaWeights(net, decay=0.5, buffers="recompute")
    generator = torch.Generator().manual_seed(2)
    data = torch.randn(16, 4, generator=generator)

    class _DictLoader:
        def __iter__(self):
            for chunk in data.split(8):
                yield {"data": chunk, "label": torch.zeros(chunk.shape[0])}

    ema.recompute_bn(_DictLoader())
    with torch.no_grad():
        expected = net.fc(data).mean(dim=0)
    assert torch.allclose(ema.module.bn.running_mean, expected, atol=1e-5)


def test_averaged_copy_enters_the_state_dict():
    net = _LinearNet()
    ema = EmaWeights(net, decay=0.9, buffers="ema")
    keys = set(ema.state_dict())
    assert "module.fc.weight" in keys
    assert "n_averaged" in keys


def test_unknown_buffer_policy_is_rejected():
    with pytest.raises(ValueError):
        EmaWeights(_LinearNet(), decay=0.5, buffers="freeze")


def test_fd_decay_rules():
    assert fd_decay(0.998, "same", 961.0, 1201.0) == pytest.approx(0.998)
    assert fd_decay(0.5, "scale_by_steps", 100.0, 400.0) == pytest.approx(
        0.5 ** 0.25
    )
    assert fd_decay(0.5, "scale_by_steps", 200.0, 200.0) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        fd_decay(0.5, "scale_by_steps", 0.0, 10.0)
    with pytest.raises(ValueError):
        fd_decay(0.5, "unknown", 1.0, 1.0)
