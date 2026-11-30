"""§6 sanity: randomisation order, cascading/independent re-init and the SSIM helpers."""

import numpy as np
import pytest
import torch

from ptx3.model.heads import build_net
from ptx3.xai.cams import g0
from ptx3.xai.sanity import (
    cascading_randomization,
    independent_randomization,
    randomization_order,
    random_pair_ssim,
    ssim_maps,
)

DRAELOS = {"type": "draelos", "conv_channels": 8, "conv_kernel": 2}


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    model = build_net("densenet121", "densenet121", DRAELOS, 128, pretrained=False)
    model.eval()
    return model


@pytest.fixture(scope="module")
def batch():
    generator = torch.Generator().manual_seed(0)
    return torch.rand(1, 1, 128, 128, generator=generator)


def test_densenet_randomization_order_is_top_down(net):
    names = [name for name, _module in randomization_order(net)]
    assert names[:2] == ["head.fc", "head.conv"]
    assert names[2] == "backbone.features.norm5"
    assert names[-1] == "backbone.features.conv0"
    assert names.index("backbone.features.denseblock4") < names.index(
        "backbone.features.denseblock1"
    )


def test_efficientnet_randomization_order_is_top_down():
    model = build_net(
        "efficientnet_b3", "efficientnet_b3.ra2_in1k", DRAELOS, 64, pretrained=False
    )
    names = [name for name, _module in randomization_order(model)]
    assert names[:2] == ["head.fc", "head.conv"]
    assert names[2] == "backbone.bn2"
    assert names[3] == "backbone.conv_head"
    assert names.index("backbone.blocks.6") < names.index("backbone.blocks.0")
    assert names[-1] == "backbone.conv_stem"


def test_cascading_randomization_degrades_the_map(net, batch):
    weight_before = net.head.fc.weight.detach().clone()
    order = randomization_order(net)[:2]
    values = cascading_randomization(
        net, batch, g0, order=order, seed=0, ssim_grid=64
    )
    assert len(values) == len(order)
    assert all(np.isfinite(values))
    assert values[0] < 1.0
    torch.testing.assert_close(net.head.fc.weight.detach(), weight_before)


def test_independent_randomization_degrades_the_map(net, batch):
    order = randomization_order(net)[:1]
    values = independent_randomization(
        net, batch, g0, order=order, seed=0, ssim_grid=64
    )
    assert len(values) == 1
    assert values[0] < 1.0


def test_random_pair_ssim_reference():
    rng = np.random.RandomState(0)
    maps = [rng.rand(32, 32).astype(np.float32) for _ in range(5)]
    assert random_pair_ssim([maps[0]] * 3, 4, seed=1) == pytest.approx(1.0, abs=1e-6)
    value = random_pair_ssim(maps, 6, seed=42)
    assert value < 1.0
    assert random_pair_ssim(maps, 6, seed=42) == value
    with pytest.raises(ValueError):
        random_pair_ssim(maps[:1], 2, seed=0)
    with pytest.raises(ValueError):
        random_pair_ssim(maps, 0, seed=0)


def test_random_pair_ssim_reads_only_sampled_pairs():
    """A lazy container (len + getitem only) is read twice per pair, with equal values."""

    class LazyMaps:
        def __init__(self, arrays):
            self._arrays = list(arrays)
            self.reads = 0

        def __len__(self):
            return len(self._arrays)

        def __getitem__(self, index):
            self.reads += 1
            return self._arrays[index]

        def __iter__(self):
            raise AssertionError("random_pair_ssim must not iterate the maps")

    rng = np.random.RandomState(0)
    arrays = [rng.rand(32, 32).astype(np.float32) for _ in range(7)]
    expected = random_pair_ssim(arrays, 5, seed=7)
    lazy = LazyMaps(arrays)
    assert random_pair_ssim(lazy, 5, seed=7) == expected
    assert lazy.reads <= 2 * 5


def test_ssim_of_a_map_with_itself_is_one():
    rng = np.random.RandomState(3)
    map_array = rng.rand(9, 9).astype(np.float32)
    assert ssim_maps(map_array, map_array, ssim_grid=64) == pytest.approx(1.0, abs=1e-6)


def test_sanity_needs_a_single_image_batch(net):
    two = torch.rand(2, 1, 128, 128)
    with pytest.raises(ValueError):
        independent_randomization(net, two, g0, order=[])
