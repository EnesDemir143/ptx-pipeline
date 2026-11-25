"""§6 cams: raw/vis maps, the HiResCAM identity, fusion, blur, divergence, library parity."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ptx3.model.heads import build_net
from ptx3.xai.cams import (
    CamResult,
    divergence,
    g0,
    g0_blur,
    hirescam,
    hirescam_identity,
    layercam,
    layercam_fusion,
    library_map,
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
    return torch.rand(2, 1, 128, 128, generator=generator)


def _upsample(map_array, size=128):
    tensor = torch.from_numpy(np.asarray(map_array, dtype=np.float32))[None, None]
    resized = F.interpolate(
        tensor, size=(size, size), mode="bilinear", align_corners=False
    )
    return resized[0, 0].numpy()


def test_g0_and_hirescam_stay_on_the_head_grid(net, batch):
    for result in (g0(net, batch), hirescam(net, batch)):
        assert isinstance(result, CamResult)
        assert result.grid == (3, 3)
        assert result.raw.shape == (2, 3, 3)
        assert result.vis.shape == (2, 3, 3)
        assert np.isfinite(result.raw).all()
        assert np.isfinite(result.vis).all()
        assert float(result.vis.min()) >= 0.0
        assert float(result.vis.max()) <= 1.0 + 1e-6


def test_g0_layer_argument(net, batch):
    result = g0(net, batch, layer="features.transition3.norm")
    assert result.grid == (8, 8)
    assert result.raw.shape == (2, 8, 8)


def test_hirescam_identity_holds_on_densenet(net, batch):
    result = hirescam_identity(net, batch, rtol=1.0e-4)
    assert result.ok
    assert result.sum_raw.shape == (2,)
    np.testing.assert_allclose(
        result.sum_raw, result.score_minus_bias, rtol=1.0e-5, atol=1.0e-6
    )


def test_hirescam_identity_holds_on_efficientnet(batch):
    torch.manual_seed(0)
    model = build_net(
        "efficientnet_b3", "efficientnet_b3.ra2_in1k", DRAELOS, 128, pretrained=False
    )
    assert hirescam_identity(model, batch, rtol=1.0e-4).ok


def test_hirescam_identity_rejects_the_gap_head():
    torch.manual_seed(0)
    model = build_net("densenet121", "densenet121", {"type": "gap"}, 128, False)
    with pytest.raises(ValueError):
        hirescam_identity(model, torch.rand(1, 1, 128, 128))


def test_layercam_returns_one_result_per_layer(net, batch):
    results = layercam(net, batch, ["features.norm5", "features.denseblock4"])
    assert [result.grid for result in results] == [(4, 4), (4, 4)]
    assert all(result.raw.shape == (2, 4, 4) for result in results)
    single = layercam(net, batch, "features.norm5")
    assert len(single) == 1
    with pytest.raises(ValueError):
        layercam(net, batch, [])


def test_layercam_fusion_is_tanh_of_the_per_image_max():
    zeros = np.zeros((2, 3, 3), dtype=np.float32)
    ones = np.ones((2, 3, 3), dtype=np.float32)
    np.testing.assert_array_equal(layercam_fusion([zeros, zeros]), zeros)
    expected = np.full((2, 3, 3), np.tanh(2.0), dtype=np.float32)
    np.testing.assert_allclose(layercam_fusion([zeros, ones]), expected, rtol=1e-6)
    with pytest.raises(ValueError):
        layercam_fusion([])
    with pytest.raises(ValueError):
        layercam_fusion([zeros, np.zeros((2, 4, 4), dtype=np.float32)])


def test_g0_blur_spreads_a_delta_and_keeps_a_constant(net):
    delta = np.zeros((1, 9, 9), dtype=np.float32)
    delta[0, 4, 4] = 1.0
    blurred = g0_blur(delta, 2.0)
    assert 0.0 < float(blurred[0, 4, 4]) < 1.0
    assert float(blurred.sum()) == pytest.approx(1.0, rel=1.0e-5)
    assert blurred[0, 0, 0] > 0.0
    constant = np.full((1, 8, 8), 0.3, dtype=np.float32)
    np.testing.assert_allclose(g0_blur(constant, 1.0), constant, atol=1.0e-6)
    np.testing.assert_array_equal(g0_blur(constant, 0.0), constant)
    with pytest.raises(ValueError):
        g0_blur(constant, -1.0)


def test_divergence_pearson_per_image(net, batch):
    result = hirescam(net, batch)
    np.testing.assert_allclose(divergence(result.raw, result.raw), 1.0, atol=1e-12)
    np.testing.assert_allclose(divergence(result.raw, -result.raw), -1.0, atol=1e-12)
    zeros = np.zeros_like(result.raw)
    np.testing.assert_array_equal(divergence(zeros, result.raw), np.zeros(2))
    with pytest.raises(ValueError):
        divergence(result.raw, result.raw[:, :2, :2])


def _correlation(own_map, library_map_2d):
    """Correlation of an own vis map with a library map, or ``None`` if both are flat.

    A ReLU'd CAM can be identically zero (a contrast-free map); the library then also
    returns a constant map after its min-max, and a correlation is undefined. Anything
    else must agree, since both are the same quantity up to the resize.
    """
    own_std = float(np.asarray(own_map).std())
    library_std = float(np.asarray(library_map_2d).std())
    if own_std == 0.0:
        assert library_std == 0.0
        return None
    assert library_std > 0.0
    return float(
        np.corrcoef(_upsample(own_map).ravel(), library_map_2d.ravel())[0, 1]
    )


def test_library_maps_agree_with_the_local_hooks(net, batch):
    layer = "features.transition3.norm"
    own = g0(net, batch, layer)
    library = library_map(net, batch, "gradcam", layer)
    assert library.shape == (2, 128, 128)
    assert float(library.min()) >= 0.0
    assert float(library.max()) <= 1.0 + 1e-6
    correlations = [
        _correlation(own.vis[index], library[index])
        for index in range(library.shape[0])
    ]

    own_h = hirescam(net, batch)
    library_h = library_map(net, batch, "hirescam")
    assert library_h.shape == (2, 128, 128)
    correlations.extend(
        _correlation(own_h.vis[index], library_h[index])
        for index in range(library_h.shape[0])
    )

    own_l = layercam(net, batch, "features.norm5")[0]
    library_l = library_map(net, batch, "layercam", "features.norm5")
    correlations.extend(
        _correlation(own_l.vis[index], library_l[index])
        for index in range(library_l.shape[0])
    )

    compared = [value for value in correlations if value is not None]
    assert compared, "no image carried a contrast-carrying CAM to compare"
    assert min(compared) > 0.999


def test_unknown_library_method_raises(net, batch):
    with pytest.raises(ValueError):
        library_map(net, batch, "scorecam")
