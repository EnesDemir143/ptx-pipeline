"""§6 cams: raw/vis maps, the HiResCAM identity, fusion, divergence, library parity."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ptx3.model.heads import build_net
from ptx3.xai.cams import (
    CamResult,
    classify_divergence,
    divergence,
    divergence_summary,
    g0,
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


def test_divergence_pearson_per_image(net, batch):
    result = hirescam(net, batch)
    identical = divergence(result.raw, result.raw)
    assert np.isfinite(identical).all()
    np.testing.assert_allclose(identical, 1.0, atol=1e-12)
    # relu(raw) is the compared map: an all-negative map becomes contrast-free -> NaN.
    zeros = np.zeros_like(result.raw)
    values = divergence(zeros, result.raw)
    assert values.dtype == np.float64
    assert np.isnan(values).all()
    with pytest.raises(ValueError):
        divergence(result.raw, result.raw[:, :2, :2])


def test_divergence_applies_relu_and_matches_hand_pearson():
    a = np.array([[[1.0, 2.0], [3.0, 4.0]]])
    b = np.array([[[1.0, 3.0], [2.0, 4.0]]])
    # centered a = [-1.5, -0.5, 0.5, 1.5], centered b = [-1.5, 0.5, -0.5, 1.5]:
    # dot = 4.0, sumsq = 5.0 each -> r = 0.8.
    np.testing.assert_allclose(divergence(a, b), [0.8], rtol=0, atol=1e-15)
    signed = np.array([[[-5.0, 3.0], [2.0, 4.0]]])
    np.testing.assert_array_equal(
        divergence(a, signed), divergence(a, np.maximum(signed, 0.0))
    )
    assert np.isnan(divergence(a, -np.abs(signed))[0])


def test_divergence_undefined_rule_scales_with_magnitude():
    partner = np.array([[[0.0, 1.0], [1.0, 2.0]]])
    # ptp 2e-6 > 1e-6 * max(1, max|m|) -> defined.
    tiny = np.array([[[0.0, 2.0e-6], [1.0e-6, 2.0e-6]]])
    assert np.isfinite(divergence(tiny, partner)[0])
    # ptp 1e-6 <= 1e-6 * 1 -> undefined.
    flat = np.array([[[0.0, 1.0e-6], [5.0e-7, 1.0e-6]]])
    assert np.isnan(divergence(flat, partner)[0])
    # Large offset: ptp 5e-4 <= 1e-6 * 1000 -> undefined even though ptp > 1e-6.
    offset = np.array([[[1000.0, 1000.0005], [1000.0002, 1000.0005]]])
    assert np.isnan(divergence(offset, partner)[0])
    # A constant map of any magnitude is undefined, and never reported as 0.0.
    constant = np.full((1, 2, 2), 2.0)
    assert np.isnan(divergence(constant, partner)[0])


def test_classify_divergence_labels():
    r = np.array([np.nan, 1.0, 1.0 - 5.0e-7, 1.0 - 1.0e-5, 0.5, -0.2])
    np.testing.assert_array_equal(
        classify_divergence(r),
        ["tanımsız", "özdeş", "özdeş", "farklı", "farklı", "farklı"],
    )
    np.testing.assert_array_equal(
        classify_divergence(np.array([0.9, 0.99])),
        ["farklı", "farklı"],
    )
    np.testing.assert_array_equal(
        classify_divergence(np.array([1.0 - 1.0e-3]), ident_tol=1.0e-2), ["özdeş"]
    )


def test_divergence_summary_hand_computed():
    values = np.array([1.0] * 7 + [0.5, 0.2, -0.3] + [np.nan] * 3)
    summary = divergence_summary(values)
    assert summary["n"] == 13
    assert summary["n_tanimsiz"] == 3
    assert summary["n_tanimli"] == 10
    assert summary["n_ozdes"] == 7
    assert summary["n_farkli"] == 3
    assert summary["f"] == 0.3
    # one-sided 95% Clopper-Pearson lower bound, k = 3, n = 10: beta.ppf(0.05, 3, 8).
    np.testing.assert_allclose(summary["f_lower"], 0.087264433914150327, rtol=1e-15)
    assert summary["median"] == 1.0
    np.testing.assert_allclose(summary["iqr"], [0.625, 1.0])
    np.testing.assert_allclose([summary["p5"], summary["p95"]], [-0.075, 1.0])
    assert summary["status"] == "uygulanabilir"


def test_divergence_summary_all_defined_as_farkli_gives_positive_bound():
    summary = divergence_summary(np.array([0.5, 0.4, 0.3]))
    assert summary["n_farkli"] == 3 and summary["f"] == 1.0
    # beta.ppf(0.05, 3, 1) = 0.05 ** (1 / 3).
    np.testing.assert_allclose(summary["f_lower"], 0.36840314986403871, rtol=1e-15)
    assert summary["status"] == "uygulanabilir"


def test_divergence_summary_all_identical_is_not_applicable():
    summary = divergence_summary(np.array([1.0, 1.0, 1.0]))
    assert (summary["n_ozdes"], summary["n_farkli"]) == (3, 0)
    assert summary["f"] == 0.0
    assert summary["f_lower"] == 0.0
    assert summary["status"] == "uygulanamaz"


def test_divergence_summary_without_defined_images():
    summary = divergence_summary(np.array([np.nan, np.nan]))
    assert summary["n"] == 2
    assert summary["n_tanimsiz"] == 2 and summary["n_tanimli"] == 0
    assert (summary["n_ozdes"], summary["n_farkli"]) == (0, 0)
    assert summary["f"] is None
    assert summary["f_lower"] == 0.0
    assert summary["iqr"] == [None, None]
    assert summary["median"] is None and summary["p5"] is None and summary["p95"] is None
    assert summary["status"] == "uygulanamaz"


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
