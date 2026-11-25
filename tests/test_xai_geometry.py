"""§6 geometry: full_extent parity with stage 2 and the center_aligned cell centres."""

import numpy as np
import pytest

from sharpness_matters.ptx.utils.saliency_eval import resize_to_gt_grid

from ptx3.model.heads import build_net
from ptx3.xai.geometry import (
    center_aligned_resize,
    layer_stride_offset,
    to_gt_grid,
    to_input_grid,
)

DRAELOS = {"type": "draelos", "conv_channels": 8, "conv_kernel": 2}


@pytest.fixture(scope="module")
def net_128():
    model = build_net("densenet121", "densenet121", DRAELOS, 128, pretrained=False)
    model.eval()
    return model


@pytest.fixture(scope="module")
def net_512():
    model = build_net("densenet121", "densenet121", DRAELOS, 512, pretrained=False)
    model.eval()
    return model


def test_full_extent_is_stage2_resize():
    cam = np.random.RandomState(0).rand(15, 15).astype(np.float32)
    expected = resize_to_gt_grid(cam, (96, 96))
    got = to_gt_grid(cam, (96, 96), "full_extent")
    np.testing.assert_array_equal(got, expected)


def test_center_aligned_places_cell_centres_at_512():
    """Cell 0 of a 15x15 head map sits at input pixel 32 -> GT pixel 64 of 1024."""
    cam = np.zeros((15, 15), dtype=np.float32)
    cam[0, 0] = 1.0
    gt = to_gt_grid(
        cam, (1024, 1024), "center_aligned", img_size=512, stride=32.0, offset=32.0
    )
    assert gt.shape == (1024, 1024)
    # The cell centre (input px 32) falls between output pixels 63 and 64, so the delta is
    # split bilinearly: 0.9922 on each axis, 0.984 in 2-D.
    assert float(gt[64, 64]) > 0.98
    # Border padding repeats the edge cell outside the covered extent.
    assert float(gt[0, 0]) == pytest.approx(1.0, abs=1.0e-5)

    interior = np.zeros((15, 15), dtype=np.float32)
    interior[7, 7] = 1.0
    gt_interior = to_gt_grid(
        interior,
        (1024, 1024),
        "center_aligned",
        img_size=512,
        stride=32.0,
        offset=32.0,
    )
    # Cell 7 centre: 32 + 7 * 32 = 256 input px -> 512 on the 1024 GT grid (same split).
    assert float(gt_interior[512, 512]) > 0.98
    assert float(gt_interior[511, 511]) > 0.98
    assert float(gt_interior[470, 470]) < 0.2


def test_backbone_geometry_equals_full_extent(net_128):
    cam = np.random.RandomState(1).rand(8, 8).astype(np.float32)
    extent = to_gt_grid(cam, (128, 128), "full_extent")
    aligned = to_gt_grid(cam, (128, 128), "center_aligned", img_size=128)
    np.testing.assert_allclose(aligned, extent, atol=1.0e-5)


def test_constant_map_stays_constant():
    cam = np.full((8, 8), 0.3, dtype=np.float32)
    result = to_gt_grid(cam, (64, 64), "center_aligned", img_size=128)
    np.testing.assert_allclose(result, np.full((64, 64), 0.3), atol=1.0e-6)
    resized = center_aligned_resize(cam, (32, 32), 128, 16.0, 8.0)
    assert resized.shape == (32, 32)


def test_to_input_grid_moves_the_head_cell_to_the_input_grid():
    cam = np.zeros((15, 15), dtype=np.float32)
    cam[7, 7] = 1.0
    result = to_input_grid(
        cam, 512, "center_aligned", stride=32.0, offset=32.0
    )
    assert result.shape == (512, 512)
    # Cell 7 centre is input pixel 256; the half-pixel sampling splits it over 255/256
    # (0.984 per axis at 0.5 px from the centre -> 0.969 in 2-D).
    assert float(result[255, 255]) > 0.96
    assert float(result[256, 256]) > 0.96
    assert float(result[200, 200]) < 0.2


def test_unknown_rule_and_missing_img_size_raise():
    cam = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        to_gt_grid(cam, (8, 8), "stretched")
    with pytest.raises(ValueError):
        to_gt_grid(cam, (8, 8), "center_aligned")
    with pytest.raises(ValueError):
        center_aligned_resize(cam, (8, 8), 16, 0.0, 0.0)
    with pytest.raises(ValueError):
        center_aligned_resize(np.zeros((4, 4, 4), np.float32), (8, 8), 16, 4.0, 2.0)


def test_layer_stride_offset_matches_the_cell_geometry(net_512, net_128):
    assert layer_stride_offset(net_512, "head_conv", 512) == (32.0, 32.0)
    assert layer_stride_offset(net_128, "features.norm5", 128) == (32.0, 16.0)
    with pytest.raises(ValueError):
        layer_stride_offset(
            build_net("densenet121", "densenet121", {"type": "gap"}, 128, False),
            "head_conv",
            128,
        )
