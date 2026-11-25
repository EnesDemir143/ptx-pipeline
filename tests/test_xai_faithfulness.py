"""§6 faithfulness: deletion/insertion and ROAD on the input grid."""

import numpy as np
import pytest
import torch

from ptx3.xai.faithfulness import deletion_insertion, road_scores


class _ConstantLogitNet(torch.nn.Module):
    """Scores every image identically: every curve is flat at sigmoid(0)."""

    def forward(self, x):
        return torch.zeros(x.shape[0], 1)


class _QuadrantNet(torch.nn.Module):
    """Logit = 10 * mean of the top-left quadrant, so a CAM there is faithful."""

    def forward(self, x):
        height, width = x.shape[-2], x.shape[-1]
        quadrant = x[:, :, : height // 2, : width // 2]
        mean = quadrant.mean(dim=(1, 2, 3), keepdim=True)
        return 10.0 * mean.reshape(-1, 1)


def _batch():
    generator = torch.Generator().manual_seed(0)
    return torch.rand(2, 1, 32, 32, generator=generator)


def _cams():
    return np.random.RandomState(0).rand(2, 32, 32).astype(np.float32)


def _quadrant_cams():
    cams = np.zeros((2, 32, 32), dtype=np.float32)
    cams[:, :16, :16] = 1.0
    return cams


def test_constant_model_gives_flat_curves():
    result = deletion_insertion(_ConstantLogitNet(), _batch(), _cams(), steps=4)
    np.testing.assert_allclose(result["deletion_auc"], np.full(2, 0.5), atol=1e-6)
    np.testing.assert_allclose(result["insertion_auc"], np.full(2, 0.5), atol=1e-6)


def test_faithful_cam_lowers_deletion_and_raises_insertion():
    result = deletion_insertion(_QuadrantNet(), _batch(), _quadrant_cams(), steps=8)
    assert result["deletion_auc"].shape == (2,)
    assert result["insertion_auc"].shape == (2,)
    assert np.all(result["deletion_auc"] < result["insertion_auc"] - 0.05)


def test_mean_baseline_is_supported():
    result = deletion_insertion(
        _QuadrantNet(), _batch(), _quadrant_cams(), steps=4, baseline="mean"
    )
    assert np.isfinite(result["deletion_auc"]).all()
    assert np.isfinite(result["insertion_auc"]).all()
    with pytest.raises(ValueError):
        deletion_insertion(
            _QuadrantNet(), _batch(), _cams(), steps=4, baseline="blur"
        )


def test_argument_validation():
    with pytest.raises(ValueError):
        deletion_insertion(_QuadrantNet(), _batch(), _cams(), steps=0)
    with pytest.raises(ValueError):
        deletion_insertion(_QuadrantNet(), _batch(), _cams()[:, :16], steps=2)
    bad = _cams()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        deletion_insertion(_QuadrantNet(), _batch(), bad, steps=2)


def test_road_is_zero_for_a_constant_model():
    result = road_scores(_ConstantLogitNet(), _batch(), _cams(), [10.0, 50.0])
    assert result["road_morf"].shape == (2,)
    assert result["road_lerf"].shape == (2,)
    np.testing.assert_allclose(result["road_morf"], np.zeros(2), atol=1e-9)
    np.testing.assert_allclose(result["road_lerf"], np.zeros(2), atol=1e-9)
    with pytest.raises(ValueError):
        road_scores(_ConstantLogitNet(), _batch(), _cams(), [])
