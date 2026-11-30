"""§6 faithfulness: deletion/insertion and ROAD on the input grid."""

import numpy as np
import pytest
import torch

from pytorch_grad_cam.metrics.road import ROADMostRelevantFirst

from ptx3.xai.faithfulness import (
    deletion_insertion,
    road_noise_seed,
    road_scores,
)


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
    result = road_scores(
        _ConstantLogitNet(), _batch(), _cams(), [10.0, 50.0], 7, ["img-a", "img-b"]
    )
    assert result["road_morf"].shape == (2,)
    assert result["road_lerf"].shape == (2,)
    np.testing.assert_allclose(result["road_morf"], np.zeros(2), atol=1e-9)
    np.testing.assert_allclose(result["road_lerf"], np.zeros(2), atol=1e-9)
    with pytest.raises(ValueError):
        road_scores(
            _ConstantLogitNet(), _batch(), _cams(), [], 7, ["img-a", "img-b"]
        )
    with pytest.raises(ValueError):
        road_scores(_ConstantLogitNet(), _batch(), _cams(), [50.0], 7, ["img-a"])


class _MeanNet(torch.nn.Module):
    """Logit = 200 * (image mean - 0.5): centred, so the noise is not sigmoid-saturated."""

    def forward(self, x):
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        return 200.0 * (mean.reshape(-1, 1) - 0.5)


def _sigmoid_target(output):
    return torch.sigmoid(output).reshape(-1)[0]


def test_road_noise_seed_is_sha256_derived_and_stable():
    # Fixed values pin the derivation to SHA-256 material; Python's hash() would change
    # with PYTHONHASHSEED and fail these assertions.
    assert road_noise_seed(7, "img-00", 50.0) == 4662375744717652009
    assert road_noise_seed(7, "img-00", 10.0) == 4130635727856544762
    assert road_noise_seed(7, "img-00", 12.5) == 2964488324231816732
    assert road_noise_seed(7, "img-01", 50.0) == 3624339721025119311
    assert road_noise_seed(11, "cohort-00", 80.0) == 5806078982884921288
    # an integer image id is stringified, not hashed as an int
    assert road_noise_seed(7, 5, 50.0) == road_noise_seed(7, "5", 50.0)
    for value in (
        road_noise_seed(7, "img-00", 50.0),
        road_noise_seed(11, "cohort-00", 80.0),
    ):
        assert 0 <= value < 2**63
    distinct = {
        road_noise_seed(7, "img-00", 50.0),
        road_noise_seed(8, "img-00", 50.0),
        road_noise_seed(7, "img-01", 50.0),
        road_noise_seed(7, "img-00", 60.0),
    }
    assert len(distinct) == 4


def test_road_scores_repeat_exactly_for_the_same_seed():
    net = _MeanNet()
    x = _batch()
    cams = _cams()
    first = road_scores(net, x, cams, [10.0, 50.0], 7, ["img-a", "img-b"])
    second = road_scores(net, x, cams, [10.0, 50.0], 7, ["img-a", "img-b"])
    np.testing.assert_array_equal(first["road_morf"], second["road_morf"])
    np.testing.assert_array_equal(first["road_lerf"], second["road_lerf"])

    # The imputer's noise is real: two calls straight through grad-cam, which draws
    # from the global RNG, disagree on the same input.
    unseeded = [
        np.asarray(
            ROADMostRelevantFirst(percentile=50.0)(
                x, cams, [_sigmoid_target, _sigmoid_target], net
            ),
            dtype=np.float64,
        ).reshape(-1)
        for _ in range(2)
    ]
    assert not np.array_equal(unseeded[0], unseeded[1])


def test_road_scores_do_not_depend_on_image_order():
    net = _MeanNet()
    x = _batch()
    cams = _cams()
    forward = road_scores(net, x, cams, [20.0, 60.0], 3, ["img-a", "img-b"])
    backward = road_scores(
        net, torch.stack([x[1], x[0]]), np.stack([cams[1], cams[0]]),
        [20.0, 60.0], 3, ["img-b", "img-a"],
    )
    for key in ("road_morf", "road_lerf"):
        assert forward[key][0] == backward[key][1]
        assert forward[key][1] == backward[key][0]


def test_road_scores_restore_the_global_rng_state():
    torch.manual_seed(1234)
    before = torch.random.get_rng_state().clone()
    cuda_before = (
        [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else None
    )
    road_scores(_MeanNet(), _batch(), _cams(), [10.0, 50.0], 7, ["a", "b"])
    assert torch.equal(torch.random.get_rng_state(), before)
    if cuda_before is not None:
        after = torch.cuda.get_rng_state_all()
        assert len(after) == len(cuda_before)
        for expected, actual in zip(cuda_before, after):
            assert torch.equal(expected, actual)
