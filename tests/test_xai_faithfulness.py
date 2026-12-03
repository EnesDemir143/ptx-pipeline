"""§6 / A5 faithfulness: deletion/insertion, ROAD and the random-order control."""

import numpy as np
import pytest
import torch

from pytorch_grad_cam.metrics.road import ROADMostRelevantFirst

from ptx3.xai.faithfulness import (
    DEFAULT_DELETED_PERCENTS,
    FULL_CURVE_DELETED_PERCENTS,
    blur_canvas,
    deletion_insertion,
    kept_percentile,
    random_order_curve,
    random_order_road,
    road_noise_seed,
    road_removed_atoms,
    road_scores,
    road_tie_seed,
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


class _BlockNet(torch.nn.Module):
    """Logit = 20 * (mean of a fixed block - 0.5): reads one aligned region."""

    def __init__(self, rows=(8, 24), cols=(8, 24)):
        super().__init__()
        self.rows = rows
        self.cols = cols

    def forward(self, x):
        block = x[:, :, self.rows[0] : self.rows[1], self.cols[0] : self.cols[1]]
        mean = block.mean(dim=(1, 2, 3), keepdim=True)
        return 20.0 * (mean.reshape(-1, 1) - 0.5)


class _MeanNet(torch.nn.Module):
    """Logit = 200 * (image mean - 0.5): centred, so the noise is not sigmoid-saturated."""

    def forward(self, x):
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        return 200.0 * (mean.reshape(-1, 1) - 0.5)


def _batch():
    generator = torch.Generator().manual_seed(0)
    return torch.rand(2, 1, 32, 32, generator=generator)


def _cams():
    return np.random.RandomState(0).rand(2, 32, 32).astype(np.float32)


def _quadrant_cams():
    cams = np.zeros((2, 32, 32), dtype=np.float32)
    cams[:, :16, :16] = 1.0
    return cams


def _gradient_batch():
    """Left-to-right ramp repeated on both images: bright (right) atoms matter."""
    ramp = torch.linspace(0.0, 1.0, 32).view(1, 1, 1, 32)
    return ramp.expand(2, 1, 32, 32).contiguous()


# ------------------------------------------------------------------ deletion/insertion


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


def test_deletion_rejects_images_outside_the_unit_interval():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        deletion_insertion(_QuadrantNet(), 2.0 * _batch(), _cams(), steps=2)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        deletion_insertion(_QuadrantNet(), -_batch(), _cams(), steps=2)


def test_atom_grid_must_divide_the_image():
    with pytest.raises(ValueError, match="atoms"):
        deletion_insertion(_QuadrantNet(), _batch(), _cams(), steps=2, atom_px=7)
    with pytest.raises(ValueError, match="atoms"):
        road_scores(
            _MeanNet(), _batch(), _cams(), [50.0], 7, ["img-a", "img-b"], atom_px=7
        )


def test_insertion_starts_from_the_blurred_canvas():
    x = torch.zeros(1, 1, 64, 64)
    x[:, :, 8:24, 8:24] = 1.0
    net = _BlockNet()
    blurred = blur_canvas(x, sigma=6.0, kernel=25)
    with torch.no_grad():
        blurred_prob = float(torch.sigmoid(net(blurred)))
        zero_prob = float(torch.sigmoid(net(torch.zeros_like(x))))
        original_prob = float(torch.sigmoid(net(x)))
    assert blurred_prob > 10.0 * zero_prob  # the blur keeps the coarse content

    result = deletion_insertion(
        net,
        x,
        x.numpy()[:, 0],
        steps=4,
        atom_px=8,
        insertion_sigma=6.0,
        insertion_kernel=25,
        return_curves=True,
    )
    curve = result["insertion_curve"]
    assert curve.shape == (1, 5)
    np.testing.assert_allclose(result["curve_fractions"], np.linspace(0, 1, 5))
    assert curve[0, 0] == pytest.approx(blurred_prob, abs=1e-6)
    assert curve[0, -1] == pytest.approx(original_prob, abs=1e-6)
    # deletion still fills with the baseline, so its curve starts at the original prob
    assert result["deletion_curve"][0, 0] == pytest.approx(original_prob, abs=1e-6)


def test_curves_are_per_image_independent_for_a_multichannel_batch():
    # One-channel input: a (B, H, W) mask would broadcast to (B, B, H, W) inside
    # torch.where and mix each image's atom mask into the others' channels.
    class _StrictChannelNet(torch.nn.Module):
        def forward(self, x):
            if x.dim() != 4 or x.shape[1] != 1:
                raise ValueError(f"expected one channel, got {tuple(x.shape)}")
            block = x[:, :, 8:24, 8:24].mean(dim=(1, 2, 3), keepdim=True)
            return 20.0 * (block.reshape(-1, 1) - 0.5)

    net = _StrictChannelNet()
    generator = torch.Generator().manual_seed(4)
    x = torch.rand(2, 1, 32, 32, generator=generator)
    x[1] = 1.0 - x[1]
    cams = np.zeros((2, 32, 32), dtype=np.float32)
    cams[0, :16, :16] = 1.0
    cams[1, 16:, 16:] = 1.0
    batched = deletion_insertion(
        net, x, cams, steps=4, atom_px=8, insertion_sigma=3.0,
        insertion_kernel=9, return_curves=True,
    )
    for index in range(2):
        single = deletion_insertion(
            net, x[index : index + 1], cams[index : index + 1], steps=4, atom_px=8,
            insertion_sigma=3.0, insertion_kernel=9, return_curves=True,
        )
        np.testing.assert_array_equal(
            batched["deletion_curve"][index], single["deletion_curve"][0]
        )
        np.testing.assert_array_equal(
            batched["insertion_curve"][index], single["insertion_curve"][0]
        )
    random_batch = random_order_curve(
        net, x, steps=4, atom_px=8, repetitions=5, seed=1,
        image_ids=["a", "b"], return_curves=True,
    )
    random_single = random_order_curve(
        net, x[:1], steps=4, atom_px=8, repetitions=5, seed=1,
        image_ids=["a"], return_curves=True,
    )
    np.testing.assert_array_equal(
        random_batch["random_deletion_curve"][:, 0],
        random_single["random_deletion_curve"][:, 0],
    )
    np.testing.assert_array_equal(
        random_batch["random_insertion_curve"][:, 1],
        random_order_curve(
            net, x[1:2], steps=4, atom_px=8, repetitions=5, seed=1,
            image_ids=["b"], return_curves=True,
        )["random_insertion_curve"][:, 0],
    )


# ------------------------------------------------------------------------------- ROAD


def test_road_is_zero_for_a_constant_model():
    result = road_scores(
        _ConstantLogitNet(), _batch(), _cams(), [10.0, 50.0], 7, ["img-a", "img-b"],
        atom_px=8,  # the default 32 px atom is a single atom on this 32 px fixture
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


def test_road_tie_seed_is_sha256_derived_and_stable():
    assert road_tie_seed(7, "img-00", 50.0) == 8587353023221911991
    assert road_tie_seed(7, "img-00", 10.0) == 1228152078341928716
    assert road_tie_seed(7, "img-01", 50.0) == 5192387522007610792
    assert road_tie_seed(11, "cohort-00", 90.0) == 1657642164273673261
    assert road_tie_seed(7, 5, 50.0) == road_tie_seed(7, "5", 50.0)
    # the tie seed never collides with the imputation-noise seed of the same point
    assert road_tie_seed(7, "img-00", 50.0) != road_noise_seed(7, "img-00", 50.0)
    distinct = {
        road_tie_seed(7, "img-00", 50.0),
        road_tie_seed(8, "img-00", 50.0),
        road_tie_seed(7, "img-01", 50.0),
        road_tie_seed(7, "img-00", 60.0),
    }
    assert len(distinct) == 4


def test_kept_percentile_is_the_gradcam_kept_percentage():
    # grad-cam 1.5.4 keeps the values below its `percentile` argument; deleting 10 % of
    # the atoms therefore corresponds to passing 90 to ROAD.
    assert kept_percentile(10.0) == 90.0
    assert kept_percentile(50.0) == 50.0
    assert kept_percentile(90.0) == 10.0
    for bad in (0.0, 100.0, -5.0, 150.0):
        with pytest.raises(ValueError):
            kept_percentile(bad)


def test_road_deletes_more_atoms_when_the_deleted_percent_grows():
    # The image is a left-to-right ramp and so is the CAM, so MoRF removes the bright
    # right-hand atoms first and the image mean (the logit) falls monotonically.
    net = _MeanNet()
    x = _gradient_batch()
    cams = x.numpy()[:, 0]
    result = road_scores(
        net, x, cams, [10.0, 30.0, 50.0], 7, ["a", "b"],
        atom_px=8, return_curves=True, full_curve=False,
    )
    curve = result["road_morf_curve"]
    assert curve.shape == (3, 2)
    np.testing.assert_allclose(
        result["road_morf"], curve.mean(axis=0), atol=1e-12
    )
    # deleting more of the region the model uses lowers the probability further
    assert np.all(curve[0] < 0.0)
    assert np.all(np.abs(curve[0]) < np.abs(curve[1]))
    assert np.all(np.abs(curve[1]) < np.abs(curve[2]))
    # LeRF removes the dark left atoms first, so the probability rises instead
    least = result["road_lerf_curve"]
    assert np.all(least[0] > 0.0)
    assert np.all(least[0] < least[1])
    assert np.all(least[1] < least[2])
    assert np.all(curve[2] < least[2])


def test_road_primary_and_full_windows_are_reported():
    net = _MeanNet()
    x = _gradient_batch()
    cams = x.numpy()[:, 0]
    result = road_scores(
        net, x, cams, [90.0], 7, ["a", "b"], atom_px=8, return_curves=True
    )
    # requested curve keeps the caller's order (one point here)
    np.testing.assert_array_equal(result["road_deleted_percents"], [90.0])
    assert result["road_morf_curve"].shape == (1, 2)
    # the full window is the secondary robustness row: 9 points, 10..90
    np.testing.assert_array_equal(
        result["road_full_deleted_percents"],
        np.asarray(FULL_CURVE_DELETED_PERCENTS),
    )
    assert result["road_morf_full_curve"].shape == (9, 2)
    np.testing.assert_allclose(
        result["road_morf_full"],
        result["road_morf_full_curve"].mean(axis=0),
        atol=1e-12,
    )
    # the primary score is the AOPC over {10..50} %, not the single requested point
    primary_rows = result["road_morf_full_curve"][:5]
    np.testing.assert_allclose(
        result["road_morf_primary"], primary_rows.mean(axis=0), atol=1e-12
    )
    assert not np.allclose(result["road_morf"], result["road_morf_primary"])

    narrowed = road_scores(
        net, x, cams, [50.0], 7, ["a", "b"], atom_px=8, full_curve=False
    )
    assert "road_morf_full" not in narrowed
    assert "road_morf_primary" in narrowed
    # ``road_morf`` follows the requested window, ``road_morf_primary`` does not
    assert narrowed["road_morf"][0] != narrowed["road_morf_primary"][0]
    requested_primary = road_scores(
        net, x, cams, list(DEFAULT_DELETED_PERCENTS), 7, ["a", "b"],
        atom_px=8, full_curve=False,
    )
    np.testing.assert_allclose(
        requested_primary["road_morf"], requested_primary["road_morf_primary"]
    )


def test_road_default_window_is_the_primary_window():
    result = road_scores(
        _MeanNet(), _gradient_batch(), _gradient_batch().numpy()[:, 0],
        atom_px=8,
    )
    np.testing.assert_allclose(result["road_morf"], result["road_morf_primary"])
    assert "road_deleted_percents" not in result
    assert DEFAULT_DELETED_PERCENTS == (10.0, 20.0, 30.0, 40.0, 50.0)


def test_road_tie_jitter_is_method_independent():
    # Two methods with the same atom means but different within-atom detail must get the
    # same ranking: the map is aggregated to atoms before the jitter decides tie order.
    net = _BlockNet(rows=(8, 16), cols=(8, 16))
    generator = torch.Generator().manual_seed(1)
    x = torch.rand(2, 1, 32, 32, generator=generator)
    base = np.zeros((2, 32, 32), dtype=np.float32)
    base[:, 8:16, 8:16] = 1.0
    rng = np.random.RandomState(0)
    detailed = base.copy()
    for image in range(2):
        for row in range(4):
            for col in range(4):
                block = detailed[
                    image, row * 8 : (row + 1) * 8, col * 8 : (col + 1) * 8
                ]
                noise = rng.randn(8, 8).astype(np.float32)
                noise -= noise.mean()
                detailed[
                    image, row * 8 : (row + 1) * 8, col * 8 : (col + 1) * 8
                ] = block + 0.5 * noise
    first = road_scores(net, x, base, [20.0, 50.0], 5, ["a", "b"], atom_px=8)
    second = road_scores(net, x, detailed, [20.0, 50.0], 5, ["a", "b"], atom_px=8)
    np.testing.assert_array_equal(first["road_morf"], second["road_morf"])
    np.testing.assert_array_equal(first["road_lerf"], second["road_lerf"])


def test_road_scores_repeat_exactly_for_the_same_seed():
    net = _MeanNet()
    x = _batch()
    cams = _cams()
    first = road_scores(net, x, cams, [10.0, 50.0], 7, ["img-a", "img-b"], atom_px=8)
    second = road_scores(net, x, cams, [10.0, 50.0], 7, ["img-a", "img-b"], atom_px=8)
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


def _sigmoid_target(output):
    return torch.sigmoid(output).reshape(-1)[0]


def test_road_scores_do_not_depend_on_image_order():
    net = _MeanNet()
    x = _batch()
    cams = _cams()
    forward = road_scores(net, x, cams, [20.0, 60.0], 3, ["img-a", "img-b"], atom_px=8)
    backward = road_scores(
        net, torch.stack([x[1], x[0]]), np.stack([cams[1], cams[0]]),
        [20.0, 60.0], 3, ["img-b", "img-a"], atom_px=8,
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
    road_scores(
        _MeanNet(), _batch(), _cams(), [10.0, 50.0], 7, ["a", "b"], atom_px=8
    )
    assert torch.equal(torch.random.get_rng_state(), before)
    if cuda_before is not None:
        after = torch.cuda.get_rng_state_all()
        assert len(after) == len(cuda_before)
        for expected, actual in zip(cuda_before, after):
            assert torch.equal(expected, actual)


def test_road_rejects_images_outside_the_unit_interval():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        road_scores(
            _MeanNet(), 2.0 * _batch(), _cams(), [50.0], 7, ["a", "b"]
        )
    for bad in (0.0, 100.0, -1.0):
        with pytest.raises(ValueError):
            road_scores(_MeanNet(), _batch(), _cams(), [bad], 7, ["a", "b"])


def test_road_keeps_the_legacy_positional_call():
    # run_oof/run_final call ``road_scores(net, x, cams, percentiles, seed, ids)``.
    result = road_scores(
        _MeanNet(), _batch(), _cams(), [50.0], 7, ["a", "b"], atom_px=8
    )
    assert set(result) >= {
        "road_morf",
        "road_lerf",
        "road_morf_primary",
        "road_lerf_primary",
    }
    assert result["road_morf"].shape == (2,)


# --------------------------------------------------------------- random-order baseline


def test_random_order_is_deterministic_and_repetition_seeded():
    net = _QuadrantNet()
    x = _batch()
    first = random_order_curve(net, x, steps=8, atom_px=8, repetitions=5, seed=3)
    second = random_order_curve(net, x, steps=8, atom_px=8, repetitions=5, seed=3)
    np.testing.assert_array_equal(
        first["random_deletion_auc"], second["random_deletion_auc"]
    )
    np.testing.assert_array_equal(
        first["random_insertion_auc"], second["random_insertion_auc"]
    )
    repeats = first["random_deletion_auc_repeats"]
    assert repeats.shape == (5, 2)
    np.testing.assert_allclose(first["random_deletion_auc"], repeats.mean(axis=0))
    # each repetition uses its own permutation, so the curves are not all identical
    assert not np.allclose(repeats[0], repeats[1])

    other = random_order_curve(net, x, steps=8, atom_px=8, repetitions=5, seed=4)
    assert not np.allclose(
        first["random_deletion_auc_repeats"],
        other["random_deletion_auc_repeats"],
    )


def test_random_order_is_less_destructive_than_most_relevant_first():
    net = _QuadrantNet()
    x = _batch()
    cams = _quadrant_cams()
    curated = deletion_insertion(net, x, cams, steps=8, atom_px=8)
    random = random_order_curve(net, x, steps=8, atom_px=8, repetitions=5, seed=3)
    # MoRF wipes the quadrant the model reads; random order mostly hits irrelevant atoms
    assert np.all(
        random["random_deletion_auc"] > curated["deletion_auc"] + 0.05
    )


def test_random_order_road_uses_the_road_percentages_and_imputer():
    net = _QuadrantNet()
    x = _batch()
    first = random_order_road(
        net, x, repetitions=5, seed=3, atom_px=8, return_curves=True
    )
    second = random_order_road(
        net, x, repetitions=5, seed=3, atom_px=8, return_curves=True
    )

    # deterministic and parameterised by the same A5 percent grids as road_scores
    np.testing.assert_array_equal(
        first["random_road_morf"], second["random_road_morf"]
    )
    np.testing.assert_array_equal(
        first["random_road_lerf"], second["random_road_lerf"]
    )
    np.testing.assert_array_equal(
        first["road_deleted_percents"], np.asarray(DEFAULT_DELETED_PERCENTS)
    )
    np.testing.assert_array_equal(
        first["road_full_deleted_percents"],
        np.asarray(FULL_CURVE_DELETED_PERCENTS),
    )
    assert first["random_road_morf_repeats"].shape == (5, 2)
    assert first["random_road_morf_curve"].shape == (5, 2, 5)
    assert first["random_road_morf_full_curve"].shape == (5, 2, 9)
    np.testing.assert_allclose(
        first["random_road_morf"],
        first["random_road_morf_repeats"].mean(axis=0),
    )
    np.testing.assert_allclose(
        first["random_road_morf_full"],
        first["random_road_morf_full_repeats"].mean(axis=0),
    )
    np.testing.assert_allclose(
        first["random_road_morf_full"],
        first["random_road_morf_full_curve"].mean(axis=2).mean(axis=0),
        atol=1e-12,
    )
    # every repetition uses its own random atom order, so the curves differ
    assert not np.allclose(
        first["random_road_morf_repeats"][0],
        first["random_road_morf_repeats"][1],
    )
    with_other_seed = random_order_road(
        net, x, repetitions=5, seed=4, atom_px=8
    )
    assert not np.allclose(
        first["random_road_morf_repeats"],
        with_other_seed["random_road_morf_repeats"],
    )
    # the random control is not the CAM-ranked ROAD curve
    curated = road_scores(
        net, x, _quadrant_cams(), list(DEFAULT_DELETED_PERCENTS), 3,
        ["0", "1"], atom_px=8,
    )
    assert not np.allclose(first["random_road_morf"], curated["road_morf_primary"])


def test_random_order_road_is_less_destructive_than_most_relevant_first():
    # A bright right-hand ramp with a matching CAM: the sigmoid is not saturated
    # (logit ~0 on the ramp mean), so MoRF on the CAM genuinely drops the logit while
    # a random atom order leaves most of the bright region intact.
    net = _MeanNet()
    x = _gradient_batch()
    curated = road_scores(
        net, x, x.numpy()[:, 0], list(DEFAULT_DELETED_PERCENTS), 3,
        ["0", "1"], atom_px=8, full_curve=False,
    )
    random = random_order_road(
        net, x, repetitions=5, seed=3, atom_px=8, full_curve=False
    )
    assert np.all(
        random["random_road_morf"]
        > curated["road_morf_primary"] + 0.1
    )


def test_random_order_road_validation():
    with pytest.raises(ValueError, match="repetitions"):
        random_order_road(_QuadrantNet(), _batch(), repetitions=4, atom_px=8)
    with pytest.raises(ValueError):
        random_order_road(_QuadrantNet(), _batch(), deleted_percents=[0.0], atom_px=8)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        random_order_road(_QuadrantNet(), 2.0 * _batch(), atom_px=8)
    with pytest.raises(ValueError):
        random_order_road(
            _QuadrantNet(), _batch(), atom_px=8, image_ids=["only-one"]
        )
    narrowed = random_order_road(
        _QuadrantNet(), _batch(), atom_px=8, full_curve=False
    )
    assert "random_road_morf_full" not in narrowed
    assert "random_road_morf_full_curve" not in narrowed


def test_random_order_requires_five_repetitions():
    with pytest.raises(ValueError, match="repetitions"):
        random_order_curve(_QuadrantNet(), _batch(), steps=4, repetitions=4)


def test_random_order_curves_and_validation():
    result = random_order_curve(
        _QuadrantNet(), _batch(), steps=4, atom_px=8, repetitions=5,
        seed=2, return_curves=True,
    )
    assert result["random_deletion_curve"].shape == (5, 2, 5)
    assert result["random_insertion_curve"].shape == (5, 2, 5)
    np.testing.assert_allclose(result["curve_fractions"], np.linspace(0, 1, 5))
    np.testing.assert_allclose(
        result["random_deletion_auc"],
        np.trapz(
            result["random_deletion_curve"],
            x=result["curve_fractions"],
            axis=2,
        ).mean(axis=0),
    )
    with pytest.raises(ValueError):
        random_order_curve(_QuadrantNet(), _batch(), steps=0)
    with pytest.raises(ValueError):
        random_order_curve(
            _QuadrantNet(), 2.0 * _batch(), steps=4
        )
    with pytest.raises(ValueError):
        random_order_curve(
            _QuadrantNet(), _batch(), steps=4, image_ids=["only-one"]
        )


def test_road_fails_fast_when_the_coarse_grid_leaves_no_observed_atom():
    # 2x2 atoms of 32 px on a 64 px input: a requested 90 % imputes all four atoms, so
    # the linear system has no observed pixel. It must raise before any (slow) solve.
    class _CountingNet(torch.nn.Module):
        calls = 0

        def forward(self, x):
            type(self).calls += 1
            return torch.zeros(x.shape[0], 1)

    net = _CountingNet()
    x = torch.rand(1, 1, 64, 64)
    cams = np.random.RandomState(0).rand(1, 64, 64).astype(np.float32)
    with pytest.raises(ValueError, match="observed"):
        road_scores(net, x, cams, [90.0], 1, ["a"], atom_px=32)
    assert _CountingNet.calls == 0
    # the default window plus the full curve reaches 90 %, so it fails the same way
    with pytest.raises(ValueError, match="observed"):
        road_scores(net, x, cams, atom_px=32)
    assert _CountingNet.calls == 0


def test_road_reports_the_realised_share_on_a_coarse_but_valid_grid():
    # 4 atoms: a requested 10 % really removes one atom (25 %), not 10 %.
    result = road_scores(
        _MeanNet(), torch.rand(1, 1, 64, 64),
        np.random.RandomState(0).rand(1, 64, 64).astype(np.float32), [10.0], 1, ["a"],
        atom_px=32, return_curves=True, full_curve=False,
    )
    assert result["road_realized_deleted_percents_morf"].tolist() == [25.0]
    assert result["road_realized_deleted_percents_lerf"].tolist() == [25.0]


def test_road_removed_atoms_matches_gradcam_on_a_random_map():
    from pytorch_grad_cam.metrics.road import RemoveMostRelevantFirst

    seen = {}

    def imputer(img, mask):
        seen["observed"] = int(mask.sum().item())
        return img

    rng = np.random.default_rng(0)
    for grid, percent in ((4, 10.0), (8, 90.0), (6, 35.0)):
        atoms = rng.permutation(grid * grid).astype(np.float32).reshape(1, grid, grid)
        tiled = np.repeat(np.repeat(atoms, 4, axis=1), 4, axis=2)
        RemoveMostRelevantFirst(kept_percentile(percent), imputer)(
            torch.zeros(1, grid * 4, grid * 4), torch.from_numpy(tiled)
        )
        removed_pixels = grid * grid * 16 - seen["observed"]
        assert road_removed_atoms(grid, grid, 4, percent)[0] == removed_pixels // 16


def test_road_ranking_has_no_ties_for_a_huge_constant_cam():
    # float32 swallows the 1e-4 jitter on a 1e10 map; ROAD must still remove the
    # predicted number of atoms (8x8 grid, 10 % -> 7 atoms) instead of imputing all.
    from ptx3.xai.faithfulness import _jittered_atom_map

    cam = np.full((64, 64), 1e10, dtype=np.float32)
    atoms = _jittered_atom_map(cam, 8, 3)
    assert np.unique(atoms).size == 64
    result = road_scores(
        _MeanNet(), torch.rand(1, 1, 64, 64), cam[None], [10.0], 1, ["a"],
        atom_px=8, return_curves=True, full_curve=False,
    )
    expected = 100.0 * road_removed_atoms(8, 8, 8, 10.0)[0] / 64
    assert result["road_realized_deleted_percents_morf"].tolist() == [expected]
    assert np.all(np.isfinite(result["road_morf"]))
