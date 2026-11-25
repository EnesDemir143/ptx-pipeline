"""V1(c): focal loss equivalence to BCE at gamma=0, a hand-computed gamma=2 value,
extreme-logit finiteness and the ``unweighted_bce`` pos-weight override."""

import math

import pytest
import torch

from ptx3.model.losses import make_loss, weighted_bce, weighted_focal


def _random_problem(seed=0, n=16):
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, generator=generator)
    targets = (torch.rand(n, generator=generator) > 0.5).float()
    return logits, targets


def test_focal_gamma_zero_equals_weighted_bce():
    logits, targets = _random_problem()
    pos_weight = 3.0
    assert torch.allclose(
        weighted_focal(logits, targets, pos_weight, gamma=0.0),
        weighted_bce(logits, targets, pos_weight),
        atol=1e-6,
    )


def test_focal_gamma_two_matches_hand_computation():
    logits = torch.tensor([0.0])
    positive = weighted_focal(logits, torch.tensor([1.0]), 2.0, gamma=2.0)
    negative = weighted_focal(logits, torch.tensor([0.0]), 2.0, gamma=2.0)
    # p = 0.5, softplus(0) = log 2
    assert positive.item() == pytest.approx(2.0 * 0.25 * math.log(2.0), abs=1e-6)
    assert negative.item() == pytest.approx(0.25 * math.log(2.0), abs=1e-6)


def test_losses_are_finite_for_extreme_logits():
    logits = torch.tensor([-50.0, 50.0, -50.0, 50.0])
    targets = torch.tensor([1.0, 1.0, 0.0, 0.0])
    for loss_fn in (
        lambda z, y: weighted_bce(z, y, 3.0),
        lambda z, y: weighted_focal(z, y, 3.0),
    ):
        value = loss_fn(logits, targets)
        assert torch.isfinite(value).all()


def test_unweighted_bce_ignores_factory_weight():
    logits, targets = _random_problem()
    loss_fn = make_loss("unweighted_bce", 4.0)
    assert loss_fn.effective_pos_weight == 1.0
    assert torch.equal(loss_fn(logits, targets), weighted_bce(logits, targets, 1.0))


def test_make_loss_binds_weighted_variants():
    logits, targets = _random_problem(seed=1)
    bce = make_loss("weighted_bce", 3.5)
    focal = make_loss("weighted_focal", 3.5)
    assert bce.effective_pos_weight == 3.5
    assert focal.effective_pos_weight == 3.5
    assert torch.equal(bce(logits, targets), weighted_bce(logits, targets, 3.5))
    assert torch.equal(focal(logits, targets), weighted_focal(logits, targets, 3.5))


def test_make_loss_accepts_the_registered_buffer_tensor():
    logits, targets = _random_problem(seed=2)
    buffer = torch.tensor(2.0, dtype=torch.float32)
    assert torch.equal(
        make_loss("weighted_bce", buffer)(logits, targets),
        weighted_bce(logits, targets, 2.0),
    )
    assert make_loss("weighted_bce", buffer).effective_pos_weight == 2.0


def test_make_loss_rejects_unknown_name():
    with pytest.raises(ValueError):
        make_loss("ce", 1.0)
