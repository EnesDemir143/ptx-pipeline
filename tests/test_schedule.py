"""V1(f): epoch-indexed cosine values and the FD horizon rule."""

import math

import pytest
import torch

from ptx3.train.schedule import cosine_epoch_lambda


def test_values_without_warmup():
    lr_lambda = cosine_epoch_lambda(20, 0, 0.0)
    assert lr_lambda(0) == pytest.approx(1.0)
    assert lr_lambda(10) == pytest.approx(0.5)
    assert lr_lambda(19) > 0.0
    assert lr_lambda(19) < 1.0e-2
    assert lr_lambda(9) > lr_lambda(10) > lr_lambda(11)


def test_linear_warmup_then_cosine():
    lr_lambda = cosine_epoch_lambda(10, 2, 0.0)
    assert lr_lambda(0) == pytest.approx(0.5)
    assert lr_lambda(1) == pytest.approx(1.0)
    assert lr_lambda(2) == pytest.approx(1.0)
    assert lr_lambda(3) == pytest.approx(0.5 * (1.0 + math.cos(math.pi * 1 / 8)))


def test_min_lr_ratio_floor():
    lr_lambda = cosine_epoch_lambda(20, 0, 0.1)
    expected = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * 19 / 20))
    assert lr_lambda(19) == pytest.approx(expected)
    assert lr_lambda(19) >= 0.1


def test_lambdalr_epoch_steps_follow_the_formula():
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=0.5)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=cosine_epoch_lambda(4, 0, 0.0)
    )
    learning_rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(3):
        optimizer.step()
        scheduler.step()
        learning_rates.append(optimizer.param_groups[0]["lr"])
    assert learning_rates[0] == pytest.approx(0.5)
    assert learning_rates[1] == pytest.approx(0.5 * 0.5 * (1.0 + math.cos(math.pi / 4)))
    assert learning_rates[2] == pytest.approx(0.25)
    assert learning_rates[3] == pytest.approx(0.5 * 0.5 * (1.0 + math.cos(math.pi * 3 / 4)))


@pytest.mark.parametrize(
    "horizon,warmup,min_lr_ratio",
    [(0, 0, 0.0), (10, -1, 0.0), (10, 10, 0.0), (10, 0, 1.5), (10, 0, -0.1)],
)
def test_invalid_arguments_raise(horizon, warmup, min_lr_ratio):
    with pytest.raises(ValueError):
        cosine_epoch_lambda(horizon, warmup, min_lr_ratio)
