"""Spec #9 cost accounting: MACs, the training-FLOPs tie-break, timing blocks."""

from pathlib import Path

import pytest
import torch
from torch import nn

from ptx3.cost import (
    cross_check_forward_flops,
    forward_flops,
    forward_macs,
    hardware_record,
    measure_latency,
    measure_peak_memory,
    measure_throughput,
    training_cost_total,
)


def _tiny_net(bias: bool = False) -> nn.Module:
    """Conv 1->2, k=3 on 8x8 -> 6x6; Linear 72->1. No bias keeps the count exact."""
    return nn.Sequential(
        nn.Conv2d(1, 2, 3, bias=bias),
        nn.Flatten(),
        nn.Linear(72, 1, bias=bias),
    )


class _SequenceTimer:
    """Clock that consumes a fixed list of per-call advances (last value sticks)."""

    def __init__(self, steps):
        self.steps = [float(step) for step in steps]
        self.now = 0.0
        self.index = 0

    def __call__(self) -> float:
        step = self.steps[min(self.index, len(self.steps) - 1)]
        self.index += 1
        self.now += step
        return self.now


class _FakeTimer:
    """Deterministic clock: every call advances by ``step`` seconds."""

    def __init__(self, step: float = 0.01):
        self.step = float(step)
        self.now = 0.0
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        self.now += self.step
        return self.now


def test_forward_macs_counts_the_hand_computed_conv_and_linear():
    # Conv: 6*6 outputs * 2 channels * 1 input channel * 3*3 = 648 MACs.
    # Linear: 72 inputs * 1 output = 72 MACs. Total 720 -> 1440 FLOPs.
    net = _tiny_net(bias=False)
    assert forward_macs(net, (1, 8, 8)) == 720
    assert forward_flops(net, (1, 8, 8)) == 1440


def test_forward_macs_includes_ptflops_bias_term():
    # ptflops' locked convention adds one MAC per output element when biased:
    # Conv 648 + 2*36 = 720, Linear 72 + 1 = 73 -> 793.
    assert forward_macs(_tiny_net(bias=True), (1, 8, 8)) == 793


def test_cross_check_agrees_on_an_unbiased_model_and_flags_a_biased_one():
    exact = cross_check_forward_flops(_tiny_net(bias=False), (1, 8, 8))
    assert exact["flops"] == exact["flop_counter_flops"] == 1440
    assert exact["relative_difference"] == 0.0
    assert exact["exceeds_tolerance"] is False

    # torch's counter does not charge the bias, so the tiny biased net differs >5%.
    biased = cross_check_forward_flops(_tiny_net(bias=True), (1, 8, 8))
    assert biased["macs"] == 793
    assert biased["flop_counter_flops"] == 1440
    assert biased["relative_difference"] > 0.05
    assert biased["exceeds_tolerance"] is True


def test_training_cost_total_charges_actual_images_and_three_passes():
    folds = [{"train_images": 4}, {"train_images": 10}]
    # (4 + 10) actual images * 3 passes * 720 FLOPs = 30_240.
    assert training_cost_total(folds, forward_flops_value=720) == 30240
    with pytest.raises(ValueError):
        training_cost_total(folds, forward_flops_value=0)
    with pytest.raises(ValueError):
        training_cost_total([{"train_images": -1}], forward_flops_value=720)


def test_training_cost_total_does_not_round_a_partial_tail_up():
    # 4 images in a batch of 3: the old nominal product would charge 2*3 = 6.
    actual = training_cost_total([{"train_images": 4}], forward_flops_value=720)
    nominal = 2 * 3 * 3 * 720
    assert actual == 4 * 3 * 720
    assert actual < nominal


def test_flop_rule_separates_models_the_parameter_proxy_ties():
    wider = nn.Conv2d(4, 4, 3, stride=1, bias=False)
    cheaper = nn.Conv2d(4, 4, 3, stride=2, bias=False)
    params = sum(parameter.numel() for parameter in wider.parameters())
    assert params == sum(parameter.numel() for parameter in cheaper.parameters()) == 144

    wider_flops = forward_flops(wider, (4, 16, 16))
    cheaper_flops = forward_flops(cheaper, (4, 16, 16))
    # MACs = H_out * W_out * C_out * C_in * k * k.
    assert wider_flops == 2 * (14 * 14 * 4 * 4 * 3 * 3)
    assert cheaper_flops == 2 * (7 * 7 * 4 * 4 * 3 * 3)

    images = [{"train_images": 6}]
    # Same image count and same parameters -> the old proxy returns one total.
    assert 6 * params == 6 * params
    assert training_cost_total(images, cheaper_flops) < training_cost_total(
        images, wider_flops
    )


def test_parameter_proxy_misorders_densenet121_against_efficientnet_b3():
    """At 512 px the old steps x params rule prefers the more expensive model."""
    from ptx3.config import load_common
    from ptx3.model.heads import build_net

    configs = Path(__file__).resolve().parents[1] / "configs"
    common = load_common(configs / "common.yaml")

    def build(backbone: str):
        timm_name = common.to_dict()["backbones"][backbone]["timm_name"]
        return build_net(
            backbone,
            timm_name,
            {"type": "draelos", "conv_channels": 512, "conv_kernel": 2},
            512,
            pretrained=False,
        )

    densenet = build("densenet121")
    efficientnet = build("efficientnet_b3")
    densenet_flops = forward_flops(densenet, (1, 512, 512))
    efficientnet_flops = forward_flops(efficientnet, (1, 512, 512))
    densenet_params = sum(p.numel() for p in densenet.parameters())
    efficientnet_params = sum(p.numel() for p in efficientnet.parameters())

    # The FLOP rule charges DenseNet-121 more; the parameter proxy charges fewer.
    assert densenet_flops > efficientnet_flops
    assert densenet_params < efficientnet_params


def test_latency_reports_the_median_of_block_medians_with_a_fake_clock():
    timer = _FakeTimer(step=0.01)
    record = measure_latency(
        nn.Flatten(),
        "cpu",
        input_size=(1, 2, 2),
        batch_size=1,
        warmup_iterations=10,
        warmup_seconds=0.0,
        block_iterations=5,
        min_blocks=2,
        timer=timer,
    )
    # 5 iterations per block of exactly 0.01 s; equal block medians stop at 2 blocks.
    assert record["warmup_iterations"] == 10
    assert record["blocks"] == 2
    assert record["iterations"] == 10
    assert record["latency_p50_s"] == pytest.approx(0.01)
    assert record["latency_p90_s"] == pytest.approx(0.01)
    assert record["block_median_s"] == pytest.approx(0.01)
    assert record["block_iqr_s"] == pytest.approx(0.0)
    assert record["block_stability_ratio"] == pytest.approx(0.0)


def test_latency_stops_on_the_block_budget_when_the_blocks_are_unstable():
    # Warm-up with a zero budget makes exactly 3 timer calls (start, the break
    # check, the returned seconds), then two blocks of 8 calls: block 1 advances
    # 1 s per call, block 2 advances 10 s per call (70 s block, still unstable).
    steps = [0.0] * 3 + [1.0] * 8 + [10.0] * 8
    timer = _SequenceTimer(steps)
    record = measure_latency(
        nn.Flatten(),
        "cpu",
        input_size=(1, 2, 2),
        batch_size=1,
        warmup_iterations=10,
        warmup_seconds=0.0,
        block_iterations=3,
        min_blocks=2,
        max_block_seconds=60.0,
        max_iqr_ratio=0.10,
        timer=timer,
    )
    # Block medians 1 s vs 10 s are far apart, so only the 60 s budget can stop it.
    assert record["blocks"] == 2
    assert record["block_stability_ratio"] > 0.10


def test_throughput_is_images_over_measured_seconds():
    timer = _FakeTimer(step=0.01)
    record = measure_throughput(
        nn.Flatten(),
        "cpu",
        input_size=(1, 2, 2),
        batch_size=16,
        precision="32",
        warmup_iterations=10,
        warmup_seconds=0.0,
        block_iterations=4,
        min_blocks=2,
        timer=timer,
    )
    # 16 images per 0.01 s measured iteration -> 1600 images/s.
    assert record["throughput_images_per_s"] == pytest.approx(1600.0)
    assert record["batch_size"] == 16
    assert record["blocks"] == 2


def test_peak_memory_and_cuda_fields_are_none_on_cpu():
    record = measure_peak_memory(
        nn.Flatten(), "cpu", input_size=(1, 2, 2), batch_size=2, precision="32"
    )
    assert record["max_memory_allocated_bytes"] is None
    assert record["max_memory_reserved_bytes"] is None

    hardware = hardware_record("cpu", precision="32")
    assert hardware["gpu_uuid"] is None
    assert hardware["driver_version"] is None
    assert hardware["power_limit_w"] is None
    assert hardware["clocks_sm_mhz"] is None
    assert hardware["precision"] == "32"
    assert hardware["amp"] is False
    assert hardware["ptflops"] == "0.7.3"
