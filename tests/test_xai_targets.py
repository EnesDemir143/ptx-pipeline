"""§6 targets: layer resolution, map grids and the ``l_candidates`` entry shapes."""

from pathlib import Path

import pytest

from ptx3.config import load_xai
from ptx3.model.heads import build_net
from ptx3.xai.targets import (
    FUSION,
    HEAD_CONV,
    layer_grid,
    parse_l_candidate,
    resolve_layer,
)

DRAELOS = {"type": "draelos", "conv_channels": 8, "conv_kernel": 2}
XAI_YAML = Path(__file__).resolve().parents[1] / "configs" / "xai.yaml"


@pytest.fixture(scope="module")
def net():
    model = build_net("densenet121", "densenet121", DRAELOS, 128, pretrained=False)
    model.eval()
    return model


def test_head_conv_resolves_to_the_draelos_conv(net):
    assert resolve_layer(net, HEAD_CONV) is net.head.conv


def test_backbone_layer_resolves_by_dotted_path(net):
    assert (
        resolve_layer(net, "features.transition3.norm")
        is net.backbone.get_submodule("features.transition3.norm")
    )


def test_unknown_layer_raises(net):
    with pytest.raises(AttributeError):
        resolve_layer(net, "features.no_such_block")


def test_gap_net_has_no_head_conv():
    gap = build_net("densenet121", "densenet121", {"type": "gap"}, 128, False)
    with pytest.raises(ValueError):
        resolve_layer(gap, HEAD_CONV)


def test_layer_grids_at_128(net):
    assert layer_grid(net, HEAD_CONV, 128) == (3, 3)
    assert layer_grid(net, "features.transition3.norm", 128) == (8, 8)
    assert layer_grid(net, "features.norm5", 128) == (4, 4)


def test_layer_grid_restores_the_training_flag(net):
    try:
        net.train()
        layer_grid(net, HEAD_CONV, 128)
        assert net.training
        net.eval()
        layer_grid(net, HEAD_CONV, 128)
        assert not net.training
    finally:
        net.eval()


def test_parse_plain_layer_name():
    label, layers, is_fusion = parse_l_candidate("features.norm5")
    assert label == "features.norm5"
    assert layers == ["features.norm5"]
    assert is_fusion is False


def test_parse_fusion_mapping():
    label, layers, is_fusion = parse_l_candidate(
        {"fusion": ["block", "head_conv"]}
    )
    assert label == FUSION
    assert layers == ["block", "head_conv"]
    assert is_fusion is True


@pytest.mark.parametrize(
    "entry",
    [
        {"fusion": ["only_one"]},
        {"fuse": ["a", "b"]},
        {"fusion": ["a", "b"], "other": 1},
        "",
        42,
    ],
)
def test_parse_rejects_other_shapes(entry):
    with pytest.raises(ValueError):
        parse_l_candidate(entry)


def test_every_configured_candidate_parses():
    settings = load_xai(XAI_YAML)
    for backbone in ("densenet121", "efficientnet_b3"):
        entries = settings.values["l_candidates"][backbone]
        parsed = [parse_l_candidate(entry) for entry in entries]
        assert parsed[0][0] == HEAD_CONV
        assert parsed[0][2] is False
        assert sum(1 for _, _, is_fusion in parsed if is_fusion) == 1
        for label, layers, is_fusion in parsed:
            assert label
            assert len(layers) >= (2 if is_fusion else 1)
