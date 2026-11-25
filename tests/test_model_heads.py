"""V1(a)/(b): Draelos shapes at 512 and the HiResCAM identity at 64."""

import pytest
import torch

from ptx3.model.heads import DraelosHead, GapHead, build_net

DRAELOS_512 = {"type": "draelos", "conv_channels": 512, "conv_kernel": 2}


@pytest.mark.parametrize(
    "backbone_key,timm_name",
    [
        ("densenet121", "densenet121"),
        ("efficientnet_b3", "efficientnet_b3.ra2_in1k"),
    ],
)
def test_draelos_shapes_at_512(backbone_key, timm_name):
    net = build_net(backbone_key, timm_name, DRAELOS_512, 512, pretrained=False)
    assert net.head_type == "draelos"
    assert isinstance(net.head, DraelosHead)
    assert net.pretrained_tag is None
    assert net.feat_hw == (16, 16)
    assert net.head.conv.stride == (1, 1)
    assert net.head.conv.padding == (0, 0)

    net.eval()
    with torch.no_grad():
        features = net.backbone(torch.zeros(1, 1, 512, 512))
        conv_out = net.head.conv(features)
    assert tuple(features.shape[1:]) == (net.backbone.num_features, 16, 16)
    assert tuple(conv_out.shape) == (1, 512, 15, 15)
    # No activation and no pooling between conv and fc: 512 * 15 * 15.
    assert net.head.fc.in_features == 115200


def test_hirescam_identity_holds_for_draelos_head():
    """sum(A * dz/dA) == z - fc.bias for a linear conv+fc head (protocol §9.5)."""
    net = build_net(
        "densenet121",
        "densenet121",
        {"type": "draelos", "conv_channels": 512, "conv_kernel": 2},
        64,
        pretrained=False,
    )
    net.eval()
    captured = {}

    def capture(module, inputs, output):
        output.retain_grad()
        captured["activation"] = output
        return output

    handle = net.head.conv.register_forward_hook(capture)
    try:
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(2, 1, 64, 64, generator=generator)
        logits = net(x)
        assert logits.shape == (2, 1)
        (gradients,) = torch.autograd.grad(logits.sum(), captured["activation"])
        raw = (captured["activation"] * gradients).sum(dim=(1, 2, 3))
        expected = logits.detach().reshape(-1) - net.head.fc.bias.detach()
        assert torch.allclose(raw, expected, rtol=1e-4, atol=1e-5)
    finally:
        handle.remove()


def test_gap_head_contract_for_k4a():
    net = build_net(
        "densenet121", "densenet121", {"type": "gap"}, 64, pretrained=False
    )
    assert isinstance(net.head, GapHead)
    assert not hasattr(net.head, "conv")
    assert net.head.fc.in_features == net.backbone.num_features
    net.eval()
    with torch.no_grad():
        out = net(torch.zeros(3, 1, 64, 64))
    assert out.shape == (3, 1)


def test_unknown_head_type_is_rejected():
    with pytest.raises(ValueError):
        build_net("densenet121", "densenet121", {"type": "global_pool"}, 64, False)


def test_draelos_kernel_must_fit_the_feature_map():
    with pytest.raises(ValueError):
        DraelosHead(1024, (2, 2), conv_channels=64, kernel=3)
