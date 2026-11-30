"""Backbones and heads for the stage-3 candidates (protocol §8.4.5, §9.3).

The Draelos head is a stride-1, valid-padding convolution followed directly by a
linear layer: no activation and no pooling between the two (the G0/HiResCAM
identity in §9.5 depends on that structure).
"""

from typing import Any, Dict, Tuple

import timm
import torch
from torch import nn


class GapHead(nn.Module):
    """Global-average-pool + linear head (K4(a) only; not a D01-D13 candidate)."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.fc = nn.Linear(int(in_channels), 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pooled = nn.functional.adaptive_avg_pool2d(features, 1).flatten(1)
        return self.fc(pooled)


class DraelosHead(nn.Module):
    """Conv(kernel, stride 1, padding 0) -> flatten -> linear (protocol §7.2)."""

    def __init__(
        self,
        in_channels: int,
        feat_hw: Tuple[int, int],
        conv_channels: int = 512,
        kernel: int = 2,
    ):
        super().__init__()
        height, width = int(feat_hw[0]), int(feat_hw[1])
        kernel = int(kernel)
        if kernel < 1 or kernel > min(height, width):
            raise ValueError(
                f"Draelos kernel {kernel} does not fit a {height}x{width} feature map"
            )
        self.conv = nn.Conv2d(
            int(in_channels), int(conv_channels), kernel, stride=1, padding=0
        )
        out_hw = (height - kernel + 1) * (width - kernel + 1)
        self.fc = nn.Linear(int(conv_channels) * out_hw, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(features).flatten(1))


class InferenceNet(nn.Module):
    """Single-channel backbone plus head; ``forward`` returns one logit per image.

    Attributes relied on by the XAI code: ``backbone``, ``head.conv`` and
    ``head.fc`` (Draelos), ``head_type``, ``feat_hw``, ``pretrained_tag``.
    """

    def __init__(
        self,
        backbone: nn.Module,
        head: nn.Module,
        head_type: str,
        feat_hw: Tuple[int, int],
        backbone_key: str,
    ):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.head_type = str(head_type)
        self.feat_hw = (int(feat_hw[0]), int(feat_hw[1]))
        self.backbone_key = str(backbone_key)
        self.pretrained_tag = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def _feature_hw(backbone: nn.Module, img_size: int) -> Tuple[int, int]:
    """Spatial size of the backbone output, read from a dummy forward pass.

    Runs in eval mode under ``no_grad`` so the dummy image cannot touch the
    BatchNorm running statistics and the training-mode flag is restored.
    """
    was_training = backbone.training
    backbone.eval()
    try:
        with torch.no_grad():
            features = backbone(torch.zeros(1, 1, int(img_size), int(img_size)))
    finally:
        backbone.train(was_training)
    if features.dim() != 4:
        raise RuntimeError(
            f"backbone output must be (B, C, H, W), got shape {tuple(features.shape)}"
        )
    return int(features.shape[-2]), int(features.shape[-1])


def build_net(
    backbone_key: str,
    timm_name: str,
    head_cfg: Dict[str, Any],
    img_size: int,
    pretrained: bool,
) -> InferenceNet:
    """Create the inference network for one recipe (protocol §7.2).

    Args:
        backbone_key: recipe key (``densenet121`` / ``efficientnet_b3``).
        timm_name: resolved timm model name from ``common.backbones``.
        head_cfg: ``{"type", "conv_channels", "conv_kernel"}``.
        img_size: input resolution; ``feat_hw`` follows from it.
        pretrained: when true the resolved tag is recorded on the network.
            Under pytest, a session-scoped autouse fixture in ``tests/conftest.py``
            replaces ``timm.create_model`` before any test fixture builds a model,
            so the flag never triggers a download: even callers that pass true
            (``tests/test_runners.py`` builds its module-scoped CV classifier that
            way) get the fixed, offline stand-in body.
    """
    backbone = timm.create_model(
        timm_name,
        pretrained=bool(pretrained),
        in_chans=1,
        num_classes=0,
        global_pool="",
    )
    feat_hw = _feature_hw(backbone, int(img_size))

    head_type = str(head_cfg["type"])
    if head_type == "draelos":
        head = DraelosHead(
            backbone.num_features,
            feat_hw,
            conv_channels=int(head_cfg.get("conv_channels", 512)),
            kernel=int(head_cfg.get("conv_kernel", 2)),
        )
    elif head_type == "gap":
        head = GapHead(backbone.num_features)
    else:
        raise ValueError(f"unknown head type {head_type!r}; expected 'draelos' or 'gap'")

    net = InferenceNet(backbone, head, head_type, feat_hw, str(backbone_key))
    net.pretrained_tag = backbone.pretrained_cfg["tag"] if pretrained else None
    return net
