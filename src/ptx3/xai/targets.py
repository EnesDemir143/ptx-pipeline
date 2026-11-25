"""Layer resolution for the XAI methods (protocol §9.5).

The Draelos head is addressed as ``head_conv``; every other name is a dotted path into
``net.backbone`` (the ``l_candidates`` entries of ``configs/xai.yaml``). A LayerCAM L
candidate is either a plain layer name or a one-key ``{"fusion": [layer, ...]}`` mapping.
"""

from typing import Any, List, Tuple

import torch
from torch import nn

from ptx3.model.heads import InferenceNet

HEAD_CONV = "head_conv"
FUSION = "fusion"


def resolve_layer(net: InferenceNet, name: str) -> nn.Module:
    """The module a layer name points at; unknown names raise from ``get_submodule``."""
    if name == HEAD_CONV:
        if getattr(net, "head_type", None) != "draelos":
            raise ValueError(
                f"layer {HEAD_CONV!r} is only defined for the Draelos head, "
                f"got head type {getattr(net, 'head_type', None)!r}"
            )
        return net.head.conv
    return net.backbone.get_submodule(str(name))


def layer_grid(net: InferenceNet, name: str, img_size: int) -> Tuple[int, int]:
    """Spatial ``(h, w)`` of one layer's output for a ``(1, 1, img, img)`` input.

    The probe runs in eval mode under ``no_grad`` (BatchNorm statistics are untouched) and
    the network's training flag is restored afterwards.
    """
    module = resolve_layer(net, name)
    captured = {}

    def hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError(
                f"layer {name!r} must output a tensor, got {type(output).__name__}"
            )
        captured["shape"] = tuple(output.shape)

    handle = module.register_forward_hook(hook)
    was_training = net.training
    net.eval()
    try:
        with torch.no_grad():
            net(
                torch.zeros(
                    1,
                    1,
                    int(img_size),
                    int(img_size),
                    device=next(net.parameters()).device,
                )
            )
    finally:
        handle.remove()
        net.train(was_training)
    if "shape" not in captured:
        raise RuntimeError(
            f"layer {name!r} never ran on a {img_size}x{img_size} input; "
            "it is not on the forward path of this network"
        )
    shape = captured["shape"]
    if len(shape) != 4:
        raise ValueError(
            f"layer {name!r} must output (B, C, H, W), got shape {shape}"
        )
    return int(shape[-2]), int(shape[-1])


def parse_l_candidate(entry: Any) -> Tuple[str, List[str], bool]:
    """Normalise one ``l_candidates`` entry into ``(label, layers, is_fusion)``.

    ``configs/xai.yaml`` mixes plain names and one-key flow mappings, which YAML loads as
    ``{"fusion": [layer, ...]}``. The label is the layer name itself, or ``"fusion"`` for
    the fused option, so a result CSV has one stable ``method``/L value per entry.
    """
    if isinstance(entry, str):
        value = entry.strip()
        if not value:
            raise ValueError("an L candidate layer name must not be empty")
        return value, [value], False
    if isinstance(entry, dict):
        if list(entry) != [FUSION]:
            raise ValueError(
                "an L candidate mapping must have the single key 'fusion', "
                f"got keys {sorted(entry)}"
            )
        layers = entry[FUSION]
        if not isinstance(layers, (list, tuple)) or len(layers) < 2:
            raise ValueError(
                "'fusion' must list at least two layer names, got "
                f"{layers!r}"
            )
        return FUSION, [str(layer) for layer in layers], True
    raise ValueError(
        "an L candidate must be a layer name or a {'fusion': [...]} mapping, "
        f"got {type(entry).__name__}"
    )
