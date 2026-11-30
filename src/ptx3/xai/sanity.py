"""Model-randomisation sanity checks (protocol §9.6; Adebayo et al. 2018).

Cascading randomisation re-initialises the model top-down (FC -> head conv -> backbone
blocks last to first) and measures how fast the map departs from the trained map;
independent randomisation re-initialises one block per copy from the trained model. SSIM
is computed on min-max normalised maps, bilinearly resized to ``sanity.ssim_grid``.

``random_pair_ssim`` is the reference floor: SSIM between pairs of *different* images'
maps, which is what an untrained-like map should look like.
"""

import copy
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from torchmetrics.functional.image import structural_similarity_index_measure as ssim

from sharpness_matters.ptx.corrected.preprocess import minmax_per_image

from ptx3.model.heads import InferenceNet
from ptx3.xai.cams import CamResult

MapMethod = Callable[[InferenceNet, torch.Tensor], object]


def _backbone_blocks(net: InferenceNet) -> List[Tuple[str, nn.Module]]:
    """The backbone's randomization units, in construction order (stem -> head)."""
    backbone = net.backbone
    key = getattr(net, "backbone_key", "")
    if key == "densenet121":
        return [
            ("backbone.features.%s" % name, child)
            for name, child in backbone.features.named_children()
        ]
    if key == "efficientnet_b3":
        blocks: List[Tuple[str, nn.Module]] = [
            ("backbone.conv_stem", backbone.conv_stem),
            ("backbone.bn1", backbone.bn1),
        ]
        blocks.extend(
            ("backbone.blocks.%d" % index, block)
            for index, block in enumerate(backbone.blocks)
        )
        blocks.append(("backbone.conv_head", backbone.conv_head))
        blocks.append(("backbone.bn2", backbone.bn2))
        return blocks
    return [
        ("backbone.%s" % name, child)
        for name, child in backbone.named_children()
        if not isinstance(child, nn.Identity)
    ]


def randomization_order(net: InferenceNet) -> List[Tuple[str, nn.Module]]:
    """Modules in cascading randomisation order: FC, head conv, backbone last to first.

    DenseNet-121 randomises the ``features.*`` children; EfficientNet-B3 the stem/norm,
    ``blocks.6`` down to ``blocks.0`` and the head norm/conv. The names are dotted paths
    from the ``InferenceNet`` root, so the same order can be applied to a deep copy.
    """
    order: List[Tuple[str, nn.Module]] = []
    if hasattr(net.head, "fc"):
        order.append(("head.fc", net.head.fc))
    if getattr(net, "head_type", None) == "draelos":
        order.append(("head.conv", net.head.conv))
    order.extend(reversed(_backbone_blocks(net)))
    return order


def _reset_parameters(module: nn.Module) -> None:
    """Re-initialise every parameterised leaf under ``module``.

    Composite blocks (DenseBlock, EfficientNet blocks) have no ``reset_parameters`` of
    their own, so the leaf modules are reset one by one; a leaf's own initialiser gives
    the same distribution the trained model started from.
    """
    if hasattr(module, "reset_parameters"):
        module.reset_parameters()
    for child in module.children():
        _reset_parameters(child)


def _as_2d(value: object) -> np.ndarray:
    """One image's map as 2-D; a ``CamResult`` contributes its ``vis`` map."""
    raw = value.vis if isinstance(value, CamResult) else value
    array = np.asarray(raw, dtype=np.float32)
    if array.ndim == 3:
        if array.shape[0] != 1:
            raise ValueError(
                "sanity checks compare one image at a time; pass a batch of one"
            )
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"a sanity map must be 2-D, got shape {array.shape}")
    return array


def _map_2d(method: MapMethod, net: InferenceNet, x: torch.Tensor) -> np.ndarray:
    """Run one map method on one image and return its 2-D map."""
    return _as_2d(method(net, x))


def _grid_tensor(map_array: np.ndarray, ssim_grid: int) -> torch.Tensor:
    normalized = minmax_per_image(np.asarray(map_array, dtype=np.float32))
    tensor = torch.from_numpy(normalized)[None, None]
    return F.interpolate(
        tensor,
        size=(int(ssim_grid), int(ssim_grid)),
        mode="bilinear",
        align_corners=False,
    )


def ssim_maps(
    first: np.ndarray, second: np.ndarray, ssim_grid: int = 64
) -> float:
    """SSIM of two maps after per-image min-max and bilinear resize to ``ssim_grid``."""
    return float(
        ssim(
            _grid_tensor(_as_2d(first), ssim_grid),
            _grid_tensor(_as_2d(second), ssim_grid),
            data_range=1.0,
        )
    )


def cascading_randomization(
    net: InferenceNet,
    x: torch.Tensor,
    method: MapMethod,
    order: Optional[Sequence[Tuple[str, nn.Module]]] = None,
    seed: int = 0,
    ssim_grid: int = 64,
) -> List[float]:
    """SSIM against the trained map after each cumulative top-down re-initialisation.

    The caller's network is never modified (all work happens on a deep copy); the torch
    RNG is seeded once, so every ``reset_parameters`` call of the sequence draws from the
    same reproducible stream.
    """
    steps = list(randomization_order(net) if order is None else order)
    working = copy.deepcopy(net)
    reference = _map_2d(method, working, x)
    torch.manual_seed(int(seed))
    values: List[float] = []
    for name, _module in steps:
        _reset_parameters(working.get_submodule(name))
        values.append(ssim_maps(reference, _map_2d(method, working, x), ssim_grid))
    return values


def independent_randomization(
    net: InferenceNet,
    x: torch.Tensor,
    method: MapMethod,
    order: Optional[Sequence[Tuple[str, nn.Module]]] = None,
    seed: int = 0,
    ssim_grid: int = 64,
) -> List[float]:
    """SSIM against the trained map when only one block is re-initialised per copy."""
    steps = list(randomization_order(net) if order is None else order)
    reference = _map_2d(method, copy.deepcopy(net), x)
    values: List[float] = []
    for index, (name, _module) in enumerate(steps):
        working = copy.deepcopy(net)
        torch.manual_seed(int(seed) + index)
        _reset_parameters(working.get_submodule(name))
        values.append(ssim_maps(reference, _map_2d(method, working, x), ssim_grid))
    return values


def random_pair_ssim(
    maps: Sequence[np.ndarray], n_pairs: int, seed: int, ssim_grid: int = 64
) -> float:
    """Mean SSIM between ``n_pairs`` random pairs of different images' maps.

    ``maps`` is only measured (``len``) and indexed (``maps[i]``), so a lazy container
    that reads one map per access can be passed: only the two sampled maps of a pair are
    held at a time, instead of every map (the OOF pilot's ~2,100 GT-grid maps would cost
    ~8 GB). The sampling order, seed use and values are identical to materialising the
    whole sequence first.
    """
    count = int(n_pairs)
    if count < 1:
        raise ValueError(f"n_pairs must be positive, got {n_pairs}")
    total = len(maps)
    if total < 2:
        raise ValueError("random_pair_ssim needs at least two maps")
    rng = np.random.RandomState(int(seed))
    values: List[float] = []
    for _ in range(count):
        first = int(rng.randint(total))
        second = int(rng.randint(total - 1))
        if second >= first:
            second += 1
        values.append(ssim_maps(maps[first], maps[second], ssim_grid))
    return float(np.mean(values))
