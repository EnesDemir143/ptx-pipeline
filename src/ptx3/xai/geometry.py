"""CAM geometry: move an attribution map between grids (protocol §9.4, §9.5).

Two rules are defined:

``full_extent``
    The map spans the whole (squashed) input, so a bilinear resize is the inverse of the
    squash. This is stage 2's ``resize_to_gt_grid`` and is imported, not copied.
``center_aligned``
    Cell ``i`` of a map covers one input-pixel neighbourhood centred at
    ``offset + i * stride``. A backbone layer with grid ``g`` covers the full input
    (``stride = img_size / g``, ``offset = stride / 2``); the Draelos ``head_conv`` is a
    valid-padding kernel ``k`` on the backbone grid ``g_f``, so its ``g = g_f - k + 1``
    cells sit ``stride * k / 2`` from the border (32 px at 512 for ``g_f = 16, k = 2``).
    Sampling is bilinear with border padding, so no cell is ever extrapolated.
"""

from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from sharpness_matters.ptx.utils.saliency_eval import resize_to_gt_grid

from ptx3.model.heads import InferenceNet
from ptx3.xai.targets import HEAD_CONV, layer_grid, resolve_layer

RULES = ("full_extent", "center_aligned")


def layer_stride_offset(
    net: InferenceNet, name: str, img_size: int
) -> Tuple[float, float]:
    """Input-pixel ``(stride, offset)`` of one layer's map grid (see module docstring).

    ``head_conv`` is derived from ``net.feat_hw`` and the conv kernel (no forward pass);
    any other layer is probed once with a dummy input.
    """
    resolve_layer(net, name)
    size = float(img_size)
    if name == HEAD_CONV:
        feat_h, feat_w = net.feat_hw
        kernel_h, kernel_w = net.head.conv.kernel_size
        grid_h = feat_h - int(kernel_h) + 1
        grid_w = feat_w - int(kernel_w) + 1
        if not (feat_h == feat_w and kernel_h == kernel_w and grid_h == grid_w):
            raise ValueError(
                "center_aligned needs a square feature map and kernel, got "
                f"feat_hw={net.feat_hw} kernel={net.head.conv.kernel_size}"
            )
        stride = size / float(feat_h)
        return stride, stride * float(kernel_h) / 2.0
    grid_h, grid_w = layer_grid(net, name, int(img_size))
    if grid_h != grid_w:
        raise ValueError(
            f"center_aligned needs a square map grid, layer {name!r} has "
            f"{(grid_h, grid_w)}"
        )
    stride = size / float(grid_h)
    return stride, stride / 2.0


def center_aligned_resize(
    cam: np.ndarray,
    out_shape: Sequence[int],
    img_size: int,
    stride: float,
    offset: float,
) -> np.ndarray:
    """Resample a 2-D map so cell centres land on ``offset + i * stride`` input pixels.

    Output pixel ``j`` samples input pixel ``(j + 0.5) * img_size / out_size``; that pixel
    is converted to the map's index space as ``(pixel - offset) / stride`` and back to
    ``grid_sample``'s normalised coordinates. With ``stride = img_size / g`` and
    ``offset = stride / 2`` the result is an ordinary bilinear resize.
    """
    array = np.asarray(cam, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"cam must be 2-D, got shape {array.shape}")
    out_h, out_w = int(out_shape[0]), int(out_shape[1])
    if out_h < 1 or out_w < 1:
        raise ValueError(f"out_shape must be positive, got {tuple(out_shape)}")
    stride = float(stride)
    if stride <= 0.0:
        raise ValueError(f"stride must be positive, got {stride}")
    height, width = array.shape
    ys = (np.arange(out_h, dtype=np.float64) + 0.5) * float(img_size) / out_h
    xs = (np.arange(out_w, dtype=np.float64) + 0.5) * float(img_size) / out_w
    ky = (ys - float(offset)) / stride
    kx = (xs - float(offset)) / stride
    # grid_sample with align_corners=False maps -1..1 onto the pixel-index range.
    gy = 2.0 * (ky + 0.5) / height - 1.0
    gx = 2.0 * (kx + 0.5) / width - 1.0
    grid_x, grid_y = np.meshgrid(gx, gy, indexing="xy")
    grid = np.stack((grid_x, grid_y), axis=-1)[None].astype(np.float32)
    tensor = torch.from_numpy(array)[None, None]
    sampled = F.grid_sample(
        tensor,
        torch.from_numpy(grid),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return sampled[0, 0].numpy().astype(np.float32)


def to_gt_grid(
    cam: np.ndarray,
    gt_shape: Sequence[int],
    rule: str,
    *,
    img_size: Optional[int] = None,
    stride: Optional[float] = None,
    offset: Optional[float] = None,
) -> np.ndarray:
    """Resample one map onto the reference GT grid with the configured rule.

    ``full_extent`` ignores ``img_size``/``stride``/``offset`` (stage 2 resize);
    ``center_aligned`` needs ``img_size`` and defaults to the full-input geometry
    (``stride = img_size / g``, ``offset = stride / 2``) when both are omitted. The cell
    geometry is keyword-only so a positional stride cannot be mistaken for ``img_size``.
    """
    if rule == "full_extent":
        return resize_to_gt_grid(np.asarray(cam, dtype=np.float32), tuple(gt_shape))
    if rule == "center_aligned":
        if img_size is None:
            raise ValueError("center_aligned needs img_size to place the cells in pixels")
        array = np.asarray(cam, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"cam must be 2-D, got shape {array.shape}")
        used_stride = (
            float(stride) if stride is not None else float(img_size) / array.shape[0]
        )
        used_offset = float(offset) if offset is not None else used_stride / 2.0
        return center_aligned_resize(
            array, tuple(gt_shape), int(img_size), used_stride, used_offset
        )
    raise ValueError(f"unknown geometry rule {rule!r}; expected one of {RULES}")


def to_input_grid(
    cam: np.ndarray,
    img_size: int,
    rule: str,
    stride: Optional[float] = None,
    offset: Optional[float] = None,
) -> np.ndarray:
    """Resample one map to the ``img_size x img_size`` input grid (LayerCAM fusion).

    Faithfulness metrics perturb the input, so every map they consume must live on the
    input grid; the same rule and cell geometry as the GT-grid scoring apply.
    """
    return to_gt_grid(
        cam,
        (int(img_size), int(img_size)),
        rule,
        img_size=int(img_size),
        stride=stride,
        offset=offset,
    )
