"""CAM methods on ``InferenceNet`` (protocol §9.5).

Every method returns both the raw map and the visualisation map:

``raw``
    The gradient-weighted activation before the ReLU and per-image normalisation the
    library applies. The HiResCAM identity ``sum(A * dz/dA) == z - fc.bias`` is a
    statement about this map, so the identity check cannot be built on the library's
    already-ReLU'd output.
``vis``
    ``relu(raw)`` followed by stage 2's per-image min-max (``minmax_per_image``), kept on
    the CAM's own grid. Stage 2 scores maps on the reference GT grid, so the grid is
    carried alongside and the resampling happens in ``ptx3.xai.geometry``.

Targets are the pre-sigmoid logit (``ClassifierOutputTarget(0)``): gratuitous gradients
of a single-logit model do not depend on the sigmoid. Library maps (``library_map``) come
from grad-cam 1.5.4 and are used to cross-check the local hooks; all rescoring uses the
raw/vis maps above.
"""

import contextlib
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np
import torch
from scipy.stats import beta
from torch import nn

from pytorch_grad_cam import GradCAM, HiResCAM, LayerCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from sharpness_matters.ptx.corrected.preprocess import minmax_per_image

from ptx3.model.heads import InferenceNet
from ptx3.xai.targets import HEAD_CONV, resolve_layer


@dataclass
class CamResult:
    """One batch of attribution maps on one grid: ``(B, h, w)`` each."""

    raw: np.ndarray
    vis: np.ndarray
    grid: Tuple[int, int]

    def __post_init__(self) -> None:
        raw = np.asarray(self.raw)
        vis = np.asarray(self.vis)
        if raw.ndim != 3 or vis.ndim != 3:
            raise ValueError(
                f"raw/vis must be (B, h, w), got {raw.shape} and {vis.shape}"
            )
        if raw.shape != vis.shape:
            raise ValueError(
                f"raw {raw.shape} and vis {vis.shape} must share one grid"
            )
        if tuple(self.grid) != tuple(raw.shape[-2:]):
            raise ValueError(
                f"grid {tuple(self.grid)} does not match map shape {raw.shape[-2:]}"
            )
        self.raw = raw.astype(np.float32)
        self.vis = vis.astype(np.float32)
        self.grid = (int(self.grid[0]), int(self.grid[1]))


@dataclass
class IdentityResult:
    """Per-image HiResCAM identity residual and the batch verdict (protocol §9.5)."""

    sum_raw: np.ndarray
    score_minus_bias: np.ndarray
    ok: bool


def _as_batch(x: torch.Tensor, net: nn.Module) -> torch.Tensor:
    """Detached float32 ``(B, 1, H, W)`` batch on the network's device."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a tensor, got {type(x).__name__}")
    if x.dim() != 4:
        raise ValueError(f"x must be (B, C, H, W), got shape {tuple(x.shape)}")
    device = next(net.parameters()).device
    return x.detach().to(device=device, dtype=torch.float32)


def _capture(
    net: InferenceNet, x: torch.Tensor, layer_name: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Activation A, gradient ``dz/dA`` and logit z of one layer for one batch.

    The hook follows grad-cam's ``ActivationsAndGradients`` pattern (a tensor hook on the
    layer output, since module backward hooks are unreliable for multi-input modules),
    but keeps a clone of A so a downstream in-place op cannot rewrite the value the
    identity is stated on. The network runs in eval mode (inference maps, §9.5) and its
    training flag is restored afterwards.
    """
    module = resolve_layer(net, layer_name)
    batch = _as_batch(x, net)
    captured: Dict[str, torch.Tensor] = {}

    def hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError(
                f"layer {layer_name!r} must output a tensor, got {type(output).__name__}"
            )
        if not output.requires_grad:
            raise RuntimeError(
                f"layer {layer_name!r} output does not require grad; the network must be "
                "fully trainable for a gradient-based map"
            )

        def save_gradient(grad: Any) -> None:
            captured["gradient"] = grad.detach().clone()

        captured["activation"] = output.detach().clone()
        output.register_hook(save_gradient)

    handle = module.register_forward_hook(hook)
    was_training = net.training
    net.eval()
    net.zero_grad(set_to_none=True)
    try:
        with torch.enable_grad():
            logits = net(batch)
            logits.sum().backward()
    finally:
        handle.remove()
        net.train(was_training)
        net.zero_grad(set_to_none=True)
    if "activation" not in captured:
        raise RuntimeError(
            f"layer {layer_name!r} never ran during the forward pass; pass the exported "
            "InferenceNet (export_inference_net()) whose weights the forward actually "
            "uses, not a wrapper that evaluates another copy (e.g. an EMA model)"
        )
    if "gradient" not in captured:
        raise RuntimeError(f"no gradient reached layer {layer_name!r}")
    activation = captured["activation"].cpu().numpy().astype(np.float32)
    gradient = captured["gradient"].cpu().numpy().astype(np.float32)
    scores = logits.detach().cpu().numpy().astype(np.float64).reshape(-1)
    return activation, gradient, scores


def _result(raw: np.ndarray) -> CamResult:
    """Raw map -> ``CamResult`` with relu + per-image min-max on the same grid."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 3:
        raise ValueError(f"map must be (B, h, w), got shape {raw.shape}")
    positive = np.maximum(raw, 0.0)
    vis = np.stack([minmax_per_image(image) for image in positive], axis=0)
    return CamResult(raw=raw, vis=vis.astype(np.float32), grid=raw.shape[-2:])


def g0(net: InferenceNet, x: torch.Tensor, layer: str = HEAD_CONV) -> CamResult:
    """GradCAM (G0): channel weights = spatial mean of ``dz/dA`` (§9.5)."""
    activation, gradient, _ = _capture(net, x, layer)
    weights = gradient.mean(axis=(2, 3), keepdims=True)
    return _result((weights * activation).sum(axis=1))


def hirescam(net: InferenceNet, x: torch.Tensor) -> CamResult:
    """HiResCAM (H): elementwise ``A * dz/dA`` at ``head_conv`` (§9.5)."""
    activation, gradient, _ = _capture(net, x, HEAD_CONV)
    return _result((activation * gradient).sum(axis=1))


def layercam(
    net: InferenceNet, x: torch.Tensor, layers: Union[str, Sequence[str]]
) -> List[CamResult]:
    """LayerCAM per requested layer: ``relu(dz/dA) * A`` summed over channels."""
    names = [layers] if isinstance(layers, str) else list(layers)
    if not names:
        raise ValueError("layercam needs at least one layer name")
    results = []
    for name in names:
        activation, gradient, _ = _capture(net, x, str(name))
        results.append(_result((np.maximum(gradient, 0.0) * activation).sum(axis=1)))
    return results


def layercam_fusion(maps_at_input_grid: Sequence[np.ndarray]) -> np.ndarray:
    """Element-wise max of ``tanh(2 * M / max(M))`` over input-grid LayerCAM maps.

    The tanh keeps every per-image map in ``(0, tanh(2))`` without letting one large map
    dominate; a contrast-free map (``max == 0``) contributes zeros.
    """
    arrays = [np.asarray(m, dtype=np.float32) for m in maps_at_input_grid]
    if not arrays:
        raise ValueError("layercam_fusion needs at least one map")
    shape = arrays[0].shape
    for array in arrays:
        if array.shape != shape:
            raise ValueError(
                f"all fusion maps must share one shape, got {sorted({a.shape for a in arrays})}"
            )
    stack = np.stack(arrays, axis=0)
    peak = stack.max(axis=(-2, -1), keepdims=True)
    safe = np.where(peak > 0.0, peak, 1.0)
    scaled = np.where(peak > 0.0, np.tanh(2.0 * stack / safe), 0.0)
    return scaled.max(axis=0).astype(np.float32)


DIVERGENCE_UNDEFINED_RTOL = 1.0e-6
DIVERGENCE_IDENT_TOL = 1.0e-6


def _is_contrast_free(image: np.ndarray) -> bool:
    """``ptp <= 1e-6 * max(1, max|m|)``: no contrast to correlate (B1)."""
    peak = float(np.max(np.abs(image)))
    return float(np.ptp(image)) <= DIVERGENCE_UNDEFINED_RTOL * max(1.0, peak)


def divergence(raw_a: np.ndarray, raw_b: np.ndarray) -> np.ndarray:
    """Per-image Pearson r between ``relu(raw_a)`` and ``relu(raw_b)``, float64.

    Inputs are the signed pre-ReLU raw maps ``(B, h, w)`` of two CAM methods (the B1
    G0/HiResCAM pair); the ReLU is applied here, matching the scored map. A pair whose
    either map is contrast-free (``ptp <= 1e-6 * max(1, max|m|)``) has no defined
    correlation and is returned as ``NaN`` -- never as ``0.0``, which would be a value.
    Use ``classify_divergence`` and ``divergence_summary`` to interpret the values.
    """
    first = np.maximum(np.asarray(raw_a, dtype=np.float64), 0.0)
    second = np.maximum(np.asarray(raw_b, dtype=np.float64), 0.0)
    if first.ndim != 3 or second.ndim != 3:
        raise ValueError(
            f"divergence needs (B, h, w) maps, got {first.shape} and {second.shape}"
        )
    if first.shape != second.shape:
        raise ValueError(
            f"maps must share one grid, got {first.shape} and {second.shape}"
        )
    flat_first = first.reshape(first.shape[0], -1)
    flat_second = second.reshape(second.shape[0], -1)
    values = np.full(first.shape[0], np.nan, dtype=np.float64)
    for index in range(first.shape[0]):
        left_map = flat_first[index]
        right_map = flat_second[index]
        if _is_contrast_free(left_map) or _is_contrast_free(right_map):
            continue
        left = left_map - left_map.mean()
        right = right_map - right_map.mean()
        denominator = float(np.sqrt((left * left).sum() * (right * right).sum()))
        values[index] = float((left * right).sum() / denominator)
    return values


def classify_divergence(
    r: np.ndarray, ident_tol: float = DIVERGENCE_IDENT_TOL
) -> np.ndarray:
    """Per-image status: ``'tanımsız'`` (NaN), ``'özdeş'`` (``r >= 1 - ident_tol``), ``'farklı'``."""
    values = np.atleast_1d(np.asarray(r, dtype=np.float64))
    statuses = np.full(values.shape, "farklı", dtype="<U8")
    statuses[np.isnan(values)] = "tanımsız"
    statuses[values >= 1.0 - ident_tol] = "özdeş"
    return statuses


def divergence_summary(values: np.ndarray, alpha: float = 0.05) -> Dict[str, Any]:
    """B1 divergence summary over the defined images; ``status`` is the applicability label.

    ``f = n_farklı / n_tanımlı``; ``f_lower`` is the one-sided ``1 - alpha``
    Clopper-Pearson lower bound ``beta.ppf(alpha, k, n - k + 1)`` (``0.0`` for ``k = 0``).
    ``'uygulanabilir'`` iff ``f_lower > 0``. This is *not* the identity-check verdict: the
    caller keeps ``'sınanmadı'`` for a failed HiResCAM identity separately.
    """
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    defined = array[~np.isnan(array)]
    n = int(array.size)
    n_tanimli = int(defined.size)
    n_tanimsiz = n - n_tanimli
    statuses = classify_divergence(defined)
    n_ozdes = int(np.count_nonzero(statuses == "özdeş"))
    n_farkli = n_tanimli - n_ozdes
    if n_tanimli:
        median = float(np.median(defined))
        p25, p75 = (float(v) for v in np.percentile(defined, [25.0, 75.0]))
        p5, p95 = (float(v) for v in np.percentile(defined, [5.0, 95.0]))
        fraction = n_farkli / n_tanimli
        lower = (
            float(beta.ppf(alpha, n_farkli, n_tanimli - n_farkli + 1))
            if n_farkli
            else 0.0
        )
    else:
        median = p25 = p75 = p5 = p95 = None
        fraction = None
        lower = 0.0
    return {
        "n": n,
        "n_tanimsiz": n_tanimsiz,
        "n_tanimli": n_tanimli,
        "n_ozdes": n_ozdes,
        "n_farkli": n_farkli,
        "median": median,
        "iqr": [p25, p75],
        "p5": p5,
        "p95": p95,
        "f": fraction,
        "f_lower": lower,
        "status": "uygulanabilir" if lower > 0.0 else "uygulanamaz",
    }


def hirescam_identity(
    net: InferenceNet, x: torch.Tensor, rtol: float = 1.0e-4
) -> IdentityResult:
    """Check ``sum(A * dz/dA) == z - fc.bias`` in fp32 with autocast off (§9.5)."""
    if getattr(net, "head_type", None) != "draelos":
        raise ValueError(
            "the HiResCAM identity is defined for the Draelos head, got "
            f"head type {getattr(net, 'head_type', None)!r}"
        )
    batch = _as_batch(x, net)
    device_type = batch.device.type
    # torch 2.1 autocast supports cuda/cpu only; other backends (mps) never autocast here.
    guard = (
        torch.autocast(device_type=device_type, enabled=False)
        if device_type in ("cuda", "cpu")
        else contextlib.nullcontext()
    )
    with guard:
        activation, gradient, scores = _capture(net, batch, HEAD_CONV)
    raw = activation.astype(np.float64) * gradient.astype(np.float64)
    sum_raw = raw.reshape(raw.shape[0], -1).sum(axis=1)
    bias = float(net.head.fc.bias.detach().cpu())
    score_minus_bias = scores - bias
    tolerance = float(rtol) * np.maximum(1.0, np.abs(scores))
    ok = bool(np.all(np.abs(sum_raw - score_minus_bias) <= tolerance))
    return IdentityResult(sum_raw=sum_raw, score_minus_bias=score_minus_bias, ok=ok)


_LIBRARY_METHODS = {
    "g0": "gradcam",
    "gradcam": "gradcam",
    "hirescam": "hirescam",
    "layercam": "layercam",
}
_LIBRARY_CLASSES = {"gradcam": GradCAM, "hirescam": HiResCAM, "layercam": LayerCAM}


def library_map(
    net: InferenceNet,
    x: torch.Tensor,
    method: str,
    layer: str = HEAD_CONV,
) -> np.ndarray:
    """The grad-cam 1.5.4 map of one method: ``(B, img, img)`` in ``[0, 1]``.

    The library normalises per image and resizes to the input grid; this is the reference
    the local hooks are validated against, not the map the scores are computed from.
    """
    key = str(method).lower()
    if key not in _LIBRARY_METHODS:
        raise ValueError(
            f"unknown library method {method!r}; expected one of {sorted(_LIBRARY_METHODS)}"
        )
    module = resolve_layer(net, layer)
    batch = _as_batch(x, net)
    was_training = net.training
    net.eval()
    maps = None
    try:
        with _LIBRARY_CLASSES[_LIBRARY_METHODS[key]](
            model=net, target_layers=[module]
        ) as cam:
            targets = [ClassifierOutputTarget(0) for _ in range(batch.shape[0])]
            maps = cam(input_tensor=batch, targets=targets)
    finally:
        net.train(was_training)
        net.zero_grad(set_to_none=True)
    if maps is None:
        raise RuntimeError(
            f"grad-cam returned no map for layer {layer!r}; the layer never ran during "
            "the forward pass (pass the exported InferenceNet, not a wrapper that "
            "evaluates another copy of the weights)"
        )
    return np.asarray(maps, dtype=np.float32)
