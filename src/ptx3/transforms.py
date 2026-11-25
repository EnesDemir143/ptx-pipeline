"""Train/eval transforms: stage-2 preprocessing + optional P + optional normalisation.

Geometric augmentation is stage 2's `train_transform` (ToTensor, Resize, hflip p=0.5,
RandomRotation(15)) unchanged (protokol §13.4.2 madde 21). Photometric augmentation
(P) runs after the geometric steps on the `[0,1]` tensor and clamps after every
step; it is only ever part of the training transform. `imagenet_gray` adds one
Normalize as the last step; the default (`none`) leaves stage 2's pixel policy
untouched, so the eval transform is pixel-identical to `preprocess.eval_transform`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple, Union

import torch
from torch import nn
from torchvision import transforms

from sharpness_matters.ptx.corrected import preprocess

# ImageNet-1k mean/std, averaged over RGB -> one channel (grayscale input).
_IMAGENET_GRAY_MEAN = [0.449]
_IMAGENET_GRAY_STD = [0.226]

_PHOTOMETRIC_STEPS = ("gamma", "contrast", "brightness")


def _recipe_dict(recipe: Union[Dict[str, Any], Any]) -> Dict[str, Any]:
    """Recipe dict from a `ptx3.config.Recipe` or a plain dict."""
    if hasattr(recipe, "to_dict"):
        return recipe.to_dict()
    return recipe


class Photometric(nn.Module):
    """P: gamma / contrast / brightness on a `[0,1]` tensor (protokol §8.4.2 P).

    Each step is applied with its own probability and the tensor is clamped to
    `clamp` after every step, so the output never leaves the training range. The
    random draws come from torch's global RNG (`pl.seed_everything` seeds it).
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.order: List[str] = [str(step) for step in config["order"]]
        unknown = [step for step in self.order if step not in _PHOTOMETRIC_STEPS]
        if unknown:
            raise ValueError(
                f"photometric.order names unknown step(s) {unknown}; "
                f"expected a subset of {list(_PHOTOMETRIC_STEPS)}"
            )
        clamp = config["clamp"]
        self.clamp: Tuple[float, float] = (float(clamp[0]), float(clamp[1]))
        if self.clamp[0] > self.clamp[1]:
            raise ValueError(f"photometric.clamp: {self.clamp} is empty")
        params: Dict[str, Tuple[float, Tuple[float, float]]] = {}
        for step in self.order:
            low, high = config[step]["range"]
            params[step] = (float(config[step]["p"]), (float(low), float(high)))
        self.params = params

    def _apply_step(self, x: torch.Tensor, step: str, low: float, high: float) -> torch.Tensor:
        value = float(torch.empty(1).uniform_(low, high))
        if step == "gamma":
            return torch.pow(x, value)
        if step == "contrast":
            mean = x.mean()
            return (x - mean) * value + mean
        return x + value  # brightness

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(x):
            raise TypeError(
                "Photometric runs on the post-ToTensor tensor; got "
                f"{type(x).__name__}"
            )
        for step in self.order:
            probability, (low, high) = self.params[step]
            if float(torch.rand(1)) >= probability:
                continue
            x = self._apply_step(x, step, low, high)
            x = x.clamp(min=self.clamp[0], max=self.clamp[1])
        return x


def _normalization_steps(normalization: str) -> List[Any]:
    if normalization == "none":
        return []
    if normalization == "imagenet_gray":
        return [transforms.Normalize(_IMAGENET_GRAY_MEAN, _IMAGENET_GRAY_STD)]
    raise ValueError(
        f"input.normalization {normalization!r} is not one of "
        "['none', 'imagenet_gray']"
    )


def build_train_transform(recipe: Union[Dict[str, Any], Any]) -> transforms.Compose:
    """Stage-2 train transform + P (when enabled) + normalisation (when enabled)."""
    config = _recipe_dict(recipe)
    steps: List[Any] = list(
        preprocess.train_transform(int(config["img_size"])).transforms
    )
    if bool(config["photometric_enabled"]):
        steps.append(Photometric(config["photometric"]))
    steps.extend(_normalization_steps(str(config["input"]["normalization"])))
    return transforms.Compose(steps)


def build_eval_transform(recipe: Union[Dict[str, Any], Any]) -> transforms.Compose:
    """Stage-2 eval transform + normalisation (when enabled); no augmentation."""
    config = _recipe_dict(recipe)
    steps: List[Any] = list(
        preprocess.eval_transform(int(config["img_size"])).transforms
    )
    steps.extend(_normalization_steps(str(config["input"]["normalization"])))
    return transforms.Compose(steps)
