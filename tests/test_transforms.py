"""V2: transform composition (stage-2 pixels + optional P + optional normalisation)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torchvision import transforms

from ptx3.config import compose_recipe, load_candidate, load_common
from ptx3.transforms import (
    Photometric,
    build_eval_transform,
    build_train_transform,
)
from sharpness_matters.ptx.corrected import preprocess

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _recipe(identifier="D01", img_size=64, **overrides):
    common = load_common(CONFIG_DIR / "common.yaml")
    candidate = load_candidate(CONFIG_DIR / "candidates" / f"{identifier}.yaml")
    recipe = compose_recipe(common, candidate).to_dict()
    recipe["img_size"] = img_size
    for dotted, value in overrides.items():
        node = recipe
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    return recipe


def _image(seed=0, size=64):
    return np.random.RandomState(seed).rand(size, size).astype(np.float32)


def test_eval_transform_is_pixel_equal_to_stage2():
    recipe = _recipe("D02", img_size=64)
    image = _image()
    expected = preprocess.eval_transform(64)(image)
    actual = build_eval_transform(recipe)(image)
    assert torch.equal(expected, actual)
    assert [type(step).__name__ for step in build_eval_transform(recipe).transforms] == [
        "ToTensor",
        "Resize",
    ]


def test_train_transform_starts_with_stage2_geometry():
    recipe = _recipe("D02", img_size=64)
    built = build_train_transform(recipe)
    stage2 = list(preprocess.train_transform(64).transforms)
    assert [type(step) for step in built.transforms[: len(stage2)]] == [
        type(step) for step in stage2
    ]
    # P is appended after the geometric steps.
    assert isinstance(built.transforms[len(stage2)], Photometric)


def test_train_transform_without_p_has_no_photometric():
    recipe = _recipe("D01", img_size=64)
    built = build_train_transform(recipe)
    assert not any(isinstance(step, Photometric) for step in built.transforms)
    assert len(built.transforms) == len(
        list(preprocess.train_transform(64).transforms)
    )


def _all_p(photometric):
    """A copy of the P config where every step fires."""
    fired = {key: dict(value) for key, value in photometric.items() if isinstance(value, dict)}
    for key in fired:
        fired[key]["p"] = 1.0
    fired["order"] = list(photometric["order"])
    fired["clamp"] = list(photometric["clamp"])
    return fired


def test_photometric_p1_changes_and_clamps_to_unit_range():
    recipe = _recipe("D02", img_size=16)
    photometric = Photometric(_all_p(recipe["photometric"]))
    image = torch.rand(1, 16, 16)
    torch.manual_seed(0)
    output = photometric(image)
    assert not torch.equal(output, image)
    assert float(output.min()) >= 0.0
    assert float(output.max()) <= 1.0
    # Out-of-range inputs are brought back into [0, 1] by the after-step clamp.
    wild = torch.full((1, 16, 16), 1.4)
    torch.manual_seed(0)
    clamped = photometric(wild)
    assert float(clamped.max()) <= 1.0 and float(clamped.min()) >= 0.0


def test_photometric_p0_is_identity():
    recipe = _recipe("D02", img_size=16)
    off = {key: dict(value) for key, value in recipe["photometric"].items() if isinstance(value, dict)}
    for value in off.values():
        value["p"] = 0.0
    off["order"] = list(recipe["photometric"]["order"])
    off["clamp"] = list(recipe["photometric"]["clamp"])
    photometric = Photometric(off)
    image = torch.rand(1, 16, 16)
    assert torch.equal(photometric(image), image)


def test_photometric_respects_order():
    recipe = _recipe("D02", img_size=16)
    gamma = _all_p(recipe["photometric"])
    gamma["order"] = ["gamma"]
    brightness = _all_p(recipe["photometric"])
    brightness["order"] = ["brightness"]
    image = torch.rand(1, 16, 16)
    torch.manual_seed(3)
    first = Photometric(gamma)(image)
    torch.manual_seed(3)
    second = Photometric(brightness)(image)
    assert not torch.equal(first, second)


def test_photometric_rejects_non_tensor():
    recipe = _recipe("D02", img_size=16)
    with pytest.raises(TypeError):
        Photometric(recipe["photometric"])(_image(size=16))


def test_imagenet_gray_normalisation_is_the_last_step():
    recipe = _recipe("D01", img_size=64, **{"input.normalization": "imagenet_gray"})
    built = build_eval_transform(recipe)
    assert isinstance(built.transforms[-1], transforms.Normalize)
    image = _image()
    expected = preprocess.eval_transform(64)(image)
    expected = transforms.Normalize([0.449], [0.226])(expected)
    assert torch.equal(built(image), expected)


def test_unknown_normalization_is_rejected():
    recipe = _recipe("D01", img_size=64, **{"input.normalization": "zscore"})
    with pytest.raises(ValueError, match="normalization"):
        build_eval_transform(recipe)
