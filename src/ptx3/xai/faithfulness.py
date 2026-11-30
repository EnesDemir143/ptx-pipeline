"""Faithfulness: ROAD and deletion/insertion on the input grid (protocol §9.5).

Both metrics perturb the image itself, so the CAM they consume must be on the input grid
(``geometry.to_input_grid`` moves it there with the configured rule).

Scores are the sigmoid probability of the single logit, the quantity the deployment rule
``prob >= tau`` acts on (§5.3). Sigmoid is monotone, so ROAD's percentile ranking of the
CAM is unchanged; only the unit of the reported difference changes, from logit to
probability, which keeps ``road_morf``/``road_lerf`` comparable with the deletion and
insertion curves of the same image.

ROAD's linear imputer adds ``noise * randn`` to the reconstructed pixels, i.e. it draws
from the global torch RNG. That draw is made reproducible here: the seed is derived from
``(base seed, image_id, percentile)`` with SHA-256, so the same image gets the same noise
under every method and in either call order, and the global RNG state is left untouched
(``torch.random.fork_rng``). The same seed on a different mask size does **not** inject
the same pixel noise, because the noise vector's length is the number of masked pixels;
this is a documented property of the imputer, not something the seeding removes.
"""

import hashlib
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from pytorch_grad_cam.metrics.road import (
    ROADLeastRelevantFirst,
    ROADMostRelevantFirst,
)

from ptx3.model.heads import InferenceNet

BASELINES = ("zero", "mean")


def _net_device(net: torch.nn.Module) -> torch.device:
    """Device of the network's weights (CPU for a parameter-free module)."""
    for param in net.parameters():
        return param.device
    return torch.device("cpu")


class _ProbabilityTarget:
    """``sigmoid(logit)`` of the single output row grad-cam hands to a target."""

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(model_output).reshape(-1)[0]


def _probability(net: InferenceNet, batch: torch.Tensor) -> np.ndarray:
    """Per-image sigmoid probability of a ``(B, 1)`` logit batch."""
    logits = net(batch)
    if logits.dim() != 2 or logits.shape[1] != 1:
        raise ValueError(
            f"network must return one logit per image, got shape {tuple(logits.shape)}"
        )
    return torch.sigmoid(logits).detach().cpu().numpy().astype(np.float64).reshape(-1)


def _check_cams(cams: np.ndarray, x: torch.Tensor) -> np.ndarray:
    array = np.asarray(cams, dtype=np.float32)
    expected = (int(x.shape[0]), int(x.shape[-2]), int(x.shape[-1]))
    if array.shape != expected:
        raise ValueError(
            f"cams must live on the input grid with shape {expected}, got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("cams contain non-finite values")
    return array


def road_noise_seed(base_seed: int, image_id: str, percentile: float) -> int:
    """Deterministic ROAD imputation-noise seed for one image and percentile.

    The material is SHA-256 based, not Python's ``hash()`` (which depends on
    ``PYTHONHASHSEED``). MoRF and LeRF use the same seed for the same image and
    percentile because the seed does not encode the perturbation direction.
    """
    if isinstance(base_seed, bool) or not isinstance(base_seed, int):
        raise TypeError(f"base_seed must be an int, got {base_seed!r}")
    material = "road|{}|{}|{:.6f}".format(
        int(base_seed), str(image_id), float(percentile)
    )
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def _rng_devices(net: torch.nn.Module) -> List[int]:
    """CUDA device index whose RNG ``fork_rng`` must restore (empty for CPU)."""
    device = _net_device(net)
    if device.type != "cuda":
        return []
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    return [int(index)]


def _seed_rngs(noise_seed: int, devices: List[int]) -> None:
    """Seed the CPU generator and the forked CUDA devices only.

    ``torch.manual_seed`` would also reseed every CUDA device, including ones
    ``fork_rng`` does not restore; these two calls touch exactly the RNGs inside the
    ``fork_rng`` scope.
    """
    torch.random.default_generator.manual_seed(noise_seed)
    for index in devices:
        torch.cuda.default_generators[index].manual_seed(noise_seed)


def _seeded_road(
    metric: Any,
    noise_seed: int,
    devices: List[int],
    batch: torch.Tensor,
    cams: np.ndarray,
    target: Any,
    net: InferenceNet,
) -> float:
    """One seeded ROAD call; the global torch RNG state is restored afterwards."""
    with torch.random.fork_rng(devices=devices):
        _seed_rngs(noise_seed, devices)
        score = metric(batch, cams, [target], net)
    return float(np.asarray(score, dtype=np.float64).reshape(-1)[0])


def road_scores(
    net: InferenceNet,
    x: torch.Tensor,
    cams_input_grid: np.ndarray,
    percentiles: Sequence[float],
    seed: int,
    image_ids: Sequence[str],
) -> Dict[str, np.ndarray]:
    """ROAD MoRF/LeRF probability differences, one value per image.

    Each percentile removes that share of pixels (most or least relevant first) and
    imputes them; the reported value is ``prob(perturbed) - prob(original)``, averaged
    over the requested percentiles (grad-cam's ``ROAD*FirstAverage`` definition).

    Images are scored one at a time under their own derived seed, so a batch call and
    separate single-image calls agree and the result never depends on call order.
    """
    values = [float(percentile) for percentile in percentiles]
    if not values:
        raise ValueError("at least one ROAD percentile is required")
    cams = _check_cams(np.asarray(cams_input_grid), x)
    batch = x.detach().to(device=_net_device(net), dtype=torch.float32)
    ids = [str(image_id) for image_id in image_ids]
    if len(ids) != int(batch.shape[0]):
        raise ValueError(
            f"image_ids must name every image: got {len(ids)} for "
            f"{int(batch.shape[0])} image(s)"
        )
    devices = _rng_devices(net)
    was_training = net.training
    net.eval()
    try:
        most = np.empty((len(values), len(ids)), dtype=np.float64)
        least = np.empty((len(values), len(ids)), dtype=np.float64)
        for index, image_id in enumerate(ids):
            image = batch[index : index + 1]
            cam = cams[index : index + 1]
            target = _ProbabilityTarget()
            for position, value in enumerate(values):
                noise_seed = road_noise_seed(seed, image_id, value)
                most[position, index] = _seeded_road(
                    ROADMostRelevantFirst(percentile=value),
                    noise_seed,
                    devices,
                    image,
                    cam,
                    target,
                    net,
                )
                least[position, index] = _seeded_road(
                    ROADLeastRelevantFirst(percentile=value),
                    noise_seed,
                    devices,
                    image,
                    cam,
                    target,
                    net,
                )
    finally:
        net.train(was_training)
    return {
        "road_morf": np.mean(most, axis=0),
        "road_lerf": np.mean(least, axis=0),
    }


def deletion_insertion(
    net: InferenceNet,
    x: torch.Tensor,
    cams_input_grid: np.ndarray,
    steps: int,
    baseline: str = "zero",
) -> Dict[str, np.ndarray]:
    """Deletion/insertion AUC over the pixel fraction, one value per image.

    Pixels are ranked by the input-grid CAM (descending, stable). Deletion replaces the
    top fraction with the baseline; insertion restores them onto a baseline image. The
    curve is the sigmoid probability at ``steps + 1`` fractions ``0, 1/steps, ..., 1``
    and the reported AUC is the trapezoid over the fraction axis.
    """
    num_steps = int(steps)
    if num_steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    if baseline not in BASELINES:
        raise ValueError(f"baseline must be one of {BASELINES}, got {baseline!r}")
    if not isinstance(x, torch.Tensor) or x.dim() != 4:
        raise ValueError("x must be a (B, C, H, W) tensor")
    cams = _check_cams(np.asarray(cams_input_grid), x)
    batch = x.detach().to(device=_net_device(net), dtype=torch.float32)
    batch_size, _, height, width = batch.shape
    if baseline == "zero":
        fill = torch.zeros(
            batch_size, 1, 1, 1, dtype=batch.dtype, device=batch.device
        )
    else:
        fill = batch.mean(dim=(1, 2, 3), keepdim=True)
    pixels = height * width
    ranking = np.argsort(-cams.reshape(batch_size, -1), axis=1, kind="stable")
    fractions = np.linspace(0.0, 1.0, num_steps + 1)
    deletion_curve = np.empty((batch_size, num_steps + 1), dtype=np.float64)
    insertion_curve = np.empty((batch_size, num_steps + 1), dtype=np.float64)
    was_training = net.training
    net.eval()
    try:
        with torch.no_grad():
            for step in range(num_steps + 1):
                keep = int(round(float(fractions[step]) * pixels))
                mask = np.zeros((batch_size, pixels), dtype=bool)
                if keep:
                    np.put_along_axis(mask, ranking[:, :keep], True, axis=1)
                mask_tensor = torch.from_numpy(mask).reshape(
                    batch_size, 1, height, width
                ).to(batch.device)
                deletion_curve[:, step] = _probability(
                    net, torch.where(mask_tensor, fill, batch)
                )
                insertion_curve[:, step] = _probability(
                    net, torch.where(mask_tensor, batch, fill)
                )
    finally:
        net.train(was_training)
    return {
        "deletion_auc": np.trapz(deletion_curve, x=fractions, axis=1),
        "insertion_auc": np.trapz(insertion_curve, x=fractions, axis=1),
    }
