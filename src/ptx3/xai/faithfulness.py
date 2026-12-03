"""Faithfulness: ROAD and deletion/insertion on the input grid (protocol §9.5, A5).

Both metrics perturb the image itself, so the CAM they consume must be on the input grid
(``geometry.to_input_grid`` moves it there with the configured rule). The atom grid is
**32 x 32 px blocks** (16 x 16 = 256 atoms on a 512 px input): every per-image map is
aggregated to its blocks by block mean, and all ranking/deletion happens on atoms, so the
removed amount is a whole number of blocks and is identical across methods.

ROAD direction. The CAM ranks atoms by relevance; ``deleted_percents`` is the share of
atoms removed, so ``10`` deletes the 10 % most relevant atoms (MoRF). grad-cam 1.5.4's
ROAD ``percentile`` is the **kept** percentage (``RemoveMostRelevantFirst`` masks the
values below the ``percentile`` of the map and imputes the rest), hence
``deleted_percents = 100 - kept``; that conversion happens in exactly one place
(:func:`kept_percentile`). Ranking ties are broken with a seeded jitter of
``1e-4 * randn`` added to the *atom* map before ranking, with the seed derived from
``(road seed, image_id, deleted percent)`` via :func:`road_tie_seed`, so the same image
gets the same tie order under every method.

The primary score is ROAD-MoRF averaged over the deleted fractions {10, 20, 30, 40, 50} %
(AOPC over that window); the full {10..90} % curve is reported as a secondary robustness
row. The reported curves are ``prob(perturbed) - prob(original)``, so MoRF is *negative*
when the map is faithful. **Sign flipping into "larger = more faithful" is done in the
analysis layer, not here.** Deletion/insertion AUCs keep their usual orientation
(deletion low, insertion high for a faithful map).

Imputation. ROAD's noisy linear imputer adds ``noise * randn`` with ``noise = 0.01``
**absolute**, which is only meaningful on ``[0, 1]`` inputs; both public entry points
therefore reject images outside ``[0, 1]`` (small float slack). The noise draw comes from
the global torch RNG, made reproducible by seeding it from ``(base seed, image_id,
deleted percent)`` with SHA-256 (:func:`road_noise_seed`) inside ``torch.random.fork_rng``,
which restores the caller's RNG state. The same seed on a different mask size does **not**
inject the same pixel noise, because the noise vector's length is the number of masked
pixels; this is a documented property of the imputer.

Deletion/insertion. Deletion replaces the top-ranked atoms with ``zero`` or the per-image
mean; insertion starts from a **Gaussian-blurred** canvas (``sigma`` ~ 11 px, kernel ~ 25 px
at 512, scaled with the image side - see :func:`blur_canvas`) and restores the top-ranked
atoms of the original image, so the curve starts at the blurred probability instead of an
unrealistic constant canvas. ``random_order_curve`` gives the random-order control on the
same atom grid and the same number of deleted atoms per step; its permutation is derived
from ``(seed, image_id, repetition)`` only, so it is shared by every method.
``random_order_road`` repeats the ROAD imputation at the same deleted shares with one
random atom order per image, so ROAD's primary/full curves have the same control.
"""

import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from pytorch_grad_cam.metrics.perturbation_confidence import (
    PerturbationConfidenceMetric,
    RemoveLeastRelevantFirst,
    RemoveMostRelevantFirst,
)
from pytorch_grad_cam.metrics.road import NoisyLinearImputer

from ptx3.model.heads import InferenceNet

BASELINES = ("zero", "mean")

#: Atom side in pixels on the 512 px reference input (protocol A5).
ATOM_PX = 32
#: Primary ROAD window: deleted share of atoms, AOPC over these points (protocol A5).
DEFAULT_DELETED_PERCENTS: Tuple[float, ...] = (10.0, 20.0, 30.0, 40.0, 50.0)
#: Full ROAD curve, reported as a secondary robustness row (protocol A5).
FULL_CURVE_DELETED_PERCENTS: Tuple[float, ...] = (
    10.0,
    20.0,
    30.0,
    40.0,
    50.0,
    60.0,
    70.0,
    80.0,
    90.0,
)
#: Absolute ROAD imputation noise, valid on [0, 1] images (grad-cam 1.5.4 default).
ROAD_NOISE = 0.01
#: Standard deviation of the ranking tie-break jitter added to the atom map.
TIE_JITTER = 1e-4
#: Insertion starting canvas: Gaussian sigma and kernel size at the 512 px reference.
INSERTION_BLUR_SIGMA = 11.0
INSERTION_BLUR_KERNEL = 25
BLUR_REFERENCE_SIZE = 512.0
#: Random-order baseline needs at least this many repetitions (protocol A5).
MIN_RANDOM_REPETITIONS = 5
#: ROAD's random-order control uses A5/M §15.13's fixed minimum of five repetitions,
#: the same count as the deletion/insertion control. The value is recorded in the
#: curve metadata so the record states the repetition count explicitly.
RANDOM_ROAD_REPETITIONS = MIN_RANDOM_REPETITIONS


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


def _check_unit_interval(batch: torch.Tensor, name: str = "x") -> None:
    """Reject inputs outside ``[0, 1]``: ROAD's absolute noise assumes that range."""
    low = float(batch.min())
    high = float(batch.max())
    if low < -1e-5 or high > 1.0 + 1e-5:
        raise ValueError(
            f"{name} must lie in [0, 1] for absolute-noise imputation, "
            f"got range [{low}, {high}]"
        )


def _check_atom_px(atom_px: int) -> int:
    if isinstance(atom_px, bool) or not isinstance(atom_px, (int, np.integer)):
        raise TypeError(f"atom_px must be an int, got {atom_px!r}")
    value = int(atom_px)
    if value < 1:
        raise ValueError(f"atom_px must be at least 1, got {atom_px!r}")
    return value


def _atom_grid(cams: np.ndarray, atom_px: int) -> np.ndarray:
    """Block-mean aggregation of ``(N, H, W)`` maps to ``(N, H//atom_px, W//atom_px)``."""
    array = np.asarray(cams, dtype=np.float32)
    if array.ndim != 3:
        raise ValueError(f"cams must be (N, H, W), got shape {array.shape}")
    count, height, width = array.shape
    if height % atom_px or width % atom_px:
        raise ValueError(
            f"input grid {height}x{width} is not a whole number of {atom_px}px atoms"
        )
    grid_h, grid_w = height // atom_px, width // atom_px
    blocks = array.reshape(count, grid_h, atom_px, grid_w, atom_px)
    return blocks.mean(axis=(2, 4), dtype=np.float64).astype(np.float32)


def _tile_atoms(atom_map: np.ndarray, atom_px: int) -> np.ndarray:
    """Nearest-neighbour upsampling of ``(N, gh, gw)`` atom maps to pixels."""
    array = np.asarray(atom_map, dtype=np.float32)
    return np.repeat(np.repeat(array, atom_px, axis=1), atom_px, axis=2)


def kept_percentile(deleted_percent: float) -> float:
    """grad-cam 1.5.4 ROAD ``percentile`` argument for a deleted share of atoms.

    ``RemoveMostRelevantFirst`` keeps the map values *below* the requested percentile
    and imputes the rest, so grad-cam's ``percentile`` is the **kept** percentage. This
    is the single place where ``deleted = 100 - kept`` is applied; never pass a deleted
    share to grad-cam directly.
    """
    value = float(deleted_percent)
    if not 0.0 < value < 100.0:
        raise ValueError(
            f"deleted_percent must be strictly between 0 and 100, got {value!r}"
        )
    return 100.0 - value


def road_noise_seed(base_seed: int, image_id: str, percentile: float) -> int:
    """Deterministic ROAD imputation-noise seed for one image and deleted percent.

    The material is SHA-256 based, not Python's ``hash()`` (which depends on
    ``PYTHONHASHSEED``). MoRF and LeRF use the same seed for the same image and deleted
    percent because the seed does not encode the perturbation direction.
    """
    if isinstance(base_seed, bool) or not isinstance(base_seed, int):
        raise TypeError(f"base_seed must be an int, got {base_seed!r}")
    material = "road|{}|{}|{:.6f}".format(
        int(base_seed), str(image_id), float(percentile)
    )
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def road_tie_seed(road_seed: int, image_id: str, percentile: float) -> int:
    """Seed of the ROAD ranking tie-break jitter for one image and deleted percent.

    Same SHA-256 discipline as :func:`road_noise_seed` but a distinct material
    (``road_seed|<image_id>|<percentile>``), so the tie order never collides with the
    imputation-noise draw. The jitter field depends only on this seed and the atom-grid
    shape, so every method ranking the same image uses the identical tie order.
    """
    if isinstance(road_seed, bool) or not isinstance(road_seed, int):
        raise TypeError(f"road_seed must be an int, got {road_seed!r}")
    material = "road_seed|{}|{}|{:.6f}".format(
        int(road_seed), str(image_id), float(percentile)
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


def road_removed_atoms(
    grid_h: int, grid_w: int, atom_px: int, deleted_percent: float
) -> Tuple[int, int]:
    """Atoms grad-cam really imputes for a deleted share: ``(MoRF, LeRF)`` counts.

    grad-cam thresholds the *pixel* map at ``np.percentile`` and imputes every pixel at
    or above it, so on a coarse atom grid the realised share is quantised (4 atoms: a
    requested 10 % removes 1 atom = 25 %, and a requested 90 % can leave no observed
    atom at all). The count depends on the atom ranking only, so a synthetic strictly
    increasing atom map reproduces it exactly, for any real map.
    """
    count = int(grid_h) * int(grid_w)
    ranks = (np.arange(1, count + 1, dtype=np.float32) / np.float32(count)).reshape(
        1, grid_h, grid_w
    )
    tiled = _tile_atoms(ranks, atom_px)[0]
    kept = kept_percentile(deleted_percent)
    removed = []
    for mask in (tiled, 1 - tiled):
        threshold = np.percentile(mask, kept)
        observed = int(np.count_nonzero(np.float32(mask < threshold))) // (atom_px**2)
        removed.append(count - observed)
    return removed[0], removed[1]


def _check_road_grid(
    height: int, width: int, atom_px: int, percents: Sequence[float]
) -> Dict[float, Tuple[float, float]]:
    """Fail fast on a grid where ROAD cannot honour a requested deleted share.

    Returns the realised deleted percent (MoRF, LeRF) per requested value. Raises when
    an imputation would have no observed atom (the linear system is then singular and
    the score meaningless) or would remove nothing.
    """
    grid_h, grid_w = height // atom_px, width // atom_px
    atoms = grid_h * grid_w
    realised: Dict[float, Tuple[float, float]] = {}
    for value in percents:
        morf, lerf = road_removed_atoms(grid_h, grid_w, atom_px, value)
        for name, removed in (("MoRF", morf), ("LeRF", lerf)):
            if removed <= 0 or removed >= atoms:
                raise ValueError(
                    f"ROAD at deleted_percent={value:g} on a {grid_h}x{grid_w} atom grid "
                    f"({atom_px}px atoms on {height}x{width}) would remove {removed} of "
                    f"{atoms} atoms ({name}); the imputer needs at least one observed "
                    "and one removed atom. Use a finer atom grid (larger input or "
                    "smaller atom_px)."
                )
        realised[value] = (100.0 * morf / atoms, 100.0 * lerf / atoms)
    return realised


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


def _road_metric(most_relevant_first: bool, kept: float) -> PerturbationConfidenceMetric:
    """grad-cam ROAD metric with the spec's explicit absolute-noise linear imputer."""
    imputer = NoisyLinearImputer(noise=ROAD_NOISE)
    if most_relevant_first:
        perturbation = RemoveMostRelevantFirst(kept, imputer)
    else:
        perturbation = RemoveLeastRelevantFirst(kept, imputer)
    return PerturbationConfidenceMetric(perturbation)


def _jittered_atom_map(
    cam: np.ndarray, atom_px: int, tie_seed: int
) -> np.ndarray:
    """Strictly ordered atom map: seeded ``1e-4 * randn`` jitter, then ranks.

    The jittered float64 values are replaced by their stable ranks scaled to (0, 1], so
    the map has no ties even when the CAM is so large that float32 would swallow the
    jitter. grad-cam only compares against a pixel percentile, so the ordering is all
    that matters and :func:`road_removed_atoms` predicts the removed atoms exactly.
    """
    atoms = _atom_grid(cam[None], atom_px)[0]
    generator = np.random.default_rng(int(tie_seed))
    jitter = TIE_JITTER * generator.standard_normal(atoms.shape)
    flat = (atoms.astype(np.float64) + jitter).reshape(-1)
    order = np.argsort(flat, kind="stable")
    ranks = np.empty(flat.size, dtype=np.float32)
    ranks[order] = np.arange(1, flat.size + 1, dtype=np.float32)
    return (ranks / np.float32(flat.size)).reshape(atoms.shape)


def _mean_over(curves: np.ndarray, union: np.ndarray, percents: Sequence[float]) -> np.ndarray:
    """Mean of ``curves`` (rows keyed by ``union``) over the requested percents."""
    index = {float(value): position for position, value in enumerate(union)}
    rows = [index[float(percent)] for percent in percents]
    return np.asarray(curves[rows], dtype=np.float64).mean(axis=0)


def _curve_rows(curves: np.ndarray, union: np.ndarray, percents: Sequence[float]) -> np.ndarray:
    index = {float(value): position for position, value in enumerate(union)}
    rows = [index[float(percent)] for percent in percents]
    return np.array(curves[rows], dtype=np.float64, copy=True)


def road_scores(
    net: InferenceNet,
    x: torch.Tensor,
    cams_input_grid: np.ndarray,
    deleted_percents: Sequence[float] = DEFAULT_DELETED_PERCENTS,
    seed: int = 0,
    image_ids: Optional[Sequence[str]] = None,
    *,
    return_curves: bool = False,
    full_curve: bool = True,
    atom_px: int = ATOM_PX,
) -> Dict[str, np.ndarray]:
    """ROAD MoRF/LeRF probability differences on the atom grid, one value per image.

    ``deleted_percents`` is the share of **atoms** removed (10 = the 10 % most relevant
    atoms for MoRF); the maps are aggregated to ``atom_px`` blocks first and ties are
    broken by the seeded jitter (see :func:`road_tie_seed`). The reported values are
    ``prob(perturbed) - prob(original)``: ``road_morf`` is negative when the map is
    faithful. **No sign flip happens here** - the analysis layer maps the sign.

    Keys (all shape ``(N,)`` except the curve arrays):

    - ``road_morf`` / ``road_lerf``: mean over the requested ``deleted_percents``
      (positional-compatibility behaviour; the default is the primary window).
    - ``road_morf_primary`` / ``road_lerf_primary``: mean over {10..50} %, the primary
      score of protocol A5.
    - ``road_morf_full`` / ``road_lerf_full``: mean over {10..90} %, the secondary
      robustness row (only when ``full_curve``).
    - with ``return_curves``: ``road_morf_curve`` / ``road_lerf_curve``
      ``(len(deleted_percents), N)``, ``road_deleted_percents``, and for the full curve
      ``road_morf_full_curve`` / ``road_lerf_full_curve`` ``(9, N)`` and
      ``road_full_deleted_percents``.

    Images are scored one at a time under their own derived seeds, so a batch call and
    separate single-image calls agree and the result never depends on call order. The
    full {10..90} % window is expensive at 512 px (the 90 % point imputes 90 % of the
    pixels); pass ``full_curve=False`` to skip it when only the primary row is needed.

    grad-cam thresholds a pixel percentile, so on a coarse atom grid the share it really
    removes is quantised to whole atoms. A grid where a requested share would leave no
    observed atom (or remove none) raises ``ValueError`` before any solve, and with
    ``return_curves`` the realised shares are returned as
    ``road_realized_deleted_percents_morf`` / ``_lerf`` (and ``road_full_realized_...``
    for the full window) - never assume the nominal one.
    """
    values = [float(percent) for percent in deleted_percents]
    if not values:
        raise ValueError("at least one ROAD deleted percent is required")
    for value in values:
        if not 0.0 < value < 100.0:
            raise ValueError(
                f"deleted percents must be strictly between 0 and 100, got {value!r}"
            )
    atom = _check_atom_px(atom_px)
    cams = _check_cams(np.asarray(cams_input_grid), x)
    batch = x.detach().to(device=_net_device(net), dtype=torch.float32)
    _check_unit_interval(batch)
    if image_ids is None:
        ids = [str(index) for index in range(int(batch.shape[0]))]
    else:
        ids = [str(image_id) for image_id in image_ids]
    if len(ids) != int(batch.shape[0]):
        raise ValueError(
            f"image_ids must name every image: got {len(ids)} for "
            f"{int(batch.shape[0])} image(s)"
        )
    _atom_grid(cams, atom)  # validate the atom grid before any expensive solve

    requested = sorted(dict.fromkeys(values))
    union = sorted(
        set(requested)
        | set(DEFAULT_DELETED_PERCENTS)
        | (set(FULL_CURVE_DELETED_PERCENTS) if full_curve else set())
    )
    realised = _check_road_grid(cams.shape[1], cams.shape[2], atom, union)
    union_array = np.asarray(union, dtype=np.float64)
    devices = _rng_devices(net)
    was_training = net.training
    net.eval()
    try:
        most = np.empty((len(union), len(ids)), dtype=np.float64)
        least = np.empty((len(union), len(ids)), dtype=np.float64)
        target = _ProbabilityTarget()
        for index, image_id in enumerate(ids):
            image = batch[index : index + 1]
            for position, value in enumerate(union):
                tiled = _tile_atoms(
                    _jittered_atom_map(
                        cams[index], atom, road_tie_seed(seed, image_id, value)
                    )[None],
                    atom,
                )
                noise_seed = road_noise_seed(seed, image_id, value)
                most[position, index] = _seeded_road(
                    _road_metric(True, kept_percentile(value)),
                    noise_seed,
                    devices,
                    image,
                    tiled,
                    target,
                    net,
                )
                least[position, index] = _seeded_road(
                    _road_metric(False, kept_percentile(value)),
                    noise_seed,
                    devices,
                    image,
                    tiled,
                    target,
                    net,
                )
    finally:
        net.train(was_training)

    result: Dict[str, np.ndarray] = {
        "road_morf": _mean_over(most, union_array, requested),
        "road_lerf": _mean_over(least, union_array, requested),
        "road_morf_primary": _mean_over(most, union_array, DEFAULT_DELETED_PERCENTS),
        "road_lerf_primary": _mean_over(least, union_array, DEFAULT_DELETED_PERCENTS),
    }
    if full_curve:
        result["road_morf_full"] = _mean_over(
            most, union_array, FULL_CURVE_DELETED_PERCENTS
        )
        result["road_lerf_full"] = _mean_over(
            least, union_array, FULL_CURVE_DELETED_PERCENTS
        )
    if return_curves:
        result["road_morf_curve"] = _curve_rows(most, union_array, requested)
        result["road_lerf_curve"] = _curve_rows(least, union_array, requested)
        result["road_deleted_percents"] = np.asarray(requested, dtype=np.float64)
        # Share of atoms grad-cam really imputed (quantised on coarse grids); equals the
        # request on the 512 px / 32 px production grid up to atom rounding.
        result["road_realized_deleted_percents_morf"] = np.asarray(
            [realised[v][0] for v in requested], dtype=np.float64
        )
        result["road_realized_deleted_percents_lerf"] = np.asarray(
            [realised[v][1] for v in requested], dtype=np.float64
        )
        if full_curve:
            result["road_morf_full_curve"] = _curve_rows(
                most, union_array, FULL_CURVE_DELETED_PERCENTS
            )
            result["road_lerf_full_curve"] = _curve_rows(
                least, union_array, FULL_CURVE_DELETED_PERCENTS
            )
            result["road_full_realized_deleted_percents_morf"] = np.asarray(
                [realised[v][0] for v in FULL_CURVE_DELETED_PERCENTS], dtype=np.float64
            )
            result["road_full_realized_deleted_percents_lerf"] = np.asarray(
                [realised[v][1] for v in FULL_CURVE_DELETED_PERCENTS], dtype=np.float64
            )
            result["road_full_deleted_percents"] = np.asarray(
                FULL_CURVE_DELETED_PERCENTS, dtype=np.float64
            )
    return result


def _gaussian_kernel_1d(
    kernel: int, sigma: float, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    coords = torch.arange(kernel, dtype=dtype, device=device) - (kernel - 1) / 2.0
    weights = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return weights / weights.sum()


def blur_canvas(
    x: torch.Tensor,
    sigma: Optional[float] = None,
    kernel: Optional[int] = None,
) -> torch.Tensor:
    """Gaussian-blurred copy of ``x``: the insertion starting canvas (protocol A5).

    The insertion curve begins from the image's low-pass version instead of a constant
    canvas, so the first point already carries the image's coarse content. Defaults
    scale with the image side: ``sigma = 11 px * side / 512`` and
    ``kernel = 25 px * side / 512`` (odd, at least 3), i.e. sigma ~ 11 px and a ~ 25 px
    kernel on a 512 px input. Separable convolution over channels with reflect padding;
    a ``[0, 1]`` image stays in ``[0, 1]``.
    """
    if not isinstance(x, torch.Tensor) or x.dim() != 4:
        raise ValueError("x must be a (B, C, H, W) tensor")
    batch = x.detach().to(dtype=torch.float32)
    channels, height, width = batch.shape[1], int(batch.shape[2]), int(batch.shape[3])
    side = float(max(height, width))
    sigma_value = (
        INSERTION_BLUR_SIGMA * side / BLUR_REFERENCE_SIZE if sigma is None else float(sigma)
    )
    if not np.isfinite(sigma_value) or sigma_value <= 0.0:
        raise ValueError(f"sigma must be a positive number, got {sigma_value!r}")
    kernel_value = (
        int(round(INSERTION_BLUR_KERNEL * side / BLUR_REFERENCE_SIZE))
        if kernel is None
        else int(kernel)
    )
    if kernel_value < 1:
        raise ValueError(f"kernel must be at least 1, got {kernel_value!r}")
    if kernel_value % 2 == 0:
        kernel_value += 1
    if kernel_value == 1:
        return batch.clone()
    pad = kernel_value // 2
    if pad >= min(height, width):
        raise ValueError(
            f"blur kernel {kernel_value} is larger than the {height}x{width} image"
        )
    weights = _gaussian_kernel_1d(kernel_value, sigma_value, batch.dtype, batch.device)
    rows = weights.view(1, 1, 1, kernel_value).expand(channels, 1, 1, kernel_value)
    cols = weights.view(1, 1, kernel_value, 1).expand(channels, 1, kernel_value, 1)
    padded = F.pad(batch, (pad, pad, pad, pad), mode="reflect")
    out = F.conv2d(padded, rows, groups=channels)
    return F.conv2d(out, cols, groups=channels)


def _atom_ranking(atom_map: np.ndarray) -> np.ndarray:
    """Per-image atom indices in descending relevance (stable, shape ``(N, n_atoms)``)."""
    count = atom_map.shape[0]
    return np.argsort(
        -atom_map.reshape(count, -1).astype(np.float64), axis=1, kind="stable"
    )


def _curves_from_orders(
    net: InferenceNet,
    batch: torch.Tensor,
    orders: np.ndarray,
    fractions: np.ndarray,
    fill: torch.Tensor,
    insertion_canvas: torch.Tensor,
    atom_px: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deletion/insertion curves (``(N, steps+1)``) for per-image atom orders.

    ``orders[i]`` lists atom indices in deletion order, so the first ``k`` entries are
    removed at fraction ``k / n_atoms``; insertion restores those same atoms from the
    original image onto ``insertion_canvas``.
    """
    count, _, height, width = batch.shape
    grid_h, grid_w = height // atom_px, width // atom_px
    atom_count = grid_h * grid_w
    if orders.shape != (count, atom_count):
        raise ValueError(
            f"orders must be ({count}, {atom_count}), got {orders.shape}"
        )
    deletion_curve = np.empty((count, len(fractions)), dtype=np.float64)
    insertion_curve = np.empty((count, len(fractions)), dtype=np.float64)
    device = batch.device
    with torch.no_grad():
        for step, fraction in enumerate(fractions):
            removed = min(int(round(float(fraction) * atom_count)), atom_count)
            atom_mask = np.zeros((count, atom_count), dtype=np.float32)
            if removed:
                np.put_along_axis(atom_mask, orders[:, :removed], 1.0, axis=1)
            pixel_mask = torch.from_numpy(
                _tile_atoms(atom_mask.reshape(count, grid_h, grid_w), atom_px) > 0.5
            ).to(device).unsqueeze(1)  # (B, 1, H, W): never broadcast over channels
            deletion_curve[:, step] = _probability(
                net, torch.where(pixel_mask, fill, batch)
            )
            insertion_curve[:, step] = _probability(
                net, torch.where(pixel_mask, batch, insertion_canvas)
            )
    return deletion_curve, insertion_curve


def _validate_curve_inputs(
    net: InferenceNet,
    x: torch.Tensor,
    cams_input_grid: np.ndarray,
    steps: int,
    baseline: str,
    atom_px: int,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray, int]:
    num_steps = int(steps)
    if num_steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    if baseline not in BASELINES:
        raise ValueError(f"baseline must be one of {BASELINES}, got {baseline!r}")
    if not isinstance(x, torch.Tensor) or x.dim() != 4:
        raise ValueError("x must be a (B, C, H, W) tensor")
    atom = _check_atom_px(atom_px)
    cams = _check_cams(np.asarray(cams_input_grid), x)
    batch = x.detach().to(device=_net_device(net), dtype=torch.float32)
    _check_unit_interval(batch)
    atoms = _atom_grid(cams, atom)
    return batch, cams, atoms, atom


def deletion_insertion(
    net: InferenceNet,
    x: torch.Tensor,
    cams_input_grid: np.ndarray,
    steps: int,
    baseline: str = "zero",
    *,
    atom_px: int = ATOM_PX,
    insertion_sigma: Optional[float] = None,
    insertion_kernel: Optional[int] = None,
    return_curves: bool = False,
) -> Dict[str, np.ndarray]:
    """Deletion/insertion AUC over the atom fraction, one value per image.

    Atoms (``atom_px`` blocks) are ranked by the input-grid CAM (descending, stable).
    Deletion replaces the top atoms with the baseline (``zero`` or the per-image mean);
    insertion restores them onto a **Gaussian-blurred** canvas (:func:`blur_canvas`).
    The curve is the sigmoid probability at ``steps + 1`` atom fractions
    ``0, 1/steps, ..., 1`` and the reported AUC is the trapezoid over that axis.

    Keys ``deletion_auc`` / ``insertion_auc`` keep their original names and shapes; with
    ``return_curves`` the per-step probabilities are added as ``deletion_curve`` /
    ``insertion_curve`` (``(N, steps+1)``) plus ``curve_fractions``.
    """
    batch, _, atoms, atom = _validate_curve_inputs(
        net, x, cams_input_grid, steps, baseline, atom_px
    )
    count = int(batch.shape[0])
    if baseline == "zero":
        fill = torch.zeros(count, 1, 1, 1, dtype=batch.dtype, device=batch.device)
    else:
        fill = batch.mean(dim=(1, 2, 3), keepdim=True)
    canvas = blur_canvas(batch, sigma=insertion_sigma, kernel=insertion_kernel)
    fractions = np.linspace(0.0, 1.0, int(steps) + 1)
    was_training = net.training
    net.eval()
    try:
        deletion_curve, insertion_curve = _curves_from_orders(
            net, batch, _atom_ranking(atoms), fractions, fill, canvas, atom
        )
    finally:
        net.train(was_training)
    result: Dict[str, np.ndarray] = {
        "deletion_auc": np.trapz(deletion_curve, x=fractions, axis=1),
        "insertion_auc": np.trapz(insertion_curve, x=fractions, axis=1),
    }
    if return_curves:
        result["deletion_curve"] = deletion_curve
        result["insertion_curve"] = insertion_curve
        result["curve_fractions"] = np.asarray(fractions, dtype=np.float64)
    return result


def random_order_seed(seed: int, image_id: str, repetition: int) -> int:
    """Seed of one random-order permutation (independent of the method's CAM)."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {seed!r}")
    material = "random_order|{}|{}|{}".format(int(seed), str(image_id), int(repetition))
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def random_order_road(
    net: InferenceNet,
    x: torch.Tensor,
    deleted_percents: Sequence[float] = DEFAULT_DELETED_PERCENTS,
    *,
    repetitions: int = RANDOM_ROAD_REPETITIONS,
    seed: int = 0,
    image_ids: Optional[Sequence[str]] = None,
    atom_px: int = ATOM_PX,
    full_curve: bool = True,
    return_curves: bool = False,
) -> Dict[str, np.ndarray]:
    """Random-order ROAD control at the same deleted shares and imputer as ROAD.

    ROAD ranks atoms by the CAM; this control ranks them by per-image random
    permutations derived from ``(seed, image_id, repetition)`` only, so every method
    shares the same orders and the control never reads a CAM. It calls
    :func:`road_scores` with each synthetic atom order, so the perturbation, the fixed
    percentages ({10..50} primary and the {10..90} secondary curve), the ``0.01``
    absolute noisy-linear imputation and the paired MoRF/LeRF seeds are identical to
    the method ROAD curves; only the atom ranking changes. ``repetitions`` must be at
    least A5/M §15.13's five and defaults to that minimum.

    Keys mirror the ROAD result plus the repetition axis:

    - ``random_road_morf`` / ``random_road_lerf``: primary AOPC mean over repetitions.
    - ``random_road_morf_full`` / ``random_road_lerf_full``: full-curve mean.
    - ``*_repeats``: ``(repetitions, N)`` per-repetition primary/full values.
    - with ``return_curves``: ``random_road_morf_curve`` etc.
      ``(repetitions, N, points)``, the deleted-percent grids and their realised
      shares (the same quantisation as the method curves on coarse atom grids).
    """
    num_repetitions = int(repetitions)
    if num_repetitions < MIN_RANDOM_REPETITIONS:
        raise ValueError(
            f"repetitions must be at least {MIN_RANDOM_REPETITIONS}, "
            f"got {repetitions!r}"
        )
    values = [float(percent) for percent in deleted_percents]
    if not values:
        raise ValueError("at least one ROAD deleted percent is required")
    for value in values:
        if not 0.0 < value < 100.0:
            raise ValueError(
                f"deleted percents must be strictly between 0 and 100, got {value!r}"
            )
    if not isinstance(x, torch.Tensor) or x.dim() != 4:
        raise ValueError("x must be a (B, C, H, W) tensor")
    atom = _check_atom_px(atom_px)
    batch = x.detach().to(device=_net_device(net), dtype=torch.float32)
    _check_unit_interval(batch)
    count, _, height, width = batch.shape
    if height % atom or width % atom:
        raise ValueError(
            f"input grid {height}x{width} is not a whole number of {atom}px atoms"
        )
    if image_ids is None:
        ids = [str(index) for index in range(count)]
    else:
        ids = [str(image_id) for image_id in image_ids]
    if len(ids) != count:
        raise ValueError(
            f"image_ids must name every image: got {len(ids)} for {count} image(s)"
        )
    grid_h, grid_w = height // atom, width // atom
    atom_count = grid_h * grid_w
    requested = sorted(dict.fromkeys(values))
    union = sorted(
        set(requested)
        | set(DEFAULT_DELETED_PERCENTS)
        | (set(FULL_CURVE_DELETED_PERCENTS) if full_curve else set())
    )
    realised = _check_road_grid(height, width, atom, union)
    requested_morf = np.empty(
        (num_repetitions, count, len(requested)), dtype=np.float64
    )
    requested_lerf = np.empty_like(requested_morf)
    full_points = len(FULL_CURVE_DELETED_PERCENTS) if full_curve else 0
    full_morf = (
        np.empty((num_repetitions, count, full_points), dtype=np.float64)
        if full_curve
        else None
    )
    full_lerf = np.empty_like(full_morf) if full_morf is not None else None
    primary_morf = np.empty((num_repetitions, count), dtype=np.float64)
    primary_lerf = np.empty_like(primary_morf)
    full_primary_morf = (
        np.empty((num_repetitions, count), dtype=np.float64)
        if full_curve
        else None
    )
    full_primary_lerf = (
        np.empty_like(full_primary_morf) if full_primary_morf is not None else None
    )
    maps = np.empty((count, height, width), dtype=np.float32)
    for repetition in range(num_repetitions):
        for index, image_id in enumerate(ids):
            generator = np.random.default_rng(
                random_order_seed(seed, image_id, repetition)
            )
            atoms = generator.permutation(atom_count).astype(np.float32)
            maps[index] = _tile_atoms(atoms.reshape(1, grid_h, grid_w), atom)[0]
        # A distinct image id per repetition gives the ROAD imputer its own paired
        # noise draw while keeping the same noise distribution and percentages.
        call_ids = [
            "{}|random-order-road|{}".format(image_id, repetition)
            for image_id in ids
        ]
        result = road_scores(
            net,
            batch,
            maps,
            requested,
            int(seed),
            call_ids,
            return_curves=True,
            full_curve=full_curve,
            atom_px=atom,
        )
        primary_morf[repetition] = np.asarray(
            result["road_morf_primary"], dtype=np.float64
        )
        primary_lerf[repetition] = np.asarray(
            result["road_lerf_primary"], dtype=np.float64
        )
        requested_morf[repetition] = np.asarray(
            result["road_morf_curve"], dtype=np.float64
        ).T
        requested_lerf[repetition] = np.asarray(
            result["road_lerf_curve"], dtype=np.float64
        ).T
        if full_morf is not None and full_lerf is not None:
            full_morf[repetition] = np.asarray(
                result["road_morf_full_curve"], dtype=np.float64
            ).T
            full_lerf[repetition] = np.asarray(
                result["road_lerf_full_curve"], dtype=np.float64
            ).T
            if full_primary_morf is not None and full_primary_lerf is not None:
                full_primary_morf[repetition] = np.asarray(
                    result["road_morf_full"], dtype=np.float64
                )
                full_primary_lerf[repetition] = np.asarray(
                    result["road_lerf_full"], dtype=np.float64
                )

    output: Dict[str, np.ndarray] = {
        "random_road_morf": primary_morf.mean(axis=0),
        "random_road_lerf": primary_lerf.mean(axis=0),
        "random_road_morf_repeats": primary_morf,
        "random_road_lerf_repeats": primary_lerf,
        "road_deleted_percents": np.asarray(requested, dtype=np.float64),
        "road_realized_deleted_percents_morf": np.asarray(
            [realised[value][0] for value in requested], dtype=np.float64
        ),
        "road_realized_deleted_percents_lerf": np.asarray(
            [realised[value][1] for value in requested], dtype=np.float64
        ),
    }
    if (
        full_morf is not None
        and full_lerf is not None
        and full_primary_morf is not None
        and full_primary_lerf is not None
    ):
        output["random_road_morf_full"] = full_primary_morf.mean(axis=0)
        output["random_road_lerf_full"] = full_primary_lerf.mean(axis=0)
        output["random_road_morf_full_repeats"] = full_primary_morf
        output["random_road_lerf_full_repeats"] = full_primary_lerf
        output["road_full_deleted_percents"] = np.asarray(
            FULL_CURVE_DELETED_PERCENTS, dtype=np.float64
        )
        output["road_full_realized_deleted_percents_morf"] = np.asarray(
            [realised[value][0] for value in FULL_CURVE_DELETED_PERCENTS],
            dtype=np.float64,
        )
        output["road_full_realized_deleted_percents_lerf"] = np.asarray(
            [realised[value][1] for value in FULL_CURVE_DELETED_PERCENTS],
            dtype=np.float64,
        )
    if return_curves:
        output["random_road_morf_curve"] = requested_morf
        output["random_road_lerf_curve"] = requested_lerf
        if full_morf is not None and full_lerf is not None:
            output["random_road_morf_full_curve"] = full_morf
            output["random_road_lerf_full_curve"] = full_lerf
    return output


def random_order_curve(
    net: InferenceNet,
    x: torch.Tensor,
    steps: int,
    baseline: str = "zero",
    *,
    repetitions: int = MIN_RANDOM_REPETITIONS,
    seed: int = 0,
    image_ids: Optional[Sequence[str]] = None,
    atom_px: int = ATOM_PX,
    insertion_sigma: Optional[float] = None,
    insertion_kernel: Optional[int] = None,
    return_curves: bool = False,
) -> Dict[str, np.ndarray]:
    """Random-order deletion/insertion baseline on the same atom grid and the same k.

    The control for ROAD/deletion (protocol A5): at every step the same number of atoms
    as the CAM curve is removed, but the order is a per-image permutation derived from
    ``(seed, image_id, repetition)`` only - it never reads a CAM, so every method shares
    it. ``repetitions`` must be at least 5; the reported AUCs are the mean over the
    repetitions and the per-repetition values are kept.

    Keys: ``random_deletion_auc`` / ``random_insertion_auc`` ``(N,)`` (mean over
    repetitions), ``random_deletion_auc_repeats`` / ``random_insertion_auc_repeats``
    ``(repetitions, N)``; with ``return_curves`` also ``random_deletion_curve`` /
    ``random_insertion_curve`` ``(repetitions, N, steps+1)`` and ``curve_fractions``.
    """
    num_repetitions = int(repetitions)
    if num_repetitions < MIN_RANDOM_REPETITIONS:
        raise ValueError(
            f"repetitions must be at least {MIN_RANDOM_REPETITIONS}, "
            f"got {repetitions!r}"
        )
    num_steps = int(steps)
    if num_steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    if baseline not in BASELINES:
        raise ValueError(f"baseline must be one of {BASELINES}, got {baseline!r}")
    if not isinstance(x, torch.Tensor) or x.dim() != 4:
        raise ValueError("x must be a (B, C, H, W) tensor")
    atom = _check_atom_px(atom_px)
    batch = x.detach().to(device=_net_device(net), dtype=torch.float32)
    _check_unit_interval(batch)
    count, _, height, width = batch.shape
    if height % atom or width % atom:
        raise ValueError(
            f"input grid {height}x{width} is not a whole number of {atom}px atoms"
        )
    if image_ids is None:
        ids = [str(index) for index in range(count)]
    else:
        ids = [str(image_id) for image_id in image_ids]
    if len(ids) != count:
        raise ValueError(
            f"image_ids must name every image: got {len(ids)} for {count} image(s)"
        )
    atom_count = (height // atom) * (width // atom)
    if baseline == "zero":
        fill = torch.zeros(count, 1, 1, 1, dtype=batch.dtype, device=batch.device)
    else:
        fill = batch.mean(dim=(1, 2, 3), keepdim=True)
    canvas = blur_canvas(batch, sigma=insertion_sigma, kernel=insertion_kernel)
    fractions = np.linspace(0.0, 1.0, num_steps + 1)
    deletion_auc = np.empty((num_repetitions, count), dtype=np.float64)
    insertion_auc = np.empty((num_repetitions, count), dtype=np.float64)
    deletion_curves: Optional[np.ndarray] = (
        np.empty((num_repetitions, count, num_steps + 1), dtype=np.float64)
        if return_curves
        else None
    )
    insertion_curves: Optional[np.ndarray] = (
        np.empty((num_repetitions, count, num_steps + 1), dtype=np.float64)
        if return_curves
        else None
    )
    was_training = net.training
    net.eval()
    try:
        for repetition in range(num_repetitions):
            orders = np.empty((count, atom_count), dtype=np.int64)
            for index, image_id in enumerate(ids):
                generator = np.random.default_rng(
                    random_order_seed(seed, image_id, repetition)
                )
                orders[index] = generator.permutation(atom_count)
            deletion_curve, insertion_curve = _curves_from_orders(
                net, batch, orders, fractions, fill, canvas, atom
            )
            deletion_auc[repetition] = np.trapz(
                deletion_curve, x=fractions, axis=1
            )
            insertion_auc[repetition] = np.trapz(
                insertion_curve, x=fractions, axis=1
            )
            if deletion_curves is not None and insertion_curves is not None:
                deletion_curves[repetition] = deletion_curve
                insertion_curves[repetition] = insertion_curve
    finally:
        net.train(was_training)
    result: Dict[str, np.ndarray] = {
        "random_deletion_auc": deletion_auc.mean(axis=0),
        "random_insertion_auc": insertion_auc.mean(axis=0),
        "random_deletion_auc_repeats": deletion_auc,
        "random_insertion_auc_repeats": insertion_auc,
    }
    if deletion_curves is not None and insertion_curves is not None:
        result["random_deletion_curve"] = deletion_curves
        result["random_insertion_curve"] = insertion_curves
        result["curve_fractions"] = np.asarray(fractions, dtype=np.float64)
    return result
