"""Model cost measurement for the selection tie-break and for the cost table (§8.4.3).

The selection tie-break (`ptx3.select.ranking_key`) compares the total *training*
FLOPs of a candidate, never wall-clock and never the number of trainable parameters:
``cost_total = sum_f train_images_f * 3 * F_fwd`` with ``train_images_f`` the images
that actually entered fold ``f``'s training loop (counted per micro-batch, so a
partial tail batch or an incomplete accumulation window is not rounded up) and
``F_fwd = 2 * MACs`` of the full model (head included) at the recipe's evaluation
resolution. `forward_macs` locks the MAC count to ptflops 0.7.3's ``pytorch``
backend and `cross_check_forward_flops` re-counts the same forward with
``torch.utils.flop_counter`` so a >5 % disagreement is recorded rather than hidden.

Measurement protocol (locked before the first full CV): warm-up of at least 10
iterations **and** at least 1 s; measurement in blocks of 50 iterations, at least 5
blocks, stopping once IQR/median <= 0.10 or the 60 s per-block budget is spent; the
reported statistic is the median of the block medians with the IQR across them.
Latency is batch 1 (p50 and p90); throughput is batch 16 as total images / total
measured time. Peak memory is ``max_memory_allocated`` **and**
``max_memory_reserved`` after ``reset_peak_memory_stats``. CPU-only hosts record
``None`` for every CUDA field.

`python -m ptx3.cost --candidate configs/candidates/D01.yaml` prints the whole
record (hardware, FLOPs, latency, throughput, peak memory) as JSON; it is a
measurement tool, not part of `cli.py`.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from ptflops import get_model_complexity_info
from torch.utils.flop_counter import FlopCounterMode

from ptx3.provenance import environment

INPUT_SIZE = (3, 512, 512)
BLOCK_ITERATIONS = 50
MIN_BLOCKS = 5
MAX_BLOCK_SECONDS = 60.0
MAX_IQR_RATIO = 0.10
WARMUP_ITERATIONS = 10
WARMUP_SECONDS = 1.0


def _as_input_size(input_size: Sequence[int]) -> Tuple[int, int, int]:
    channels, height, width = (int(value) for value in input_size)
    if channels < 1 or height < 1 or width < 1:
        raise ValueError(f"input_size must be positive (C, H, W), got {tuple(input_size)}")
    return channels, height, width


def forward_macs(model: torch.nn.Module, input_size: Sequence[int] = INPUT_SIZE) -> int:
    """MACs of one forward pass, from ptflops 0.7.3's locked ``pytorch`` backend.

    ptflops counts convolution and linear operators only and includes the bias term
    (one extra MAC per output element) when a layer has one. The model is switched to
    eval mode for the count and its mode is restored afterwards; the weights are not
    touched and no gradient is built.
    """
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            macs, _params = get_model_complexity_info(
                model,
                _as_input_size(input_size),
                as_strings=False,
                print_per_layer_stat=False,
                backend="pytorch",
            )
    finally:
        model.train(was_training)
    if macs is None:
        raise RuntimeError("ptflops returned no MAC count for this model")
    return int(macs)


def forward_flops(model: torch.nn.Module, input_size: Sequence[int] = INPUT_SIZE) -> int:
    """``2 * MACs``: multiply and accumulate are counted as two FLOPs."""
    return 2 * forward_macs(model, input_size)


def cross_check_forward_flops(
    model: torch.nn.Module,
    input_size: Sequence[int] = INPUT_SIZE,
    tolerance: float = 0.05,
) -> Dict[str, Any]:
    """Re-count one forward with ``torch.utils.flop_counter`` and compare to ptflops.

    Returns the two totals and their relative difference. A difference above
    ``tolerance`` (5 %) is flagged with ``exceeds_tolerance`` so the cost table can
    record it instead of silently accepting one of the two counts.
    """
    channels, height, width = _as_input_size(input_size)
    macs = forward_macs(model, (channels, height, width))
    flops = 2 * macs
    was_training = model.training
    device = next(model.parameters(), torch.empty(0)).device
    model.eval()
    try:
        with torch.no_grad():
            dummy = torch.zeros(1, channels, height, width, device=device)
            with FlopCounterMode(display=False) as counter:
                model(dummy)
            counter_flops = int(counter.get_total_flops())
    finally:
        model.train(was_training)
    denominator = max(abs(flops), 1)
    relative = abs(counter_flops - flops) / float(denominator)
    return {
        "macs": int(macs),
        "flops": int(flops),
        "flop_counter_flops": counter_flops,
        "relative_difference": float(relative),
        "exceeds_tolerance": bool(relative > float(tolerance)),
    }


def training_cost_total(
    folds: Sequence[Dict[str, Any]],
    forward_flops_value: int,
) -> int:
    """Total training FLOPs over folds: ``sum_f train_images_f * 3 * F_fwd``.

    ``train_images_f`` is the number of images that actually passed through the
    training loop in fold ``f`` (counted per micro-batch), so a partial final
    minibatch, an incomplete gradient-accumulation window or a limited run is never
    rounded up to a nominal ``optimizer_steps x batch`` product. ``3`` is one
    forward plus two backward passes per image.
    """
    flops = int(forward_flops_value)
    if flops < 1:
        raise ValueError(f"forward FLOPs must be >= 1, got {forward_flops_value!r}")
    total = 0
    for entry in folds:
        images = int(entry["train_images"])
        if images < 0:
            raise ValueError(f"train_images must be >= 0, got {images}")
        total += images * 3 * flops
    return int(total)


def _quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile (the usual ``(n - 1) * q`` definition)."""
    if not values:
        raise ValueError("quantile of an empty sequence")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * float(q)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _median(values: Sequence[float]) -> float:
    return _quantile(values, 0.5)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_blocks(
    run_once: Any,
    device: torch.device,
    timer: Any,
    block_iterations: int,
    min_blocks: int,
    max_block_seconds: float,
    max_iqr_ratio: float,
) -> Dict[str, Any]:
    """Time ``run_once`` in blocks and stop on the locked stability/budget rule."""
    iteration_times: List[float] = []
    block_medians: List[float] = []
    block_iqrs: List[float] = []
    block_seconds: List[float] = []
    while True:
        block_start = timer()
        block_times: List[float] = []
        for _ in range(int(block_iterations)):
            _sync(device)
            start = timer()
            run_once()
            _sync(device)
            block_times.append(float(timer() - start))
        elapsed = float(timer() - block_start)
        iteration_times.extend(block_times)
        median = _median(block_times)
        iqr = _quantile(block_times, 0.75) - _quantile(block_times, 0.25)
        block_medians.append(median)
        block_iqrs.append(iqr)
        block_seconds.append(elapsed)
        blocks = len(block_medians)
        median_of_medians = _median(block_medians)
        iqr_of_medians = (
            _quantile(block_medians, 0.75) - _quantile(block_medians, 0.25)
        )
        stable = median_of_medians > 0.0 and (
            iqr_of_medians / median_of_medians
        ) <= float(max_iqr_ratio)
        if blocks >= int(min_blocks) and (stable or elapsed >= float(max_block_seconds)):
            break
    return {
        "iteration_times": iteration_times,
        "block_medians": block_medians,
        "block_iqrs": block_iqrs,
        "block_seconds": block_seconds,
        "blocks": len(block_medians),
        "iterations": len(iteration_times),
        "total_seconds": float(sum(iteration_times)),
        "block_elapsed_seconds": float(sum(block_seconds)),
        "stability_ratio": _block_stability(block_medians),
    }


def _block_stability(block_medians: Sequence[float]) -> Optional[float]:
    if not block_medians:
        return None
    median = _median(block_medians)
    if median <= 0.0:
        return None
    iqr = _quantile(block_medians, 0.75) - _quantile(block_medians, 0.25)
    return float(iqr / median)


def _warm_up(
    run_once: Any,
    device: torch.device,
    timer: Any,
    warmup_iterations: int,
    warmup_seconds: float,
) -> Dict[str, Any]:
    start = timer()
    iterations = 0
    while True:
        _sync(device)
        run_once()
        _sync(device)
        iterations += 1
        if iterations >= int(warmup_iterations) and (
            timer() - start
        ) >= float(warmup_seconds):
            break
    return {"iterations": iterations, "seconds": float(timer() - start)}


def _prepare(model: torch.nn.Module, device: Any) -> torch.device:
    resolved = torch.device(device) if not isinstance(device, torch.device) else device
    model.eval()
    model.to(resolved)
    return resolved


def measure_latency(
    model: torch.nn.Module,
    device: Any,
    input_size: Sequence[int] = INPUT_SIZE,
    batch_size: int = 1,
    precision: Optional[str] = None,
    warmup_iterations: int = WARMUP_ITERATIONS,
    warmup_seconds: float = WARMUP_SECONDS,
    block_iterations: int = BLOCK_ITERATIONS,
    min_blocks: int = MIN_BLOCKS,
    max_block_seconds: float = MAX_BLOCK_SECONDS,
    max_iqr_ratio: float = MAX_IQR_RATIO,
    timer: Any = None,
) -> Dict[str, Any]:
    """Batch-1 latency: warm-up, blocks of 50, p50/p90 and the block-median IQR."""
    clock = timer or time.perf_counter
    channels, height, width = _as_input_size(input_size)
    resolved = _prepare(model, device)
    dummy = torch.zeros(int(batch_size), channels, height, width, device=resolved)
    dtype = _autocast_dtype(precision)

    def run_once() -> None:
        with torch.no_grad():
            if dtype is not None:
                with torch.autocast(device_type=resolved.type, dtype=dtype):
                    model(dummy)
            else:
                model(dummy)

    warmup = _warm_up(run_once, resolved, clock, warmup_iterations, warmup_seconds)
    measured = _measure_blocks(
        run_once,
        resolved,
        clock,
        block_iterations,
        min_blocks,
        max_block_seconds,
        max_iqr_ratio,
    )
    times = measured["iteration_times"]
    return {
        "batch_size": int(batch_size),
        "precision": precision,
        "input_size": [channels, height, width],
        "device": str(resolved),
        "warmup_iterations": int(warmup["iterations"]),
        "warmup_seconds": float(warmup["seconds"]),
        "blocks": int(measured["blocks"]),
        "iterations": int(measured["iterations"]),
        "latency_p50_s": float(_quantile(times, 0.50)),
        "latency_p90_s": float(_quantile(times, 0.90)),
        "block_median_s": float(_median(measured["block_medians"])),
        "block_iqr_s": float(
            _quantile(measured["block_medians"], 0.75)
            - _quantile(measured["block_medians"], 0.25)
        ),
        "block_stability_ratio": measured["stability_ratio"],
        "measured_seconds": float(measured["total_seconds"]),
    }


def measure_throughput(
    model: torch.nn.Module,
    device: Any,
    input_size: Sequence[int] = INPUT_SIZE,
    batch_size: int = 16,
    precision: Optional[str] = None,
    warmup_iterations: int = WARMUP_ITERATIONS,
    warmup_seconds: float = WARMUP_SECONDS,
    block_iterations: int = BLOCK_ITERATIONS,
    min_blocks: int = MIN_BLOCKS,
    max_block_seconds: float = MAX_BLOCK_SECONDS,
    max_iqr_ratio: float = MAX_IQR_RATIO,
    timer: Any = None,
) -> Dict[str, Any]:
    """Throughput at the given batch: total images / total measured seconds."""
    clock = timer or time.perf_counter
    channels, height, width = _as_input_size(input_size)
    resolved = _prepare(model, device)
    dummy = torch.zeros(int(batch_size), channels, height, width, device=resolved)
    dtype = _autocast_dtype(precision)

    def run_once() -> None:
        with torch.no_grad():
            if dtype is not None:
                with torch.autocast(device_type=resolved.type, dtype=dtype):
                    model(dummy)
            else:
                model(dummy)

    warmup = _warm_up(run_once, resolved, clock, warmup_iterations, warmup_seconds)
    measured = _measure_blocks(
        run_once,
        resolved,
        clock,
        block_iterations,
        min_blocks,
        max_block_seconds,
        max_iqr_ratio,
    )
    images = int(batch_size) * int(measured["iterations"])
    seconds = max(float(measured["total_seconds"]), 1e-12)
    return {
        "batch_size": int(batch_size),
        "precision": precision,
        "input_size": [channels, height, width],
        "device": str(resolved),
        "warmup_iterations": int(warmup["iterations"]),
        "warmup_seconds": float(warmup["seconds"]),
        "blocks": int(measured["blocks"]),
        "iterations": int(measured["iterations"]),
        "throughput_images_per_s": float(images / seconds),
        "measured_seconds": float(measured["total_seconds"]),
        "block_stability_ratio": measured["stability_ratio"],
    }


def _autocast_dtype(precision: Optional[str]) -> Optional[torch.dtype]:
    if precision is None:
        return None
    token = str(precision).lower()
    if token in {"16", "16-mixed", "fp16", "float16"}:
        return torch.float16
    if token in {"bf16", "bf16-mixed", "bfloat16"}:
        return torch.bfloat16
    if token in {"32", "32-true", "fp32", "float32"}:
        return None
    raise ValueError(f"unknown precision {precision!r}")


def measure_peak_memory(
    model: torch.nn.Module,
    device: Any,
    input_size: Sequence[int] = INPUT_SIZE,
    batch_size: int = 1,
    precision: Optional[str] = None,
) -> Dict[str, Any]:
    """Peak allocated and reserved CUDA memory for one forward (``None`` on CPU)."""
    channels, height, width = _as_input_size(input_size)
    resolved = _prepare(model, device)
    dtype = _autocast_dtype(precision)
    record: Dict[str, Any] = {
        "batch_size": int(batch_size),
        "precision": precision,
        "device": str(resolved),
        "max_memory_allocated_bytes": None,
        "max_memory_reserved_bytes": None,
    }
    if resolved.type != "cuda":
        return record
    dummy = torch.zeros(int(batch_size), channels, height, width, device=resolved)
    torch.cuda.reset_peak_memory_stats(resolved)
    with torch.no_grad():
        if dtype is not None:
            with torch.autocast(device_type="cuda", dtype=dtype):
                model(dummy)
        else:
            model(dummy)
    _sync(resolved)
    record["max_memory_allocated_bytes"] = int(
        torch.cuda.max_memory_allocated(resolved)
    )
    record["max_memory_reserved_bytes"] = int(
        torch.cuda.max_memory_reserved(resolved)
    )
    return record


def _nvidia_smi(fields: Sequence[str]) -> Dict[str, Optional[str]]:
    """Query `nvidia-smi`; every field is ``None`` when the tool is unavailable."""
    names = list(fields)
    result: Dict[str, Optional[str]] = {name: None for name in names}
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={','.join(names)}",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return result
    if completed.returncode != 0:
        return result
    first = completed.stdout.decode("utf-8", errors="replace").splitlines()
    if not first:
        return result
    values = [value.strip() for value in first[0].split(",")]
    for name, value in zip(names, values):
        result[name] = value
    return result


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def hardware_record(
    device: Any = None,
    precision: Optional[str] = None,
) -> Dict[str, Any]:
    """Hardware/software record for the cost table (spec #9).

    Reuses `ptx3.provenance.environment` for the interpreter, library versions,
    device and CPU model, and adds the GPU UUID/driver/power/clocks, the total RAM,
    the AMP and TF32 switches and the ptflops version. CUDA fields are ``None`` on a
    CPU-only host.
    """
    resolved = device
    if resolved is None:
        resolved = "cuda" if torch.cuda.is_available() else "cpu"
    record: Dict[str, Any] = dict(environment(str(resolved)))
    record.update(
        {
            "ptflops": _package_version("ptflops"),
            "precision": precision,
            "amp": precision is not None and _autocast_dtype(precision) is not None,
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "ram_total_bytes": _total_ram_bytes(),
            "gpu_uuid": None,
            "driver_version": None,
            "power_limit_w": None,
            "clocks_sm_mhz": None,
            "clocks_max_sm_mhz": None,
        }
    )
    if torch.cuda.is_available() and str(resolved).startswith("cuda"):
        smi = _nvidia_smi(
            ["uuid", "driver_version", "power.limit", "clocks.sm", "clocks.max.sm"]
        )
        record["gpu_uuid"] = smi.get("uuid")
        record["driver_version"] = smi.get("driver_version")
        record["power_limit_w"] = smi.get("power.limit")
        record["clocks_sm_mhz"] = smi.get("clocks.sm")
        record["clocks_max_sm_mhz"] = smi.get("clocks.max.sm")
    return record


def _total_ram_bytes() -> Optional[int]:
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError):
        return None
    if page < 1 or pages < 1:
        return None
    return int(page) * int(pages)


def _build_candidate_net(candidate_path: Any, common_path: Optional[Any]) -> Tuple[Any, Dict[str, Any]]:
    from ptx3.config import compose_recipe, load_candidate, load_common
    from ptx3.model.heads import build_net

    common_file = (
        Path(common_path)
        if common_path is not None
        else Path(__file__).resolve().parents[2] / "configs" / "common.yaml"
    )
    common = load_common(common_file)
    recipe = compose_recipe(common, load_candidate(candidate_path)).to_dict()
    image = int(recipe["img_size"])
    net = build_net(
        recipe["backbone"],
        recipe["timm_name"],
        recipe["head"],
        image,
        pretrained=False,
    )
    return net, recipe


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ptx3.cost",
        description="Measure one candidate's FLOPs, latency, throughput and peak memory.",
    )
    parser.add_argument("--candidate", required=True, help="configs/candidates/Dxx.yaml")
    parser.add_argument("--common", default=None, help="common.yaml (default: repo configs)")
    parser.add_argument("--device", default=None, help="cpu | cuda (default: auto)")
    parser.add_argument(
        "--precision",
        default=None,
        help="locked evaluation precision: 32, 16-mixed or bf16-mixed",
    )
    parser.add_argument("--no-cross-check", action="store_true")
    parser.add_argument("--json-out", default=None, help="write the record to this path")
    args = parser.parse_args(argv)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    net, recipe = _build_candidate_net(args.candidate, args.common)
    image = int(recipe["img_size"])
    input_size = (1, image, image)

    from ptx3.config import recipe_sha256

    record: Dict[str, Any] = {
        "candidate": recipe["candidate_id"],
        "recipe_sha256": recipe_sha256(recipe),
        "img_size": image,
        "input_size": list(input_size),
        "hardware": hardware_record(device, args.precision),
        "macs": forward_macs(net, input_size),
    }
    record["flops"] = 2 * record["macs"]
    if not args.no_cross_check:
        record["cross_check"] = cross_check_forward_flops(net, input_size)
    record["latency"] = measure_latency(
        net, device, input_size=input_size, batch_size=1, precision=args.precision
    )
    record["throughput"] = measure_throughput(
        net, device, input_size=input_size, batch_size=16, precision=args.precision
    )
    record["peak_memory"] = measure_peak_memory(
        net, device, input_size=input_size, batch_size=16, precision=args.precision
    )
    text = json.dumps(record, indent=2, sort_keys=True)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
