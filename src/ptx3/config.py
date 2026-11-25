"""Config loading, validation and Recipe composition (protokol §13.1, §8.4.2).

Every settings file is read once, validated against an explicit schema and never
patched: an unknown key, a missing key or a null required value raises `ConfigError`
with the dotted path. The candidate table of protokol §8.4.2 is expressed as ten
candidate files on top of one `common.yaml`; `compose_recipe` flattens them into the
one dict the model/training code consumes (contract: Recipe dict layout).
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import yaml


class ConfigError(ValueError):
    """A settings file is unknown, incomplete or inconsistent."""


# --------------------------------------------------------------------------- #
# Schemas: nested dict of required keys, `None` = leaf value.
# --------------------------------------------------------------------------- #

_COMMON_SCHEMA: Dict[str, Any] = {
    "status": None,
    "img_size": None,
    "cv": {
        "k_folds": None,
        "seed": None,
        "max_epochs": None,
        "patience": None,
        "min_delta": None,
        "target_sensitivity": None,
    },
    "optim": {
        "name": None,
        "lr": None,
        "betas": None,
        "eps": None,
        "weight_decay": None,
        "weight_decay_scope": None,
    },
    "schedule": {
        "name": None,
        "horizon_epochs": None,
        "warmup_epochs": None,
        "min_lr_ratio": None,
    },
    "train": {
        "batch_size": None,
        "accumulate_grad_batches": None,
        "precision": None,
        "num_workers": None,
        "deterministic": None,
        "bn_mode": None,
    },
    "input": {"normalization": None},
    "geometric_aug": None,
    "photometric": {
        "order": None,
        "gamma": {"p": None, "range": None},
        "contrast": {"p": None, "range": None},
        "brightness": {"p": None, "range": None},
        "clamp": None,
    },
    "ema": {
        "decay": None,
        "update_every_steps": None,
        "start_step": None,
        "buffers": None,
        "eval_weights": None,
        "fd_decay_rule": None,
    },
    "mixstyle": {
        "p": None,
        "alpha": None,
        "eps": None,
        "mix": None,
        "layers": {
            "densenet121": None,
            "efficientnet_b3": None,
        },
    },
    "head": {"type": None, "conv_channels": None, "conv_kernel": None},
    "backbones": {
        "densenet121": {"timm_name": None},
        "efficientnet_b3": {"timm_name": None},
    },
    "cost_rule": None,
}

_CANDIDATE_SCHEMA: Dict[str, Any] = {
    "id": None,
    "order_rank": None,
    "backbone": None,
    "photometric": None,
    "ema": None,
    "mixstyle": None,
    "loss": None,
    "deviations": None,
}

_FD_SEEDS_SCHEMA: Dict[str, Any] = {"status": None, "seeds": None}

# Fields the XAI run fills after the OOF pilot (protokol §9.3, §9.7); they stay null
# until the pilot is read and `ptx3 xai lock` refuses to lock while any is null.
_XAI_PENDING_PATHS: Tuple[str, ...] = (
    "selected.l_option",
    "selected.blur_sigma_px",
    "selected.geometry",
    "selected.cam_threshold",
    "margins.delta_F",
    "margins.eps_F",
    "margins.eps_AUPRC",
    "margins.delta_L",
    "margins.delta_R",
    "divergence_min_fraction",
    "area_tertiles",
)

_XAI_SCHEMA: Dict[str, Any] = {
    "status": None,
    "thresholds": None,
    "blur_sigmas_px": None,
    "geometry": {"head_conv": None},
    "l_candidates": {"densenet121": None, "efficientnet_b3": None},
    "road_percentiles": None,
    "deletion": {"steps": None, "baseline": None},
    "sanity": {"ssim_grid": None, "randomization": None},
    "identity_rtol": None,
    "bootstrap": {"n": None, "seed": None},
    # Filled after the OOF pilot; null is a valid value for these.
    "selected": None,
    "margins": None,
    "divergence_min_fraction": None,
    "area_tertiles": None,
}

_XAI_NULLABLE: Tuple[str, ...] = (
    "selected",
    "margins",
    "divergence_min_fraction",
    "area_tertiles",
)

_BACKBONES: Tuple[str, ...] = ("densenet121", "efficientnet_b3")
_LOSSES: Tuple[str, ...] = ("weighted_bce", "unweighted_bce", "weighted_focal")
_STATUSES: Tuple[str, ...] = ("draft", "approved")


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #


def _read_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"{path}: settings file does not exist")
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: not valid YAML ({exc})") from exc
    if not isinstance(loaded, dict):
        raise ConfigError(f"{path}: expected a mapping of settings at the top level")
    return loaded


def _validate(
    node: Any,
    schema: Dict[str, Any],
    path: str,
    nullable: Sequence[str] = (),
) -> None:
    """Fail on unknown keys, missing keys and null non-nullable leaves."""
    if not isinstance(node, dict):
        raise ConfigError(
            f"{path or '<root>'}: expected a mapping, got {type(node).__name__}"
        )
    unknown = [
        f"{path}.{key}" if path else str(key) for key in sorted(set(node) - set(schema))
    ]
    if unknown:
        raise ConfigError(f"unknown key(s): {', '.join(unknown)}")
    for key, sub_schema in schema.items():
        name = f"{path}.{key}" if path else key
        if key not in node:
            raise ConfigError(f"{name}: missing required key")
        value = node[key]
        if sub_schema is None:
            if value is None and name not in nullable:
                raise ConfigError(f"{name}: required value is null")
            continue
        if value is None:
            raise ConfigError(f"{name}: required mapping is null")
        _validate(value, sub_schema, name, nullable)


def _require_choice(value: Any, choices: Sequence[str], path: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ConfigError(f"{path}: {value!r} is not one of {list(choices)}")
    return value


def _require_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{path}: expected true/false, got {value!r}")
    return value


def _require_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path}: expected an integer, got {value!r}")
    return value


# --------------------------------------------------------------------------- #
# Common / candidate settings
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CommonConfig:
    """Validated `configs/common.yaml` (shared C settings)."""

    values: Dict[str, Any]

    @property
    def status(self) -> str:
        """`draft` or `approved`; only `approved` may be locked (protokol §13.1)."""
        return str(self.values["status"])

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.values)


@dataclass(frozen=True)
class CandidateConfig:
    """Validated `configs/candidates/Dxx.yaml` (one row of protokol §8.4.2)."""

    values: Dict[str, Any]

    @property
    def id(self) -> str:
        return str(self.values["id"])

    @property
    def order_rank(self) -> int:
        return int(self.values["order_rank"])

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.values)


@dataclass(frozen=True)
class Recipe:
    """The flat recipe dict consumed by model/training code (see contract)."""

    values: Dict[str, Any]

    @property
    def candidate_id(self) -> str:
        return str(self.values["candidate_id"])

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.values)


def load_common(path: Union[str, Path]) -> CommonConfig:
    """Read and validate the shared settings; `null`/unknown/missing keys raise."""
    values = _read_yaml(path)
    _validate(values, _COMMON_SCHEMA, "")
    _require_choice(values["status"], _STATUSES, "status")
    _require_int(values["img_size"], "img_size")
    _require_int(values["cv"]["k_folds"], "cv.k_folds")
    _require_int(values["cv"]["max_epochs"], "cv.max_epochs")
    _require_int(values["train"]["batch_size"], "train.batch_size")
    _require_choice(values["head"]["type"], ("draelos", "gap"), "head.type")
    _require_choice(values["train"]["bn_mode"], ("train", "frozen"), "train.bn_mode")
    _require_choice(
        values["input"]["normalization"], ("none", "imagenet_gray"), "input.normalization"
    )
    _require_choice(values["ema"]["buffers"], ("ema", "copy", "recompute"), "ema.buffers")
    _require_choice(values["ema"]["eval_weights"], ("ema",), "ema.eval_weights")
    _require_choice(
        values["ema"]["fd_decay_rule"], ("same", "scale_by_steps"), "ema.fd_decay_rule"
    )
    _require_choice(values["optim"]["name"], ("adamw",), "optim.name")
    _require_choice(
        values["optim"]["weight_decay_scope"],
        ("all", "no_bias_norm"),
        "optim.weight_decay_scope",
    )
    _require_choice(values["schedule"]["name"], ("cosine_epoch",), "schedule.name")
    _require_choice(values["geometric_aug"], ("stage2",), "geometric_aug")
    _require_choice(values["mixstyle"]["mix"], ("random",), "mixstyle.mix")
    _require_choice(
        values["cost_rule"], ("optimizer_steps_x_params",), "cost_rule"
    )
    for backbone in _BACKBONES:
        timm_name = values["backbones"][backbone]["timm_name"]
        if not isinstance(timm_name, str) or not timm_name.strip():
            raise ConfigError(
                f"backbones.{backbone}.timm_name: expected a timm model name"
            )
    return CommonConfig(values=values)


def load_candidate(path: Union[str, Path]) -> CandidateConfig:
    """Read and validate one candidate file (id/backbone/flags/loss/deviations)."""
    values = _read_yaml(path)
    _validate(values, _CANDIDATE_SCHEMA, "")
    identifier = values["id"]
    if not isinstance(identifier, str) or not identifier.strip():
        raise ConfigError("id: expected a non-empty candidate id such as 'D01'")
    if _require_int(values["order_rank"], "order_rank") < 1:
        raise ConfigError("order_rank: must be >= 1")
    _require_choice(values["backbone"], _BACKBONES, "backbone")
    _require_choice(values["loss"], _LOSSES, "loss")
    for flag in ("photometric", "ema", "mixstyle"):
        _require_bool(values[flag], flag)
    if not isinstance(values["deviations"], list):
        raise ConfigError("deviations: expected a list (possibly empty)")
    for index, deviation in enumerate(values["deviations"]):
        _validate_deviation(deviation, f"deviations[{index}]")
    return CandidateConfig(values=values)


def _validate_deviation(deviation: Any, path: str) -> None:
    if not isinstance(deviation, dict):
        raise ConfigError(f"{path}: expected a mapping with field/value/reason")
    unknown = sorted(set(deviation) - {"field", "value", "reason"})
    if unknown:
        raise ConfigError(f"{path}: unknown key(s) {unknown}")
    for key in ("field", "reason"):
        if not isinstance(deviation.get(key), str) or not deviation[key].strip():
            raise ConfigError(f"{path}.{key}: expected a non-empty string")
    if "value" not in deviation:
        raise ConfigError(f"{path}.value: missing required key")
    if not deviation["field"].strip():
        raise ConfigError(f"{path}.field: expected a dotted recipe path")


def _apply_deviation(recipe: Dict[str, Any], deviation: Dict[str, Any]) -> None:
    """Overwrite one existing recipe path with the candidate's recorded deviation."""
    parts = deviation["field"].split(".")
    node = recipe
    for depth, part in enumerate(parts):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(
                f"deviations: {deviation['field']!r} does not name an existing "
                f"recipe path (failed at {'.'.join(parts[: depth + 1])!r})"
            )
        if depth == len(parts) - 1:
            node[part] = copy.deepcopy(deviation["value"])
        else:
            node = node[part]


def compose_recipe(
    common: Union[CommonConfig, Dict[str, Any]],
    candidate: Union[CandidateConfig, Dict[str, Any]],
) -> Recipe:
    """Flatten common + one candidate into the Recipe dict (contract layout)."""
    common_values = common.to_dict() if isinstance(common, CommonConfig) else copy.deepcopy(common)
    candidate_values = (
        candidate.to_dict() if isinstance(candidate, CandidateConfig) else copy.deepcopy(candidate)
    )
    backbone = candidate_values["backbone"]
    if backbone not in common_values["backbones"]:
        raise ConfigError(
            f"backbone: {backbone!r} is not declared under backbones "
            f"{sorted(common_values['backbones'])}"
        )
    if backbone not in common_values["mixstyle"]["layers"]:
        raise ConfigError(
            f"mixstyle.layers: no hook layer list for backbone {backbone!r}"
        )
    recipe: Dict[str, Any] = {
        "candidate_id": candidate_values["id"],
        "order_rank": candidate_values["order_rank"],
        "backbone": backbone,
        "timm_name": common_values["backbones"][backbone]["timm_name"],
        "photometric_enabled": candidate_values["photometric"],
        "ema_enabled": candidate_values["ema"],
        "mixstyle_enabled": candidate_values["mixstyle"],
        "loss": candidate_values["loss"],
        "deviations": copy.deepcopy(candidate_values["deviations"]),
        "img_size": common_values["img_size"],
        "cv": common_values["cv"],
        "optim": common_values["optim"],
        "schedule": common_values["schedule"],
        "train": common_values["train"],
        "input": common_values["input"],
        "geometric_aug": common_values["geometric_aug"],
        "photometric": common_values["photometric"],
        "ema": common_values["ema"],
        "mixstyle": common_values["mixstyle"],
        "head": common_values["head"],
        "cost_rule": common_values["cost_rule"],
    }
    for deviation in recipe["deviations"]:
        _apply_deviation(recipe, deviation)
    return Recipe(values=recipe)


def recipe_sha256(recipe: Union[Recipe, Dict[str, Any]]) -> str:
    """SHA-256 of the canonical JSON form; independent of YAML key order."""
    data = recipe.to_dict() if isinstance(recipe, Recipe) else copy.deepcopy(recipe)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# FD seeds and XAI settings
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FdSeeds:
    """Validated `configs/fd_seeds.yaml` (three FD seeds, protokol §5.3)."""

    status: str
    seeds: Tuple[int, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {"status": self.status, "seeds": list(self.seeds)}


def load_fd_seeds(path: Union[str, Path]) -> FdSeeds:
    """Read the FD seed list; draft or approved, unique integers, in file order."""
    values = _read_yaml(path)
    _validate(values, _FD_SEEDS_SCHEMA, "")
    status = _require_choice(values["status"], _STATUSES, "status")
    seeds = values["seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise ConfigError("seeds: expected a non-empty list of integers")
    parsed: List[int] = []
    for index, seed in enumerate(seeds):
        parsed.append(_require_int(seed, f"seeds[{index}]"))
    duplicates = sorted({seed for seed in parsed if parsed.count(seed) > 1})
    if duplicates:
        raise ConfigError(f"seeds: duplicated seed(s) {duplicates}")
    return FdSeeds(status=status, seeds=tuple(parsed))


@dataclass(frozen=True)
class XaiConfig:
    """Validated `configs/xai.yaml`; post-OOF fields may be null until the pilot."""

    status: str
    values: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.values)


def load_xai(path: Union[str, Path]) -> XaiConfig:
    """Read the XAI settings; `selected`/`margins`/... are allowed to stay null."""
    values = _read_yaml(path)
    _validate(values, _XAI_SCHEMA, "", nullable=_XAI_NULLABLE)
    status = _require_choice(values["status"], _STATUSES, "status")
    _require_choice(
        values["geometry"]["head_conv"],
        ("full_extent", "center_aligned"),
        "geometry.head_conv",
    )
    for backbone in _BACKBONES:
        if not isinstance(values["l_candidates"][backbone], list):
            raise ConfigError(f"l_candidates.{backbone}: expected a list of layers")
    return XaiConfig(status=status, values=values)


def _lookup(node: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def xai_lock_ready(xai_config: Union[XaiConfig, Dict[str, Any]]) -> List[str]:
    """Return the post-OOF field paths still null; empty list means lockable."""
    data = xai_config.to_dict() if isinstance(xai_config, XaiConfig) else xai_config
    return [path for path in _XAI_PENDING_PATHS if _lookup(data, path) is None]
