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
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
    # M §15.6.2/§16 #8: train-set diagnostics logged to the run record. Missing block
    # falls back to these same values so pre-train_log configs keep loading.
    "train_log": {"threshold": None, "every_n_epochs": None},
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
    "selected.geometry",
    "margins.delta_F",
    "margins.eps_F",
    "margins.eps_AUPRC",
    "margins.delta_L",
    "area_tertiles",
)

_XAI_SCHEMA: Dict[str, Any] = {
    "status": None,
    "thresholds": None,
    "geometry": {"head_conv": None},
    "l_candidates": {"densenet121": None, "efficientnet_b3": None},
    "road_percentiles": None,
    "road": {"seed": None},
    "deletion": {"steps": None, "baseline": None},
    "sanity": {"ssim_grid": None, "randomization": None},
    "identity_rtol": None,
    "bootstrap": {"n": None, "seed": None},
    # Filled after the OOF pilot; null is a valid value for these. A filled block
    # carries exactly its keys below, so any other key is rejected as unknown.
    "selected": {
        "l_option": None,
        "geometry": None,
    },
    "margins": {
        "delta_F": None,
        "eps_F": None,
        "eps_AUPRC": None,
        "delta_L": None,
    },
    "area_tertiles": None,
}

_XAI_NULLABLE: Tuple[str, ...] = (
    "selected",
    "margins",
    "selected.l_option",
    "selected.geometry",
    "margins.delta_F",
    "margins.eps_F",
    "margins.eps_AUPRC",
    "margins.delta_L",
    "area_tertiles",
)

#: Fixed CAM binarisation thresholds (protocol A7). No dataset or OOF round selects or
#: optimises a threshold; `mIoU_3` averages these three and `mIoU@0.50` is its own row.
FIXED_CAM_THRESHOLDS: Tuple[float, ...] = (0.25, 0.5, 0.75)

_BACKBONES: Tuple[str, ...] = ("densenet121", "efficientnet_b3")
_LOSSES: Tuple[str, ...] = ("weighted_bce", "unweighted_bce", "weighted_focal")
_STATUSES: Tuple[str, ...] = ("draft", "approved")

# The preregistered candidate table (protokol §8.4.2) and the two conditional rows
# (§8.4.4). The candidate lock covers the ten base files; a conditional config is
# generated after round 1 and is bound to `round1.json` by `select final`.
BASE_CANDIDATE_IDS: Tuple[str, ...] = (
    "D01",
    "D02",
    "D03",
    "D04",
    "D05",
    "D06",
    "D07",
    "D08",
    "D09",
    "D10",
)
CONDITIONAL_CANDIDATE_IDS: Tuple[str, ...] = ("D11", "D12", "D13")
CANDIDATE_LOCK_NAME = "candidates.lock.json"

# protokol §8.4.2: only D10 (and the conditional D13 derived from it) may record the
# checkpoint-mandated input/normalization and batch/precision deviations. Every other
# field -- optimizer, schedule, patience, EMA, loss, identity -- is part of C and is
# not a per-candidate knob.
_DEVIATION_ALLOWED_CANDIDATES: Tuple[str, ...] = ("D10", "D13")
_DEVIATION_ALLOWED_FIELDS: Tuple[str, ...] = (
    "input.normalization",
    "train.batch_size",
    "train.precision",
    "train.accumulate_grad_batches",
)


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
            if name in nullable:
                continue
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


def _require_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path}: expected a number, got {value!r}")
    return float(value)


def _require_number_list(value: Any, path: str, length: Optional[int] = None) -> List[float]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{path}: expected a non-empty list of numbers")
    if length is not None and len(value) != length:
        raise ConfigError(f"{path}: expected exactly {length} numbers, got {len(value)}")
    return [
        _require_number(item, "{}[{}]".format(path, index))
        for index, item in enumerate(value)
    ]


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
    # M §15.6.2 / §16 #8: a config written before the train-log prototype still loads;
    # the absent (or null) block takes the documented defaults, an explicit block is
    # validated like every other one (unknown inner keys raise).
    if values.get("train_log") is None:
        values["train_log"] = {"threshold": 0.5, "every_n_epochs": 1}
    _validate(values, _COMMON_SCHEMA, "")
    _require_choice(values["status"], _STATUSES, "status")
    _require_int(values["img_size"], "img_size")
    threshold = _require_number(values["train_log"]["threshold"], "train_log.threshold")
    if not 0.0 <= threshold <= 1.0:
        raise ConfigError(
            f"train_log.threshold: expected a probability in [0, 1], got {threshold!r}"
        )
    if _require_int(values["train_log"]["every_n_epochs"], "train_log.every_n_epochs") < 1:
        raise ConfigError("train_log.every_n_epochs: must be >= 1")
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
        values["cost_rule"], ("train_flops",), "cost_rule"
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


def candidate_lock_path(configs_dir: Union[str, Path]) -> Path:
    """`configs/candidates.lock.json`: the write-once hash list of the base rows."""
    return Path(configs_dir) / CANDIDATE_LOCK_NAME


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidates_lock_payload(candidates_dir: Union[str, Path]) -> Dict[str, Any]:
    """SHA-256 of every preregistered candidate file, keyed by candidate id.

    Enumerates `configs/candidates/*.yaml` (the generated conditional rows live in a
    subdirectory and are not part of the base table). Exactly the ten §8.4.2 rows must
    be present; a file whose name and `id` disagree, a missing row or an extra base
    row is refused so the lock cannot silently cover a different table.
    """
    directory = Path(candidates_dir)
    if not directory.is_dir():
        raise ConfigError(f"{directory}: candidate directory does not exist")
    entries: Dict[str, Dict[str, str]] = {}
    for path in sorted(directory.glob("*.yaml")):
        candidate = load_candidate(path)
        if path.stem != candidate.id:
            raise ConfigError(
                f"{path}: file name {path.stem!r} disagrees with candidate id "
                f"{candidate.id!r}"
            )
        if candidate.id in entries:
            raise ConfigError(f"{path}: candidate {candidate.id!r} is listed twice")
        entries[candidate.id] = {"file": path.name, "sha256": _file_sha256(path)}
    missing = sorted(set(BASE_CANDIDATE_IDS) - set(entries))
    extra = sorted(set(entries) - set(BASE_CANDIDATE_IDS))
    if missing or extra:
        raise ConfigError(
            f"{directory}: the candidate lock must cover exactly {list(BASE_CANDIDATE_IDS)}; "
            f"missing {missing}, unexpected {extra}"
        )
    return {"candidates": entries}


def _verify_round1_generated(
    path: Path, candidate_id: str, round1_path: Union[str, Path]
) -> str:
    """Prove a conditional config is the file the locked round 1 wrote (protokol §8.4.4).

    A D11-D13 row has no base lock entry: `select round1` opens it and records the one
    generated file in `generated_configs`. `ptx3 cv` re-reads that write-once, locked
    record and refuses anything else -- an unopened row, a record that names no config,
    or a file whose digest differs from the recorded one -- so a hand-written or stale
    conditional config can never start training.
    """
    from ptx3.lock import require_locked

    record = Path(round1_path)
    if not record.is_file():
        raise ConfigError(
            f"{record}: conditional candidate {candidate_id} is opened only by "
            "`ptx3 select round1`; run it (or point `--round1` at its record) before "
            "`ptx3 cv`"
        )
    # round1.json is write-once; an edited copy must not authorise a new candidate.
    require_locked(record)
    try:
        payload = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ConfigError(f"{record}: cannot read the round-1 record: {error}") from error
    opened = payload.get("opened") if isinstance(payload, dict) else None
    if not isinstance(opened, list):
        raise ConfigError(f"{record}: the round-1 record has no `opened` list")
    if candidate_id not in [str(entry) for entry in opened]:
        raise ConfigError(
            f"{candidate_id}: the round-1 record {record} does not open this candidate; "
            "an unopened conditional row is not cross-validated (protokol §8.4.4)"
        )
    generated = payload.get("generated_configs")
    if not isinstance(generated, dict) or candidate_id not in generated:
        raise ConfigError(
            f"{record}: opens {candidate_id} without recording its generated config; "
            "the round-1 record is incomplete"
        )
    recorded_path = Path(str(generated[candidate_id]))
    if not recorded_path.is_file():
        raise ConfigError(
            f"{record}: records the {candidate_id} config at {recorded_path}, which is "
            "missing; the round-1 output was moved or deleted"
        )
    recorded_digest = _file_sha256(recorded_path)
    digest = _file_sha256(path)
    if digest != recorded_digest:
        raise ConfigError(
            f"{path}: hash {digest} differs from the {candidate_id} config round 1 "
            f"wrote ({recorded_path}, {recorded_digest}); only the round-1 output may "
            "be cross-validated"
        )
    return digest


def verify_candidate_locked(
    candidate_path: Union[str, Path],
    lock_path: Union[str, Path],
    round1_path: Union[str, Path, None] = None,
) -> str:
    """Prove one candidate file is byte-identical to the locked table (protokol §13.2).

    A base row must appear in the lock with the same file name and digest. A generated
    conditional config (D11-D13) is not in the base lock: it is created after round 1,
    so it must live in `configs/candidates/generated/` *and* match the locked
    `round1.json` the caller passes -- the row must be in `opened` and the file must
    hash to the config round 1 recorded in `generated_configs` (§8.4.4: an unopened row
    is never trained). Anything else -- an unregistered id, a base file edited after
    locking, a conditional config round 1 did not write, or a conditional row without
    its round-1 record -- is refused before a single training step.
    """
    from ptx3.lock import require_locked

    path = Path(candidate_path)
    lock = Path(lock_path)
    candidate = load_candidate(path)
    if not lock.is_file():
        raise ConfigError(
            f"{lock}: candidate configs are not locked; run `ptx3 lock candidates` "
            "before `ptx3 cv` (protokol §13.2)"
        )
    # The hash list is itself a write-once record: editing it must not re-authorise
    # a changed candidate file.
    require_locked(lock)
    try:
        payload = json.loads(lock.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ConfigError(f"{lock}: cannot read the candidate lock: {error}") from error
    entries = payload.get("candidates") if isinstance(payload, dict) else None
    if not isinstance(entries, dict):
        raise ConfigError(f"{lock}: the candidate lock has no `candidates` mapping")
    entry = entries.get(candidate.id)
    if entry is None:
        if candidate.id in CONDITIONAL_CANDIDATE_IDS:
            if path.parent.name != "generated":
                raise ConfigError(
                    f"{path}: conditional candidate {candidate.id} is only valid from "
                    "`configs/candidates/generated/` (written by `ptx3 select "
                    "round1`); `select final` binds it to round1.json"
                )
            if round1_path is None:
                raise ConfigError(
                    f"{path}: conditional candidate {candidate.id} is opened only by "
                    "`ptx3 select round1`; pass that locked round1.json (`ptx3 cv "
                    "--round1`) so the row can be verified before training"
                )
            return _verify_round1_generated(path, candidate.id, round1_path)
        raise ConfigError(
            f"{path}: candidate {candidate.id!r} is not in the locked candidate table "
            f"{lock}; only the preregistered rows may be cross-validated"
        )
    if not isinstance(entry, dict) or entry.get("file") != path.name:
        raise ConfigError(
            f"{path}: the locked entry for {candidate.id} names file "
            f"{entry.get('file') if isinstance(entry, dict) else entry!r}, not {path.name!r}"
        )
    digest = _file_sha256(path)
    if digest != entry.get("sha256"):
        raise ConfigError(
            f"{path}: hash {digest} differs from the locked {entry.get('sha256')}; the "
            "candidate config changed after it was locked (protokol §13.2)"
        )
    return digest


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


def _require_allowed_deviation(
    recipe: Dict[str, Any], deviation: Dict[str, Any]
) -> None:
    """Refuse any deviation outside protokol §8.4.2's mandatory D10/D13 set."""
    candidate_id = str(recipe.get("candidate_id"))
    field = str(deviation["field"])
    if candidate_id not in _DEVIATION_ALLOWED_CANDIDATES:
        raise ConfigError(
            f"deviations: candidate {candidate_id!r} may not deviate ({field!r}); only "
            f"{list(_DEVIATION_ALLOWED_CANDIDATES)} record the checkpoint-mandated "
            "input/normalization and batch/precision deviations of protokol §8.4.2"
        )
    if field not in _DEVIATION_ALLOWED_FIELDS:
        raise ConfigError(
            f"deviations: {field!r} is not an allowed deviation for {candidate_id}; "
            f"only {list(_DEVIATION_ALLOWED_FIELDS)} may be recorded (protokol §8.4.2)"
        )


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
            _require_allowed_deviation(recipe, deviation)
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
        "train_log": common_values.get(
            "train_log", {"threshold": 0.5, "every_n_epochs": 1}
        ),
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
    """Validated `configs/fd_seeds.yaml` (the one approved FD seed, protokol §5.4)."""

    status: str
    seeds: Tuple[int, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {"status": self.status, "seeds": list(self.seeds)}


def load_fd_seeds(path: Union[str, Path]) -> FdSeeds:
    """Read the one FD seed; draft or approved, an integer (protokol §5.4)."""
    values = _read_yaml(path)
    _validate(values, _FD_SEEDS_SCHEMA, "")
    status = _require_choice(values["status"], _STATUSES, "status")
    seeds = values["seeds"]
    if not isinstance(seeds, list):
        raise ConfigError("seeds: expected a list holding exactly one FD seed")
    if len(seeds) != 1:
        raise ConfigError(
            "seeds: the protocol fixes exactly one FD seed (protokol §5.4), got "
            f"{len(seeds)}; seed-averaged FD runs are out of scope"
        )
    return FdSeeds(status=status, seeds=(_require_int(seeds[0], "seeds[0]"),))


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
    if _require_int(values["road"]["seed"], "road.seed") < 0:
        raise ConfigError("road.seed: must be >= 0")
    if _require_int(values["bootstrap"]["n"], "bootstrap.n") < 1:
        raise ConfigError("bootstrap.n: must be >= 1")
    if _require_int(values["bootstrap"]["seed"], "bootstrap.seed") < 0:
        raise ConfigError("bootstrap.seed: must be >= 0")
    thresholds = _require_number_list(values["thresholds"], "thresholds")
    if len(thresholds) != len(FIXED_CAM_THRESHOLDS) or any(
        left != right
        for left, right in zip(sorted(thresholds), FIXED_CAM_THRESHOLDS)
    ):
        raise ConfigError(
            "thresholds: the CAM binarisation thresholds are fixed at "
            f"{list(FIXED_CAM_THRESHOLDS)} (protokol A7); no dataset or OOF round "
            f"selects a threshold, got {thresholds}"
        )
    _require_number_list(values["road_percentiles"], "road_percentiles")
    if _require_int(values["deletion"]["steps"], "deletion.steps") < 1:
        raise ConfigError("deletion.steps: must be >= 1")
    _require_choice(
        values["deletion"]["baseline"], ("zero", "mean"), "deletion.baseline"
    )
    if _require_int(values["sanity"]["ssim_grid"], "sanity.ssim_grid") < 1:
        raise ConfigError("sanity.ssim_grid: must be >= 1")
    randomization = values["sanity"]["randomization"]
    if not isinstance(randomization, list) or not randomization or not all(
        isinstance(item, str) and item for item in randomization
    ):
        raise ConfigError(
            "sanity.randomization: expected a non-empty list of mode names"
        )
    if _require_number(values["identity_rtol"], "identity_rtol") <= 0:
        raise ConfigError("identity_rtol: must be > 0")
    for backbone in _BACKBONES:
        if not isinstance(values["l_candidates"][backbone], list):
            raise ConfigError(f"l_candidates.{backbone}: expected a list of layers")
    if values["selected"] is not None:
        selected = values["selected"]
        # selected.geometry is checked against geometry.RULES by `lock_xai` and the
        # final run (`require_geometry_rule`), the one source of the rule set.
        if selected["l_option"] is not None and (
            not isinstance(selected["l_option"], str) or not selected["l_option"]
        ):
            raise ConfigError(
                f"selected.l_option: expected a non-empty label, got "
                f"{selected['l_option']!r}"
            )
    if values["margins"] is not None:
        for key, value in values["margins"].items():
            if value is not None:
                _require_number(value, f"margins.{key}")
    if values["area_tertiles"] is not None:
        bounds = _require_number_list(
            values["area_tertiles"], "area_tertiles", length=2
        )
        # Equal bounds are legitimate when the area fractions tie; the lock still
        # requires exact equality with the pilot's own area_tertiles.json.
        if not bounds[0] <= bounds[1]:
            raise ConfigError("area_tertiles: expected [lower, upper] with lower <= upper")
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
