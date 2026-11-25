"""Candidate selection: round 1 (D01-D10 + conditional D11-D13) and the FD plan (§8.4).

Round 1 ranks the ten pre-registered candidates and opens the conditional rows the
protocol defines:

- D11 when the overall winner is D07 (the full augmentation stack, confirmation run);
- D12 when the loss comparison picks D08/D09 and the augmentation winner is not D01
  (augmentation flags of G* + loss of L*);
- D13 when the overall winner is D10 (EfficientNet-B3), again combining G* flags and
  L* loss.

A conditional row is not opened when the recipe it would produce is byte-identical
(recipe SHA-256) to a candidate already run; running the same recipe twice is not a
second sample.

The ranking key is `(-S_h, cost_total, order_rank)` with exact float comparisons only:
S(h) ties fall to the cheaper run (`sum over folds of optimizer steps x trainable
parameters`) and then to the pre-registered order. `final` ranks every candidate that
was actually trained -- the ten fixed rows plus every row round 1 opened -- and
refuses to continue when an opened row has no CV record.

`e_fd` is `ceil(mean(best_epoch))` in integer arithmetic (`best_epoch` is 1-based).
`select` reads only `runs/` and `configs/`; it never looks at a prediction file.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from sharpness_matters.config.load_config import cfg
from sharpness_matters.ptx.corrected.cv_record import load_cv_record
from sharpness_matters.ptx.corrected.frozen import sha256_file

from ptx3.config import (
    compose_recipe,
    load_common,
    load_fd_seeds,
    recipe_sha256,
)
from ptx3.lock import LockError, lock_file, require_locked, write_once_json
from ptx3.provenance import pipeline_root

BASE_CANDIDATES: Tuple[str, ...] = (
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
G_CANDIDATES: Tuple[str, ...] = ("D01", "D02", "D03", "D04", "D05", "D06", "D07")
L_CANDIDATES: Tuple[str, ...] = ("D01", "D08", "D09")
CONDITIONAL_RANKS = {"D11": 11, "D12": 12, "D13": 13}
ROUND1_NAME = "round1.json"
FD_PLAN_NAME = "fd_plan.json"
RUN_META_NAME = "run_meta.json"


def _run_paths(cv_root: Path, candidate_id: str) -> Tuple[Path, Path]:
    """`cv_record.json` and `run_meta.json` of one candidate (exactly one run dir)."""
    matches = sorted(Path(cv_root).glob(f"{candidate_id}/*_logs/cv_record.json"))
    if not matches:
        raise FileNotFoundError(
            f"{candidate_id}: no cv record under {cv_root}/{candidate_id}/*_logs/"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"{candidate_id}: {len(matches)} cv records under {cv_root}; a candidate "
            "has exactly one run"
        )
    record_path = matches[0]
    meta_path = record_path.parent / RUN_META_NAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"{candidate_id}: {meta_path} is missing")
    return record_path, meta_path


def load_run(cv_root: Any, candidate_id: str) -> Dict[str, Any]:
    """Load one candidate's verified CV record and its run metadata."""
    record_path, meta_path = _run_paths(Path(cv_root), candidate_id)
    raw = json.loads(record_path.read_text(encoding="utf-8"))
    img_size = int(raw["img_size"])
    previous = cfg.ptx.model.checkpoint_dir
    cfg.ptx.model.checkpoint_dir = str(cv_root)
    try:
        record = load_cv_record(candidate_id, img_size)
    finally:
        cfg.ptx.model.checkpoint_dir = previous
    # run_meta.json is written once with its `.sha256`; a ranked run must be unedited.
    require_locked(meta_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return {
        "candidate_id": candidate_id,
        "record": record,
        "run_meta": meta,
        "record_path": str(record_path),
        "img_size": img_size,
    }


def ranking_key(run: Dict[str, Any]) -> Tuple[float, float, int]:
    """`(-S_h, cost_total, order_rank)`; exact floats, no rounding (protokol §8.4.3)."""
    return (
        -float(run["record"]["S_h"]),
        float(run["run_meta"]["cost"]["cost_total"]),
        int(run["run_meta"]["recipe"]["order_rank"]),
    )


def _rank(runs: Dict[str, Dict[str, Any]], candidates: Sequence[str]) -> List[str]:
    return sorted(candidates, key=lambda candidate: ranking_key(runs[candidate]))


def _content_sha256(recipe: Dict[str, Any]) -> str:
    """Recipe hash without the identity fields, so two ids with one recipe collide."""
    return recipe_sha256(
        {
            key: value
            for key, value in recipe.items()
            if key not in ("candidate_id", "order_rank")
        }
    )


def _check_common(runs: Dict[str, Dict[str, Any]], configs_dir: Path) -> str:
    """Every ranked run was trained under the one locked `common.yaml` (protokol §13.1)."""
    locked = require_locked(configs_dir / "common.yaml")
    mismatched = sorted(
        candidate
        for candidate, run in runs.items()
        if run["run_meta"]["common_sha256"] != locked
    )
    if mismatched:
        raise RuntimeError(
            f"runs {mismatched} were trained under a different common.yaml than the "
            f"locked one ({locked}); candidates are only comparable under one C setting"
        )
    return locked


def _flags(run: Dict[str, Any]) -> Dict[str, Any]:
    recipe = run["run_meta"]["recipe"]
    return {
        "backbone": str(recipe["backbone"]),
        "photometric": bool(recipe["photometric_enabled"]),
        "ema": bool(recipe["ema_enabled"]),
        "mixstyle": bool(recipe["mixstyle_enabled"]),
    }


def _conditional_payload(
    candidate_id: str,
    backbone: str,
    photometric: bool,
    ema: bool,
    mixstyle: bool,
    loss: str,
    reason: str,
) -> Dict[str, Any]:
    return {
        "id": candidate_id,
        "order_rank": CONDITIONAL_RANKS[candidate_id],
        "backbone": backbone,
        "photometric": bool(photometric),
        "ema": bool(ema),
        "mixstyle": bool(mixstyle),
        "loss": loss,
        "deviations": [],
        "reason": reason,
    }


def _write_generated(path: Path, payload: Dict[str, Any]) -> bool:
    """Write a generated candidate config; returning True when it is new.

    Regenerating the same content is a no-op; different content for an id that was
    already handed to a CV run raises, exactly like a write-once record.
    """
    body = yaml.safe_dump(payload, sort_keys=False)
    if path.is_file():
        if path.read_text(encoding="utf-8") != body:
            raise LockError(
                f"{path}: already generated with different content; a conditional "
                "candidate config is write-once"
            )
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return True


def _resolve_configs(configs_dir: Optional[Any]) -> Path:
    return Path(configs_dir) if configs_dir is not None else pipeline_root() / "configs"


def round1(
    cv_root: Optional[Any] = None,
    configs_dir: Optional[Any] = None,
    out_dir: Optional[Any] = None,
) -> Dict[str, Any]:
    """Rank D01-D10, open D11-D13 per protokol §8.4.4 and write `round1.json`."""
    root = pipeline_root()
    cv_root = Path(cv_root) if cv_root is not None else root / "runs" / "cv"
    configs_dir = _resolve_configs(configs_dir)
    out_root = Path(out_dir) if out_dir is not None else root / "runs" / "selection"

    runs = {candidate: load_run(cv_root, candidate) for candidate in BASE_CANDIDATES}
    ranking = _rank(runs, BASE_CANDIDATES)
    best_overall = ranking[0]
    best_augmentation = _rank(runs, G_CANDIDATES)[0]
    best_loss = _rank(runs, L_CANDIDATES)[0]

    _check_common(runs, configs_dir)
    already_run = {_content_sha256(run["run_meta"]["recipe"]) for run in runs.values()}
    common = load_common(configs_dir / "common.yaml")

    opened: Dict[str, Dict[str, Any]] = {}
    skipped: Dict[str, str] = {}

    if best_overall == "D07":
        opened["D11"] = _conditional_payload(
            "D11",
            "densenet121",
            photometric=False,
            ema=True,
            mixstyle=True,
            loss="weighted_bce",
            reason="overall winner is D07 (protokol §8.4.4)",
        )

    if best_loss in ("D08", "D09") and best_augmentation != "D01":
        payload = _conditional_payload(
            "D12",
            loss=str(runs[best_loss]["run_meta"]["recipe"]["loss"]),
            reason=(
                f"loss winner {best_loss} and augmentation winner "
                f"{best_augmentation} (protokol §8.4.4)"
            ),
            **_flags(runs[best_augmentation]),
        )
        sha = _content_sha256(compose_recipe(common, payload).to_dict())
        if sha in already_run:
            skipped["D12"] = sha
        else:
            opened["D12"] = payload

    if best_overall == "D10" and (
        best_augmentation != "D01" or best_loss != "D01"
    ):
        flags = _flags(runs[best_augmentation])
        flags["backbone"] = "efficientnet_b3"
        payload = _conditional_payload(
            "D13",
            loss=str(runs[best_loss]["run_meta"]["recipe"]["loss"]),
            reason=(
                f"overall winner D10 with augmentation {best_augmentation} and loss "
                f"{best_loss} (protokol §8.4.4)"
            ),
            **flags,
        )
        # §8.4.4: D13 keeps D10's model/input adaptation, i.e. its recorded deviations.
        payload["deviations"] = copy.deepcopy(
            runs["D10"]["run_meta"]["recipe"]["deviations"]
        )
        sha = _content_sha256(compose_recipe(common, payload).to_dict())
        if sha in already_run:
            skipped["D13"] = sha
        else:
            opened["D13"] = payload

    generated: Dict[str, str] = {}
    for candidate_id, payload in opened.items():
        path = configs_dir / "candidates" / "generated" / f"{candidate_id}.yaml"
        # `reason` documents the opening rule for humans (`round1.json`); the config
        # file itself carries only the schema `load_candidate` accepts.
        _write_generated(
            path, {key: value for key, value in payload.items() if key != "reason"}
        )
        generated[candidate_id] = str(path)

    payload = {
        "cv_root": str(cv_root),
        "candidates": {
            candidate: {
                "S_h": float(run["record"]["S_h"]),
                "cost_total": float(run["run_meta"]["cost"]["cost_total"]),
                "order_rank": int(run["run_meta"]["recipe"]["order_rank"]),
                "recipe_sha256": recipe_sha256(run["run_meta"]["recipe"]),
                "record_path": run["record_path"],
            }
            for candidate, run in runs.items()
        },
        "ranking": ranking,
        "h1": best_overall,
        "g_star": best_augmentation,
        "l_star": best_loss,
        "opened": sorted(opened),
        "skipped_duplicate_recipe": skipped,
        "generated_configs": generated,
    }
    write_once_json(out_root / ROUND1_NAME, payload)
    return payload


def final(
    cv_root: Optional[Any] = None,
    configs_dir: Optional[Any] = None,
    seeds_path: Optional[Any] = None,
    out_dir: Optional[Any] = None,
) -> Dict[str, Any]:
    """Rank every trained candidate and write + lock `fd_plan.json` (protokol §5.3)."""
    root = pipeline_root()
    cv_root = Path(cv_root) if cv_root is not None else root / "runs" / "cv"
    configs_dir = _resolve_configs(configs_dir)
    out_root = Path(out_dir) if out_dir is not None else root / "runs" / "selection"
    seeds_file = (
        Path(seeds_path) if seeds_path is not None else configs_dir / "fd_seeds.yaml"
    )

    round1_path = out_root / ROUND1_NAME
    if not round1_path.is_file():
        raise RuntimeError(
            f"{round1_path} is missing; run `ptx3 select round1` before `select final`"
        )
    round1_payload = json.loads(round1_path.read_text(encoding="utf-8"))
    opened = [str(candidate) for candidate in round1_payload["opened"]]

    runs: Dict[str, Dict[str, Any]] = {}
    for candidate in list(BASE_CANDIDATES) + opened:
        try:
            runs[candidate] = load_run(cv_root, candidate)
        except FileNotFoundError as error:
            if candidate in opened:
                raise RuntimeError(
                    f"{candidate} was opened by round 1 but has no CV record; train "
                    "every opened candidate before `select final`"
                ) from error
            raise

    _check_common(runs, configs_dir)
    generated = round1_payload.get("generated_configs", {})
    for candidate in opened:
        config_path = Path(generated[candidate])
        actual = runs[candidate]["run_meta"]["candidate_sha256"]
        if actual != sha256_file(config_path):
            raise RuntimeError(
                f"{candidate}: trained config hash {actual} differs from the generated "
                f"{config_path}; opened candidates come only from the round-1 rule"
            )

    ranking = _rank(runs, list(runs))
    winner = ranking[0]
    winner_run = runs[winner]
    record = winner_run["record"]
    meta = winner_run["run_meta"]
    recipe = meta["recipe"]

    folds = sorted(record["folds"], key=lambda entry: int(entry["fold"]))
    best_epochs = [int(entry["best_epoch"]) for entry in folds]
    if any(epoch < 1 for epoch in best_epochs):
        raise RuntimeError(f"{winner}: best_epoch must be 1-based, got {best_epochs}")
    e_fd = -(-sum(best_epochs) // len(best_epochs))

    seeds = load_fd_seeds(seeds_file)
    if seeds.status != "approved":
        raise LockError(
            f"{seeds_file}: status is {seeds.status!r}; the FD seeds must be approved "
            "and locked before `select final`"
        )
    require_locked(seeds_file)

    steps_per_epoch: List[float] = []
    for entry in meta["cost"]["folds"]:
        stopped = int(entry["stopped_epoch"]) if "stopped_epoch" in entry else 0
        if stopped < 1:
            raise RuntimeError(
                f"{winner}: cost entry has no usable stopped_epoch ({entry!r})"
            )
        steps_per_epoch.append(float(entry["optimizer_steps"]) / float(stopped))
    if not steps_per_epoch:
        raise RuntimeError(f"{winner}: the run metadata has no per-fold cost entries")
    steps_per_epoch_cv = sum(steps_per_epoch) / float(len(steps_per_epoch))

    payload = {
        "winner": winner,
        "recipe": recipe,
        "recipe_sha256": recipe_sha256(recipe),
        "S_h": float(record["S_h"]),
        "best_epochs": best_epochs,
        "e_fd": int(e_fd),
        "tau": float(record["tau"]),
        "target_sensitivity": float(record["target_sensitivity"]),
        "seeds": [int(seed) for seed in seeds.seeds],
        "steps_per_epoch_cv": float(steps_per_epoch_cv),
        "cv_root": str(cv_root),
        "winner_record": winner_run["record_path"],
        "cv_runs": {
            candidate: run["record_path"] for candidate, run in sorted(runs.items())
        },
        "ranking": ranking,
        "opened": opened,
    }
    plan_path = out_root / FD_PLAN_NAME
    write_once_json(plan_path, payload)
    lock_file(plan_path)
    return payload
