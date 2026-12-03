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
S(h) ties fall to the cheaper run (total training FLOPs over folds: actual training
images x 3 x 2 x MACs, with the image count observed per micro-batch and MACs
counted once per candidate at its evaluation resolution) and then to the
pre-registered order.
Wall-clock time is reported in the cost table but never enters the ranking. `final` ranks every candidate that
was actually trained -- the ten fixed rows plus every row round 1 opened -- and
refuses to continue when an opened row has no CV record.

`e_fd` is `ceil(mean(best_epoch))` in integer arithmetic (`best_epoch` is 1-based).
`select` reads only `runs/` and `configs/`; it never looks at a prediction file.

Every ranked run is verified before it can influence the ranking: the locked
`run_meta.json` must bind the exact `cv_record.json` bytes (`cv_record_sha256`) and
the frozen fold manifest (`fold_manifest_sha256`/`fold_manifest_path`), the manifest
file on disk must still hash to that value, and all ranked candidates must share one
manifest. A modified record, a missing record or a mixed-fold ranking is rejected.
`final` additionally requires a locked `round1.json` and ranks only the preregistered
base rows plus the D11-D13 rows that round 1 opened. Round 1 records every ranked
candidate's verified `cv_record_sha256`; `final` re-reads the records, requires each
one to still hash to the round-1 value and writes the winner's hash as
`winner_record_sha256` plus the whole `cv_runs_sha256` map into `fd_plan.json`, so
the FD run and `predict` can re-check the exact record bytes the selection used.

The plan also carries the winner's pretrained start: `init_weights_sha256` and
`pretrained_tag` are read from the winner's locked `run_meta.json` (the same file the
record binding is verified against) and written into `fd_plan.json`. `ptx3 fd` treats
those two plan values as authoritative: its own backbone hash and the CV metadata's
recorded hash must both equal the plan's value, so a plan that is older than the CV
run -- or a run metadata edited after the plan was locked -- is rejected before any
optimiser step.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from sharpness_matters.config.load_config import cfg
from sharpness_matters.ptx.corrected.cv_record import (
    FOLD_MANIFEST_PROVENANCE_VERSION,
    load_cv_record,
    run_dir,
)
from sharpness_matters.ptx.corrected.frozen import sha256_file
from sharpness_matters.ptx.corrected.threshold import (
    OOF_COMPLETION_NAME,
    verify_oof_artifacts,
)

from ptx3.config import (
    BASE_CANDIDATE_IDS,
    CANDIDATE_LOCK_NAME,
    CONDITIONAL_CANDIDATE_IDS,
    compose_recipe,
    load_candidate,
    load_common,
    load_fd_seeds,
    recipe_sha256,
)
from ptx3.lock import LockError, lock_file, require_locked, write_once_json
from ptx3.provenance import pipeline_root

BASE_CANDIDATES: Tuple[str, ...] = BASE_CANDIDATE_IDS
G_CANDIDATES: Tuple[str, ...] = ("D01", "D02", "D03", "D04", "D05", "D06", "D07")
L_CANDIDATES: Tuple[str, ...] = ("D01", "D08", "D09")
CONDITIONAL_RANKS: Dict[str, int] = {
    candidate: 11 + index
    for index, candidate in enumerate(CONDITIONAL_CANDIDATE_IDS)
}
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


def _check_record_binding(
    candidate_id: str,
    record: Dict[str, Any],
    meta: Dict[str, Any],
    record_path: Path,
) -> str:
    """Prove the ranked record is the one the locked run metadata was written for.

    Returns the SHA-256 of the record bytes that were just verified against
    `run_meta.json`; later selection steps carry it so a record changed after
    round 1 can still be detected.

    `cv_record.json` is stage 2's write-once JSON but carries no hash of its own; the
    run metadata binds its bytes at training time. A record edited afterwards (or a
    metadata file written by hand around an edited record) no longer matches and is
    rejected, as is a record whose identity or per-fold cost disagrees with the meta.
    """
    if meta.get("candidate_id") != candidate_id:
        raise RuntimeError(
            f"{candidate_id}: run_meta.json names candidate {meta.get('candidate_id')!r}"
        )
    recipe = meta.get("recipe")
    if not isinstance(recipe, dict):
        raise RuntimeError(f"{candidate_id}: run_meta.json has no recipe object")
    if recipe.get("candidate_id") != candidate_id:
        raise RuntimeError(
            f"{candidate_id}: run_meta.json recipe names candidate "
            f"{recipe.get('candidate_id')!r}"
        )
    if meta.get("recipe_sha256") != recipe_sha256(recipe):
        raise RuntimeError(
            f"{candidate_id}: run_meta.json recipe does not match its recipe_sha256; "
            "the metadata was edited after it was written"
        )
    try:
        recipe_img_size = int(recipe["img_size"])
        recipe_k_folds = int(recipe["cv"]["k_folds"])
        record_img_size = int(record["img_size"])
        record_k_folds = int(record["k_folds"])
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(
            f"{candidate_id}: record or run_meta.json has no usable image size/fold "
            f"count: {error}"
        ) from error
    if recipe_img_size != record_img_size:
        raise RuntimeError(
            f"{candidate_id}: recipe img_size {recipe_img_size} differs from the CV "
            f"record's {record_img_size}"
        )
    if recipe_k_folds != record_k_folds:
        raise RuntimeError(
            f"{candidate_id}: recipe k_folds {recipe_k_folds} differs from the CV "
            f"record's {record_k_folds}"
        )

    recorded_digest = meta.get("cv_record_sha256")
    if not isinstance(recorded_digest, str) or len(recorded_digest.strip()) != 64:
        raise RuntimeError(
            f"{candidate_id}: run_meta.json does not bind the cv record "
            "(`cv_record_sha256` missing or invalid); retrain with the current "
            "`ptx3 cv` so a modified record cannot be ranked"
        )
    actual_digest = sha256_file(record_path)
    if actual_digest != recorded_digest.strip().lower():
        raise RuntimeError(
            f"{candidate_id}: cv record {record_path} was modified after "
            f"run_meta.json was locked (recorded {recorded_digest}, file "
            f"{actual_digest}); refusing to rank it"
        )

    folds = sorted(record["folds"], key=lambda entry: int(entry["fold"]))
    cost = meta.get("cost")
    cost_folds = cost.get("folds") if isinstance(cost, dict) else None
    if not isinstance(cost_folds, list) or len(cost_folds) != len(folds):
        raise RuntimeError(
            f"{candidate_id}: run_meta.json cost entries do not cover the "
            f"{len(folds)} CV folds"
        )
    ordered_cost = sorted(
        cost_folds,
        key=lambda entry: int(entry.get("fold", -1))
        if isinstance(entry, dict)
        else -1,
    )
    for fold, cost_fold in zip(folds, ordered_cost):
        if not isinstance(cost_fold, dict):
            raise RuntimeError(
                f"{candidate_id}: run_meta.json cost entry for fold "
                f"{fold['fold']} is not an object"
            )
        try:
            same = (
                int(cost_fold["fold"]) == int(fold["fold"])
                and int(cost_fold["best_epoch"]) == int(fold["best_epoch"])
                and int(cost_fold["stopped_epoch"]) == int(fold["stopped_epoch"])
            )
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(
                f"{candidate_id}: run_meta.json cost entry for fold "
                f"{fold['fold']} lacks a usable fold/best_epoch/stopped_epoch: {error}"
            ) from error
        if not same:
            raise RuntimeError(
                f"{candidate_id}: run_meta.json cost entry for fold "
                f"{fold['fold']} ({cost_fold!r}) disagrees with the CV record "
                f"(fold {fold['fold']}, best {fold['best_epoch']}, stopped "
                f"{fold['stopped_epoch']})"
            )
    return actual_digest


def _check_manifest_binding(
    candidate_id: str,
    record: Dict[str, Any],
    meta: Dict[str, Any],
) -> str:
    """Verify the fold manifest the record cites is the file on disk, unmodified."""
    recorded = record.get("fold_manifest_sha256")
    if not isinstance(recorded, str) or len(recorded.strip()) != 64:
        raise RuntimeError(
            f"{candidate_id}: cv record has no valid fold_manifest_sha256; the fold "
            "split cannot be audited"
        )
    recorded = recorded.strip().lower()
    version = record.get("fold_manifest_provenance_version")
    if version != FOLD_MANIFEST_PROVENANCE_VERSION:
        raise RuntimeError(
            f"{candidate_id}: cv record fold-manifest provenance is {version!r}, not "
            f"{FOLD_MANIFEST_PROVENANCE_VERSION}; the trainer never proved the frame "
            "it trained on was the hashed file"
        )
    bound = meta.get("fold_manifest_sha256")
    if not isinstance(bound, str) or bound.strip().lower() != recorded:
        raise RuntimeError(
            f"{candidate_id}: run_meta.json binds fold manifest {bound!r}, but the cv "
            f"record names {recorded}"
        )
    path_value = meta.get("fold_manifest_path")
    if not isinstance(path_value, str) or not path_value.strip():
        raise RuntimeError(
            f"{candidate_id}: run_meta.json does not name the fold manifest it used "
            "(`fold_manifest_path` missing); retrain with the current `ptx3 cv`"
        )
    path = Path(path_value)
    if not path.is_file():
        raise RuntimeError(
            f"{candidate_id}: fold manifest bound by the run is missing: {path}; "
            "restore the frozen manifest, do not retrain"
        )
    actual = sha256_file(path)
    if actual != recorded:
        raise RuntimeError(
            f"{candidate_id}: fold manifest {path} was modified after the run "
            f"(recorded {recorded}, file {actual}); refusing to rank the candidate"
        )
    return recorded


def _check_oof_artifacts(
    candidate_id: str, record: Dict[str, Any], record_path: Path
) -> Dict[str, Any]:
    """Refuse to rank a run whose OOF artifacts are incomplete or changed.

    The trainer publishes the OOF csv, the τ grid, the OOF summary and, last, a
    locked `oof_completion.json` that binds the three SHA-256 values and the locked
    τ. `verify_oof_artifacts` re-checks that record and the artifact bytes, so a
    truncated write (no completion record), a missing/locked-out artifact, or a
    changed τ cannot reach a ranking. Read-only; nothing is repaired here.
    """
    try:
        return verify_oof_artifacts(record, directory=record_path.parent)
    except RuntimeError as error:
        raise RuntimeError(
            f"{candidate_id}: OOF artifacts under {record_path.parent} are not "
            f"usable ({OOF_COMPLETION_NAME} is the write-once completion record): "
            f"{error}"
        ) from error


def _check_pretrained_start(
    candidate_id: str, meta: Dict[str, Any]
) -> Tuple[str, str]:
    """The winner's locked pretrained start, carried into `fd_plan.json`.

    `run_meta.json` records the backbone hash and the pretrained tag captured before
    the first optimiser step (protokol §5.3). The plan binds both values so FD can
    prove it starts from the same defined initialisation; a metadata file written
    before that check (missing hash or tag) is refused rather than guessed around.
    """
    init_sha256 = meta.get("init_weights_sha256")
    if not isinstance(init_sha256, str) or len(init_sha256.strip()) != 64:
        raise RuntimeError(
            f"{candidate_id}: run_meta.json has no valid init_weights_sha256; the FD "
            "plan cannot bind the pretrained start (re-run `ptx3 cv` for the winner)"
        )
    init_sha256 = init_sha256.strip().lower()
    if any(char not in "0123456789abcdef" for char in init_sha256):
        raise RuntimeError(
            f"{candidate_id}: run_meta.json init_weights_sha256 {init_sha256!r} is not "
            "a SHA-256 hex digest; the FD plan cannot bind the pretrained start"
        )
    pretrained_tag = meta.get("pretrained_tag")
    if not isinstance(pretrained_tag, str) or not pretrained_tag.strip():
        raise RuntimeError(
            f"{candidate_id}: run_meta.json has no pretrained_tag "
            f"(got {pretrained_tag!r}); the winner did not start from pretrained "
            "weights, so FD cannot reproduce its initialisation"
        )
    return init_sha256, pretrained_tag.strip()


def _check_fold_manifests(runs: Dict[str, Dict[str, Any]]) -> str:
    """Every ranked candidate must share one fold manifest (protokol §5.1)."""
    hashes = {
        candidate: run["fold_manifest_sha256"] for candidate, run in runs.items()
    }
    distinct = sorted(set(hashes.values()))
    if len(distinct) > 1:
        grouped = {
            digest: sorted(
                candidate for candidate, value in hashes.items() if value == digest
            )
            for digest in distinct
        }
        raise RuntimeError(
            f"ranked runs were cross-validated on different fold manifests: {grouped}; "
            "candidates are only comparable on one frozen split"
        )
    if not distinct:
        raise RuntimeError("no ranked run carries a fold manifest hash")
    return distinct[0]


def load_run(cv_root: Any, candidate_id: str) -> Dict[str, Any]:
    """Load one candidate's verified CV record and its run metadata."""
    cv_root = Path(cv_root)
    record_path, meta_path = _run_paths(cv_root, candidate_id)
    try:
        raw = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"{candidate_id}: cannot read {record_path}: {error}"
        ) from error
    if raw.get("model_name") != candidate_id:
        raise RuntimeError(
            f"{candidate_id}: cv record {record_path} names model "
            f"{raw.get('model_name')!r}; the run directory and the record disagree"
        )
    try:
        img_size = int(raw["img_size"])
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(
            f"{candidate_id}: cv record has no usable img_size: {error}"
        ) from error

    previous = cfg.ptx.model.checkpoint_dir
    cfg.ptx.model.checkpoint_dir = str(cv_root)
    try:
        expected = run_dir(candidate_id, img_size).resolve()
        if record_path.parent.resolve() != expected:
            raise RuntimeError(
                f"{candidate_id}: cv record sits in {record_path.parent}, but its "
                f"identity ({candidate_id}, {img_size}) names {expected}; "
                "one candidate has exactly one canonical run directory"
            )
        record = load_cv_record(candidate_id, img_size)
    finally:
        cfg.ptx.model.checkpoint_dir = previous

    # run_meta.json is written once with its `.sha256`; a ranked run must be unedited.
    require_locked(meta_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    record_sha256 = _check_record_binding(candidate_id, record, meta, record_path)
    manifest_sha256 = _check_manifest_binding(candidate_id, record, meta)
    # Pre-selection gate: the OOF csv/grid/summary completion record and its hashes
    # must verify before the run's S(h)/tau can influence a ranking or FD plan.
    _check_oof_artifacts(candidate_id, record, record_path)
    return {
        "candidate_id": candidate_id,
        "record": record,
        "run_meta": meta,
        "record_path": str(record_path),
        "cv_record_sha256": record_sha256,
        "img_size": img_size,
        "fold_manifest_sha256": manifest_sha256,
    }


def ranking_key(run: Dict[str, Any]) -> Tuple[float, float, int]:
    """`(-S_h, cost_total, order_rank)`; exact floats, no rounding (protokol §8.4.3).

    ``cost_total`` is the total training FLOPs recorded by the CV run (never
    wall-clock, never the parameter count); equal keys fall to ``order_rank``.
    """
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


def _check_candidates(runs: Dict[str, Dict[str, Any]], configs_dir: Path) -> None:
    """Every ranked base run was trained from its locked candidate file (protokol §13.2).

    `run_meta.json` binds the candidate file's bytes at training time. Comparing that
    digest to the write-once `candidates.lock.json` proves the ten preregistered rows
    were not edited between locking and training. Conditional rows are checked by
    `final` against the round-1 generated config instead.
    """
    lock_path = Path(configs_dir) / CANDIDATE_LOCK_NAME
    if not lock_path.is_file():
        raise RuntimeError(
            f"{lock_path}: the candidate configs are not locked; run "
            "`ptx3 lock candidates` before ranking (protokol §13.2)"
        )
    require_locked(lock_path)
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    entries = payload.get("candidates") if isinstance(payload, dict) else None
    if not isinstance(entries, dict):
        raise RuntimeError(f"{lock_path}: the candidate lock has no `candidates` mapping")
    for candidate in sorted(set(runs) & set(BASE_CANDIDATE_IDS)):
        entry = entries.get(candidate)
        if not isinstance(entry, dict) or not entry.get("sha256") or not entry.get("file"):
            raise RuntimeError(
                f"{lock_path}: candidate {candidate} is missing from the locked table; "
                "rerun `ptx3 lock candidates` over the ten preregistered rows"
            )
        actual = runs[candidate]["run_meta"].get("candidate_sha256")
        if actual != entry["sha256"]:
            raise RuntimeError(
                f"{candidate}: run_meta.json binds candidate hash {actual!r}, but the "
                f"locked {entry['file']} hashes to {entry['sha256']}; the candidate "
                "config changed after locking or the run used another file"
            )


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
    _check_candidates(runs, configs_dir)
    fold_manifest_sha256 = _check_fold_manifests(runs)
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
        "fold_manifest_sha256": fold_manifest_sha256,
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
        "cv_record_sha256": {
            candidate: run["cv_record_sha256"] for candidate, run in runs.items()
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
    """Rank every trained candidate and write + lock `fd_plan.json` (protokol §5.3).

    The plan carries the one approved FD seed from the locked `fd_seeds.yaml`; the
    protocol fixes a single seed, so a multi-seed list is refused by `load_fd_seeds`.
    """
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
    # The opened rows are the only non-base candidates `final` may rank; an edited
    # round1.json must not smuggle an unregistered candidate into the FD plan.
    require_locked(round1_path)
    round1_payload = json.loads(round1_path.read_text(encoding="utf-8"))
    if not isinstance(round1_payload, dict) or not isinstance(
        round1_payload.get("opened"), list
    ):
        raise RuntimeError(
            f"{round1_path} is not a round-1 record with an `opened` list; rerun "
            "`ptx3 select round1`"
        )
    opened = [str(candidate) for candidate in round1_payload["opened"]]
    if len(opened) != len(set(opened)):
        raise RuntimeError(
            f"{round1_path} lists a candidate more than once: {opened}"
        )
    unregistered = sorted(set(opened) - set(CONDITIONAL_RANKS))
    if unregistered:
        raise RuntimeError(
            f"{round1_path} opens {unregistered}; only the preregistered conditional "
            f"candidates {sorted(CONDITIONAL_RANKS)} may be ranked by `select final`"
        )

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
    _check_candidates(runs, configs_dir)
    fold_manifest_sha256 = _check_fold_manifests(runs)
    recorded_manifest = round1_payload.get("fold_manifest_sha256")
    if recorded_manifest != fold_manifest_sha256:
        raise RuntimeError(
            f"{round1_path} records fold manifest {recorded_manifest!r}, but the "
            f"ranked runs share {fold_manifest_sha256}; round 1 and final disagree "
            "on the split"
        )
    recorded_hashes = round1_payload.get("cv_record_sha256")
    if not isinstance(recorded_hashes, dict):
        raise RuntimeError(
            f"{round1_path} carries no per-candidate cv record hashes; rerun "
            "`ptx3 select round1` with the current `ptx3`"
        )
    for candidate, run in runs.items():
        recorded_digest = recorded_hashes.get(candidate)
        if recorded_digest is None:
            if candidate in BASE_CANDIDATES:
                raise RuntimeError(
                    f"{round1_path} does not bind candidate {candidate}'s cv record; "
                    "rerun `ptx3 select round1` with the current `ptx3`"
                )
            # A conditional row has no CV record when round 1 opens it, so there is
            # no round-1 hash to compare; its hash enters the plan below.
            continue
        if not isinstance(recorded_digest, str) or len(recorded_digest.strip()) != 64:
            raise RuntimeError(
                f"{round1_path}: candidate {candidate} has no valid cv_record_sha256; "
                "rerun `ptx3 select round1` with the current `ptx3`"
            )
        actual_digest = run["cv_record_sha256"]
        if recorded_digest.strip().lower() != actual_digest:
            raise RuntimeError(
                f"{candidate}: cv record {run['record_path']} was modified after "
                f"round 1 (round1 {recorded_digest}, file {actual_digest}); refusing "
                "to rank a record that changed between round 1 and final"
            )
    generated = round1_payload.get("generated_configs", {})
    if not isinstance(generated, dict):
        raise RuntimeError(
            f"{round1_path} generated_configs is not an object; the round-1 record "
            "is malformed"
        )
    missing_configs = sorted(set(opened) - set(generated))
    if missing_configs:
        raise RuntimeError(
            f"{round1_path} opens {missing_configs} without a generated config; the "
            "round-1 record is incomplete"
        )
    for candidate in opened:
        config_path = Path(generated[candidate])
        generated_config = load_candidate(config_path)
        if (
            generated_config.id != candidate
            or generated_config.order_rank != CONDITIONAL_RANKS[candidate]
        ):
            raise RuntimeError(
                f"{candidate}: generated config {config_path} names "
                f"{generated_config.id!r} rank {generated_config.order_rank}; the "
                f"preregistered row is {candidate} rank {CONDITIONAL_RANKS[candidate]}"
            )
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
    init_weights_sha256, pretrained_tag = _check_pretrained_start(winner, meta)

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
        "fold_manifest_sha256": fold_manifest_sha256,
        "winner_record": winner_run["record_path"],
        "winner_record_sha256": winner_run["cv_record_sha256"],
        "init_weights_sha256": init_weights_sha256,
        "pretrained_tag": pretrained_tag,
        "cv_runs": {
            candidate: run["record_path"] for candidate, run in sorted(runs.items())
        },
        "cv_runs_sha256": {
            candidate: run["cv_record_sha256"]
            for candidate, run in sorted(runs.items())
        },
        "ranking": ranking,
        "opened": opened,
    }
    plan_path = out_root / FD_PLAN_NAME
    write_once_json(plan_path, payload)
    lock_file(plan_path)
    return payload
