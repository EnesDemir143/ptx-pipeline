"""``ptx3`` command line: one function call per command, no pipeline logic (protokol §13).

Every subcommand parses its arguments, calls exactly one function from the package and
prints what that function returned. The order the commands must be run in, and which
of them need separate authorisation (training, weight download, E1-E5 inference, XAI
runs), is written in ``README.md``.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import click

from ptx3.config import load_common, load_fd_seeds
from ptx3.lock import LockError, lock_file
from ptx3.predict import init_exposure_log, predict_cohort
from ptx3.provenance import pipeline_root
from ptx3.report.plans import DEFAULT_RUN_ID_TEMPLATE, build_final_plan
from ptx3.report.seeds import summarize
from ptx3.select import final as select_final
from ptx3.select import round1 as select_round1
from ptx3.train.cv import run_candidate_cv
from ptx3.train.fd import train_fd
from ptx3.xai.run_final import lock_xai, run_final_xai
from ptx3.xai.run_oof import run_oof_xai

EXPOSURE_LOG_NAME = "e1_exposure.jsonl"


def _translate_errors(func):
    """Report a package error as a clean CLI failure instead of a traceback."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except click.ClickException:
            raise
        except (LockError, FileNotFoundError, ValueError, KeyError, RuntimeError) as error:
            raise click.ClickException(str(error)) from error

    return wrapper


def _emit(payload: Dict[str, Any]) -> None:
    click.echo(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _root() -> Path:
    return pipeline_root()


def _configs() -> Path:
    return _root() / "configs"


def _parse_seeds(text: str) -> List[int]:
    seeds = []
    for chunk in str(text).replace(" ", "").split(","):
        if not chunk:
            continue
        try:
            seeds.append(int(chunk))
        except ValueError as error:
            raise click.BadParameter(
                f"{text!r}: {chunk!r} is not an integer seed"
            ) from error
    if not seeds:
        raise click.BadParameter(f"{text!r}: no seed given")
    return seeds


def _require_approved(path: Path, status: str) -> None:
    if status != "approved":
        raise LockError(
            f"{path}: status is {status!r}; the settings must be approved by the team "
            "before they are locked (protokol §13.1)"
        )


# --------------------------------------------------------------------------- group


@click.group()
def cli() -> None:
    """PTX stage-3a/FD/3b pipeline (D01-D13 CV, FD, locked-cohort prediction, XAI)."""


# ------------------------------------------------------------------- exposure log


@cli.command("init-exposure-log")
@click.option(
    "--path",
    "log_path",
    default=None,
    type=click.Path(dir_okay=False),
    help="Exposure-log file; defaults to logs/e1_exposure.jsonl in the pipeline root.",
)
@_translate_errors
def init_exposure_log_command(log_path: Optional[str]) -> None:
    """Create the append-only E1 exposure log (protokol §7.1)."""
    target = Path(log_path) if log_path else _root() / "logs" / EXPOSURE_LOG_NAME
    _emit({"exposure_log": str(init_exposure_log(target))})


# ------------------------------------------------------------------------- locking


@cli.group()
def lock() -> None:
    """Lock an approved settings file (`<file>.sha256`)."""


@lock.command("common")
@click.option("--path", "common_path", default=None, type=click.Path(dir_okay=False))
@_translate_errors
def lock_common_command(common_path: Optional[str]) -> None:
    """Lock `common.yaml` once the team approved it."""
    target = Path(common_path) if common_path else _configs() / "common.yaml"
    _require_approved(target, load_common(target).status)
    _emit({"locked": lock_file(target), "path": str(target)})


@lock.command("seeds")
@click.option("--path", "seeds_path", default=None, type=click.Path(dir_okay=False))
@_translate_errors
def lock_seeds_command(seeds_path: Optional[str]) -> None:
    """Lock `fd_seeds.yaml` once the three FD seeds are approved."""
    target = Path(seeds_path) if seeds_path else _configs() / "fd_seeds.yaml"
    _require_approved(target, load_fd_seeds(target).status)
    _emit({"locked": lock_file(target), "path": str(target)})


def _run_xai_lock(xai_path: Optional[str]) -> None:
    """Lock `xai.yaml`; shared by `lock xai` and the canonical `xai lock`."""
    target = Path(xai_path) if xai_path else _configs() / "xai.yaml"
    _emit({"locked": lock_xai(target), "path": str(target)})


@lock.command("xai")
@click.option("--path", "xai_path", default=None, type=click.Path(dir_okay=False))
@_translate_errors
def lock_xai_command(xai_path: Optional[str]) -> None:
    """Lock `xai.yaml` (same command as `ptx3 xai lock`)."""
    _run_xai_lock(xai_path)


# ----------------------------------------------------------------------------- CV


@cli.command("cv")
@click.option(
    "--candidate",
    "candidate_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="configs/candidates/Dxx.yaml",
)
@click.option("--common", "common_path", default=None, type=click.Path(dir_okay=False))
@click.option("--out-root", default=None, type=click.Path(file_okay=False))
@click.option("--logs-dir", default=None, type=click.Path(file_okay=False))
@click.option("--accelerator", default="auto", show_default=True)
@_translate_errors
def cv_command(
    candidate_path: str,
    common_path: Optional[str],
    out_root: Optional[str],
    logs_dir: Optional[str],
    accelerator: str,
) -> None:
    """Cross-validate one candidate (trains: needs separate authorisation)."""
    result = run_candidate_cv(
        candidate_path,
        common_path=common_path,
        out_root=out_root,
        logs_dir=logs_dir,
        accelerator=accelerator,
    )
    _emit(
        {
            "candidate": result["record"]["model_name"],
            "run_dir": str(result["run_dir"]),
            "record_path": str(result["record_path"]),
            "meta_path": str(result["meta_path"]),
        }
    )


# ------------------------------------------------------------------------- select


@cli.group()
def select() -> None:
    """Rank CV candidates and freeze the FD plan."""


@select.command("round1")
@click.option("--cv-root", default=None, type=click.Path(file_okay=False))
@click.option("--configs-dir", default=None, type=click.Path(file_okay=False))
@click.option("--out-dir", default=None, type=click.Path(file_okay=False))
@_translate_errors
def select_round1_command(
    cv_root: Optional[str], configs_dir: Optional[str], out_dir: Optional[str]
) -> None:
    """Rank D01-D10 and open D11-D13 (protokol §8.4.4)."""
    _emit(select_round1(cv_root=cv_root, configs_dir=configs_dir, out_dir=out_dir))


@select.command("final")
@click.option("--cv-root", default=None, type=click.Path(file_okay=False))
@click.option("--configs-dir", default=None, type=click.Path(file_okay=False))
@click.option("--seeds", "seeds_path", default=None, type=click.Path(dir_okay=False))
@click.option("--out-dir", default=None, type=click.Path(file_okay=False))
@_translate_errors
def select_final_command(
    cv_root: Optional[str],
    configs_dir: Optional[str],
    seeds_path: Optional[str],
    out_dir: Optional[str],
) -> None:
    """Rank every trained candidate and write + lock `fd_plan.json` (protokol §5.3)."""
    _emit(
        select_final(
            cv_root=cv_root,
            configs_dir=configs_dir,
            seeds_path=seeds_path,
            out_dir=out_dir,
        )
    )


# ----------------------------------------------------------------------------- FD


@cli.command("fd")
@click.option("--seed", "seed", required=True, type=int)
@click.option(
    "--plan",
    "plan_path",
    default=None,
    type=click.Path(dir_okay=False),
    help="Locked runs/selection/fd_plan.json.",
)
@click.option("--out-root", default=None, type=click.Path(file_okay=False))
@click.option("--accelerator", default="auto", show_default=True)
@_translate_errors
def fd_command(
    seed: int, plan_path: Optional[str], out_root: Optional[str], accelerator: str
) -> None:
    """Train one FD seed of the locked winner (trains: needs separate authorisation)."""
    target = (
        Path(plan_path) if plan_path else _root() / "runs" / "selection" / "fd_plan.json"
    )
    _emit(train_fd(target, seed, out_root=out_root, accelerator=accelerator))


# ------------------------------------------------------------------------ predict


def _fd_context(checkpoint: Path) -> Dict[str, Any]:
    """Recipe, CV-record path and tau of the FD run that wrote ``checkpoint``.

    The `fd_record.json` next to the checkpoint names the winner, its CV record
    (``winner_record``) and tau; the recipe itself is the one recorded in the winner's
    `run_meta.json`, so nothing about the run is guessed from the file name.
    """
    record_path = checkpoint.parent / "fd_record.json"
    if not record_path.is_file():
        raise click.ClickException(
            f"{record_path} is missing; `predict` reads the recipe, the CV record and "
            "tau from the FD record next to the checkpoint"
        )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    winner_record = record.get("winner_record")
    if not winner_record:
        raise click.ClickException(f"{record_path}: no winner_record")
    meta_path = Path(winner_record).parent / "run_meta.json"
    if not meta_path.is_file():
        raise click.ClickException(f"{meta_path} is missing; the winner's recipe is unknown")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if "recipe" not in meta:
        raise click.ClickException(f"{meta_path}: no recipe")
    return {
        "fd_record": record,
        "record_path": str(winner_record),
        "recipe": meta["recipe"],
        "tau": float(record["tau"]),
    }


@cli.command("predict")
@click.option(
    "--checkpoint",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="FD seed final.ckpt (the FD record must sit next to it).",
)
@click.option("--cohort", required=True, help="One of ptx3.data.COHORTS.")
@click.option("--run-id", required=True)
@click.option("--seen-by", default=None, help="Required for the E1 holdout only.")
@click.option("--out-dir", default=None, type=click.Path(file_okay=False))
@click.option("--e5-manifest", default=None, type=click.Path(dir_okay=False))
@click.option("--batch-size", default=32, type=int, show_default=True)
@_translate_errors
def predict_command(
    checkpoint: str,
    cohort: str,
    run_id: str,
    seen_by: Optional[str],
    out_dir: Optional[str],
    e5_manifest: Optional[str],
    batch_size: int,
) -> None:
    """Score one locked cohort with one FD checkpoint (E1-E5: separate authorisation)."""
    context = _fd_context(Path(checkpoint))
    path = predict_cohort(
        checkpoint,
        cohort,
        run_id,
        context["tau"],
        recipe=context["recipe"],
        record_path=context["record_path"],
        e5_manifest=e5_manifest,
        out_dir=out_dir,
        seen_by=seen_by,
        batch_size=batch_size,
    )
    _emit({"predictions": str(path), "tau": context["tau"], "cohort": cohort})


# ---------------------------------------------------------------------------- XAI


@cli.group()
def xai() -> None:
    """Out-of-fold XAI pilot, the xai.yaml lock and the final-cohort XAI run."""


@xai.command("oof")
@click.option(
    "--cv-root",
    default=None,
    type=click.Path(file_okay=False),
    help="runs/cv (or the winner's own run directory).",
)
@click.option(
    "--xai-config",
    default=None,
    type=click.Path(dir_okay=False),
    help="configs/xai.yaml; defaults to the pipeline's copy.",
)
@click.option("--winner", default=None, help="Winner id; read from fd_plan.json when omitted.")
@click.option("--out-dir", default=None, type=click.Path(file_okay=False))
@click.option(
    "--device",
    default=None,
    help="Torch device; defaults to cuda when available, else cpu.",
)
@click.option("--no-faithfulness", is_flag=True, default=False)
@_translate_errors
def xai_oof_command(
    cv_root: Optional[str],
    xai_config: Optional[str],
    winner: Optional[str],
    out_dir: Optional[str],
    device: Optional[str],
    no_faithfulness: bool,
) -> None:
    """Run the OOF XAI pilot on the winner's five fold checkpoints (protokol §9.3-§9.7)."""
    root = Path(cv_root) if cv_root else _root() / "runs" / "cv"
    config = Path(xai_config) if xai_config else _configs() / "xai.yaml"
    _emit(
        run_oof_xai(
            root,
            config,
            out_dir=out_dir,
            winner=winner,
            device=device,
            faithfulness=not no_faithfulness,
        )
    )


@xai.command("lock")
@click.option("--path", "xai_path", default=None, type=click.Path(dir_okay=False))
@_translate_errors
def xai_lock_command(xai_path: Optional[str]) -> None:
    """Lock `xai.yaml` once the OOF pilot filled every post-pilot field."""
    _run_xai_lock(xai_path)


@xai.command("final")
@click.option("--seed", "seed_values", multiple=True, type=int, help="Repeatable FD seed.")
@click.option("--seeds", "seeds_text", default=None, help="Comma list, e.g. 11,22,33.")
@click.option("--fd-root", default=None, type=click.Path(file_okay=False))
@click.option("--xai-config", default=None, type=click.Path(dir_okay=False))
@click.option("--plan", "plan_path", default=None, type=click.Path(dir_okay=False))
@click.option(
    "--cohorts",
    "cohorts_text",
    default="ptx498,chexlocalize",
    show_default=True,
)
@click.option("--out-dir", default=None, type=click.Path(file_okay=False))
@click.option(
    "--device",
    default=None,
    help="Torch device; defaults to cuda when available, else cpu.",
)
@click.option("--no-faithfulness", is_flag=True, default=False)
@_translate_errors
def xai_final_command(
    seed_values: Tuple[int, ...],
    seeds_text: Optional[str],
    fd_root: Optional[str],
    xai_config: Optional[str],
    plan_path: Optional[str],
    cohorts_text: str,
    out_dir: Optional[str],
    device: Optional[str],
    no_faithfulness: bool,
) -> None:
    """Score the locked E3/E4 XAI cohorts with every FD seed (separate authorisation)."""
    seeds = list(seed_values) if seed_values else _parse_seeds(seeds_text or "")
    config = Path(xai_config) if xai_config else _configs() / "xai.yaml"
    root = Path(fd_root) if fd_root else _root() / "runs" / "fd"
    cohorts = [chunk.strip() for chunk in cohorts_text.split(",") if chunk.strip()]
    _emit(
        run_final_xai(
            root,
            seeds,
            config,
            cohorts=cohorts,
            out_dir=out_dir,
            plan_path=plan_path,
            device=device,
            faithfulness=not no_faithfulness,
        )
    )


# ------------------------------------------------------------------------- report


@cli.group()
def report() -> None:
    """Descriptive three-seed summary and the stage-2 analysis plan."""


@report.command("seeds")
@click.option("--baseline", "baseline_csv", required=True, type=click.Path(dir_okay=False))
@click.option(
    "--fd",
    "fd_specs",
    multiple=True,
    required=True,
    help="SEED=PATH of one FD prediction CSV (repeatable).",
)
@click.option("--label-column", default="label", show_default=True)
@click.option("--n-bootstrap", default=2000, type=int, show_default=True)
@click.option("--seed", "boot_seed", default=42, type=int, show_default=True)
@click.option("--out", "out_path", default=None, type=click.Path(dir_okay=False))
@_translate_errors
def report_seeds_command(
    baseline_csv: str,
    fd_specs: Tuple[str, ...],
    label_column: str,
    n_bootstrap: int,
    boot_seed: int,
    out_path: Optional[str],
) -> None:
    """Per-seed AUROC, ΔAUC(FD−B), mean/SD and a mean-Δ bootstrap interval."""
    fd_csvs: Dict[int, str] = {}
    for spec in fd_specs:
        if "=" not in spec:
            raise click.BadParameter(f"{spec!r} is not SEED=PATH")
        seed_text, path_text = spec.split("=", 1)
        try:
            seed_value = int(seed_text)
        except ValueError as error:
            raise click.BadParameter(f"{spec!r}: {seed_text!r} is not a seed") from error
        fd_csvs[seed_value] = path_text
    summary = summarize(
        baseline_csv,
        fd_csvs,
        label_column=label_column,
        n_bootstrap=n_bootstrap,
        seed=boot_seed,
    )
    if out_path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary = dict(summary)
        summary["out"] = str(target)
    _emit(summary)


@report.command("plan")
@click.option("--baseline-dir", required=True, type=click.Path(file_okay=False))
@click.option("--fd-pred-root", required=True, type=click.Path(file_okay=False))
@click.option("--xai-root", required=True, type=click.Path(file_okay=False))
@click.option(
    "--seeds",
    "seeds_text",
    default=None,
    help="Comma list; defaults to the locked fd_plan.json's approved seeds.",
)
@click.option("--out", "out_path", required=True, type=click.Path(dir_okay=False))
@click.option(
    "--run-id-template",
    default=DEFAULT_RUN_ID_TEMPLATE,
    show_default=True,
    help="FD prediction run id; formatted with {winner} and {seed}.",
)
@click.option(
    "--fd-plan",
    "plan_path",
    default=None,
    type=click.Path(dir_okay=False),
    help="Locked runs/selection/fd_plan.json (winner + approved seeds).",
)
@click.option(
    "--xai-config",
    default=None,
    type=click.Path(dir_okay=False),
    help="Locked configs/xai.yaml (selected L, blur width, cam threshold).",
)
@_translate_errors
def report_plan_command(
    baseline_dir: str,
    fd_pred_root: str,
    xai_root: str,
    seeds_text: Optional[str],
    out_path: str,
    run_id_template: str,
    plan_path: Optional[str],
    xai_config: Optional[str],
) -> None:
    """Pre-register the stage-2 analysis plans (locking is a separate human step)."""
    seeds = None if seeds_text is None else _parse_seeds(seeds_text)
    written = build_final_plan(
        baseline_dir,
        fd_pred_root,
        xai_root,
        seeds,
        out_path,
        run_id_template=run_id_template,
        plan_path=plan_path,
        xai_config=xai_config,
    )
    _emit(
        {
            "analysis_plan": written["plan"],
            "analysis_plan_hi_rescam": written["plan_h"],
        }
    )


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
