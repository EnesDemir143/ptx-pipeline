"""V5 (part 3): the `ptx3` CLI wiring — every subcommand, argument parsing, one call."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from ptx3 import cli as cli_module
from ptx3.lock import lock_file

TOP_LEVEL = (
    "init-exposure-log",
    "lock",
    "cv",
    "select",
    "fd",
    "predict",
    "xai",
    "report",
)
GROUP_COMMANDS = {
    "lock": ("common", "seeds", "xai"),
    "select": ("round1", "final"),
    "xai": ("oof", "lock", "final"),
    "report": ("seeds", "plan"),
}


def _invoke(*args):
    return CliRunner().invoke(cli_module.cli, list(args))


def test_help_lists_every_registered_command():
    result = _invoke("--help")
    assert result.exit_code == 0
    for name in TOP_LEVEL:
        assert name in result.output

    for group, commands in GROUP_COMMANDS.items():
        grouped = _invoke(group, "--help")
        assert grouped.exit_code == 0, grouped.output
        for command in commands:
            assert command in grouped.output, (group, command)

    for command in ("oof", "final"):
        helped = _invoke("xai", command, "--help")
        assert helped.exit_code == 0, helped.output
        assert "--device" in helped.output


def test_init_exposure_log_creates_the_file(tmp_path):
    target = tmp_path / "logs" / "e1_exposure.jsonl"
    result = _invoke("init-exposure-log", "--path", str(target))
    assert result.exit_code == 0, result.output
    assert target.is_file()
    assert str(target) in result.output


def test_lock_common_refuses_a_draft(tmp_path):
    payload = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs" / "common.yaml").read_text(
            encoding="utf-8"
        )
    )
    payload["status"] = "draft"
    path = tmp_path / "common.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    result = _invoke("lock", "common", "--path", str(path))
    assert result.exit_code == 1
    assert "approved" in result.output
    assert not Path(str(path) + ".sha256").exists()


def test_xai_lock_names_the_missing_pilot_fields(tmp_path):
    payload = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs" / "xai.yaml").read_text(
            encoding="utf-8"
        )
    )
    payload["status"] = "approved"
    path = tmp_path / "xai.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    result = _invoke("xai", "lock", "--path", str(path))
    assert result.exit_code == 1
    assert "selected.l_option" in result.output
    assert not Path(str(path) + ".sha256").exists()

    aliased = _invoke("lock", "xai", "--path", str(path))
    assert aliased.exit_code == 1
    assert "selected.l_option" in aliased.output


def test_report_seeds_writes_the_descriptive_summary(tmp_path):
    baseline = tmp_path / "baseline.csv"
    pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "label": [0, 0, 1, 1],
            "prob": [0.1, 0.4, 0.6, 0.9],
        }
    ).to_csv(baseline, index=False)
    seed_csv = tmp_path / "seed11.csv"
    pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "label": [0, 0, 1, 1],
            "prob": [0.2, 0.3, 0.5, 0.7],
        }
    ).to_csv(seed_csv, index=False)
    out = tmp_path / "summary.json"

    result = _invoke(
        "report",
        "seeds",
        "--baseline",
        str(baseline),
        "--fd",
        "11={}".format(seed_csv),
        "--n-bootstrap",
        "50",
        "--out",
        str(out),
    )
    assert result.exit_code == 0, result.output
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["seeds"] == [11]
    assert summary["per_seed"][0]["delta_auc"] == pytest.approx(0.0)
    assert summary["mean_delta"] == pytest.approx(0.0)


def _locked_fd_plan(tmp_path: Path) -> Path:
    path = tmp_path / "selection" / "fd_plan.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"winner": "D01", "seeds": [11, 22, 33]}), encoding="utf-8")
    lock_file(path)
    return path


def _locked_xai(tmp_path: Path) -> Path:
    payload = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs" / "xai.yaml").read_text(
            encoding="utf-8"
        )
    )
    payload["status"] = "approved"
    payload["selected"] = {
        "l_option": "head_conv",
        "blur_sigma_px": 4.0,
        "geometry": "full_extent",
        "cam_threshold": 0.5,
    }
    payload["margins"] = {
        "delta_F": 0.01,
        "eps_F": 0.01,
        "eps_AUPRC": 0.01,
        "delta_L": 0.01,
        "delta_R": 0.01,
    }
    payload["divergence_min_fraction"] = 0.5
    payload["area_tertiles"] = [0.02, 0.06]
    path = tmp_path / "configs" / "xai.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    lock_file(path)
    return path


def test_report_plan_pre_registers_both_plans(tmp_path, monkeypatch):
    from ptx3.report import plans as plans_module

    monkeypatch.setattr(plans_module, "BOOTSTRAP_N", 10)
    fd_plan = _locked_fd_plan(tmp_path)
    xai_path = _locked_xai(tmp_path)

    result = _invoke(
        "report",
        "plan",
        "--baseline-dir",
        str(tmp_path / "predictions" / "baseline"),
        "--fd-pred-root",
        str(tmp_path / "predictions"),
        "--xai-root",
        str(tmp_path / "xai_final"),
        "--out",
        str(tmp_path / "analysis_plan.json"),
        "--fd-plan",
        str(fd_plan),
        "--xai-config",
        str(xai_path),
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert Path(payload["analysis_plan"]).is_file()
    assert Path(payload["analysis_plan_hi_rescam"]).is_file()
    assert payload["analysis_plan_hi_rescam"] == str(tmp_path / "analysis_plan_h.json")

    # the cam threshold is no longer a CLI override: it comes from the locked xai.yaml
    rejected = _invoke(
        "report",
        "plan",
        "--baseline-dir",
        str(tmp_path / "predictions" / "baseline"),
        "--fd-pred-root",
        str(tmp_path / "predictions"),
        "--xai-root",
        str(tmp_path / "xai_final"),
        "--out",
        str(tmp_path / "other.json"),
        "--cam-threshold",
        "0.9",
    )
    assert rejected.exit_code != 0


def test_cv_command_calls_one_function(tmp_path, monkeypatch):
    candidate = tmp_path / "D01.yaml"
    candidate.write_text("id: D01\n", encoding="utf-8")
    captured = {}

    def fake_run_candidate_cv(candidate_path, **kwargs):
        captured["candidate_path"] = candidate_path
        captured.update(kwargs)
        return {
            "record": {"model_name": "D01"},
            "run_dir": tmp_path / "run",
            "record_path": tmp_path / "run" / "cv_record.json",
            "meta_path": tmp_path / "run" / "run_meta.json",
        }

    monkeypatch.setattr(cli_module, "run_candidate_cv", fake_run_candidate_cv)
    result = _invoke("cv", "--candidate", str(candidate), "--accelerator", "cpu")
    assert result.exit_code == 0, result.output
    assert captured["candidate_path"] == str(candidate)
    assert captured["accelerator"] == "cpu"
    assert "cv_record.json" in result.output


def _fd_layout(tmp_path: Path):
    run_dir = tmp_path / "runs" / "fd" / "D01" / "seed_11"
    run_dir.mkdir(parents=True)
    checkpoint = run_dir / "final.ckpt"
    checkpoint.write_bytes(b"not a real checkpoint")
    record = {
        "winner": "D01",
        "seed": 11,
        "tau": 0.25,
        "checkpoint_path": str(checkpoint),
        "winner_record": str(tmp_path / "runs" / "cv" / "D01" / "D01_512_logs" / "cv_record.json"),
        "checkpoint_sha256": "0" * 64,
    }
    (run_dir / "fd_record.json").write_text(json.dumps(record), encoding="utf-8")
    meta_dir = tmp_path / "runs" / "cv" / "D01" / "D01_512_logs"
    meta_dir.mkdir(parents=True)
    (meta_dir / "run_meta.json").write_text(
        json.dumps({"recipe": {"candidate_id": "D01", "img_size": 512}}), encoding="utf-8"
    )
    (meta_dir / "cv_record.json").write_text("{}", encoding="utf-8")
    return checkpoint, record


def test_predict_derives_recipe_record_and_tau_from_the_fd_record(tmp_path, monkeypatch):
    checkpoint, record = _fd_layout(tmp_path)
    captured = {}

    def fake_predict_cohort(checkpoint_path, cohort, run_id, tau, **kwargs):
        captured.update(
            {
                "checkpoint": checkpoint_path,
                "cohort": cohort,
                "run_id": run_id,
                "tau": tau,
            }
        )
        captured.update(kwargs)
        return tmp_path / "prediction.csv"

    monkeypatch.setattr(cli_module, "predict_cohort", fake_predict_cohort)
    result = _invoke(
        "predict",
        "--checkpoint",
        str(checkpoint),
        "--cohort",
        "holdout",
        "--run-id",
        "fd_D01_seed11",
        "--seen-by",
        "tester",
    )
    assert result.exit_code == 0, result.output
    assert captured["cohort"] == "holdout"
    assert captured["run_id"] == "fd_D01_seed11"
    assert captured["tau"] == pytest.approx(float(record["tau"]))
    assert captured["recipe"]["candidate_id"] == "D01"
    assert captured["record_path"] == record["winner_record"]
    assert captured["seen_by"] == "tester"


def test_predict_requires_the_fd_record_next_to_the_checkpoint(tmp_path):
    checkpoint = tmp_path / "final.ckpt"
    checkpoint.write_bytes(b"x")
    result = _invoke(
        "predict", "--checkpoint", str(checkpoint), "--cohort", "holdout", "--run-id", "x"
    )
    assert result.exit_code == 1
    assert "fd_record.json" in result.output
