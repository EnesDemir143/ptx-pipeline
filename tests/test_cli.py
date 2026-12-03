"""V5 (part 3): the `ptx3` CLI wiring — every subcommand, argument parsing, one call."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from sharpness_matters.ptx.corrected.frozen import sha256_file

from ptx3 import cli as cli_module
from ptx3.config import recipe_sha256
from ptx3.lock import lock_file, write_once_json
from ptx3.report.plans import h_plan_path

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
    "lock": ("common", "seeds", "candidates", "xai"),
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
    oof_help = _invoke("xai", "oof", "--help")
    assert "--geometry" in oof_help.output
    assert "full_extent" in oof_help.output
    assert "center_aligned" in oof_help.output
    assert "--analysis-plan" in _invoke("xai", "final", "--help").output
    assert "--oof-dir" in _invoke("lock", "xai", "--help").output
    assert "--oof-dir" in _invoke("xai", "lock", "--help").output
    assert "--fd-plan" in _invoke("lock", "xai", "--help").output
    assert "--fd-plan" in _invoke("xai", "lock", "--help").output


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
    oof_dir = str(tmp_path / "oof")

    result = _invoke("xai", "lock", "--path", str(path), "--oof-dir", oof_dir)
    assert result.exit_code == 1
    assert "selected.l_option" in result.output
    assert not Path(str(path) + ".sha256").exists()

    aliased = _invoke("lock", "xai", "--path", str(path), "--oof-dir", oof_dir)
    assert aliased.exit_code == 1
    assert "selected.l_option" in aliased.output

    required = _invoke("xai", "lock", "--path", str(path))
    assert required.exit_code == 2
    assert "--oof-dir" in required.output
    assert not Path(str(path) + ".sha256").exists()


def test_xai_lock_passes_the_locked_fd_plan(tmp_path, monkeypatch):
    captured = {}

    def fake_lock(xai_path, oof_dir, fd_plan_path):
        captured.update(
            {
                "xai_path": xai_path,
                "oof_dir": oof_dir,
                "fd_plan": fd_plan_path,
            }
        )
        return "locked-digest"

    monkeypatch.setattr(cli_module, "lock_xai", fake_lock)
    plan = tmp_path / "selection" / "fd_plan.json"
    common = [
        "--path",
        str(tmp_path / "xai.yaml"),
        "--oof-dir",
        str(tmp_path / "oof"),
        "--fd-plan",
        str(plan),
    ]

    result = _invoke("xai", "lock", *common)
    assert result.exit_code == 0, result.output
    assert captured["fd_plan"] == str(plan)
    assert json.loads(result.output)["locked"] == "locked-digest"

    aliased = _invoke("lock", "xai", *common)
    assert aliased.exit_code == 0, aliased.output
    assert captured["fd_plan"] == str(plan)


def test_xai_final_forwards_the_seeds_and_the_plan(tmp_path, monkeypatch):
    captured = {}

    def fake_final(fd_root, seeds, config, **kwargs):
        captured.update(
            {"fd_root": fd_root, "seeds": seeds, "config": config, **kwargs}
        )
        return {"seeds": list(seeds)}

    monkeypatch.setattr(cli_module, "run_final_xai", fake_final)
    fd_root = tmp_path / "runs" / "fd"
    config = tmp_path / "xai.yaml"
    plan = tmp_path / "selection" / "fd_plan.json"
    analysis_plan = tmp_path / "selection" / "analysis_plan.json"

    result = _invoke(
        "xai",
        "final",
        "--seeds",
        "11",
        "--fd-root",
        str(fd_root),
        "--xai-config",
        str(config),
        "--plan",
        str(plan),
        "--analysis-plan",
        str(analysis_plan),
    )
    assert result.exit_code == 0, result.output
    assert captured["fd_root"] == fd_root
    assert captured["seeds"] == [11]
    assert captured["config"] == config
    assert captured["plan_path"] == str(plan)
    assert captured["analysis_plan"] == str(analysis_plan)
    assert captured["faithfulness"] is True
    # no invented default: the runner refuses E3 without an explicit baseline root
    assert captured["baseline_cv_root"] is None

    result = _invoke(
        "xai", "final", "--seeds", "11", "--baseline-cv-root", str(tmp_path / "b"),
    )
    assert result.exit_code == 0, result.output
    assert captured["baseline_cv_root"] == str(tmp_path / "b")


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
    assert summary["seed"] == 11
    assert summary["delta_auc"] == pytest.approx(0.0)
    assert "mean_delta" not in summary

    two_seeds = _invoke(
        "report",
        "seeds",
        "--baseline",
        str(baseline),
        "--fd",
        "11={}".format(seed_csv),
        "--fd",
        "22={}".format(seed_csv),
        "--n-bootstrap",
        "50",
    )
    assert two_seeds.exit_code != 0
    assert "exactly one" in two_seeds.output


def _locked_fd_plan(tmp_path: Path) -> Path:
    path = tmp_path / "selection" / "fd_plan.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "winner": "D01",
                "seeds": [11],
                "recipe": {"backbone": "densenet121"},
            }
        ),
        encoding="utf-8",
    )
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
        "geometry": "full_extent",
    }
    payload["margins"] = {
        "delta_F": 0.01,
        "eps_F": 0.01,
        "eps_AUPRC": 0.01,
        "delta_L": 0.01,
    }
    payload["area_tertiles"] = [0.02, 0.06]
    payload["bootstrap"] = {"n": 10, "seed": 42}
    path = tmp_path / "configs" / "xai.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    lock_file(path)
    return path


def test_report_plan_pre_registers_both_plans(tmp_path):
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


def _locked_candidate(tmp_path: Path):
    """A valid D01 candidate plus the configs dir holding its write-once lock."""
    source = (
        Path(__file__).resolve().parents[1] / "configs" / "candidates" / "D01.yaml"
    )
    candidate = tmp_path / "D01.yaml"
    candidate.write_bytes(source.read_bytes())
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    write_once_json(
        configs_dir / "candidates.lock.json",
        {
            "candidates": {
                "D01": {"file": candidate.name, "sha256": sha256_file(candidate)}
            }
        },
    )
    return candidate, configs_dir


def test_cv_command_calls_one_function(tmp_path, monkeypatch):
    candidate, configs_dir = _locked_candidate(tmp_path)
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
    result = _invoke(
        "cv",
        "--candidate",
        str(candidate),
        "--common",
        str(configs_dir / "common.yaml"),
        "--accelerator",
        "cpu",
    )
    assert result.exit_code == 0, result.output
    assert captured["candidate_path"] == str(candidate)
    assert captured["accelerator"] == "cpu"
    assert "cv_record.json" in result.output


def test_cv_refuses_a_candidate_changed_after_locking(tmp_path):
    candidate, configs_dir = _locked_candidate(tmp_path)
    candidate.write_text(candidate.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")

    result = _invoke(
        "cv",
        "--candidate",
        str(candidate),
        "--common",
        str(configs_dir / "common.yaml"),
        "--accelerator",
        "cpu",
    )
    assert result.exit_code == 1
    assert "changed after it was locked" in result.output


def test_cv_requires_the_candidate_lock(tmp_path):
    source = (
        Path(__file__).resolve().parents[1] / "configs" / "candidates" / "D01.yaml"
    )
    candidate = tmp_path / "D01.yaml"
    candidate.write_bytes(source.read_bytes())

    result = _invoke(
        "cv",
        "--candidate",
        str(candidate),
        "--common",
        str(tmp_path / "configs" / "common.yaml"),
        "--accelerator",
        "cpu",
    )
    assert result.exit_code == 1
    assert "not locked" in result.output


def _conditional_candidate(tmp_path: Path, candidate_id: str = "D12"):
    """A conditional candidate plus the locked round-1 record that opened it."""
    source = (
        Path(__file__).resolve().parents[1] / "configs" / "candidates" / "D01.yaml"
    )
    configs_dir = tmp_path / "configs"
    generated = configs_dir / "candidates" / "generated"
    generated.mkdir(parents=True)
    candidate = generated / f"{candidate_id}.yaml"
    candidate.write_text(
        source.read_text(encoding="utf-8")
        .replace("id: D01", f"id: {candidate_id}")
        .replace("order_rank: 1", f"order_rank: {int(candidate_id[1:])}"),
        encoding="utf-8",
    )
    write_once_json(configs_dir / "candidates.lock.json", {"candidates": {}})
    round1 = tmp_path / "selection" / "round1.json"
    write_once_json(
        round1,
        {
            "opened": [candidate_id],
            "generated_configs": {candidate_id: str(candidate)},
        },
    )
    return candidate, configs_dir, round1


def _forbidden_runner(*args, **kwargs):
    raise AssertionError("run_candidate_cv must not be called before authorisation")


def _invoke_conditional_cv(candidate, configs_dir, out_root, round1):
    return _invoke(
        "cv",
        "--candidate",
        str(candidate),
        "--common",
        str(configs_dir / "common.yaml"),
        "--round1",
        str(round1),
        "--out-root",
        str(out_root),
        "--accelerator",
        "cpu",
    )


def test_cv_accepts_the_round1_generated_candidate(tmp_path, monkeypatch):
    candidate, configs_dir, round1 = _conditional_candidate(tmp_path)
    out_root = tmp_path / "runs" / "cv"
    captured = {}

    def fake_run_candidate_cv(candidate_path, **kwargs):
        captured["candidate_path"] = candidate_path
        return {
            "record": {"model_name": "D12"},
            "run_dir": out_root / "D12",
            "record_path": out_root / "D12" / "cv_record.json",
            "meta_path": out_root / "D12" / "run_meta.json",
        }

    monkeypatch.setattr(cli_module, "run_candidate_cv", fake_run_candidate_cv)
    result = _invoke_conditional_cv(candidate, configs_dir, out_root, round1)
    assert result.exit_code == 0, result.output
    assert captured["candidate_path"] == str(candidate)
    assert "cv_record.json" in result.output


def test_cv_refuses_a_conditional_without_a_round1_record(tmp_path, monkeypatch):
    candidate, configs_dir, round1 = _conditional_candidate(tmp_path)
    round1.unlink()
    Path(str(round1) + ".sha256").unlink()
    out_root = tmp_path / "runs" / "cv"
    monkeypatch.setattr(cli_module, "run_candidate_cv", _forbidden_runner)

    result = _invoke_conditional_cv(candidate, configs_dir, out_root, round1)
    assert result.exit_code == 1
    assert "select round1" in result.output
    assert not out_root.exists()


def test_cv_refuses_an_unlocked_round1_record(tmp_path, monkeypatch):
    candidate, configs_dir, round1 = _conditional_candidate(tmp_path)
    round1.unlink()
    Path(str(round1) + ".sha256").unlink()
    round1.write_text(
        json.dumps({"opened": ["D12"], "generated_configs": {"D12": str(candidate)}}),
        encoding="utf-8",
    )
    out_root = tmp_path / "runs" / "cv"
    monkeypatch.setattr(cli_module, "run_candidate_cv", _forbidden_runner)

    result = _invoke_conditional_cv(candidate, configs_dir, out_root, round1)
    assert result.exit_code == 1
    assert "not locked" in result.output
    assert not out_root.exists()


def test_cv_refuses_a_conditional_round1_did_not_open(tmp_path, monkeypatch):
    candidate, configs_dir, round1 = _conditional_candidate(tmp_path)
    round1.unlink()
    Path(str(round1) + ".sha256").unlink()
    write_once_json(round1, {"opened": [], "generated_configs": {}})
    out_root = tmp_path / "runs" / "cv"
    monkeypatch.setattr(cli_module, "run_candidate_cv", _forbidden_runner)

    result = _invoke_conditional_cv(candidate, configs_dir, out_root, round1)
    assert result.exit_code == 1
    assert "does not open this candidate" in result.output
    assert not out_root.exists()


def test_cv_refuses_a_conditional_whose_hash_differs_from_round1(tmp_path, monkeypatch):
    candidate, configs_dir, round1 = _conditional_candidate(tmp_path)
    recorded = tmp_path / "round1" / "D12.yaml"
    recorded.parent.mkdir()
    recorded.write_text(
        candidate.read_text(encoding="utf-8") + "# hand-written\n", encoding="utf-8"
    )
    round1.unlink()
    Path(str(round1) + ".sha256").unlink()
    write_once_json(
        round1, {"opened": ["D12"], "generated_configs": {"D12": str(recorded)}}
    )
    out_root = tmp_path / "runs" / "cv"
    monkeypatch.setattr(cli_module, "run_candidate_cv", _forbidden_runner)

    result = _invoke_conditional_cv(candidate, configs_dir, out_root, round1)
    assert result.exit_code == 1
    assert "differs from the D12 config round 1 wrote" in result.output
    assert not out_root.exists()


def test_cv_base_row_does_not_read_the_round1_record(tmp_path, monkeypatch):
    candidate, configs_dir = _locked_candidate(tmp_path)

    def fake_run_candidate_cv(candidate_path, **kwargs):
        return {
            "record": {"model_name": "D01"},
            "run_dir": tmp_path / "run",
            "record_path": tmp_path / "run" / "cv_record.json",
            "meta_path": tmp_path / "run" / "run_meta.json",
        }

    monkeypatch.setattr(cli_module, "run_candidate_cv", fake_run_candidate_cv)
    result = _invoke(
        "cv",
        "--candidate",
        str(candidate),
        "--common",
        str(configs_dir / "common.yaml"),
        "--round1",
        str(tmp_path / "missing" / "round1.json"),
        "--accelerator",
        "cpu",
    )
    assert result.exit_code == 0, result.output


def test_lock_candidates_writes_the_write_once_hash_list(tmp_path):
    source = Path(__file__).resolve().parents[1] / "configs" / "candidates"
    directory = tmp_path / "configs" / "candidates"
    directory.mkdir(parents=True)
    for path in sorted(source.glob("*.yaml")):
        (directory / path.name).write_bytes(path.read_bytes())

    result = _invoke("lock", "candidates", "--path", str(directory))
    assert result.exit_code == 0, result.output
    lock_path = tmp_path / "configs" / "candidates.lock.json"
    assert lock_path.is_file()
    assert Path(str(lock_path) + ".sha256").is_file()
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    assert set(payload["candidates"]) == {"D{:02d}".format(i) for i in range(1, 11)}
    assert payload["candidates"]["D01"]["sha256"] == sha256_file(directory / "D01.yaml")

    # Same table: idempotent. A changed candidate file: the lock refuses to rewrite.
    assert _invoke("lock", "candidates", "--path", str(directory)).exit_code == 0
    d01 = directory / "D01.yaml"
    d01.write_text(d01.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    changed = _invoke("lock", "candidates", "--path", str(directory))
    assert changed.exit_code == 1
    assert "different content" in changed.output


def _lock_settings(tmp_path: Path):
    """A locked main plan, its `_h` sibling and `xai.yaml` for the CLI tests."""
    settings = tmp_path / "settings"
    settings.mkdir(parents=True, exist_ok=True)
    run_id = "fd_D01_seed11"
    target = (
        tmp_path / "predictions" / run_id / "holdoutpred_{}_512_ids.csv".format(run_id)
    )
    plan = settings / "analysis_plan.json"
    plan.write_text(
        json.dumps(
            {
                "plan_version": 1,
                "families": [
                    {
                        "name": "e1_classification",
                        "endpoint_class": "classification",
                        "comparisons": [
                            {
                                "inputs": {
                                    "a": str(tmp_path / "baseline.csv"),
                                    "b": str(target),
                                }
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    lock_file(plan)
    plan_h = h_plan_path(plan)
    plan_h.write_text(json.dumps({"plan_version": 1, "families": []}), encoding="utf-8")
    lock_file(plan_h)
    xai = settings / "xai.yaml"
    xai.write_text("status: approved\n", encoding="utf-8")
    lock_file(xai)
    return plan, xai


def _fd_layout(tmp_path: Path):
    run_dir = tmp_path / "runs" / "fd" / "D01" / "seed_11"
    run_dir.mkdir(parents=True)
    checkpoint = run_dir / "final.ckpt"
    checkpoint.write_bytes(b"not a real checkpoint")
    meta_dir = tmp_path / "runs" / "cv" / "D01" / "D01_512_logs"
    meta_dir.mkdir(parents=True)
    cv_record = meta_dir / "cv_record.json"
    cv_record.write_text("{}", encoding="utf-8")
    recipe = {"candidate_id": "D01", "img_size": 512}
    record = {
        "winner": "D01",
        "seed": 11,
        "tau": 0.25,
        "checkpoint_path": str(checkpoint),
        "winner_record": str(cv_record),
        "winner_record_sha256": sha256_file(cv_record),
        "checkpoint_sha256": sha256_file(checkpoint),
        "recipe_sha256": recipe_sha256(recipe),
    }
    (run_dir / "fd_record.json").write_text(json.dumps(record), encoding="utf-8")
    lock_file(run_dir / "fd_record.json")
    (meta_dir / "run_meta.json").write_text(
        json.dumps({"recipe": recipe}), encoding="utf-8"
    )
    lock_file(meta_dir / "run_meta.json")
    plan, xai = _lock_settings(tmp_path)
    return checkpoint, record, plan, xai


def test_predict_derives_recipe_record_and_tau_from_the_fd_record(tmp_path, monkeypatch):
    checkpoint, record, plan, xai = _fd_layout(tmp_path)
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
        "--analysis-plan",
        str(plan),
        "--xai-config",
        str(xai),
    )
    assert result.exit_code == 0, result.output
    assert captured["cohort"] == "holdout"
    assert captured["run_id"] == "fd_D01_seed11"
    assert captured["tau"] == pytest.approx(float(record["tau"]))
    assert captured["recipe"]["candidate_id"] == "D01"
    assert captured["record_path"] == record["winner_record"]
    assert "fd_record" not in captured
    assert captured["seen_by"] == "tester"
    assert captured["plan_path"] == str(plan)
    assert captured["xai_config"] == str(xai)
    assert captured["run_id_template"] == "fd_{winner}_seed{seed}"


def test_predict_forwards_the_bootstrap_settings(tmp_path, monkeypatch):
    checkpoint, _, plan, xai = _fd_layout(tmp_path)
    captured = {}

    def fake_predict_cohort(checkpoint_path, cohort, run_id, tau, **kwargs):
        captured.update(kwargs)
        return tmp_path / "prediction.csv"

    monkeypatch.setattr(cli_module, "predict_cohort", fake_predict_cohort)
    base = (
        "predict",
        "--checkpoint",
        str(checkpoint),
        "--cohort",
        "holdout",
        "--run-id",
        "fd_D01_seed11",
        "--seen-by",
        "tester",
        "--analysis-plan",
        str(plan),
        "--xai-config",
        str(xai),
    )
    result = _invoke(*base)
    assert result.exit_code == 0, result.output
    assert captured["boot_n"] == 2000
    assert captured["boot_seed"] == 42

    result = _invoke(*base, "--boot-n", "10000", "--boot-seed", "3")
    assert result.exit_code == 0, result.output
    assert captured["boot_n"] == 10000
    assert captured["boot_seed"] == 3


def test_predict_no_longer_accepts_an_e5_manifest_option():
    result = _invoke("predict", "--help")
    assert result.exit_code == 0, result.output
    assert "--checkpoint" in result.output
    assert "--e5-manifest" not in result.output
    assert "--analysis-plan" in result.output
    assert "--xai-config" in result.output


def test_predict_requires_the_fd_record_next_to_the_checkpoint(tmp_path):
    checkpoint = tmp_path / "final.ckpt"
    checkpoint.write_bytes(b"x")
    result = _invoke(
        "predict", "--checkpoint", str(checkpoint), "--cohort", "holdout", "--run-id", "x"
    )
    assert result.exit_code == 1
    assert "fd_record.json" in result.output


def test_predict_refuses_an_unlocked_fd_record(tmp_path):
    checkpoint, _, plan, xai = _fd_layout(tmp_path)
    hash_file = Path(str(checkpoint.parent / "fd_record.json") + ".sha256")
    hash_file.unlink()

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
        "--analysis-plan",
        str(plan),
        "--xai-config",
        str(xai),
    )
    assert result.exit_code == 1
    assert "not locked" in result.output


def test_predict_refuses_a_run_meta_changed_after_locking(tmp_path):
    checkpoint, _, plan, xai = _fd_layout(tmp_path)
    meta_path = (
        tmp_path / "runs" / "cv" / "D01" / "D01_512_logs" / "run_meta.json"
    )
    meta_path.write_text(
        json.dumps({"recipe": {"candidate_id": "D01", "img_size": 256}}),
        encoding="utf-8",
    )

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
        "--analysis-plan",
        str(plan),
        "--xai-config",
        str(xai),
    )
    assert result.exit_code == 1
    assert "hash mismatch" in result.output


def test_predict_refuses_an_unlocked_analysis_plan_before_writing(tmp_path):
    checkpoint, _, plan, xai = _fd_layout(tmp_path)
    Path(str(plan) + ".sha256").unlink()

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
        "--out-dir",
        str(tmp_path / "predictions"),
        "--analysis-plan",
        str(plan),
        "--xai-config",
        str(xai),
    )
    assert result.exit_code == 1
    assert "not locked" in result.output
    assert "analysis_plan.json" in result.output
    assert not (tmp_path / "predictions").exists()


def test_predict_refuses_an_unlocked_xai_config_before_writing(tmp_path):
    checkpoint, _, plan, xai = _fd_layout(tmp_path)
    Path(str(xai) + ".sha256").unlink()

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
        "--out-dir",
        str(tmp_path / "predictions"),
        "--analysis-plan",
        str(plan),
        "--xai-config",
        str(xai),
    )
    assert result.exit_code == 1
    assert "not locked" in result.output
    assert "xai.yaml" in result.output
    assert not (tmp_path / "predictions").exists()


def test_fd_command_forwards_the_recovery_flag(tmp_path, monkeypatch):
    captured = {}

    def fake_train(plan_path, seed, **kwargs):
        captured.update({"plan_path": plan_path, "seed": seed, **kwargs})
        return {"seed": seed, "recovered_attempts": []}

    monkeypatch.setattr(cli_module, "train_fd", fake_train)
    plan = tmp_path / "selection" / "fd_plan.json"
    out_root = tmp_path / "fd"

    result = _invoke(
        "fd",
        "--seed",
        "11",
        "--plan",
        str(plan),
        "--out-root",
        str(out_root),
        "--recover-crashed",
    )
    assert result.exit_code == 0, result.output
    assert captured["plan_path"] == plan
    assert captured["seed"] == 11
    assert captured["out_root"] == str(out_root)
    assert captured["recover_crashed"] is True
    assert json.loads(result.output)["seed"] == 11

    # The flag is opt-in: a plain start never recovers a crashed run.
    result = _invoke(
        "fd",
        "--seed",
        "11",
        "--plan",
        str(plan),
        "--out-root",
        str(out_root),
    )
    assert result.exit_code == 0, result.output
    assert captured["recover_crashed"] is False
