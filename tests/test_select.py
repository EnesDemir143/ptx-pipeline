"""V3 (part 3): candidate selection -- ranking key, opening rules, FD plan."""

import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from sharpness_matters.ptx.corrected.frozen import sha256_file

from ptx3.config import (
    ConfigError,
    Recipe,
    candidate_lock_path,
    candidates_lock_payload,
    compose_recipe,
    load_candidate,
    load_common,
    recipe_sha256,
)
from ptx3.cost import forward_flops, training_cost_total
from ptx3.lock import LockError, lock_file, write_once_json
from ptx3.select import BASE_CANDIDATES, final, load_run, round1

REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs"

# protokol §8.4.2: (backbone, P, A, M, loss, order_rank)
ROWS = {
    "D01": ("densenet121", False, False, False, "weighted_bce", 1),
    "D02": ("densenet121", True, False, False, "weighted_bce", 2),
    "D03": ("densenet121", False, True, False, "weighted_bce", 3),
    "D04": ("densenet121", False, False, True, "weighted_bce", 4),
    "D05": ("densenet121", True, True, False, "weighted_bce", 5),
    "D06": ("densenet121", True, False, True, "weighted_bce", 6),
    "D07": ("densenet121", True, True, True, "weighted_bce", 7),
    "D08": ("densenet121", False, False, False, "unweighted_bce", 8),
    "D09": ("densenet121", False, False, False, "weighted_focal", 9),
    "D10": ("efficientnet_b3", False, False, False, "weighted_bce", 10),
}


def _recipes() -> dict:
    common = load_common(REPO_CONFIGS / "common.yaml")
    base = compose_recipe(
        common, load_candidate(REPO_CONFIGS / "candidates" / "D01.yaml")
    ).to_dict()
    recipes = {}
    for candidate_id, (backbone, photo, ema, mix, loss, rank) in ROWS.items():
        recipe = copy.deepcopy(base)
        recipe.update(
            {
                "candidate_id": candidate_id,
                "order_rank": rank,
                "backbone": backbone,
                "photometric_enabled": photo,
                "ema_enabled": ema,
                "mixstyle_enabled": mix,
                "loss": loss,
                "deviations": [],
            }
        )
        recipes[candidate_id] = recipe
    return recipes


def _write_manifest(tmp_path: Path) -> Path:
    path = tmp_path / "fold_manifest.csv"
    path.write_text(
        "image_id,label,fold\nimg-01,1,0\nimg-02,0,1\n", encoding="utf-8"
    )
    return path


def _write_locked_bytes(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    Path(str(path) + ".sha256").write_text(
        hashlib.sha256(data).hexdigest() + "\n", encoding="utf-8"
    )


def _write_oof_artifacts(
    run_path: Path,
    candidate_id: str,
    img_size: int,
    k_folds: int,
    tau: float = 0.3,
) -> None:
    """Create the OOF csv/grid/summary and the write-once completion record.

    Kept hand-built (no 2000-draw bootstrap per candidate) but with the exact file
    names, hash bindings and locked sidecars that `load_run` verifies.
    """
    rows = ["image_id,label,fold,prob"]
    for fold in range(k_folds):
        rows.append(f"{candidate_id}-f{fold}-pos,1,{fold},{tau}")
        rows.append(f"{candidate_id}-f{fold}-neg,0,{fold},{tau - 0.1}")
    oof_bytes = ("\n".join(rows) + "\n").encode("utf-8")
    oof_path = run_path / "oof_predictions.csv"
    oof_path.write_bytes(oof_bytes)
    oof_digest = hashlib.sha256(oof_bytes).hexdigest()

    grid_bytes = (
        "threshold,tp,fp,fn,tn,sensitivity,specificity\n"
        f"{tau - 0.1},{k_folds},{k_folds},0,0,1.0,1.0\n"
        f"{tau},{k_folds},{k_folds},0,0,1.0,1.0\n"
    ).encode("utf-8")
    grid_path = run_path / "tau_threshold_grid.csv"
    _write_locked_bytes(grid_path, grid_bytes)

    summary = {
        "stage": "oof",
        "model_name": candidate_id,
        "img_size": img_size,
        "k_folds": k_folds,
        "tau": tau,
        "target_sensitivity": 0.95,
        "tau_selection": {
            "tau": tau,
            "oof_csv": "oof_predictions.csv",
            "oof_sha256": oof_digest,
        },
        "tau_grid": {
            "file": "tau_threshold_grid.csv",
            "sha256": hashlib.sha256(grid_bytes).hexdigest(),
        },
        "tau_trace": {"threshold": tau},
    }
    summary_bytes = (
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    summary_path = run_path / "oof_metrics.json"
    _write_locked_bytes(summary_path, summary_bytes)

    completion = {
        "version": 1,
        "stage": "oof",
        "model_name": candidate_id,
        "img_size": img_size,
        "k_folds": k_folds,
        "tau": tau,
        "target_sensitivity": 0.95,
        "artifacts": {
            "oof_csv": {
                "file": "oof_predictions.csv",
                "sha256": oof_digest,
            },
            "tau_grid": {
                "file": "tau_threshold_grid.csv",
                "sha256": hashlib.sha256(grid_bytes).hexdigest(),
            },
            "oof_metrics": {
                "file": "oof_metrics.json",
                "sha256": hashlib.sha256(summary_bytes).hexdigest(),
            },
        },
    }
    _write_locked_bytes(
        run_path / "oof_completion.json",
        (json.dumps(completion, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )


def _write_fake_run(
    cv_root: Path,
    candidate_id: str,
    s_h: float,
    cost_total: float,
    recipe: dict,
    manifest_path: Path,
    best_epochs=(1, 1),
    tau: float = 0.3,
    img_size: int = 64,
    common_sha256: str = None,
    init_sha256: str = None,
    pretrained_tag: str = None,
):
    run_path = cv_root / candidate_id / "{}_{}_logs".format(candidate_id, img_size)
    run_path.mkdir(parents=True, exist_ok=True)
    # The metadata recipe must name the same identity and split as the record.
    recipe["img_size"] = int(img_size)
    recipe["cv"]["k_folds"] = len(best_epochs)
    manifest_sha256 = sha256_file(manifest_path)
    folds = []
    cost_folds = []
    for index, epoch in enumerate(best_epochs):
        checkpoint = run_path / "fold_{}.ckpt".format(index)
        checkpoint.write_bytes("fold-{}".format(index).encode("utf-8"))
        folds.append(
            {
                "fold": index,
                "best_epoch": int(epoch),
                "stopped_epoch": int(epoch) + 1,
                "checkpoint_path": str(checkpoint),
                "sha256": sha256_file(checkpoint),
                "val_auroc": float(s_h),
                "n_train": 6,
                "n_val": 2,
                "pos_weight": 1.0,
            }
        )
        cost_folds.append(
            {
                "fold": index,
                "best_epoch": int(epoch),
                "optimizer_steps": 6,
                "n_trainable_params": 1000,
                "train_seconds": 1.0,
                "ema_updates": 0,
                "stopped_epoch": int(epoch) + 1,
            }
        )
    record = {
        "model_name": candidate_id,
        "img_size": img_size,
        "k_folds": len(best_epochs),
        "fold_manifest_sha256": manifest_sha256,
        "fold_manifest_provenance_version": 1,
        "folds": folds,
        "S_h": float(s_h),
        "pooled_oof_auroc": float(s_h),
        "tau": float(tau),
        "target_sensitivity": 0.95,
        "oof_csv": "oof_predictions.csv",
    }
    record_path = run_path / "cv_record.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    _write_oof_artifacts(run_path, candidate_id, img_size, len(best_epochs), tau)
    meta = {
        "candidate_id": candidate_id,
        "recipe": recipe,
        "recipe_sha256": recipe_sha256(recipe),
        "common_sha256": common_sha256 or sha256_file(REPO_CONFIGS / "common.yaml"),
        "candidate_sha256": (
            sha256_file(REPO_CONFIGS / "candidates" / f"{candidate_id}.yaml")
            if candidate_id in BASE_CANDIDATES
            else "2" * 64
        ),
        "pretrained_tag": (
            pretrained_tag
            if pretrained_tag is not None
            else "imagenet-{}".format(recipe["backbone"])
        ),
        "init_weights_sha256": (
            init_sha256
            if init_sha256 is not None
            else hashlib.sha256(
                "init:{}".format(candidate_id).encode("utf-8")
            ).hexdigest()
        ),
        "effective_pos_weight": [1.0] * len(best_epochs),
        "fold_manifest_sha256": manifest_sha256,
        "fold_manifest_path": str(manifest_path.resolve()),
        "cv_record_sha256": sha256_file(record_path),
        "cost": {
            "rule": "train_flops",
            "folds": cost_folds,
            "cost_total": int(cost_total),
        },
        "env": {},
    }
    write_once_json(run_path / "run_meta.json", meta)


def _configs(tmp_path: Path) -> Path:
    configs_dir = tmp_path / "configs"
    candidates = configs_dir / "candidates"
    candidates.mkdir(parents=True, exist_ok=True)
    common = (REPO_CONFIGS / "common.yaml").read_text(encoding="utf-8")
    (configs_dir / "common.yaml").write_text(common, encoding="utf-8")
    lock_file(configs_dir / "common.yaml")
    for source in sorted((REPO_CONFIGS / "candidates").glob("*.yaml")):
        (candidates / source.name).write_bytes(source.read_bytes())
    write_once_json(
        candidate_lock_path(configs_dir), candidates_lock_payload(candidates)
    )
    return configs_dir


def _tree(tmp_path: Path, scores: dict, costs: dict = None, folds: dict = None):
    recipes = _recipes()
    costs = costs or {}
    folds = folds or {}
    cv_root = tmp_path / "cv"
    manifest_path = _write_manifest(tmp_path)
    for candidate_id in BASE_CANDIDATES:
        _write_fake_run(
            cv_root,
            candidate_id,
            scores[candidate_id],
            costs.get(candidate_id, 5000),
            recipes[candidate_id],
            manifest_path,
            best_epochs=folds.get(candidate_id, (1, 1)),
        )
    return cv_root, recipes


def test_round1_opens_d11_when_d07_wins(tmp_path):
    scores = {candidate: 0.5 for candidate in BASE_CANDIDATES}
    scores.update({"D07": 0.9, "D01": 0.7, "D08": 0.5, "D09": 0.4})
    cv_root, _ = _tree(tmp_path, scores)
    configs_dir = _configs(tmp_path)

    payload = round1(cv_root, configs_dir, tmp_path / "selection")

    assert payload["h1"] == "D07"
    assert payload["g_star"] == "D07"
    assert payload["l_star"] == "D01"
    assert payload["opened"] == ["D11"]

    generated = configs_dir / "candidates" / "generated" / "D11.yaml"
    assert generated.is_file()
    candidate = load_candidate(generated)
    assert candidate.id == "D11"
    assert candidate.order_rank == 11
    assert candidate.to_dict()["backbone"] == "densenet121"
    assert candidate.to_dict()["photometric"] is False
    assert candidate.to_dict()["ema"] is True
    assert candidate.to_dict()["mixstyle"] is True
    assert candidate.to_dict()["loss"] == "weighted_bce"

    on_disk = json.loads((tmp_path / "selection" / "round1.json").read_text())
    assert on_disk["opened"] == ["D11"]
    assert on_disk["ranking"][0] == "D07"
    for candidate, digest in on_disk["cv_record_sha256"].items():
        record_path = on_disk["candidates"][candidate]["record_path"]
        assert digest == sha256_file(Path(record_path))

    # Same records -> same payload, same generated config, no write-once conflict.
    assert round1(cv_root, configs_dir, tmp_path / "selection") == payload


def test_round1_opens_d13_for_efficientnet_with_g_star_flags(tmp_path):
    scores = {candidate: 0.5 for candidate in BASE_CANDIDATES}
    scores.update({"D10": 0.9, "D03": 0.85, "D01": 0.7, "D08": 0.5, "D09": 0.4})
    cv_root, _ = _tree(tmp_path, scores)
    configs_dir = _configs(tmp_path)

    payload = round1(cv_root, configs_dir, tmp_path / "selection")

    assert payload["h1"] == "D10"
    assert payload["g_star"] == "D03"
    assert payload["l_star"] == "D01"
    assert payload["opened"] == ["D13"]

    candidate = load_candidate(configs_dir / "candidates" / "generated" / "D13.yaml")
    values = candidate.to_dict()
    assert values["backbone"] == "efficientnet_b3"
    assert values["photometric"] is False
    assert values["ema"] is True
    assert values["mixstyle"] is False
    assert values["loss"] == "weighted_bce"
    assert values["order_rank"] == 13


def test_round1_opens_nothing_when_g_star_is_d01(tmp_path):
    scores = {candidate: 0.5 for candidate in BASE_CANDIDATES}
    scores.update({"D09": 0.95, "D07": 0.6, "D01": 0.7, "D08": 0.5})
    cv_root, _ = _tree(tmp_path, scores)
    configs_dir = _configs(tmp_path)

    payload = round1(cv_root, configs_dir, tmp_path / "selection")

    assert payload["h1"] == "D09"
    assert payload["g_star"] == "D01"
    assert payload["l_star"] == "D09"
    assert payload["opened"] == []
    assert payload["generated_configs"] == {}
    assert not (configs_dir / "candidates" / "generated").exists()


def test_round1_ranking_ties_fall_to_cost_then_order_rank(tmp_path):
    scores = {candidate: 0.2 for candidate in BASE_CANDIDATES}
    scores.update({"D01": 0.9, "D02": 0.75, "D03": 0.75, "D04": 0.8, "D05": 0.8})
    costs = {"D02": 9000, "D03": 1000}
    cv_root, _ = _tree(tmp_path, scores, costs=costs)
    configs_dir = _configs(tmp_path)

    payload = round1(cv_root, configs_dir, tmp_path / "selection")
    ranking = payload["ranking"]

    assert ranking[0] == "D01"
    # equal S(h): the cheaper run wins
    assert ranking.index("D03") < ranking.index("D02")
    # equal S(h) and equal cost: the pre-registered order decides
    assert ranking.index("D04") < ranking.index("D05")
    assert payload["candidates"]["D03"]["cost_total"] == 1000


def test_ranking_uses_training_flops_when_parameter_count_ties(tmp_path):
    # Same 144 parameters, different spatial work: stride 2 halves the MACs.
    wider = nn.Conv2d(4, 4, 3, stride=1, bias=False)
    cheaper = nn.Conv2d(4, 4, 3, stride=2, bias=False)
    wider_params = sum(parameter.numel() for parameter in wider.parameters())
    cheaper_params = sum(parameter.numel() for parameter in cheaper.parameters())
    assert wider_params == cheaper_params == 4 * 4 * 3 * 3

    wider_flops = forward_flops(wider, (4, 16, 16))
    cheaper_flops = forward_flops(cheaper, (4, 16, 16))
    assert wider_flops == 2 * (14 * 14 * 4 * 4 * 3 * 3)
    assert cheaper_flops == 2 * (7 * 7 * 4 * 4 * 3 * 3)
    assert cheaper_flops < wider_flops

    images = [{"train_images": 6}]
    wider_cost = training_cost_total(images, wider_flops)
    cheaper_cost = training_cost_total(images, cheaper_flops)
    # The old proxy (steps x parameters) cannot separate the two architectures.
    assert 6 * wider_params == 6 * cheaper_params

    scores = {candidate: 0.5 for candidate in BASE_CANDIDATES}
    recipes = _recipes()
    cv_root = tmp_path / "cv"
    manifest_path = _write_manifest(tmp_path)
    for candidate_id in BASE_CANDIDATES:
        cost_total = 5000
        if candidate_id == "D04":
            cost_total = wider_cost
        elif candidate_id == "D05":
            cost_total = cheaper_cost
        _write_fake_run(
            cv_root,
            candidate_id,
            scores[candidate_id],
            cost_total,
            recipes[candidate_id],
            manifest_path,
        )
    configs_dir = _configs(tmp_path)

    payload = round1(cv_root, configs_dir, tmp_path / "selection")
    ranking = payload["ranking"]

    # D04 has the lower order_rank; only the FLOP rule can put D05 first.
    assert ranking.index("D05") < ranking.index("D04")
    assert payload["candidates"]["D05"]["cost_total"] == float(cheaper_cost)


def test_round1_does_not_open_a_duplicate_recipe(tmp_path, monkeypatch):
    scores = {candidate: 0.5 for candidate in BASE_CANDIDATES}
    scores.update({"D10": 0.9, "D03": 0.85, "D01": 0.7, "D08": 0.5, "D09": 0.4})
    cv_root, recipes = _tree(tmp_path, scores)
    configs_dir = _configs(tmp_path)

    import ptx3.select as select_module

    monkeypatch.setattr(
        select_module,
        "compose_recipe",
        lambda common, payload: Recipe(values=copy.deepcopy(recipes["D03"])),
    )
    payload = round1(cv_root, configs_dir, tmp_path / "selection")

    assert payload["opened"] == []
    assert "D13" in payload["skipped_duplicate_recipe"]
    assert payload["skipped_duplicate_recipe"]["D13"] == select_module._content_sha256(
        recipes["D03"]
    )


def test_round1_d13_keeps_d10_deviations(tmp_path):
    scores = {candidate: 0.5 for candidate in BASE_CANDIDATES}
    scores.update({"D10": 0.9, "D03": 0.85, "D01": 0.7, "D08": 0.5, "D09": 0.4})
    recipes = _recipes()
    deviation = {"field": "train.batch_size", "value": 4, "reason": "B3 memory"}
    recipes["D10"]["deviations"] = [deviation]
    recipes["D10"]["train"]["batch_size"] = 4
    cv_root = tmp_path / "cv"
    manifest_path = _write_manifest(tmp_path)
    for candidate_id in BASE_CANDIDATES:
        _write_fake_run(
            cv_root,
            candidate_id,
            scores[candidate_id],
            5000,
            recipes[candidate_id],
            manifest_path,
        )
    configs_dir = _configs(tmp_path)

    payload = round1(cv_root, configs_dir, tmp_path / "selection")

    assert payload["opened"] == ["D13"]
    candidate = load_candidate(configs_dir / "candidates" / "generated" / "D13.yaml")
    assert candidate.to_dict()["deviations"] == [deviation]
    common = load_common(configs_dir / "common.yaml")
    assert compose_recipe(common, candidate).to_dict()["train"]["batch_size"] == 4


def test_round1_refuses_runs_trained_under_another_common_config(tmp_path):
    scores = {candidate: 0.5 for candidate in BASE_CANDIDATES}
    cv_root, recipes = _tree(tmp_path, scores)
    other = cv_root / "D04" / "D04_64_logs"
    for name in ("run_meta.json", "run_meta.json.sha256", "cv_record.json"):
        (other / name).unlink()
    _write_fake_run(
        cv_root,
        "D04",
        0.5,
        5000,
        recipes["D04"],
        _write_manifest(tmp_path),
        common_sha256="f" * 64,
    )
    configs_dir = _configs(tmp_path)

    with pytest.raises(RuntimeError, match="D04"):
        round1(cv_root, configs_dir, tmp_path / "selection")


def test_final_computes_e_fd_and_locks_the_plan(tmp_path):
    scores = {candidate: 0.3 for candidate in BASE_CANDIDATES}
    scores["D01"] = 0.91
    scores["D02"] = 0.9
    cv_root, _ = _tree(
        tmp_path, scores, folds={"D01": (12, 15, 14, 13, 17)}
    )
    configs_dir = _configs(tmp_path)
    seeds_path = configs_dir / "fd_seeds.yaml"
    seeds_path.write_text(
        yaml.safe_dump({"status": "approved", "seeds": [11]}), encoding="utf-8"
    )
    lock_file(seeds_path)
    round1(cv_root, configs_dir, tmp_path / "selection")

    plan = final(cv_root, configs_dir, seeds_path, tmp_path / "selection")

    assert plan["winner"] == "D01"
    assert plan["best_epochs"] == [12, 15, 14, 13, 17]
    assert plan["e_fd"] == 15  # ceil(71 / 5) with 1-based best epochs
    assert plan["tau"] == pytest.approx(0.3)
    assert plan["seeds"] == [11]
    assert plan["opened"] == []
    # 6 optimizer steps per fold over `stopped_epoch = best_epoch + 1` epochs, averaged
    assert plan["steps_per_epoch_cv"] == pytest.approx(
        sum(6.0 / (epoch + 1) for epoch in (12, 15, 14, 13, 17)) / 5.0
    )

    plan_path = tmp_path / "selection" / "fd_plan.json"
    assert plan_path.is_file()
    assert (Path(str(plan_path) + ".sha256")).is_file()
    assert plan["winner_record_sha256"] == sha256_file(Path(plan["winner_record"]))
    assert plan["winner_record_sha256"] == plan["cv_runs_sha256"]["D01"]
    # The plan carries the winner's locked pretrained start, straight from run_meta.
    winner_meta = json.loads(
        (Path(plan["winner_record"]).parent / "run_meta.json").read_text(
            encoding="utf-8"
        )
    )
    assert plan["init_weights_sha256"] == winner_meta["init_weights_sha256"]
    assert plan["pretrained_tag"] == winner_meta["pretrained_tag"]
    assert len(plan["init_weights_sha256"]) == 64
    int(plan["init_weights_sha256"], 16)
    assert isinstance(plan["pretrained_tag"], str) and plan["pretrained_tag"]
    assert set(plan["cv_runs_sha256"]) == set(plan["cv_runs"])
    for candidate, record_path in plan["cv_runs"].items():
        assert plan["cv_runs_sha256"][candidate] == sha256_file(Path(record_path))
    assert load_run(cv_root, "D01")["record"]["S_h"] == pytest.approx(0.91)


def _edit_winner_meta(run_path: Path, edit) -> None:
    """Rewrite the winner's locked run_meta (edit the dict) and refit its lock."""
    meta_path = run_path / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    edit(meta)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    Path(str(meta_path) + ".sha256").unlink()
    lock_file(meta_path)


def test_final_refuses_a_winner_without_an_init_weights_hash(tmp_path):
    scores = {candidate: 0.3 for candidate in BASE_CANDIDATES}
    scores["D01"] = 0.91
    cv_root, _ = _tree(tmp_path, scores)
    configs_dir = _configs(tmp_path)
    seeds_path = configs_dir / "fd_seeds.yaml"
    seeds_path.write_text(
        yaml.safe_dump({"status": "approved", "seeds": [11]}), encoding="utf-8"
    )
    lock_file(seeds_path)
    round1(cv_root, configs_dir, tmp_path / "selection")
    _edit_winner_meta(
        cv_root / "D01" / "D01_64_logs", lambda meta: meta.pop("init_weights_sha256")
    )

    with pytest.raises(RuntimeError, match="init_weights_sha256"):
        final(cv_root, configs_dir, seeds_path, tmp_path / "selection")
    assert not (tmp_path / "selection" / "fd_plan.json").exists()


def test_final_refuses_a_winner_without_a_pretrained_tag(tmp_path):
    scores = {candidate: 0.3 for candidate in BASE_CANDIDATES}
    scores["D01"] = 0.91
    cv_root, _ = _tree(tmp_path, scores)
    configs_dir = _configs(tmp_path)
    seeds_path = configs_dir / "fd_seeds.yaml"
    seeds_path.write_text(
        yaml.safe_dump({"status": "approved", "seeds": [11]}), encoding="utf-8"
    )
    lock_file(seeds_path)
    round1(cv_root, configs_dir, tmp_path / "selection")
    _edit_winner_meta(
        cv_root / "D01" / "D01_64_logs", lambda meta: meta.update(pretrained_tag=None)
    )

    with pytest.raises(RuntimeError, match="pretrained_tag"):
        final(cv_root, configs_dir, seeds_path, tmp_path / "selection")
    assert not (tmp_path / "selection" / "fd_plan.json").exists()


def test_final_rejects_a_non_hex_init_weights_hash(tmp_path):
    scores = {candidate: 0.3 for candidate in BASE_CANDIDATES}
    scores["D01"] = 0.91
    cv_root, _ = _tree(tmp_path, scores)
    configs_dir = _configs(tmp_path)
    seeds_path = configs_dir / "fd_seeds.yaml"
    seeds_path.write_text(
        yaml.safe_dump({"status": "approved", "seeds": [11]}), encoding="utf-8"
    )
    lock_file(seeds_path)
    round1(cv_root, configs_dir, tmp_path / "selection")
    _edit_winner_meta(
        cv_root / "D01" / "D01_64_logs",
        lambda meta: meta.update(init_weights_sha256="z" * 64),
    )

    with pytest.raises(RuntimeError, match="not a SHA-256 hex digest"):
        final(cv_root, configs_dir, seeds_path, tmp_path / "selection")
    assert not (tmp_path / "selection" / "fd_plan.json").exists()


def test_final_never_rewrites_a_plan_after_the_start_changed(tmp_path):
    scores = {candidate: 0.3 for candidate in BASE_CANDIDATES}
    scores["D01"] = 0.91
    cv_root, _ = _tree(tmp_path, scores)
    configs_dir = _configs(tmp_path)
    seeds_path = configs_dir / "fd_seeds.yaml"
    seeds_path.write_text(
        yaml.safe_dump({"status": "approved", "seeds": [11]}), encoding="utf-8"
    )
    lock_file(seeds_path)
    round1(cv_root, configs_dir, tmp_path / "selection")
    final(cv_root, configs_dir, seeds_path, tmp_path / "selection")
    plan_path = tmp_path / "selection" / "fd_plan.json"
    locked_bytes = plan_path.read_bytes()

    # The winner's metadata is re-locked with another start; `final` may not replace
    # a plan that already binds the old one (the plan is write-once).
    _edit_winner_meta(
        cv_root / "D01" / "D01_64_logs",
        lambda meta: meta.update(init_weights_sha256="f" * 64),
    )
    with pytest.raises(LockError, match="write-once"):
        final(cv_root, configs_dir, seeds_path, tmp_path / "selection")
    assert plan_path.read_bytes() == locked_bytes


def test_final_refuses_an_opened_candidate_without_a_run(tmp_path):
    scores = {candidate: 0.3 for candidate in BASE_CANDIDATES}
    cv_root, _ = _tree(tmp_path, scores)
    configs_dir = _configs(tmp_path)
    seeds_path = configs_dir / "fd_seeds.yaml"
    seeds_path.write_text(
        yaml.safe_dump({"status": "approved", "seeds": [11]}), encoding="utf-8"
    )
    lock_file(seeds_path)
    write_once_json(
        tmp_path / "selection" / "round1.json",
        {
            "opened": ["D11"],
            "ranking": ["D01"],
            "h1": "D01",
            "fold_manifest_sha256": sha256_file(tmp_path / "fold_manifest.csv"),
        },
    )

    with pytest.raises(RuntimeError, match="D11"):
        final(cv_root, configs_dir, seeds_path, tmp_path / "selection")
    assert not (tmp_path / "selection" / "fd_plan.json").exists()


def test_final_refuses_unapproved_seeds(tmp_path):
    scores = {candidate: 0.3 for candidate in BASE_CANDIDATES}
    cv_root, _ = _tree(tmp_path, scores)
    configs_dir = _configs(tmp_path)
    seeds_path = configs_dir / "fd_seeds.yaml"
    seeds_path.write_text(
        yaml.safe_dump({"status": "draft", "seeds": [11]}), encoding="utf-8"
    )
    lock_file(seeds_path)
    round1(cv_root, configs_dir, tmp_path / "selection")

    with pytest.raises(LockError, match="approved"):
        final(cv_root, configs_dir, seeds_path, tmp_path / "selection")


def test_final_needs_round1_first(tmp_path):
    cv_root, _ = _tree(tmp_path, {candidate: 0.3 for candidate in BASE_CANDIDATES})
    with pytest.raises(RuntimeError, match="round1"):
        final(cv_root, _configs(tmp_path), None, tmp_path / "selection")


def test_final_refuses_a_multi_seed_fd_config(tmp_path):
    scores = {candidate: 0.3 for candidate in BASE_CANDIDATES}
    scores["D01"] = 0.91
    cv_root, _ = _tree(tmp_path, scores)
    configs_dir = _configs(tmp_path)
    seeds_path = configs_dir / "fd_seeds.yaml"
    seeds_path.write_text(
        yaml.safe_dump({"status": "approved", "seeds": [11, 22, 33]}), encoding="utf-8"
    )
    lock_file(seeds_path)
    round1(cv_root, configs_dir, tmp_path / "selection")

    with pytest.raises(ConfigError, match="one FD seed"):
        final(cv_root, configs_dir, seeds_path, tmp_path / "selection")
    assert not (tmp_path / "selection" / "fd_plan.json").exists()


def test_round1_requires_the_candidate_lock(tmp_path):
    cv_root, _ = _tree(tmp_path, {candidate: 0.5 for candidate in BASE_CANDIDATES})
    configs_dir = _configs(tmp_path)
    lock_path = candidate_lock_path(configs_dir)
    lock_path.unlink()
    Path(str(lock_path) + ".sha256").unlink()

    with pytest.raises(RuntimeError, match="not locked"):
        round1(cv_root, configs_dir, tmp_path / "selection")


def test_round1_refuses_a_candidate_changed_after_locking(tmp_path):
    scores = {candidate: 0.5 for candidate in BASE_CANDIDATES}
    cv_root, _ = _tree(tmp_path, scores)
    configs_dir = _configs(tmp_path)
    run_path = cv_root / "D01" / "D01_64_logs"
    meta = json.loads((run_path / "run_meta.json").read_text(encoding="utf-8"))
    meta["candidate_sha256"] = "f" * 64
    (run_path / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    Path(str(run_path / "run_meta.json.sha256")).unlink()
    lock_file(run_path / "run_meta.json")

    with pytest.raises(RuntimeError, match="candidate config changed"):
        round1(cv_root, configs_dir, tmp_path / "selection")


def test_load_run_rejects_a_tampered_record_even_after_relocking(tmp_path):
    cv_root, _ = _tree(tmp_path, {candidate: 0.5 for candidate in BASE_CANDIDATES})
    run_path = cv_root / "D01" / "D01_64_logs"
    record_path = run_path / "cv_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["S_h"] = 0.999
    record_path.write_text(json.dumps(record), encoding="utf-8")
    # Re-locking the untouched run_meta.json cannot legitimise an edited record.
    Path(str(run_path / "run_meta.json.sha256")).unlink()
    lock_file(run_path / "run_meta.json")

    with pytest.raises(RuntimeError, match="modified after"):
        load_run(cv_root, "D01")


def test_load_run_rejects_a_record_with_another_identity(tmp_path):
    cv_root, _ = _tree(tmp_path, {candidate: 0.5 for candidate in BASE_CANDIDATES})
    record_path = cv_root / "D01" / "D01_64_logs" / "cv_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["model_name"] = "D02"
    record_path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(RuntimeError, match="names model"):
        load_run(cv_root, "D01")


def test_load_run_rejects_a_missing_record(tmp_path):
    cv_root, _ = _tree(tmp_path, {candidate: 0.5 for candidate in BASE_CANDIDATES})
    (cv_root / "D01" / "D01_64_logs" / "cv_record.json").unlink()

    with pytest.raises(FileNotFoundError, match="no cv record"):
        load_run(cv_root, "D01")


def test_round1_rejects_mixed_fold_manifests(tmp_path):
    scores = {candidate: 0.5 for candidate in BASE_CANDIDATES}
    cv_root, recipes = _tree(tmp_path, scores)
    other_manifest = tmp_path / "other_folds.csv"
    other_manifest.write_text(
        "image_id,label,fold\nimg-01,1,1\nimg-02,0,0\n", encoding="utf-8"
    )
    other = cv_root / "D02" / "D02_64_logs"
    for name in ("run_meta.json", "run_meta.json.sha256", "cv_record.json"):
        (other / name).unlink()
    _write_fake_run(cv_root, "D02", 0.5, 5000, recipes["D02"], other_manifest)

    with pytest.raises(RuntimeError, match="different fold manifests"):
        round1(cv_root, _configs(tmp_path), tmp_path / "selection")


def test_final_refuses_an_unlocked_round1_record(tmp_path):
    cv_root, _ = _tree(tmp_path, {candidate: 0.3 for candidate in BASE_CANDIDATES})
    selection = tmp_path / "selection"
    selection.mkdir()
    (selection / "round1.json").write_text(
        json.dumps({"opened": [], "generated_configs": {}}), encoding="utf-8"
    )

    with pytest.raises(LockError, match="not locked"):
        final(cv_root, _configs(tmp_path), None, selection)


def test_final_rejects_an_unregistered_opened_candidate(tmp_path):
    cv_root, _ = _tree(tmp_path, {candidate: 0.3 for candidate in BASE_CANDIDATES})
    selection = tmp_path / "selection"
    write_once_json(
        selection / "round1.json",
        {"opened": ["D99"], "generated_configs": {}},
    )

    with pytest.raises(RuntimeError, match="preregistered"):
        final(cv_root, _configs(tmp_path), None, selection)


def test_load_run_reports_a_missing_manifest_as_a_manifest_error(tmp_path):
    cv_root, _ = _tree(tmp_path, {candidate: 0.3 for candidate in BASE_CANDIDATES})
    (tmp_path / "fold_manifest.csv").unlink()

    with pytest.raises(RuntimeError, match="fold manifest.*missing"):
        load_run(cv_root, "D01")


def test_final_does_not_call_a_missing_opened_manifest_a_missing_record(tmp_path):
    scores = {candidate: 0.3 for candidate in BASE_CANDIDATES}
    cv_root, recipes = _tree(tmp_path, scores)
    d11_recipe = copy.deepcopy(recipes["D01"])
    d11_recipe["candidate_id"] = "D11"
    d11_recipe["order_rank"] = 11
    d11_manifest = tmp_path / "d11_folds.csv"
    d11_manifest.write_text(
        "image_id,label,fold\nimg-01,1,0\nimg-02,0,1\n", encoding="utf-8"
    )
    _write_fake_run(cv_root, "D11", 0.3, 5000, d11_recipe, d11_manifest)
    d11_manifest.unlink()
    selection = tmp_path / "selection"
    write_once_json(
        selection / "round1.json",
        {
            "opened": ["D11"],
            "generated_configs": {"D11": str(tmp_path / "D11.yaml")},
            "fold_manifest_sha256": sha256_file(tmp_path / "fold_manifest.csv"),
        },
    )

    with pytest.raises(RuntimeError, match="fold manifest.*missing") as error:
        final(cv_root, _configs(tmp_path), None, selection)
    assert "no CV record" not in str(error.value)


def test_final_refuses_a_cv_record_changed_after_round1(tmp_path):
    scores = {candidate: 0.3 for candidate in BASE_CANDIDATES}
    scores["D01"] = 0.91
    cv_root, _ = _tree(tmp_path, scores)
    configs_dir = _configs(tmp_path)
    seeds_path = configs_dir / "fd_seeds.yaml"
    seeds_path.write_text(
        yaml.safe_dump({"status": "approved", "seeds": [11]}), encoding="utf-8"
    )
    lock_file(seeds_path)
    round1(cv_root, configs_dir, tmp_path / "selection")

    # Edit the record *and* refit its run metadata, so only the round-1 hash can tell
    # that the record changed between round 1 and final.
    run_path = cv_root / "D01" / "D01_64_logs"
    record_path = run_path / "cv_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["S_h"] = 0.99
    record_path.write_text(json.dumps(record), encoding="utf-8")
    meta = json.loads((run_path / "run_meta.json").read_text(encoding="utf-8"))
    meta["cv_record_sha256"] = sha256_file(record_path)
    (run_path / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (run_path / "run_meta.json.sha256").unlink()
    lock_file(run_path / "run_meta.json")

    with pytest.raises(RuntimeError, match="modified after round 1"):
        final(cv_root, configs_dir, seeds_path, tmp_path / "selection")
    assert not (tmp_path / "selection" / "fd_plan.json").exists()


def test_final_refuses_a_round1_record_without_candidate_hashes(tmp_path):
    cv_root, _ = _tree(tmp_path, {candidate: 0.3 for candidate in BASE_CANDIDATES})
    selection = tmp_path / "selection"
    write_once_json(
        selection / "round1.json",
        {
            "opened": [],
            "generated_configs": {},
            "fold_manifest_sha256": sha256_file(tmp_path / "fold_manifest.csv"),
        },
    )

    with pytest.raises(RuntimeError, match="cv record hashes"):
        final(cv_root, _configs(tmp_path), None, selection)
    assert not (selection / "fd_plan.json").exists()


def test_load_run_requires_the_locked_oof_completion_record(tmp_path):
    cv_root, _ = _tree(tmp_path, {candidate: 0.5 for candidate in BASE_CANDIDATES})
    run_path = cv_root / "D01" / "D01_64_logs"
    (run_path / "oof_completion.json").unlink()
    Path(str(run_path / "oof_completion.json") + ".sha256").unlink()

    with pytest.raises(RuntimeError, match="completion record is missing"):
        load_run(cv_root, "D01")


def test_load_run_rejects_a_changed_oof_grid(tmp_path):
    cv_root, _ = _tree(tmp_path, {candidate: 0.5 for candidate in BASE_CANDIDATES})
    grid_path = cv_root / "D01" / "D01_64_logs" / "tau_threshold_grid.csv"
    grid_path.write_bytes(grid_path.read_bytes().replace(b"0.3", b"0.31"))

    with pytest.raises(RuntimeError, match="does not match the completion record"):
        load_run(cv_root, "D01")


def test_load_run_rejects_a_completion_record_with_another_tau(tmp_path):
    cv_root, _ = _tree(tmp_path, {candidate: 0.5 for candidate in BASE_CANDIDATES})
    run_path = cv_root / "D01" / "D01_64_logs"
    completion_path = run_path / "oof_completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["tau"] = 0.4
    completion_path.write_text(json.dumps(completion), encoding="utf-8")
    # Re-lock the edited record: only the cv-record comparison can catch the drift.
    Path(str(completion_path) + ".sha256").write_text(
        sha256_file(completion_path) + "\n", encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="tau is"):
        load_run(cv_root, "D01")
