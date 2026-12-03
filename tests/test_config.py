"""V2: config validation, recipe composition, FD seeds and XAI settings."""

import copy
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from ptx3.config import (
    ConfigError,
    Recipe,
    candidate_lock_path,
    candidates_lock_payload,
    compose_recipe,
    load_candidate,
    load_common,
    load_fd_seeds,
    load_xai,
    recipe_sha256,
    verify_candidate_locked,
    xai_lock_ready,
)
from ptx3.lock import LockError, write_once_json

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
COMMON_PATH = CONFIG_DIR / "common.yaml"

PROTOCOL_ROWS = {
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

XAI_PENDING = [
    "selected.l_option",
    "selected.geometry",
    "margins.delta_F",
    "margins.eps_F",
    "margins.eps_AUPRC",
    "margins.delta_L",
    "area_tertiles",
]


def _write_yaml(path: Path, payload) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _common_payload():
    return yaml.safe_load(COMMON_PATH.read_text(encoding="utf-8"))


def _candidate_payload(identifier="D01"):
    path = CONFIG_DIR / "candidates" / f"{identifier}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_common_loads_as_draft():
    common = load_common(COMMON_PATH)
    assert common.status == "draft"
    values = common.to_dict()
    assert values["img_size"] == 512
    assert values["cv"]["k_folds"] == 5
    assert values["backbones"]["efficientnet_b3"]["timm_name"] == (
        "efficientnet_b3.ra2_in1k"
    )
    # status/backbones are the two keys compose_recipe must not copy verbatim.
    assert "status" in values and "backbones" in values


def test_common_unknown_key_raises(tmp_path):
    payload = _common_payload()
    payload["cv"]["extra_key"] = 1
    path = _write_yaml(tmp_path / "common.yaml", payload)
    with pytest.raises(ConfigError, match="cv.extra_key"):
        load_common(path)


def test_common_missing_key_raises(tmp_path):
    payload = _common_payload()
    del payload["optim"]["lr"]
    path = _write_yaml(tmp_path / "common.yaml", payload)
    with pytest.raises(ConfigError, match="optim.lr"):
        load_common(path)


def test_common_null_required_value_raises(tmp_path):
    payload = _common_payload()
    payload["head"]["conv_channels"] = None
    path = _write_yaml(tmp_path / "common.yaml", payload)
    with pytest.raises(ConfigError, match="head.conv_channels"):
        load_common(path)


def test_common_bad_enum_raises(tmp_path):
    payload = _common_payload()
    payload["status"] = "locked"
    path = _write_yaml(tmp_path / "common.yaml", payload)
    with pytest.raises(ConfigError, match="status"):
        load_common(path)

    payload = _common_payload()
    payload["input"]["normalization"] = "zscore"
    path = _write_yaml(tmp_path / "common.yaml", payload)
    with pytest.raises(ConfigError, match="input.normalization"):
        load_common(path)


def test_cost_rule_is_train_flops_only(tmp_path):
    common = load_common(COMMON_PATH)
    assert common.to_dict()["cost_rule"] == "train_flops"

    # The superseded proxy is removed, not accepted as an alias (clean cutover).
    payload = _common_payload()
    payload["cost_rule"] = "optimizer_steps_x_params"
    path = _write_yaml(tmp_path / "common.yaml", payload)
    with pytest.raises(ConfigError, match="cost_rule"):
        load_common(path)


def test_candidate_table_matches_protocol():
    common = load_common(COMMON_PATH)
    for identifier, (backbone, p, a, m, loss, rank) in PROTOCOL_ROWS.items():
        candidate = load_candidate(CONFIG_DIR / "candidates" / f"{identifier}.yaml")
        assert candidate.id == identifier
        assert candidate.order_rank == rank
        recipe = compose_recipe(common, candidate).to_dict()
        assert recipe["candidate_id"] == identifier
        assert recipe["order_rank"] == rank
        assert recipe["backbone"] == backbone
        assert recipe["photometric_enabled"] is p
        assert recipe["ema_enabled"] is a
        assert recipe["mixstyle_enabled"] is m
        assert recipe["loss"] == loss
        # Only D10 (and the conditional D13 derived from it) may carry the mandatory
        # input/batch/precision deviations; the other rows have none.
        if identifier == "D10":
            assert all(
                item["field"]
                in {
                    "input.normalization",
                    "train.batch_size",
                    "train.precision",
                    "train.accumulate_grad_batches",
                }
                for item in recipe["deviations"]
            )
        else:
            assert recipe["deviations"] == []
        # The flattened recipe carries common.yaml's shared settings.
        for key in (
            "img_size",
            "cv",
            "optim",
            "schedule",
            "train",
            "input",
            "geometric_aug",
            "photometric",
            "ema",
            "mixstyle",
            "head",
            "cost_rule",
        ):
            assert key in recipe
        assert "status" not in recipe and "backbones" not in recipe


def test_recipe_timm_name_comes_from_common_backbones():
    common = load_common(COMMON_PATH)
    d01 = compose_recipe(common, load_candidate(CONFIG_DIR / "candidates" / "D01.yaml"))
    d10 = compose_recipe(common, load_candidate(CONFIG_DIR / "candidates" / "D10.yaml"))
    assert d01.to_dict()["timm_name"] == "densenet121"
    assert d10.to_dict()["timm_name"] == "efficientnet_b3.ra2_in1k"


def test_recipe_sha_independent_of_key_order(tmp_path):
    common = load_common(COMMON_PATH)
    original = compose_recipe(
        common, load_candidate(CONFIG_DIR / "candidates" / "D07.yaml")
    )
    payload = _candidate_payload("D07")
    reordered = {key: payload[key] for key in reversed(list(payload))}
    shuffled = _write_yaml(tmp_path / "D07_reordered.yaml", reordered)
    again = compose_recipe(common, load_candidate(shuffled))
    assert recipe_sha256(original) == recipe_sha256(again)
    # The digest is over the recipe content, not the file bytes.
    assert recipe_sha256(original) == recipe_sha256(original.to_dict())


def test_recipe_to_dict_is_a_deep_copy():
    common = load_common(COMMON_PATH)
    recipe = compose_recipe(common, load_candidate(CONFIG_DIR / "candidates" / "D01.yaml"))
    assert isinstance(recipe, Recipe)
    first = recipe.to_dict()
    first["train"]["batch_size"] = 999
    assert recipe.to_dict()["train"]["batch_size"] == 8


def test_compose_applies_deviation(tmp_path):
    common = load_common(COMMON_PATH)
    payload = _candidate_payload("D10")
    payload["deviations"] = [
        {"field": "train.batch_size", "value": 4, "reason": "B3 fold memory"}
    ]
    path = _write_yaml(tmp_path / "D10_dev.yaml", payload)
    recipe = compose_recipe(common, load_candidate(path))
    values = recipe.to_dict()
    assert values["train"]["batch_size"] == 4
    assert values["deviations"] == payload["deviations"]
    baseline = compose_recipe(
        common, load_candidate(CONFIG_DIR / "candidates" / "D10.yaml")
    )
    assert recipe_sha256(recipe) != recipe_sha256(baseline)


def test_deviation_must_target_an_existing_path(tmp_path):
    common = load_common(COMMON_PATH)
    payload = _candidate_payload("D10")
    payload["deviations"] = [
        {"field": "train.nope", "value": 4, "reason": "typo"}
    ]
    path = _write_yaml(tmp_path / "D10_bad.yaml", payload)
    with pytest.raises(ConfigError, match="train.nope"):
        compose_recipe(common, load_candidate(path))


def test_deviation_paths_are_limited_to_the_d10_d13_mandatory_set(tmp_path):
    common = load_common(COMMON_PATH)

    # D10 may record only the checkpoint-mandated input/batch/precision deviations.
    for field in (
        "input.normalization",
        "train.batch_size",
        "train.precision",
        "train.accumulate_grad_batches",
    ):
        payload = _candidate_payload("D10")
        value = {
            "train.batch_size": 4,
            "input.normalization": "imagenet_gray",
        }.get(field, "32")
        payload["deviations"] = [{"field": field, "value": value, "reason": "B3"}]
        path = _write_yaml(tmp_path / "D10_ok.yaml", payload)
        compose_recipe(common, load_candidate(path))

    # C settings (optimizer/schedule/patience/EMA/loss) and identity are not knobs.
    for field in ("cv.patience", "optim.lr", "ema.decay", "loss", "order_rank", "candidate_id"):
        payload = _candidate_payload("D10")
        payload["deviations"] = [{"field": field, "value": 1, "reason": "no"}]
        path = _write_yaml(tmp_path / "D10_bad.yaml", payload)
        with pytest.raises(ConfigError, match="not an allowed deviation"):
            compose_recipe(common, load_candidate(path))

    # Only D10 and the conditional D13 may carry deviations.
    payload = _candidate_payload("D01")
    payload["deviations"] = [
        {"field": "train.batch_size", "value": 4, "reason": "not allowed for D01"}
    ]
    path = _write_yaml(tmp_path / "D01_bad.yaml", payload)
    with pytest.raises(ConfigError, match="may not deviate"):
        compose_recipe(common, load_candidate(path))


def test_deviation_requires_field_value_reason(tmp_path):
    payload = _candidate_payload("D01")
    payload["deviations"] = [{"field": "train.batch_size", "value": 4}]
    path = _write_yaml(tmp_path / "D01_bad.yaml", payload)
    with pytest.raises(ConfigError, match="reason"):
        load_candidate(path)


def test_candidate_unknown_and_bad_values_raise(tmp_path):
    payload = _candidate_payload("D01")
    payload["batch_size"] = 8  # wrong place: common.yaml owns it
    path = _write_yaml(tmp_path / "D01_bad.yaml", payload)
    with pytest.raises(ConfigError, match="unknown key"):
        load_candidate(path)

    payload = _candidate_payload("D01")
    payload["backbone"] = "resnet50"
    path = _write_yaml(tmp_path / "D01_bad.yaml", payload)
    with pytest.raises(ConfigError, match="backbone"):
        load_candidate(path)

    payload = _candidate_payload("D01")
    payload["photometric"] = "yes"
    path = _write_yaml(tmp_path / "D01_bad.yaml", payload)
    with pytest.raises(ConfigError, match="photometric"):
        load_candidate(path)


def test_fd_seeds_loads_draft_single_seed():
    seeds = load_fd_seeds(CONFIG_DIR / "fd_seeds.yaml")
    assert seeds.status == "draft"
    assert seeds.seeds == (11,)
    assert seeds.to_dict() == {"status": "draft", "seeds": [11]}


def test_fd_seeds_rejects_more_than_one_seed_and_bad_status(tmp_path):
    for seeds in ([1, 1], [], [11, 22, 33]):
        path = _write_yaml(tmp_path / "seeds.yaml", {"status": "draft", "seeds": seeds})
        with pytest.raises(ConfigError, match="one FD seed"):
            load_fd_seeds(path)

    path = _write_yaml(tmp_path / "seeds.yaml", {"status": "frozen", "seeds": [1]})
    with pytest.raises(ConfigError, match="status"):
        load_fd_seeds(path)

    path = _write_yaml(tmp_path / "seeds.yaml", {"status": "draft", "seeds": None})
    with pytest.raises(ConfigError, match="seeds"):
        load_fd_seeds(path)

    path = _write_yaml(tmp_path / "seeds.yaml", {"status": "draft", "seeds": [11.5]})
    with pytest.raises(ConfigError, match="seeds\\[0\\]"):
        load_fd_seeds(path)


def _copy_candidates(tmp_path: Path) -> Path:
    directory = tmp_path / "configs" / "candidates"
    directory.mkdir(parents=True)
    for source in sorted((CONFIG_DIR / "candidates").glob("*.yaml")):
        (directory / source.name).write_bytes(source.read_bytes())
    return directory


def test_candidate_lock_covers_exactly_the_ten_preregistered_rows(tmp_path):
    directory = _copy_candidates(tmp_path)
    payload = candidates_lock_payload(directory)
    assert set(payload["candidates"]) == set(PROTOCOL_ROWS)
    for identifier, entry in payload["candidates"].items():
        assert entry["file"] == f"{identifier}.yaml"
        assert len(entry["sha256"]) == 64

    # An extra base file is not silently ignored.
    (directory / "D11.yaml").write_text(
        (directory / "D01.yaml").read_text().replace("D01", "D11"),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="unexpected"):
        candidates_lock_payload(directory)


def _generated_candidate(directory: Path, candidate_id: str) -> Path:
    """A conditional config shaped like `select round1`'s output (D01 with a new id)."""
    path = directory / "generated" / f"{candidate_id}.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        (directory / "D01.yaml")
        .read_text(encoding="utf-8")
        .replace("id: D01", f"id: {candidate_id}")
        .replace("order_rank: 1", f"order_rank: {int(candidate_id[1:])}"),
        encoding="utf-8",
    )
    return path


def _write_round1(tmp_path: Path, opened, generated) -> Path:
    """A write-once `round1.json` exactly as `select round1` writes and locks it."""
    path = tmp_path / "selection" / "round1.json"
    write_once_json(
        path, {"opened": list(opened), "generated_configs": dict(generated)}
    )
    return path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_verify_candidate_locked_accepts_locked_bytes_and_refuses_edits(tmp_path):
    directory = _copy_candidates(tmp_path)
    lock_path = candidate_lock_path(directory.parent)
    payload = candidates_lock_payload(directory)
    write_once_json(lock_path, payload)

    d01 = directory / "D01.yaml"
    assert verify_candidate_locked(d01, lock_path) == payload["candidates"]["D01"]["sha256"]

    d01.write_text(d01.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="changed after it was locked"):
        verify_candidate_locked(d01, lock_path)

    # A conditional config is generated after round 1; the locked round-1 record is
    # the authority that opened it.
    generated = _generated_candidate(directory, "D11")
    round1_path = _write_round1(tmp_path, ["D11"], {"D11": str(generated)})
    assert verify_candidate_locked(generated, lock_path, round1_path) == _digest(generated)

    # A D11 outside `generated/` is not the round-1 output and must not skip the lock.
    stray_conditional = tmp_path / "candidates" / "D11.yaml"
    stray_conditional.parent.mkdir()
    stray_conditional.write_text(generated.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ConfigError, match="only valid from"):
        verify_candidate_locked(stray_conditional, lock_path, round1_path)

    # An unregistered id cannot be cross-validated.
    stray = directory / "D14.yaml"
    stray.write_text(
        (directory / "D01.yaml").read_text(encoding="utf-8").replace("D01", "D14"),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="not in the locked candidate table"):
        verify_candidate_locked(stray, lock_path)

    with pytest.raises(ConfigError, match="not locked"):
        verify_candidate_locked(d01, tmp_path / "missing.lock.json")


def _locked_generated(tmp_path: Path, candidate_id: str = "D12"):
    directory = _copy_candidates(tmp_path)
    lock_path = candidate_lock_path(directory.parent)
    write_once_json(lock_path, candidates_lock_payload(directory))
    return _generated_candidate(directory, candidate_id), lock_path


def test_verify_candidate_locked_requires_a_round1_path_for_a_conditional(tmp_path):
    generated, lock_path = _locked_generated(tmp_path)

    with pytest.raises(ConfigError, match="pass that locked round1.json"):
        verify_candidate_locked(generated, lock_path)


def test_verify_candidate_locked_refuses_a_conditional_without_round1(tmp_path):
    generated, lock_path = _locked_generated(tmp_path)
    round1_path = tmp_path / "selection" / "round1.json"

    with pytest.raises(ConfigError, match="opened only by `ptx3 select round1`"):
        verify_candidate_locked(generated, lock_path, round1_path)
    assert not round1_path.exists()


def test_verify_candidate_locked_refuses_an_unlocked_round1(tmp_path):
    generated, lock_path = _locked_generated(tmp_path)
    round1_path = tmp_path / "selection" / "round1.json"
    round1_path.parent.mkdir()
    round1_path.write_text(
        json.dumps({"opened": ["D12"], "generated_configs": {"D12": str(generated)}}),
        encoding="utf-8",
    )

    with pytest.raises(LockError, match="not locked"):
        verify_candidate_locked(generated, lock_path, round1_path)


def test_verify_candidate_locked_refuses_a_conditional_round1_did_not_open(tmp_path):
    generated, lock_path = _locked_generated(tmp_path)
    round1_path = _write_round1(tmp_path, ["D13"], {"D13": str(generated)})

    with pytest.raises(ConfigError, match="does not open this candidate"):
        verify_candidate_locked(generated, lock_path, round1_path)


def test_verify_candidate_locked_refuses_a_round1_without_the_generated_config(tmp_path):
    generated, lock_path = _locked_generated(tmp_path)
    round1_path = _write_round1(tmp_path, ["D12"], {})

    with pytest.raises(ConfigError, match="without recording its generated config"):
        verify_candidate_locked(generated, lock_path, round1_path)


def test_verify_candidate_locked_refuses_a_conditional_hash_mismatch(tmp_path):
    generated, lock_path = _locked_generated(tmp_path)
    recorded = tmp_path / "round1" / "D12.yaml"
    recorded.parent.mkdir()
    recorded.write_text(
        generated.read_text(encoding="utf-8") + "# hand-written\n", encoding="utf-8"
    )
    round1_path = _write_round1(tmp_path, ["D12"], {"D12": str(recorded)})

    with pytest.raises(ConfigError, match="differs from the D12 config round 1 wrote"):
        verify_candidate_locked(generated, lock_path, round1_path)


def test_xai_draft_leaves_post_oof_fields_null():
    xai = load_xai(CONFIG_DIR / "xai.yaml")
    assert xai.status == "draft"
    values = xai.to_dict()
    for key in ("selected", "margins", "area_tertiles"):
        assert values[key] is None
    assert values["thresholds"] == [0.25, 0.5, 0.75]
    assert "blur_sigmas_px" not in values
    assert values["road"]["seed"] == 7
    assert xai_lock_ready(xai) == XAI_PENDING


def test_xai_thresholds_are_the_fixed_a7_set(tmp_path):
    """A7: the CAM thresholds are fixed; no config may select another grid."""
    source = yaml.safe_load((CONFIG_DIR / "xai.yaml").read_text(encoding="utf-8"))
    assert load_xai(CONFIG_DIR / "xai.yaml").to_dict()["thresholds"] == [
        0.25,
        0.5,
        0.75,
    ]

    reordered = copy.deepcopy(source)
    reordered["thresholds"] = [0.75, 0.25, 0.5]
    assert load_xai(_write_yaml(tmp_path / "reordered.yaml", reordered))

    for grid in ([0.5], [0.25, 0.5], [0.25, 0.5, 0.75, 0.9], [0.1, 0.5, 0.9], [0.25, 0.5000000005, 0.75]):
        payload = copy.deepcopy(source)
        payload["thresholds"] = grid
        with pytest.raises(ConfigError, match="thresholds.*fixed"):
            load_xai(_write_yaml(tmp_path / "bad.yaml", payload))


def test_xai_rejects_the_removed_cam_threshold_and_divergence_field(tmp_path):
    """A7 removes the selected CAM threshold; B1 removes divergence_min_fraction."""
    source = yaml.safe_load((CONFIG_DIR / "xai.yaml").read_text(encoding="utf-8"))

    payload = copy.deepcopy(source)
    payload["status"] = "approved"
    payload["selected"] = {
        "l_option": "head_conv",
        "geometry": "full_extent",
        "cam_threshold": 0.5,
    }
    payload["margins"] = {
        "delta_F": 0.01,
        "eps_F": 0.01,
        "eps_AUPRC": 0.01,
        "delta_L": 0.01,
    }
    payload["area_tertiles"] = [0.02, 0.06]
    with pytest.raises(ConfigError, match="unknown key.*selected.cam_threshold"):
        load_xai(_write_yaml(tmp_path / "selected.yaml", payload))

    payload["selected"] = {"l_option": "head_conv", "geometry": "full_extent"}
    payload["divergence_min_fraction"] = 0.5
    with pytest.raises(ConfigError, match="unknown key.*divergence_min_fraction"):
        load_xai(_write_yaml(tmp_path / "divergence.yaml", payload))


def test_xai_lock_ready_clears_when_filled():
    values = load_xai(CONFIG_DIR / "xai.yaml").to_dict()
    values["selected"] = {
        "l_option": "features.norm5",
        "geometry": "full_extent",
    }
    values["margins"] = {
        "delta_F": 0.01,
        "eps_F": 0.01,
        "eps_AUPRC": 0.01,
        "delta_L": 0.01,
    }
    values["area_tertiles"] = [0.1, 0.3]
    assert xai_lock_ready(values) == []
    # A partially filled block only clears the fields actually present.
    values["margins"] = {"delta_F": 0.01}
    remaining = xai_lock_ready(values)
    assert "margins.delta_F" not in remaining
    assert "margins.eps_F" in remaining
    assert len(remaining) == 3


def test_xai_requires_pre_pilot_keys(tmp_path):
    payload = yaml.safe_load(
        (CONFIG_DIR / "xai.yaml").read_text(encoding="utf-8")
    )
    del payload["thresholds"]
    path = _write_yaml(tmp_path / "xai.yaml", payload)
    with pytest.raises(ConfigError, match="thresholds"):
        load_xai(path)

    payload = yaml.safe_load(
        (CONFIG_DIR / "xai.yaml").read_text(encoding="utf-8")
    )
    payload["extra"] = 1
    path = _write_yaml(tmp_path / "xai.yaml", payload)
    with pytest.raises(ConfigError, match="unknown key"):
        load_xai(path)

    payload = yaml.safe_load(
        (CONFIG_DIR / "xai.yaml").read_text(encoding="utf-8")
    )
    payload["status"] = "locked"
    path = _write_yaml(tmp_path / "xai.yaml", payload)
    with pytest.raises(ConfigError, match="status"):
        load_xai(path)


def test_xai_rejects_the_removed_blur_keys(tmp_path):
    """Kapı-R was removed: the blur settings are unknown keys, not optional ones."""
    source = yaml.safe_load((CONFIG_DIR / "xai.yaml").read_text(encoding="utf-8"))

    payload = copy.deepcopy(source)
    payload["blur_sigmas_px"] = [1, 2, 4, 8]
    with pytest.raises(ConfigError, match="unknown key.*blur_sigmas_px"):
        load_xai(_write_yaml(tmp_path / "blur.yaml", payload))

    approved = copy.deepcopy(source)
    approved["status"] = "approved"
    approved["selected"] = {
        "l_option": "head_conv",
        "blur_sigma_px": 2.0,
        "geometry": "full_extent",
    }
    approved["margins"] = {
        "delta_F": 0.01,
        "eps_F": 0.01,
        "eps_AUPRC": 0.01,
        "delta_L": 0.01,
        "delta_R": 0.01,
    }
    approved["area_tertiles"] = [0.02, 0.06]
    with pytest.raises(ConfigError, match="unknown key.*selected.blur_sigma_px"):
        load_xai(_write_yaml(tmp_path / "selected.yaml", approved))

    approved["selected"] = {
        "l_option": "head_conv",
        "geometry": "full_extent",
    }
    with pytest.raises(ConfigError, match="unknown key.*margins.delta_R"):
        load_xai(_write_yaml(tmp_path / "margins.yaml", approved))

    # A filled block must carry its whole key set; a partial one is not a lockable
    # selection (xai_lock_ready never sees the missing key as a pending path).
    approved["margins"] = {"delta_F": 0.01, "eps_F": 0.01, "eps_AUPRC": 0.01}
    with pytest.raises(ConfigError, match="margins.delta_L"):
        load_xai(_write_yaml(tmp_path / "partial.yaml", approved))


def test_xai_explicit_nulls_are_reported_as_pending(tmp_path):
    """A half-filled block loads; the null leaf is the pending field, not a typo."""
    payload = yaml.safe_load((CONFIG_DIR / "xai.yaml").read_text(encoding="utf-8"))
    payload["status"] = "approved"
    payload["selected"] = {
        "l_option": "head_conv",
        "geometry": None,
    }
    payload["margins"] = {
        "delta_F": 0.01,
        "eps_F": 0.01,
        "eps_AUPRC": 0.01,
        "delta_L": 0.01,
    }
    payload["area_tertiles"] = [0.02, 0.06]
    path = _write_yaml(tmp_path / "xai.yaml", payload)
    assert xai_lock_ready(load_xai(path)) == ["selected.geometry"]


def test_xai_road_seed_is_a_required_non_negative_integer(tmp_path):
    source = yaml.safe_load((CONFIG_DIR / "xai.yaml").read_text(encoding="utf-8"))

    payload = copy.deepcopy(source)
    payload["road"]["seed"] = None
    path = _write_yaml(tmp_path / "xai.yaml", payload)
    with pytest.raises(ConfigError, match="road.seed"):
        load_xai(path)

    payload = copy.deepcopy(source)
    del payload["road"]
    path = _write_yaml(tmp_path / "xai.yaml", payload)
    with pytest.raises(ConfigError, match="road"):
        load_xai(path)

    for bad in ("7", 7.5, True):
        payload = copy.deepcopy(source)
        payload["road"]["seed"] = bad
        path = _write_yaml(tmp_path / "xai.yaml", payload)
        with pytest.raises(ConfigError, match="road.seed"):
            load_xai(path)

    payload = copy.deepcopy(source)
    payload["road"]["seed"] = -1
    path = _write_yaml(tmp_path / "xai.yaml", payload)
    with pytest.raises(ConfigError, match="road.seed"):
        load_xai(path)

    # the base seed is pre-pilot input, not a post-pilot field: it never blocks a lock
    payload = copy.deepcopy(source)
    payload["road"]["seed"] = 0
    path = _write_yaml(tmp_path / "xai.yaml", payload)
    assert "road.seed" not in xai_lock_ready(load_xai(path))


def test_xai_bootstrap_is_a_positive_integer_and_non_negative_seed(tmp_path):
    source = yaml.safe_load((CONFIG_DIR / "xai.yaml").read_text(encoding="utf-8"))

    for bad in (0, -1, "30", 30.0, True):
        payload = copy.deepcopy(source)
        payload["bootstrap"]["n"] = bad
        path = _write_yaml(tmp_path / "xai.yaml", payload)
        with pytest.raises(ConfigError, match="bootstrap.n"):
            load_xai(path)

    for bad in (-1, "42", 42.0, True):
        payload = copy.deepcopy(source)
        payload["bootstrap"]["seed"] = bad
        path = _write_yaml(tmp_path / "xai.yaml", payload)
        with pytest.raises(ConfigError, match="bootstrap.seed"):
            load_xai(path)

    payload = copy.deepcopy(source)
    payload["bootstrap"]["n"] = 1
    payload["bootstrap"]["seed"] = 0
    path = _write_yaml(tmp_path / "xai.yaml", payload)
    assert load_xai(path).to_dict()["bootstrap"] == {"n": 1, "seed": 0}


def test_common_yaml_is_not_mutated_by_loading():
    before = copy.deepcopy(_common_payload())
    load_common(COMMON_PATH)
    assert _common_payload() == before


def test_train_log_missing_block_defaults_and_composes(tmp_path):
    payload = _common_payload()
    del payload["train_log"]
    path = _write_yaml(tmp_path / "common.yaml", payload)
    common = load_common(path)
    assert common.to_dict()["train_log"] == {"threshold": 0.5, "every_n_epochs": 1}
    candidate = load_candidate(CONFIG_DIR / "candidates" / "D01.yaml")
    recipe = compose_recipe(common, candidate).to_dict()
    assert recipe["train_log"] == {"threshold": 0.5, "every_n_epochs": 1}

    # compose_recipe also accepts a plain dict that predates the block.
    legacy = common.to_dict()
    del legacy["train_log"]
    recipe = compose_recipe(legacy, candidate).to_dict()
    assert recipe["train_log"] == {"threshold": 0.5, "every_n_epochs": 1}


def test_train_log_block_is_validated(tmp_path):
    assert load_common(COMMON_PATH).to_dict()["train_log"] == {
        "threshold": 0.5,
        "every_n_epochs": 1,
    }

    payload = _common_payload()
    payload["train_log"]["threshold"] = 42
    path = _write_yaml(tmp_path / "common.yaml", payload)
    with pytest.raises(ConfigError, match="train_log.threshold"):
        load_common(path)

    payload = _common_payload()
    payload["train_log"]["every_n_epochs"] = 0
    path = _write_yaml(tmp_path / "common.yaml", payload)
    with pytest.raises(ConfigError, match="train_log.every_n_epochs"):
        load_common(path)

    payload = _common_payload()
    payload["train_log"]["unexpected"] = 1
    path = _write_yaml(tmp_path / "common.yaml", payload)
    with pytest.raises(ConfigError, match="train_log.unexpected"):
        load_common(path)


def test_environment_reports_additive_hardware_keys():
    from ptx3.provenance import environment

    env = environment("cpu")
    for key in ("python", "torch", "timm", "lightning", "device"):
        assert key in env
    for key in ("gpu_name", "cuda_version", "cudnn_version", "cpu_model"):
        assert key in env
    assert env["cuda_version"] is None or isinstance(env["cuda_version"], str)
    assert env["cudnn_version"] is None or isinstance(env["cudnn_version"], str)
    assert env["gpu_name"] is None or isinstance(env["gpu_name"], str)
    assert env["cpu_model"] is None or isinstance(env["cpu_model"], str)
