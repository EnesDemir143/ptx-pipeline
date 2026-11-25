"""V2: config validation, recipe composition, FD seeds and XAI settings."""

import copy
from pathlib import Path

import pytest
import yaml

from ptx3.config import (
    ConfigError,
    Recipe,
    compose_recipe,
    load_candidate,
    load_common,
    load_fd_seeds,
    load_xai,
    recipe_sha256,
    xai_lock_ready,
)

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
    payload = _candidate_payload("D01")
    payload["deviations"] = [
        {"field": "train.nope", "value": 4, "reason": "typo"}
    ]
    path = _write_yaml(tmp_path / "D01_bad.yaml", payload)
    with pytest.raises(ConfigError, match="train.nope"):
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


def test_fd_seeds_loads_draft_triple():
    seeds = load_fd_seeds(CONFIG_DIR / "fd_seeds.yaml")
    assert seeds.status == "draft"
    assert seeds.seeds == (11, 22, 33)
    assert seeds.to_dict() == {"status": "draft", "seeds": [11, 22, 33]}


def test_fd_seeds_rejects_duplicates_and_bad_status(tmp_path):
    path = _write_yaml(tmp_path / "seeds.yaml", {"status": "draft", "seeds": [1, 1]})
    with pytest.raises(ConfigError, match="duplicated"):
        load_fd_seeds(path)

    path = _write_yaml(tmp_path / "seeds.yaml", {"status": "approved", "seeds": []})
    with pytest.raises(ConfigError, match="seeds"):
        load_fd_seeds(path)

    path = _write_yaml(tmp_path / "seeds.yaml", {"status": "frozen", "seeds": [1]})
    with pytest.raises(ConfigError, match="status"):
        load_fd_seeds(path)

    path = _write_yaml(tmp_path / "seeds.yaml", {"status": "draft", "seeds": None})
    with pytest.raises(ConfigError, match="seeds"):
        load_fd_seeds(path)


def test_xai_draft_leaves_post_oof_fields_null():
    xai = load_xai(CONFIG_DIR / "xai.yaml")
    assert xai.status == "draft"
    values = xai.to_dict()
    for key in ("selected", "margins", "divergence_min_fraction", "area_tertiles"):
        assert values[key] is None
    assert values["thresholds"] == [0.25, 0.5, 0.75]
    assert values["blur_sigmas_px"] == [1, 2, 4, 8]
    assert xai_lock_ready(xai) == XAI_PENDING


def test_xai_lock_ready_clears_when_filled():
    values = load_xai(CONFIG_DIR / "xai.yaml").to_dict()
    values["selected"] = {
        "l_option": "features.norm5",
        "blur_sigma_px": 2,
        "geometry": "full_extent",
        "cam_threshold": 0.5,
    }
    values["margins"] = {
        "delta_F": 0.01,
        "eps_F": 0.01,
        "eps_AUPRC": 0.01,
        "delta_L": 0.01,
        "delta_R": 0.01,
    }
    values["divergence_min_fraction"] = 0.2
    values["area_tertiles"] = [0.1, 0.3]
    assert xai_lock_ready(values) == []
    # A partially filled block only clears the fields actually present.
    values["margins"] = {"delta_F": 0.01}
    remaining = xai_lock_ready(values)
    assert "margins.delta_F" not in remaining
    assert "margins.eps_F" in remaining
    assert len(remaining) == 4


def test_xai_requires_pre_pilot_keys(tmp_path):
    payload = yaml.safe_load(
        (CONFIG_DIR / "xai.yaml").read_text(encoding="utf-8")
    )
    del payload["blur_sigmas_px"]
    path = _write_yaml(tmp_path / "xai.yaml", payload)
    with pytest.raises(ConfigError, match="blur_sigmas_px"):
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


def test_common_yaml_is_not_mutated_by_loading():
    before = copy.deepcopy(_common_payload())
    load_common(COMMON_PATH)
    assert _common_payload() == before
