"""V5 (part 2): single-seed summary and the pre-registered stage-2 analysis plans.

The plans are written from naming rules alone — the prediction and XAI directories do
not exist yet — then locked and run by stage 2 after synthetic CSVs with the real
schemas are written, which is the order the protocol requires (plan first, outputs
second).
"""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from sharpness_matters.ptx.corrected import analysis

from ptx3.lock import LockError, lock_file
from ptx3.report.plans import build_final_plan
from ptx3.report.seeds import summarize

REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
WINNER = "D01"
SEEDS = [11]
THRESHOLDS = [0.25, 0.5, 0.75]
CAM_THRESHOLD = 0.5
L_OPTION = "features.norm5"
BOOTSTRAP_N_TEST = 30

CLASSIFICATION_FAMILIES = (
    "e1_classification",
    "e2_official_test_subset",
    "e2_main",
    "e2_label_any",
    "e4_classification",
)
LOCALIZATION_FAMILIES = (
    "ptx498_l_vs_g0_auprc",
    "chexlocalize_l_vs_g0_auprc",
)
FAITHFULNESS_FAMILIES = (
    "ptx498_h_vs_g0_faithfulness",
    "chexlocalize_h_vs_g0_faithfulness",
)

IMAGE_IDS = ["img-00", "img-01", "img-02", "img-03"]
IMAGE_LABELS = [0, 0, 1, 1]
IMAGE_LABEL_ANY_ALT = [0, 1, 1, 0]
SEED_IDS = IMAGE_IDS
SEED_LABELS = IMAGE_LABELS
SEED_BASELINE_PROBS = [0.1, 0.4, 0.6, 0.9]
SEED_EQUAL_PROBS = [0.2, 0.3, 0.5, 0.7]
SEED_LOW_PROBS = [0.5, 0.4, 0.3, 0.1]
PROBS_A = [0.55, 0.60, 0.40, 0.45]
PROBS_B = [0.50, 0.62, 0.42, 0.48]
IMAGE_LABEL_ANY = IMAGE_LABEL_ANY_ALT

# Real CheXlocalize ids: 4 positives over 3 patients (one repeated) and 4 negatives.
CHEX_IDS = [
    "patient64547_study1_view1_frontal",
    "patient64547_study1_view2_frontal",
    "patient64602_study1_view1_frontal",
    "patient64604_study1_view1_frontal",
    "patient64541_study1_view1_frontal",
    "patient64542_study1_view1_frontal",
    "patient64543_study1_view1_frontal",
    "patient64544_study1_view1_frontal",
]
CHEX_LABELS = [1, 1, 1, 1, 0, 0, 0, 0]
CHEX_PROBS_A = [0.60, 0.55, 0.65, 0.50, 0.45, 0.40, 0.50, 0.35]
CHEX_PROBS_B = [0.58, 0.57, 0.63, 0.52, 0.44, 0.42, 0.48, 0.36]
CHEX_XAI_IDS = [
    "patient64547_study1_view1_frontal",
    "patient64547_study1_view2_frontal",
    "patient64602_study1_view1_frontal",
    "patient64604_study1_view1_frontal",
]
PTX498_IDS = ["A_001", "A_002", "A_003", "A_004"]

# E2 / E2-wide share ONE `vindr_wide` prediction file per run. Its rows carry the
# frozen `split`, so E2 is the `split == "test"` view of the same file (both classes
# present in each split) rather than a separately inferred `vindr_test` CSV.
WIDE_IDS = [
    "wide-00", "wide-01", "wide-02", "wide-03", "wide-04", "wide-05",
    "wide-06", "wide-07", "wide-08", "wide-09", "wide-10", "wide-11",
]
WIDE_LABELS = [0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1]
WIDE_SPLITS = ["train"] * 6 + ["test"] * 6
WIDE_LABEL_ANY = [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0]
WIDE_PROBS_A = [0.35, 0.55, 0.85, 0.25, 0.45, 0.65, 0.9, 0.7, 0.2, 0.6, 0.4, 0.1]
WIDE_PROBS_B = [0.3, 0.6, 0.8, 0.4, 0.5, 0.55, 0.6, 0.4, 0.3, 0.9, 0.8, 0.5]
WIDE_TEST_ROWS = WIDE_SPLITS.count("test")


# ------------------------------------------------------------------ locked settings


def _write_locked_fd_plan(tmp_path: Path) -> Path:
    path = tmp_path / "selection" / "fd_plan.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "winner": WINNER,
                "seeds": SEEDS,
                "e_fd": 15,
                # The real plan embeds the full composed recipe; plans.py reads only
                # the backbone to check `selected.l_option` against `l_candidates`.
                "recipe": {"backbone": "densenet121"},
            }
        ),
        encoding="utf-8",
    )
    lock_file(path)
    return path


def _write_locked_xai(tmp_path: Path, l_option: str = L_OPTION) -> Path:
    payload = yaml.safe_load((REPO_CONFIGS / "xai.yaml").read_text(encoding="utf-8"))
    payload["status"] = "approved"
    payload["thresholds"] = THRESHOLDS
    payload["selected"] = {
        "l_option": l_option,
        "geometry": "full_extent",
        "cam_threshold": CAM_THRESHOLD,
    }
    payload["margins"] = {
        "delta_F": 0.01,
        "eps_F": 0.01,
        "eps_AUPRC": 0.01,
        "delta_L": 0.01,
    }
    payload["divergence_min_fraction"] = 0.5
    payload["area_tertiles"] = [0.02, 0.06]
    # The plan registers xai.yaml's own bootstrap; tests use a small n for speed.
    payload["bootstrap"] = {"n": BOOTSTRAP_N_TEST, "seed": 42}
    path = tmp_path / "configs" / "xai.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    lock_file(path)
    return path


def _build(tmp_path: Path) -> dict:
    fd_plan = _write_locked_fd_plan(tmp_path)
    xai_path = _write_locked_xai(tmp_path)
    written = build_final_plan(
        tmp_path / "predictions" / "baseline",
        tmp_path / "predictions",
        tmp_path / "xai_final",
        SEEDS,
        tmp_path / "analysis_plan.json",
        plan_path=fd_plan,
        xai_config=xai_path,
    )
    return {"paths": written, "fd_plan": fd_plan, "xai": xai_path}


def _family_map(plan: dict) -> dict:
    return {family["name"]: family for family in plan["families"]}


# ------------------------------------------------------------- pre-registration (1)


def test_plan_is_built_from_naming_rules_before_any_output_exists(tmp_path):
    built = _build(tmp_path)
    main_path = Path(built["paths"]["plan"])
    h_path = Path(built["paths"]["plan_h"])
    assert main_path == tmp_path / "analysis_plan.json"
    assert h_path == tmp_path / "analysis_plan_h.json"
    assert not (tmp_path / "predictions").exists()
    assert not (tmp_path / "xai_final").exists()

    main_plan = json.loads(main_path.read_text(encoding="utf-8"))
    h_plan = json.loads(h_path.read_text(encoding="utf-8"))
    analysis.validate_plan(main_plan)
    analysis.validate_plan(h_plan)

    main_families = _family_map(main_plan)
    h_families = _family_map(h_plan)
    assert set(main_families) == set(CLASSIFICATION_FAMILIES) | set(LOCALIZATION_FAMILIES)
    assert set(h_families) == set(FAITHFULNESS_FAMILIES)

    e1 = {c["id"]: c for c in main_families["e1_classification"]["comparisons"]}
    assert set(e1) == {"e1_classification_seed11"}
    comparison = e1["e1_classification_seed11"]
    assert comparison["inputs"]["a"] == str(
        (tmp_path / "predictions" / "baseline" / "holdoutpred_densenet_512_ids.csv").resolve()
    )
    assert comparison["inputs"]["b"] == str(
        (
            tmp_path
            / "predictions"
            / "fd_{}_seed11".format(WINNER)
            / "holdoutpred_fd_{}_seed11_512_ids.csv".format(WINNER)
        ).resolve()
    )
    assert comparison["paired_difference"] == "b - a"

    e4 = main_families["e4_classification"]["comparisons"][0]
    assert e4["uncertainty_unit"] == "patient"
    assert e4["inputs"]["patient_manifest"].endswith("chexlocalize_cls.csv")

    assert main_families["e2_label_any"]["comparisons"][0]["inputs"]["label_column"] == "label_any"
    assert main_families["e2_main"]["comparisons"][0]["inputs"]["label_column"] == "label"

    wide_main = main_families["e2_main"]["comparisons"][0]
    e2 = main_families["e2_official_test_subset"]["comparisons"][0]
    assert e2["inputs"] == wide_main["inputs"]
    assert e2["inputs"]["a"] == str(
        (tmp_path / "predictions" / "baseline" / "vindr_widepred_densenet_512_ids.csv").resolve()
    )
    assert e2["inputs"]["b"] == str(
        (
            tmp_path
            / "predictions"
            / "fd_{}_seed11".format(WINNER)
            / "vindr_widepred_fd_{}_seed11_512_ids.csv".format(WINNER)
        ).resolve()
    )
    assert e2["cohort"] == {
        "description": "split == 'test' rows of the frozen vindr_wide cohort",
        "where": {"split": "test"},
    }
    assert "cohort" not in wide_main
    # The official-test comparison is a filtered view of the wide prediction files,
    # never a separately inferred `vindr_test` CSV.
    assert "vindr_test" not in main_path.read_text(encoding="utf-8")

    g0_pair = main_families["ptx498_l_vs_g0_auprc"]["comparisons"][0]
    assert g0_pair["inputs"]["a"] == str(
        (tmp_path / "xai_final" / "seed_11" / "ptx498_g0.csv").resolve()
    )
    assert g0_pair["inputs"]["b"] == str(
        (tmp_path / "xai_final" / "seed_11" / "ptx498_l.csv").resolve()
    )
    assert g0_pair["inputs"]["threshold"] == {"column": "threshold", "value": CAM_THRESHOLD}
    assert g0_pair["p_method"] == "approx"
    assert main_families["chexlocalize_l_vs_g0_auprc"]["comparisons"][0]["p_method"] == "permutation"
    assert (
        main_families["chexlocalize_l_vs_g0_auprc"]["comparisons"][0]["inputs"][
            "patient_manifest"
        ].endswith("chexlocalize_xai.csv")
    )

    faithfulness = h_families["ptx498_h_vs_g0_faithfulness"]["comparisons"]
    assert {item["inputs"]["metric_column"] for item in faithfulness} == {
        "road_morf",
        "deletion_auc",
    }
    assert len(faithfulness) == len(SEEDS) * 2
    assert {item["endpoint_class"] for item in faithfulness} == {"faithfulness"}
    for item in faithfulness:
        assert item["inputs"]["a"].endswith("ptx498_g0.csv")
        assert item["inputs"]["b"].endswith("ptx498_hirescam.csv")

    with pytest.raises(FileExistsError):
        build_final_plan(
            tmp_path / "predictions" / "baseline",
            tmp_path / "predictions",
            tmp_path / "xai_final",
            SEEDS,
            main_path,
            plan_path=built["fd_plan"],
            xai_config=built["xai"],
        )


def test_plan_registers_the_locked_xai_bootstrap(tmp_path):
    built = _build(tmp_path)
    for key in ("plan", "plan_h"):
        plan = json.loads(Path(built["paths"][key]).read_text(encoding="utf-8"))
        for family in plan["families"]:
            for comparison in family["comparisons"]:
                assert comparison["bootstrap"] == {
                    "n": BOOTSTRAP_N_TEST,
                    "seed": 42,
                }, family["name"]


def test_plan_refuses_when_an_fd_or_xai_output_already_exists(tmp_path):
    fd_plan = _write_locked_fd_plan(tmp_path)
    xai_path = _write_locked_xai(tmp_path)
    baseline_dir = tmp_path / "predictions" / "baseline"
    fd_pred_root = tmp_path / "predictions"
    xai_root = tmp_path / "xai_final"

    fd_csv = (
        fd_pred_root
        / "fd_{}_seed11".format(WINNER)
        / "holdoutpred_fd_{}_seed11_512_ids.csv".format(WINNER)
    )
    fd_csv.parent.mkdir(parents=True)
    fd_csv.write_text("image_id,prob\n", encoding="utf-8")
    with pytest.raises(ValueError, match="already exist"):
        build_final_plan(
            baseline_dir,
            fd_pred_root,
            xai_root,
            SEEDS,
            tmp_path / "analysis_plan.json",
            plan_path=fd_plan,
            xai_config=xai_path,
        )
    assert not (tmp_path / "analysis_plan.json").exists()

    # The B baseline CSV may pre-exist (A/B rule); an XAI output may not.
    fd_csv.unlink()
    baseline_dir.mkdir(parents=True)
    (baseline_dir / "holdoutpred_densenet_512_ids.csv").write_text(
        "image_id,prob\n", encoding="utf-8"
    )
    xai_csv = xai_root / "seed_11" / "ptx498_l.csv"
    xai_csv.parent.mkdir(parents=True)
    xai_csv.write_text("image_id,prob\n", encoding="utf-8")
    with pytest.raises(ValueError, match="already exist"):
        build_final_plan(
            baseline_dir,
            fd_pred_root,
            xai_root,
            SEEDS,
            tmp_path / "analysis_plan.json",
            plan_path=fd_plan,
            xai_config=xai_path,
        )
    assert not (tmp_path / "analysis_plan.json").exists()

    xai_csv.unlink()
    written = build_final_plan(
        baseline_dir,
        fd_pred_root,
        xai_root,
        SEEDS,
        tmp_path / "analysis_plan.json",
        plan_path=fd_plan,
        xai_config=xai_path,
    )
    assert Path(written["plan"]).is_file()


def test_plan_needs_a_locked_fd_plan_and_locked_xai_config(tmp_path):
    fd_plan = tmp_path / "selection" / "fd_plan.json"
    fd_plan.parent.mkdir(parents=True)
    fd_plan.write_text(json.dumps({"winner": WINNER, "seeds": SEEDS}), encoding="utf-8")
    xai_path = _write_locked_xai(tmp_path)

    with pytest.raises(LockError):
        build_final_plan(
            tmp_path / "b", tmp_path / "p", tmp_path / "x", SEEDS,
            tmp_path / "plan.json", plan_path=fd_plan, xai_config=xai_path,
        )

    lock_file(fd_plan)
    unlocked_xai = tmp_path / "configs" / "xai_draft.yaml"
    unlocked_xai.write_text(xai_path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(LockError):
        build_final_plan(
            tmp_path / "b", tmp_path / "p", tmp_path / "x", SEEDS,
            tmp_path / "plan.json", plan_path=fd_plan, xai_config=unlocked_xai,
        )


def test_plan_refuses_an_l_option_not_preregistered_for_the_winner_backbone(tmp_path):
    fd_plan = _write_locked_fd_plan(tmp_path)

    # A layer that exists on the net but is not a registered candidate.
    unregistered = _write_locked_xai(tmp_path, l_option="features.norm4")
    with pytest.raises(
        ValueError, match="not one of the registered l_candidates.densenet121"
    ):
        build_final_plan(
            tmp_path / "predictions" / "baseline",
            tmp_path / "predictions",
            tmp_path / "xai_final",
            SEEDS,
            tmp_path / "unregistered.json",
            plan_path=fd_plan,
            xai_config=unregistered,
        )
    assert not (tmp_path / "unregistered.json").exists()

    # A candidate registered for the other backbone is not registered for this winner.
    other_backbone = _write_locked_xai(tmp_path / "other", l_option="bn2")
    with pytest.raises(
        ValueError, match="not one of the registered l_candidates.densenet121"
    ):
        build_final_plan(
            tmp_path / "predictions" / "baseline",
            tmp_path / "predictions",
            tmp_path / "xai_final",
            SEEDS,
            tmp_path / "other_backbone.json",
            plan_path=fd_plan,
            xai_config=other_backbone,
        )
    assert not (tmp_path / "other_backbone.json").exists()

    # Without the winner's backbone the check cannot run, so the plan is refused.
    no_recipe = tmp_path / "no_recipe" / "fd_plan.json"
    no_recipe.parent.mkdir(parents=True)
    no_recipe.write_text(
        json.dumps({"winner": WINNER, "seeds": SEEDS}), encoding="utf-8"
    )
    lock_file(no_recipe)
    valid_xai = _write_locked_xai(tmp_path / "valid")
    with pytest.raises(ValueError, match="recipe.backbone"):
        build_final_plan(
            tmp_path / "predictions" / "baseline",
            tmp_path / "predictions",
            tmp_path / "xai_final",
            SEEDS,
            tmp_path / "no_recipe.json",
            plan_path=no_recipe,
            xai_config=valid_xai,
        )


def test_plan_seeds_come_from_the_locked_plan_and_template_is_validated(tmp_path):
    built = _build(tmp_path)
    fd_plan = built["fd_plan"]
    xai_path = built["xai"]

    with pytest.raises(ValueError):
        build_final_plan(
            tmp_path / "b", tmp_path / "p", tmp_path / "x", [11, 22],
            tmp_path / "other.json", plan_path=fd_plan, xai_config=xai_path,
        )
    with pytest.raises(ValueError):
        build_final_plan(
            tmp_path / "b", tmp_path / "p", tmp_path / "x", SEEDS,
            tmp_path / "other.json", run_id_template="fd_{winner}",
            plan_path=fd_plan, xai_config=xai_path,
        )

    custom = build_final_plan(
        tmp_path / "b", tmp_path / "p", tmp_path / "x", None,
        tmp_path / "custom.json", run_id_template="fd-{winner}-s{seed}",
        plan_path=fd_plan, xai_config=xai_path,
    )
    plan = json.loads(Path(custom["plan"]).read_text(encoding="utf-8"))
    e1 = _family_map(plan)["e1_classification"]["comparisons"][0]
    assert e1["inputs"]["b"] == str(
        (tmp_path / "p" / "fd-{}-s11".format(WINNER) / "holdoutpred_fd-{}-s11_512_ids.csv".format(WINNER)).resolve()
    )
    assert len(_family_map(plan)["e1_classification"]["comparisons"]) == len(SEEDS)


def test_single_approved_seed_plan_has_one_comparison_per_family(tmp_path):
    fd_plan = tmp_path / "selection" / "fd_plan.json"
    fd_plan.parent.mkdir(parents=True, exist_ok=True)
    fd_plan.write_text(
        json.dumps(
            {
                "winner": WINNER,
                "seeds": [11],
                "e_fd": 15,
                "recipe": {"backbone": "densenet121"},
            }
        ),
        encoding="utf-8",
    )
    lock_file(fd_plan)
    xai_path = _write_locked_xai(tmp_path)

    written = build_final_plan(
        tmp_path / "predictions" / "baseline",
        tmp_path / "predictions",
        tmp_path / "xai_final",
        [11],
        tmp_path / "analysis_plan.json",
        plan_path=fd_plan,
        xai_config=xai_path,
    )
    main_plan = json.loads(Path(written["plan"]).read_text(encoding="utf-8"))
    h_plan = json.loads(Path(written["plan_h"]).read_text(encoding="utf-8"))
    analysis.validate_plan(main_plan)
    analysis.validate_plan(h_plan)
    assert main_plan["description"].startswith("FD effect (1 seed vs B)")

    main_families = _family_map(main_plan)
    assert set(main_families) == set(CLASSIFICATION_FAMILIES) | set(LOCALIZATION_FAMILIES)
    for name, family in main_families.items():
        assert len(family["comparisons"]) == 1, name
        assert family["comparisons"][0]["id"].endswith("seed11"), name

    for name, family in _family_map(h_plan).items():
        ids = {item["id"] for item in family["comparisons"]}
        assert ids == {
            "{}_road_morf_seed11".format(name),
            "{}_deletion_auc_seed11".format(name),
        }, name


def test_e2_family_names_roles_and_correction_field(tmp_path):
    built = _build(tmp_path)
    plan = json.loads(Path(built["paths"]["plan"]).read_text(encoding="utf-8"))
    families = _family_map(plan)

    # E2 is the whole 18,000-image cohort; the official-test subset is a filtered view
    # of the same prediction files and `label_any` is the pre-registered sensitivity
    # rule, so no family may swap these roles.
    assert families["e2_main"]["comparisons"][0]["inputs"]["label_column"] == "label"
    assert "cohort" not in families["e2_main"]["comparisons"][0]
    assert families["e2_label_any"]["comparisons"][0]["inputs"]["label_column"] == "label_any"
    assert "cohort" not in families["e2_label_any"]["comparisons"][0]
    assert families["e2_official_test_subset"]["comparisons"][0]["cohort"]["where"] == {
        "split": "test"
    }

    for name in ("e2_official_test_subset", "e2_main", "e2_label_any"):
        family = families[name]
        comparison = family["comparisons"][0]
        # Stage 2 requires `correction`/`alpha` on every family and always writes
        # `p_bh`/`reject`; the plan cannot register a decision-free E2 family yet.
        assert family["correction"] == "bh"
        assert family["alpha"] == 0.05
        assert comparison["kind"] == "classification_auroc"
        assert comparison["endpoint_class"] == "classification"
        assert comparison["uncertainty_unit"] == "image"
        assert comparison["inputs"]["label_column"] in ("label", "label_any")
        assert comparison["inputs"]["a"] == str(
            (tmp_path / "predictions" / "baseline" / "vindr_widepred_densenet_512_ids.csv").resolve()
        )
        assert comparison["inputs"]["b"] == str(
            (
                tmp_path
                / "predictions"
                / "fd_{}_seed11".format(WINNER)
                / "vindr_widepred_fd_{}_seed11_512_ids.csv".format(WINNER)
            ).resolve()
        )


def test_e3_registers_no_classification_family(tmp_path):
    """Stage 2 cannot express E3's tau-sensitivity pair, so none is fabricated.

    `classification_auroc` needs both classes and computes AUROC; `saliency_paired`'s
    `threshold` selects rows and `mcnemar_exact` needs a pre-binarised 0/1
    `metric_column`, which `predict.py` does not write. E3 therefore registers only its
    pixel-AUPRC localization family, and its prediction CSV is not registered at all.
    """
    built = _build(tmp_path)
    plan = json.loads(Path(built["paths"]["plan"]).read_text(encoding="utf-8"))
    for family in plan["families"]:
        if not family["name"].startswith("ptx498_"):
            continue
        assert family["endpoint_class"] == "localization", family["name"]
        for comparison in family["comparisons"]:
            assert comparison["kind"] == "saliency_paired"
            assert comparison["inputs"]["metric_column"] == "pixel_auprc"
            assert comparison["inputs"]["threshold"] == {
                "column": "threshold",
                "value": CAM_THRESHOLD,
            }
    # `predict.py` writes `ptx498pred_<run_id>_512_ids.csv`, but no plan family may
    # claim to consume it while stage 2 has no sensitivity comparison to run.
    assert "ptx498pred_" not in json.dumps(plan)


# ------------------------------------------------------- stage-2 plan run (item 8a)


def _prediction_rows(image_ids, labels, probs, split=None, label_any=None, patients=None):
    rows = []
    for index, image_id in enumerate(image_ids):
        row = {"image_id": image_id, "source": "synthetic", "label": int(labels[index])}
        if split is not None:
            row["split"] = split[index] if isinstance(split, (list, tuple)) else split
        if label_any is not None:
            row["label_any"] = int(label_any[index])
        row["prob"] = float(probs[index])
        if patients is not None:
            row["patient_id"] = patients[index]
        rows.append(row)
    return rows


def _saliency_rows(image_ids, seed, method, patients=None, split=None):
    rows = []
    for index, image_id in enumerate(image_ids):
        offsets = {
            "g0": (0.30, 0.20, 0.30),
            "l": (0.40, 0.30, 0.40),
            "hirescam": (0.32, 0.10, 0.20),
        }
        auprc, road, deletion = offsets[method]
        for threshold in THRESHOLDS:
            row = {
                "image_id": image_id,
                "prob": 0.6,
                "decision": 1,
                "threshold": threshold,
                "iou": 0.3,
                "precision": 0.3,
                "coverage": 0.1,
                "empty_pred_mask": 0,
                "hit": 1.0,
                "pixel_auprc": auprc + 0.01 * index,
                "method": method,
                "seed": seed,
                "area_fraction": 0.05,
                "k4_included": 1,
                "road_morf": road + 0.01 * index,
                "road_lerf": 0.1,
                "deletion_auc": deletion + 0.01 * index,
                "insertion_auc": 0.7,
            }
            if patients is not None:
                row["patient_id"] = patients[index]
            if split is not None:
                row["split"] = split
            rows.append(row)
    return rows


def _write_csv(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _write_outputs(tmp_path: Path, omit_hirescam_seed=None) -> None:
    """Write every prediction and XAI CSV the plans name (after locking)."""
    baseline = tmp_path / "predictions" / "baseline"
    cohorts = {
        "holdout": _prediction_rows(IMAGE_IDS, IMAGE_LABELS, PROBS_A),
        "vindr_wide": _prediction_rows(
            WIDE_IDS,
            WIDE_LABELS,
            WIDE_PROBS_A,
            split=WIDE_SPLITS,
            label_any=WIDE_LABEL_ANY,
        ),
        "chexlocalize": _prediction_rows(
            CHEX_IDS,
            CHEX_LABELS,
            CHEX_PROBS_A,
            split="val",
            patients=[image_id.split("_")[0] for image_id in CHEX_IDS],
        ),
    }
    for cohort, rows in cohorts.items():
        _write_csv(baseline / "{}pred_densenet_512_ids.csv".format(cohort), rows)

    for seed in SEEDS:
        run_id = "fd_{}_seed{}".format(WINNER, seed)
        fd_dir = tmp_path / "predictions" / run_id
        fd_cohorts = {
            "holdout": _prediction_rows(IMAGE_IDS, IMAGE_LABELS, PROBS_B),
            "vindr_wide": _prediction_rows(
                WIDE_IDS,
                WIDE_LABELS,
                WIDE_PROBS_B,
                split=WIDE_SPLITS,
                label_any=WIDE_LABEL_ANY,
            ),
            "chexlocalize": _prediction_rows(
                CHEX_IDS,
                CHEX_LABELS,
                CHEX_PROBS_B,
                split="val",
                patients=[image_id.split("_")[0] for image_id in CHEX_IDS],
            ),
        }
        for cohort, rows in fd_cohorts.items():
            _write_csv(fd_dir / "{}pred_{}_512_ids.csv".format(cohort, run_id), rows)

        seed_dir = tmp_path / "xai_final" / "seed_{}".format(seed)
        chex_patients = [image_id.split("_")[0] for image_id in CHEX_XAI_IDS]
        for method in ("g0", "l", "hirescam"):
            if method == "hirescam" and seed == omit_hirescam_seed:
                continue
            _write_csv(
                seed_dir / "ptx498_{}.csv".format(method),
                _saliency_rows(PTX498_IDS, seed, method),
            )
            _write_csv(
                seed_dir / "chexlocalize_{}.csv".format(method),
                _saliency_rows(CHEX_XAI_IDS, seed, method, patients=chex_patients, split="val"),
            )


def test_locked_plans_run_in_stage2_analysis_after_the_outputs_exist(tmp_path):
    built = _build(tmp_path)
    main_plan = Path(built["paths"]["plan"])
    h_plan = Path(built["paths"]["plan_h"])
    analysis.lock_plan(main_plan)
    analysis.lock_plan(h_plan)

    # Outputs only now, after both plans are locked.
    _write_outputs(tmp_path)

    main_out = tmp_path / "analysis" / "main"
    result = analysis.run_plan(main_plan, main_out)
    assert set(result["outputs"]) == set(CLASSIFICATION_FAMILIES) | set(LOCALIZATION_FAMILIES)
    for family in result["outputs"]:
        assert (main_out / "{}.csv".format(family)).is_file()

    e1 = pd.read_csv(main_out / "e1_classification.csv")
    assert len(e1) == len(SEEDS)
    assert set(e1["uncertainty_unit"]) == {"image"}

    # E2 is the `split == "test"` view of the SAME wide files E2-wide reads; the
    # filtered and unfiltered estimates differ, so this proves the filter ran on both
    # sides instead of the comparison quietly using all wide rows.
    e2 = pd.read_csv(main_out / "e2_official_test_subset.csv")
    assert len(e2) == len(SEEDS)
    assert set(e2["n"]) == {WIDE_TEST_ROWS}
    assert e2["estimate"].tolist() == pytest.approx([1.0 / 3.0] * len(SEEDS))

    wide = pd.read_csv(main_out / "e2_main.csv")
    assert set(wide["n"]) == {len(WIDE_IDS)}
    assert wide["estimate"].tolist() == pytest.approx([19.0 / 72.0] * len(SEEDS))

    sensitivity = pd.read_csv(main_out / "e2_label_any.csv")
    assert set(sensitivity["n"]) == {len(WIDE_IDS)}
    assert sensitivity["estimate"].tolist() == pytest.approx([5.0 / 36.0] * len(SEEDS))

    e4 = pd.read_csv(main_out / "e4_classification.csv")
    assert set(e4["uncertainty_unit"]) == {"patient"}
    assert set(e4["n_patients"]) == {7}
    assert set(e4["n_images"]) == {len(CHEX_IDS)}

    ptx = pd.read_csv(main_out / "ptx498_l_vs_g0_auprc.csv")
    assert set(ptx["p_method"]) == {"approx"}
    assert (ptx["estimate"] > 0).all()

    chex = pd.read_csv(main_out / "chexlocalize_l_vs_g0_auprc.csv")
    assert set(chex["p_method"]) == {"permutation"}
    assert set(chex["n_patients"]) == {3}

    h_out = tmp_path / "analysis" / "h"
    h_result = analysis.run_plan(h_plan, h_out)
    assert set(h_result["outputs"]) == set(FAITHFULNESS_FAMILIES)
    faithfulness = pd.read_csv(h_out / "ptx498_h_vs_g0_faithfulness.csv")
    assert set(faithfulness["p_method"]) == {"approx"}
    assert set(faithfulness["endpoint_class"]) == {"faithfulness"}
    assert len(faithfulness) == len(SEEDS) * 2


def test_a_seed_without_hirescam_blocks_only_the_faithfulness_plan(tmp_path):
    built = _build(tmp_path)
    main_plan = Path(built["paths"]["plan"])
    h_plan = Path(built["paths"]["plan_h"])
    analysis.lock_plan(main_plan)
    analysis.lock_plan(h_plan)
    _write_outputs(tmp_path, omit_hirescam_seed=11)

    main_out = tmp_path / "analysis" / "main"
    analysis.run_plan(main_plan, main_out)  # classification + localization still run
    assert (main_out / "e1_classification.csv").is_file()

    h_out = tmp_path / "analysis" / "h"
    with pytest.raises(RuntimeError, match="not found"):
        analysis.run_plan(h_plan, h_out)
    assert not h_out.exists() or not any(h_out.glob("*.csv"))


# ------------------------------------------------------------------------ seeds.py


def _seed_files(tmp_path: Path):
    baseline = _write_csv(
        tmp_path / "baseline.csv",
        _prediction_rows(SEED_IDS, SEED_LABELS, SEED_BASELINE_PROBS),
    )
    fd_csv = _write_csv(
        tmp_path / "seed11.csv",
        _prediction_rows(SEED_IDS, SEED_LABELS, SEED_EQUAL_PROBS),  # AUROC 1.0, delta 0
    )
    return baseline, fd_csv


def test_seed_summary_matches_hand_computed_auc_and_delta(tmp_path):
    baseline, fd_csv = _seed_files(tmp_path)
    summary = summarize(baseline, fd_csv, n_bootstrap=500, seed=42, fd_seed=11)

    assert summary["seed"] == 11
    assert summary["auroc_baseline"] == pytest.approx(1.0)
    assert summary["auroc_fd"] == pytest.approx(1.0)
    assert summary["delta_auc"] == pytest.approx(0.0)
    assert summary["n"] == 4
    assert summary["n_pos"] == 2 and summary["n_neg"] == 2

    ci = summary["delta_auc_ci"]
    assert ci[0] <= 0.0 <= ci[1]
    assert 0 < summary["bootstrap"]["n_used"] <= 500
    assert summary["descriptive_only"] is True
    # No seed averaging: a single seed has no mean/SD across seeds and no seed list.
    for absent in ("p_value", "p_values", "mean_delta", "sd_delta", "per_seed", "seeds"):
        assert absent not in summary


def test_seed_summary_reports_fd_minus_b_direction(tmp_path):
    baseline, _fd_csv = _seed_files(tmp_path)
    low = _write_csv(
        tmp_path / "seed_low.csv",
        _prediction_rows(SEED_IDS, SEED_LABELS, SEED_LOW_PROBS),  # AUROC 0.0
    )
    summary = summarize(baseline, low, n_bootstrap=200, seed=42, fd_seed=11)

    assert summary["auroc_baseline"] == pytest.approx(1.0)
    assert summary["auroc_fd"] == pytest.approx(0.0)
    # The registered direction is FD - B, so a worse FD seed gives -1, not +1.
    assert summary["delta_auc"] == pytest.approx(-1.0)
    # Every two-class resample has FD AUROC 0 and B AUROC 1.
    assert summary["delta_auc_ci"] == pytest.approx([-1.0, -1.0])


def test_seed_summary_pairs_by_image_and_honours_the_label_column(tmp_path):
    baseline = _write_csv(
        tmp_path / "baseline.csv",
        _prediction_rows(IMAGE_IDS, IMAGE_LABELS, PROBS_A, label_any=IMAGE_LABEL_ANY),
    )
    # Reversed row order, and `label_any` differs from `label` on img-03: pairing must
    # happen by image_id on the registered label column, never by row position or by the
    # generic `label` column.
    seed_csv = _write_csv(
        tmp_path / "seed.csv",
        _prediction_rows(
            list(reversed(IMAGE_IDS)),
            list(reversed(IMAGE_LABELS)),
            list(reversed(PROBS_A)),
            label_any=list(reversed(IMAGE_LABEL_ANY)),
        ),
    )
    summary = summarize(
        baseline, seed_csv, label_column="label_any", n_bootstrap=50, fd_seed=11
    )
    assert summary["delta_auc"] == pytest.approx(0.0)

    # A real label disagreement on the registered column must still be refused.
    bad = _write_csv(
        tmp_path / "bad.csv",
        _prediction_rows(IMAGE_IDS, IMAGE_LABELS, PROBS_A, label_any=[0, 0, 0, 0]),
    )
    with pytest.raises(ValueError, match="disagrees"):
        summarize(baseline, bad, label_column="label_any", n_bootstrap=50)


def test_seed_summary_rejects_unpaired_or_single_class_inputs(tmp_path):
    baseline, _fd_csv = _seed_files(tmp_path)
    subset = _write_csv(
        tmp_path / "short.csv",
        _prediction_rows(IMAGE_IDS[:3], IMAGE_LABELS[:3], PROBS_A[:3]),
    )
    with pytest.raises(ValueError):
        summarize(baseline, subset)

    single_class = _write_csv(
        tmp_path / "single.csv",
        _prediction_rows(["a", "b"], [1, 1], [0.2, 0.8]),
    )
    with pytest.raises(ValueError):
        summarize(single_class, single_class)
