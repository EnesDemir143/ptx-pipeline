"""V5 (part 2): single-seed summary and the pre-registered stage-2 analysis plans.

The plans are written from naming rules alone — the prediction and XAI directories do
not exist yet — then locked and run by stage 2 after synthetic CSVs with the real
schemas are written, which is the order the protocol requires (plan first, outputs
second).

The XAI plan follows the A1/A2 gate scheme: the H and L arms are separate and each gate
is its own family at the fixed one-sided ``alpha = 0.025``; secondary metric families
use Holm; mIoU/Dice are in no gate. Margins come from the locked ``xai.yaml`` and the
builder fails closed while any is pending.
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
L_OPTION = "features.norm5"
BOOTSTRAP_N_TEST = 30
GATE_BOOTSTRAP_N = 10000
PLAN_THRESHOLD = 0.5
MARGINS = {"delta_F": 0.01, "eps_F": 0.01, "eps_AUPRC": 0.01, "delta_L": 0.01}

CLASSIFICATION_FAMILIES = (
    "e1_classification",
    "e2_official_test_subset",
    "e2_main",
    "e2_label_any",
    "e4_classification",
)
L_ARM_FAMILIES = (
    "ptx498_l_vs_g0_auprc",
    "ptx498_l_vs_mean_mask_auprc",
    "ptx498_l_vs_g0_faithfulness",
    "chexlocalize_l_vs_g0_auprc",
)
SECONDARY_FAMILY = "xai_secondary"
H_ARM_FAMILIES = (
    "ptx498_h_vs_g0_auprc",
    "ptx498_h_vs_mean_mask_auprc",
    "ptx498_h_vs_g0_faithfulness",
    "chexlocalize_h_vs_g0_faithfulness",
)
H_GATE_FAMILIES = H_ARM_FAMILIES[:3]
L_GATE_FAMILIES = L_ARM_FAMILIES[:3]
MAIN_FAMILIES = (
    set(CLASSIFICATION_FAMILIES) | set(L_ARM_FAMILIES) | {SECONDARY_FAMILY}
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


def _write_locked_xai(
    tmp_path: Path,
    l_option: str = L_OPTION,
    margins: dict = MARGINS,
) -> Path:
    payload = yaml.safe_load((REPO_CONFIGS / "xai.yaml").read_text(encoding="utf-8"))
    payload["status"] = "approved"
    payload["thresholds"] = THRESHOLDS
    payload["selected"] = {
        "l_option": l_option,
        "geometry": "full_extent",
    }
    payload["margins"] = dict(margins) if margins is not None else None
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


def _gate(plan: dict, family: str) -> dict:
    return _family_map(plan)[family]["comparisons"][0]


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
    assert set(main_families) == MAIN_FAMILIES
    assert set(h_families) == set(H_ARM_FAMILIES)
    assert all(family.get("optional_arm") is True for family in h_families.values())
    assert all("optional_arm" not in family for family in main_families.values())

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

    # L arm: pixel-AUPRC is higher-is-better, so a = G0 and b = L.
    l_loc = _gate(main_plan, "ptx498_l_vs_g0_auprc")
    assert l_loc["kind"] == "saliency_gate"
    assert l_loc["inputs"]["a"] == str(
        (tmp_path / "xai_final" / "seed_11" / "ptx498_g0.csv").resolve()
    )
    assert l_loc["inputs"]["b"] == str(
        (tmp_path / "xai_final" / "seed_11" / "ptx498_l.csv").resolve()
    )
    assert l_loc["inputs"]["threshold"] == {
        "column": "threshold",
        "value": PLAN_THRESHOLD,
    }
    assert l_loc["gate"] == {"direction": "superiority", "margin": MARGINS["delta_L"]}
    assert l_loc["alpha"] == 0.025
    assert l_loc["bootstrap"] == {"n": GATE_BOOTSTRAP_N, "seed": 42}
    assert "p_method" not in l_loc and "zero_method" not in l_loc

    # B gate: pixel-AUPRC against the image-independent mean_mask map.
    l_b = _gate(main_plan, "ptx498_l_vs_mean_mask_auprc")
    assert l_b["inputs"]["a"].endswith("ptx498_mean_mask.csv")
    assert l_b["inputs"]["b"].endswith("ptx498_l.csv")
    assert l_b["gate"] == {"direction": "superiority", "margin": 0.0}

    # L faithfulness: ROAD-MoRF is lower-is-better, so a = L and b = G0.
    l_faith = _gate(main_plan, "ptx498_l_vs_g0_faithfulness")
    assert l_faith["inputs"]["metric_column"] == "road_morf"
    assert l_faith["inputs"]["a"].endswith("ptx498_l.csv")
    assert l_faith["inputs"]["b"].endswith("ptx498_g0.csv")
    assert l_faith["gate"] == {
        "direction": "non_inferiority",
        "margin": -MARGINS["eps_F"],
    }

    # E4-XAI is descriptive: CI-only, so no p-method/zero rule is registered at all.
    chex_l = _family_map(main_plan)["chexlocalize_l_vs_g0_auprc"]["comparisons"][0]
    assert chex_l["kind"] == "saliency_paired"
    assert chex_l["uncertainty_unit"] == "patient"
    assert chex_l["inputs"]["patient_manifest"].endswith("chexlocalize_xai.csv")
    assert "p_method" not in chex_l and "zero_method" not in chex_l
    assert "gate" not in chex_l

    # H arm: ROAD-MoRF superiority (delta_F); localization non-inferiority.
    h_faith = _gate(h_plan, "ptx498_h_vs_g0_faithfulness")
    assert h_faith["kind"] == "saliency_gate"
    assert h_faith["inputs"]["metric_column"] == "road_morf"
    assert h_faith["inputs"]["a"].endswith("ptx498_hirescam.csv")
    assert h_faith["inputs"]["b"].endswith("ptx498_g0.csv")
    assert h_faith["gate"] == {
        "direction": "superiority",
        "margin": MARGINS["delta_F"],
    }
    h_loc = _gate(h_plan, "ptx498_h_vs_g0_auprc")
    assert h_loc["gate"] == {
        "direction": "non_inferiority",
        "margin": -MARGINS["eps_AUPRC"],
    }
    h_b = _gate(h_plan, "ptx498_h_vs_mean_mask_auprc")
    assert h_b["inputs"]["a"].endswith("ptx498_mean_mask.csv")
    assert h_b["inputs"]["b"].endswith("ptx498_hirescam.csv")

    # Arm labels and the B1 status every H comparison requires.
    summary_json = str(
        (tmp_path / "xai_final" / "seed_11" / "summary.json").resolve()
    )
    expected_requires = [
        {"file": summary_json, "key": "h_identity", "pass": ["ok"]},
        {
            "file": summary_json,
            "key": "cohorts.ptx498.divergence.status",
            "pass": ["uygulanabilir"],
            "not_applicable": ["uygulanamaz"],
        },
    ]
    for name in L_GATE_FAMILIES:
        gate = _gate(main_plan, name)
        assert gate["arm"] == "L" and "requires" not in gate
    for name in H_GATE_FAMILIES:
        gate = _gate(h_plan, name)
        assert gate["arm"] == "H"
        assert gate["requires"] == expected_requires
    # E4-XAI is descriptive: its H comparison must not read the E3 (PTX-498) divergence
    # verdict, and no divergence value may condition it. Its only `requires` item is the
    # identity check; its own CheXlocalize divergence status stays a reported fact in
    # summary.json (`cohorts.chexlocalize.divergence`), not a pass/fail condition.
    expected_descriptive_requires = [
        {"file": summary_json, "key": "h_identity", "pass": ["ok"]}
    ]
    for comparison in h_families["chexlocalize_h_vs_g0_faithfulness"]["comparisons"]:
        assert comparison["requires"] == expected_descriptive_requires
        assert "p_method" not in comparison and "zero_method" not in comparison

    # The XAI secondary metrics are ONE pre-registered Holm family (L and H members).
    secondary = main_families[SECONDARY_FAMILY]
    assert secondary["endpoint_class"] == "xai_secondary"
    assert secondary["correction"] == "holm" and secondary["alpha"] == 0.05
    members = {item["id"]: item for item in secondary["comparisons"]}
    assert len(members) == 8
    for arm_name, csv_name in (("l", "ptx498_l.csv"), ("h", "ptx498_hirescam.csv")):
        for metric, p_method, method_is_b in (
            ("hit", "mcnemar_exact", True),
            ("insertion_auc", "approx", True),
            ("deletion_auc", "approx", False),
            ("road_lerf", "approx", True),
        ):
            member = members["xai_secondary_{}_{}_seed11".format(arm_name, metric)]
            assert member["kind"] == "saliency_paired"
            assert member["uncertainty_unit"] == "image"
            assert member["p_method"] == p_method
            assert member["inputs"]["metric_column"] == metric
            method_side, g0_side = ("b", "a") if method_is_b else ("a", "b")
            assert member["inputs"][method_side].endswith(csv_name)
            assert member["inputs"][g0_side].endswith("ptx498_g0.csv")
            if arm_name == "h":
                assert member["optional_arm"] is True
                assert member["requires"] == expected_requires
            else:
                assert "requires" not in member and "optional_arm" not in member

    # mIoU/Dice never enter a gate (A7).
    for plan in (main_plan, h_plan):
        metrics = {
            comparison["inputs"].get("metric_column")
            for family in plan["families"]
            for comparison in family["comparisons"]
        }
        assert not ({"miou", "dice", "iou", "miou_3"} & metrics)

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
            gate = all(
                comparison["kind"] == "saliency_gate"
                for comparison in family["comparisons"]
            )
            expected = (
                {"n": GATE_BOOTSTRAP_N, "seed": 42}
                if gate
                else {"n": BOOTSTRAP_N_TEST, "seed": 42}
            )
            for comparison in family["comparisons"]:
                assert comparison["bootstrap"] == expected, family["name"]


def test_gate_families_and_secondary_corrections(tmp_path):
    built = _build(tmp_path)
    for key in ("plan", "plan_h"):
        plan = json.loads(Path(built["paths"][key]).read_text(encoding="utf-8"))
        for family in plan["families"]:
            if family["endpoint_class"] == "classification":
                assert family["correction"] == "holm"
                assert family["alpha"] == 0.05
                continue
            kinds = {comparison["kind"] for comparison in family["comparisons"]}
            if kinds == {"saliency_gate"}:
                # A gate family is never corrected; its `reject` repeats the decision.
                assert family["correction"] == "bh"
                assert family["alpha"] == 0.025
                for comparison in family["comparisons"]:
                    assert comparison["uncertainty_unit"] == "image"
                    assert comparison["alpha"] == 0.025
                    assert comparison["bootstrap"]["n"] == GATE_BOOTSTRAP_N
                    assert comparison["arm"] in ("H", "L")
                    assert "gate" in comparison
                    assert "p_method" not in comparison
                    assert "zero_method" not in comparison
            else:
                assert kinds == {"saliency_paired"}, family["name"]
                assert family["correction"] == "holm"
                assert family["alpha"] == 0.05
                for comparison in family["comparisons"]:
                    assert "gate" not in comparison and "arm" not in comparison
                    if comparison["uncertainty_unit"] == "patient":
                        # E4-XAI is CI-only: no p-method, so no p-value to correct.
                        assert "p_method" not in comparison
                        assert "zero_method" not in comparison
                    else:
                        assert family["name"] == SECONDARY_FAMILY
                        assert comparison["p_method"] in ("approx", "mcnemar_exact")


def test_plan_fails_closed_while_a_gate_margin_is_pending(tmp_path):
    fd_plan = _write_locked_fd_plan(tmp_path)

    # Entire margins block still null.
    null_margins = _write_locked_xai(tmp_path / "null", margins=None)
    with pytest.raises(ValueError, match="margins"):
        build_final_plan(
            tmp_path / "b",
            tmp_path / "p",
            tmp_path / "x",
            SEEDS,
            tmp_path / "null.json",
            plan_path=fd_plan,
            xai_config=null_margins,
        )
    assert not (tmp_path / "null.json").exists()

    # One margin still pending: no numeric value may be invented.
    partial = dict(MARGINS)
    partial["eps_AUPRC"] = None
    partial_margins = _write_locked_xai(tmp_path / "partial", margins=partial)
    with pytest.raises(ValueError, match="eps_AUPRC"):
        build_final_plan(
            tmp_path / "b",
            tmp_path / "p",
            tmp_path / "x",
            SEEDS,
            tmp_path / "partial.json",
            plan_path=fd_plan,
            xai_config=partial_margins,
        )
    assert not (tmp_path / "partial.json").exists()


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
    assert set(main_families) == MAIN_FAMILIES
    for name, family in main_families.items():
        if name == SECONDARY_FAMILY:
            # One Holm family: hit, insertion, deletion and ROAD-LeRF for L and for H.
            assert len(family["comparisons"]) == 8
            continue
        assert len(family["comparisons"]) == 1, name
        assert family["comparisons"][0]["id"].endswith("seed11"), name

    h_map = _family_map(h_plan)
    assert set(h_map) == set(H_ARM_FAMILIES)
    for name in (
        "ptx498_h_vs_g0_auprc",
        "ptx498_h_vs_mean_mask_auprc",
        "ptx498_h_vs_g0_faithfulness",
    ):
        ids = {item["id"] for item in h_map[name]["comparisons"]}
        assert ids == {"{}_seed11".format(name)}, name
    chex_ids = {
        item["id"] for item in h_map["chexlocalize_h_vs_g0_faithfulness"]["comparisons"]
    }
    assert chex_ids == {
        "chexlocalize_h_vs_g0_faithfulness_road_morf_seed11",
        "chexlocalize_h_vs_g0_faithfulness_deletion_auc_seed11",
    }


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
        # Secondary (non-gate) families use Holm; BH is not used.
        assert family["correction"] == "holm"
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
    pixel-AUPRC gates and faithfulness comparisons, and its prediction CSV is not
    registered at all.
    """
    built = _build(tmp_path)
    plan = json.loads(Path(built["paths"]["plan"]).read_text(encoding="utf-8"))
    for family in plan["families"]:
        if not family["name"].startswith("ptx498_"):
            continue
        assert family["endpoint_class"] in {"localization", "faithfulness"}, family["name"]
        for comparison in family["comparisons"]:
            assert comparison["kind"] in {"saliency_gate", "saliency_paired"}
            assert comparison["inputs"]["metric_column"] in {"pixel_auprc", "road_morf"}
    # `predict.py` writes `ptx498pred_<run_id>_512_ids.csv`, but no plan family may
    # claim to consume it while stage 2 has no sensitivity comparison to run.
    assert "ptx498pred_" not in json.dumps(plan)
    secondary_metrics = {
        item["inputs"]["metric_column"]
        for item in _family_map(plan)[SECONDARY_FAMILY]["comparisons"]
    }
    assert secondary_metrics == {"hit", "insertion_auc", "deletion_auc", "road_lerf"}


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
            # (pixel-AUPRC, ROAD-MoRF, deletion AUC, ROAD-LeRF, insertion AUC)
            "g0": (0.30, 0.20, 0.30, 0.10, 0.70),
            "l": (0.40, 0.30, 0.40, 0.12, 0.75),
            "hirescam": (0.32, 0.10, 0.20, 0.11, 0.72),
            "mean_mask": (0.25, 0.25, 0.35, 0.00, 0.50),
        }
        # Per-image 0/1 hit indicators, discordant with G0 on some images.
        hits = {
            "g0": [1.0, 1.0, 0.0, 0.0],
            "l": [1.0, 1.0, 1.0, 0.0],
            "hirescam": [1.0, 0.0, 1.0, 0.0],
            "mean_mask": [0.0, 0.0, 0.0, 0.0],
        }
        auprc, road, deletion, lerf, insertion = offsets[method]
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
                "hit": hits[method][index],
                "pixel_auprc": auprc + 0.01 * index,
                "method": method,
                "seed": seed,
                "area_fraction": 0.05,
                "k4_included": 1,
                "road_morf": road + 0.01 * index,
                "road_lerf": lerf + 0.01 * index,
                "deletion_auc": deletion + 0.01 * index,
                "insertion_auc": insertion + 0.01 * index,
                "dice": 0.4,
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


def _summary(identity="ok", status="uygulanabilir"):
    """The final run's per-seed ``summary.json`` fields the H gating reads (B1)."""
    return {
        "h_identity": identity,
        "cohorts": {
            "ptx498": {"divergence": {"status": status}},
            "chexlocalize": {"divergence": {"status": status}},
        },
    }


def _write_outputs(tmp_path: Path, omit_hirescam_seed=None, summary=None) -> None:
    """Write every prediction and XAI CSV the plans name (after locking).

    ``summary`` is the per-seed ``summary.json`` payload (default: identity ok and
    divergence applicable); ``False`` writes no summary file at all.
    """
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
        for method in ("g0", "l", "hirescam", "mean_mask"):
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
        if summary is not False:
            (seed_dir / "summary.json").write_text(
                json.dumps(_summary() if summary is None else summary),
                encoding="utf-8",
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
    assert set(result["outputs"]) == MAIN_FAMILIES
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

    # L arm: localization superiority, B gate and ROAD-MoRF non-inferiority.
    l_loc = pd.read_csv(main_out / "ptx498_l_vs_g0_auprc.csv")
    assert l_loc["p_gate"].notna().all()
    assert set(l_loc["direction"]) == {"superiority"}
    assert l_loc["margin"].iloc[0] == pytest.approx(MARGINS["delta_L"])
    assert l_loc["alpha"].iloc[0] == pytest.approx(0.025)
    assert l_loc["B"].iloc[0] == GATE_BOOTSTRAP_N
    assert set(l_loc["decision"]) == {"pass"}
    assert (l_loc["estimate"] > 0).all()
    assert l_loc["p_method"].isna().all()

    l_b = pd.read_csv(main_out / "ptx498_l_vs_mean_mask_auprc.csv")
    assert l_b["margin"].iloc[0] == pytest.approx(0.0)
    assert set(l_b["decision"]) == {"pass"}

    # ROAD-MoRF is lower-is-better: the synthetic L map is less faithful, so the
    # non-inferiority gate fails (the registered negative margin is still recorded).
    l_faith = pd.read_csv(main_out / "ptx498_l_vs_g0_faithfulness.csv")
    assert set(l_faith["direction"]) == {"non_inferiority"}
    assert l_faith["margin"].iloc[0] == pytest.approx(-MARGINS["eps_F"])
    assert set(l_faith["decision"]) == {"fail"}

    # E4-XAI is descriptive: CI-only, so no p-value, no correction and no reject.
    chex = pd.read_csv(main_out / "chexlocalize_l_vs_g0_auprc.csv")
    assert chex["p_method"].isna().all()
    assert chex["p_raw"].isna().all() and chex["p_adjusted"].isna().all()
    assert set(chex["correction_applied"]) == {"none"}
    assert chex["reject"].isna().all()
    assert (chex["estimate"] > 0).all()
    assert chex["ci_low"].notna().all() and chex["ci_high"].notna().all()
    assert set(chex["n_patients"]) == {3}

    # ONE Holm family over the eight secondary comparisons (L and H members).
    secondary = pd.read_csv(main_out / "xai_secondary.csv")
    assert len(secondary) == 8 and set(secondary["status"]) == {"tested"}
    assert set(secondary["endpoint_class"]) == {"localization", "faithfulness"}
    _, expected_adjusted = analysis.holm(secondary["p_raw"].tolist(), 0.05)
    assert secondary["p_adjusted"].tolist() == pytest.approx(expected_adjusted)
    assert set(secondary["correction_applied"]) == {"holm"}

    # L arm: the ROAD-MoRF gate fails, so the arm fails; p_arm is the largest gate p.
    main_arms = json.loads((main_out / "arms.json").read_text(encoding="utf-8"))
    (l_arm,) = main_arms["arms"]
    assert main_arms["correction_between_arms"] == "none"
    assert l_arm["arm"] == "L" and l_arm["n_gates"] == 3 and l_arm["n_tested"] == 3
    assert l_arm["status"] == "tested" and l_arm["decision"] == "fail"
    assert l_arm["p_arm"] == pytest.approx(max(g["p_gate"] for g in l_arm["gates"]))
    assert l_arm["alpha"] == 0.025
    assert l_arm["conditional_on_s"] is True and l_arm["s_gate"]["registered"] is False

    h_out = tmp_path / "analysis" / "h"
    h_result = analysis.run_plan(h_plan, h_out)
    assert set(h_result["outputs"]) == set(H_ARM_FAMILIES)
    faith = pd.read_csv(h_out / "ptx498_h_vs_g0_faithfulness.csv")
    assert set(faith["endpoint_class"]) == {"faithfulness"}
    assert set(faith["direction"]) == {"superiority"}
    assert faith["margin"].iloc[0] == pytest.approx(MARGINS["delta_F"])
    assert set(faith["decision"]) == {"pass"}
    assert faith["p_method"].isna().all()
    assert set(faith["correction_applied"]) == {"none"}

    h_loc = pd.read_csv(h_out / "ptx498_h_vs_g0_auprc.csv")
    assert h_loc["margin"].iloc[0] == pytest.approx(-MARGINS["eps_AUPRC"])
    assert set(h_loc["decision"]) == {"pass"}

    chex_h = pd.read_csv(h_out / "chexlocalize_h_vs_g0_faithfulness.csv")
    assert chex_h["p_raw"].isna().all() and chex_h["reject"].isna().all()
    assert set(chex_h["status"]) == {"tested"}
    assert set(chex_h["correction_applied"]) == {"none"}

    # H arm: all three gates passed -> the arm passes at p_arm = the largest gate p.
    h_arms = json.loads((h_out / "arms.json").read_text(encoding="utf-8"))["arms"]
    (h_arm,) = h_arms
    assert h_arm["arm"] == "H" and h_arm["n_gates"] == 3
    assert h_arm["status"] == "tested" and h_arm["decision"] == "pass"
    assert h_arm["p_arm"] == pytest.approx(max(g["p_gate"] for g in h_arm["gates"]))
    assert h_arm["p_arm"] <= h_arm["alpha"] == 0.025


def test_a_seed_without_hirescam_records_h_arm_not_tested(tmp_path):
    built = _build(tmp_path)
    main_plan = Path(built["paths"]["plan"])
    h_plan = Path(built["paths"]["plan_h"])
    analysis.lock_plan(main_plan)
    analysis.lock_plan(h_plan)
    _write_outputs(tmp_path, omit_hirescam_seed=11)

    # The L arm and classification still run: the missing H maps cannot block them.
    main_out = tmp_path / "analysis" / "main"
    analysis.run_plan(main_plan, main_out)
    assert (main_out / "e1_classification.csv").is_file()
    assert (main_out / "ptx498_l_vs_g0_auprc.csv").is_file()

    # The optional H arm does not raise; every family is recorded "not_tested".
    h_out = tmp_path / "analysis" / "h"
    result = analysis.run_plan(h_plan, h_out)
    assert set(result["outputs"]) == set(H_ARM_FAMILIES)
    for family in H_ARM_FAMILIES:
        frame = pd.read_csv(h_out / "{}.csv".format(family))
        assert set(frame["status"]) == {"not_tested"}, family
        assert frame["decision"].isna().all(), family
        assert frame["p_gate"].isna().all(), family
        assert set(frame["correction_applied"]) == {"none"}, family
    arm = json.loads((h_out / "arms.json").read_text(encoding="utf-8"))["arms"][0]
    assert arm["status"] == "not_tested" and arm["decision"] is None
    l_arm = json.loads((main_out / "arms.json").read_text(encoding="utf-8"))["arms"][0]
    assert l_arm["arm"] == "L" and l_arm["status"] == "tested"


@pytest.mark.parametrize(
    "summary, e3_status, e4_status",
    [
        # f lower bound 0 on E3: the E3 H gates are "uygulanamaz" (kept apart from "not
        # tested"), but the descriptive E4-XAI H comparison is still produced because it
        # never reads the E3 divergence verdict.
        (_summary("ok", "uygulanamaz"), "not_applicable", "tested"),
        # Failed identity: the HiResCAM CSVs exist, but no H score may be presented
        # anywhere, E4 included (the identity check is E4's only condition).
        (_summary("not_tested", "sınanmadı"), "not_tested", "not_tested"),
        # No status file at all fails closed.
        (False, "not_tested", "not_tested"),
    ],
)
def test_h_arm_needs_identity_and_divergence_status_even_with_h_csvs(
    tmp_path, summary, e3_status, e4_status
):
    built = _build(tmp_path)
    main_plan = Path(built["paths"]["plan"])
    h_plan = Path(built["paths"]["plan_h"])
    analysis.lock_plan(main_plan)
    analysis.lock_plan(h_plan)
    _write_outputs(tmp_path, summary=summary)
    assert (tmp_path / "xai_final" / "seed_11" / "ptx498_hirescam.csv").is_file()

    main_out = tmp_path / "analysis" / "main"
    analysis.run_plan(main_plan, main_out)
    h_out = tmp_path / "analysis" / "h"
    analysis.run_plan(h_plan, h_out)

    for family in H_GATE_FAMILIES:
        frame = pd.read_csv(h_out / "{}.csv".format(family))
        assert set(frame["status"]) == {e3_status}, family
        assert frame["p_raw"].isna().all() and frame["reject"].isna().all(), family
        assert frame["decision"].isna().all() and frame["p_gate"].isna().all()
    # E4-XAI is descriptive and gated only by the identity check; its own divergence
    # status is reported in summary.json and is never a pass/fail condition here.
    chex_h = pd.read_csv(h_out / "chexlocalize_h_vs_g0_faithfulness.csv")
    assert set(chex_h["status"]) == {e4_status}
    assert chex_h["p_raw"].isna().all() and chex_h["p_adjusted"].isna().all()
    assert set(chex_h["correction_applied"]) == {"none"}
    assert chex_h["reject"].isna().all()
    (h_arm,) = json.loads((h_out / "arms.json").read_text(encoding="utf-8"))["arms"]
    assert h_arm["status"] == e3_status
    assert h_arm["decision"] is None and h_arm["p_arm"] is None

    # The L arm is unaffected: same alpha, tested.
    (l_arm,) = json.loads((main_out / "arms.json").read_text(encoding="utf-8"))["arms"]
    assert l_arm["status"] == "tested" and l_arm["alpha"] == 0.025

    # The secondary Holm family keeps its registered size (8): the four H members
    # enter the correction with p = 1, so the L members are adjusted for eight.
    secondary = pd.read_csv(main_out / "xai_secondary.csv")
    l_rows = secondary[secondary["comparison_id"].str.startswith("xai_secondary_l_")]
    h_rows = secondary[secondary["comparison_id"].str.startswith("xai_secondary_h_")]
    assert set(l_rows["status"]) == {"tested"} and len(l_rows) == 4
    assert set(h_rows["status"]) == {e3_status} and len(h_rows) == 4
    assert h_rows["p_adjusted"].isna().all()
    assert set(h_rows["correction_applied"]) == {"holm"}
    _, expected = analysis.holm(l_rows["p_raw"].tolist() + [1.0] * 4, 0.05)
    assert l_rows["p_adjusted"].tolist() == pytest.approx(expected[:4])


@pytest.mark.parametrize(
    "key, value",
    [
        ("delta_F", -0.01),
        ("eps_F", -1e-6),
        ("eps_AUPRC", float("nan")),
        ("delta_L", float("inf")),
        ("delta_L", float("-inf")),
    ],
)
def test_plan_rejects_negative_or_non_finite_margin_magnitudes(tmp_path, key, value):
    fd_plan = _write_locked_fd_plan(tmp_path)
    margins = dict(MARGINS)
    margins[key] = value
    xai_path = _write_locked_xai(tmp_path, margins=margins)
    with pytest.raises(ValueError, match="finite and >= 0") as error:
        build_final_plan(
            tmp_path / "b",
            tmp_path / "p",
            tmp_path / "x",
            SEEDS,
            tmp_path / "bad.json",
            plan_path=fd_plan,
            xai_config=xai_path,
        )
    # A negative delta would turn a superiority gate into a benefit-negative one.
    assert "margins.{}".format(key) in str(error.value)
    assert not (tmp_path / "bad.json").exists()
    assert not (tmp_path / "bad_h.json").exists()


def test_zero_margin_magnitudes_are_valid(tmp_path):
    fd_plan = _write_locked_fd_plan(tmp_path)
    xai_path = _write_locked_xai(tmp_path, margins={key: 0.0 for key in MARGINS})
    written = build_final_plan(
        tmp_path / "b",
        tmp_path / "p",
        tmp_path / "x",
        SEEDS,
        tmp_path / "zero.json",
        plan_path=fd_plan,
        xai_config=xai_path,
    )
    plan = json.loads(Path(written["plan"]).read_text(encoding="utf-8"))
    assert _gate(plan, "ptx498_l_vs_g0_auprc")["gate"]["margin"] == 0.0


def test_plan_refuses_when_the_h_status_summary_already_exists(tmp_path):
    fd_plan = _write_locked_fd_plan(tmp_path)
    xai_path = _write_locked_xai(tmp_path)
    summary = tmp_path / "xai_final" / "seed_11" / "summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps(_summary()), encoding="utf-8")
    with pytest.raises(ValueError, match="already exist"):
        build_final_plan(
            tmp_path / "predictions" / "baseline",
            tmp_path / "predictions",
            tmp_path / "xai_final",
            SEEDS,
            tmp_path / "analysis_plan.json",
            plan_path=fd_plan,
            xai_config=xai_path,
        )
    assert not (tmp_path / "analysis_plan.json").exists()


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
