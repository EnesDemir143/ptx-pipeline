"""V5 (part 1): OOF XAI pilot, the xai.yaml lock and the final-cohort XAI run.

Everything runs on synthetic 64 px data with randomly initialised DenseNet-121 nets,
two folds and one epoch (``pretrained=False`` forced by conftest). The winner used here
is D01, i.e. **no EMA**, because the EMA export is still being fixed on the model side;
the fold-checkpoint path is identical for an EMA winner.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

import pytorch_lightning as pl

from sharpness_matters.ptx.corrected.frozen import sha256_file

from ptx3.config import compose_recipe, load_candidate, load_common, recipe_sha256
from ptx3.lock import LockError, lock_file, require_locked
from ptx3.model.classifier import PTXClassifier
from ptx3.predict import init_exposure_log
from ptx3.train.cv import run_candidate_cv
from ptx3.xai.run_final import lock_xai, run_final_xai
from ptx3.xai.run_oof import run_oof_xai

REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
WINNER = "D01"
IMG_SIZE = 64
TRAINER = {
    "accelerator": "cpu",
    "devices": 1,
    "logger": False,
    "enable_progress_bar": False,
}
DEV_LABELS = (1, 0, 0, 0, 1, 0, 0, 0)


class _DevDataset(Dataset):
    """Eight 64 px images; img-00 (fold 0) and img-04 (fold 1) are positive."""

    def __init__(self, labels=DEV_LABELS, img_size=IMG_SIZE, seed=0, mask=False):
        generator = torch.Generator().manual_seed(seed)
        self.image_ids = ["img-{:02d}".format(index) for index in range(len(labels))]
        self.x = torch.rand(len(labels), 1, img_size, img_size, generator=generator)
        if mask:
            self.labels = {}
            for position, image_id in enumerate(self.image_ids):
                # One region per image: a fold-mean mask built from the wrong fold is
                # visibly different from the right one.
                ground_truth = np.zeros((img_size, img_size), dtype=np.float32)
                start = 4 + 2 * position
                ground_truth[start : start + 16, start : start + 20] = 1.0
                self.labels[image_id] = {
                    "label": int(labels[position]),
                    "mask": ground_truth,
                }
        else:
            self.labels = {
                image_id: int(label)
                for image_id, label in zip(self.image_ids, labels)
            }

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        entry = self.labels[image_id]
        item = {
            "data": self.x[index],
            "label": torch.tensor(
                int(entry["label"] if isinstance(entry, dict) else entry),
                dtype=torch.long,
            ),
            "pid": image_id,
            "image_id": image_id,
        }
        if isinstance(entry, dict):
            item["mask"] = torch.from_numpy(entry["mask"])
        return item


def _write_common(configs_dir: Path) -> Path:
    payload = yaml.safe_load((REPO_CONFIGS / "common.yaml").read_text(encoding="utf-8"))
    payload["status"] = "approved"
    payload["img_size"] = IMG_SIZE
    payload["cv"].update({"k_folds": 2, "max_epochs": 1, "patience": 5})
    payload["train"].update({"batch_size": 4, "num_workers": 0})
    path = configs_dir / "common.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _copy_candidate(configs_dir: Path, candidate_id: str = WINNER) -> Path:
    source = REPO_CONFIGS / "candidates" / "{}.yaml".format(candidate_id)
    target = configs_dir / "candidates" / "{}.yaml".format(candidate_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return target


def _fold_frame(dataset: _DevDataset) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": list(dataset.image_ids),
            "label": [int(dataset.labels[image_id]) for image_id in dataset.image_ids],
            "fold": [index // 4 for index in range(len(dataset))],
        }
    )


def _xai_values() -> dict:
    """The settings dict the pilot reads (a draft config until the pilot is read)."""
    return {
        "status": "draft",
        "thresholds": [0.5],
        "blur_sigmas_px": [2],
        "geometry": {"head_conv": "full_extent"},
        "l_candidates": {
            "densenet121": ["head_conv"],
            "efficientnet_b3": ["blocks.6"],
        },
        "road_percentiles": [50],
        "deletion": {"steps": 2, "baseline": "zero"},
        "sanity": {"ssim_grid": 8, "randomization": ["cascading"]},
        "identity_rtol": 1.0e-4,
        "bootstrap": {"n": 4, "seed": 0},
        "selected": None,
        "margins": None,
        "divergence_min_fraction": None,
        "area_tertiles": None,
    }


def _approved_values() -> dict:
    values = _xai_values()
    values["status"] = "approved"
    values["selected"] = {
        "l_option": "head_conv",
        "blur_sigma_px": 2.0,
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
    values["divergence_min_fraction"] = 0.5
    values["area_tertiles"] = [0.02, 0.06]
    return values


def _write_yaml(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


# --------------------------------------------------------------- shared CV artefacts


@pytest.fixture(scope="module")
def cv_run(tmp_path_factory):
    """One real 2-fold / 1-epoch CV run of D01 on the synthetic development split."""
    base = tmp_path_factory.mktemp("cv_run")
    configs_dir = base / "configs"
    common_path = _write_common(configs_dir)
    lock_file(common_path)
    candidate_path = _copy_candidate(configs_dir)
    logs_dir = base / "logs"
    init_exposure_log(logs_dir / "e1_exposure.jsonl")

    dataset = _DevDataset()
    frame = _fold_frame(dataset)
    manifest_path = base / "fold_manifest.csv"
    frame.to_csv(manifest_path, index=False)

    result = run_candidate_cv(
        candidate_path,
        common_path,
        out_root=base / "cv",
        logs_dir=logs_dir,
        datasets=(dataset, dataset),
        trainer_overrides=TRAINER,
        fold_manifest=frame,
        fold_manifest_path=manifest_path,
    )
    recipe = compose_recipe(load_common(common_path), load_candidate(candidate_path)).to_dict()
    return {
        "base": base,
        "cv_root": base / "cv",
        "record": result["record"],
        "record_path": Path(result["record_path"]),
        "recipe": recipe,
        "folds": {
            str(image_id): int(fold)
            for image_id, fold in zip(frame["image_id"], frame["fold"])
        },
    }


def _masked(positives=(0,)) -> _DevDataset:
    dataset = _DevDataset(mask=True)
    for index, image_id in enumerate(dataset.image_ids):
        dataset.labels[image_id]["label"] = 1 if index in positives else 0
    return dataset


# --------------------------------------------------------------------- OOF pilot


def test_oof_pilot_scores_each_positive_with_its_own_fold(cv_run, tmp_path):
    out_dir = tmp_path / "xai_oof"
    summary = run_oof_xai(
        cv_run["cv_root"],
        _xai_values(),
        out_dir=out_dir,
        winner=WINNER,
        dataset=_masked((0, 4)),
        folds=cv_run["folds"],
        faithfulness=True,
        device="cpu",
        n_pairs=2,
    )

    assert summary["winner"] == WINNER
    assert summary["n_positive_images"] == 2
    assert summary["n_folds"] == 2
    assert summary["thresholds"] == [0.5]
    assert summary["identity_all_ok"] is True

    localization = pd.read_csv(out_dir / "localization.csv")
    assert set(localization["image_id"]) == {"img-00", "img-04"}
    oof = pd.read_csv(
        cv_run["record_path"].parent / "oof_predictions.csv", dtype={"image_id": str}
    )
    oof_prob = oof.set_index("image_id")["prob"]
    for image_id, group in localization.groupby("image_id"):
        # every row is scored by that image's own validation fold model: the recorded
        # OOF probability is that fold model's output, so a wrong-fold model would fail
        assert set(group["fold"]) == {cv_run["folds"][image_id]}
        assert set(group["threshold"]) == {0.5}
        assert set(group["seed"]) == {0}
        probabilities = {round(float(value), 6) for value in group["prob"]}
        assert len(probabilities) == 1
        assert probabilities.pop() == pytest.approx(
            float(oof_prob[image_id]), abs=1e-4
        )
    # one row per (image, method, threshold): threshold-free metrics repeat, not multiply
    counts = localization.groupby(["image_id", "method"]).size()
    assert set(counts.unique()) == {1}
    assert {"g0", "hirescam", "head_conv", "g0_blur_2", "mean_mask"} <= set(
        localization["method"]
    )
    assert summary["mean_mask_folds_skipped"] == []

    assert summary["outputs"]["n_map_files"] == 2
    maps = np.load(out_dir / "maps" / "img-00.npz")
    assert {"gt|g0", "raw|g0", "gt|mean_mask"} <= set(maps.files)
    assert maps["gt|g0"].shape == (IMG_SIZE, IMG_SIZE)

    faithfulness = pd.read_csv(out_dir / "faithfulness.csv")
    assert {"road_morf", "road_lerf", "deletion_auc", "insertion_auc"} <= set(
        faithfulness.columns
    )
    assert {"g0", "hirescam", "head_conv"} <= set(faithfulness["method"])
    assert set(faithfulness["fold"]) == {0, 1}

    identity = json.loads((out_dir / "identity.json").read_text(encoding="utf-8"))
    assert len(identity["rows"]) == 2
    assert all(row["ok"] for row in identity["rows"])

    sanity = json.loads((out_dir / "sanity.json").read_text(encoding="utf-8"))
    assert sanity["n_maps"] == 2 and sanity["n_pairs"] == 2
    assert sanity["random_pair_ssim"] is not None

    tertiles = json.loads((out_dir / "area_tertiles.json").read_text(encoding="utf-8"))
    assert len(tertiles["bounds"]) == 2
    assert tertiles["n_images"] == 2


def test_oof_mean_mask_baseline_never_uses_the_scored_folds_masks(cv_run, tmp_path):
    out_dir = tmp_path / "xai_oof_single_fold"
    # both positives sit in fold 0, so fold 0 has no other-fold mask to average
    summary = run_oof_xai(
        cv_run["cv_root"],
        _xai_values(),
        out_dir=out_dir,
        winner=WINNER,
        dataset=_masked((0, 1)),
        folds=cv_run["folds"],
        faithfulness=False,
        device="cpu",
        n_pairs=2,
    )
    assert summary["mean_mask_folds_skipped"] == [0]
    localization = pd.read_csv(out_dir / "localization.csv")
    assert "mean_mask" not in set(localization["method"])
    assert set(localization["image_id"]) == {"img-00", "img-01"}
    assert not (out_dir / "maps" / "img-00.npz").read_bytes() == b""
    stored = np.load(out_dir / "maps" / "img-00.npz")
    assert "gt|mean_mask" not in stored.files


def test_oof_mean_mask_baseline_is_the_other_folds_mean(cv_run, tmp_path):
    dataset = _masked((0, 4))
    out_dir = tmp_path / "xai_oof_baseline"
    run_oof_xai(
        cv_run["cv_root"],
        _xai_values(),
        out_dir=out_dir,
        winner=WINNER,
        dataset=dataset,
        folds=cv_run["folds"],
        faithfulness=False,
        device="cpu",
        n_pairs=2,
    )
    # img-00 is fold 0, so its B-gate map is the mean of the fold-1 positives only:
    # img-04's mask (binarised), and certainly not img-00's own mask.
    expected = (dataset.labels["img-04"]["mask"] > 0).astype(np.float32)
    own = (dataset.labels["img-00"]["mask"] > 0).astype(np.float32)
    stored = np.load(out_dir / "maps" / "img-00.npz")
    np.testing.assert_allclose(stored["gt|mean_mask"], expected, atol=1e-6)
    assert not np.allclose(stored["gt|mean_mask"], own)


def test_oof_pilot_requires_loader_and_manifest_to_agree(cv_run, tmp_path):
    dataset = _masked((0,))
    extra = _DevDataset()
    dataset.image_ids.append("img-99")
    dataset.x = torch.cat([dataset.x, extra.x[:1]], dim=0)
    dataset.labels["img-99"] = {"label": 0, "mask": np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)}

    with pytest.raises(RuntimeError, match="same images"):
        run_oof_xai(
            cv_run["cv_root"],
            _xai_values(),
            out_dir=tmp_path / "xai_oof_mismatch",
            winner=WINNER,
            dataset=dataset,
            folds=cv_run["folds"],
            faithfulness=False,
            device="cpu",
        )


def test_oof_pilot_refuses_to_overwrite(cv_run, tmp_path):
    out_dir = tmp_path / "xai_oof_twice"
    kwargs = dict(
        out_dir=out_dir,
        winner=WINNER,
        dataset=_masked((0,)),
        folds=cv_run["folds"],
        faithfulness=False,
        device="cpu",
        n_pairs=2,
    )
    run_oof_xai(cv_run["cv_root"], _xai_values(), **kwargs)
    with pytest.raises(RuntimeError, match="already exists"):
        run_oof_xai(cv_run["cv_root"], _xai_values(), **kwargs)


# ----------------------------------------------------------------------- xai lock


def test_xai_lock_requires_approval_and_every_pilot_field(tmp_path):
    path = tmp_path / "xai.yaml"

    draft = _approved_values()
    draft["status"] = "draft"
    _write_yaml(path, draft)
    with pytest.raises(LockError, match="approved"):
        lock_xai(path)

    approved_but_null = _approved_values()
    approved_but_null["margins"] = None
    _write_yaml(path, approved_but_null)
    with pytest.raises(LockError, match="margins.delta_F"):
        lock_xai(path)

    _write_yaml(path, _approved_values())
    digest = lock_xai(path)
    assert require_locked(path) == digest


# ------------------------------------------------------------------- final XAI


def _tiny_fd(tmp_path: Path, recipe: dict):
    """One FD-seed checkpoint + its record + the locked-shape plan next to it."""
    model = PTXClassifier(recipe, pos_weight=1.0, pretrained=False)
    trainer = pl.Trainer(
        max_epochs=1,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        logger=False,
        enable_progress_bar=False,
        accelerator="cpu",
        devices=1,
        default_root_dir=str(tmp_path / "trainer"),
    )
    tiny = _DevDataset(labels=(1, 0), seed=5)
    trainer.fit(model, DataLoader(tiny, batch_size=2))

    out = tmp_path / "runs" / "fd" / WINNER / "seed_11"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "final.ckpt"
    trainer.save_checkpoint(str(checkpoint))
    record = {
        "winner": WINNER,
        "seed": 11,
        "tau": 0.5,
        "recipe_sha256": recipe_sha256(recipe),
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
    }
    (out / "fd_record.json").write_text(json.dumps(record), encoding="utf-8")

    plan = {
        "winner": WINNER,
        "recipe": recipe,
        "recipe_sha256": recipe_sha256(recipe),
        "tau": 0.5,
        "seeds": [11],
        "e_fd": 1,
    }
    plan_path = tmp_path / "selection" / "fd_plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    return tmp_path / "runs" / "fd", plan_path


def _cohort_dataset(count: int, seed: int, with_split: bool) -> Dataset:
    class _Cohort(Dataset):
        def __init__(self):
            generator = torch.Generator().manual_seed(seed)
            self.image_ids = ["cohort-{:02d}".format(index) for index in range(count)]
            self.x = torch.rand(count, 1, IMG_SIZE, IMG_SIZE, generator=generator)
            self.masks = []
            for index in range(count):
                mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
                mask[4 + index:20 + index, 8:30] = 1.0
                self.masks.append(mask)

        def __len__(self):
            return len(self.image_ids)

        def __getitem__(self, index):
            item = {
                "data": self.x[index],
                "label": 1,
                "mask": self.masks[index],
                "image_id": self.image_ids[index],
                "pid": "patient{}".format(index % 3),
            }
            if with_split:
                item["split"] = "val"
            return item

    return _Cohort()


def test_final_xai_writes_threshold_rows_and_skips_a_failed_identity(
    cv_run, tmp_path, monkeypatch
):
    fd_root, plan_path = _tiny_fd(tmp_path, cv_run["recipe"])
    config_path = _write_yaml(tmp_path / "xai.yaml", _approved_values())
    out_dir = tmp_path / "xai_final"
    kwargs = dict(
        cohorts=("ptx498", "chexlocalize"),
        out_dir=out_dir,
        plan_path=plan_path,
        datasets={
            "ptx498": _cohort_dataset(2, 1, with_split=False),
            "chexlocalize": _cohort_dataset(3, 2, with_split=True),
        },
        dev_masks=[_masked((0,)).labels["img-00"]["mask"], _masked((0,)).labels["img-04"]["mask"]],
        faithfulness=False,
        device="cpu",
    )

    with pytest.raises(LockError):
        run_final_xai(fd_root, [11], config_path, **kwargs)

    lock_xai(config_path)
    monkeypatch.setattr(
        "ptx3.xai.run_final.hirescam_identity",
        lambda *args, **index: SimpleNamespace(
            ok=False, sum_raw=np.zeros(1), score_minus_bias=np.ones(1)
        ),
    )

    summary = run_final_xai(fd_root, [11], config_path, **kwargs)
    assert summary["h_identity"] == {"11": "not_tested"}
    assert summary["seeds"] == [11]

    seed_dir = out_dir / "seed_11"
    identity = json.loads((seed_dir / "identity.json").read_text(encoding="utf-8"))
    assert identity["h_identity"] == "not_tested"
    seed_summary = json.loads((seed_dir / "summary.json").read_text(encoding="utf-8"))
    assert seed_summary["tau"] == 0.5
    assert seed_summary["cam_threshold"] == 0.5
    assert seed_summary["faithfulness"] is False
    assert seed_summary["margins"]["delta_F"] == pytest.approx(0.01)

    assert not (seed_dir / "ptx498_hirescam.csv").exists()
    for cohort, images in (("ptx498", 2), ("chexlocalize", 3)):
        g0 = pd.read_csv(seed_dir / "{}_g0.csv".format(cohort))
        assert {"image_id", "threshold", "pixel_auprc", "hit"} <= set(g0.columns)
        assert len(g0) == images  # one configured threshold -> one row per image
        assert set(g0["threshold"]) == {0.5}
        assert set(g0["image_id"]) == set(
            ["cohort-{:02d}".format(index) for index in range(images)]
        )
        for method in ("g0", "l", "g0_blur_2", "mean_mask"):
            path = seed_dir / "{}_{}.csv".format(cohort, method)
            assert path.is_file()
            # every registered input carries its own lock hash
            assert Path(str(path) + ".sha256").is_file()

    chex = pd.read_csv(seed_dir / "chexlocalize_g0.csv")
    assert set(chex["patient_id"].dropna()) == {"patient0", "patient1", "patient2"}
    assert set(chex["split"]) == {"val"}

    # the registered inputs are write-once: a second run refuses instead of replacing them
    with pytest.raises(RuntimeError, match="already exist"):
        run_final_xai(fd_root, [11], config_path, **kwargs)


def test_final_xai_with_a_passing_identity_writes_the_hirescam_faithfulness_rows(
    cv_run, tmp_path
):
    fd_root, plan_path = _tiny_fd(tmp_path, cv_run["recipe"])
    config_path = _write_yaml(tmp_path / "xai.yaml", _approved_values())
    lock_xai(config_path)
    out_dir = tmp_path / "xai_final_ok"
    kwargs = dict(
        cohorts=("ptx498",),
        out_dir=out_dir,
        plan_path=plan_path,
        datasets={"ptx498": _cohort_dataset(2, 9, with_split=False)},
        dev_masks=[
            _masked((0,)).labels["img-00"]["mask"],
            _masked((0,)).labels["img-04"]["mask"],
        ],
        faithfulness=True,
        device="cpu",
    )

    summary = run_final_xai(fd_root, [11], config_path, **kwargs)
    assert summary["h_identity"] == {"11": "ok"}

    seed_dir = out_dir / "seed_11"
    identity = json.loads((seed_dir / "identity.json").read_text(encoding="utf-8"))
    assert identity["h_identity"] == "ok"
    seed_summary = json.loads((seed_dir / "summary.json").read_text(encoding="utf-8"))
    assert seed_summary["faithfulness"] is True

    hirescam = pd.read_csv(seed_dir / "ptx498_hirescam.csv")
    assert len(hirescam) == 2
    for column in ("road_morf", "road_lerf", "deletion_auc", "insertion_auc"):
        values = hirescam[column].to_numpy(dtype=float)
        assert np.isfinite(values).all(), column
    assert Path(str(seed_dir / "ptx498_hirescam.csv") + ".sha256").is_file()

    # faithfulness off for one seed and on for another would silently register empty
    # columns, so the summary records the switch and the run stays write-once
    with pytest.raises(RuntimeError, match="already exist"):
        run_final_xai(fd_root, [11], config_path, **kwargs)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="needs MPS as a non-CPU stand-in for the cuda-default inference path",
)
def test_final_xai_moves_the_inputs_to_the_net_device(cv_run, tmp_path, monkeypatch):
    """Review2 finding 3: a non-CPU net crashed on the direct `net(x)` call.

    The identity probe is stubbed because `cams.hirescam_identity` wraps
    `torch.autocast(device_type="mps", ...)`, which torch rejects regardless of the
    runner; the subject here is the input/device plumbing of the CAM and scoring path.
    """
    monkeypatch.setattr(
        "ptx3.xai.run_final.hirescam_identity",
        lambda *args, **index: SimpleNamespace(
            ok=True, sum_raw=np.zeros(1), score_minus_bias=np.zeros(1)
        ),
    )
    fd_root, plan_path = _tiny_fd(tmp_path, cv_run["recipe"])
    config_path = _write_yaml(tmp_path / "xai.yaml", _approved_values())
    lock_xai(config_path)
    out_dir = tmp_path / "xai_final_mps"

    summary = run_final_xai(
        fd_root,
        [11],
        config_path,
        cohorts=("ptx498",),
        out_dir=out_dir,
        plan_path=plan_path,
        datasets={"ptx498": _cohort_dataset(1, 4, with_split=False)},
        dev_masks=[_masked((0,)).labels["img-00"]["mask"]],
        faithfulness=False,
        device="mps",
    )
    assert summary["h_identity"]["11"] in ("ok", "not_tested")
    rows = pd.read_csv(out_dir / "seed_11" / "ptx498_g0.csv")
    assert len(rows) == 1
    assert np.isfinite(rows["prob"].to_numpy(dtype=float)).all()


@pytest.mark.real_data
def test_masked_dev_loader_holds_exactly_the_fold_manifest_positives():
    from sharpness_matters.ptx.corrected.make_fold_manifest import load_fold_manifest

    from ptx3.xai.run_oof import _masked_dev_dataset

    configs = Path(__file__).resolve().parents[1] / "configs"
    recipe = compose_recipe(
        load_common(configs / "common.yaml"),
        load_candidate(configs / "candidates" / "D01.yaml"),
    ).to_dict()
    dataset, expected = _masked_dev_dataset(recipe)
    frame = load_fold_manifest()
    positives = [
        str(image_id)
        for image_id, label in zip(frame["image_id"], frame["label"].astype(int))
        if label == 1
    ]
    assert len(positives) > 1000
    assert list(dataset.image_ids) == expected == positives
    assert all(int(dataset.labels[image_id]["label"]) == 1 for image_id in dataset.image_ids)
    assert dataset.labels[expected[0]]["mask"].shape == (1024, 1024)
