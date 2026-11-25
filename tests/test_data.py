"""V2 data: development split/fold-manifest agreement and the locked cohorts."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torchvision import transforms

from ptx3.config import compose_recipe, load_candidate, load_common
from ptx3.data import COHORTS, Cohort, build_cohort, dev_datasets
from sharpness_matters.ptx.corrected.make_fold_manifest import load_fold_manifest
from sharpness_matters.ptx.corrected.make_siim_holdout import HOLDOUT_MANIFEST_NAME
from sharpness_matters.ptx.corrected.frozen import manifest_dir

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def recipe():
    common = load_common(CONFIG_DIR / "common.yaml")
    candidate = load_candidate(CONFIG_DIR / "candidates" / "D01.yaml")
    return compose_recipe(common, candidate).to_dict()


def _manifest(name):
    return pd.read_csv(Path(manifest_dir()) / name, dtype={"image_id": str})


def test_cohort_names_are_the_locked_rows():
    assert COHORTS == (
        "holdout",
        "vindr_test",
        "vindr_wide",
        "chexlocalize",
        "ptx498",
        "ood_reference_like",
        "ood_clean",
    )


def test_unknown_cohort_raises(recipe):
    with pytest.raises(ValueError, match="Invalid validation mode"):
        build_cohort("siim_dev", recipe)


def test_ood_modes_require_the_e5_manifest(recipe):
    for name in ("ood_reference_like", "ood_clean"):
        with pytest.raises(ValueError, match="E5 manifest"):
            build_cohort(name, recipe)


@pytest.mark.real_data
def test_vindr_cohorts_raise_without_frozen_manifests(recipe):
    # The VinDr DICOMs and the E2/E2-wide frozen manifests are not present; stage 2's
    # own load_frozen error must reach the caller (never swallowed, never rebuilt).
    for name in ("vindr_test", "vindr_wide"):
        with pytest.raises(RuntimeError):
            build_cohort(name, recipe)


@pytest.mark.real_data
def test_dev_datasets_ids_match_fold_manifest(recipe):
    train_ds, eval_ds = dev_datasets(recipe)
    manifest = load_fold_manifest()
    manifest_ids = {str(value) for value in manifest["image_id"]}
    assert set(train_ds.image_ids) == manifest_ids
    assert set(eval_ds.image_ids) == manifest_ids
    assert len(manifest_ids) == 9607
    assert isinstance(train_ds.transform, transforms.Compose)
    assert isinstance(eval_ds.transform, transforms.Compose)
    item = train_ds[0]
    assert tuple(item["data"].shape) == (1, 512, 512)
    assert item["label"].dtype == torch.long


@pytest.mark.real_data
def test_e5_cohort_concatenates_vin_and_ptx498(recipe):
    # Canonical E5 reference-like manifest + PTX-498 cohort; the VinDr DICOMs are not
    # needed to build the cohort (only to read an item), so this is construction-only.
    vin_manifest = Path(manifest_dir()) / "reference_like_combined.csv"
    vin_frame = _manifest("reference_like_combined.csv")
    cohort = build_cohort(
        "ood_reference_like", recipe, e5_manifest=str(vin_manifest)
    )
    n_vin = len(vin_frame)
    assert cohort.ids[:n_vin] == [str(value) for value in vin_frame["image_id"]]
    assert cohort.ids[n_vin:] == build_cohort("ptx498", recipe).ids
    assert cohort.sources[:n_vin] == ["vindr"] * n_vin
    assert cohort.sources[n_vin:] == ["ptx498"] * 498
    assert int(cohort.labels[:n_vin].sum()) == int(
        vin_frame["label"].to_numpy().astype(int).sum()
    )
    assert int(cohort.labels[n_vin:].sum()) == 498
    assert cohort.label_columns == ["label"]


@pytest.mark.real_data
def test_holdout_cohort_matches_frozen_manifest(recipe):
    cohort = build_cohort("holdout", recipe)
    assert isinstance(cohort, Cohort)
    frozen = _manifest(HOLDOUT_MANIFEST_NAME)
    frozen_ids = [str(value) for value in frozen["image_id"]]
    assert cohort.ids == frozen_ids
    assert len(cohort.ids) == 1068
    assert np.array_equal(cohort.labels, frozen["label"].to_numpy().astype(int))
    assert int(cohort.labels.sum()) == 238
    assert cohort.sources == ["siim_acr"] * 1068
    assert cohort.extra_columns == []
    assert cohort.label_columns == ["label"]
    item = cohort.dataset[0]
    assert tuple(item["data"].shape) == (1, 512, 512)


@pytest.mark.real_data
def test_ptx498_cohort_is_the_frozen_positive_cohort(recipe):
    cohort = build_cohort("ptx498", recipe)
    frozen = _manifest("ptx498_cohort.csv")
    assert cohort.ids == [str(value) for value in frozen["image_id"]]
    assert len(cohort.ids) == 498
    assert cohort.labels.dtype.kind == "i"
    assert int(cohort.labels.sum()) == 498
    assert cohort.sources == ["ptx498"] * 498
    assert cohort.extra_columns == []
    item = cohort.dataset[0]
    assert tuple(item["data"].shape) == (1, 512, 512)
    assert int(item["label"]) == 1


@pytest.mark.real_data
def test_chexlocalize_cohort_keeps_split_and_patient(recipe):
    cohort = build_cohort("chexlocalize", recipe)
    frozen = _manifest("chexlocalize_cls.csv")
    assert cohort.ids == [str(value) for value in frozen["image_id"]]
    assert len(cohort.ids) == 720
    assert np.array_equal(
        cohort.labels, frozen["label"].to_numpy().astype(int)
    )
    assert cohort.label_columns == ["label"]
    positions = [(position, name) for position, name, _ in cohort.extra_columns]
    assert positions == [(None, "split"), (None, "patient_id")]
    split_values = cohort.extra_columns[0][2]
    assert split_values == frozen["split"].tolist()
    assert cohort.extra_columns[1][2] == frozen["patient_id"].tolist()
    assert cohort.sources == [f"chexlocalize_{split}" for split in split_values]
    item = cohort.dataset[0]
    assert tuple(item["data"].shape) == (1, 512, 512)
