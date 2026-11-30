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
        "vindr_wide",
        "chexlocalize",
        "ptx498",
    )


def test_unknown_cohort_raises(recipe):
    with pytest.raises(ValueError, match="Invalid validation mode"):
        build_cohort("siim_dev", recipe)


def test_removed_e5_and_standalone_vindr_test_cohorts_are_rejected(recipe):
    # E5 rows are no longer registered, and E2 is the split == "test" subset of the
    # E2-wide predictions, never a separately built cohort.
    for name in ("vindr_test", "ood_reference_like", "ood_clean"):
        with pytest.raises(ValueError, match="Invalid validation mode"):
            build_cohort(name, recipe)


@pytest.mark.real_data
def test_wide_cohort_raises_without_its_frozen_manifest(recipe):
    # The VinDr DICOMs are present on this machine, but the E2-wide frozen manifest
    # (vindr_wide.csv plus its .sha256/.record.json) is not; stage 2's own load_frozen
    # error must reach the caller (never swallowed, never rebuilt).
    with pytest.raises(RuntimeError):
        build_cohort("vindr_wide", recipe)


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
