"""Shared test fixtures: no network, no pretrained weights, real-data gate."""

from pathlib import Path

import pytest
import timm

from sharpness_matters.config.load_config import cfg

_create_model = timm.create_model


@pytest.fixture(autouse=True)
def _no_pretrained_weights(monkeypatch):
    """Every timm model in the test suite is randomly initialised (no download)."""

    def create_model(*args, **kwargs):
        kwargs["pretrained"] = False
        return _create_model(*args, **kwargs)

    monkeypatch.setattr(timm, "create_model", create_model)


def _real_data_available() -> bool:
    siim = Path(str(cfg.ptx.siim_acr.root_dir))
    return (siim / "train-rle.csv").is_file() and (siim / "dicom-images-train").is_dir()


def pytest_collection_modifyitems(config, items):
    if _real_data_available():
        return
    skip = pytest.mark.skip(reason="local SIIM data not found (cfg.ptx.siim_acr.root_dir)")
    for item in items:
        if "real_data" in item.keywords:
            item.add_marker(skip)
