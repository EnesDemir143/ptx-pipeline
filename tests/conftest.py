"""Shared test fixtures: no network, no pretrained weights, real-data gate."""

from pathlib import Path

import pytest
import timm
import torch

from sharpness_matters.config.load_config import cfg

_create_model = timm.create_model


@pytest.fixture(scope="session", autouse=True)
def _no_pretrained_weights():
    """Every timm model in the test suite is built offline with a fixed 'pretrained' body.

    The stub must be session-scoped: module-scoped fixtures (e.g. ``cv_run`` in
    ``tests/test_runners.py``) build classifiers with ``pretrained=True`` before any
    function-scoped fixture runs, and a function-scoped stub would leave them hitting
    the network. A session-scoped ``MonkeyPatch`` is installed once, before the first
    module-scoped fixture is set up, and undone at the end of the session.

    Real ImageNet weights are identical on every construction; a randomly initialised
    stand-in must be too, or two CV folds (or a CV fold and the FD run) would start
    from different 'pretrained' bodies and trip the shared-start hash check. The seed
    is applied inside `fork_rng`, so the surrounding RNG stream (head init, data order)
    still follows each run's own seed.
    """

    def create_model(*args, **kwargs):
        kwargs["pretrained"] = False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261130)
            return _create_model(*args, **kwargs)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(timm, "create_model", create_model)
    try:
        yield
    finally:
        monkeypatch.undo()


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
