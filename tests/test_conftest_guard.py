"""Guard: the offline timm stub also covers module-scoped fixtures.

`tests/test_runners.py::cv_run` is module-scoped and builds a classifier with
``pretrained=True`` before any function-scoped fixture runs. If the conftest
stub regressed to function scope, that construction would hit the network.
Everything here is proven from inside a *module-scoped* fixture, so the same
ordering that would expose the regression is what runs the assertions.

The proof does not depend on timm's private download helpers: it spies on the
original ``timm.create_model`` that conftest captured at import time and checks
the stub calls it with ``pretrained=False``. The spy refuses any truthy
``pretrained`` before delegating, so a regression fails loudly instead of
downloading weights.
"""

from types import SimpleNamespace

import pytest
import timm
import timm.models._factory as timm_factory
import torch

_MODEL_NAME = "resnet18"


@pytest.fixture(scope="module")
def offline_stub_probe():
    stub = timm.create_model
    assert stub is not timm_factory.create_model, (
        "module-scoped fixture saw the real timm.create_model: the conftest stub "
        "is not session-scoped"
    )
    assert stub.__code__.co_filename.endswith("conftest.py")

    stub_globals = stub.__globals__
    original = stub_globals["_create_model"]
    seen_pretrained = []

    def spy(*args, **kwargs):
        pretrained = kwargs.get("pretrained")
        seen_pretrained.append(pretrained)
        if pretrained:
            raise AssertionError(
                "conftest stub forwarded pretrained=True to the real timm.create_model"
            )
        return original(*args, **kwargs)

    patch = pytest.MonkeyPatch()
    patch.setitem(stub_globals, "_create_model", spy)
    try:
        rng_before = torch.random.get_rng_state().clone()
        first = timm.create_model(_MODEL_NAME, pretrained=True, num_classes=0)
        rng_after_first = torch.random.get_rng_state().clone()
        second = timm.create_model(_MODEL_NAME, pretrained=True, num_classes=0)
        rng_after_second = torch.random.get_rng_state().clone()

        first_state = first.state_dict()
        second_state = second.state_dict()
        assert first_state.keys() == second_state.keys()
        tensors_compared = len(first_state)
        same_weights = tensors_compared > 0 and all(
            torch.equal(first_state[name], second_state[name]) for name in first_state
        )
        del first, second, first_state, second_state
        yield SimpleNamespace(
            seen_pretrained=list(seen_pretrained),
            rng_unchanged_after_first=torch.equal(rng_before, rng_after_first),
            rng_unchanged_after_second=torch.equal(rng_after_first, rng_after_second),
            tensors_compared=tensors_compared,
            same_weights=same_weights,
        )
    finally:
        patch.undo()


def test_module_scoped_fixture_gets_offline_stub(offline_stub_probe):
    """pretrained=True reached the original factory as pretrained=False."""
    assert offline_stub_probe.tensors_compared > 0
    assert offline_stub_probe.seen_pretrained == [False, False]


def test_stub_is_deterministic_and_leaves_global_rng_alone(offline_stub_probe):
    """Two constructions match tensor-for-tensor and neither advances the global RNG."""
    assert offline_stub_probe.same_weights
    assert offline_stub_probe.rng_unchanged_after_first
    assert offline_stub_probe.rng_unchanged_after_second
