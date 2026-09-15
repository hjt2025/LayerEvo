"""Guard: every short name in RuntimeBuilder.NAMES resolves to an importable target.

Catches rebrand fallout (module/class renames) at the registry level.
"""

from __future__ import annotations

import importlib

import pytest

from layerevo.core.builder import NAMES


@pytest.mark.parametrize("short", sorted(NAMES))
def test_names_target_imports(short):
    target = NAMES[short]
    module_path, _, attr = target.rpartition(".")
    module = importlib.import_module(module_path)
    assert hasattr(module, attr), f"{short}: {target} not found in {module_path}"


def test_no_stale_names():
    """No registry entry may reference a removed package layout."""
    for short, target in NAMES.items():
        assert "harness" not in target.lower(), f"{short} -> {target}"
        assert target.startswith("layerevo."), f"{short} -> {target}"


def test_evolution_evaluator_registry():
    # import to trigger the @register_evaluator decorators
    importlib.import_module("benchmarks.alfworld.evaluator")
    importlib.import_module("benchmarks.webshop.evaluator")
    from layerevo.evolution.evaluator import get_evaluator, registered_evaluators

    assert "alfworld" in registered_evaluators()
    assert "webshop" in registered_evaluators()
    assert get_evaluator("alfworld").__name__ == "AlfWorldEvolutionEvaluator"
    assert get_evaluator("webshop").__name__ == "WebShopEvolutionEvaluator"
    with pytest.raises(KeyError):
        get_evaluator("no_such_benchmark")
