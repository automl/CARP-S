from __future__ import annotations

import importlib
import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

if TYPE_CHECKING:
    import pytest


def _ensure_module(monkeypatch: pytest.MonkeyPatch, name: str, attrs: dict[str, Any] | None = None) -> ModuleType:
    """Register a stub module if the real dependency is unavailable."""
    mod = sys.modules.get(name)
    if mod is None:
        mod = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
    if attrs:
        for key, value in attrs.items():
            if not hasattr(mod, key):
                setattr(mod, key, value)
    return mod


def _load_ax_module(monkeypatch: pytest.MonkeyPatch):
    """Import carps.optimizers.ax with fallback stubs when optional dependencies are missing."""
    if importlib.util.find_spec("dataclasses_json") is None:
        _ensure_module(monkeypatch, "dataclasses_json", {"dataclass_json": lambda cls: cls})

    if importlib.util.find_spec("ConfigSpace") is None:

        class _FloatHyperparameter:
            def __init__(self, name: str = "x0", lower: float = -5.0, upper: float = 5.0) -> None:
                self.name = name
                self.lower = lower
                self.upper = upper

        class _Configuration:
            def __init__(self, configuration_space: Any, values: dict[str, Any], **_kwargs: Any) -> None:
                self.configuration_space = configuration_space
                self.values = values

        _ensure_module(monkeypatch, "ConfigSpace", {"Configuration": _Configuration})
        _ensure_module(
            monkeypatch,
            "ConfigSpace.hyperparameters",
            {
                "CategoricalHyperparameter": type("CategoricalHyperparameter", (), {}),
                "Constant": type("Constant", (), {}),
                "FloatHyperparameter": _FloatHyperparameter,
                "Hyperparameter": type("Hyperparameter", (), {}),
                "IntegerHyperparameter": type("IntegerHyperparameter", (), {}),
                "OrdinalHyperparameter": type("OrdinalHyperparameter", (), {}),
            },
        )
        _ensure_module(
            monkeypatch,
            "ConfigSpace.hyperparameters.hyperparameter",
            {"FloatHyperparameter": _FloatHyperparameter},
        )
        _ensure_module(
            monkeypatch,
            "ConfigSpace.util",
            {"deactivate_inactive_hyperparameters": lambda configuration, **_kwargs: configuration},
        )

    if importlib.util.find_spec("ax") is None:
        _ensure_module(monkeypatch, "ax")
        _ensure_module(monkeypatch, "ax.service")
        _ensure_module(
            monkeypatch,
            "ax.service.ax_client",
            {"AxClient": MagicMock, "ObjectiveProperties": MagicMock},
        )
        _ensure_module(monkeypatch, "ax.service.utils")
        _ensure_module(monkeypatch, "ax.service.utils.instantiation", {"InstantiationBase": MagicMock})
        _ensure_module(monkeypatch, "ax.utils")
        _ensure_module(monkeypatch, "ax.utils.common")
        _ensure_module(monkeypatch, "ax.utils.common.random", {"set_rng_seed": MagicMock()})

    if "carps.optimizers.ax" in sys.modules:
        return importlib.reload(sys.modules["carps.optimizers.ax"])
    return importlib.import_module("carps.optimizers.ax")


def test_get_current_incumbent_disables_model_predictions(monkeypatch: pytest.MonkeyPatch) -> None:
    has_configspace = importlib.util.find_spec("ConfigSpace") is not None
    ax_mod = _load_ax_module(monkeypatch)
    optimizer = ax_mod.AxOptimizer.__new__(ax_mod.AxOptimizer)

    if has_configspace:
        cs_mod = importlib.import_module("ConfigSpace")
        configspace: Any = cs_mod.ConfigurationSpace({"x0": cs_mod.Float("x0", bounds=(-5.0, 5.0))})
    else:
        configspace = {"x0": SimpleNamespace(lower=-5.0, upper=5.0)}
    optimizer.task = SimpleNamespace(objective_function=SimpleNamespace(configspace=configspace))
    optimizer.ax_cfg = SimpleNamespace(scenario=SimpleNamespace(objectives=["quality"], seed=42))

    solver = MagicMock()
    solver.get_best_trial.return_value = (0, {"x0": 0.25}, (1.5, {}))
    optimizer._solver = solver

    inc_trial, inc_value = optimizer.get_current_incumbent()

    solver.get_best_trial.assert_called_once_with(use_model_predictions=False)
    assert inc_trial.name == "0"
    assert inc_value.cost == 1.5
