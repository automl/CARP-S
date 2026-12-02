from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    import pytest

DUMMY_TASK_DIR = Path("carps/configs/task/DUMMY")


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


def _install_configspace_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register minimal ConfigSpace stubs when ConfigSpace is not installed."""

    class _HP:
        def __init__(self, name: str, *args: Any, **kwargs: Any) -> None:
            self.name = name
            self.args = args
            self.kwargs = kwargs

    class _EqualsCondition:
        def __init__(self, child: Any, parent: Any, value: Any) -> None:
            self.child = child
            self.parent = parent
            self.value = value

    class _ConfigurationSpace:
        def __init__(self, space: dict[str, Any] | None = None, seed: int | None = None) -> None:
            self.space = dict(space or {})
            self.seed = seed
            self.hyperparameters: list[Any] = list(self.space.values())
            self.conditions: list[Any] = []

        def add(self, item: Any) -> None:
            if isinstance(item, list):
                for sub in item:
                    self.add(sub)
            elif isinstance(item, _EqualsCondition):
                self.conditions.append(item)
            else:
                self.hyperparameters.append(item)
                self.space[item.name] = item

        def get_conditions(self) -> list[Any]:
            return list(self.conditions)

        def values(self):
            return list(self.hyperparameters)

    _ensure_module(
        monkeypatch,
        "ConfigSpace",
        {
            "Categorical": type("Categorical", (_HP,), {}),
            "ConfigurationSpace": _ConfigurationSpace,
            "Constant": type("Constant", (_HP,), {}),
            "EqualsCondition": _EqualsCondition,
            "Float": type("Float", (_HP,), {}),
            "Integer": type("Integer", (_HP,), {}),
            "OrdinalHyperparameter": type("OrdinalHyperparameter", (_HP,), {}),
        },
    )
    _ensure_module(
        monkeypatch,
        "ConfigSpace.util",
        {"deactivate_inactive_hyperparameters": lambda configuration, **_kwargs: configuration},
    )


def _load_dummy_problem(monkeypatch: pytest.MonkeyPatch):
    """Import carps.objective_functions.dummy_problem with fallback stubs when optional deps are missing."""
    if importlib.util.find_spec("dataclasses_json") is None:
        _ensure_module(monkeypatch, "dataclasses_json", {"dataclass_json": lambda cls: cls})

    if importlib.util.find_spec("omegaconf") is None:
        _ensure_module(monkeypatch, "omegaconf", {"ListConfig": list})

    if importlib.util.find_spec("ConfigSpace") is None:
        _install_configspace_stub(monkeypatch)

    if "carps.objective_functions.dummy_problem" in sys.modules:
        return importlib.reload(sys.modules["carps.objective_functions.dummy_problem"])
    return importlib.import_module("carps.objective_functions.dummy_problem")


def test_dummy_task_yamls_cover_all_hp_types_and_conditionals() -> None:
    all_hps_path = DUMMY_TASK_DIR / "all_hps.yaml"
    conditional_path = DUMMY_TASK_DIR / "conditional.yaml"
    assert all_hps_path.is_file()
    assert conditional_path.is_file()

    all_hps_cfg = yaml.safe_load(all_hps_path.read_text(encoding="utf-8"))
    conditional_cfg = yaml.safe_load(conditional_path.read_text(encoding="utf-8"))

    hp_types = {hp["type"] for hp in all_hps_cfg["task"]["input_space"]["configuration_space"]["d"]["hyperparameters"]}
    assert hp_types == {"uniform_float", "uniform_int", "categorical", "ordinal", "constant"}
    assert all_hps_cfg["task"]["metadata"]["dimensions"] == 4

    cond_d = conditional_cfg["task"]["input_space"]["configuration_space"]["d"]
    assert len(cond_d["conditions"]) >= 1
    assert conditional_cfg["task"]["metadata"]["search_space_has_conditionals"] is True

    names = [yaml.safe_load(p.read_text(encoding="utf-8"))["task"]["name"] for p in DUMMY_TASK_DIR.glob("*.yaml")]
    assert len(names) == len(set(names))


def test_get_test_configspaces(monkeypatch: pytest.MonkeyPatch) -> None:
    has_configspace = importlib.util.find_spec("ConfigSpace") is not None
    dummy_mod = _load_dummy_problem(monkeypatch)
    spaces = dummy_mod.get_test_configspaces(seed=0)

    assert isinstance(spaces, list)
    assert len(spaces) == 2

    all_hps_space, conditional_space = spaces
    if has_configspace:
        cs_mod = importlib.import_module("ConfigSpace")
        hp_classes = {type(hp) for hp in all_hps_space.values()}
        assert cs_mod.Float in hp_classes
        assert cs_mod.Integer in hp_classes
        assert cs_mod.Categorical in hp_classes
        assert cs_mod.OrdinalHyperparameter in hp_classes
        assert cs_mod.Constant in hp_classes
        assert len(conditional_space.get_conditions()) >= 1
    else:
        hp_type_names = {type(hp).__name__ for hp in all_hps_space.values()}
        assert hp_type_names == {"Float", "Integer", "Categorical", "OrdinalHyperparameter", "Constant"}
        assert len(conditional_space.get_conditions()) >= 1
