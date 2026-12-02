"""Dummy objective function for testing purposes."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ConfigSpace import (
    Categorical,
    ConfigurationSpace,
    Constant,
    EqualsCondition,
    Float,
    Integer,
    OrdinalHyperparameter,
)
from omegaconf import ListConfig

from carps.objective_functions.objective_function import ObjectiveFunction
from carps.utils.trials import TrialInfo, TrialValue

if TYPE_CHECKING:
    from carps.loggers.abstract_logger import AbstractLogger


def get_all_hp_types_configspace(seed: int | None = None) -> ConfigurationSpace:
    """Create a ConfigurationSpace containing all supported hyperparameter types.

    Parameters
    ----------
    seed : int | None, optional
        Random seed for the configuration space, by default None.

    Returns:
    -------
    ConfigurationSpace
        Configuration space with float, integer, categorical, ordinal, and constant hyperparameters.
    """
    cs = ConfigurationSpace(seed=seed)
    cs.add(
        [
            Float("x_float", bounds=(-5.0, 5.0), default=0.0),
            Integer("x_int", bounds=(1, 10), default=5),
            Categorical("x_cat", items=["a", "b", "c"], default="a"),
            OrdinalHyperparameter("x_ord", sequence=["low", "medium", "high"], default_value="low"),
            Constant("x_const", value="fixed"),
        ]
    )
    return cs


def get_conditional_configspace(seed: int | None = None) -> ConfigurationSpace:
    """Create a conditional ConfigurationSpace for optimizer integration checks.

    Parameters
    ----------
    seed : int | None, optional
        Random seed for the configuration space, by default None.

    Returns:
    -------
    ConfigurationSpace
        Configuration space with conditional hyperparameters.
    """
    cs = ConfigurationSpace(seed=seed)
    mode = Categorical("mode", items=["linear", "tree"], default="linear")
    alpha = Float("alpha", bounds=(0.01, 1.0), default=0.1)
    max_depth = Integer("max_depth", bounds=(1, 10), default=5)
    cs.add([mode, alpha, max_depth])
    cs.add(
        [
            EqualsCondition(child=alpha, parent=mode, value="linear"),
            EqualsCondition(child=max_depth, parent=mode, value="tree"),
        ]
    )
    return cs


def get_test_configspaces(seed: int | None = None) -> list[ConfigurationSpace]:
    """Return test ConfigurationSpaces covering all HP types and conditional search spaces.

    Parameters
    ----------
    seed : int | None, optional
        Random seed passed to each configuration space, by default None.

    Returns:
    -------
    list[ConfigurationSpace]
        List containing an all-hyperparameter-types space and a conditional search space.
    """
    return [
        get_all_hp_types_configspace(seed=seed),
        get_conditional_configspace(seed=seed),
    ]


class DummyObjectiveFunction(ObjectiveFunction):
    """Dummy objective function for testing purposes."""

    def __init__(
        self,
        return_value: float | list[float] = 0,
        configuration_space: ConfigurationSpace | None = None,
        loggers: list[AbstractLogger] | None = None,
    ) -> None:
        """Initialize Dummy ObjectiveFunction.

        Parameters
        ----------
        return_value : float, optional
            Return value for the objective function evaluation, by default 0.
        configuration_space : ConfigurationSpace, optional
            Configuration space, by default None. Defaults to a space with one float parameter "a" in the range [-1, 1].
        loggers : list[AbstractLogger] | None, optional
            Loggers, by default None
        """
        super().__init__(loggers)
        self._return_value: float | list[float] = return_value
        if isinstance(self._return_value, int):
            self._return_value = float(self._return_value)
        if isinstance(self._return_value, ListConfig):
            self._return_value = list(self._return_value)
        assert isinstance(self._return_value, float | list), (
            f"Return value must be a float or a list of floats but is {type(self._return_value)}. {self._return_value}."
        )
        self._configspace = configuration_space or ConfigurationSpace(
            space={
                "a": Float("a", bounds=(-1, 1)),
            }
        )

    @property
    def configspace(self) -> ConfigurationSpace:
        """Configuration Space."""
        return self._configspace

    def _evaluate(self, trial_info: TrialInfo) -> TrialValue:  # noqa: ARG002
        """Evaluate objective function.

        Ignore trial_info, just return the return value.

        Parameters
        ----------
        trial_info : TrialInfo
            Trial information.
        """
        start_time = time.time()
        return TrialValue(cost=self._return_value, time=1, starttime=start_time, endtime=start_time + 1, virtual_time=1)
